#!/usr/bin/env python3
"""Drishi v0.6 シ diagnostics: val BPB (including eval_suite.json), utilization & tree recall."""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import List, Optional, Tuple

import numpy as np

from format_v4 import DrishiV4MappedModel, format_tok_hash64
from infer_v4 import MODE_PRESETS, DrishiV4Engine, mode_name, sigmoid, silu, weighted_rmsnorm, weightless_rmsnorm


def _load_segments(data_path: str, eval_suite: Optional[str], max_tokens: int) -> Tuple[np.memmap, List[Tuple[int, int]], Optional[float]]:
    data = np.memmap(data_path, dtype="<u2", mode="r")
    bpt: Optional[float] = None
    segs: List[Tuple[int, int]] = []
    if eval_suite:
        with open(eval_suite, "r", encoding="utf-8") as f:
            suite = json.load(f)
        if "val_bytes_per_tok" in suite:
            bpt = float(suite["val_bytes_per_tok"])
        for seg in suite.get("segments", []):
            s, e = int(seg["start"]), int(seg["end"])
            if e - s >= 2:
                segs.append((s, e))
    else:
        segs.append((0, min(len(data), max_tokens)))
    return data, segs, bpt


def evaluate_mode(
    model: DrishiV4MappedModel,
    data: np.memmap,
    segments: List[Tuple[int, int]],
    active_k: int,
    use_lite_head: bool,
    top_clusters: int = 4,
    exact_head: bool = True,
    bytes_per_tok: float = 4.0,
) -> dict:
    h = model.hdr
    n_blocks = model.lo.num_blocks
    eng = DrishiV4Engine(model)
    counts = np.zeros((h.L, active_k, n_blocks), dtype=np.int64)

    n_pred = 0
    nll_sum = 0.0
    target_in_tree = 0
    correct = 0
    bw_sum = 0

    t0 = time.perf_counter()
    for s, e in segments:
        eng.reset()
        toks = data[s:e]
        for t in range(len(toks) - 1):
            tok = int(toks[t])
            tgt = int(toks[t + 1])
            logits, idxs, bw = eng.forward_step(
                tok, active_k, use_lite_head=use_lite_head, exact_head=exact_head, top_clusters=top_clusters
            )
            bw_sum += bw["total_bytes"]
            for l in range(h.L):
                for k in range(active_k):
                    counts[l, k, int(idxs[l, k])] += 1

            valid = np.isfinite(logits)
            sh = np.where(valid, logits.astype(np.float64), -np.inf)
            mx = float(np.max(sh))
            log_z = mx + math.log(float(np.sum(np.exp(np.where(valid, sh - mx, -np.inf)))))
            if valid[tgt]:
                target_in_tree += 1
                nll_sum += -(float(sh[tgt]) - log_z)
            else:
                nll_sum += 20.0
            if int(np.argmax(logits)) == tgt:
                correct += 1
            n_pred += 1

    dt = time.perf_counter() - t0
    avg_nll = nll_sum / max(n_pred, 1)
    bpb = avg_nll / (math.log(2.0) * bytes_per_tok)
    total_slots = h.L * active_k * n_blocks
    dead = int(np.sum(counts == 0))
    util = 100.0 * (total_slots - dead) / total_slots
    kb_tok = (bw_sum / max(n_pred, 1)) / 1024.0
    return {
        "mode": mode_name(active_k, use_lite_head),
        "k": active_k,
        "exact_head": exact_head,
        "top_clusters": top_clusters,
        "nll": avg_nll,
        "bpb": bpb,
        "acc_pct": 100.0 * correct / max(n_pred, 1),
        "target_in_tree_pct": 100.0 * target_in_tree / max(n_pred, 1),
        "util_pct": util,
        "dead": dead,
        "kb_per_tok": kb_tok,
        "ms_per_tok": (dt * 1000.0) / max(n_pred, 1),
    }


def evaluate_tree_vs_exact_recall(
    model: DrishiV4MappedModel,
    data: np.memmap,
    segments: List[Tuple[int, int]],
    active_k: int,
    use_lite_head: bool,
    top_clusters: int = 4,
    bytes_per_tok: float = 4.0,
) -> dict:
    """Single-pass honest exact-vs-tree recall measurement on identical hidden states."""
    h = model.hdr
    eng = DrishiV4Engine(model)
    n_pred = 0

    exact_nll = 0.0
    tree_nll = 0.0
    target_covered = 0
    top1_match = 0
    top5_in_tree = 0
    bw_tree_sum = 0
    bw_exact_sum = 0

    for s, e in segments:
        eng.reset()
        toks = data[s:e]
        for t in range(len(toks) - 1):
            tok = int(toks[t])
            tgt = int(toks[t + 1])

            if eng.prev_was_eos:
                eng._reset_doc()
            x_curr = model.get_emb_row(tok)
            inv_sqrt_k = np.float32(1.0 / np.sqrt(float(active_k)))
            sparse_b = 0
            attn_b = 0
            kv_b = 0

            for l in range(h.L):
                slot = model.layer_to_attn.get(l, -1)
                if slot >= 0:
                    x_curr, kv_one = eng._local_mqa_step(x_curr, slot)
                    attn_b += model.lo.attn_layer_bytes
                    kv_b += kv_one
                s_l = eng.state[l]
                s0, s1 = s_l[0::2], s_l[1::2]
                r0 = s0 * model.mixer_cos - s1 * model.mixer_sin
                r1 = s0 * model.mixer_sin + s1 * model.mixer_cos
                s_new = np.empty_like(s_l)
                s_new[0::2] = model.lam[l] * r0 + model.one_m_lam[l] * x_curr[0::2]
                s_new[1::2] = model.lam[l] * r1 + model.one_m_lam[l] * x_curr[1::2]
                eng.state[l] = s_new
                s_tilde = weightless_rmsnorm(s_new - model.mu[l])
                dots_all = np.einsum("d,kdb->kb", s_tilde, model.compass_T[l, :active_k])
                bits_all = (dots_all > model.tau[l, :active_k]).astype(np.uint32)
                idx_l = np.sum(bits_all << eng.bit_shifts[None, :], axis=-1)
                acc = np.zeros(h.d, dtype=np.float32)
                for k in range(active_k):
                    U, VT = model.get_block(l, k, int(idx_l[k]))
                    sparse_b += model.lo.block_bytes
                    acc += silu(U @ s_tilde) @ VT
                g = sigmoid(model.w_gate[l] * s_tilde + model.b_gate[l])
                dx = silu(acc * inv_sqrt_k) * g
                x_curr = x_curr + model.gamma[l] * weightless_rmsnorm(dx)

            xf = weighted_rmsnorm(x_curr, model.norm_final_w)
            e_logits, eb, _ = eng.score_head(xf, use_lite_head=use_lite_head, exact_head=True)
            t_logits, tb, mask = eng.score_head(
                xf, use_lite_head=use_lite_head, exact_head=False, top_clusters=top_clusters
            )
            assert mask is not None
            bw_exact_sum += sparse_b + attn_b + kv_b + eb
            bw_tree_sum += sparse_b + attn_b + kv_b + tb

            eng.rope_pos += 1
            eng.prev_was_eos = (tok == h.eos_id)

            e64 = e_logits.astype(np.float64)
            em = float(np.max(e64))
            elz = em + math.log(float(np.sum(np.exp(e64 - em))))
            exact_nll += -(float(e64[tgt]) - elz)

            e_top5 = np.argpartition(e_logits, -5)[-5:]
            e_top1 = int(np.argmax(e_logits))
            if int(np.argmax(t_logits)) == e_top1:
                top1_match += 1
            top5_in_tree += int(np.sum(mask[e_top5]))
            if mask[tgt]:
                target_covered += 1
                t64 = np.where(mask, t_logits.astype(np.float64), -np.inf)
                tm = float(np.max(t64))
                tlz = tm + math.log(float(np.sum(np.exp(np.where(mask, t64 - tm, -np.inf)))))
                tree_nll += -(float(t64[tgt]) - tlz)
            else:
                tree_nll += 20.0
            n_pred += 1

    denom = max(n_pred, 1) * math.log(2.0) * bytes_per_tok
    return {
        "mode": mode_name(active_k, use_lite_head),
        "top_clusters": top_clusters,
        "exact_bpb": exact_nll / denom,
        "tree_bpb": tree_nll / denom,
        "target_cov_pct": 100.0 * target_covered / max(n_pred, 1),
        "top1_match_pct": 100.0 * top1_match / max(n_pred, 1),
        "top5_recall_pct": 100.0 * top5_in_tree / max(n_pred * 5, 1),
        "exact_kb_tok": (bw_exact_sum / max(n_pred, 1)) / 1024.0,
        "tree_kb_tok": (bw_tree_sum / max(n_pred, 1)) / 1024.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Drishi v0.6 シ diagnostics & head-tree recall audit")
    parser.add_argument("model", help="Path to .drishi (v5 or legacy v4) checkpoint")
    parser.add_argument("--data", required=True, help="Path to val.bin (uint16 memmap)")
    parser.add_argument("--meta", default=None, help="Optional meta.json for exact bytes_per_tok")
    parser.add_argument("--eval-suite", default=None, help="Optional eval_suite.json stratified slice")
    parser.add_argument("--max-tokens", type=int, default=512, help="Tokens when --eval-suite is not set")
    parser.add_argument("--modes", default="lite,core,deep,cutie", help="Comma-separated modes")
    parser.add_argument("--head", choices=["exact", "tree"], default="exact", help="Default head mode (exact)")
    parser.add_argument("--top-clusters", type=int, default=4, help="Cold clusters scored per token for tree head")
    parser.add_argument("--exact-head", action="store_true", help="Alias for --head exact")
    parser.add_argument("--recall-check", action="store_true", help="Measure exact-vs-tree recall")
    args = parser.parse_args()

    data, segs, suite_bpt = _load_segments(args.data, args.eval_suite, args.max_tokens)
    bpt = suite_bpt if suite_bpt is not None else 4.0
    if args.meta:
        with open(args.meta, "r", encoding="utf-8") as f:
            bpt = float(json.load(f)["val"]["bytes_per_tok"])

    exact_head = True if args.exact_head else (args.head == "exact")
    n_tok = sum(e - s for s, e in segs)

    with DrishiV4MappedModel(args.model) as model:
        h = model.hdr
        ver_tag = f"DRSH v{h.version}" + (" (legacy)" if h.version == 4 else "")
        print(f"=== Drishi v0.6 シ Diagnostics: {args.model} [{ver_tag}] ===")
        print(
            f"Config: V={h.vocab} d={h.d} L={h.L} B={h.B} ({model.lo.num_blocks} blks/bank) "
            f"K_max={h.K_max} m={h.m} d_lite={h.d_lite} gs={h.group_size} | "
            f"size={model.lo.total_bytes/(1024*1024):.2f} MB | tokhash={format_tok_hash64(h.tok_sha256_prefix)}"
        )
        print(
            f"Heads : full={'int8' if h.head_full_is_int8 else 'int4'} "
            f"lite={'int8' if h.head_lite_is_int8 else 'int4'} "
            f"C={h.n_clusters} hot={h.hot_k} | Attn: layers={h.attn_layers} "
            f"MQA {h.n_q}Q/{h.n_kv}KV W={h.window} wo_int8={h.wo_is_int8} | "
            f"Slice: {len(segs)} segs ({n_tok} toks)\n"
        )

        mode_keys = [m.strip().lower() for m in args.modes.split(",") if m.strip()]
        if args.recall_check:
            print(
                f"{'Mode':<6} | {'C_top':>5} | {'ExactBPB':>8} | {'TreeBPB':>8} | "
                f"{'TgtCov%':>7} | {'Top1%':>6} | {'Top5%':>6} | {'ExactKB':>8} | {'TreeKB':>7}"
            )
            print("-" * 88)
            for mk in mode_keys:
                ak, ul = MODE_PRESETS[mk]
                if ak > h.K_max:
                    continue
                r = evaluate_tree_vs_exact_recall(
                    model, data, segs, ak, ul, top_clusters=args.top_clusters, bytes_per_tok=bpt
                )
                print(
                    f"{r['mode']:<6} | {r['top_clusters']:>5d} | {r['exact_bpb']:>8.3f} | {r['tree_bpb']:>8.3f} | "
                    f"{r['target_cov_pct']:>6.1f}% | {r['top1_match_pct']:>5.1f}% | {r['top5_recall_pct']:>5.1f}% | "
                    f"{r['exact_kb_tok']:>8.1f} | {r['tree_kb_tok']:>7.1f}"
                )
        else:
            print(
                f"{'Mode':<6} | {'Head':<5} | {'NLL':>7} | {'BPB':>6} | {'Acc%':>6} | "
                f"{'Cov%':>6} | {'Util%':>6} | {'Dead':>5} | {'KB/tok':>7} | {'ms/tok':>6}"
            )
            print("-" * 84)
            for mk in mode_keys:
                ak, ul = MODE_PRESETS[mk]
                if ak > h.K_max:
                    continue
                r = evaluate_mode(
                    model, data, segs, ak, ul,
                    top_clusters=args.top_clusters, exact_head=exact_head, bytes_per_tok=bpt,
                )
                hd = "exact" if exact_head else f"t={args.top_clusters}"
                print(
                    f"{r['mode']:<6} | {hd:<5} | {r['nll']:>7.4f} | {r['bpb']:>6.3f} | "
                    f"{r['acc_pct']:>5.1f}% | {r['target_in_tree_pct']:>5.1f}% | "
                    f"{r['util_pct']:>5.1f}% | {r['dead']:>5d} | {r['kb_per_tok']:>7.1f} | {r['ms_per_tok']:>6.1f}"
                )


if __name__ == "__main__":
    main()
