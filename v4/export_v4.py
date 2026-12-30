#!/usr/bin/env python3
"""Export Drishi v0.6 シ checkpoints (.pt or .npz) to 64-byte aligned .drishi v5 binary.

Features:
  - DRSH v5 128-byte header carrying explicit head_full_dtype, head_lite_dtype, and
    64-bit SHA-256 prefix of tokenizer.json (so mismatched tokenizers fail loudly).
  - Symmetric per-row INT8 by default for both W_head_full (tied emb) and W_head_lite
    (logs INT4 gs=64 vs INT8 gs=64 vs INT8 per-row reconstruction error).
  - Balanced MIPS-aware K-Means + always-scored Hot-K bucket for optional --head tree.
  - Group-wise symmetric INT4 (default gs=64) with FP16 scales for sparse micro-blocks,
    centroids, proj_lite, and attention projections (with auto Wo INT8 sensitivity check).
  - Default output path: drishi_v06.drishi (never overwrites frozen drishi_v04_int4.drishi).
  - Optional --verify-against-ckpt (runs on Colab / where PyTorch is installed): honest
    raw-FP32 PyTorch vs exported .drishi quantization gate reporting BPB delta, Top-1/Top-5
    agreement, and backbone routing flip% across K={2, 4, 8, 16}.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from format_v4 import (
    FLAG_ATTN_INT8,
    FLAG_HEAD_FULL_INT8,
    FLAG_HEAD_LITE_INT8,
    FLAG_WO_INT8,
    HEAD_DTYPE_INT4_GS,
    HEAD_DTYPE_INT8_ROW,
    KV_DTYPE_FP16,
    KV_DTYPE_FP32,
    MAGIC,
    VERSION_V4,
    VERSION_V5,
    DrishiV4Header,
    DrishiV4Layout,
    align64,
    compute_tokenizer_hash64,
    dequantize_int4_grouped,
    dequantize_int8_grouped,
    dequantize_int8_rowwise,
    format_tok_hash64,
    pack_compass_bits,
    quantize_int4_grouped,
    quantize_int8_grouped,
    quantize_int8_rowwise,
)


def _pad64(f, raw_bytes: int) -> None:
    pad = align64(raw_bytes) - raw_bytes
    if pad > 0:
        f.write(b"\x00" * pad)


def _load_state_and_cfg(ckpt_path: str) -> Tuple[dict, Dict[str, np.ndarray], int]:
    ext = os.path.splitext(ckpt_path)[1].lower()
    if ext == ".npz":
        data = np.load(ckpt_path, allow_pickle=False)
        cfg = json.loads(str(data["__cfg_json__"].item()))
        step = int(data["__step__"].item()) if "__step__" in data else 0
        state = {k: data[k].astype(np.float32) for k in data.files if not k.startswith("__")}
        return cfg, state, step

    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "model" in ckpt and "cfg" in ckpt:
        raw_sd = ckpt["model"]
        cfg = ckpt["cfg"]
        step = int(ckpt.get("step", 0))
    else:
        raise ValueError("Unsupported .pt checkpoint format; expected dict with 'model' and 'cfg'")

    def to_np(name: str) -> np.ndarray:
        return raw_sd[name].detach().cpu().float().numpy()

    L = int(cfg["L"])
    K_max = int(cfg["K_max"])
    if "blocks" in raw_sd:
        blocks_np = to_np("blocks")
    else:
        blocks_np = np.stack(
            [[to_np(f"banks.{l * K_max + k}") for k in range(K_max)] for l in range(L)],
            axis=0,
        )

    state: Dict[str, np.ndarray] = {
        "compass": to_np("compass"),
        "mu": to_np("mu"),
        "tau": to_np("tau"),
        "emb": to_np("emb"),
        "proj_lite": to_np("proj_lite"),
        "w_head_lite": to_np("w_head_lite"),
        "w_decay": to_np("w_decay"),
        "w_gate": to_np("w_gate"),
        "b_gate": to_np("b_gate"),
        "gamma": to_np("gamma"),
        "norm_final_w": to_np("norm_final_w"),
        "blocks": blocks_np,
    }
    attn_mask = int(cfg["attn_mask"])
    n_attn = sum(1 for l in range(L) if (attn_mask >> l) & 1)
    for i in range(n_attn):
        pfx = f"attn_blocks.{i}."
        state[f"attn.{i}.norm_w"] = to_np(pfx + "norm_w")
        state[f"attn.{i}.q_norm_w"] = to_np(pfx + "q_norm_w")
        state[f"attn.{i}.k_norm_w"] = to_np(pfx + "k_norm_w")
        state[f"attn.{i}.gamma_attn"] = to_np(pfx + "gamma_attn")
        state[f"attn.{i}.wq"] = to_np(pfx + "wq.weight")
        state[f"attn.{i}.wk"] = to_np(pfx + "wk.weight")
        state[f"attn.{i}.wv"] = to_np(pfx + "wv.weight")
        state[f"attn.{i}.wo"] = to_np(pfx + "wo.weight")
    return cfg, state, step


def _balanced_mips_kmeans(
    weights: np.ndarray,
    n_clusters: int,
    n_iters: int = 12,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Capacity-balanced MIPS-aware K-Means over cold token vectors [M, d]."""
    M, d = weights.shape
    if n_clusters <= 0 or n_clusters > M:
        raise ValueError(f"n_clusters={n_clusters} must be in [1, {M}]")

    rng = np.random.default_rng(seed)
    w = weights.astype(np.float32)

    norms_sq = np.sum(w * w, axis=1, keepdims=True)
    max_norm_sq = float(np.max(norms_sq)) + 1e-6
    extra = np.sqrt(np.maximum(max_norm_sq - norms_sq, 0.0)).astype(np.float32)
    wa = np.concatenate([w, extra], axis=1)

    sub_n = min(M, max(n_clusters * 8, 2048))
    init_pool = rng.choice(M, size=sub_n, replace=False) if M > sub_n else np.arange(M)
    centers = np.empty((n_clusters, d + 1), dtype=np.float32)
    first = int(init_pool[rng.integers(0, len(init_pool))])
    centers[0] = wa[first]
    pool_wa = wa[init_pool]
    min_d2 = np.sum((pool_wa - centers[0]) ** 2, axis=1)
    for c in range(1, n_clusters):
        s = float(np.sum(min_d2))
        if s <= 1e-12:
            pick = int(rng.integers(0, len(init_pool)))
        else:
            probs = min_d2 / s
            pick = int(rng.choice(len(init_pool), p=probs))
        centers[c] = pool_wa[pick]
        d2 = np.sum((pool_wa - centers[c]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)

    wa_n2 = np.sum(wa * wa, axis=1, keepdims=True)
    labels = np.zeros(M, dtype=np.int32)

    cap_hi = (M + n_clusters - 1) // n_clusters
    cap_lo = M // n_clusters

    for it in range(n_iters):
        c_n2 = np.sum(centers * centers, axis=1, keepdims=True).T
        dists = np.maximum(wa_n2 + c_n2 - 2.0 * (wa @ centers.T), 0.0)

        if it < n_iters - 1:
            labels = np.argmin(dists, axis=1).astype(np.int32)
        else:
            top2_idx = np.argpartition(dists, kth=1, axis=1)[:, :2]
            d0 = dists[np.arange(M), top2_idx[:, 0]]
            d1 = dists[np.arange(M), top2_idx[:, 1]]
            regret = np.abs(d1 - d0)
            visit_order = np.argsort(-regret)

            counts = np.zeros(n_clusters, dtype=np.int32)
            labels = np.full(M, -1, dtype=np.int32)
            rem = M - cap_lo * n_clusters
            overflow_used = 0
            for idx in visit_order:
                row_d = dists[idx]
                if overflow_used < rem:
                    masked = np.where(counts < cap_hi, row_d, np.inf)
                else:
                    masked = np.where(counts < cap_lo, row_d, np.inf)
                c = int(np.argmin(masked))
                labels[idx] = c
                counts[c] += 1
                if counts[c] == cap_hi and cap_hi > cap_lo:
                    overflow_used += 1

        new_centers = np.zeros_like(centers)
        counts = np.bincount(labels, minlength=n_clusters)
        for c in range(n_clusters):
            if counts[c] > 0:
                new_centers[c] = wa[labels == c].mean(axis=0)
            else:
                new_centers[c] = wa[rng.integers(0, M)]
        centers = new_centers

    centroids = np.empty((n_clusters, d), dtype=np.float32)
    counts = np.bincount(labels, minlength=n_clusters)
    for c in range(n_clusters):
        centroids[c] = w[labels == c].mean(axis=0) if counts[c] > 0 else 0.0
    return labels, centroids


def build_cluster_layout(
    weights: np.ndarray,
    hot_ids: np.ndarray,
    n_clusters: int,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    V, d = weights.shape
    hot_k = int(hot_ids.shape[0])
    is_hot = np.zeros(V, dtype=bool)
    is_hot[hot_ids] = True
    cold_ids = np.nonzero(~is_hot)[0].astype(np.int32)

    cold_w = weights[cold_ids]
    labels, centroids = _balanced_mips_kmeans(cold_w, n_clusters=n_clusters, seed=seed)

    order = np.argsort(labels, kind="stable")
    sorted_labels = labels[order]
    sorted_cold_ids = cold_ids[order]

    counts = np.bincount(sorted_labels, minlength=n_clusters).astype(np.uint32)
    offsets = np.empty(n_clusters + 1, dtype=np.uint32)
    offsets[0] = np.uint32(hot_k)
    offsets[1:] = np.uint32(hot_k) + np.cumsum(counts, dtype=np.uint32)
    assert int(offsets[-1]) == V, f"Cluster offset end {offsets[-1]} != vocab {V}"

    row_to_tok = np.concatenate([hot_ids.astype(np.uint16), sorted_cold_ids.astype(np.uint16)])
    tok_to_row = np.empty(V, dtype=np.uint16)
    tok_to_row[row_to_tok] = np.arange(V, dtype=np.uint16)
    reordered_w = weights[row_to_tok].astype(np.float32)

    return reordered_w, centroids, tok_to_row, row_to_tok, offsets


def quant_error_metrics(w: np.ndarray, w_hat: np.ndarray) -> Tuple[float, float]:
    wf = w.astype(np.float64).ravel()
    wh = w_hat.astype(np.float64).ravel()
    rel = float(np.linalg.norm(wf - wh) / (np.linalg.norm(wf) + 1e-12))
    cos = float(np.dot(wf, wh) / ((np.linalg.norm(wf) * np.linalg.norm(wh)) + 1e-12))
    return rel, cos


def _load_drishi_into_torch_model(drishi_path: str, device):
    """Reconstruct exact dequantized .drishi (v5 or legacy v4) weights inside a PyTorch DrishiV4."""
    import torch
    from model_v4 import DrishiV4, DrishiV4Config
    from format_v4 import DrishiV4MappedModel

    with DrishiV4MappedModel(drishi_path) as m:
        h = m.hdr
        gs = h.group_size
        cfg = DrishiV4Config(
            vocab=h.vocab, d=h.d, L=h.L, B=h.B, K_max=h.K_max, m=h.m, d_lite=h.d_lite,
            n_q=h.n_q, n_kv=h.n_kv, window=h.window, attn_mask=h.attn_mask,
            attn_windows=h.attn_windows,
            n_clusters=h.n_clusters, hot_k=h.hot_k, group_size=gs,
            eos_id=h.eos_id, pad_id=h.pad_id, dropout=0.0,
        )
        em = DrishiV4(cfg).to(device)
        with torch.no_grad():
            em.compass.copy_(torch.from_numpy(np.array(m.compass, copy=True)).to(device))
            em.mu.copy_(torch.from_numpy(np.array(m.mu, copy=True)).to(device))
            em.tau.copy_(torch.from_numpy(np.array(m.tau, copy=True)).to(device))
            em.w_decay.copy_(torch.from_numpy(np.array(m.w_decay, copy=True)).to(device))
            em.w_gate.copy_(torch.from_numpy(np.array(m.w_gate, copy=True)).to(device))
            em.b_gate.copy_(torch.from_numpy(np.array(m.b_gate, copy=True)).to(device))
            em.gamma.copy_(torch.from_numpy(np.array(m.gamma, copy=True)).to(device))
            em.norm_final_w.copy_(torch.from_numpy(np.array(m.norm_final_w, copy=True)).to(device))

            if h.head_full_is_int8:
                wf = dequantize_int8_rowwise(m.w_head_full_p, m.w_head_full_s)
            else:
                wf = dequantize_int4_grouped(m.w_head_full_p, m.w_head_full_s, gs)
            wf = wf[np.asarray(m.full_tok_to_row, dtype=np.int64)]
            em.emb.copy_(torch.from_numpy(np.ascontiguousarray(wf)).to(device))
            del wf

            if h.head_lite_is_int8:
                wl = dequantize_int8_rowwise(m.w_head_lite_p, m.w_head_lite_s)
            else:
                wl = dequantize_int4_grouped(m.w_head_lite_p, m.w_head_lite_s, gs)
            wl = wl[np.asarray(m.lite_tok_to_row, dtype=np.int64)]
            em.w_head_lite.copy_(torch.from_numpy(np.ascontiguousarray(wl)).to(device))
            del wl

            pl = dequantize_int4_grouped(m.proj_lite_p, m.proj_lite_s, gs)
            em.proj_lite.copy_(torch.from_numpy(np.ascontiguousarray(pl)).to(device))
            del pl

            for i in range(h.n_attn):
                ab = em.attn_blocks[i]
                ab.norm_w.copy_(torch.from_numpy(np.array(m.attn_norm_w[i], copy=True)).to(device))
                ab.q_norm_w.copy_(torch.from_numpy(np.array(m.q_norm_w[i], copy=True)).to(device))
                ab.k_norm_w.copy_(torch.from_numpy(np.array(m.k_norm_w[i], copy=True)).to(device))
                ab.gamma_attn.copy_(torch.from_numpy(np.array(m.gamma_attn[i], copy=True)).to(device))
                wq, wk, wv, wo = m.get_attn_layer_f32(i)
                ab.wq.weight.copy_(torch.from_numpy(np.ascontiguousarray(wq)).to(device))
                ab.wk.weight.copy_(torch.from_numpy(np.ascontiguousarray(wk)).to(device))
                ab.wv.weight.copy_(torch.from_numpy(np.ascontiguousarray(wv)).to(device))
                ab.wo.weight.copy_(torch.from_numpy(np.ascontiguousarray(wo)).to(device))

            # Vectorized bulk block dequantization straight from mmap (fast!)
            num_blocks = m.lo.num_blocks
            hp = m.lo.half_block_packed
            hs = m.lo.half_block_scales
            blk_bytes = m.lo.block_bytes
            raw_blks = np.frombuffer(
                m._mm, dtype=np.uint8, count=m.lo.blocks_raw_bytes, offset=m.lo.off_blocks
            ).reshape(h.L, h.K_max, num_blocks, blk_bytes)
            for l in range(h.L):
                for k in range(h.K_max):
                    bk_raw = raw_blks[l, k]
                    u_p = np.ascontiguousarray(bk_raw[:, :hp]).reshape(num_blocks, h.m, h.d // 2)
                    u_s = np.ascontiguousarray(bk_raw[:, hp : hp + hs]).view("<f2").reshape(num_blocks, h.m, h.d // gs)
                    v_off = hp + hs
                    v_p = np.ascontiguousarray(bk_raw[:, v_off : v_off + hp]).reshape(num_blocks, h.m, h.d // 2)
                    v_s = np.ascontiguousarray(bk_raw[:, v_off + hp : v_off + hp + hs]).view("<f2").reshape(num_blocks, h.m, h.d // gs)
                    u_f = dequantize_int4_grouped(u_p, u_s, gs)
                    v_f = dequantize_int4_grouped(v_p, v_s, gs)
                    cat = np.concatenate([u_f, v_f], axis=1)
                    em.banks[l * h.K_max + k].copy_(torch.from_numpy(cat).to(device))
            del bk_raw, u_p, u_s, v_p, v_s, u_f, v_f, cat, raw_blks
        em.eval()
        return em


def verify_fp32_vs_export(
    ckpt_path: str,
    drishi_path: str,
    val_bin_path: str,
    eval_suite_path: Optional[str] = None,
    meta_path: Optional[str] = None,
    max_tokens: int = 0,
) -> Dict[str, dict]:
    """Honest GPU-accelerated gate comparing raw FP32 PyTorch ckpt against exported .drishi binary.

    Cross-checks GPU-dequantized .drishi model against CPU NumPy DrishiV4Engine on the first 32 tokens
    to prove exact equivalence, then evaluates the full stratified slice on GPU in IEEE FP32 (TF32 off).
    """
    import torch
    import torch.nn.functional as F
    from model_v4 import DrishiV4, DrishiV4Config
    from format_v4 import DrishiV4MappedModel
    from infer_v4 import DrishiV4Engine

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = DrishiV4Config(**ckpt["cfg"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prev_tf32 = False
    if device.type == "cuda":
        prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = False

    try:
        pt_model = DrishiV4(cfg).to(device)
        pt_model.load_state_dict(ckpt["model"])
        pt_model.eval()
        exp_model = _load_drishi_into_torch_model(drishi_path, device)

        val_data = np.memmap(val_bin_path, dtype="<u2", mode="r")
        bpt = 4.0
        if meta_path and os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                bpt = float(json.load(f)["val"]["bytes_per_tok"])

        segments: List[Tuple[int, int]] = []
        if eval_suite_path and os.path.exists(eval_suite_path):
            with open(eval_suite_path, "r", encoding="utf-8") as f:
                suite = json.load(f)
            if "val_bytes_per_tok" in suite:
                bpt = float(suite["val_bytes_per_tok"])
            total = 0
            limit = max_tokens if max_tokens > 0 else 10**12
            for seg in suite.get("segments", []):
                s, e = int(seg["start"]), int(seg["end"])
                if e - s < 2:
                    continue
                if total >= limit:
                    break
                e_eff = min(e, s + (limit - total))
                segments.append((s, e_eff))
                total += e_eff - s
        if not segments:
            lim = max_tokens if max_tokens > 0 else 1024
            segments = [(0, min(len(val_data), lim))]

        # Cross-check GPU exp_model against actual mmap DrishiV4Engine on first 32 tokens (Cutie K_max)
        s0, e0 = segments[0]
        chk_toks = np.asarray(val_data[s0 : min(e0, s0 + 32)], dtype=np.int64)
        with DrishiV4MappedModel(drishi_path) as m_chk, torch.no_grad():
            eng_chk = DrishiV4Engine(m_chk)
            x_c = torch.from_numpy(chk_toks[None, :]).to(device)
            xn_c, _ = exp_model.forward_hidden(x_c, active_k=cfg.K_max, collect_stats=False, reset_on_eos=True)
            l_gpu = (xn_c[0] @ exp_model.emb.t()).float().cpu().numpy()
            i_gpu = exp_model.probe_routing(x_c[0], cfg.K_max).permute(1, 0, 2).cpu().numpy()
            max_chk = 0.0
            mis_chk = 0
            for t_i, tok_i in enumerate(chk_toks):
                l_np, i_np, _ = eng_chk.forward_step(int(tok_i), cfg.K_max, use_lite_head=False, exact_head=True)
                max_chk = max(max_chk, float(np.max(np.abs(l_gpu[t_i] - l_np))))
                mis_chk += int(np.sum(i_gpu[t_i] != i_np))
            print(f"[Gate Cross-Check] GPU-dequant vs NumPy mmap (32 toks, Cutie): idx_mismatch={mis_chk} | max_err={max_chk:.3e}")
            assert mis_chk == 0 and max_chk < 1e-3, f"GPU-dequant cross-check failed: mis={mis_chk} err={max_chk}"

        tot_toks = sum(e - s for s, e in segments)
        print(
            f"\n[FP32-vs-Export Gate] {ckpt_path} vs {drishi_path} "
            f"| segments={len(segments)} | tokens={tot_toks} | bpt={bpt:.4f} | device={device} (IEEE FP32)"
        )
        print(f"{'Mode':<6} | {'FP32BPB':>8} | {'ExpBPB':>8} | {'Delta':>8} | {'Top1%':>6} | {'Top5%':>6} | {'Flip%':>6}")
        print("-" * 66)

        results: Dict[str, dict] = {}
        tiers = [
            ("Lite", min(2, cfg.K_max), True),
            ("Core", min(4, cfg.K_max), False),
            ("Deep", min(8, cfg.K_max), False),
            ("Cutie", cfg.K_max, False),
        ]
        for label, ak, is_lite in tiers:
            fp_nll = 0.0
            ex_nll = 0.0
            top1_ok = 0
            top5_ok = 0
            flips = 0
            n_slots = 0
            n_pred = 0

            with torch.no_grad():
                for s, e in segments:
                    toks = np.asarray(val_data[s:e], dtype=np.int64)
                    if len(toks) < 2:
                        continue
                    x_t = torch.from_numpy(toks[:-1][None, :]).to(device)
                    y_t = torch.from_numpy(toks[1:]).to(device)

                    xn_pt, _ = pt_model.forward_hidden(x_t, active_k=ak, collect_stats=False, reset_on_eos=True)
                    h_pt = F.linear(xn_pt[0], pt_model.proj_lite) if is_lite else xn_pt[0]
                    w_pt = pt_model.w_head_lite if is_lite else pt_model.emb

                    xn_ex, _ = exp_model.forward_hidden(x_t, active_k=ak, collect_stats=False, reset_on_eos=True)
                    h_ex = F.linear(xn_ex[0], exp_model.proj_lite) if is_lite else xn_ex[0]
                    w_ex = exp_model.w_head_lite if is_lite else exp_model.emb

                    idx_pt = pt_model.probe_routing(x_t[0], ak)
                    idx_ex = exp_model.probe_routing(x_t[0], ak)
                    flips += int((idx_pt != idx_ex).sum().item())
                    n_slots += int(idx_pt.numel())

                    # Chunked logits on GPU to keep VRAM tiny even on 1,595-tok docs
                    T_p = y_t.shape[0]
                    cs = 512
                    for c0 in range(0, T_p, cs):
                        c1 = min(T_p, c0 + cs)
                        lp = (h_pt[c0:c1] @ w_pt.t()).float()
                        le = (h_ex[c0:c1] @ w_ex.t()).float()
                        yt = y_t[c0:c1]
                        fp_nll += float(F.cross_entropy(lp, yt, reduction="sum").item())
                        ex_nll += float(F.cross_entropy(le, yt, reduction="sum").item())
                        top1_ok += int((lp.argmax(dim=-1) == le.argmax(dim=-1)).sum().item())
                        p5 = lp.topk(5, dim=-1).indices
                        e5 = le.topk(5, dim=-1).indices
                        top5_ok += int((p5.unsqueeze(-1) == e5.unsqueeze(-2)).any(dim=-1).sum().item())
                    n_pred += T_p

            denom = max(n_pred, 1) * math.log(2.0) * bpt
            fp_bpb = fp_nll / denom
            ex_bpb = ex_nll / denom
            d_bpb = ex_bpb - fp_bpb
            t1 = 100.0 * top1_ok / max(n_pred, 1)
            t5 = 100.0 * top5_ok / max(n_pred * 5, 1)
            fl = 100.0 * flips / max(n_slots, 1)
            print(f"{label:<6} | {fp_bpb:>8.4f} | {ex_bpb:>8.4f} | {d_bpb:>+8.4f} | {t1:>5.1f}% | {t5:>5.1f}% | {fl:>5.2f}%")
            results[label.lower()] = {
                "fp32_bpb": fp_bpb,
                "export_bpb": ex_bpb,
                "delta_bpb": d_bpb,
                "top1_pct": t1,
                "top5_pct": t5,
                "flip_pct": fl,
            }
        return results
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def export_v4(
    ckpt_path: str,
    out_path: str,
    token_freq_path: Optional[str] = None,
    tokenizer_path: Optional[str] = None,
    gs: int = 64,
    n_clusters: Optional[int] = None,
    hot_k: Optional[int] = None,
    wo_int8_mode: str = "auto",
    wo_rel_thresh: float = 0.13,
    attn_int8: bool = False,
    head_full_dtype: str = "int8",
    head_lite_dtype: str = "int8",
    kv_dtype: str = "fp32",
    format_version: int = VERSION_V5,
    dump_parity: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, float]:
    t0 = time.perf_counter()
    cfg, state, step = _load_state_and_cfg(ckpt_path)

    vocab = int(cfg["vocab"])
    d = int(cfg["d"])
    L = int(cfg["L"])
    B = int(cfg["B"])
    K_max = int(cfg["K_max"])
    m = int(cfg["m"])
    d_lite = int(cfg["d_lite"])
    n_q = int(cfg["n_q"])
    n_kv = int(cfg["n_kv"])
    window = int(cfg["window"])
    attn_mask = int(cfg["attn_mask"])
    eos_id = int(cfg.get("eos_id", 1))
    pad_id = int(cfg.get("pad_id", 0))
    n_c = int(cfg.get("n_clusters", 256) if n_clusters is None else n_clusters)
    hk = int(cfg.get("hot_k", 256) if hot_k is None else hot_k)
    n_attn = sum(1 for l in range(L) if (attn_mask >> l) & 1)

    if format_version not in (VERSION_V4, VERSION_V5):
        raise ValueError(f"Unsupported format_version={format_version}")

    hf_dt = HEAD_DTYPE_INT8_ROW if head_full_dtype == "int8" else HEAD_DTYPE_INT4_GS
    hl_dt = HEAD_DTYPE_INT8_ROW if head_lite_dtype == "int8" else HEAD_DTYPE_INT4_GS
    kv_dt = KV_DTYPE_FP16 if kv_dtype == "fp16" else KV_DTYPE_FP32
    cfg_aw = cfg.get("attn_windows")
    aw0 = int(cfg_aw[0]) if (cfg_aw and len(cfg_aw) >= 1) else 0
    aw1 = int(cfg_aw[1]) if (cfg_aw and len(cfg_aw) >= 2) else 0
    if format_version == VERSION_V4 and (hf_dt != HEAD_DTYPE_INT4_GS or hl_dt != HEAD_DTYPE_INT4_GS or kv_dt != KV_DTYPE_FP32):
        raise ValueError("Legacy DRSH v4 format only supports INT4 heads and FP32 KV; use format_version=5")
    if format_version == VERSION_V4:
        aw0, aw1 = 0, 0

    tok_hash64 = 0
    n_special_reserve = 5
    if format_version == VERSION_V5:
        if tokenizer_path is None and token_freq_path is not None:
            tok_dir = os.path.dirname(os.path.abspath(token_freq_path))
            for cand_name in ("tokenizer_v08.json", "tokenizer.json"):
                cand_tok = os.path.join(tok_dir, cand_name)
                if os.path.exists(cand_tok):
                    tokenizer_path = cand_tok
                    break
        if tokenizer_path:
            if not os.path.exists(tokenizer_path):
                raise FileNotFoundError(f"Tokenizer file not found: {tokenizer_path}")
            tok_hash64 = compute_tokenizer_hash64(tokenizer_path)
            try:
                with open(tokenizer_path, "r", encoding="utf-8") as tf:
                    tj = json.load(tf)
                n_added = len(tj.get("added_tokens") or [])
                if n_added > 0:
                    n_special_reserve = max(5, min(n_added, 16))
            except Exception:
                pass
            print(f"[Export] Embedded tokenizer hash: {format_tok_hash64(tok_hash64)} ({tokenizer_path}, reserve_specials={n_special_reserve})")
        else:
            print("[Export] Warning: no --tokenizer provided; DRSH v5 tok_sha256_prefix=0")

    # Check Wo quantization sensitivity across attention layers
    wo_errors = []
    for i in range(n_attn):
        wo = state[f"attn.{i}.wo"]
        p4, s4 = quantize_int4_grouped(wo, gs=gs)
        rel4, cos4 = quant_error_metrics(wo, dequantize_int4_grouped(p4, s4, gs=gs))
        q8, s8 = quantize_int8_rowwise(wo)
        rel8, cos8 = quant_error_metrics(wo, dequantize_int8_rowwise(q8, s8))
        wo_errors.append((i, rel4, cos4, rel8, cos8))
        print(
            f"[Export] Wo sensitivity L_slot={i}: "
            f"INT4 rel_err={rel4:.4f} cos={cos4:.5f} | INT8 rel_err={rel8:.4f} cos={cos8:.5f}"
        )

    use_attn_int8 = bool(attn_int8)
    use_wo_int8 = use_attn_int8
    if wo_int8_mode == "always":
        use_wo_int8 = True
    elif (not use_attn_int8) and wo_int8_mode == "auto" and wo_errors:
        max_rel4 = max(e[1] for e in wo_errors)
        if max_rel4 > wo_rel_thresh:
            use_wo_int8 = True
            print(f"[Export] Promoting Wo to INT8 (max INT4 rel_err={max_rel4:.4f} > {wo_rel_thresh})")

    flags = 0
    if use_attn_int8:
        flags |= FLAG_ATTN_INT8 | FLAG_WO_INT8
        print("[Export] Promoting ALL local MQA projections (wq, wk, wv, wo) to per-row INT8 (+~0.17 MB)")
    elif use_wo_int8:
        flags |= FLAG_WO_INT8
    if hf_dt == HEAD_DTYPE_INT8_ROW:
        flags |= FLAG_HEAD_FULL_INT8
    if hl_dt == HEAD_DTYPE_INT8_ROW:
        flags |= FLAG_HEAD_LITE_INT8

    # Hot-K token selection
    if token_freq_path and os.path.exists(token_freq_path):
        freq = np.load(token_freq_path)
        assert freq.shape[0] == vocab, f"token_freq len {freq.shape[0]} != vocab {vocab}"
        scores = freq.astype(np.float64).copy()
        for sid in range(min(n_special_reserve, vocab)):
            scores[sid] = float(np.max(scores)) + 1e9 - sid
        hot_ids = np.argsort(-scores)[:hk].astype(np.int32)
        cov = 100.0 * float(np.sum(freq[hot_ids])) / max(int(np.sum(freq)), 1)
        print(f"[Export] Hot-{hk} bucket from {token_freq_path}: covers {cov:.2f}% of train tokens")
    else:
        emb_norms = np.linalg.norm(state["emb"], axis=1)
        scores = emb_norms.copy()
        for sid in range(min(n_special_reserve, vocab)):
            scores[sid] = float(np.max(scores)) + 1e6 - sid
        hot_ids = np.argsort(-scores)[:hk].astype(np.int32)
        print(f"[Export] Hot-{hk} bucket fallback (specials + top embedding norms)")

    print(f"[Export] Building balanced MIPS clusters (C={n_c}, hot_k={hk}) for Full (d={d}) & Lite (d={d_lite})...")
    wf_re, cf_f32, f_t2r, f_r2t, f_off = build_cluster_layout(state["emb"], hot_ids, n_c, seed=seed)
    wl_re, cl_f32, l_t2r, l_r2t, l_off = build_cluster_layout(state["w_head_lite"], hot_ids, n_c, seed=seed + 1)

    hdr = DrishiV4Header(
        magic=MAGIC,
        version=format_version,
        vocab=vocab,
        d=d,
        L=L,
        B=B,
        K_max=K_max,
        m=m,
        d_lite=d_lite,
        n_q=n_q,
        n_kv=n_kv,
        window=window,
        attn_mask=attn_mask,
        n_clusters=n_c,
        hot_k=hk,
        group_size=gs,
        flags=flags,
        eos_id=eos_id,
        pad_id=pad_id,
        step=step,
        tok_sha256_prefix=tok_hash64,
        head_full_dtype=hf_dt,
        head_lite_dtype=hl_dt,
        attn_window_slot0=aw0,
        attn_window_slot1=aw1,
        kv_dtype=kv_dt,
    )
    lo = DrishiV4Layout.from_header(hdr)

    # Diagnostic comparison of INT4 gs=64 vs INT8 gs=64 vs INT8 per-row on W_head_full & W_head_lite
    wf_p4, wf_s4 = quantize_int4_grouped(wf_re, gs=gs)
    f4_rel, f4_cos = quant_error_metrics(wf_re, dequantize_int4_grouped(wf_p4, wf_s4, gs=gs))
    wf_q8g, wf_s8g = quantize_int8_grouped(wf_re, gs=gs)
    f8g_rel, f8g_cos = quant_error_metrics(wf_re, dequantize_int8_grouped(wf_q8g, wf_s8g, gs=gs))
    wf_q8r, wf_s8r = quantize_int8_rowwise(wf_re)
    f8r_rel, f8r_cos = quant_error_metrics(wf_re, dequantize_int8_rowwise(wf_q8r, wf_s8r))
    print(
        f"[Export] W_head_full audit: INT4(gs={gs}) rel={f4_rel:.4f} cos={f4_cos:.5f} | "
        f"INT8(gs={gs}) rel={f8g_rel:.4f} cos={f8g_cos:.5f} | "
        f"INT8(row) rel={f8r_rel:.4f} cos={f8r_cos:.5f} -> using {head_full_dtype.upper()}"
    )
    del wf_q8g, wf_s8g

    wl_p4, wl_s4 = quantize_int4_grouped(wl_re, gs=gs)
    l4_rel, l4_cos = quant_error_metrics(wl_re, dequantize_int4_grouped(wl_p4, wl_s4, gs=gs))
    wl_q8r, wl_s8r = quantize_int8_rowwise(wl_re)
    l8r_rel, l8r_cos = quant_error_metrics(wl_re, dequantize_int8_rowwise(wl_q8r, wl_s8r))
    print(
        f"[Export] W_head_lite audit: INT4(gs={gs}) rel={l4_rel:.4f} cos={l4_cos:.5f} | "
        f"INT8(row) rel={l8r_rel:.4f} cos={l8r_cos:.5f} -> using {head_lite_dtype.upper()}"
    )

    if hf_dt == HEAD_DTYPE_INT8_ROW:
        wf_p, wf_s, emb_rel = wf_q8r, wf_s8r, f8r_rel
        del wf_p4, wf_s4
    else:
        wf_p, wf_s, emb_rel = wf_p4, wf_s4, f4_rel
        del wf_q8r, wf_s8r

    if hl_dt == HEAD_DTYPE_INT8_ROW:
        wl_p, wl_s, lite_rel = wl_q8r, wl_s8r, l8r_rel
        del wl_p4, wl_s4
    else:
        wl_p, wl_s, lite_rel = wl_p4, wl_s4, l4_rel
        del wl_q8r, wl_s8r

    cf_p, cf_s = quantize_int4_grouped(cf_f32, gs=gs)
    cl_p, cl_s = quantize_int4_grouped(cl_f32, gs=gs)
    pl_p, pl_s = quantize_int4_grouped(state["proj_lite"], gs=gs)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        # 0. Header (128 B for v5, 64 B for legacy v4)
        hdr_bytes = hdr.pack()
        assert len(hdr_bytes) == hdr.header_bytes
        f.write(hdr_bytes)

        # 1. Compasses
        c_packed = pack_compass_bits(state["compass"])
        assert c_packed.nbytes == lo.compass_raw_bytes
        f.write(c_packed.tobytes())
        _pad64(f, lo.compass_raw_bytes)

        # 2. Running stats (FP32)
        f.write(state["mu"].astype("<f4").tobytes())
        f.write(state["tau"].astype("<f4").tobytes())
        _pad64(f, lo.stats_raw_bytes)

        # 3. Dense 1D (FP16)
        dense_parts = [
            state["w_decay"].astype("<f2"),
            state["w_gate"].astype("<f2"),
            state["b_gate"].astype("<f2"),
            state["gamma"].astype("<f2"),
        ]
        if n_attn > 0:
            dense_parts.append(np.stack([state[f"attn.{i}.gamma_attn"] for i in range(n_attn)]).astype("<f2"))
            dense_parts.append(np.stack([state[f"attn.{i}.norm_w"] for i in range(n_attn)]).astype("<f2"))
            dense_parts.append(np.stack([state[f"attn.{i}.q_norm_w"] for i in range(n_attn)]).astype("<f2"))
            dense_parts.append(np.stack([state[f"attn.{i}.k_norm_w"] for i in range(n_attn)]).astype("<f2"))
        dense_parts.append(state["norm_final_w"].astype("<f2"))
        dense_bytes = b"".join(p.tobytes() for p in dense_parts)
        assert len(dense_bytes) == lo.dense_raw_bytes, f"dense mismatch {len(dense_bytes)} vs {lo.dense_raw_bytes}"
        f.write(dense_bytes)
        _pad64(f, lo.dense_raw_bytes)

        # 4. Cluster tables
        tab_bytes = (
            f_t2r.astype("<u2").tobytes()
            + f_r2t.astype("<u2").tobytes()
            + f_off.astype("<u4").tobytes()
            + l_t2r.astype("<u2").tobytes()
            + l_r2t.astype("<u2").tobytes()
            + l_off.astype("<u4").tobytes()
        )
        assert len(tab_bytes) == lo.tables_raw_bytes
        f.write(tab_bytes)
        _pad64(f, lo.tables_raw_bytes)

        # 5. Heads
        heads_bytes = b"".join(
            x.tobytes()
            for x in (wf_p, wf_s, cf_p, cf_s, wl_p, wl_s, cl_p, cl_s, pl_p, pl_s)
        )
        assert len(heads_bytes) == lo.heads_raw_bytes
        f.write(heads_bytes)
        _pad64(f, lo.heads_raw_bytes)

        # 6. Local attention weights
        attn_chunks = []
        for i in range(n_attn):
            if use_attn_int8:
                wq_p, wq_s = quantize_int8_rowwise(state[f"attn.{i}.wq"])
                wk_p, wk_s = quantize_int8_rowwise(state[f"attn.{i}.wk"])
                wv_p, wv_s = quantize_int8_rowwise(state[f"attn.{i}.wv"])
                wo_p, wo_s = quantize_int8_rowwise(state[f"attn.{i}.wo"])
            else:
                wq_p, wq_s = quantize_int4_grouped(state[f"attn.{i}.wq"], gs=gs)
                wk_p, wk_s = quantize_int4_grouped(state[f"attn.{i}.wk"], gs=gs)
                wv_p, wv_s = quantize_int4_grouped(state[f"attn.{i}.wv"], gs=gs)
                if use_wo_int8:
                    wo_p, wo_s = quantize_int8_rowwise(state[f"attn.{i}.wo"])
                else:
                    wo_p, wo_s = quantize_int4_grouped(state[f"attn.{i}.wo"], gs=gs)
            attn_chunks.extend([wq_p.tobytes(), wq_s.tobytes(), wk_p.tobytes(), wk_s.tobytes(),
                                wv_p.tobytes(), wv_s.tobytes(), wo_p.tobytes(), wo_s.tobytes()])
        attn_bytes = b"".join(attn_chunks)
        assert len(attn_bytes) == lo.attn_raw_bytes
        f.write(attn_bytes)
        _pad64(f, lo.attn_raw_bytes)

        # 7. Sparse blocks
        blocks = state["blocks"]
        written_blk_bytes = 0
        sample_rel_errs = []
        for l in range(L):
            for k in range(K_max):
                bk = blocks[l, k]
                U_blk = bk[:, :m, :]
                VT_blk = bk[:, m:, :]
                up, us = quantize_int4_grouped(U_blk, gs=gs)
                vp, vs = quantize_int4_grouped(VT_blk, gs=gs)
                if l == 0 and k == 0:
                    sample_rel_errs.append(quant_error_metrics(U_blk[0], dequantize_int4_grouped(up[0], us[0], gs=gs))[0])
                    sample_rel_errs.append(quant_error_metrics(VT_blk[0], dequantize_int4_grouped(vp[0], vs[0], gs=gs))[0])
                for bi in range(lo.num_blocks):
                    f.write(up[bi].tobytes())
                    f.write(us[bi].tobytes())
                    f.write(vp[bi].tobytes())
                    f.write(vs[bi].tobytes())
                    written_blk_bytes += lo.block_bytes
        assert written_blk_bytes == lo.blocks_raw_bytes

    actual_sz = os.path.getsize(out_path)
    assert actual_sz == lo.total_bytes, f"File size {actual_sz} != layout {lo.total_bytes}"

    dt = time.perf_counter() - t0
    print(
        f"[Export] Drishi v0.6 シ Done! {out_path} (DRSH v{format_version}, {actual_sz / (1024*1024):.2f} MB) in {dt:.1f}s\n"
        f"         blocks={lo.blocks_raw_bytes/(1024*1024):.2f} MB | "
        f"heads={lo.heads_raw_bytes/(1024*1024):.2f} MB (full={head_full_dtype}, lite={head_lite_dtype}) | "
        f"attn={lo.attn_raw_bytes/1024:.1f} KB (attn_int8={use_attn_int8}, wo_int8={use_wo_int8}) | "
        f"tables={lo.tables_raw_bytes/1024:.1f} KB | "
        f"compass={lo.compass_raw_bytes/1024:.1f} KB"
    )
    if sample_rel_errs:
        print(f"         sample sparse block INT4 rel_err: U={sample_rel_errs[0]:.4f}, VT={sample_rel_errs[1]:.4f}")

    if dump_parity:
        _write_parity_dump(out_path, dump_parity)

    return {
        "total_bytes": float(actual_sz),
        "wo_int8": float(use_wo_int8),
        "emb_rel_err": emb_rel,
        "lite_rel_err": lite_rel,
    }


def _write_parity_dump(drishi_path: str, parity_path: str) -> None:
    """Write DPR4 cross-runtime parity reference directly from exported .drishi mmap reader
    (verifies Python NumPy vs C++ NEON runner exact agreement on the exported weights).
    """
    from infer_v4 import DrishiV4Engine
    from format_v4 import DrishiV4MappedModel

    with DrishiV4MappedModel(drishi_path) as model:
        h = model.hdr
        tokens = np.array([2, 10, 25, h.eos_id, 7, 15, 33, 42], dtype=np.uint16)
        tokens = np.clip(tokens, 0, h.vocab - 1)
        modes = sorted({k for k in (2, 4, 8, h.K_max) if 1 <= k <= h.K_max})
        eng = DrishiV4Engine(model)
        with open(parity_path, "wb") as f:
            f.write(struct.pack("<4sII", b"DPR4", len(tokens), len(modes)))
            f.write(tokens.astype("<u2").tobytes())
            for km in modes:
                eng.reset()
                all_idx = np.empty((len(tokens), h.L, km), dtype="<u4")
                all_log = np.empty((len(tokens), h.vocab), dtype="<f4")
                for t, tok in enumerate(tokens):
                    logits, idxs, _ = eng.forward_step(
                        int(tok), km, exact_head=True, use_lite_head=(km == 2)
                    )
                    all_idx[t] = idxs
                    all_log[t] = logits
                f.write(struct.pack("<I", km))
                f.write(all_idx.tobytes())
                f.write(all_log.tobytes())
    print(f"[Export] Wrote DPR4 cross-runtime parity reference: {parity_path}")


def main() -> None:
    default_out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "drishi_v06.drishi")
    parser = argparse.ArgumentParser(description="Export Drishi v0.6 シ checkpoint to DRSH v5 binary")
    parser.add_argument("ckpt", help="Input checkpoint (.pt or .npz)")
    parser.add_argument("--out", default=default_out, help="Output .drishi path (default drishi_v06.drishi)")
    parser.add_argument("--token-freq", default=None, help="Path to token_freq.npy from prep_data.py")
    parser.add_argument("--tokenizer", default=None, help="Path to tokenizer.json for DRSH v5 fingerprint")
    parser.add_argument("--gs", type=int, default=64, help="INT4 group size (default 64)")
    parser.add_argument("--clusters", type=int, default=None, help="Override cluster count")
    parser.add_argument("--hot-k", type=int, default=None, help="Override Hot-K bucket size")
    parser.add_argument("--head-full-dtype", choices=["int8", "int4"], default="int8")
    parser.add_argument("--head-lite-dtype", choices=["int8", "int4"], default="int8")
    parser.add_argument("--kv-dtype", choices=["fp32", "fp16"], default="fp32", help="Recommended KV cache dtype in DRSH v5 header")
    parser.add_argument("--format-version", type=int, choices=[4, 5], default=VERSION_V5)
    parser.add_argument("--attn-int8", action="store_true", help="Promote ALL local MQA projections (wq/wk/wv/wo) to per-row INT8 (+~0.17 MB, eliminates INT4 SimHash routing cascade)")
    parser.add_argument("--wo-int8", choices=["auto", "always", "never"], default="auto")
    parser.add_argument("--wo-rel-thresh", type=float, default=0.13)
    parser.add_argument("--dump-parity", default=None, help="Optional output path for DPR4 parity file")
    parser.add_argument("--seed", type=int, default=42, help="Clustering seed")
    # Honest FP32-vs-export quantization gate (Colab / PyTorch)
    parser.add_argument("--verify-against-ckpt", action="store_true", help="Compare raw FP32 PyTorch ckpt vs exported .drishi")
    parser.add_argument("--eval-data", default=None, help="Path to val.bin for --verify-against-ckpt")
    parser.add_argument("--eval-suite", default=None, help="Optional eval_suite.json for stratified slice")
    parser.add_argument("--eval-meta", default=None, help="Optional meta.json for exact bytes_per_tok")
    parser.add_argument("--verify-tokens", type=int, default=0, help="0 = all tokens in --eval-suite (else cap)")
    args = parser.parse_args()

    export_v4(
        args.ckpt,
        args.out,
        token_freq_path=args.token_freq,
        tokenizer_path=args.tokenizer,
        gs=args.gs,
        n_clusters=args.clusters,
        hot_k=args.hot_k,
        wo_int8_mode=args.wo_int8,
        wo_rel_thresh=args.wo_rel_thresh,
        attn_int8=args.attn_int8,
        head_full_dtype=args.head_full_dtype,
        head_lite_dtype=args.head_lite_dtype,
        kv_dtype=args.kv_dtype,
        format_version=args.format_version,
        dump_parity=args.dump_parity,
        seed=args.seed,
    )

    if args.verify_against_ckpt:
        if not args.eval_data:
            raise SystemExit("--eval-data <val.bin> is required with --verify-against-ckpt")
        verify_fp32_vs_export(
            args.ckpt,
            args.out,
            args.eval_data,
            eval_suite_path=args.eval_suite,
            meta_path=args.eval_meta,
            max_tokens=args.verify_tokens,
        )


if __name__ == "__main__":
    main()
