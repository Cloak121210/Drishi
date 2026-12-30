#!/usr/bin/env python3
"""Drishi v0.4 pure-Python + NumPy zero-copy mmap inference engine & interactive CLI.

Zero PyTorch dependency. Supports:
  - Elastic modes from one checkpoint: lite (K=2), core (K=4), deep (K=8), cutie (K=16)
  - 2-Level Balanced MIPS Cluster Tree + always-on Hot-128 bucket (with --exact-head toggle)
  - O(1) recurrent state + fixed W=64 ring-buffer KV cache for L1/L4 MQA attention
  - Automatic state & KV reset on <eos>
  - Honest per-token bandwidth breakdown (sparse + head + attn + KV)
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from format_v4 import (
    DrishiV4MappedModel,
    dequantize_int4_grouped,
    dequantize_int8_rowwise,
    format_tok_hash64,
    verify_tokenizer_hash,
)
from prep_data import decode_for_tokenizer, format_prompt_for_tokenizer

RMS_EPS = np.float32(1e-6)

MODE_PRESETS: Dict[str, Tuple[int, bool]] = {
    "lite": (2, True),     # (active_k, use_lite_head)
    "core": (4, False),
    "deep": (8, False),
    "cutie": (16, False),
}


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    out = np.empty_like(x, dtype=np.float32)
    pos = x >= 0.0
    out[pos] = np.float32(1.0) / (np.float32(1.0) + np.exp(-x[pos]))
    ez = np.exp(x[~pos])
    out[~pos] = ez / (np.float32(1.0) + ez)
    return out


def silu(x: np.ndarray) -> np.ndarray:
    return x * sigmoid(x)


def weightless_rmsnorm(x: np.ndarray) -> np.ndarray:
    inv = np.float32(1.0 / np.sqrt(np.mean(x * x, dtype=np.float32) + RMS_EPS))
    return x * inv


def weighted_rmsnorm(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    inv = np.float32(1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32) + RMS_EPS))
    return (x * inv) * w


def apply_rope_1d(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x0 * cos - x1 * sin
    out[..., 1::2] = x0 * sin + x1 * cos
    return out


def sample_token(
    logits: np.ndarray,
    rng: np.random.Generator,
    temp: float = 0.8,
    top_k: int = 0,
    top_p: float = 1.0,
) -> int:
    if temp <= 0.0:
        return int(np.argmax(logits))

    valid_mask = np.isfinite(logits)
    if not np.any(valid_mask):
        return 0

    scaled = logits.astype(np.float64) / float(temp)
    vocab = scaled.shape[0]

    if 0 < top_k < vocab:
        k_eff = min(top_k, int(np.sum(valid_mask)))
        keep_idx = np.argpartition(scaled, -k_eff)[-k_eff:]
        masked = np.full(vocab, -np.inf, dtype=np.float64)
        masked[keep_idx] = scaled[keep_idx]
        scaled = masked

    max_v = float(np.max(scaled))
    shifted = np.where(np.isfinite(scaled), scaled - max_v, -np.inf)
    probs = np.where(np.isfinite(shifted), np.exp(shifted), 0.0)
    s = float(np.sum(probs))
    if s <= 0.0:
        return int(np.argmax(logits))
    probs /= s

    if 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        cum = np.cumsum(probs[order])
        cutoff = int(np.searchsorted(cum, top_p, side="left")) + 1
        cutoff = max(1, min(cutoff, vocab))
        keep = order[:cutoff]
        filtered = np.zeros(vocab, dtype=np.float64)
        filtered[keep] = probs[keep]
        probs = filtered / np.sum(filtered)

    probs /= np.sum(probs)
    return int(rng.choice(vocab, p=probs))


class DrishiV4Engine:
    def __init__(self, model: DrishiV4MappedModel) -> None:
        self.model = model
        h = model.hdr
        gs = h.group_size

        # O(1) recurrent state [L, d]
        self.state = np.zeros((h.L, h.d), dtype=np.float32)

        # Fixed per-layer ring-buffer KV cache per local attention layer
        self.attn_windows = [h.attn_window_for_slot(s) for s in range(h.n_attn)]
        self.k_bufs = [np.zeros((self.attn_windows[s], h.n_kv, h.head_dim), dtype=np.float32) for s in range(h.n_attn)]
        self.v_bufs = [np.zeros((self.attn_windows[s], h.n_kv, h.head_dim), dtype=np.float32) for s in range(h.n_attn)]
        self.ring_pos = [0] * h.n_attn
        self.valid_len = [0] * h.n_attn
        self.rope_pos = 0
        self.prev_was_eos = False

        self.bit_shifts = np.arange(h.B, dtype=np.uint32)

        # Cache tiny dequantized dense pieces (centroids, proj_lite, 2 attention layers)
        # Giant vocab matrices (w_head_full, w_head_lite) and 201M sparse blocks remain mmap INT4!
        self.cent_full_f32 = dequantize_int4_grouped(model.cent_full_p, model.cent_full_s, gs)
        self.cent_lite_f32 = dequantize_int4_grouped(model.cent_lite_p, model.cent_lite_s, gs)
        self.proj_lite_f32 = dequantize_int4_grouped(model.proj_lite_p, model.proj_lite_s, gs)
        self.attn_f32 = [model.get_attn_layer_f32(slot) for slot in range(h.n_attn)]

    def reset(self) -> None:
        self.state.fill(0.0)
        for slot in range(self.model.hdr.n_attn):
            self.k_bufs[slot].fill(0.0)
            self.v_bufs[slot].fill(0.0)
            self.ring_pos[slot] = 0
            self.valid_len[slot] = 0
        self.rope_pos = 0
        self.prev_was_eos = False

    def _reset_doc(self) -> None:
        self.state.fill(0.0)
        for slot in range(self.model.hdr.n_attn):
            self.k_bufs[slot].fill(0.0)
            self.v_bufs[slot].fill(0.0)
            self.ring_pos[slot] = 0
            self.valid_len[slot] = 0
        self.rope_pos = 0

    def _local_mqa_step(self, x_t: np.ndarray, slot: int) -> Tuple[np.ndarray, int]:
        m = self.model
        h = m.hdr
        wq, wk, wv, wo = self.attn_f32[slot]

        hn = weighted_rmsnorm(x_t, m.attn_norm_w[slot])
        q = (wq @ hn).reshape(h.n_q, h.head_dim)
        k = (wk @ hn).reshape(h.n_kv, h.head_dim)
        v = (wv @ hn).reshape(h.n_kv, h.head_dim)

        q = weighted_rmsnorm(q, m.q_norm_w[slot])
        k = weighted_rmsnorm(k, m.k_norm_w[slot])

        freqs = np.float32(self.rope_pos) * m.attn_inv_freq
        cos = np.cos(freqs)[None, :]
        sin = np.sin(freqs)[None, :]
        q = apply_rope_1d(q, cos, sin)
        k = apply_rope_1d(k, cos, sin)

        w_slot = self.attn_windows[slot]
        if m.hdr.kv_is_fp16:
            k = k.astype(np.float16).astype(np.float32)
            v = v.astype(np.float16).astype(np.float32)
        rp = self.ring_pos[slot]
        self.k_bufs[slot][rp] = k
        self.v_bufs[slot][rp] = v
        new_valid = min(self.valid_len[slot] + 1, w_slot)
        self.ring_pos[slot] = (rp + 1) % w_slot
        self.valid_len[slot] = new_valid

        k_val = self.k_bufs[slot][:new_valid]  # [valid, n_kv, hd]
        v_val = self.v_bufs[slot][:new_valid]
        if h.n_q != h.n_kv:
            rep = h.n_q // h.n_kv
            k_val = np.repeat(k_val, rep, axis=1)
            v_val = np.repeat(v_val, rep, axis=1)

        scale = np.float32(1.0 / np.sqrt(float(h.head_dim)))
        # scores: [n_q, valid]
        scores = np.einsum("qh,sqh->qs", q, k_val) * scale
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        out = np.einsum("qs,sqh->qh", probs, v_val).reshape(-1)
        out = wo @ out

        # Honest KV byte accounting (2B for FP16 KV, 4B for FP32 KV)
        elem_b = 2 if m.hdr.kv_is_fp16 else 4
        kv_bytes_read = new_valid * h.kv_dim * 2 * elem_b
        return x_t + m.gamma_attn[slot] * out, kv_bytes_read

    def score_head(
        self,
        xf: np.ndarray,
        use_lite_head: bool,
        exact_head: bool,
        top_clusters: int = 2,
    ) -> Tuple[np.ndarray, int, Optional[np.ndarray]]:
        """Score vocab via 2-Level Cluster Tree + Hot-128 OR exact full vocab.

        Returns:
          (logits[vocab], head_bytes_read, candidate_mask[vocab] or None if exact)
        """
        m = self.model
        h = m.hdr
        gs = h.group_size

        if use_lite_head:
            q = self.proj_lite_f32 @ xf  # [d_lite]
            w_p, w_s = m.w_head_lite_p, m.w_head_lite_s
            is_int8 = h.head_lite_is_int8
            cent_f32 = self.cent_lite_f32
            r2t = m.lite_row_to_tok
            offsets = m.lite_offsets
            row_bytes = m.lite_row_bytes
            base_bytes = m.proj_lite_bytes
        else:
            q = xf
            w_p, w_s = m.w_head_full_p, m.w_head_full_s
            is_int8 = h.head_full_is_int8
            cent_f32 = self.cent_full_f32
            r2t = m.full_row_to_tok
            offsets = m.full_offsets
            row_bytes = m.full_row_bytes
            base_bytes = 0

        def _deq(sl_p: np.ndarray, sl_s: np.ndarray) -> np.ndarray:
            return dequantize_int8_rowwise(sl_p, sl_s) if is_int8 else dequantize_int4_grouped(sl_p, sl_s, gs)

        if exact_head:
            w_all = _deq(w_p, w_s)
            row_logits = w_all @ q
            logits = np.empty(h.vocab, dtype=np.float32)
            logits[r2t] = row_logits
            return logits, base_bytes + h.vocab * row_bytes, None

        # 2-Level Cluster Tree + always-scored Hot-K bucket
        tc = max(1, min(top_clusters, h.n_clusters))
        c_scores = cent_f32 @ q
        if tc < h.n_clusters:
            top_c = np.argpartition(c_scores, -tc)[-tc:]
        else:
            top_c = np.arange(h.n_clusters)

        logits = np.full(h.vocab, -np.inf, dtype=np.float32)
        cand_mask = np.zeros(h.vocab, dtype=bool)
        rows_scored = 0

        # Always-on Hot-K bucket (contiguous rows 0..hot_k-1)
        if h.hot_k > 0:
            wh = _deq(w_p[: h.hot_k], w_s[: h.hot_k])
            toks = r2t[: h.hot_k]
            logits[toks] = wh @ q
            cand_mask[toks] = True
            rows_scored += h.hot_k

        # Top-C balanced cold clusters (contiguous row slices!)
        for c in top_c:
            a = int(offsets[c])
            b = int(offsets[c + 1])
            if b <= a:
                continue
            wc = _deq(w_p[a:b], w_s[a:b])
            toks = r2t[a:b]
            logits[toks] = wc @ q
            cand_mask[toks] = True
            rows_scored += (b - a)

        cent_bytes = m.cent_lite_bytes if use_lite_head else m.cent_full_bytes
        head_bytes = base_bytes + cent_bytes + rows_scored * row_bytes
        return logits, head_bytes, cand_mask

    def forward_step(
        self,
        token: int,
        active_k: int,
        use_lite_head: Optional[bool] = None,
        exact_head: bool = False,
        top_clusters: int = 2,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
        """Run one token ID through the hybrid sparse stack + head."""
        m = self.model
        h = m.hdr
        if not (1 <= active_k <= h.K_max):
            raise ValueError(f"active_k must be in [1, {h.K_max}]")
        if use_lite_head is None:
            use_lite_head = active_k <= 2

        if self.prev_was_eos:
            self._reset_doc()

        x_curr = m.get_emb_row(token)
        inv_sqrt_k = np.float32(1.0 / np.sqrt(float(active_k)))
        indices = np.empty((h.L, active_k), dtype=np.uint32)

        sparse_bytes = 0
        attn_bytes = 0
        kv_bytes = 0

        for l in range(h.L):
            # Optional Local MQA Attention before Stage A (L1 & L4)
            slot = m.layer_to_attn.get(l, -1)
            if slot >= 0:
                x_curr, kv_b = self._local_mqa_step(x_curr, slot)
                attn_bytes += m.lo.attn_layer_bytes
                kv_bytes += kv_b

            # Stage A: Complex-scalar Rotary-Decay State Mixer (tied lam per pair)
            s_l = self.state[l]
            s0 = s_l[0::2]
            s1 = s_l[1::2]
            r0 = s0 * m.mixer_cos - s1 * m.mixer_sin
            r1 = s0 * m.mixer_sin + s1 * m.mixer_cos
            lam = m.lam[l]
            oml = m.one_m_lam[l]
            s_new = np.empty_like(s_l)
            s_new[0::2] = lam * r0 + oml * x_curr[0::2]
            s_new[1::2] = lam * r1 + oml * x_curr[1::2]
            self.state[l] = s_new

            # Stage B: Centering + Weightless RMSNorm
            s_tilde = weightless_rmsnorm(s_new - m.mu[l])

            # Stage C: Batched SimHash routing (single BLAS matmul for all active_k banks!)
            dots_all = np.einsum("d,kdb->kb", s_tilde, m.compass_T[l, :active_k])
            bits_all = (dots_all > m.tau[l, :active_k]).astype(np.uint32)
            idx_l = np.sum(bits_all << self.bit_shifts[None, :], axis=-1)
            indices[l] = idx_l

            acc = np.zeros(h.d, dtype=np.float32)
            for k in range(active_k):
                idx = int(idx_l[k])
                U, VT = m.get_block(l, k, idx)
                sparse_bytes += m.lo.block_bytes
                act = silu(U @ s_tilde)
                acc += act @ VT

            g = sigmoid(m.w_gate[l] * s_tilde + m.b_gate[l])
            dx = silu(acc * inv_sqrt_k) * g

            # Stage D: Anti-Thrashing Residual Chaining
            x_curr = x_curr + m.gamma[l] * weightless_rmsnorm(dx)

        xf = weighted_rmsnorm(x_curr, m.norm_final_w)
        logits, head_bytes, _ = self.score_head(
            xf, use_lite_head=use_lite_head, exact_head=exact_head, top_clusters=top_clusters
        )

        self.rope_pos += 1
        self.prev_was_eos = (token == h.eos_id)

        bw = {
            "sparse_bytes": sparse_bytes,
            "head_bytes": head_bytes,
            "attn_bytes": attn_bytes,
            "kv_bytes": kv_bytes,
            "total_bytes": sparse_bytes + head_bytes + attn_bytes + kv_bytes,
        }
        return logits, indices, bw


def run_parity(model_path: str, ref_path: str, tol: float = 1e-4) -> int:
    with open(ref_path, "rb") as f:
        data = f.read()
    pos = 0
    magic, seq_len, num_modes = struct.unpack_from("<4sII", data, pos)
    pos += 12
    if magic != b"DPR4":
        raise ValueError(f"Invalid DPR4 parity file (magic={magic!r})")

    tokens = np.frombuffer(data, dtype="<u2", count=seq_len, offset=pos)
    pos += seq_len * 2

    with DrishiV4MappedModel(model_path) as model:
        h = model.hdr
        eng = DrishiV4Engine(model)
        all_ok = True
        for _ in range(num_modes):
            (km,) = struct.unpack_from("<I", data, pos)
            pos += 4
            n_idx = seq_len * h.L * km
            ref_idx = np.frombuffer(data, dtype="<u4", count=n_idx, offset=pos).reshape(seq_len, h.L, km)
            pos += n_idx * 4
            n_log = seq_len * h.vocab
            ref_log = np.frombuffer(data, dtype="<f4", count=n_log, offset=pos).reshape(seq_len, h.vocab)
            pos += n_log * 4

            eng.reset()
            got_idx = np.empty_like(ref_idx)
            got_log = np.empty_like(ref_log)
            bw_sum = 0
            for t, tok in enumerate(tokens):
                logits, idxs, bw = eng.forward_step(
                    int(tok), km, use_lite_head=(km == 2), exact_head=True
                )
                got_idx[t] = idxs
                got_log[t] = logits
                bw_sum += bw["total_bytes"]

            idx_mis = int(np.sum(got_idx != ref_idx))
            diff = np.abs(got_log - ref_log)
            max_err = float(np.max(diff))
            mean_err = float(np.mean(diff))
            passed = (idx_mis == 0) and (max_err < tol)
            all_ok = all_ok and passed
            print(
                f"[Parity v4 K={km:2d}] {'PASS' if passed else 'FAIL'} | "
                f"idx_mismatch={idx_mis}/{n_idx} | max_err={max_err:.3e} | mean_err={mean_err:.3e} | "
                f"exact_read={bw_sum / max(seq_len, 1) / 1024:.1f} KB/tok"
            )
        return 0 if all_ok else 1


def _load_tokenizer(tok_path: Optional[str]):
    if not tok_path:
        return None
    from tokenizers import Tokenizer
    return Tokenizer.from_file(tok_path)


def _fmt_bw(bw_sum: Dict[str, int], steps: int) -> str:
    denom = max(steps, 1) * 1024.0
    return (
        f"total={bw_sum['total_bytes']/denom:.1f} KB/tok "
        f"(sparse={bw_sum['sparse_bytes']/denom:.1f}, head={bw_sum['head_bytes']/denom:.1f}, "
        f"attn={bw_sum['attn_bytes']/denom:.1f}, kv={bw_sum['kv_bytes']/denom:.1f})"
    )


def stream_generate(
    engine: DrishiV4Engine,
    tok,
    prompt_text: str,
    active_k: int,
    use_lite_head: bool,
    exact_head: bool,
    top_clusters: int,
    n_tokens: int,
    temp: float,
    top_k: int,
    top_p: float,
    rng: np.random.Generator,
    stop_on_eos: bool = True,
    print_stream: bool = True,
) -> dict:
    prompt_norm = format_prompt_for_tokenizer(tok, prompt_text)
    prompt_ids = tok.encode(prompt_norm).ids
    if not prompt_ids:
        raise ValueError("Prompt produced zero tokens")

    bw_sum = {"sparse_bytes": 0, "head_bytes": 0, "attn_bytes": 0, "kv_bytes": 0, "total_bytes": 0}
    logits = None
    last_idx = None
    for tid in prompt_ids:
        logits, idxs, bw = engine.forward_step(
            int(tid), active_k, use_lite_head=use_lite_head, exact_head=exact_head, top_clusters=top_clusters
        )
        for k_bw in bw_sum:
            bw_sum[k_bw] += bw[k_bw]
        last_idx = idxs

    if print_stream:
        sys.stdout.write(decode_for_tokenizer(tok, prompt_norm))
        sys.stdout.flush()

    generated: List[int] = []
    t0 = time.perf_counter()
    assert logits is not None
    for _ in range(n_tokens):
        nxt = sample_token(logits, rng, temp=temp, top_k=top_k, top_p=top_p)
        if stop_on_eos and nxt == engine.model.hdr.eos_id:
            break
        generated.append(nxt)
        if print_stream:
            piece = tok.decode([nxt], skip_special_tokens=False)
            sys.stdout.write(decode_for_tokenizer(tok, piece))
            sys.stdout.flush()
        logits, idxs, bw = engine.forward_step(
            nxt, active_k, use_lite_head=use_lite_head, exact_head=exact_head, top_clusters=top_clusters
        )
        for k_bw in bw_sum:
            bw_sum[k_bw] += bw[k_bw]
        last_idx = idxs
    dt = time.perf_counter() - t0
    if print_stream:
        sys.stdout.write("\n")
        sys.stdout.flush()

    steps = len(prompt_ids) + len(generated)
    n_gen = max(len(generated), 1)
    return {
        "text": decode_for_tokenizer(tok, tok.decode(generated, skip_special_tokens=False)),
        "generated_tokens": len(generated),
        "active_k": active_k,
        "use_lite_head": use_lite_head,
        "exact_head": exact_head,
        "top_clusters": top_clusters,
        "ms_per_tok": (dt * 1000.0) / n_gen,
        "tok_per_s": len(generated) / max(dt, 1e-9),
        "bw_avg_kb": {k: v / (max(steps, 1) * 1024.0) for k, v in bw_sum.items()},
        "bw_sum": bw_sum,
        "steps": steps,
        "last_idx": last_idx,
    }


def mode_name(active_k: int, use_lite: bool) -> str:
    if active_k == 2 and use_lite:
        return "Lite"
    if active_k == 4 and not use_lite:
        return "Core"
    if active_k == 8 and not use_lite:
        return "Deep"
    if active_k == 16 and not use_lite:
        return "Cutie"
    return f"Custom(K={active_k},{'lite' if use_lite else 'full'})"


def run_cli(
    model_path: str,
    tok_path: str,
    init_mode: str,
    exact_head: bool,
    top_clusters: int,
    n_tokens: int,
    temp: float,
    top_k: int,
    top_p: float,
    seed: int,
) -> None:
    tok = _load_tokenizer(tok_path)
    if tok is None:
        raise SystemExit("--tokenizer <tokenizer.json> is required for --cli")
    rng = np.random.default_rng(seed)
    with DrishiV4MappedModel(model_path) as model:
        h = model.hdr
        verify_tokenizer_hash(h, tok_path)
        k0, lite0 = MODE_PRESETS.get(init_mode.lower(), (min(4, h.K_max), False))
        active_k = min(k0, h.K_max)
        use_lite = lite0
        keep_state = False
        engine = DrishiV4Engine(model)
        last_stats: Optional[dict] = None
        ver_tag = f"DRSH v{h.version}" + (" (legacy)" if h.version == 4 else "")

        print(
            f"\n=== Drishi v0.6 シ Interactive CLI [{ver_tag}] ===\n"
            f"Model : {model_path} ({model.lo.total_bytes / (1024*1024):.2f} MB mmap)\n"
            f"Config: V={h.vocab} d={h.d} L={h.L} B={h.B} ({model.lo.num_blocks} blks/bank) "
            f"K_max={h.K_max} m={h.m} d_lite={h.d_lite} gs={h.group_size} tok={format_tok_hash64(h.tok_sha256_prefix)}\n"
            f"Attn  : layers={h.attn_layers} MQA {h.n_q}Q/{h.n_kv}KV W={h.window} wo_int8={h.wo_is_int8}\n"
            f"Head  : {'EXACT' if exact_head else f'TREE(C={h.n_clusters}, hot={h.hot_k}, top={top_clusters})'} "
            f"(full={'int8' if h.head_full_is_int8 else 'int4'}, lite={'int8' if h.head_lite_is_int8 else 'int4'}) "
            f"| step={h.step}\n"
            f"Cmds  : /mode lite|core|deep|cutie  /k <1..{h.K_max}>  /head exact|tree  /clusters <n>\n"
            f"        /len <n>  /temp <f>  /topk <n>  /topp <f>  /keep  /reset  /stats  /exit\n"
        )

        while True:
            try:
                line = input(f"drishi-v4({mode_name(active_k, use_lite)})> ")
            except (EOFError, KeyboardInterrupt):
                print("\nBye! シ")
                break
            cmd = line.strip()
            if not cmd:
                continue
            if cmd in ("/exit", "/quit"):
                print("Bye! シ")
                break
            if cmd.startswith("/"):
                parts = cmd.split()
                op = parts[0].lower()
                try:
                    if op == "/mode" and len(parts) == 2:
                        key = parts[1].lower()
                        if key not in MODE_PRESETS:
                            raise ValueError("use lite, core, deep, or cutie")
                        ak, ul = MODE_PRESETS[key]
                        active_k = min(ak, h.K_max)
                        use_lite = ul
                        print(f"[mode] {mode_name(active_k, use_lite)} (K={active_k}, head={'lite' if use_lite else 'full'})")
                    elif op == "/k" and len(parts) == 2:
                        val = int(parts[1])
                        if not (1 <= val <= h.K_max):
                            raise ValueError(f"K must be in 1..{h.K_max}")
                        active_k = val
                        print(f"[k] K={active_k}")
                    elif op == "/head" and len(parts) == 2:
                        if parts[1].lower() == "exact":
                            exact_head = True
                        elif parts[1].lower() == "tree":
                            exact_head = False
                        else:
                            raise ValueError("use tree or exact")
                        print(f"[head] {'exact' if exact_head else f'tree(top={top_clusters})'}")
                    elif op == "/clusters" and len(parts) == 2:
                        top_clusters = max(1, min(int(parts[1]), h.n_clusters))
                        print(f"[clusters] top_clusters={top_clusters}")
                    elif op == "/len" and len(parts) == 2:
                        n_tokens = max(1, int(parts[1]))
                        print(f"[len] {n_tokens} tokens")
                    elif op == "/temp" and len(parts) == 2:
                        temp = max(0.0, float(parts[1]))
                        print(f"[temp] {temp}")
                    elif op == "/topk" and len(parts) == 2:
                        top_k = max(0, int(parts[1]))
                        print(f"[top_k] {top_k}")
                    elif op == "/topp" and len(parts) == 2:
                        top_p = float(parts[1])
                        if not (0.0 < top_p <= 1.0):
                            raise ValueError("top_p must be in (0, 1]")
                        print(f"[top_p] {top_p}")
                    elif op == "/keep":
                        keep_state = not keep_state
                        print(f"[keep_state] {'on' if keep_state else 'off'}")
                    elif op == "/reset":
                        engine.reset()
                        print("[state] reset (recurrent state + KV ring buffers)")
                    elif op == "/stats":
                        if last_stats is None:
                            print("[stats] no generation run yet")
                        else:
                            s = last_stats
                            hd_desc = "exact" if s["exact_head"] else f"tree(top={s['top_clusters']})"
                            print(
                                f"[stats] {mode_name(s['active_k'], s['use_lite_head'])} | "
                                f"{s['ms_per_tok']:.2f} ms/tok ({s['tok_per_s']:.1f} tok/s) | "
                                f"{_fmt_bw(s['bw_sum'], s['steps'])}\n"
                                f"        head={hd_desc} | last_idx:\n{s['last_idx']}"
                            )
                    else:
                        print("[cmd] unknown or invalid command")
                except ValueError as e:
                    print(f"[err] {e}")
                continue

            if not keep_state:
                engine.reset()
            prompt = line if "<user>" in line else f"<user> {line} <bot>"
            last_stats = stream_generate(
                engine, tok, prompt, active_k, use_lite, exact_head, top_clusters,
                n_tokens, temp, top_k, top_p, rng, print_stream=True,
            )
            print(
                f"  [{last_stats['ms_per_tok']:.2f} ms/tok | "
                f"{_fmt_bw(last_stats['bw_sum'], last_stats['steps'])}]"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Drishi v0.6 シ mmap sparse inference & CLI")
    parser.add_argument("--parity", nargs=2, metavar=("MODEL", "REF"), help="Verify DPR4 parity")
    parser.add_argument("--tol", type=float, default=1e-4, help="Max abs logit error tolerance")
    parser.add_argument("--cli", metavar="MODEL", help="Interactive CLI mode")
    parser.add_argument("--generate", metavar="MODEL", help="One-shot generation")
    parser.add_argument("--tokenizer", default=None, help="Path to tokenizer.json")
    parser.add_argument("--prompt", default="<user> Hello! <bot>", help="Prompt text")
    parser.add_argument("--mode", default="cutie", choices=["lite", "core", "deep", "cutie"])
    parser.add_argument("--head", choices=["exact", "tree"], default="exact", help="LM head mode (default exact)")
    parser.add_argument("--exact-head", action="store_true", help="Alias for --head exact")
    parser.add_argument("--top-clusters", type=int, default=4, help="Cold clusters scored per token for tree head")
    parser.add_argument("--tokens", type=int, default=96, help="Max tokens to generate")
    parser.add_argument("--temp", type=float, default=0.7, help="Sampling temperature (0=greedy)")
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    exact_head = True if args.exact_head else (args.head == "exact")

    if args.parity:
        sys.exit(run_parity(args.parity[0], args.parity[1], tol=args.tol))
    elif args.cli:
        run_cli(
            args.cli, args.tokenizer, args.mode, exact_head, args.top_clusters,
            args.tokens, args.temp, args.top_k, args.top_p, args.seed,
        )
    elif args.generate:
        tok = _load_tokenizer(args.tokenizer)
        if tok is None:
            raise SystemExit("--tokenizer <tokenizer.json> is required for --generate")
        rng = np.random.default_rng(args.seed)
        with DrishiV4MappedModel(args.generate) as model:
            verify_tokenizer_hash(model.hdr, args.tokenizer)
            ak, ul = MODE_PRESETS[args.mode]
            ak = min(ak, model.hdr.K_max)
            eng = DrishiV4Engine(model)
            st = stream_generate(
                eng, tok, args.prompt, ak, ul, exact_head, args.top_clusters,
                args.tokens, args.temp, args.top_k, args.top_p, rng, print_stream=True,
            )
            print(f"[Drishi v0.6 {mode_name(ak, ul)}] {st['ms_per_tok']:.2f} ms/tok | {_fmt_bw(st['bw_sum'], st['steps'])}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
