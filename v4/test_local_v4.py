#!/usr/bin/env python3
"""Local pure-NumPy end-to-end verification suite for Drishi v0.4 (no PyTorch needed)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import numpy as np

from export_v4 import build_cluster_layout, export_v4
from format_v4 import (
    HEADER_V4_STRUCT,
    HEADER_V5_STRUCT,
    HEAD_DTYPE_INT4_GS,
    HEAD_DTYPE_INT8_ROW,
    MAGIC,
    VERSION_V4,
    VERSION_V5,
    DrishiV4Header,
    DrishiV4Layout,
    DrishiV4MappedModel,
    compute_tokenizer_hash64,
    dequantize_int4_grouped,
    dequantize_int8_grouped,
    dequantize_int8_rowwise,
    pack_compass_bits,
    quantize_int4_grouped,
    quantize_int8_grouped,
    quantize_int8_rowwise,
    unpack_compass_bits,
    verify_tokenizer_hash,
)
from infer_v4 import DrishiV4Engine, apply_rope_1d, run_parity, weighted_rmsnorm


def test_header_and_default_v4_size() -> None:
    assert HEADER_V4_STRUCT.size == 64
    assert HEADER_V5_STRUCT.size == 128

    # Legacy DRSH v4 (64B)
    h4 = DrishiV4Header(
        magic=MAGIC, version=VERSION_V4, vocab=16384, d=256, L=6, B=7, K_max=16, m=32, d_lite=64,
        n_q=4, n_kv=1, window=64, attn_mask=(1 << 1) | (1 << 4),
        n_clusters=256, hot_k=128, group_size=64, flags=0, eos_id=1, pad_id=0, step=0,
    )
    p4 = h4.pack()
    assert len(p4) == 64
    assert DrishiV4Header.unpack(p4) == h4

    # DRSH v5 (128B, per-row INT8 full + lite heads + tok_sha256_prefix + L1=64/L4=1024 + FP16 KV)
    h5 = DrishiV4Header(
        magic=MAGIC, version=VERSION_V5, vocab=16384, d=256, L=6, B=7, K_max=16, m=32, d_lite=64,
        n_q=4, n_kv=1, window=64, attn_mask=(1 << 1) | (1 << 4),
        n_clusters=256, hot_k=256, group_size=64, flags=(1 << 1) | (1 << 2), eos_id=1, pad_id=0, step=3400,
        tok_sha256_prefix=0x0123456789ABCDEF,
        head_full_dtype=HEAD_DTYPE_INT8_ROW,
        head_lite_dtype=HEAD_DTYPE_INT8_ROW,
        attn_window_slot0=64,
        attn_window_slot1=1024,
        kv_dtype=1,
    )
    p5 = h5.pack()
    assert len(p5) == 128
    h5_u = DrishiV4Header.unpack(p5)
    assert h5_u == h5
    assert h5_u.attn_windows == (64, 1024) and h5_u.kv_is_fp16
    lo4 = DrishiV4Layout.from_header(h4)
    lo5 = DrishiV4Layout.from_header(h5)
    for off in (lo5.off_compass, lo5.off_stats, lo5.off_dense, lo5.off_tables, lo5.off_heads, lo5.off_attn, lo5.off_blocks):
        assert off % 64 == 0, f"Offset {off} not 64-byte aligned!"
    mb4 = lo4.total_bytes / (1024 * 1024)
    mb5 = lo5.total_bytes / (1024 * 1024)
    print(f"[PASS] Headers: v4(64B)={mb4:.2f} MB | v5(128B INT8 heads)={mb5:.2f} MB (delta=+{(mb5-mb4):.2f} MB, heads={lo5.heads_raw_bytes/(1024*1024):.2f} MB)")


def test_codecs_and_compass() -> None:
    rng = np.random.default_rng(123)
    w = rng.standard_normal((128, 256)).astype(np.float32) * 0.2
    w[0, :64] = 0.0  # zero-group edge case
    p, s = quantize_int4_grouped(w, gs=64)
    w_hat = dequantize_int4_grouped(p, s, gs=64)
    assert np.allclose(w_hat[0, :64], 0.0)
    rel4 = np.linalg.norm(w - w_hat) / np.linalg.norm(w)
    assert rel4 < 0.16, f"Unexpectedly high INT4 error: {rel4}"

    q8, s8 = quantize_int8_rowwise(w)
    w8 = dequantize_int8_rowwise(q8, s8)
    rel8 = np.linalg.norm(w - w8) / np.linalg.norm(w)
    assert rel8 < 0.02, f"Unexpectedly high INT8 error: {rel8}"

    q8g, s8g = quantize_int8_grouped(w, gs=64)
    w8g = dequantize_int8_grouped(q8g, s8g, gs=64)
    rel8g = np.linalg.norm(w - w8g) / np.linalg.norm(w)
    assert rel8g < 0.02, f"Unexpectedly high INT8(gs=64) error: {rel8g}"

    comp = np.where(rng.standard_normal((6, 16, 7, 256)) >= 0, 1.0, -1.0).astype(np.float32)
    cp = pack_compass_bits(comp)
    cu = unpack_compass_bits(cp, comp.shape)
    assert np.array_equal(comp, cu)
    print(f"[PASS] Codecs: INT4(gs=64) rel={rel4:.4f} | INT8(row) rel={rel8:.4f} | INT8(gs=64) rel={rel8g:.4f} | compass exact")


def test_numpy_parallel_scan_vs_sequential() -> None:
    rng = np.random.default_rng(0)
    B, T, d = 2, 137, 64
    half = d // 2
    x = rng.standard_normal((B, T, d)).astype(np.float32)
    lam = (1.0 / (1.0 + np.exp(-rng.standard_normal(half)))).astype(np.float32)
    p = np.arange(half, dtype=np.float64)
    th = 10000.0 ** (-2.0 * p / float(d))
    cs = np.cos(th).astype(np.float32)
    sn = np.sin(th).astype(np.float32)
    reset = np.zeros((B, T), dtype=bool)
    reset[:, 17] = True
    reset[:, 64] = True
    reset[:, 120] = True

    # Hillis-Steele parallel scan (mirrors model_v4.complex_rotary_decay_scan)
    keep = (~reset).astype(np.float32)[..., None]
    ar = lam[None, None, :] * cs[None, None, :] * keep
    ai = lam[None, None, :] * sn[None, None, :] * keep
    br = (1.0 - lam[None, None, :]) * x[..., 0::2]
    bi = (1.0 - lam[None, None, :]) * x[..., 1::2]
    stride = 1
    while stride < T:
        a1r, a1i = ar[:, :-stride], ai[:, :-stride]
        b1r, b1i = br[:, :-stride], bi[:, :-stride]
        a2r, a2i = ar[:, stride:], ai[:, stride:]
        b2r, b2i = br[:, stride:], bi[:, stride:]
        na_r = a2r * a1r - a2i * a1i
        na_i = a2r * a1i + a2i * a1r
        nb_r = a2r * b1r - a2i * b1i + b2r
        nb_i = a2r * b1i + a2i * b1r + b2i
        ar = np.concatenate([ar[:, :stride], na_r], axis=1)
        ai = np.concatenate([ai[:, :stride], na_i], axis=1)
        br = np.concatenate([br[:, :stride], nb_r], axis=1)
        bi = np.concatenate([bi[:, :stride], nb_i], axis=1)
        stride <<= 1
    s_par = np.empty_like(x)
    s_par[..., 0::2] = br
    s_par[..., 1::2] = bi

    # Sequential recurrence
    s_seq = np.empty_like(x)
    st = np.zeros((B, d), dtype=np.float32)
    for t in range(T):
        st[reset[:, t]] = 0.0
        s0, s1 = st[:, 0::2], st[:, 1::2]
        r0 = s0 * cs - s1 * sn
        r1 = s0 * sn + s1 * cs
        st_n = np.empty_like(st)
        st_n[:, 0::2] = lam * r0 + (1.0 - lam) * x[:, t, 0::2]
        st_n[:, 1::2] = lam * r1 + (1.0 - lam) * x[:, t, 1::2]
        st = st_n
        s_seq[:, t] = st

    err = float(np.max(np.abs(s_par - s_seq)))
    assert err < 1e-5, f"Scan mismatch: {err}"
    print(f"[PASS] Parallel scan vs sequential (T={T}, resets): max_err={err:.3e}")


def test_ring_buffer_vs_full_window_mqa_numpy() -> None:
    rng = np.random.default_rng(7)
    T, d, n_q, n_kv, W = 50, 64, 4, 1, 16
    hd = d // n_q
    x = rng.standard_normal((T, d)).astype(np.float32)
    norm_w = rng.uniform(0.8, 1.2, d).astype(np.float32)
    qn_w = rng.uniform(0.8, 1.2, hd).astype(np.float32)
    kn_w = rng.uniform(0.8, 1.2, hd).astype(np.float32)
    gamma = np.full(d, 0.1, dtype=np.float32)
    wq = rng.standard_normal((d, d)).astype(np.float32) * 0.1
    wk = rng.standard_normal((n_kv * hd, d)).astype(np.float32) * 0.1
    wv = rng.standard_normal((n_kv * hd, d)).astype(np.float32) * 0.1
    wo = rng.standard_normal((d, d)).astype(np.float32) * 0.1
    inv_freq = (10000.0 ** (-2.0 * np.arange(hd // 2) / hd)).astype(np.float32)

    # Full-window causal reference with doc reset at t=29
    eos_pos = 28
    reset_before = np.zeros(T, dtype=bool)
    reset_before[eos_pos + 1] = True
    doc_ids = np.cumsum(reset_before)

    hn = weighted_rmsnorm(x, norm_w)
    q = weighted_rmsnorm((hn @ wq.T).reshape(T, n_q, hd), qn_w)
    k = weighted_rmsnorm((hn @ wk.T).reshape(T, n_kv, hd), kn_w)
    v = (hn @ wv.T).reshape(T, n_kv, hd)
    pos = np.arange(T, dtype=np.float32)
    freqs = np.outer(pos, inv_freq)
    cos = np.cos(freqs)[:, None, :]
    sin = np.sin(freqs)[:, None, :]
    q = apply_rope_1d(q, cos, sin)
    k = apply_rope_1d(k, cos, sin)
    k_rep = np.repeat(k, n_q // n_kv, axis=1)
    v_rep = np.repeat(v, n_q // n_kv, axis=1)

    idx = np.arange(T)
    dist = idx[:, None] - idx[None, :]
    mask = (dist >= 0) & (dist < W) & (doc_ids[:, None] == doc_ids[None, :])
    sc = np.einsum("iqh,jqh->qij", q, k_rep) / np.sqrt(hd)
    sc = np.where(mask[None, :, :], sc, -1e9)
    sc -= np.max(sc, axis=-1, keepdims=True)
    pr = np.exp(sc)
    pr /= np.sum(pr, axis=-1, keepdims=True)
    o = np.einsum("qij,jqh->iqh", pr, v_rep).reshape(T, d)
    y_full = x + gamma * (o @ wo.T)

    # Ring-buffer streaming step-by-step
    kb = np.zeros((W, n_kv, hd), dtype=np.float32)
    vb = np.zeros((W, n_kv, hd), dtype=np.float32)
    rp, vl, rpos = 0, 0, 0
    y_step = np.empty_like(x)
    for t in range(T):
        if t > 0 and t - 1 == eos_pos:
            kb.fill(0.0); vb.fill(0.0); rp = 0; vl = 0; rpos = 0
        ht = weighted_rmsnorm(x[t], norm_w)
        qt = weighted_rmsnorm((wq @ ht).reshape(n_q, hd), qn_w)
        kt = weighted_rmsnorm((wk @ ht).reshape(n_kv, hd), kn_w)
        vt = (wv @ ht).reshape(n_kv, hd)
        fr = np.float32(rpos) * inv_freq
        qt = apply_rope_1d(qt, np.cos(fr)[None, :], np.sin(fr)[None, :])
        kt = apply_rope_1d(kt, np.cos(fr)[None, :], np.sin(fr)[None, :])
        kb[rp] = kt; vb[rp] = vt
        vl = min(vl + 1, W)
        rp = (rp + 1) % W
        rpos += 1
        kv_k = np.repeat(kb[:vl], n_q // n_kv, axis=1)
        kv_v = np.repeat(vb[:vl], n_q // n_kv, axis=1)
        s = np.einsum("qh,sqh->qs", qt, kv_k) / np.sqrt(hd)
        s -= np.max(s, axis=-1, keepdims=True)
        p = np.exp(s); p /= np.sum(p, axis=-1, keepdims=True)
        ot = np.einsum("qs,sqh->qh", p, kv_v).reshape(-1)
        y_step[t] = x[t] + gamma * (wo @ ot)

    err = float(np.max(np.abs(y_full - y_step)))
    assert err < 1e-5, f"Ring-buffer mismatch: {err}"
    print(f"[PASS] Ring-buffer vs full-window MQA (T={T} > 3xW={W}, doc reset): max_err={err:.3e}")


def test_long_window_1024_ring_buffer_and_eos_numpy() -> None:
    """Verify T=1200 > W=1024 full-window attention vs ring-buffer with multiple <eos> resets."""
    rng = np.random.default_rng(1024)
    T, d, n_q, n_kv, W = 1200, 64, 4, 1, 1024
    hd = d // n_q
    x = rng.standard_normal((T, d)).astype(np.float32) * 0.5
    norm_w = rng.uniform(0.8, 1.2, d).astype(np.float32)
    qn_w = rng.uniform(0.8, 1.2, hd).astype(np.float32)
    kn_w = rng.uniform(0.8, 1.2, hd).astype(np.float32)
    gamma = np.full(d, 0.1, dtype=np.float32)
    wq = rng.standard_normal((d, d)).astype(np.float32) * 0.1
    wk = rng.standard_normal((n_kv * hd, d)).astype(np.float32) * 0.1
    wv = rng.standard_normal((n_kv * hd, d)).astype(np.float32) * 0.1
    wo = rng.standard_normal((d, d)).astype(np.float32) * 0.1
    inv_freq = (10000.0 ** (-2.0 * np.arange(hd // 2) / hd)).astype(np.float32)

    eos_positions = {110, 1180}  # forces both mid-seq reset AND >1024 wrap-around inside one doc!
    reset_before = np.zeros(T, dtype=bool)
    for ep in eos_positions:
        reset_before[ep + 1] = True
    doc_ids = np.cumsum(reset_before)

    hn = weighted_rmsnorm(x, norm_w)
    q = weighted_rmsnorm((hn @ wq.T).reshape(T, n_q, hd), qn_w)
    k = weighted_rmsnorm((hn @ wk.T).reshape(T, n_kv, hd), kn_w)
    v = (hn @ wv.T).reshape(T, n_kv, hd)
    # Per-doc RoPE positions (reset to 0 after each <eos>)
    pos = np.zeros(T, dtype=np.float32)
    rp_d = 0
    for t in range(T):
        if reset_before[t]:
            rp_d = 0
        pos[t] = float(rp_d)
        rp_d += 1
    freqs = np.outer(pos, inv_freq)
    cos = np.cos(freqs)[:, None, :]
    sin = np.sin(freqs)[:, None, :]
    q = apply_rope_1d(q, cos, sin)
    k = apply_rope_1d(k, cos, sin)
    k_rep = np.repeat(k, n_q // n_kv, axis=1)
    v_rep = np.repeat(v, n_q // n_kv, axis=1)

    idx = np.arange(T)
    dist = idx[:, None] - idx[None, :]
    mask = (dist >= 0) & (dist < W) & (doc_ids[:, None] == doc_ids[None, :])
    sc = np.einsum("iqh,jqh->qij", q, k_rep) / np.sqrt(hd)
    sc = np.where(mask[None, :, :], sc, -1e9)
    sc -= np.max(sc, axis=-1, keepdims=True)
    pr = np.exp(sc)
    pr /= np.sum(pr, axis=-1, keepdims=True)
    o = np.einsum("qij,jqh->iqh", pr, v_rep).reshape(T, d)
    y_full = x + gamma * (o @ wo.T)

    # Ring-buffer step-by-step (W=1024)
    kb = np.zeros((W, n_kv, hd), dtype=np.float32)
    vb = np.zeros((W, n_kv, hd), dtype=np.float32)
    rp, vl, rpos = 0, 0, 0
    y_step = np.empty_like(x)
    for t in range(T):
        if t > 0 and (t - 1) in eos_positions:
            kb.fill(0.0); vb.fill(0.0); rp = 0; vl = 0; rpos = 0
        ht = weighted_rmsnorm(x[t], norm_w)
        qt = weighted_rmsnorm((wq @ ht).reshape(n_q, hd), qn_w)
        kt = weighted_rmsnorm((wk @ ht).reshape(n_kv, hd), kn_w)
        vt = (wv @ ht).reshape(n_kv, hd)
        fr = np.float32(rpos) * inv_freq
        qt = apply_rope_1d(qt, np.cos(fr)[None, :], np.sin(fr)[None, :])
        kt = apply_rope_1d(kt, np.cos(fr)[None, :], np.sin(fr)[None, :])
        kb[rp] = kt; vb[rp] = vt
        vl = min(vl + 1, W)
        rp = (rp + 1) % W
        rpos += 1
        kv_k = np.repeat(kb[:vl], n_q // n_kv, axis=1)
        kv_v = np.repeat(vb[:vl], n_q // n_kv, axis=1)
        s = np.einsum("qh,sqh->qs", qt, kv_k) / np.sqrt(hd)
        s -= np.max(s, axis=-1, keepdims=True)
        p = np.exp(s); p /= np.sum(p, axis=-1, keepdims=True)
        ot = np.einsum("qs,sqh->qh", p, kv_v).reshape(-1)
        y_step[t] = x[t] + gamma * (wo @ ot)

    err = float(np.max(np.abs(y_full - y_step)))
    assert err < 1e-5, f"Long-window (T=1200, W=1024) ring-buffer mismatch: {err}"
    print(f"[PASS] Ring-buffer vs full-window MQA (T={T} > W={W}, multi <eos> reset): max_err={err:.3e}")


def test_balanced_cluster_tree() -> None:
    rng = np.random.default_rng(11)
    V, d, C, hk = 1024, 64, 16, 64
    w = rng.standard_normal((V, d)).astype(np.float32)
    hot = np.arange(hk, dtype=np.int32)
    re_w, cents, t2r, r2t, off = build_cluster_layout(w, hot, C, seed=11)
    sizes = np.diff(off)
    assert int(sizes.max() - sizes.min()) <= 1, f"Clusters unbalanced: min={sizes.min()} max={sizes.max()}"
    assert np.array_equal(t2r[r2t], np.arange(V, dtype=np.uint16))
    assert np.allclose(re_w[t2r], w)
    print(f"[PASS] Balanced MIPS K-Means + Hot-{hk}: cluster sizes in [{sizes.min()}, {sizes.max()}]")


def test_end_to_end_export_mmap_parity_and_cli() -> None:
    rng = np.random.default_rng(99)
    cfg = {
        "vocab": 512, "d": 128, "L": 6, "B": 4, "K_max": 16, "m": 16, "d_lite": 64,
        "n_q": 4, "n_kv": 1, "window": 16, "attn_mask": (1 << 1) | (1 << 4),
        "n_clusters": 16, "hot_k": 32, "group_size": 64, "eos_id": 1, "pad_id": 0,
    }
    L, K_max, B, d, m, V, dl = cfg["L"], cfg["K_max"], cfg["B"], cfg["d"], cfg["m"], cfg["vocab"], cfg["d_lite"]
    hd = d // cfg["n_q"]
    kv_dim = cfg["n_kv"] * hd

    state = {
        "__cfg_json__": np.array(json.dumps(cfg)),
        "__step__": np.array(123, dtype=np.int64),
        "compass": np.where(rng.standard_normal((L, K_max, B, d)) >= 0, 1.0, -1.0).astype(np.float32),
        "mu": rng.standard_normal((L, d)).astype(np.float32) * 0.05,
        "tau": rng.standard_normal((L, K_max, B)).astype(np.float32) * 0.1,
        "emb": rng.standard_normal((V, d)).astype(np.float32) * (1.0 / np.sqrt(d)),
        "proj_lite": rng.standard_normal((dl, d)).astype(np.float32) * (1.0 / np.sqrt(d)),
        "w_head_lite": rng.standard_normal((V, dl)).astype(np.float32) * (1.0 / np.sqrt(dl)),
        "w_decay": rng.uniform(-2.0, 4.0, (L, d // 2)).astype(np.float32),
        "w_gate": rng.standard_normal((L, d)).astype(np.float32) * 0.05,
        "b_gate": np.ones((L, d), dtype=np.float32),
        "gamma": np.full((L, d), 0.1, dtype=np.float32),
        "norm_final_w": np.ones(d, dtype=np.float32),
        "blocks": rng.standard_normal((L, K_max, 1 << B, 2 * m, d)).astype(np.float32) * 0.1,
    }
    for i in range(2):
        state[f"attn.{i}.norm_w"] = np.ones(d, dtype=np.float32)
        state[f"attn.{i}.q_norm_w"] = np.ones(hd, dtype=np.float32)
        state[f"attn.{i}.k_norm_w"] = np.ones(hd, dtype=np.float32)
        state[f"attn.{i}.gamma_attn"] = np.full(d, 0.1, dtype=np.float32)
        state[f"attn.{i}.wq"] = rng.standard_normal((d, d)).astype(np.float32) * 0.1
        state[f"attn.{i}.wk"] = rng.standard_normal((kv_dim, d)).astype(np.float32) * 0.1
        state[f"attn.{i}.wv"] = rng.standard_normal((kv_dim, d)).astype(np.float32) * 0.1
        state[f"attn.{i}.wo"] = rng.standard_normal((d, d)).astype(np.float32) * 0.1

    with tempfile.TemporaryDirectory() as td:
        npz_path = os.path.join(td, "model.npz")
        dr5_path = os.path.join(td, "model_v5.drishi")
        par5_path = os.path.join(td, "parity_v5.bin")
        dr4_path = os.path.join(td, "model_v4.drishi")
        par4_path = os.path.join(td, "parity_v4.bin")
        val_path = os.path.join(td, "val.bin")
        tok_a = os.path.join(td, "tok_a.json")
        tok_b = os.path.join(td, "tok_b.json")
        with open(tok_a, "wb") as f:
            f.write(b'{"tokenizer": "A"}')
        with open(tok_b, "wb") as f:
            f.write(b'{"tokenizer": "B"}')

        np.savez(npz_path, **state)
        np.array(rng.integers(0, V, size=128), dtype="<u2").tofile(val_path)

        # DRSH v5 with INT8 heads + tokenizer hash
        export_v4(
            npz_path, dr5_path, tokenizer_path=tok_a, gs=64,
            head_full_dtype="int8", head_lite_dtype="int8",
            format_version=VERSION_V5, wo_int8_mode="auto", dump_parity=par5_path,
        )
        assert run_parity(dr5_path, par5_path, tol=1e-5) == 0, "v5 parity failed!"
        with DrishiV4MappedModel(dr5_path) as m5:
            assert m5.hdr.version == VERSION_V5
            assert m5.hdr.head_full_is_int8 and m5.hdr.head_lite_is_int8
            verify_tokenizer_hash(m5.hdr, tok_a)
            try:
                verify_tokenizer_hash(m5.hdr, tok_b)
                raise AssertionError("Expected tokenizer hash mismatch error!")
            except ValueError:
                pass
        # Also test C++ runner against synthetic DRSH v5 INT8-head binary (parity fp32 + hybrid!)
        cpp_bin = os.path.join(os.path.dirname(__file__), "drishi_v4")
        if os.path.exists(cpp_bin):
            subprocess.run([cpp_bin, dr5_path, "--parity", par5_path, "--kernel", "fp32", "--threads", "2"], check=True)
            subprocess.run([cpp_bin, dr5_path, "--parity", par5_path, "--kernel", "hybrid", "--threads", "2", "--tol", "1.0"], check=True)

        # Legacy DRSH v4 export + read compat
        export_v4(
            npz_path, dr4_path, gs=64,
            head_full_dtype="int4", head_lite_dtype="int4",
            format_version=VERSION_V4, wo_int8_mode="auto", dump_parity=par4_path,
        )
        assert run_parity(dr4_path, par4_path, tol=1e-5) == 0, "v4 legacy parity failed!"

        diag_cmd = [
            sys.executable, os.path.join(os.path.dirname(__file__), "diagnostics_v4.py"),
            dr5_path, "--data", val_path, "--max-tokens", "32", "--recall-check", "--top-clusters", "2"
        ]
        res = subprocess.run(diag_cmd, capture_output=True, text=True, check=True)
        assert "Lite" in res.stdout and "Cutie" in res.stdout
        print("[PASS] End-to-end DRSH v5 (INT8 heads + tokhash) & legacy v4 -> mmap -> DPR4 parity -> diagnostics")
        print(res.stdout.strip())


if __name__ == "__main__":
    test_header_and_default_v4_size()
    test_codecs_and_compass()
    test_numpy_parallel_scan_vs_sequential()
    test_ring_buffer_vs_full_window_mqa_numpy()
    test_long_window_1024_ring_buffer_and_eos_numpy()
    test_balanced_cluster_tree()
    test_end_to_end_export_mmap_parity_and_cli()
    print("\nALL LOCAL Drishi v0.6 シ checks PASSED!")
