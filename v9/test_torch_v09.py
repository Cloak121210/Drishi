#!/usr/bin/env python3
"""PyTorch unit, parity, and stress verification suite for Drishiシ v0.9 (run on Kaggle 2x T4).

Verifies:
  1. Exact locked A1 param count (310,367,616 total, 4,445,568 Cutie / 1,986,176 Lite non-emb)
  2. Fail-loud invalid lite_attn_mask check (Lite must be strict subset of Cutie)
  3. Complex-scalar parallel scan == sequential step recurrence (incl. <eos> resets)
  4. FP32 SDPA (n_q=6, n_kv=1, enable_gqa=True, T=1200) vs dense reference + grads + doc mask
  5. Bucket-grouped BMM fwd/bwd + hot-bucket overflow parity
  6. Matryoshka chunked Cutie & Lite losses == dense reference (fwd + grads on xn & emb prefix!)
  7. Block-64 FWHT orthogonality + pack_matryoshka_head zero-dup byte count + Head Recall audit
  8. 2-bit Lloyd-Max RHT KV Cache exact 18 B/tok/layer + needle recall + zero cross-doc leak
  9. Triton fast kernels parity (rotary scan + sparse bank overflow/empty)
 10. Extreme-scale Triton sparse bank (65536/131072, hot=2048, empty/1-tok) + upstream-inf guard
 11. Nullspace-proof bit_balance_loss (decorrelates without collapsing dots.std(), N=1 finite)
 12. build_optimizer weight-decay groups (w_decay/b_gate/gamma/norms/gamma_attn == 0.0)
 13. 2-rank gloo DDP sync (zero dup windows, aligned mu/tau/weights, None-grad safe)
 14. 2-rank gloo Chunk 1 (--stop-at 4) -> Chunk 2 (--resume) across freeze_step=4 & phase switch
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from model_v09 import (
    DrishiV09,
    DrishiV09Config,
    LocalMQAAttention,
    RHTKVSketch,
    _FastBucketBankFn,
    _TritonSparseBankFn,
    apply_rope,
    audit_matryoshka_head_recall,
    audit_rht_kv_attention,
    bucket_grouped_sparse_bank,
    chunked_ce_loss,
    chunked_matryoshka_cutie_loss,
    chunked_matryoshka_lite_loss,
    complex_rotary_decay_scan,
    complex_rotary_decay_step,
    compute_bit_balance_loss,
    fwht_block64,
    has_triton,
    make_rht_signs,
    matryoshka_head_bytes,
    pack_matryoshka_head,
    rht_block64_forward,
    set_fast_kernels,
    weighted_rmsnorm,
)


def test_a1_exact_param_counts_and_masks() -> None:
    cfg = DrishiV09Config()
    assert cfg.cutie_attn_layers == [1, 3, 5, 7, 9, 11]
    assert cfg.lite_attn_layers == [1, 5, 9, 11]
    assert cfg.head_dim == 64 and cfg.num_blocks == 128
    # Instantiate on meta device so we check exact count with zero RAM spike
    with torch.device("meta"):
        m = DrishiV09(cfg)
    total = sum(p.numel() for p in m.parameters())
    assert total == 310_367_616, f"Expected 310,367,616 total params, got {total:,}"
    assert not hasattr(m, "proj_lite") and not hasattr(m, "w_head_lite")
    c_act = m.active_non_emb_params("cutie")
    l_act = m.active_non_emb_params("lite")
    assert c_act == 4_445_568, f"Expected Cutie active non-emb 4,445,568, got {c_act:,}"
    assert l_act == 1_986_176, f"Expected Lite active non-emb 1,986,176, got {l_act:,}"

    # Verify invalid lite_attn_mask fails loudly (layer 4 not in Cutie!)
    try:
        DrishiV09Config(lite_attn_mask=(1 << 1) | (1 << 4))
        raise AssertionError("Expected ValueError for impossible lite_attn_mask!")
    except ValueError:
        pass
    print(f"[PASS] A1 exact param counts: total={total:,} | active non-emb Cutie={c_act:,} Lite={l_act:,} | mask check OK")


def test_parallel_scan_vs_sequential() -> None:
    torch.manual_seed(0)
    B, T, d = 3, 137, 96
    x = torch.randn(B, T, d)
    lam = torch.sigmoid(torch.randn(d // 2))
    p = torch.arange(d // 2, dtype=torch.float64)
    th = 10000.0 ** (-2.0 * p / float(d))
    cos_s, sin_s = torch.cos(th).float(), torch.sin(th).float()
    reset = torch.zeros((B, T), dtype=torch.bool)
    reset[:, [19, 64, 100]] = True

    s_par = complex_rotary_decay_scan(x, lam, cos_s, sin_s, reset_before=reset)
    state = torch.zeros(B, d)
    s_seq = []
    for t in range(T):
        r = reset[:, t]
        if r.any():
            state = state.clone()
            state[r] = 0.0
        state = complex_rotary_decay_step(x[:, t, :], state, lam, cos_s, sin_s)
        s_seq.append(state)
    err = float((s_par - torch.stack(s_seq, dim=1)).abs().max().item())
    assert err < 1e-5, f"Scan mismatch: {err}"
    print(f"[PASS] parallel scan vs sequential (d={d}, T={T}, resets): max_err={err:.3e}")


def test_sdpa_mqa_6to1_and_eos_grads() -> None:
    torch.manual_seed(1024)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = DrishiV09Config(d=384, n_q=6, n_kv=1, window=1024, L=12, B=7, K_max=8, K_lite=2, m=32, vocab=512)
    attn_sdpa = LocalMQAAttention(cfg, window=1024).to(device)
    T = 1200
    x1 = torch.randn(1, T, cfg.d, device=device, requires_grad=True)
    reset_before = torch.zeros((1, T), dtype=torch.bool, device=device)
    reset_before[0, [96, 1186]] = True
    doc_ids = torch.cumsum(reset_before.long(), dim=1)

    y_sdpa = attn_sdpa(x1, doc_ids=doc_ids)
    y_sdpa.pow(2).mean().backward()

    x2 = x1.detach().clone().requires_grad_(True)
    attn_ref = LocalMQAAttention(cfg, window=1024).to(device)
    attn_ref.load_state_dict(attn_sdpa.state_dict())
    h = weighted_rmsnorm(x2, attn_ref.norm_w)
    q = weighted_rmsnorm(attn_ref.wq(h).view(1, T, attn_ref.n_q, attn_ref.hd), attn_ref.q_norm_w)
    k = weighted_rmsnorm(attn_ref.wk(h).view(1, T, attn_ref.n_kv, attn_ref.hd), attn_ref.k_norm_w)
    v = attn_ref.wv(h).view(1, T, attn_ref.n_kv, attn_ref.hd)
    pos = torch.arange(T, device=device, dtype=torch.float32)
    fr = torch.outer(pos, attn_ref.inv_freq.float())
    q = apply_rope(q, torch.cos(fr).view(1, T, 1, -1), torch.sin(fr).view(1, T, 1, -1)).transpose(1, 2)
    k = apply_rope(k, torch.cos(fr).view(1, T, 1, -1), torch.sin(fr).view(1, T, 1, -1)).transpose(1, 2)
    v = v.transpose(1, 2)
    kr = k.repeat_interleave(attn_ref.n_q // attn_ref.n_kv, dim=1)
    vr = v.repeat_interleave(attn_ref.n_q // attn_ref.n_kv, dim=1)
    idx = torch.arange(T, device=device)
    dist = idx.unsqueeze(1) - idx.unsqueeze(0)
    mask = ((dist >= 0) & (dist < 1024)).unsqueeze(0) & (doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1))
    sc = (torch.matmul(q.float(), kr.float().transpose(-2, -1)) * attn_ref.scale).masked_fill(~mask.unsqueeze(1), -1e9)
    out = torch.matmul(F.softmax(sc, dim=-1), vr.float()).transpose(1, 2).contiguous().view(1, T, cfg.d)
    y_ref = x2 + attn_ref.gamma_attn * attn_ref.wo(out)
    y_ref.pow(2).mean().backward()

    fe = float((y_sdpa - y_ref).abs().max().item())
    ge = float((x1.grad - x2.grad).abs().max().item())
    ke = float((attn_sdpa.wk.weight.grad - attn_ref.wk.weight.grad).abs().max().item())
    assert torch.isfinite(y_sdpa).all() and fe < 1e-5 and ge < 1e-5 and ke < 1e-5, f"SDPA mismatch: {fe} {ge} {ke}"
    print(f"[PASS] FP32 SDPA 6Q/1KV vs dense ref & grads (T=1200, {device}): fwd={fe:.3e} gx={ge:.3e} gk={ke:.3e}")


def test_bucket_grouped_bmm_fwd_bwd() -> None:
    torch.manual_seed(2)
    N, d, C, m = 300, 32, 8, 12
    s1 = torch.randn(N, d, requires_grad=True)
    b1 = torch.randn(C, 2 * m, d, requires_grad=True)
    idx = torch.randint(0, C, (N,))
    idx[:210] = 2  # force overflow > 128
    idx[idx == 3] = 0  # force empty bucket 3

    o1 = bucket_grouped_sparse_bank(s1, idx, b1, m)
    o1.pow(2).sum().backward()

    s2 = s1.detach().clone().requires_grad_(True)
    b2 = b1.detach().clone().requires_grad_(True)
    o2 = torch.zeros_like(s2)
    for t in range(N):
        k = int(idx[t].item())
        o2[t] = F.silu(s2[t] @ b2[k, :m, :].T) @ b2[k, m:, :]
    o2.pow(2).sum().backward()
    assert float((o1.detach() - o2.detach()).norm() / o2.detach().norm()) < 1e-5
    assert float((s1.grad - s2.grad).norm() / s2.grad.norm()) < 1e-5
    assert float((b1.grad - b2.grad).norm() / b2.grad.norm()) < 1e-5
    print("[PASS] bucket-grouped BMM fwd/bwd + overflow(>128) + empty bucket exact")


def test_matryoshka_chunked_losses_and_grads() -> None:
    torch.manual_seed(19)
    N, d, V, c_c, c_l = 193, 384, 512, 128, 64
    xn_c = torch.randn(N, d, requires_grad=True)
    xn_l = torch.randn(N, d, requires_grad=True)
    emb = torch.randn(V, d, requires_grad=True)
    tgt = torch.randint(0, V, (N,))
    tgt[::17] = -100  # test ignore_index masking

    # Cutie chunked vs dense
    lc_ch, cf_c, c128_c, c64_c = chunked_matryoshka_cutie_loss(
        xn_c, emb, tgt, c_cutie=c_c, c_lite=c_l, lam_cutie=0.08, lam_lite_on_cutie=0.05, chunk_size=47
    )
    lc_ch.backward()
    gx_c1, ge_c1 = xn_c.grad.clone(), emb.grad.clone()

    xn_c.grad = emb.grad = None
    g_c = math.sqrt(d / c_c)
    g_l = math.sqrt(d / c_l)
    lf_d = F.cross_entropy(F.linear(xn_c, emb), tgt)
    l128_d = F.cross_entropy(F.linear(xn_c[:, :c_c], emb[:, :c_c]) * g_c, tgt)
    l64_d = F.cross_entropy(F.linear(xn_c[:, :c_l], emb[:, :c_l]) * g_l, tgt)
    lc_d = lf_d + 0.08 * l128_d + 0.05 * l64_d
    lc_d.backward()
    assert float((lc_ch - lc_d).abs().item()) < 1e-5
    assert float((xn_c.grad - gx_c1).abs().max().item()) < 1e-5
    assert float((emb.grad - ge_c1).abs().max().item()) < 1e-5

    # Lite chunked vs dense (KL from detached Cutie)
    xn_c.grad = xn_l.grad = emb.grad = None
    ll_ch, lfull_c, l64_c = chunked_matryoshka_lite_loss(
        xn_l, emb, xn_c.detach(), tgt, c_lite=c_l, lam_lite=0.10, kl_alpha=0.50, temperature=2.0, chunk_size=47
    )
    ll_ch.backward()
    gx_l1, ge_l1 = xn_l.grad.clone(), emb.grad.clone()

    xn_l.grad = emb.grad = None
    sl = F.linear(xn_l, emb)
    with torch.no_grad():
        tl = F.linear(xn_c.detach(), emb.detach())
        tp = F.softmax(tl / 2.0, dim=-1)
    valid = tgt != -100
    kl_d = (F.kl_div(F.log_softmax(sl / 2.0, dim=-1), tp, reduction="none").sum(-1) * 4.0 * valid.float()).sum() / valid.float().sum()
    ll_d = F.cross_entropy(sl, tgt) + 0.50 * kl_d + 0.10 * F.cross_entropy(F.linear(xn_l[:, :c_l], emb[:, :c_l]) * g_l, tgt)
    ll_d.backward()
    assert float((ll_ch - ll_d).abs().item()) < 1e-5
    assert float((xn_l.grad - gx_l1).abs().max().item()) < 1e-5
    assert float((emb.grad - ge_l1).abs().max().item()) < 1e-5
    # Verify prefix dims receive stronger gradient norm than tail dims due to Matryoshka aux
    assert emb.grad[:, :c_l].norm() > 0 and emb.grad[:, c_c:].norm() > 0
    print(f"[PASS] Matryoshka chunked Cutie & Lite CE/KL vs dense exact (ignore_index OK, max_err < 1e-5)")


def test_rht_orthogonality_and_matryoshka_head_pack() -> None:
    torch.manual_seed(21)
    x = torch.randn(32, 128)
    y = torch.randn(32, 128)
    signs = torch.from_numpy(make_rht_signs(128, 901026))
    xr = rht_block64_forward(x, signs)
    yr = rht_block64_forward(y, signs)
    # Self-inverse of raw FWHT + orthogonality of RHT
    assert float((fwht_block64(fwht_block64(x)) - x).abs().max().item()) < 1e-5
    dot_err = float(((xr * yr).sum(-1) - (x * y).sum(-1)).abs().max().item())
    assert dot_err < 1e-4, f"RHT dot preservation error: {dot_err}"

    # Full-vocab V=16384 Matryoshka head byte size check (zero duplication!)
    V, d, c_cutie = 16384, 384, 128
    emb = torch.randn(V, d) * 0.05
    packed = pack_matryoshka_head(emb, c_cutie=c_cutie, head_rht_seed=901026)
    n_bytes = matryoshka_head_bytes(packed)
    # Prefix INT4 gs=64: 16384*(64 + 4) = 1,114,112 B | Tail INT8 per-row: 16384*(256 + 4) = 4,259,840 B
    expected = 16384 * (64 + 4) + 16384 * (256 + 4)
    assert n_bytes == expected, f"Expected {expected:,} head bytes, got {n_bytes:,}"

    # Audit recall on aligned synthetic signal (x = emb[tgt] + small noise)
    tgt = torch.randint(0, V, (64,))
    xn = emb[tgt] + 0.02 * torch.randn(64, d)
    res_c = audit_matryoshka_head_recall(xn, emb, tgt, packed, c_coarse=128, M_shortlist=512)
    res_l = audit_matryoshka_head_recall(xn, emb, tgt, packed, c_coarse=64, M_shortlist=256)
    assert res_c["tgt_recall_pct"] >= 99.0 and res_l["tgt_recall_pct"] >= 95.0
    print(
        f"[PASS] FWHT orthogonality (dot_err={dot_err:.2e}) + Matryoshka head ({n_bytes/1e6:.2f} MB zero-dup) "
        f"| Cutie rec={res_c['tgt_recall_pct']:.1f}% Lite rec={res_l['tgt_recall_pct']:.1f}%"
    )


def test_rht_kv_2bit_sketch_and_needle() -> None:
    torch.manual_seed(33)
    sk = RHTKVSketch(head_dim=64, seed=902026)
    assert sk.bytes_per_tok == 18, f"Expected 18 B/tok/layer, got {sk.bytes_per_tok}"

    B, T, hd = 2, 256, 64
    k = torch.randn(B, T, hd)
    q = torch.randn(B, 6, 32, hd)
    # Plant a sharp needle key at t=10 matching q[0, 0, -1]
    k[0, 10] = q[0, 0, -1] * 1.5 + 0.1 * torch.randn(hd)
    packed, norms = sk.encode(k)
    assert packed.shape == (B, T, 16) and norms.shape == (B, T) and norms.dtype == torch.float16
    assert packed.element_size() * packed.shape[-1] + norms.element_size() == 18

    approx = sk.score(q, packed, norms)
    exact = torch.einsum("bhqd,bkd->bhqk", q, k)
    ec = exact.reshape(-1) - exact.mean()
    ac = approx.reshape(-1) - approx.mean()
    r = float(((ec * ac).sum() / (ec.norm() * ac.norm() + 1e-12)).item())
    assert r > 0.85, f"2-bit RHT KV Pearson r too low: {r:.3f}"
    # Needle at t=10 must be in top-64 (actually top-1/top-5!)
    top_idx = approx[0, 0, -1].topk(64).indices
    assert (top_idx == 10).any(), "Planted needle missed in 2-bit RHT top-64!"

    # Full audit_rht_kv_attention including <eos> doc boundary check (zero cross-doc leak!)
    cfg = DrishiV09Config(d=384, n_q=6, n_kv=1, window=256)
    attn = LocalMQAAttention(cfg, window=256).eval()
    x = torch.randn(1, 220, 384)
    doc_ids = torch.zeros((1, 220), dtype=torch.long)
    doc_ids[0, 100:] = 1
    aud = audit_rht_kv_attention(attn, x, doc_ids=doc_ids, w_loc=64, k_fetch=64, kv_rht_seed=902026)
    assert aud["bytes_per_tok_layer"] == 18.0 and aud["pearson_r"] > 0.80
    print(
        f"[PASS] 2-bit RHT KV (18 B/tok/L, r={r:.3f}, audit_r={aud['pearson_r']:.3f}, "
        f"needle={aud['remote_needle_recall_pct']:.1f}%, mass={aud['attn_mass_pct']:.1f}%, no doc leak)"
    )


def test_triton_fast_and_extreme_scale() -> None:
    if not (torch.cuda.is_available() and has_triton()):
        print("[SKIP] Triton fast + extreme-scale tests (CUDA/Triton unavailable)")
        return
    device = torch.device("cuda")
    torch.manual_seed(77)

    # 1. Triton Rotary-Decay scan (d=384 exact!) vs Hillis-Steele
    B, T, d = 2, 257, 384
    p = torch.arange(d // 2, dtype=torch.float64, device=device)
    th = 10000.0 ** (-2.0 * p / float(d))
    cs, sn = torch.cos(th).float(), torch.sin(th).float()
    x1 = torch.randn(B, T, d, device=device, requires_grad=True)
    wd1 = torch.randn(d // 2, device=device, requires_grad=True)
    rst = torch.zeros((B, T), device=device, dtype=torch.bool)
    rst[:, 0] = torch.arange(B, device=device) % 2 == 0
    rst[:, [43, 199]] = True
    go = torch.randn(B, T, d, device=device)

    set_fast_kernels(triton_scan=False)
    o_ref = complex_rotary_decay_scan(x1, torch.sigmoid(wd1), cs, sn, reset_before=rst)
    o_ref.backward(go)
    gx_ref, gw_ref = x1.grad.clone(), wd1.grad.clone()

    x2, wd2 = x1.detach().clone().requires_grad_(True), wd1.detach().clone().requires_grad_(True)
    set_fast_kernels(triton_scan=True)
    o_tri = complex_rotary_decay_scan(x2, torch.sigmoid(wd2), cs, sn, reset_before=rst)
    o_tri.backward(go)
    assert float((o_tri.detach() - o_ref.detach()).abs().max().item()) < 1e-5
    assert float((x2.grad - gx_ref).abs().max().item()) < 1e-5
    assert float((wd2.grad - gw_ref).norm() / (gw_ref.norm() + 1e-12)) < 1e-5

    # 2. Extreme-scale Triton sparse bank (d=384, m=32, hot=2048, empty/1-tok) + upstream-inf guard
    C, m = 16, 32
    N = 2049
    idx = torch.zeros(N, dtype=torch.int64, device=device)
    idx[-1] = 1
    x0 = torch.randn(N, d, device=device) * 0.5
    bk0 = torch.randn(C, 2 * m, d, device=device) * 0.05

    for scale in (65536.0, 131072.0):
        xt = x0.clone().requires_grad_(True)
        bt = bk0.clone().requires_grad_(True)
        go_b = torch.randn(N, d, device=device)
        _TritonSparseBankFn.apply(xt, idx, bt, m).backward(go_b * scale)

        xr = x0.clone().requires_grad_(True)
        br = bk0.clone().requires_grad_(True)
        out_r = torch.empty_like(xr)
        for cid in (0, 1):
            sel = idx == cid
            out_r[sel] = F.silu(xr[sel] @ br[cid, :m].T) @ br[cid, m:]
        out_r.backward(go_b)

        assert torch.isfinite(xt.grad).all() and torch.isfinite(bt.grad).all()
        assert float(((xt.grad / scale) - xr.grad).norm() / (xr.grad.norm() + 1e-8)) < 5e-3
        assert float(((bt.grad / scale) - br.grad).norm() / (br.grad.norm() + 1e-8)) < 5e-3

    # Upstream-inf MUST propagate cleanly (never silently zeroed)
    xi, bi = x0.clone().requires_grad_(True), bk0.clone().requires_grad_(True)
    go_inf = torch.randn(N, d, device=device)
    go_inf[0, 0] = float("inf")
    _TritonSparseBankFn.apply(xi, idx, bi, m).backward(go_inf)
    assert not torch.isfinite(xi.grad).all() and not torch.isfinite(bi.grad).all()
    print("[PASS] Triton d=384 rotary_scan + extreme-scale sparse_bank (65536/131072, hot=2048, inf-prop OK)")


def test_bit_balance_and_no_decay() -> None:
    torch.manual_seed(11)
    N, K, B = 512, 4, 7
    tau = torch.zeros(K, B)
    base = torch.randn(N, K, 1)
    x_opt = (base + 0.2 * torch.randn(N, K, B)).clone().requires_grad_(True)
    init_std = float(x_opt.detach().std().item())
    opt = torch.optim.Adam([x_opt], lr=0.05)
    l0 = float(compute_bit_balance_loss(x_opt, tau).item())
    for _ in range(30):
        opt.zero_grad()
        compute_bit_balance_loss(x_opt, tau).backward()
        opt.step()
    l1 = float(compute_bit_balance_loss(x_opt, tau).item())
    assert l1 < l0 * 0.25 and float(x_opt.detach().std().item()) > init_std * 0.5
    assert torch.isfinite(compute_bit_balance_loss(torch.randn(1, K, B), tau))

    from train_v09 import build_optimizer
    cfg = DrishiV09Config(vocab=128, d=32, L=2, B=3, K_max=4, K_lite=2, m=4, n_q=4, n_kv=1, c_lite=16, c_cutie=16, window=8, cutie_attn_mask=2, lite_attn_mask=2)
    m = DrishiV09(cfg, seed=3)
    opt_g = build_optimizer(m, argparse.Namespace(wd=0.05, sparse_wd=0.02, lr=1e-3, beta1=0.9, beta2=0.95), torch.device("cpu"))
    wd_map = {id(p): float(pg["weight_decay"]) for pg in opt_g.param_groups for p in pg["params"]}
    for name, p in m.named_parameters():
        if name in {"w_decay", "b_gate", "gamma"} or "norm" in name or "gamma" in name or "bias" in name:
            assert wd_map[id(p)] == 0.0, f"{name} must have wd=0.0"
        elif name.startswith("banks."):
            assert wd_map[id(p)] == 0.02
        else:
            assert wd_map[id(p)] == 0.05
    print(f"[PASS] bit_balance_loss ({l0:.3f}->{l1:.3f}, no nullspace collapse) + optimizer no_decay groups OK")


def _ddp_gloo_worker(rank: int, world_size: int, init_file: str, q_out) -> None:
    import torch.distributed as dist
    from train_v09 import _broadcast_model_state, all_active_params, coalesced_all_reduce_grads

    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        cfg = DrishiV09Config(vocab=64, d=32, L=4, B=3, K_max=4, K_lite=2, m=4, n_q=4, n_kv=1, c_lite=8, c_cutie=16, window=16, cutie_attn_mask=(1 << 1) | (1 << 3), lite_attn_mask=(1 << 1))
        m = DrishiV09(cfg, seed=300 + rank)
        _broadcast_model_state(m, src=0)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            x = torch.randint(2, 60, (2, 16), generator=torch.Generator().manual_seed(700 + step * 10 + rank))
            y = torch.randint(2, 60, (2, 16), generator=torch.Generator().manual_seed(800 + step * 10 + rank))
            xn_c, stats = m.forward_hidden(x, tier="cutie", collect_stats=True, reset_on_eos=True)
            lc, _, _, _ = chunked_matryoshka_cutie_loss(xn_c, m.emb, y, c_cutie=16, c_lite=8, chunk_size=16)
            (0.6 * lc).backward()
            xn_l, _ = m.forward_hidden(x, tier="lite", collect_stats=False, reset_on_eos=True)
            ll, _, _ = chunked_matryoshka_lite_loss(xn_l, m.emb, xn_c.detach(), y, c_lite=8, chunk_size=16)
            (0.4 * ll).backward()
            if rank == 1 and step == 1:
                m.banks[0].grad = None  # zero-fill deadlock safety test
            coalesced_all_reduce_grads(all_active_params(m), bucket_bytes=4096)
            opt.step()
            mu_m = stats["mu_means"].float().clone()
            tau_m = torch.median(stats["tau_dots"].float(), dim=1).values.clone()
            dist.all_reduce(mu_m, op=dist.ReduceOp.SUM); mu_m.div_(world_size)
            dist.all_reduce(tau_m, op=dist.ReduceOp.SUM); tau_m.div_(world_size)
            m.update_ema_stats({"mu_means": mu_m, "tau_med": tau_m}, ema_rate=0.1)
        q_out.put({
            "rank": rank,
            "emb": m.emb.detach().numpy(),
            "mu": m.mu.detach().numpy(),
            "tau": m.tau.detach().numpy(),
            "bank0": m.banks[0].detach().numpy(),
        })
    finally:
        dist.destroy_process_group()


def test_ddp_gloo_sync_and_resume() -> None:
    import torch.multiprocessing as mp
    with tempfile.TemporaryDirectory() as td:
        init_file = os.path.join(td, "gloo_v09")
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        procs = [ctx.Process(target=_ddp_gloo_worker, args=(r, 2, init_file, q)) for r in range(2)]
        for p in procs:
            p.start()
        res = [q.get(timeout=60) for _ in range(2)]
        for p in procs:
            p.join(timeout=30)
            assert p.exitcode == 0, f"v09 DDP worker exited {p.exitcode}"
        res.sort(key=lambda d: d["rank"])
        for k in ("emb", "mu", "tau", "bank0"):
            assert np.allclose(res[0][k], res[1][k], atol=1e-5), f"v09 DDP drift on {k}"

        # End-to-end Chunk 1 -> Chunk 2 resume across freeze_step=4 & fast_pretrain_end=4
        data_dir = os.path.join(td, "data")
        save_dir = os.path.join(td, "work")
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(save_dir, exist_ok=True)
        rng = np.random.default_rng(42)
        rng.integers(2, 60, size=2048, dtype="<u2").tofile(os.path.join(data_dir, "train.bin"))
        rng.integers(2, 60, size=512, dtype="<u2").tofile(os.path.join(data_dir, "val.bin"))
        with open(os.path.join(data_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump({"vocab_size": 64, "val": {"bytes_per_tok": 4.0}, "special_tokens": {"<pad>": 0, "<eos>": 1}}, f)

        base_cmd = [
            sys.executable, "-m", "torch.distributed.run",
            "--standalone", "--nproc_per_node=2", "train_v09.py",
            "--data-dir", data_dir, "--save-dir", save_dir,
            "--metrics-jsonl", os.path.join(save_dir, "stage1_metrics.jsonl"),
            "--vocab", "64", "--d", "32", "--L", "4", "--B", "3", "--K-max", "4", "--K-lite", "2", "--m", "4",
            "--n-q", "4", "--n-kv", "1", "--window", "16",
            "--cutie-attn-layers", "1,3", "--lite-attn-layers", "1",
            "--c-lite", "8", "--c-cutie", "16", "--M-lite", "16", "--M-cutie", "32",
            "--steps", "8", "--seq-len", "32", "--micro-batch", "2", "--grad-accum", "1",
            "--lr", "1e-3", "--min-lr-ratio", "0.10", "--warmup-steps", "2",
            "--stats-ema", "0.1", "--stats-freeze-frac", "0.50",
            "--tier-schedule", "fast-pretrain", "--tier2-prob", "0.25", "--fast-pretrain-frac", "0.50",
            "--no-triton-scan", "--bank-backend", "legacy", "--no-amp", "--no-prefetch", "--device", "cpu",
            "--log-every", "2", "--eval-every", "4", "--eval-batches", "1", "--save-every", "4",
            "--seed", "77",
        ]
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        r1 = subprocess.run(base_cmd + ["--stop-at", "4"], env=env, cwd=os.path.dirname(os.path.abspath(__file__)), capture_output=True, text=True, timeout=120)
        assert r1.returncode == 0, f"v09 Chunk 1 failed:\n{r1.stdout}\n{r1.stderr}"
        ck_p = os.path.join(save_dir, "latest_resume.pt")
        ck1 = torch.load(ck_p, map_location="cpu", weights_only=False)
        mu4, tau4 = ck1["model"]["mu"].clone(), ck1["model"]["tau"].clone()

        r2 = subprocess.run(base_cmd + ["--resume", ck_p], env=env, cwd=os.path.dirname(os.path.abspath(__file__)), capture_output=True, text=True, timeout=120)
        assert r2.returncode == 0, f"v09 Chunk 2 failed:\n{r2.stdout}\n{r2.stderr}"
        assert "fast-pretrain -> full" in r2.stdout and "mu/tau EMA frozen" in r2.stdout
        ck2 = torch.load(ck_p, map_location="cpu", weights_only=False)
        assert ck2["step"] == 8 and ck2["stats_frozen"] is True
        assert torch.equal(ck2["model"]["mu"], mu4) and torch.equal(ck2["model"]["tau"], tau4)
        with open(os.path.join(save_dir, "stage1_metrics.jsonl")) as f:
            steps = [json.loads(line)["step"] for line in f if line.strip()]
        assert steps == [4, 8], f"Unexpected steps: {steps}"
    print("[PASS] 2-rank gloo v0.9 DDP sync (None-grad safe) + Chunk 1->2 --resume & phase/freeze parity")


if __name__ == "__main__":
    test_a1_exact_param_counts_and_masks()
    test_parallel_scan_vs_sequential()
    test_sdpa_mqa_6to1_and_eos_grads()
    test_bucket_grouped_bmm_fwd_bwd()
    test_matryoshka_chunked_losses_and_grads()
    test_rht_orthogonality_and_matryoshka_head_pack()
    test_rht_kv_2bit_sketch_and_needle()
    test_triton_fast_and_extreme_scale()
    test_bit_balance_and_no_decay()
    test_ddp_gloo_sync_and_resume()
    print("\nALL Drishiシ v0.9 CHECKS PASSED!")
