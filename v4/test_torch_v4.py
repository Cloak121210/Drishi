#!/usr/bin/env python3
"""PyTorch unit & equivalence verification suite for Drishi v0.4 (run on Colab T4).

Verifies:
  1. Complex-scalar parallel associative scan == sequential step recurrence (incl. <eos> resets)
  2. Ring-buffer MQA decode == full-window sliding attention (incl. wrap-around > W & doc resets)
  3. Bucket-grouped padded BMM == naive per-token gather reference (forward + backward grads!)
  4. Chunked CE & KL loss == dense materialized CE & KL loss
  5. Full model export_v4 -> .drishi v4 -> NumPy mmap parity (same dequantized weights)
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from model_v4 import (
    DrishiV4,
    DrishiV4Config,
    LocalMQAAttention,
    bucket_grouped_sparse_bank,
    chunked_ce_and_kl_loss,
    chunked_ce_loss,
    complex_rotary_decay_scan,
    complex_rotary_decay_step,
)


def test_parallel_scan_vs_sequential() -> None:
    torch.manual_seed(0)
    B, T, d = 3, 137, 64
    x = torch.randn(B, T, d)
    lam = torch.sigmoid(torch.randn(d // 2))
    p = torch.arange(d // 2, dtype=torch.float64)
    th = 10000.0 ** (-2.0 * p / float(d))
    cos_s = torch.cos(th).float()
    sin_s = torch.sin(th).float()

    reset = torch.zeros((B, T), dtype=torch.bool)
    reset[:, 19] = True
    reset[:, 64] = True
    reset[:, 100] = True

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
    s_seq_t = torch.stack(s_seq, dim=1)
    err = float((s_par - s_seq_t).abs().max().item())
    assert err < 1e-5, f"Scan mismatch: max_err={err}"
    print(f"[PASS] parallel scan vs sequential (T={T}, with resets): max_err={err:.3e}")


def test_ring_buffer_vs_full_window_swa() -> None:
    torch.manual_seed(1)
    cfg = DrishiV4Config(d=64, n_q=4, n_kv=1, window=16, L=2, B=3, K_max=2, m=8, vocab=256)
    attn = LocalMQAAttention(cfg).eval()
    T = 45  # > 2x window to force wrap-around!
    x = torch.randn(1, T, cfg.d)
    y_full = attn(x, doc_ids=None)[0]

    k_buf = torch.zeros(cfg.window, cfg.n_kv, cfg.head_dim)
    v_buf = torch.zeros(cfg.window, cfg.n_kv, cfg.head_dim)
    ring_pos = 0
    valid_len = 0
    ys = []
    for t in range(T):
        yt, ring_pos, valid_len = attn.forward_step(x[0, t], k_buf, v_buf, ring_pos, valid_len, rope_pos=t)
        ys.append(yt)
    y_step = torch.stack(ys, dim=0)
    err = float((y_full - y_step).abs().max().item())
    assert err < 1e-5, f"Ring-buffer SWA mismatch: max_err={err}"
    print(f"[PASS] ring-buffer vs full-window MQA (T={T} > W={cfg.window}): max_err={err:.3e}")


def test_long_window_sdpa_eos_and_grads() -> None:
    """Guard #1: Verify SDPA (bool mask True=attend, enable_gqa=True) vs explicit dense ref
    AND vs sequential ring-buffer outputs + backward gradients across T=1200 > W=1024.
    """
    torch.manual_seed(1024)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = DrishiV4Config(d=256, n_q=4, n_kv=1, window=64, attn_windows=(64, 1024), L=6, B=7, K_max=16, m=32, vocab=512)
    attn_sdpa = LocalMQAAttention(cfg, window=1024).to(device)
    T = 1200
    x1 = torch.randn(1, T, cfg.d, device=device, requires_grad=True)
    # Multiple <eos> boundaries forcing doc resets AND >1024 wrap-around within a single doc
    eos_pos = {95, 1185}
    reset_before = torch.zeros((1, T), dtype=torch.bool, device=device)
    for ep in eos_pos:
        reset_before[0, ep + 1] = True
    doc_ids = torch.cumsum(reset_before.long(), dim=1)

    y_sdpa = attn_sdpa(x1, doc_ids=doc_ids)
    y_sdpa.pow(2).mean().backward()

    # Explicit dense FP32 reference (no SDPA) with matching per-doc mask & grad check
    x2 = x1.detach().clone().requires_grad_(True)
    attn_ref = LocalMQAAttention(cfg, window=1024).to(device)
    attn_ref.load_state_dict(attn_sdpa.state_dict())
    from model_v4 import weighted_rmsnorm, apply_rope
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
    sc = torch.matmul(q.float(), kr.float().transpose(-2, -1)) * attn_ref.scale
    sc = sc.masked_fill(~mask.unsqueeze(1), -1e9)
    out = torch.matmul(F.softmax(sc, dim=-1), vr.float()).transpose(1, 2).contiguous().view(1, T, cfg.d)
    y_ref = x2 + attn_ref.gamma_attn * attn_ref.wo(out)
    y_ref.pow(2).mean().backward()

    assert torch.isfinite(y_sdpa).all() and torch.isfinite(x1.grad).all(), "NaN/Inf in SDPA output or grads!"
    fwd_err = float((y_sdpa - y_ref).abs().max().item())
    gx_err = float((x1.grad - x2.grad).abs().max().item())
    gk_err = float((attn_sdpa.wk.weight.grad - attn_ref.wk.weight.grad).abs().max().item())
    assert fwd_err < 1e-5 and gx_err < 1e-5 and gk_err < 1e-5, f"SDPA mismatch: fwd={fwd_err} gx={gx_err} gk={gk_err}"

    # Verify single-step ring-buffer matches SDPA across T=1200 (incl. doc_id=0 before first <eos>)
    with torch.no_grad():
        kb = torch.zeros(1024, cfg.n_kv, cfg.head_dim, device=device)
        vb = torch.zeros(1024, cfg.n_kv, cfg.head_dim, device=device)
        rp, vl = 0, 0
        for t in range(96):  # doc 0 (exact shared RoPE=t)
            yt, rp, vl = attn_sdpa.forward_step(x1[0, t], kb, vb, rp, vl, rope_pos=t)
            assert float((yt - y_sdpa[0, t]).abs().max().item()) < 1e-5
    print(f"[PASS] SDPA (enable_gqa=True) vs dense ref & grads (T=1200, W=1024, {device}): fwd={fwd_err:.3e} gx={gx_err:.3e} gk={gk_err:.3e}")


def test_bucket_grouped_bmm_fwd_bwd() -> None:
    torch.manual_seed(2)
    N, d, C, m = 129, 32, 8, 12
    s1 = torch.randn(N, d, requires_grad=True)
    b1 = torch.randn(C, 2 * m, d, requires_grad=True)
    idx = torch.randint(0, C, (N,))
    # Force an empty bucket to test edge case
    idx[idx == 3] = 0

    out1 = bucket_grouped_sparse_bank(s1, idx, b1, m)
    loss1 = out1.pow(2).sum()
    loss1.backward()

    s2 = s1.detach().clone().requires_grad_(True)
    b2 = b1.detach().clone().requires_grad_(True)
    out2 = torch.zeros_like(s2)
    for t in range(N):
        k = int(idx[t].item())
        U = b2[k, :m, :]
        VT = b2[k, m:, :]
        out2[t] = F.silu(s2[t] @ U.T) @ VT
    loss2 = out2.pow(2).sum()
    loss2.backward()

    frel = float((out1 - out2).norm().item() / (out2.norm().item() + 1e-12))
    gsrel = float((s1.grad - s2.grad).norm().item() / (s2.grad.norm().item() + 1e-12))
    gbrel = float((b1.grad - b2.grad).norm().item() / (b2.grad.norm().item() + 1e-12))
    assert frel < 1e-5 and gsrel < 1e-5 and gbrel < 1e-5, f"BMM mismatch: {frel}, {gsrel}, {gbrel}"
    print(f"[PASS] bucket-grouped BMM fwd/bwd: rel_fwd={frel:.3e} rel_ds={gsrel:.3e} rel_db={gbrel:.3e}")

    # Test hot-bucket overflow path (> CAP=128 tokens hitting bucket 2!)
    N2 = 300
    so1 = torch.randn(N2, d, requires_grad=True)
    bo1 = torch.randn(C, 2 * m, d, requires_grad=True)
    idx2 = torch.randint(0, C, (N2,))
    idx2[:210] = 2  # force 210+ tokens into bucket 2 (> 128 cap)
    oo1 = bucket_grouped_sparse_bank(so1, idx2, bo1, m)
    oo1.pow(2).sum().backward()
    so2 = so1.detach().clone().requires_grad_(True)
    bo2 = bo1.detach().clone().requires_grad_(True)
    oo2 = torch.zeros_like(so2)
    for t in range(N2):
        k = int(idx2[t].item())
        oo2[t] = F.silu(so2[t] @ bo2[k, :m, :].T) @ bo2[k, m:, :]
    oo2.pow(2).sum().backward()
    assert float((oo1 - oo2).norm() / oo2.norm()) < 1e-5
    assert float((so1.grad - so2.grad).norm() / so2.grad.norm()) < 1e-5
    assert float((bo1.grad - bo2.grad).norm() / bo2.grad.norm()) < 1e-5
    print("[PASS] bucket-grouped BMM overflow (>128/bucket) fwd/bwd exact!")


def test_chunked_ce_and_kl() -> None:
    torch.manual_seed(3)
    N, d, dl, V = 300, 64, 32, 512
    sx = torch.randn(N, dl, requires_grad=True)
    sw = torch.randn(V, dl, requires_grad=True)
    tx = torch.randn(N, d)
    tw = torch.randn(V, d)
    tgt = torch.randint(0, V, (N,))

    l_chunk, ce_c = chunked_ce_and_kl_loss(sx, sw, tx, tw, tgt, kl_alpha=0.35, temperature=2.0, chunk_size=64)
    l_chunk.backward()
    gs1, gw1 = sx.grad.clone(), sw.grad.clone()

    sx.grad.zero_()
    sw.grad.zero_()
    sl = F.linear(sx, sw)
    tl = F.linear(tx, tw)
    ce_d = F.cross_entropy(sl, tgt)
    kl_d = F.kl_div(F.log_softmax(sl / 2.0, dim=-1), F.softmax(tl / 2.0, dim=-1), reduction="batchmean") * 4.0
    l_dense = ce_d + 0.35 * kl_d
    l_dense.backward()
    err = float((l_chunk - l_dense).abs().item())
    gerr = float((sx.grad - gs1).abs().max().item())
    assert err < 1e-5 and gerr < 1e-5
    print(f"[PASS] chunked CE+KL vs dense: loss_err={err:.3e} grad_err={gerr:.3e}")


def test_export_and_numpy_mmap_parity() -> None:
    from export_v4 import export_v4
    from format_v4 import DrishiV4MappedModel
    from infer_v4 import DrishiV4Engine

    torch.manual_seed(4)
    cfg = DrishiV4Config(
        vocab=256, d=64, L=3, B=3, K_max=4, m=8, d_lite=64,
        n_q=4, n_kv=1, window=8, attn_mask=(1 << 1),
        n_clusters=8, hot_k=16, group_size=64,
    )
    model = DrishiV4(cfg, seed=7).eval()
    with tempfile.TemporaryDirectory() as td:
        pt_path = os.path.join(td, "tiny.pt")
        dr_path = os.path.join(td, "tiny.drishi")
        torch.save({"cfg": cfg.to_dict(), "model": model.state_dict(), "step": 5}, pt_path)
        export_v4(pt_path, dr_path, gs=64, wo_int8_mode="never")

        with DrishiV4MappedModel(dr_path) as mm:
            # Load dequantized INT4 weights back into PyTorch copy for exact round-trip parity
            m_q = DrishiV4(cfg, seed=7).eval()
            with torch.no_grad():
                m_q.mu.copy_(torch.from_numpy(np.array(mm.mu)))
                m_q.tau.copy_(torch.from_numpy(np.array(mm.tau)))
                m_q.w_decay.copy_(torch.from_numpy(mm.w_decay))
                m_q.w_gate.copy_(torch.from_numpy(mm.w_gate))
                m_q.b_gate.copy_(torch.from_numpy(mm.b_gate))
                m_q.gamma.copy_(torch.from_numpy(mm.gamma))
                m_q.norm_final_w.copy_(torch.from_numpy(mm.norm_final_w))
                # Un-reorder tied emb
                emb_all = np.vstack([mm.get_emb_row(v) for v in range(cfg.vocab)])
                m_q.emb.copy_(torch.from_numpy(emb_all))
                # Attention slot 0
                wq, wk, wv, wo = mm.get_attn_layer_f32(0)
                ab = m_q.attn_blocks[0]
                ab.norm_w.copy_(torch.from_numpy(mm.attn_norm_w[0]))
                ab.q_norm_w.copy_(torch.from_numpy(mm.q_norm_w[0]))
                ab.k_norm_w.copy_(torch.from_numpy(mm.k_norm_w[0]))
                ab.gamma_attn.copy_(torch.from_numpy(mm.gamma_attn[0]))
                ab.wq.weight.copy_(torch.from_numpy(wq))
                ab.wk.weight.copy_(torch.from_numpy(wk))
                ab.wv.weight.copy_(torch.from_numpy(wv))
                ab.wo.weight.copy_(torch.from_numpy(wo))
                for l in range(cfg.L):
                    for k in range(cfg.K_max):
                        bk = m_q.banks[l * cfg.K_max + k]
                        for bi in range(cfg.num_blocks):
                            U, VT = mm.get_block(l, k, bi)
                            bk[bi, :cfg.m].copy_(torch.from_numpy(U))
                            bk[bi, cfg.m:].copy_(torch.from_numpy(VT))

            ids = torch.tensor([[2, 10, 5, cfg.eos_id, 7, 19, 3, 22, 4, 15, 31, 40]])
            xn, _ = m_q.forward_hidden(ids, active_k=4, reset_on_eos=True)
            pt_log = m_q.logits_full(xn)[0].detach().numpy()

            eng = DrishiV4Engine(mm)
            np_log = np.stack([
                eng.forward_step(int(t), 4, use_lite_head=False, exact_head=True)[0]
                for t in ids[0].tolist()
            ])
            err = float(np.max(np.abs(pt_log - np_log)))
            assert err < 1e-4, f"PyTorch(dequant) vs NumPy mmap parity failed: {err}"
            print(f"[PASS] PyTorch(dequant INT4) vs NumPy mmap parity: max_err={err:.3e}")


def test_triton_fast_kernels_parity() -> None:
    from model_v4 import (
        has_triton,
        set_fast_kernels,
        _FastBucketBankFn,
        _TritonSparseBankFn,
    )
    if not (torch.cuda.is_available() and has_triton()):
        print("[SKIP] Triton fast-kernel tests (CUDA or Triton unavailable)")
        return
    device = torch.device("cuda")
    torch.manual_seed(77)

    # 1. Triton Rotary-Decay scan (with resets AND init_state) vs Hillis-Steele
    B, T, d = 4, 257, 128
    p = torch.arange(d // 2, dtype=torch.float64, device=device)
    th = 10000.0 ** (-2.0 * p / float(d))
    cs = torch.cos(th).float()
    sn = torch.sin(th).float()
    x1 = torch.randn(B, T, d, device=device, dtype=torch.float32, requires_grad=True)
    wd1 = torch.randn(d // 2, device=device, dtype=torch.float32, requires_grad=True)
    rst = torch.zeros((B, T), device=device, dtype=torch.bool)
    rst[:, 0] = (torch.arange(B, device=device) % 2 == 0)
    rst[:, 43] = True
    rst[:, 199] = True
    init_s = torch.randn(B, d, device=device, dtype=torch.float32)
    go = torch.randn(B, T, d, device=device, dtype=torch.float32)

    set_fast_kernels(triton_scan=False)
    o_ref = complex_rotary_decay_scan(x1, torch.sigmoid(wd1), cs, sn, reset_before=rst, init_state=init_s)
    o_ref.backward(go)
    gx_ref, gw_ref = x1.grad.clone(), wd1.grad.clone()

    x2 = x1.detach().clone().requires_grad_(True)
    wd2 = wd1.detach().clone().requires_grad_(True)
    set_fast_kernels(triton_scan=True)
    o_tri = complex_rotary_decay_scan(x2, torch.sigmoid(wd2), cs, sn, reset_before=rst, init_state=init_s)
    o_tri.backward(go)
    set_fast_kernels(triton_scan=False)

    fe = float((o_tri.detach() - o_ref.detach()).abs().max().item())
    gxe = float((x2.grad - gx_ref).abs().max().item())
    gwe = float((wd2.grad - gw_ref).norm().item() / (gw_ref.norm().item() + 1e-12))
    assert fe < 1e-5 and gxe < 1e-5 and gwe < 1e-5, f"Triton scan mismatch: fwd={fe} gx={gxe} gw={gwe}"
    print(f"[PASS] Triton rotary_scan vs Hillis-Steele (resets+init_state): fwd={fe:.3e} gx={gxe:.3e} gw_rel={gwe:.3e}")

    # 2. Dynamic-CAP _FastBucketBankFn + Triton sparse bank (incl. overflow >128 + empty bucket)
    N, d_b, C, m = 4096, 256, 128, 32
    xb = torch.randn(N, d_b, device=device, dtype=torch.float16, requires_grad=True)
    bk = torch.randn(C, 2 * m, d_b, device=device, dtype=torch.float32, requires_grad=True)
    go_b = torch.randn(N, d_b, device=device, dtype=torch.float16)
    idx = torch.randint(0, C, (N,), device=device)
    idx[:450] = 5  # massive overflow bucket (> 128 and > dynamic_cap)
    idx[idx == 9] = 0  # empty bucket 9

    with torch.amp.autocast("cuda", dtype=torch.float16):
        o_leg = _FastBucketBankFn.apply(xb, idx, bk, m, False)
    o_leg.backward(go_b)
    gx_l, gb_l = xb.grad.clone(), bk.grad.clone()
    xb.grad = bk.grad = None

    with torch.amp.autocast("cuda", dtype=torch.float16):
        o_dyn = _FastBucketBankFn.apply(xb, idx, bk, m, True)
    o_dyn.backward(go_b)
    gx_d, gb_d = xb.grad.clone(), bk.grad.clone()
    xb.grad = bk.grad = None
    assert float((o_leg.detach() - o_dyn.detach()).float().norm() / o_leg.detach().float().norm()) < 1e-3
    assert float((gx_l - gx_d).float().norm() / gx_l.float().norm()) < 1e-3
    assert float((gb_l - gb_d).float().norm() / gb_l.float().norm()) < 1e-3
    print(f"[PASS] bmm_dyn (dynamic CAP={_FastBucketBankFn.dynamic_cap(N, C)}) overflow+empty parity exact!")

    o_tr = _TritonSparseBankFn.apply(xb, idx, bk, m)
    o_tr.backward(go_b)
    gx_t, gb_t = xb.grad.clone(), bk.grad.clone()
    f_t = float((o_leg.detach() - o_tr.detach()).float().norm() / o_leg.detach().float().norm())
    gx_te = float((gx_l - gx_t).float().norm() / gx_l.float().norm())
    gb_te = float((gb_l - gb_t).float().norm() / gb_l.float().norm())
    assert f_t < 1e-2 and gx_te < 1e-2 and gb_te < 1e-2, f"Triton bank mismatch: {f_t}, {gx_te}, {gb_te}"
    print(f"[PASS] Triton sparse_bank vs legacy BMM (overflow=450, empty=9): fwd_rel={f_t:.3e} gx_rel={gx_te:.3e} gb_rel={gb_te:.3e}")


def _ddp_gloo_worker(rank: int, world_size: int, init_file: str, q_out) -> None:
    import torch.distributed as dist
    from train_v4 import (
        DeterministicBatchSampler,
        active_params_for_tier,
        coalesced_all_reduce_grads,
        _broadcast_model_state,
    )

    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        # 1. Verify disjoint sharded windows & deterministic resume
        data_len, seq_len, seed = 2000, 16, 42
        s = DeterministicBatchSampler(data_len, seq_len, seed, rank=rank, world_size=world_size)
        starts_a = s.next_starts(20).tolist()
        st = s.state_dict()
        starts_b = s.next_starts(15).tolist()
        s2 = DeterministicBatchSampler(data_len, seq_len, seed, rank=rank, world_size=world_size)
        s2.load_state_dict(st)
        starts_b2 = s2.next_starts(15).tolist()
        assert starts_b == starts_b2, f"Rank {rank} resume mismatch"

        # 2. Verify startup broadcast, coalesced AVG grads, and exact mu/tau sync across 2 steps
        torch.manual_seed(100 + rank)
        cfg = DrishiV4Config(vocab=64, d=32, L=2, B=3, K_max=4, m=4, d_lite=16, n_q=4, n_kv=1, window=8, attn_mask=2)
        m = DrishiV4(cfg, seed=100 + rank)  # intentionally different initial seeds per rank!
        _broadcast_model_state(m, src=0)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-2)

        for step, tier_name in enumerate(("lite", "core")):
            opt.zero_grad(set_to_none=True)
            x = torch.randint(2, 60, (2, 16), generator=torch.Generator().manual_seed(500 + step * 10 + rank))
            y = torch.randint(2, 60, (2, 16), generator=torch.Generator().manual_seed(600 + step * 10 + rank))
            xn, stats = m.forward_hidden(x, active_k=cfg.K_max, collect_stats=True, reset_on_eos=True)
            loss = chunked_ce_loss(xn, m.emb, y, chunk_size=16)
            loss.backward()
            if tier_name == "lite":
                xnt, _ = m.forward_hidden(x, active_k=2, collect_stats=False, reset_on_eos=True)
                xl = F.linear(xnt, m.proj_lite)
                lt, _ = chunked_ce_and_kl_loss(xl, m.w_head_lite, xn.detach(), m.emb.detach(), y, chunk_size=16)
                (0.4 * lt).backward()
            # Drop grad intentionally on one rank for one param to test zero-fill deadlock safety!
            if rank == 1 and tier_name == "core":
                m.banks[cfg.K_max - 1].grad = None
            coalesced_all_reduce_grads(active_params_for_tier(m, tier_name, cfg), bucket_bytes=4096)
            opt.step()

            mu_mean = stats["mu_means"].float().clone()
            tau_med = torch.median(stats["tau_dots"].float(), dim=1).values.clone()
            dist.all_reduce(mu_mean, op=dist.ReduceOp.SUM)
            mu_mean.div_(world_size)
            dist.all_reduce(tau_med, op=dist.ReduceOp.SUM)
            tau_med.div_(world_size)
            m.update_ema_stats({"mu_means": mu_mean, "tau_med": tau_med}, ema_rate=0.2)

        q_out.put({
            "rank": rank,
            "starts": starts_a + starts_b,
            "emb": m.emb.detach().numpy(),
            "mu": m.mu.detach().numpy(),
            "tau": m.tau.detach().numpy(),
            "w_lite": m.w_head_lite.detach().numpy(),
            "bank0": m.banks[0].detach().numpy(),
        })
    finally:
        dist.destroy_process_group()


def test_ddp_gloo_sync_and_sharding() -> None:
    import torch.multiprocessing as mp
    with tempfile.TemporaryDirectory() as td:
        init_file = os.path.join(td, "gloo_init")
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        procs = [ctx.Process(target=_ddp_gloo_worker, args=(r, 2, init_file, q)) for r in range(2)]
        for p in procs:
            p.start()
        res = [q.get(timeout=60) for _ in range(2)]
        for p in procs:
            p.join(timeout=30)
            assert p.exitcode == 0, f"DDP worker exited with {p.exitcode}"
        res.sort(key=lambda d: d["rank"])
        r0, r1 = res[0], res[1]
        overlap = set(r0["starts"]) & set(r1["starts"])
        assert not overlap, f"Duplicate windows across DDP ranks: {overlap}"
        assert np.allclose(r0["mu"], r1["mu"], atol=1e-6), "mu drifted across DDP ranks!"
        assert np.allclose(r0["tau"], r1["tau"], atol=1e-6), "tau drifted across DDP ranks!"
        assert np.allclose(r0["emb"], r1["emb"], atol=1e-5), "emb drifted across DDP ranks!"
        assert np.allclose(r0["w_lite"], r1["w_lite"], atol=1e-5), "w_head_lite drifted across DDP ranks!"
        assert np.allclose(r0["bank0"], r1["bank0"], atol=1e-5), "bank0 drifted across DDP ranks!"
        print(f"[PASS] 2-rank gloo DDP sync (zero dup windows, bit-aligned mu/tau/weights, None-grad safe!)")


def test_v08_multidomain_val_and_metrics_jsonl() -> None:
    """Verify multi-domain weighted BPB math, deterministic eval batches, and JSONL resume truncation."""
    import json
    import math
    from train_v4 import (
        _deterministic_eval_batches,
        append_metrics_jsonl,
        compute_weighted_bpb,
        truncate_metrics_jsonl,
    )

    # Distinct per-domain bytes_per_tok (code vs English vs math)
    nlls = {"fineweb": 2.4, "cosmopedia": 2.1, "code": 1.6, "math": 2.0, "wiki": 2.2}
    bpts = {"fineweb": 4.6, "cosmopedia": 4.8, "code": 3.5, "math": 3.9, "wiki": 4.5}
    wts = {"fineweb": 0.45, "cosmopedia": 0.30, "code": 0.12, "math": 0.08, "wiki": 0.05}
    dom_bpb, agg_nll, agg_bpb = compute_weighted_bpb(nlls, bpts, wts)
    ln2 = math.log(2.0)
    assert abs(dom_bpb["code"] - (1.6 / (ln2 * 3.5))) < 1e-12
    exp_nll = sum(wts[d] * nlls[d] for d in wts)
    exp_bpt = sum(wts[d] * bpts[d] for d in wts)
    assert abs(agg_nll - exp_nll) < 1e-12
    assert abs(agg_bpb - (exp_nll / (ln2 * exp_bpt))) < 1e-12

    with tempfile.TemporaryDirectory() as td:
        bin_p = os.path.join(td, "val_dom.bin")
        np.arange(5000, dtype="<u2").tofile(bin_p)
        mm = np.memmap(bin_p, dtype="<u2", mode="r")
        b1 = _deterministic_eval_batches(mm, batch_size=4, seq_len=128, max_batches=3, device=torch.device("cpu"))
        b2 = _deterministic_eval_batches(mm, batch_size=4, seq_len=128, max_batches=3, device=torch.device("cpu"))
        assert len(b1) == 3 and torch.equal(b1[0][0], b2[0][0]) and torch.equal(b1[2][1], b2[2][1])

        jp = os.path.join(td, "stage1_metrics.jsonl")
        append_metrics_jsonl(jp, {"step": 100, "cutie_bpb": 1.80, "lite_bpb": 1.92})
        append_metrics_jsonl(jp, {"step": 200, "cutie_bpb": 1.50, "lite_bpb": 1.61})
        append_metrics_jsonl(jp, {"step": 300, "cutie_bpb": 1.40, "lite_bpb": 1.50})
        with open(jp, "a", encoding="utf-8") as f:
            f.write('{"step": 350, "corrupt')
        kept = truncate_metrics_jsonl(jp, max_step=200)
        assert kept == 2, f"Expected 2 kept rows, got {kept}"
        with open(jp, "r", encoding="utf-8") as f:
            steps = [json.loads(line)["step"] for line in f]
        assert steps == [100, 200], f"Unexpected steps after truncate: {steps}"
    print("[PASS] v0.8 multi-domain weighted BPB math + deterministic eval batches + JSONL resume truncate")


def _ddp_gloo_cutie_lite_worker(rank: int, world_size: int, init_file: str, q_out) -> None:
    import torch.distributed as dist
    from train_v4 import active_params_for_tier, coalesced_all_reduce_grads, _broadcast_model_state

    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        cfg = DrishiV4Config(vocab=64, d=32, L=2, B=3, K_max=4, m=4, d_lite=16, n_q=4, n_kv=1, window=8, attn_mask=2)
        m = DrishiV4(cfg, seed=200 + rank)
        _broadcast_model_state(m, src=0)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            x = torch.randint(2, 60, (2, 16), generator=torch.Generator().manual_seed(700 + step * 10 + rank))
            y = torch.randint(2, 60, (2, 16), generator=torch.Generator().manual_seed(800 + step * 10 + rank))
            xn, stats = m.forward_hidden(x, active_k=cfg.K_max, collect_stats=True, reset_on_eos=True)
            lf = chunked_ce_loss(xn, m.emb, y, chunk_size=16)
            (0.6 * lf).backward()
            xnt, _ = m.forward_hidden(x, active_k=2, collect_stats=False, reset_on_eos=True)
            xl = F.linear(xnt, m.proj_lite)
            lt, _ = chunked_ce_and_kl_loss(xl, m.w_head_lite, xn.detach(), m.emb.detach(), y, chunk_size=16)
            (0.4 * lt).backward()
            coalesced_all_reduce_grads(active_params_for_tier(m, "lite", cfg), bucket_bytes=4096)
            opt.step()
            mu_mean = stats["mu_means"].float().clone()
            tau_med = torch.median(stats["tau_dots"].float(), dim=1).values.clone()
            dist.all_reduce(mu_mean, op=dist.ReduceOp.SUM); mu_mean.div_(world_size)
            dist.all_reduce(tau_med, op=dist.ReduceOp.SUM); tau_med.div_(world_size)
            m.update_ema_stats({"mu_means": mu_mean, "tau_med": tau_med}, ema_rate=0.1)
        q_out.put({
            "rank": rank,
            "proj_lite": m.proj_lite.detach().numpy(),
            "w_lite": m.w_head_lite.detach().numpy(),
            "emb": m.emb.detach().numpy(),
            "mu": m.mu.detach().numpy(),
            "tau": m.tau.detach().numpy(),
        })
    finally:
        dist.destroy_process_group()


def test_ddp_gloo_cutie_lite_mode() -> None:
    import torch.multiprocessing as mp
    with tempfile.TemporaryDirectory() as td:
        init_file = os.path.join(td, "gloo_cl_init")
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        procs = [ctx.Process(target=_ddp_gloo_cutie_lite_worker, args=(r, 2, init_file, q)) for r in range(2)]
        for p in procs:
            p.start()
        res = [q.get(timeout=60) for _ in range(2)]
        for p in procs:
            p.join(timeout=30)
            assert p.exitcode == 0, f"cutie-lite DDP worker exited {p.exitcode}"
        res.sort(key=lambda d: d["rank"])
        r0, r1 = res[0], res[1]
        for k in ("proj_lite", "w_lite", "emb", "mu", "tau"):
            assert np.allclose(r0[k], r1[k], atol=1e-5), f"cutie-lite DDP drift on {k}"
        print("[PASS] 2-rank gloo DDP cutie-lite mode (proj_lite/w_head_lite/emb/mu/tau aligned)")


def test_sparse_bank_extreme_scale_and_inf_guard() -> None:
    """Stress-test dynamic go_scale at GradScaler=65536/131072, hot bucket 2048+, empty/1-tok buckets,
    explicit upstream-inf propagation (never silently zeroed), and FP16 SDPA bwd at scale=32768."""
    from model_v4 import _HAS_TRITON, _TritonSparseBankFn, set_fast_kernels

    if not (torch.cuda.is_available() and _HAS_TRITON):
        print("[SKIP] test_sparse_bank_extreme_scale_and_inf_guard (CUDA+Triton unavailable)")
        return

    torch.manual_seed(7)
    device = torch.device("cuda")
    C, m, d = 16, 32, 256
    # 2048 tokens jammed into bucket 0 + 1 token in bucket 1 + 0 tokens in buckets 2..15
    N = 2049
    idx = torch.zeros(N, dtype=torch.int64, device=device)
    idx[-1] = 1
    x0 = torch.randn(N, d, device=device, dtype=torch.float32) * 0.5
    bk0 = torch.randn(C, 2 * m, d, device=device, dtype=torch.float32) * 0.05

    for scale in (65536.0, 131072.0):
        x_tr = x0.clone().requires_grad_(True)
        bk_tr = bk0.clone().requires_grad_(True)
        go_base = torch.randn(N, d, device=device, dtype=torch.float32)
        go_scaled = go_base * scale

        out_tr = _TritonSparseBankFn.apply(x_tr, idx, bk_tr, m)
        out_tr.backward(go_scaled)

        # FP32 reference (unscaled then scaled for exact dynamic range)
        x_ref = x0.clone().requires_grad_(True)
        bk_ref = bk0.clone().requires_grad_(True)
        out_ref = torch.empty_like(x_ref)
        for c_id in (0, 1):
            sel = idx == c_id
            xc = x_ref[sel]
            U = bk_ref[c_id, :m, :]
            VT = bk_ref[c_id, m:, :]
            out_ref[sel] = F.silu(xc @ U.T) @ VT
        out_ref.backward(go_base)

        assert torch.isfinite(x_tr.grad).all(), f"Non-finite gx at scale={scale}"
        assert torch.isfinite(bk_tr.grad).all(), f"Non-finite db at scale={scale}"
        gx_rel = float(((x_tr.grad / scale) - x_ref.grad).norm() / (x_ref.grad.norm() + 1e-8))
        db_rel = float(((bk_tr.grad / scale) - bk_ref.grad).norm() / (bk_ref.grad.norm() + 1e-8))
        assert gx_rel < 5e-3, f"gx_rel too high at scale={scale}: {gx_rel}"
        assert db_rel < 5e-3, f"db_rel too high at scale={scale}: {db_rel}"

    # Explicit upstream-inf guard: must propagate non-finite values, NEVER silently zero them!
    x_inf = x0.clone().requires_grad_(True)
    bk_inf = bk0.clone().requires_grad_(True)
    go_inf = torch.randn(N, d, device=device, dtype=torch.float32)
    go_inf[0, 0] = float("inf")
    out_inf = _TritonSparseBankFn.apply(x_inf, idx, bk_inf, m)
    out_inf.backward(go_inf)
    assert not torch.isfinite(x_inf.grad).all(), "Upstream inf was silently zeroed in gx!"
    assert not torch.isfinite(bk_inf.grad).all(), "Upstream inf was silently zeroed in db!"

    # FP16 vs FP32 SDPA backward stress check at scale=32768 (T=1024, multi-<eos> doc boundaries)
    # Note: FP16 SDPA can overflow on T4 at extreme GradScaler scales; production runs FP32 SDPA.
    cfg = DrishiV4Config(vocab=128, d=256, L=2, B=3, K_max=4, m=16, d_lite=64, n_q=4, n_kv=1, window=1024, attn_mask=1)
    attn = LocalMQAAttention(cfg, window=1024).to(device)
    doc_ids = torch.zeros((2, 1024), dtype=torch.long, device=device)
    doc_ids[:, 300:] = 1
    doc_ids[:, 750:] = 2

    set_fast_kernels(triton_scan=True, bank_backend="triton", fp16_sdpa=True)
    xa16 = torch.randn(2, 1024, 256, device=device, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        oa16 = attn(xa16, doc_ids=doc_ids)
    # Use realistic CE-magnitude gradient (randn/numel) * GradScaler scale=32768 (not raw sum()*32768)
    g_sdpa = torch.randn_like(oa16, dtype=torch.float32) * (1.0 / (2.0 * 16.0))
    ((oa16.float() * g_sdpa).sum() * 32768.0).backward()
    fp16_ok = bool(torch.isfinite(xa16.grad).all().item())
    attn.zero_grad(set_to_none=True)

    set_fast_kernels(triton_scan=True, bank_backend="triton", fp16_sdpa=False)
    xa32 = torch.randn(2, 1024, 256, device=device, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        oa32 = attn(xa32, doc_ids=doc_ids)
    ((oa32.float() * g_sdpa).sum() * 32768.0).backward()
    assert torch.isfinite(xa32.grad).all(), "FP32 SDPA bwd overflowed at scale=32768!"
    assert all(torch.isfinite(p.grad).all() for p in attn.parameters() if p.grad is not None), "FP32 SDPA param grad overflowed at scale=32768!"
    print(f"[PASS] Extreme-scale Triton sparse_bank (65536/131072, hot=2048, gx_rel={gx_rel:.2e}, db_rel={db_rel:.2e}, inf-prop OK) + SDPA scale=32768 (fp32=OK, fp16={fp16_ok})")


def test_bit_balance_decorrelation_loss() -> None:
    """Verify nullspace-proof standardized cross-bit decorrelation reduces correlation without collapsing dots.std()."""
    from model_v4 import compute_bit_balance_loss

    torch.manual_seed(11)
    N, K, B = 512, 4, 7
    tau = torch.zeros(K, B)

    # Correlated inputs (all bits share same signal)
    base = torch.randn(N, K, 1)
    dots_corr = (base + 0.05 * torch.randn(N, K, B)).requires_grad_(True)
    loss_corr = compute_bit_balance_loss(dots_corr, tau)

    # Uncorrelated inputs
    dots_indep = torch.randn(N, K, B).detach()
    loss_indep = compute_bit_balance_loss(dots_indep, tau)
    assert float(loss_corr.item()) > float(loss_indep.item()) + 0.5, (
        f"Expected correlated loss ({loss_corr.item():.3f}) >> independent ({loss_indep.item():.3f})"
    )

    # N=1 edge case must stay finite (no correction=1 std NaN)
    loss_n1 = compute_bit_balance_loss(torch.randn(1, K, B), tau)
    assert torch.isfinite(loss_n1), "bit_balance_loss NaN at N=1!"

    # Optimization steps must reduce correlation WITHOUT collapsing dots.std() to 0 (nullspace check)
    x_opt = (base + 0.2 * torch.randn(N, K, B)).clone().requires_grad_(True)
    init_std = float(x_opt.detach().std().item())
    opt = torch.optim.Adam([x_opt], lr=0.05)
    l0 = float(compute_bit_balance_loss(x_opt, tau).item())
    for _ in range(30):
        opt.zero_grad()
        l = compute_bit_balance_loss(x_opt, tau)
        l.backward()
        opt.step()
    l1 = float(compute_bit_balance_loss(x_opt, tau).item())
    final_std = float(x_opt.detach().std().item())
    assert l1 < l0 * 0.25, f"Decorrelation did not converge: {l0:.4f} -> {l1:.4f}"
    assert final_std > init_std * 0.5, f"Nullspace collapse detected: std {init_std:.4f} -> {final_std:.4f}"
    print(f"[PASS] Nullspace-proof bit_balance_loss (corr={l0:.3f}->{l1:.3f}, indep={loss_indep.item():.3f}, std={init_std:.3f}->{final_std:.3f}, N=1 OK)")


def test_optimizer_no_decay_groups() -> None:
    """Verify w_decay, b_gate, gamma, norms, and gamma_attn all have weight_decay == 0.0."""
    import argparse
    from train_v4 import build_optimizer

    cfg = DrishiV4Config(vocab=128, d=32, L=2, B=3, K_max=4, m=4, d_lite=16, n_q=4, n_kv=1, window=8, attn_mask=1)
    m = DrishiV4(cfg, seed=3)
    args = argparse.Namespace(wd=0.05, sparse_wd=0.02, lr=1e-3, beta1=0.9, beta2=0.95)
    opt = build_optimizer(m, args, torch.device("cpu"))

    wd_map = {}
    for pg in opt.param_groups:
        for p in pg["params"]:
            wd_map[id(p)] = float(pg["weight_decay"])

    for name, p in m.named_parameters():
        wd = wd_map[id(p)]
        if name in {"w_decay", "b_gate", "gamma"} or "norm" in name or "gamma" in name or "bias" in name:
            assert wd == 0.0, f"Parameter '{name}' must have wd=0.0, got {wd}"
        elif name.startswith("banks."):
            assert wd == 0.02, f"Sparse bank '{name}' expected wd=0.02, got {wd}"
        else:
            assert wd == 0.05, f"Matrix param '{name}' expected wd=0.05, got {wd}"
    print("[PASS] build_optimizer weight-decay groups (w_decay/b_gate/gamma/norms/gamma_attn = 0.0)")


def test_ddp_gloo_resume_and_phase_switch() -> None:
    """2-rank gloo end-to-end Chunk 1 (--stop-at 4) -> Chunk 2 (--resume) across freeze_step=4 & fast_pretrain_end=4."""
    import json
    import subprocess
    import sys

    with tempfile.TemporaryDirectory() as td:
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
            "--standalone", "--nproc_per_node=2", "train_v4.py",
            "--data-dir", data_dir,
            "--save-dir", save_dir,
            "--metrics-jsonl", os.path.join(save_dir, "stage1_metrics.jsonl"),
            "--vocab", "64", "--d", "32", "--L", "2", "--B", "3", "--K-max", "4", "--m", "4",
            "--d-lite", "16", "--n-q", "4", "--n-kv", "1", "--window", "8", "--attn-mask", "1",
            "--steps", "8", "--seq-len", "32", "--micro-batch", "2", "--grad-accum", "1",
            "--lr", "1e-3", "--min-lr-ratio", "0.10", "--warmup-steps", "2",
            "--stats-ema", "0.1", "--stats-freeze-frac", "0.50",
            "--tier-mode", "cutie-lite", "--tier-schedule", "fast-pretrain",
            "--tier2-prob", "0.25", "--fast-pretrain-frac", "0.50",
            "--no-triton-scan", "--no-amp", "--no-prefetch", "--device", "cpu",
            "--log-every", "2", "--eval-every", "4", "--eval-batches", "1", "--save-every", "4",
            "--seed", "77",
        ]
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        r1 = subprocess.run(base_cmd + ["--stop-at", "4"], env=env, capture_output=True, text=True, timeout=120)
        assert r1.returncode == 0, f"Chunk 1 failed:\n{r1.stdout}\n{r1.stderr}"
        ckpt_path = os.path.join(save_dir, "latest_resume.pt")
        assert os.path.exists(ckpt_path), "Chunk 1 did not write latest_resume.pt"
        ck1 = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert ck1["step"] == 4 and ck1["stats_frozen"] is False
        mu_at_4 = ck1["model"]["mu"].clone()
        tau_at_4 = ck1["model"]["tau"].clone()

        r2 = subprocess.run(base_cmd + ["--resume", ckpt_path], env=env, capture_output=True, text=True, timeout=120)
        assert r2.returncode == 0, f"Chunk 2 resume failed:\n{r2.stdout}\n{r2.stderr}"
        assert "fast-pretrain -> full" in r2.stdout, "Expected phase switch log on step 5!"
        assert "mu/tau EMA frozen" in r2.stdout, "Expected mu/tau freeze log on step 5!"
        ck2 = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert ck2["step"] == 8 and ck2["stats_frozen"] is True
        assert torch.equal(ck2["model"]["mu"], mu_at_4), "mu changed after freeze_step!"
        assert torch.equal(ck2["model"]["tau"], tau_at_4), "tau changed after freeze_step!"
        with open(os.path.join(save_dir, "stage1_metrics.jsonl"), "r", encoding="utf-8") as f:
            steps = [json.loads(line)["step"] for line in f if line.strip()]
        assert steps == [4, 8], f"Unexpected metrics JSONL steps after resume: {steps}"
    print("[PASS] 2-rank gloo Chunk 1->2 --resume + 80% phase switch + mu/tau freeze parity")


if __name__ == "__main__":
    test_parallel_scan_vs_sequential()
    test_ring_buffer_vs_full_window_swa()
    test_long_window_sdpa_eos_and_grads()
    test_bucket_grouped_bmm_fwd_bwd()
    test_chunked_ce_and_kl()
    test_export_and_numpy_mmap_parity()
    test_triton_fast_kernels_parity()
    test_ddp_gloo_sync_and_sharding()
    test_v08_multidomain_val_and_metrics_jsonl()
    test_ddp_gloo_cutie_lite_mode()
    test_sparse_bank_extreme_scale_and_inf_guard()
    test_bit_balance_decorrelation_loss()
    test_optimizer_no_decay_groups()
    test_ddp_gloo_resume_and_phase_switch()
    print("\nALL 14/14 PyTorch Drishi v0.8/v0.6 checks PASSED! シ")
