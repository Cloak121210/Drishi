"""Drishi v0.4 (GCLM-Compass) PyTorch model with T4-optimized parallel kernels.

Key architectural upgrades over v0.1:
  - Tied decay per RoPE pair (lam_0 = lam_1 = lam_p) -> exact FP32 complex-scalar
    parallel associative scan with native per-token <eos> document resets.
  - Hybrid Sliding-Window Local MQA Attention (L1 & L4, 4Q/1KV, Pre-RMSNorm,
    QK-Norm, RoPE, gamma_attn=0.1, exact document boundary masking) + O(1)
    ring-buffer decode mode.
  - Bucket-grouped padded BMM for sparse micro-blocks (zero block-gather bloat).
  - Weight-tied Full LM Head (d=256) + Factorized Lite Head (d_lite=64).
  - Frozen orthogonalized Rademacher compasses (bit-packed identically to v0.1 on export).
  - Single-checkpoint Elastic-K: Lite (K=2), Core (K=4), Deep (K=8), Cutie (K=16).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

RMS_EPS = 1e-6

# Runtime-configurable fast-kernel switches (safe defaults preserve strict legacy parity).
_USE_TRITON_SCAN: bool = False
_BANK_BACKEND: str = "legacy"  # "legacy" | "bmm_dyn" | "triton"
_FP16_SDPA: bool = False


def set_fast_kernels(
    triton_scan: Optional[bool] = None,
    bank_backend: Optional[str] = None,
    fp16_sdpa: Optional[bool] = None,
) -> None:
    """Configure runtime kernel backends for DrishiV4 (useful for A/B ablation)."""
    global _USE_TRITON_SCAN, _BANK_BACKEND, _FP16_SDPA
    if triton_scan is not None:
        _USE_TRITON_SCAN = bool(triton_scan and _HAS_TRITON)
    if bank_backend is not None:
        if bank_backend not in ("legacy", "bmm_dyn", "triton"):
            raise ValueError(f"Unknown bank_backend={bank_backend!r}")
        if bank_backend == "triton" and not _HAS_TRITON:
            _BANK_BACKEND = "bmm_dyn"
        else:
            _BANK_BACKEND = bank_backend
    if fp16_sdpa is not None:
        _FP16_SDPA = bool(fp16_sdpa)


def has_triton() -> bool:
    return _HAS_TRITON


@dataclass
class DrishiV4Config:
    vocab: int = 16384
    d: int = 256
    L: int = 6
    B: int = 7
    K_max: int = 16
    m: int = 32
    d_lite: int = 64
    n_q: int = 4
    n_kv: int = 1
    window: int = 64
    attn_mask: int = (1 << 1) | (1 << 4)  # L1 & L4 (0-indexed)
    attn_windows: Optional[Tuple[int, ...]] = None  # Per-slot windows, e.g. (64, 1024); None -> (window, ...)
    n_clusters: int = 256
    hot_k: int = 128
    group_size: int = 64
    eos_id: int = 1
    pad_id: int = 0
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.attn_windows is not None:
            self.attn_windows = tuple(int(w) for w in self.attn_windows)

    def attn_window_for_slot(self, slot: int) -> int:
        if self.attn_windows is not None and slot < len(self.attn_windows) and self.attn_windows[slot] > 0:
            return int(self.attn_windows[slot])
        return int(self.window)

    @property
    def effective_attn_windows(self) -> Tuple[int, ...]:
        return tuple(self.attn_window_for_slot(s) for s in range(self.n_attn))

    @property
    def num_blocks(self) -> int:
        return 1 << self.B

    @property
    def head_dim(self) -> int:
        return self.d // self.n_q

    @property
    def kv_dim(self) -> int:
        return self.n_kv * self.head_dim

    @property
    def attn_layers(self) -> List[int]:
        return [l for l in range(self.L) if (self.attn_mask >> l) & 1]

    @property
    def n_attn(self) -> int:
        return len(self.attn_layers)

    def to_dict(self) -> dict:
        return asdict(self)


def weightless_rmsnorm(x: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms).type_as(x)


def weighted_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms).type_as(x) * w.type_as(x)


if _HAS_TRITON:
    @triton.jit
    def _rotary_fwd_k(
        X_ptr, LAM_ptr, COS_ptr, SIN_ptr, RST_ptr, INIT_ptr, OUT_ptr,
        T, D_HALF: tl.constexpr, BLOCK_P: tl.constexpr,
        stride_xb, stride_xt, stride_xd,
        stride_rb, stride_rt,
        stride_ib, stride_id,
        HAS_RST: tl.constexpr,
        HAS_INIT: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_p = tl.program_id(1)
        p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        mp = p < D_HALF

        lam = tl.load(LAM_ptr + p, mask=mp, other=0.0).to(tl.float32)
        oml = 1.0 - lam
        c = tl.load(COS_ptr + p, mask=mp, other=1.0).to(tl.float32)
        sn = tl.load(SIN_ptr + p, mask=mp, other=0.0).to(tl.float32)
        ar = lam * c
        ai = lam * sn

        if HAS_INIT:
            bi = INIT_ptr + pid_b * stride_ib
            sr = tl.load(bi + (2 * p) * stride_id, mask=mp, other=0.0).to(tl.float32)
            si = tl.load(bi + (2 * p + 1) * stride_id, mask=mp, other=0.0).to(tl.float32)
        else:
            sr = tl.zeros((BLOCK_P,), dtype=tl.float32)
            si = tl.zeros((BLOCK_P,), dtype=tl.float32)

        bx = X_ptr + pid_b * stride_xb
        bo = OUT_ptr + pid_b * stride_xb
        br = RST_ptr + pid_b * stride_rb

        for t in range(T):
            if HAS_RST:
                rst = tl.load(br + t * stride_rt) != 0
                sr = tl.where(rst, 0.0, sr)
                si = tl.where(rst, 0.0, si)
            xr = tl.load(bx + t * stride_xt + (2 * p) * stride_xd, mask=mp, other=0.0).to(tl.float32)
            xi = tl.load(bx + t * stride_xt + (2 * p + 1) * stride_xd, mask=mp, other=0.0).to(tl.float32)
            nr = ar * sr - ai * si + oml * xr
            ni = ar * si + ai * sr + oml * xi
            sr = nr
            si = ni
            tl.store(bo + t * stride_xt + (2 * p) * stride_xd, sr, mask=mp)
            tl.store(bo + t * stride_xt + (2 * p + 1) * stride_xd, si, mask=mp)

    @triton.jit
    def _rotary_bwd_k(
        GO_ptr, OUT_ptr, X_ptr, LAM_ptr, COS_ptr, SIN_ptr, RST_ptr, INIT_ptr,
        GX_ptr, GLAM_ptr,
        T, D_HALF: tl.constexpr, BLOCK_P: tl.constexpr,
        stride_ob, stride_ot, stride_od,
        stride_xb, stride_xt, stride_xd,
        stride_rb, stride_rt,
        stride_ib, stride_id,
        stride_glb, stride_glp,
        HAS_RST: tl.constexpr,
        HAS_INIT: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_p = tl.program_id(1)
        p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        mp = p < D_HALF

        lam = tl.load(LAM_ptr + p, mask=mp, other=0.0).to(tl.float32)
        oml = 1.0 - lam
        c = tl.load(COS_ptr + p, mask=mp, other=1.0).to(tl.float32)
        sn = tl.load(SIN_ptr + p, mask=mp, other=0.0).to(tl.float32)
        ar = lam * c
        ai = lam * sn

        cr = tl.zeros((BLOCK_P,), dtype=tl.float32)
        ci = tl.zeros((BLOCK_P,), dtype=tl.float32)
        glam = tl.zeros((BLOCK_P,), dtype=tl.float32)

        bgo = GO_ptr + pid_b * stride_ob
        bo = OUT_ptr + pid_b * stride_ob
        bx = X_ptr + pid_b * stride_xb
        bgx = GX_ptr + pid_b * stride_xb
        br = RST_ptr + pid_b * stride_rb
        bi = INIT_ptr + pid_b * stride_ib

        for step in range(T):
            t = T - 1 - step
            gr = tl.load(bgo + t * stride_ot + (2 * p) * stride_od, mask=mp, other=0.0).to(tl.float32) + cr
            gi = tl.load(bgo + t * stride_ot + (2 * p + 1) * stride_od, mask=mp, other=0.0).to(tl.float32) + ci

            tl.store(bgx + t * stride_xt + (2 * p) * stride_xd, oml * gr, mask=mp)
            tl.store(bgx + t * stride_xt + (2 * p + 1) * stride_xd, oml * gi, mask=mp)

            xr = tl.load(bx + t * stride_xt + (2 * p) * stride_xd, mask=mp, other=0.0).to(tl.float32)
            xi = tl.load(bx + t * stride_xt + (2 * p + 1) * stride_xd, mask=mp, other=0.0).to(tl.float32)

            rst = False
            if HAS_RST:
                rst = tl.load(br + t * stride_rt) != 0

            if t > 0:
                pr = tl.load(bo + (t - 1) * stride_ot + (2 * p) * stride_od, mask=mp, other=0.0).to(tl.float32)
                pi = tl.load(bo + (t - 1) * stride_ot + (2 * p + 1) * stride_od, mask=mp, other=0.0).to(tl.float32)
            elif HAS_INIT:
                pr = tl.load(bi + (2 * p) * stride_id, mask=mp, other=0.0).to(tl.float32)
                pi = tl.load(bi + (2 * p + 1) * stride_id, mask=mp, other=0.0).to(tl.float32)
            else:
                pr = tl.zeros((BLOCK_P,), dtype=tl.float32)
                pi = tl.zeros((BLOCK_P,), dtype=tl.float32)

            if HAS_RST:
                pr = tl.where(rst, 0.0, pr)
                pi = tl.where(rst, 0.0, pi)

            dzr = c * pr - sn * pi - xr
            dzi = c * pi + sn * pr - xi
            glam += gr * dzr + gi * dzi

            ncr = ar * gr + ai * gi
            nci = ar * gi - ai * gr
            if HAS_RST:
                cr = tl.where(rst, 0.0, ncr)
                ci = tl.where(rst, 0.0, nci)
            else:
                cr = ncr
                ci = nci

        tl.store(GLAM_ptr + pid_b * stride_glb + p * stride_glp, glam, mask=mp)

    @triton.jit
    def _sb_fwd_k(
        X_ptr, ORDER_ptr, STARTS_ptr, COUNTS_ptr, U_ptr, VT_ptr,
        OUT_ptr, PRE_ptr,
        d: tl.constexpr, m: tl.constexpr,
        BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
        stride_xn, stride_xd,
        stride_uc, stride_um, stride_ud,
        stride_vc, stride_vm, stride_vd,
        stride_pn, stride_pm,
    ):
        c = tl.program_id(0)
        start = tl.load(STARTS_ptr + c)
        cnt = tl.load(COUNTS_ptr + c)
        if cnt == 0:
            return
        offs_m = tl.arange(0, m)
        for t0 in range(0, cnt, BLOCK_T):
            offs_t = t0 + tl.arange(0, BLOCK_T)
            mt = offs_t < cnt
            pos = tl.load(ORDER_ptr + start + offs_t, mask=mt, other=0)

            pre = tl.zeros((BLOCK_T, m), dtype=tl.float32)
            for d0 in range(0, d, BLOCK_D):
                offs_d = d0 + tl.arange(0, BLOCK_D)
                xb = tl.load(X_ptr + pos[:, None] * stride_xn + offs_d[None, :] * stride_xd, mask=mt[:, None], other=0.0)
                ub = tl.load(U_ptr + c * stride_uc + offs_m[:, None] * stride_um + offs_d[None, :] * stride_ud)
                pre = tl.dot(xb, tl.trans(ub), pre)

            sig = tl.sigmoid(pre)
            act = (pre * sig).to(tl.float16)
            tl.store(PRE_ptr + (start + offs_t)[:, None] * stride_pn + offs_m[None, :] * stride_pm, pre.to(tl.float16), mask=mt[:, None])

            for d0 in range(0, d, BLOCK_D):
                offs_d = d0 + tl.arange(0, BLOCK_D)
                vb = tl.load(VT_ptr + c * stride_vc + offs_m[:, None] * stride_vm + offs_d[None, :] * stride_vd)
                ob = tl.dot(act, vb)
                tl.store(OUT_ptr + pos[:, None] * stride_xn + offs_d[None, :] * stride_xd, ob.to(tl.float16), mask=mt[:, None])

    @triton.jit
    def _sb_bwd_dx_k(
        GO_ptr, PRE_ptr, ORDER_ptr, STARTS_ptr, COUNTS_ptr, U_ptr, VT_ptr,
        GX_ptr, DPRE_ptr, GO_SCALE_ptr,
        d: tl.constexpr, m: tl.constexpr,
        BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
        stride_xn, stride_xd,
        stride_uc, stride_um, stride_ud,
        stride_vc, stride_vm, stride_vd,
        stride_pn, stride_pm,
    ):
        c = tl.program_id(0)
        start = tl.load(STARTS_ptr + c)
        cnt = tl.load(COUNTS_ptr + c)
        if cnt == 0:
            return
        go_scale = tl.load(GO_SCALE_ptr).to(tl.float32)
        offs_m = tl.arange(0, m)
        for t0 in range(0, cnt, BLOCK_T):
            offs_t = t0 + tl.arange(0, BLOCK_T)
            mt = offs_t < cnt
            pos = tl.load(ORDER_ptr + start + offs_t, mask=mt, other=0)

            d_act = tl.zeros((BLOCK_T, m), dtype=tl.float32)
            for d0 in range(0, d, BLOCK_D):
                offs_d = d0 + tl.arange(0, BLOCK_D)
                go = tl.load(GO_ptr + pos[:, None] * stride_xn + offs_d[None, :] * stride_xd, mask=mt[:, None], other=0.0)
                vb = tl.load(VT_ptr + c * stride_vc + offs_m[:, None] * stride_vm + offs_d[None, :] * stride_vd)
                d_act = tl.dot(go, tl.trans(vb), d_act)

            pre = tl.load(PRE_ptr + (start + offs_t)[:, None] * stride_pn + offs_m[None, :] * stride_pm, mask=mt[:, None], other=0.0).to(tl.float32)
            sig = tl.sigmoid(pre)
            d_pre_s = d_act * (sig * (1.0 + pre * (1.0 - sig)))
            # Keep dpre in FP32 and in go_scaled units so _sb_bwd_dw_k unscales exactly once
            tl.store(DPRE_ptr + (start + offs_t)[:, None] * stride_pn + offs_m[None, :] * stride_pm, d_pre_s, mask=mt[:, None])

            d_pre_h = d_pre_s.to(tl.float16)
            for d0 in range(0, d, BLOCK_D):
                offs_d = d0 + tl.arange(0, BLOCK_D)
                ub = tl.load(U_ptr + c * stride_uc + offs_m[:, None] * stride_um + offs_d[None, :] * stride_ud)
                gx = tl.dot(d_pre_h, ub) * go_scale
                tl.store(GX_ptr + pos[:, None] * stride_xn + offs_d[None, :] * stride_xd, gx, mask=mt[:, None])

    @triton.jit
    def _sb_bwd_dw_k(
        X_ptr, GO_ptr, PRE_ptr, DPRE_ptr, ORDER_ptr, STARTS_ptr, COUNTS_ptr,
        DU_ptr, DVT_ptr, GO_SCALE_ptr,
        d: tl.constexpr, m: tl.constexpr,
        BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
        stride_xn, stride_xd,
        stride_uc, stride_um, stride_ud,
        stride_vc, stride_vm, stride_vd,
        stride_pn, stride_pm,
    ):
        c = tl.program_id(0)
        d0 = tl.program_id(1) * BLOCK_D
        start = tl.load(STARTS_ptr + c)
        cnt = tl.load(COUNTS_ptr + c)
        go_scale = tl.load(GO_SCALE_ptr).to(tl.float32)
        offs_m = tl.arange(0, m)
        offs_d = d0 + tl.arange(0, BLOCK_D)

        du = tl.zeros((m, BLOCK_D), dtype=tl.float32)
        dvt = tl.zeros((m, BLOCK_D), dtype=tl.float32)

        for t0 in range(0, cnt, BLOCK_T):
            offs_t = t0 + tl.arange(0, BLOCK_T)
            mt = offs_t < cnt
            pos = tl.load(ORDER_ptr + start + offs_t, mask=mt, other=0)
            xb = tl.load(X_ptr + pos[:, None] * stride_xn + offs_d[None, :] * stride_xd, mask=mt[:, None], other=0.0)
            go = tl.load(GO_ptr + pos[:, None] * stride_xn + offs_d[None, :] * stride_xd, mask=mt[:, None], other=0.0)
            pre = tl.load(PRE_ptr + (start + offs_t)[:, None] * stride_pn + offs_m[None, :] * stride_pm, mask=mt[:, None], other=0.0).to(tl.float32)
            dpre = tl.load(DPRE_ptr + (start + offs_t)[:, None] * stride_pn + offs_m[None, :] * stride_pm, mask=mt[:, None], other=0.0).to(tl.float16)
            act = (pre * tl.sigmoid(pre)).to(tl.float16)
            du = tl.dot(tl.trans(dpre), xb, du)
            dvt = tl.dot(tl.trans(act), go, dvt)

        # Multiply go_scale back exactly once in FP32
        tl.store(DU_ptr + c * stride_uc + offs_m[:, None] * stride_um + offs_d[None, :] * stride_ud, du * go_scale)
        tl.store(DVT_ptr + c * stride_vc + offs_m[:, None] * stride_vm + offs_d[None, :] * stride_vd, dvt * go_scale)


class _TritonRotaryScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam, cos_s, sin_s, reset_before, init_state):
        B, T, d = x.shape
        x_c = x.float().contiguous()
        lam_c = lam.float().contiguous()
        cos_c = cos_s.float().contiguous()
        sin_c = sin_s.float().contiguous()
        out = torch.empty((B, T, d), device=x.device, dtype=torch.float32)
        has_rst = reset_before is not None
        has_init = init_state is not None
        rst_i = reset_before.to(torch.int8).contiguous() if has_rst else torch.empty((1,), device=x.device, dtype=torch.int8)
        init_c = init_state.float().contiguous() if has_init else torch.empty((1, 2), device=x.device, dtype=torch.float32)
        BP = 16
        grid = (B, triton.cdiv(d // 2, BP))
        _rotary_fwd_k[grid](
            x_c, lam_c, cos_c, sin_c, rst_i, init_c, out,
            T, D_HALF=d // 2, BLOCK_P=BP,
            stride_xb=x_c.stride(0), stride_xt=x_c.stride(1), stride_xd=x_c.stride(2),
            stride_rb=rst_i.stride(0) if has_rst else 0, stride_rt=1,
            stride_ib=init_c.stride(0) if has_init else 0, stride_id=1,
            HAS_RST=has_rst, HAS_INIT=has_init,
        )
        ctx.save_for_backward(out, x_c, lam_c, cos_c, sin_c, rst_i, init_c)
        ctx.meta = (B, T, d, x.dtype, has_rst, has_init)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        out, x_c, lam_c, cos_c, sin_c, rst_i, init_c = ctx.saved_tensors
        B, T, d, x_dt, has_rst, has_init = ctx.meta
        go_c = grad_out.float().contiguous()
        gx = torch.empty_like(x_c)
        glam_b = torch.empty((B, d // 2), device=out.device, dtype=torch.float32)
        BP = 16
        grid = (B, triton.cdiv(d // 2, BP))
        _rotary_bwd_k[grid](
            go_c, out, x_c, lam_c, cos_c, sin_c, rst_i, init_c,
            gx, glam_b,
            T, D_HALF=d // 2, BLOCK_P=BP,
            stride_ob=out.stride(0), stride_ot=out.stride(1), stride_od=out.stride(2),
            stride_xb=x_c.stride(0), stride_xt=x_c.stride(1), stride_xd=x_c.stride(2),
            stride_rb=rst_i.stride(0) if has_rst else 0, stride_rt=1,
            stride_ib=init_c.stride(0) if has_init else 0, stride_id=1,
            stride_glb=glam_b.stride(0), stride_glp=glam_b.stride(1),
            HAS_RST=has_rst, HAS_INIT=has_init,
        )
        return gx.to(x_dt), glam_b.sum(dim=0), None, None, None, None


class _TritonSparseBankFn(torch.autograd.Function):
    """Zero-padding, zero-sync Triton fused sparse micro-block bank (handles 0..N tokens/bucket)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, idx_k: torch.Tensor, bank_blocks: torch.Tensor, m: int) -> torch.Tensor:
        N, d = x.shape
        C = bank_blocks.shape[0]
        x_h = x.to(torch.float16).contiguous()
        bk_h = bank_blocks.to(torch.float16) if bank_blocks.dtype != torch.float16 else bank_blocks
        U = bk_h[:, :m, :]
        VT = bk_h[:, m:, :]
        order = torch.argsort(idx_k.to(torch.int32)).to(torch.int32)
        sb = idx_k.index_select(0, order.long())
        counts = torch.bincount(sb, minlength=C).to(torch.int32)
        starts = (torch.cumsum(counts, dim=0) - counts).to(torch.int32)

        out = torch.empty((N, d), device=x.device, dtype=torch.float16)
        pre = torch.empty((N, m), device=x.device, dtype=torch.float16)
        _sb_fwd_k[(C,)](
            x_h, order, starts, counts, U, VT, out, pre,
            d=d, m=m, BLOCK_T=32, BLOCK_D=64,
            stride_xn=x_h.stride(0), stride_xd=1,
            stride_uc=U.stride(0), stride_um=U.stride(1), stride_ud=1,
            stride_vc=VT.stride(0), stride_vm=VT.stride(1), stride_vd=1,
            stride_pn=pre.stride(0), stride_pm=1,
            num_warps=4, num_stages=2,
        )
        ctx.save_for_backward(x_h, pre, order, starts, counts, U, VT)
        ctx.meta = (x.dtype, bank_blocks.dtype, C, m, d)
        return out.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_h, pre, order, starts, counts, U, VT = ctx.saved_tensors
        x_dt, b_dt, C, m, d = ctx.meta
        # Dynamic GPU-side grad_out scaling (zero host sync, prevents FP16 overflow under GradScaler).
        # If grad_out already contains inf/nan, keep go_scale=1.0 so non-finite values propagate cleanly
        # instead of being silently zeroed by inf/inf.
        go_f = grad_out.float()
        raw_scale = torch.clamp(go_f.detach().abs().max() / 8.0, min=1.0)
        go_scale = torch.where(torch.isfinite(raw_scale), raw_scale, torch.ones_like(raw_scale))
        go_h = (go_f / go_scale).to(torch.float16).contiguous()
        gx = torch.empty((x_h.shape[0], d), device=x_h.device, dtype=torch.float32)
        dpre = torch.empty((pre.shape[0], m), device=x_h.device, dtype=torch.float32)
        db = torch.empty((C, 2 * m, d), device=x_h.device, dtype=torch.float32)
        dU = db[:, :m, :]
        dVT = db[:, m:, :]
        _sb_bwd_dx_k[(C,)](
            go_h, pre, order, starts, counts, U, VT, gx, dpre, go_scale,
            d=d, m=m, BLOCK_T=32, BLOCK_D=64,
            stride_xn=x_h.stride(0), stride_xd=1,
            stride_uc=U.stride(0), stride_um=U.stride(1), stride_ud=1,
            stride_vc=VT.stride(0), stride_vm=VT.stride(1), stride_vd=1,
            stride_pn=pre.stride(0), stride_pm=1,
            num_warps=4, num_stages=2,
        )
        _sb_bwd_dw_k[(C, d // 64)](
            x_h, go_h, pre, dpre, order, starts, counts, dU, dVT, go_scale,
            d=d, m=m, BLOCK_T=32, BLOCK_D=64,
            stride_xn=x_h.stride(0), stride_xd=1,
            stride_uc=U.stride(0), stride_um=U.stride(1), stride_ud=1,
            stride_vc=VT.stride(0), stride_vm=VT.stride(1), stride_vd=1,
            stride_pn=pre.stride(0), stride_pm=1,
            num_warps=4, num_stages=2,
        )
        return gx.to(x_dt), None, db.to(b_dt), None


def complex_rotary_decay_scan(
    x: torch.Tensor,
    lam: torch.Tensor,
    cos_step: torch.Tensor,
    sin_step: torch.Tensor,
    reset_before: Optional[torch.Tensor] = None,
    init_state: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact FP32 Rotary-Decay scan (uses fused Triton kernel when enabled on CUDA)."""
    if _USE_TRITON_SCAN and _HAS_TRITON and x.is_cuda and x.shape[-1] % 2 == 0:
        return _TritonRotaryScanFn.apply(x, lam, cos_step, sin_step, reset_before, init_state)
    return _complex_rotary_decay_scan_torch(x, lam, cos_step, sin_step, reset_before, init_state)


def _complex_rotary_decay_scan_torch(
    x: torch.Tensor,
    lam: torch.Tensor,
    cos_step: torch.Tensor,
    sin_step: torch.Tensor,
    reset_before: Optional[torch.Tensor] = None,
    init_state: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact FP32 parallel associative scan (Hillis-Steele) for complex-scalar Rotary-Decay.

    Recurrence per RoPE pair (2p, 2p+1):
        z_t = a_t * z_{t-1} + (1 - lam_p) * u_t
    where:
        a_t = 0                         if reset_before[t] is True
            = lam_p * (cos_p + i*sin_p) otherwise

    Args:
      x:            [B, T, d]
      lam:          [d/2] in (0, 1) (float32)
      cos_step:     [d/2] (float32)
      sin_step:     [d/2] (float32)
      reset_before: optional bool [B, T], True resets state to 0 BEFORE step t
      init_state:   optional [B, d] previous recurrent state (for chunked prefill)
    Returns:
      s:            [B, T, d] (float32)
    """
    B, T, d = x.shape
    half = d // 2
    xf = x.float()
    xr = xf[..., 0::2]  # [B, T, half]
    xi = xf[..., 1::2]

    lam_f = lam.float().view(1, 1, half)
    oml = 1.0 - lam_f
    ar_base = (lam_f * cos_step.float().view(1, 1, half)).expand(B, T, half)
    ai_base = (lam_f * sin_step.float().view(1, 1, half)).expand(B, T, half)

    if reset_before is not None:
        keep = (~reset_before).float().unsqueeze(-1)  # [B, T, 1]
        ar = ar_base * keep
        ai = ai_base * keep
    else:
        ar = ar_base.clone()
        ai = ai_base.clone()

    br = oml * xr
    bi = oml * xi

    if init_state is not None:
        # Fold init_state into step t=0 (unless reset_before[:, 0] is True)
        sf = init_state.float()
        sr0 = sf[:, 0::2]  # [B, half]
        si0 = sf[:, 1::2]
        a0r = ar[:, 0, :]
        a0i = ai[:, 0, :]
        br0 = br[:, 0, :] + (a0r * sr0 - a0i * si0)
        bi0 = bi[:, 0, :] + (a0r * si0 + a0i * sr0)
        br = torch.cat([br0.unsqueeze(1), br[:, 1:, :]], dim=1)
        bi = torch.cat([bi0.unsqueeze(1), bi[:, 1:, :]], dim=1)

    # Hillis-Steele inclusive prefix scan for affine operator:
    #   (a1, b1) o (a2, b2) = (a2 * a1, a2 * b1 + b2)
    # Out-of-place updates preserve clean autograd.
    stride = 1
    while stride < T:
        a1r, a1i = ar[:, :-stride, :], ai[:, :-stride, :]
        b1r, b1i = br[:, :-stride, :], bi[:, :-stride, :]
        a2r, a2i = ar[:, stride:, :], ai[:, stride:, :]
        b2r, b2i = br[:, stride:, :], bi[:, stride:, :]

        na_r = a2r * a1r - a2i * a1i
        na_i = a2r * a1i + a2i * a1r
        nb_r = a2r * b1r - a2i * b1i + b2r
        nb_i = a2r * b1i + a2i * b1r + b2i

        ar = torch.cat([ar[:, :stride, :], na_r], dim=1)
        ai = torch.cat([ai[:, :stride, :], na_i], dim=1)
        br = torch.cat([br[:, :stride, :], nb_r], dim=1)
        bi = torch.cat([bi[:, :stride, :], nb_i], dim=1)
        stride <<= 1

    out = torch.empty((B, T, d), device=x.device, dtype=torch.float32)
    out[..., 0::2] = br
    out[..., 1::2] = bi
    return out


def complex_rotary_decay_step(
    x_t: torch.Tensor,
    state: torch.Tensor,
    lam: torch.Tensor,
    cos_step: torch.Tensor,
    sin_step: torch.Tensor,
) -> torch.Tensor:
    """Single-token FP32 Rotary-Decay update matching complex_rotary_decay_scan."""
    sf = state.float()
    xf = x_t.float()
    s0, s1 = sf[..., 0::2], sf[..., 1::2]
    c = cos_step.float()
    s = sin_step.float()
    r0 = s0 * c - s1 * s
    r1 = s0 * s + s1 * c
    lf = lam.float()
    oml = 1.0 - lf
    out = torch.empty_like(sf)
    out[..., 0::2] = lf * r0 + oml * xf[..., 0::2]
    out[..., 1::2] = lf * r1 + oml * xf[..., 1::2]
    return out


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply paired 2D RoPE to x[..., head_dim] using cos/sin broadcastable to [..., head_dim/2]."""
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x0 * cos - x1 * sin
    out[..., 1::2] = x0 * sin + x1 * cos
    return out


def make_ortho_rademacher_compass(
    L: int, K_max: int, B: int, d: int, seed: int = 12122026
) -> np.ndarray:
    """Generate frozen Gram-Schmidt orthogonalized Rademacher compasses [L, K_max, B, d] in {-1, +1}."""
    rng = np.random.default_rng(seed)
    out = np.empty((L, K_max, B, d), dtype=np.float32)
    for l in range(L):
        for k in range(K_max):
            basis = np.empty((B, d), dtype=np.float64)
            for b in range(B):
                row = rng.standard_normal(d).astype(np.float64)
                for prev in range(b):
                    p = basis[prev]
                    row -= np.dot(row, p) * p
                norm = np.sqrt(np.dot(row, row) + 1e-12)
                basis[b] = row / norm
                out[l, k, b] = np.where(basis[b] >= 0.0, 1.0, -1.0).astype(np.float32)
    return out


class LocalMQAAttention(nn.Module):
    """Sliding-window causal Multi-Query Attention with Pre-RMSNorm, QK-Norm, and RoPE."""

    def __init__(self, cfg: DrishiV4Config, window: Optional[int] = None) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        hd = cfg.head_dim
        self.n_q = cfg.n_q
        self.n_kv = cfg.n_kv
        self.hd = hd
        self.window = int(cfg.window if window is None else window)
        self.scale = 1.0 / math.sqrt(hd)

        self.norm_w = nn.Parameter(torch.ones(d))
        self.q_norm_w = nn.Parameter(torch.ones(hd))
        self.k_norm_w = nn.Parameter(torch.ones(hd))
        self.gamma_attn = nn.Parameter(torch.full((d,), 0.1))

        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, cfg.kv_dim, bias=False)
        self.wv = nn.Linear(d, cfg.kv_dim, bias=False)
        self.wo = nn.Linear(d, d, bias=False)

        nn.init.normal_(self.wq.weight, std=1.0 / math.sqrt(d))
        nn.init.normal_(self.wk.weight, std=1.0 / math.sqrt(d))
        nn.init.normal_(self.wv.weight, std=1.0 / math.sqrt(d))
        nn.init.normal_(self.wo.weight, std=1.0 / math.sqrt(d))

        p = torch.arange(hd // 2, dtype=torch.float64)
        inv_freq = (10000.0 ** (-2.0 * p / float(hd))).float()
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._allow_cache: Dict[Tuple[int, torch.device], torch.Tensor] = {}

    def _get_allow_mask(self, T: int, device: torch.device) -> torch.Tensor:
        key = (T, device)
        m = self._allow_cache.get(key)
        if m is None:
            idx = torch.arange(T, device=device)
            dist = idx.unsqueeze(1) - idx.unsqueeze(0)
            m = (dist >= 0) & (dist < self.window)
            self._allow_cache[key] = m
        return m

    def forward(
        self,
        x: torch.Tensor,
        doc_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Full-sequence sliding-window causal attention.

        Args:
          x:       [B, T, d]
          doc_ids: optional int [B, T] document IDs (cross-doc tokens masked out)
        """
        B, T, d = x.shape
        h = weighted_rmsnorm(x, self.norm_w)

        q = self.wq(h).view(B, T, self.n_q, self.hd)
        k = self.wk(h).view(B, T, self.n_kv, self.hd)
        v = self.wv(h).view(B, T, self.n_kv, self.hd)

        q = weighted_rmsnorm(q, self.q_norm_w)
        k = weighted_rmsnorm(k, self.k_norm_w)

        pos = torch.arange(T, device=x.device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.float())  # [T, hd/2]
        cos = torch.cos(freqs).view(1, T, 1, self.hd // 2).type_as(q)
        sin = torch.sin(freqs).view(1, T, 1, self.hd // 2).type_as(q)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # Transpose to [B, heads, T, hd]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Build sliding-window causal mask (0 <= i - j < window) & same doc_id.
        # PyTorch SDPA bool mask polarity: True = attend, False = masked out.
        # Diagonal i == j is always True so every row has >= 1 valid key (zero NaNs).
        allow = self._get_allow_mask(T, x.device)
        if doc_ids is not None:
            same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)  # [B, T, T]
            mask = (allow.unsqueeze(0) & same_doc).unsqueeze(1)  # [B, 1, T, T]
        else:
            mask = allow.view(1, 1, T, T)

        use_fp16_sdpa = _FP16_SDPA and x.is_cuda and torch.is_autocast_enabled()
        if use_fp16_sdpa:
            out = F.scaled_dot_product_attention(
                q.half(),
                k.half(),
                v.half(),
                attn_mask=mask,
                dropout_p=0.0,
                is_causal=False,
                scale=self.scale,
                enable_gqa=(self.n_q != self.n_kv),
            )
        else:
            # True FP32 SDPA with native MQA (enable_gqa=True avoids KV repeat copy and T4 FP16 -1e9 overflow)
            with torch.amp.autocast("cuda", enabled=False):
                out = F.scaled_dot_product_attention(
                    q.float(),
                    k.float(),
                    v.float(),
                    attn_mask=mask,
                    dropout_p=0.0,
                    is_causal=False,
                    scale=self.scale,
                    enable_gqa=(self.n_q != self.n_kv),
                )
        out = out.type_as(x).transpose(1, 2).contiguous().view(B, T, d)
        out = self.wo(out)
        return x + self.gamma_attn.type_as(x) * out

    @torch.no_grad()
    def forward_step(
        self,
        x_t: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        ring_pos: int,
        valid_len: int,
        rope_pos: int,
    ) -> Tuple[torch.Tensor, int, int]:
        """O(1) single-token decode using fixed ring-buffer KV cache.

        Args:
          x_t:       [d] (single sequence)
          k_buf:     [window, n_kv, hd] (mutated in-place)
          v_buf:     [window, n_kv, hd] (mutated in-place)
          ring_pos:  current write slot in [0, window)
          valid_len: number of valid entries currently in cache (<= window)
          rope_pos:  monotonic token position for RoPE
        Returns:
          (out[d], next_ring_pos, next_valid_len)
        """
        h = weighted_rmsnorm(x_t, self.norm_w)
        q = self.wq(h).view(self.n_q, self.hd)
        k = self.wk(h).view(self.n_kv, self.hd)
        v = self.wv(h).view(self.n_kv, self.hd)

        q = weighted_rmsnorm(q, self.q_norm_w)
        k = weighted_rmsnorm(k, self.k_norm_w)

        freqs = float(rope_pos) * self.inv_freq.float()
        cos = torch.cos(freqs).view(1, self.hd // 2).type_as(q)
        sin = torch.sin(freqs).view(1, self.hd // 2).type_as(q)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        k_buf[ring_pos] = k
        v_buf[ring_pos] = v
        new_valid = min(valid_len + 1, self.window)
        next_ring = (ring_pos + 1) % self.window

        # Gather valid slots
        k_val = k_buf[:new_valid]
        v_val = v_buf[:new_valid]
        if self.n_q != self.n_kv:
            rep = self.n_q // self.n_kv
            k_val = k_val.repeat_interleave(rep, dim=1)  # [valid, n_q, hd]
            v_val = v_val.repeat_interleave(rep, dim=1)

        # scores: [n_q, valid]
        scores = torch.einsum("qh,sqh->qs", q.float(), k_val.float()) * self.scale
        probs = F.softmax(scores, dim=-1).type_as(v_val)
        out = torch.einsum("qs,sqh->qh", probs, v_val).contiguous().view(-1)
        out = self.wo(out)
        return x_t + self.gamma_attn.type_as(x_t) * out, next_ring, new_valid


class _FastBucketBankFn(torch.autograd.Function):
    """Zero-atomic, VRAM-capped bucket-grouped BMM autograd function.

    Pads only up to `cap = 128` tokens per bucket (hard-bounding VRAM & wasted FLOPs
    even when correlated tokens create a hot bucket of 3,000+ tokens). Any overflow
    tokens beyond `cap` in a hot bucket are processed via exact flat cuBLAS `mm`
    with zero padding and zero dropped tokens.
    """

    CAP = 128

    @staticmethod
    def dynamic_cap(N: int, C: int, fixed_cap: Optional[int] = None) -> int:
        if fixed_cap is not None:
            return int(fixed_cap)
        raw = int((N * 2.5 + C - 1) // C)
        rounded = ((raw + 31) // 32) * 32
        return max(_FastBucketBankFn.CAP, rounded)

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        idx_k: torch.Tensor,
        bank_blocks: torch.Tensor,
        m: int,
        use_dynamic_cap: bool = False,
    ) -> torch.Tensor:
        N, d = x.shape
        C = bank_blocks.shape[0]
        device = x.device
        use_fp16 = x.is_cuda and torch.is_autocast_enabled()
        cdt = torch.get_autocast_gpu_dtype() if use_fp16 else x.dtype

        order = torch.argsort(idx_k.to(torch.int32)) if use_dynamic_cap else torch.argsort(idx_k)
        sb = idx_k.index_select(0, order)
        counts = torch.bincount(sb, minlength=C)
        mc_raw = int(counts.max().item())
        if mc_raw == 0:
            ctx.empty = True
            return torch.zeros_like(x)
        ctx.empty = False

        starts = torch.cumsum(counts, dim=0) - counts
        lp = torch.arange(N, device=device) - starts.index_select(0, sb)

        x_c = x.to(cdt)
        x_ord = x_c.index_select(0, order)
        U = bank_blocks[:, :m, :].to(cdt)
        VT = bank_blocks[:, m:, :].to(cdt)

        cap = _FastBucketBankFn.dynamic_cap(N, C) if use_dynamic_cap else _FastBucketBankFn.CAP
        mc = min(mc_raw, cap)
        has_overflow = mc_raw > mc

        if not has_overflow:
            in_main = None
            main_pos = order
            flat_slot = sb * mc + lp
            x_main = x_ord
            ov_info = []
            ov_idx_t = None
        else:
            in_main = lp < mc
            ov_mask = ~in_main
            main_pos = order[in_main]
            flat_slot = sb[in_main] * mc + lp[in_main]
            x_main = x_ord[in_main]

            # Record compact overflow slices per hot bucket (usually 0..5 buckets!)
            ov_buckets = torch.nonzero(counts > mc, as_tuple=False).squeeze(-1).tolist()
            ov_info = []
            ov_pos_list = []
            ov_x_list = []
            ov_pre_list = []
            ov_sig_list = []
            ov_act_list = []
            ov_out_list = []
            starts_l = starts.tolist()
            counts_l = counts.tolist()
            for b in ov_buckets:
                s0 = starts_l[b] + mc
                e0 = starts_l[b] + counts_l[b]
                xb = x_ord[s0:e0]
                pre_b = xb.mm(U[b].t())
                sig_b = torch.sigmoid(pre_b)
                act_b = pre_b * sig_b
                out_b = act_b.mm(VT[b])
                ov_info.append((b, s0, e0))
                ov_pos_list.append(order[s0:e0])
                ov_x_list.append(xb)
                ov_pre_list.append(pre_b)
                ov_sig_list.append(sig_b)
                ov_act_list.append(act_b)
                ov_out_list.append(out_b)
            ov_idx_t = torch.cat(ov_pos_list, dim=0)
            ov_out_all = torch.cat(ov_out_list, dim=0)

        # Tier 1: Capped BMM over main slots (bounded [C, <=128, d])
        px = torch.zeros((C * mc, d), device=device, dtype=cdt)
        px.index_copy_(0, flat_slot, x_main)
        px3 = px.view(C, mc, d)

        pre = torch.bmm(px3, U.transpose(1, 2))
        sig = torch.sigmoid(pre)
        act = pre * sig
        po = torch.bmm(act, VT)

        out = torch.empty((N, d), device=device, dtype=cdt)
        out.index_copy_(0, main_pos, po.view(C * mc, d).index_select(0, flat_slot))
        if has_overflow:
            out.index_copy_(0, ov_idx_t, ov_out_all)
            ctx.ov_tensors = (ov_pos_list, ov_x_list, ov_pre_list, ov_sig_list, ov_act_list)
            ctx.ov_info = ov_info
        else:
            ctx.ov_tensors = None
            ctx.ov_info = None

        ctx.save_for_backward(px3, pre, sig, act, U, VT, main_pos, flat_slot)
        ctx.meta = (N, C, mc, d, m, x.dtype, bank_blocks.dtype, cdt, has_overflow)
        return out.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.empty:
            return torch.zeros_like(grad_out), None, None, None, None
        px3, pre, sig, act, U, VT, main_pos, flat_slot = ctx.saved_tensors
        N, C, mc, d, m, x_dt, b_dt, cdt, has_overflow = ctx.meta
        go_c = grad_out.to(cdt)

        dpo = torch.zeros((C * mc, d), device=go_c.device, dtype=cdt)
        dpo.index_copy_(0, flat_slot, go_c.index_select(0, main_pos))
        dpo3 = dpo.view(C, mc, d)

        d_act = torch.bmm(dpo3, VT.transpose(1, 2))
        d_VT = torch.bmm(act.transpose(1, 2), dpo3)
        d_pre = d_act * (sig * (1.0 + pre * (1.0 - sig)))
        d_px = torch.bmm(d_pre, U)
        d_U = torch.bmm(d_pre.transpose(1, 2), px3)

        dx = torch.empty((N, d), device=go_c.device, dtype=cdt)
        dx.index_copy_(0, main_pos, d_px.view(C * mc, d).index_select(0, flat_slot))

        if has_overflow:
            ov_pos_list, ov_x_list, ov_pre_list, ov_sig_list, ov_act_list = ctx.ov_tensors
            for (b, _s0, _e0), pos_b, xb, pre_b, sig_b, act_b in zip(
                ctx.ov_info, ov_pos_list, ov_x_list, ov_pre_list, ov_sig_list, ov_act_list
            ):
                go_b = go_c.index_select(0, pos_b)
                d_act_b = go_b.mm(VT[b].t())
                d_VT[b] = d_VT[b] + act_b.t().mm(go_b)
                d_pre_b = d_act_b * (sig_b * (1.0 + pre_b * (1.0 - sig_b)))
                dx_b = d_pre_b.mm(U[b])
                d_U[b] = d_U[b] + d_pre_b.t().mm(xb)
                dx.index_copy_(0, pos_b, dx_b)

        d_blk = torch.cat([d_U, d_VT], dim=1)
        return dx.to(x_dt), None, d_blk.to(b_dt), None, None


def bucket_grouped_sparse_bank(
    s_tilde: torch.Tensor,
    idx_k: torch.Tensor,
    bank_blocks: torch.Tensor,
    m: int,
) -> torch.Tensor:
    """Sparse micro-block bank dispatch: legacy BMM, dynamic-CAP BMM, or fused Triton."""
    if _BANK_BACKEND == "triton" and _HAS_TRITON and s_tilde.is_cuda and (s_tilde.shape[-1] % 64 == 0) and (m % 16 == 0):
        return _TritonSparseBankFn.apply(s_tilde, idx_k, bank_blocks, m)
    if _BANK_BACKEND == "bmm_dyn":
        return _FastBucketBankFn.apply(s_tilde, idx_k, bank_blocks, m, True)
    return _FastBucketBankFn.apply(s_tilde, idx_k, bank_blocks, m, False)


def compute_bit_balance_loss(
    dots: torch.Tensor,
    tau: torch.Tensor,
    t_soft: float = 0.5,
) -> torch.Tensor:
    """Nullspace-proof soft SimHash marginal balance + standardized cross-bit decorrelation.

    Uses standardized z_n = (z - mean(z)) / (std(z) + 1e-4) so pushing s_tilde into the
    (d - K*B)-dimensional nullspace (dots -> 0) cannot trivially reduce the penalty.
    Args:
      dots: [N, K, B] FP32 compass projections
      tau:  [K, B] FP32 running median thresholds (detached inside)
    """
    N, _K, B = dots.shape
    z = torch.tanh((dots.float() - tau.detach().float().unsqueeze(0)) / float(t_soft))
    z_mean = z.mean(dim=0)  # [K, B]
    bal_term = z_mean.pow(2).mean()
    if N <= 1 or B <= 1:
        return bal_term
    z_c = z - z_mean.unsqueeze(0)
    z_std = z_c.std(dim=0, unbiased=False, keepdim=True) + 1e-4
    z_n = (z_c / z_std).permute(1, 0, 2)  # [K, N, B]
    corr = torch.bmm(z_n.transpose(1, 2), z_n) / float(N)  # [K, B, B]
    eye_b = torch.eye(B, device=dots.device, dtype=torch.float32).unsqueeze(0)
    off_corr = corr * (1.0 - eye_b)
    decorr_term = off_corr.pow(2).sum(dim=(-1, -2)).mean() / float(B * (B - 1))
    return bal_term + decorr_term


class DrishiV4(nn.Module):
    """Drishi v0.4 hybrid sparse geometric language model."""

    def __init__(self, cfg: DrishiV4Config, seed: int = 12122026) -> None:
        super().__init__()
        self.cfg = cfg
        g = torch.Generator().manual_seed(seed)

        # Frozen orthogonalized Rademacher compasses [L, K_max, B, d] in {-1, +1}
        c_np = make_ortho_rademacher_compass(cfg.L, cfg.K_max, cfg.B, cfg.d, seed=seed)
        self.register_buffer("compass", torch.from_numpy(c_np))

        # Running EMA stats (FP32, non-trainable)
        self.register_buffer("mu", torch.zeros(cfg.L, cfg.d, dtype=torch.float32))
        self.register_buffer("tau", torch.zeros(cfg.L, cfg.K_max, cfg.B, dtype=torch.float32))

        # Fixed mixer RoPE step angles (FP32)
        half = cfg.d // 2
        p = torch.arange(half, dtype=torch.float64)
        th = 10000.0 ** (-2.0 * p / float(cfg.d))
        self.register_buffer("mixer_cos", torch.cos(th).float(), persistent=False)
        self.register_buffer("mixer_sin", torch.sin(th).float(), persistent=False)
        self.register_buffer("bit_shifts", torch.arange(cfg.B, dtype=torch.int64), persistent=False)

        # Weight-tied embedding / Full LM head
        self.emb = nn.Parameter(torch.randn(cfg.vocab, cfg.d, generator=g) * (1.0 / math.sqrt(cfg.d)))

        # Factorized Lite head (for Drishi-Lite K=2)
        self.proj_lite = nn.Parameter(torch.randn(cfg.d_lite, cfg.d, generator=g) * (1.0 / math.sqrt(cfg.d)))
        self.w_head_lite = nn.Parameter(
            torch.randn(cfg.vocab, cfg.d_lite, generator=g) * (1.0 / math.sqrt(cfg.d_lite))
        )

        # Mixer + gating + residual scales (tied lambda per RoPE pair: [L, d/2])
        frac = torch.linspace(0.0, 1.0, half)
        wd_init = (-2.0 + 6.0 * frac).unsqueeze(0).repeat(cfg.L, 1)  # spans lam ~ 0.12..0.98
        self.w_decay = nn.Parameter(wd_init)
        self.w_gate = nn.Parameter(torch.zeros(cfg.L, cfg.d))
        self.b_gate = nn.Parameter(torch.ones(cfg.L, cfg.d))
        self.gamma = nn.Parameter(torch.full((cfg.L, cfg.d), 0.1))
        self.norm_final_w = nn.Parameter(torch.ones(cfg.d))

        # Sparse micro-blocks as L*K_max LEAF Parameters [2^B, 2*m, d] (avoids 828 MB SelectBackward!)
        std_u = math.sqrt(2.0 / cfg.d)
        std_v = 1.0 / math.sqrt(cfg.m * cfg.K_max)
        bank_params: List[nn.Parameter] = []
        for _l in range(cfg.L):
            for _k in range(cfg.K_max):
                bk = torch.empty(cfg.num_blocks, 2 * cfg.m, cfg.d)
                bk[:, : cfg.m, :] = torch.randn(cfg.num_blocks, cfg.m, cfg.d, generator=g) * std_u
                bk[:, cfg.m :, :] = torch.randn(cfg.num_blocks, cfg.m, cfg.d, generator=g) * std_v
                bank_params.append(nn.Parameter(bk))
        self.banks = nn.ParameterList(bank_params)

        # Hybrid Local MQA Attention layers (per-slot windows, e.g. L1=64, L4=1024)
        self.attn_layers_list = cfg.attn_layers
        self.layer_to_attn: Dict[int, int] = {l: i for i, l in enumerate(self.attn_layers_list)}
        self.attn_blocks = nn.ModuleList([
            LocalMQAAttention(cfg, window=cfg.attn_window_for_slot(i))
            for i in range(len(self.attn_layers_list))
        ])

        self.step_count = 0

    @torch.no_grad()
    def init_lite_head_from_svd(self) -> None:
        """Warm-start proj_lite and w_head_lite via truncated SVD of weight-tied emb."""
        W = self.emb.float()  # [V, d]
        # Compute economy SVD on CPU or GPU (V x d is small)
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        k = self.cfg.d_lite
        sqrt_s = torch.sqrt(S[:k])
        self.w_head_lite.copy_((U[:, :k] * sqrt_s.unsqueeze(0)).to(self.w_head_lite.dtype))
        self.proj_lite.copy_((Vh[:k, :] * sqrt_s.unsqueeze(1)).to(self.proj_lite.dtype))

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        active_k: int,
        collect_stats: bool = False,
        reset_on_eos: bool = True,
    ) -> Tuple[torch.Tensor, Optional[dict]]:
        """Run full sequence through layers 0..L-1 and final RMSNorm.

        Returns:
          (x_final_norm[B, T, d], stats_dict or None)
        """
        cfg = self.cfg
        if not (1 <= active_k <= cfg.K_max):
            raise ValueError(f"active_k must be in [1, {cfg.K_max}]")

        B, T = input_ids.shape
        N = B * T
        device = input_ids.device

        x_curr = F.embedding(input_ids, self.emb)  # [B, T, d]
        if self.training and cfg.dropout > 0.0:
            x_curr = F.dropout(x_curr, p=cfg.dropout)

        reset_before = None
        doc_ids = None
        if reset_on_eos:
            reset_before = torch.zeros((B, T), device=device, dtype=torch.bool)
            if T > 1:
                reset_before[:, 1:] = input_ids[:, :-1] == cfg.eos_id
            doc_ids = torch.cumsum(reset_before.long(), dim=1)

        inv_sqrt_k = 1.0 / math.sqrt(float(active_k))
        mu_means: List[torch.Tensor] = []
        tau_dots: List[torch.Tensor] = []
        hit_counts: List[torch.Tensor] = []
        iso_loss = x_curr.new_zeros((), dtype=torch.float32)
        bit_bal_loss = x_curr.new_zeros((), dtype=torch.float32)

        for l in range(cfg.L):
            # Optional Hybrid Local MQA Attention before Stage A
            if l in self.layer_to_attn:
                slot = self.layer_to_attn[l]
                x_curr = self.attn_blocks[slot](x_curr, doc_ids=doc_ids)

            # Stage A: FP32 complex-scalar Rotary-Decay parallel scan
            lam_l = torch.sigmoid(self.w_decay[l].float())
            s = complex_rotary_decay_scan(
                x_curr, lam_l, self.mixer_cos, self.mixer_sin, reset_before=reset_before
            )  # [B, T, d] FP32

            # Stage B: Centering + Weightless RMSNorm (FP32)
            centered = s - self.mu[l].float()
            s_tilde_f = weightless_rmsnorm(centered)  # [B, T, d] FP32
            s_tilde_flat_f = s_tilde_f.reshape(N, cfg.d)
            s_tilde_flat = s_tilde_flat_f.to(x_curr.dtype)

            # Zero-inference-cost isotropy penalty prevents SimHash joint-bit collapse
            if collect_stats and self.training:
                stride = max(1, N // 512)
                sub = s_tilde_flat_f[::stride]
                sub_mean = sub.mean(dim=0)
                sub_c = sub - sub_mean.unsqueeze(0)
                cov = (sub_c.T @ sub_c) / float(max(sub.shape[0], 1))
                off = cov - torch.diag(torch.diag(cov))
                iso_loss = iso_loss + (off.pow(2).mean() + sub_mean.pow(2).mean())

            # Stage C: SimHash routing in true FP32 (strict > matches NumPy & v0.1)
            comp_k = self.compass[l, :active_k].float()  # [active_k, B, d]
            with torch.amp.autocast("cuda", enabled=False):
                dots = torch.einsum("nd,kbd->nkb", s_tilde_flat_f, comp_k)  # [N, active_k, B]
                if collect_stats and self.training:
                    bit_bal_loss = bit_bal_loss + compute_bit_balance_loss(dots, self.tau[l, :active_k])
                bits = (dots > self.tau[l, :active_k].float().unsqueeze(0)).long()
            idxs = (bits << self.bit_shifts.view(1, 1, cfg.B)).sum(dim=-1)  # [N, active_k]

            if collect_stats:
                with torch.no_grad():
                    mu_means.append(s.reshape(N, cfg.d).mean(dim=0))
                    tau_dots.append(dots.detach())
                    lc = torch.zeros((active_k, cfg.num_blocks), device=device, dtype=torch.int64)
                    for k in range(active_k):
                        lc[k] = torch.bincount(idxs[:, k], minlength=cfg.num_blocks)
                    hit_counts.append(lc)

            acc = torch.zeros((N, cfg.d), device=device, dtype=s_tilde_flat.dtype)
            l_base = l * cfg.K_max
            for k in range(active_k):
                acc = acc + bucket_grouped_sparse_bank(
                    s_tilde_flat, idxs[:, k], self.banks[l_base + k], cfg.m
                )

            g = torch.sigmoid(self.w_gate[l].type_as(acc) * s_tilde_flat + self.b_gate[l].type_as(acc))
            dx = F.silu(acc * inv_sqrt_k) * g

            # Stage D: Anti-Thrashing Residual Chaining
            dx_norm = weightless_rmsnorm(dx).view(B, T, cfg.d)
            x_curr = x_curr + self.gamma[l].type_as(x_curr) * dx_norm

        x_norm = weighted_rmsnorm(x_curr, self.norm_final_w)

        stats = None
        if collect_stats:
            stats = {
                "mu_means": torch.stack(mu_means, dim=0),      # [L, d]
                "tau_dots": torch.stack(tau_dots, dim=0),      # [L, N, K, B]
                "hit_counts": torch.stack(hit_counts, dim=0),  # [L, active_k, num_blocks]
                "iso_loss": iso_loss / float(cfg.L),           # legacy covariance aux (normalized by L)
                "bit_bal_loss": bit_bal_loss / float(cfg.L),   # nullspace-proof soft bit-balance + decorr
            }
        return x_norm, stats

    def logits_full(self, x_norm: torch.Tensor) -> torch.Tensor:
        return F.linear(x_norm, self.emb.type_as(x_norm))

    def logits_lite(self, x_norm: torch.Tensor) -> torch.Tensor:
        x_lite = F.linear(x_norm, self.proj_lite.type_as(x_norm))
        return F.linear(x_lite, self.w_head_lite.type_as(x_lite))

    @torch.no_grad()
    def update_ema_stats(self, stats: dict, ema_rate: float) -> None:
        """Update running EMA mean mu and chunk-median tau from a K_max pass."""
        oma = 1.0 - ema_rate
        self.mu.mul_(oma).add_(stats["mu_means"].float(), alpha=ema_rate)
        if "tau_med" in stats:
            med = stats["tau_med"].float()
        else:
            # tau_dots: [L, N, K_max, B] -> median along dim=1 (tokens)
            med = torch.median(stats["tau_dots"].float(), dim=1).values  # [L, K_max, B]
        self.tau.mul_(oma).add_(med, alpha=ema_rate)

    @torch.no_grad()
    def probe_routing(self, probe_ids: torch.Tensor, active_k: int) -> torch.Tensor:
        """Return active bucket indices [L, T, active_k] for flip% telemetry."""
        cfg = self.cfg
        ids = probe_ids.unsqueeze(0) if probe_ids.dim() == 1 else probe_ids
        B, T = ids.shape
        device = ids.device
        x_curr = F.embedding(ids, self.emb)
        reset_before = torch.zeros((B, T), device=device, dtype=torch.bool)
        if T > 1:
            reset_before[:, 1:] = ids[:, :-1] == cfg.eos_id
        doc_ids = torch.cumsum(reset_before.long(), dim=1)

        all_idx = []
        for l in range(cfg.L):
            if l in self.layer_to_attn:
                x_curr = self.attn_blocks[self.layer_to_attn[l]](x_curr, doc_ids=doc_ids)
            lam_l = torch.sigmoid(self.w_decay[l].float())
            s = complex_rotary_decay_scan(
                x_curr, lam_l, self.mixer_cos, self.mixer_sin, reset_before=reset_before
            )
            s_tilde = weightless_rmsnorm(s - self.mu[l].float()).reshape(B * T, cfg.d)
            comp_k = self.compass[l, :active_k].float()
            dots = torch.einsum("nd,kbd->nkb", s_tilde, comp_k)
            bits = (dots > self.tau[l, :active_k].float().unsqueeze(0)).long()
            idxs = (bits << self.bit_shifts.view(1, 1, cfg.B)).sum(dim=-1)
            all_idx.append(idxs.view(T, active_k))

            acc = torch.zeros((B * T, cfg.d), device=device, dtype=x_curr.dtype)
            l_base = l * cfg.K_max
            for k in range(active_k):
                acc = acc + bucket_grouped_sparse_bank(
                    s_tilde.to(x_curr.dtype), idxs[:, k], self.banks[l_base + k], cfg.m
                )
            g = torch.sigmoid(self.w_gate[l] * s_tilde.to(x_curr.dtype) + self.b_gate[l])
            dx = F.silu(acc * (1.0 / math.sqrt(float(active_k)))) * g
            x_curr = x_curr + self.gamma[l] * weightless_rmsnorm(dx).view(B, T, cfg.d)
        return torch.stack(all_idx, dim=0)  # [L, T, active_k]

    def stacked_blocks_numpy(self) -> np.ndarray:
        cfg = self.cfg
        arr = np.empty((cfg.L, cfg.K_max, cfg.num_blocks, 2 * cfg.m, cfg.d), dtype=np.float32)
        for l in range(cfg.L):
            for k in range(cfg.K_max):
                arr[l, k] = self.banks[l * cfg.K_max + k].detach().cpu().float().numpy()
        return arr

    def export_state_numpy(self) -> Dict[str, np.ndarray]:
        """Convert model parameters/buffers to a plain NumPy dict for export_v4.py."""
        out: Dict[str, np.ndarray] = {
            "compass": self.compass.detach().cpu().float().numpy(),
            "mu": self.mu.detach().cpu().float().numpy(),
            "tau": self.tau.detach().cpu().float().numpy(),
            "emb": self.emb.detach().cpu().float().numpy(),
            "proj_lite": self.proj_lite.detach().cpu().float().numpy(),
            "w_head_lite": self.w_head_lite.detach().cpu().float().numpy(),
            "w_decay": self.w_decay.detach().cpu().float().numpy(),
            "w_gate": self.w_gate.detach().cpu().float().numpy(),
            "b_gate": self.b_gate.detach().cpu().float().numpy(),
            "gamma": self.gamma.detach().cpu().float().numpy(),
            "norm_final_w": self.norm_final_w.detach().cpu().float().numpy(),
            "blocks": self.stacked_blocks_numpy(),
        }
        for i, ab in enumerate(self.attn_blocks):
            out[f"attn.{i}.norm_w"] = ab.norm_w.detach().cpu().float().numpy()
            out[f"attn.{i}.q_norm_w"] = ab.q_norm_w.detach().cpu().float().numpy()
            out[f"attn.{i}.k_norm_w"] = ab.k_norm_w.detach().cpu().float().numpy()
            out[f"attn.{i}.gamma_attn"] = ab.gamma_attn.detach().cpu().float().numpy()
            out[f"attn.{i}.wq"] = ab.wq.weight.detach().cpu().float().numpy()
            out[f"attn.{i}.wk"] = ab.wk.weight.detach().cpu().float().numpy()
            out[f"attn.{i}.wv"] = ab.wv.weight.detach().cpu().float().numpy()
            out[f"attn.{i}.wo"] = ab.wo.weight.detach().cpu().float().numpy()
        return out


def chunked_ce_loss(
    x_norm: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 512,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Zero-sync, memory-bounded exact cross-entropy loss over flattened [N, d] hidden states."""
    xf = x_norm.reshape(-1, x_norm.shape[-1])
    tf = targets.reshape(-1)
    N = xf.shape[0]
    if N <= chunk_size:
        logits = F.linear(xf, weight.type_as(xf)).float()
        return F.cross_entropy(logits, tf, ignore_index=ignore_index)

    total_loss = xf.new_zeros((), dtype=torch.float32)
    total_cnt = (tf != ignore_index).sum().clamp_min(1).float()
    for s in range(0, N, chunk_size):
        e = min(s + chunk_size, N)
        t_c = tf[s:e]
        logits = F.linear(xf[s:e], weight.type_as(xf)).float()
        loss_c = F.cross_entropy(logits, t_c, ignore_index=ignore_index, reduction="sum")
        total_loss = total_loss + loss_c
    return total_loss / total_cnt


def chunked_ce_and_kl_loss(
    student_x: torch.Tensor,
    student_w: torch.Tensor,
    teacher_x_detached: torch.Tensor,
    teacher_w_detached: torch.Tensor,
    targets: torch.Tensor,
    kl_alpha: float = 0.5,
    temperature: float = 2.0,
    chunk_size: int = 512,
    ignore_index: int = -100,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync, low-VRAM chunked CE + KL distillation loss (ideal for T4 15 GB)."""
    sx = student_x.reshape(-1, student_x.shape[-1])
    tx = teacher_x_detached.reshape(-1, teacher_x_detached.shape[-1])
    tf = targets.reshape(-1)
    N = sx.shape[0]

    ce_sum = sx.new_zeros((), dtype=torch.float32)
    kl_sum = sx.new_zeros((), dtype=torch.float32)
    valid_tot = (tf != ignore_index).sum().clamp_min(1).float()
    inv_t = 1.0 / float(temperature)
    t_sq = float(temperature * temperature)

    for s in range(0, N, chunk_size):
        e = min(s + chunk_size, N)
        t_c = tf[s:e]
        s_logits = F.linear(sx[s:e], student_w.type_as(sx)).float()
        ce_sum = ce_sum + F.cross_entropy(s_logits, t_c, ignore_index=ignore_index, reduction="sum")

        with torch.no_grad():
            t_logits = F.linear(tx[s:e], teacher_w_detached.type_as(tx)).float()
            t_prob = F.softmax(t_logits * inv_t, dim=-1)
        s_logp = F.log_softmax(s_logits * inv_t, dim=-1)
        kl_tok = F.kl_div(s_logp, t_prob, reduction="none").sum(dim=-1) * t_sq
        mask = (t_c != ignore_index).float()
        kl_sum = kl_sum + (kl_tok * mask).sum()

    ce = ce_sum / valid_tot
    kl = kl_sum / valid_tot
    return ce + kl_alpha * kl, ce.detach()
