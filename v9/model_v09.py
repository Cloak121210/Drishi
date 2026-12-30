"""Drishiシ v0.9 (GCLM-Compass) PyTorch model — locked SPEC_v0.9.md (`A1`, 310.37M).

Architecture (single shared checkpoint, Cutie K=8 & Lite K=2):
  - Spine: d=384, L=12 layers, tied embedding/LM head (V=16,384, real '\\n' BPE).
  - Pure compute-address sparse memory (zero learned router weights / MoE biases):
      B=7 (128 micro-blocks/bank), K_max=8, K_lite=2, m=32 -> 12,288 micro-blocks.
  - Rotary-Decay state mixer on ALL L=12 layers (tied lambda per RoPE pair, FP32
    Triton / Hillis-Steele scan with per-token <eos> resets).
  - Tier-gated MQA Attention (n_q=6, n_kv=1, d_h=64, Pre-RMSNorm, QK-Norm, RoPE,
    gamma_attn=0.1, exact FP32 SDPA with <eos> doc-boundary masking):
      * Cutie (6 layers): [1, 3, 5, 7, 9, 11]
      * Lite  (4 layers): [1, 5, 9, 11]   (strict subset of Cutie)
  - Prefix-Split (Matryoshka) On-Demand LM Head (zero data/frequency hardcoding):
      * Nested prefix 0..64 (Lite) subset 0..128 (Cutie) subset 0..384 (full).
      * Training: exact full-vocab CE + scaled prefix CE auxiliaries
        (lam_cutie=0.08 @ c=128, lam_lite_on_cutie=0.05 @ c=64, lam_lite=0.10 @ c=64,
         gamma(c) = sqrt(d / c)).
      * Export/Eval: block-64 RHT-INT4 gs=64 prefix [V, 128] + per-row INT8 tail [V, 256]
        (zero prefix duplication; M_lite=256, M_cutie=512).
  - Per-Token 2-Bit Lloyd-Max Hadamard-Sketch On-Demand KV-Cache (eval/inference):
      * 18 B/tok/layer (16 B packed 2-bit RHT codes + 2 B FP16 L2 norm), no chunking/centroids.
      * Always-read W_loc=64 + top-K_fetch=64 non-local exact FP16 (K, V) tokens.

Reuses all proven 0-skip v0.8 Triton kernels (dynamic zero-sync GPU go_scale, FP32
dpre/gx/dU/dVT, upstream-inf propagation) and nullspace-proof bit_balance_loss.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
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

# Locked 2-bit Lloyd-Max Gaussian codebook (zero-mean unit-variance)
LLOYD_MAX_2BIT_CENTROIDS = (-1.5104176, -0.4527800, 0.4527800, 1.5104176)
LLOYD_MAX_2BIT_BOUNDARIES = (-0.9815988, 0.0, 0.9815988)

# Runtime-configurable fast-kernel switches (FP32 SDPA always enforced for T4 safety).
_USE_TRITON_SCAN: bool = False
_BANK_BACKEND: str = "legacy"  # "legacy" | "bmm_dyn" | "triton" | "fused_bmm"


def set_fast_kernels(
    triton_scan: Optional[bool] = None,
    bank_backend: Optional[str] = None,
) -> None:
    """Configure runtime kernel backends for DrishiV09."""
    global _USE_TRITON_SCAN, _BANK_BACKEND
    if triton_scan is not None:
        _USE_TRITON_SCAN = bool(triton_scan and _HAS_TRITON)
    if bank_backend is not None:
        if bank_backend not in ("legacy", "bmm_dyn", "triton", "fused_bmm"):
            raise ValueError(f"Unknown bank_backend={bank_backend!r}")
        if bank_backend == "triton" and not _HAS_TRITON:
            _BANK_BACKEND = "bmm_dyn"
        else:
            _BANK_BACKEND = bank_backend


def has_triton() -> bool:
    return _HAS_TRITON


def _mask_from_layers(layers: Tuple[int, ...]) -> int:
    mask = 0
    for l in layers:
        mask |= 1 << int(l)
    return mask


@dataclass
class DrishiV09Config:
    vocab: int = 16384
    d: int = 384
    L: int = 12
    B: int = 7
    K_max: int = 8
    K_lite: int = 2
    m: int = 32
    n_q: int = 6
    n_kv: int = 1
    window: int = 1024  # Exact doc-masked SDPA training horizon
    cutie_attn_mask: int = _mask_from_layers((1, 3, 5, 7, 9, 11))
    lite_attn_mask: int = _mask_from_layers((1, 5, 9, 11))
    # Prefix-Split (Matryoshka) LM Head
    c_lite: int = 64
    c_cutie: int = 128
    M_lite: int = 256
    M_cutie: int = 512
    lam_cutie: float = 0.08
    lam_lite_on_cutie: float = 0.05
    lam_lite: float = 0.10
    head_rht_seed: int = 901026
    head_group_size: int = 64
    # Per-token 2-bit RHT On-Demand KV-Cache (eval/inference)
    w_loc: int = 64
    k_fetch: int = 64
    kv_rht_seed: int = 902026
    eos_id: int = 1
    pad_id: int = 0
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.d % self.n_q != 0:
            raise ValueError(f"d={self.d} not divisible by n_q={self.n_q}")
        if self.d % 2 != 0:
            raise ValueError(f"d={self.d} must be even for Rotary-Decay")
        if self.n_q % self.n_kv != 0:
            raise ValueError(f"n_q={self.n_q} not divisible by n_kv={self.n_kv}")
        if not (1 <= self.K_lite <= self.K_max):
            raise ValueError(f"K_lite={self.K_lite} must be in [1, K_max={self.K_max}]")
        if (self.lite_attn_mask & ~self.cutie_attn_mask) != 0:
            bad = [l for l in range(self.L) if ((self.lite_attn_mask & ~self.cutie_attn_mask) >> l) & 1]
            raise ValueError(
                f"Invalid lite_attn_mask: Lite layers {bad} are not present in cutie_attn_mask!"
            )
        if not (0 < self.c_lite <= self.c_cutie <= self.d):
            raise ValueError(
                f"Expected 0 < c_lite ({self.c_lite}) <= c_cutie ({self.c_cutie}) <= d ({self.d})"
            )
        if self.c_lite % 64 != 0 or self.c_cutie % 64 != 0:
            # Allow tiny synthetic unit tests when d < 64
            if self.d >= 64:
                raise ValueError(
                    f"c_lite ({self.c_lite}) and c_cutie ({self.c_cutie}) must be multiples of 64 for block-64 RHT"
                )
        if self.d >= 64 and self.head_dim != 64 and self.head_dim % 64 != 0:
            raise ValueError(f"head_dim={self.head_dim} must be a multiple of 64 for 2-bit RHT KV")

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
    def cutie_attn_layers(self) -> List[int]:
        return [l for l in range(self.L) if (self.cutie_attn_mask >> l) & 1]

    @property
    def lite_attn_layers(self) -> List[int]:
        return [l for l in range(self.L) if (self.lite_attn_mask >> l) & 1]

    @property
    def n_attn(self) -> int:
        return len(self.cutie_attn_layers)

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
    """Zero-padding, zero-sync Triton fused sparse micro-block bank (dynamic go_scale + inf guard)."""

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
    B, T, d = x.shape
    half = d // 2
    xf = x.float()
    xr, xi = xf[..., 0::2], xf[..., 1::2]

    lam_f = lam.float().view(1, 1, half)
    oml = 1.0 - lam_f
    ar_base = (lam_f * cos_step.float().view(1, 1, half)).expand(B, T, half)
    ai_base = (lam_f * sin_step.float().view(1, 1, half)).expand(B, T, half)

    if reset_before is not None:
        keep = (~reset_before).float().unsqueeze(-1)
        ar = ar_base * keep
        ai = ai_base * keep
    else:
        ar = ar_base.clone()
        ai = ai_base.clone()

    br = oml * xr
    bi = oml * xi

    if init_state is not None:
        sf = init_state.float()
        sr0, si0 = sf[:, 0::2], sf[:, 1::2]
        a0r, a0i = ar[:, 0, :], ai[:, 0, :]
        br0 = br[:, 0, :] + (a0r * sr0 - a0i * si0)
        bi0 = bi[:, 0, :] + (a0r * si0 + a0i * sr0)
        br = torch.cat([br0.unsqueeze(1), br[:, 1:, :]], dim=1)
        bi = torch.cat([bi0.unsqueeze(1), bi[:, 1:, :]], dim=1)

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
    sf = state.float()
    xf = x_t.float()
    s0, s1 = sf[..., 0::2], sf[..., 1::2]
    c, s = cos_step.float(), sin_step.float()
    r0 = s0 * c - s1 * s
    r1 = s0 * s + s1 * c
    lf = lam.float()
    oml = 1.0 - lf
    out = torch.empty_like(sf)
    out[..., 0::2] = lf * r0 + oml * xf[..., 0::2]
    out[..., 1::2] = lf * r1 + oml * xf[..., 1::2]
    return out


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x0, x1 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x0 * cos - x1 * sin
    out[..., 1::2] = x0 * sin + x1 * cos
    return out


def make_ortho_rademacher_compass(
    L: int, K_max: int, B: int, d: int, seed: int = 12122026
) -> np.ndarray:
    """Frozen Gram-Schmidt orthogonalized Rademacher compasses [L, K_max, B, d] in {-1, +1}."""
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


def make_rht_signs(dim: int, seed: int) -> np.ndarray:
    """Deterministic Rademacher sign vector in {-1.0, +1.0} for orthogonal RHT."""
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=dim)


def fwht_block64(x: torch.Tensor) -> torch.Tensor:
    """Normalized orthogonal Walsh-Hadamard transform applied independently to each 64-dim block.

    Self-inverse & orthogonal: fwht_block64(fwht_block64(x)) == x, ||fwht_block64(x)|| == ||x||.
    """
    orig_shape = x.shape
    if orig_shape[-1] % 64 != 0:
        raise ValueError(f"Last dim {orig_shape[-1]} must be a multiple of 64 for fwht_block64")
    h = x.float().reshape(*orig_shape[:-1], orig_shape[-1] // 64, 64)
    step = 1
    while step < 64:
        h = h.view(*h.shape[:-1], -1, 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.stack((a + b, a - b), dim=-2).reshape(*orig_shape[:-1], orig_shape[-1] // 64, 64)
        step <<= 1
    return (h * 0.125).reshape(orig_shape)  # 1 / sqrt(64)


def rht_block64_forward(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Apply randomized Hadamard transform: H_64 * (signs * x) per 64-dim block."""
    return fwht_block64(x.float() * signs.float())


def pack_int4_gs64(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric signed INT4 ([-7, 7], gs=64) packed LSB-first uint8 + FP16 group scales."""
    rows, cols = w.shape
    if cols % 64 != 0:
        raise ValueError(f"cols={cols} must be divisible by 64")
    n_groups = cols // 64
    wg = w.float().view(rows, n_groups, 64)
    max_abs = wg.abs().amax(dim=-1, keepdim=True)
    scales = (max_abs / 7.0).clamp_min(1e-8).to(torch.float16)
    q = torch.round(wg / scales.float()).clamp(-7, 7).to(torch.int8)  # [rows, n_groups, 64]
    u = (q + 8).to(torch.uint8).view(rows, cols)  # offset-binary [1..15]
    packed = (u[:, 0::2] & 0x0F) | ((u[:, 1::2] & 0x0F) << 4)
    return packed.contiguous(), scales.squeeze(-1).contiguous()


def unpack_int4_gs64(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize packed INT4 gs=64 back to FP32."""
    rows, half_cols = packed.shape
    cols = half_cols * 2
    lo = (packed & 0x0F).to(torch.int8) - 8
    hi = ((packed >> 4) & 0x0F).to(torch.int8) - 8
    q = torch.stack((lo, hi), dim=-1).view(rows, cols // 64, 64).float()
    return (q * scales.float().unsqueeze(-1)).view(rows, cols)


def pack_int8_per_row(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 ([-127, 127]) + FP32 row scale."""
    wf = w.float()
    scales = (wf.abs().amax(dim=-1) / 127.0).clamp_min(1e-8).contiguous()
    q = torch.round(wf / scales.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).contiguous()
    return q, scales


def unpack_int8_per_row(q: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    return q.float() * scales.float().unsqueeze(-1)


@torch.no_grad()
def pack_matryoshka_head(
    w_emb: torch.Tensor,
    c_cutie: int = 128,
    head_rht_seed: int = 901026,
) -> Dict[str, torch.Tensor]:
    """Pack tied embedding/LM head into zero-duplication Matryoshka format:

      - Prefix [V, c_cutie]: block-64 RHT-INT4 (gs=64, FP16 scales) — serves BOTH Lite (0..64) & Cutie (0..128)
      - Tail   [V, d - c_cutie]: per-row symmetric INT8 (FP32 row scale)
    """
    V, d = w_emb.shape
    if c_cutie % 64 != 0 or c_cutie > d:
        raise ValueError(f"c_cutie={c_cutie} must be a multiple of 64 and <= d={d}")
    signs = torch.from_numpy(make_rht_signs(c_cutie, head_rht_seed)).to(w_emb.device)
    prefix_rht = rht_block64_forward(w_emb[:, :c_cutie], signs)
    p_packed, p_scales = pack_int4_gs64(prefix_rht)
    tail_q, tail_scales = pack_int8_per_row(w_emb[:, c_cutie:])
    return {
        "prefix_packed": p_packed,       # [V, c_cutie // 2] uint8
        "prefix_scales": p_scales,       # [V, c_cutie // 64] fp16
        "tail_q": tail_q,                # [V, d - c_cutie] int8
        "tail_scales": tail_scales,      # [V] fp32
        "signs": signs,                  # [c_cutie] fp32
        "c_cutie": torch.tensor(c_cutie, dtype=torch.int64),
        "d": torch.tensor(d, dtype=torch.int64),
    }


def matryoshka_head_bytes(packed: Dict[str, torch.Tensor]) -> int:
    return sum(
        int(packed[k].numel() * packed[k].element_size())
        for k in ("prefix_packed", "prefix_scales", "tail_q", "tail_scales")
    )


@torch.no_grad()
def audit_matryoshka_head_recall(
    x_norm: torch.Tensor,
    w_emb: torch.Tensor,
    targets: torch.Tensor,
    packed: Dict[str, torch.Tensor],
    c_coarse: int,
    M_shortlist: int,
) -> Dict[str, float]:
    """Audit Prefix-Split (Matryoshka) on-demand LM head vs exact FP32 full-vocab logits.

    Applies block-64 RHT to x[:, :c_coarse] so <RHT(x), RHT(w)> == <x, w> (no full-vocab unpack).
    Fine rescoring reads remaining prefix slab dims [c_coarse..c_cutie] + INT8 tail [c_cutie..d]
    ONLY for the M_shortlist candidate tokens per position.
    """
    xf = x_norm.reshape(-1, x_norm.shape[-1]).float()
    tf = targets.reshape(-1)
    valid = tf >= 0
    xf = xf[valid]
    tf = tf[valid]
    N, d = xf.shape
    c_cutie = int(packed["c_cutie"].item())
    V = w_emb.shape[0]
    M = min(M_shortlist, V)
    gamma_c = math.sqrt(float(d) / float(c_coarse))

    # Exact FP32 reference
    ref_logits = xf @ w_emb.float().T  # [N, V]
    ref_top1 = ref_logits.argmax(dim=-1)
    ref_top5 = ref_logits.topk(5, dim=-1).indices
    exact_nll = float(F.cross_entropy(ref_logits, tf).item())

    # Coarse RHT-INT4 scoring on dims [0..c_coarse]
    signs = packed["signs"].to(xf.device)
    p_deq = unpack_int4_gs64(
        packed["prefix_packed"].to(xf.device), packed["prefix_scales"].to(xf.device)
    )  # [V, c_cutie]
    t_deq = unpack_int8_per_row(
        packed["tail_q"].to(xf.device), packed["tail_scales"].to(xf.device)
    )  # [V, d - c_cutie]

    x_c_rht = rht_block64_forward(xf[:, :c_coarse], signs[:c_coarse])
    coarse_logits = (x_c_rht @ p_deq[:, :c_coarse].T) * gamma_c
    short_idx = coarse_logits.topk(M, dim=-1).indices  # [N, M]

    # Fine rescore on shortlist ONLY (exact orthogonal dot on [c_coarse..c_cutie] + INT8 tail)
    cand_scores = torch.empty((N, M), device=xf.device, dtype=torch.float32)
    x_rem_rht = rht_block64_forward(xf[:, c_coarse:c_cutie], signs[c_coarse:c_cutie]) if c_coarse < c_cutie else None
    x_tail = xf[:, c_cutie:]
    for i in range(0, N, 256):
        e = min(i + 256, N)
        idx_b = short_idx[i:e]  # [b, M]
        s_b = torch.einsum("bd,bmd->bm", x_c_rht[i:e], p_deq[:, :c_coarse][idx_b])
        if x_rem_rht is not None:
            s_b = s_b + torch.einsum("bd,bmd->bm", x_rem_rht[i:e], p_deq[:, c_coarse:c_cutie][idx_b])
        s_b = s_b + torch.einsum("bd,bmd->bm", x_tail[i:e], t_deq[idx_b])
        cand_scores[i:e] = s_b

    best_local = cand_scores.argmax(dim=-1)
    pred_top1 = short_idx.gather(1, best_local.unsqueeze(1)).squeeze(1)
    top1_agree = float((pred_top1 == ref_top1).float().mean().item()) * 100.0
    in_shortlist = (short_idx == tf.unsqueeze(1)).any(dim=-1)
    tgt_recall = float(in_shortlist.float().mean().item()) * 100.0
    ref1_recall = float((short_idx == ref_top1.unsqueeze(1)).any(dim=-1).float().mean().item()) * 100.0
    # Top-5 overlap vs ref_top5 (computed from RESCORED candidates, not raw IDs)
    top5_local = cand_scores.topk(min(5, M), dim=-1).indices
    pred_top5 = short_idx.gather(1, top5_local)
    top5_hit = float((pred_top5 == ref_top1.unsqueeze(1)).any(dim=-1).float().mean().item()) * 100.0
    top5_agree = float((pred_top5.unsqueeze(2) == ref_top5.unsqueeze(1)).any(dim=2).float().mean().item()) * 100.0

    # Shortlist NLL conditioned on target surviving shortlist (honest diagnostic alongside recall)
    if in_shortlist.any():
        hit_scores = cand_scores[in_shortlist]
        hit_tgt = tf[in_shortlist].unsqueeze(1)
        hit_pos = (short_idx[in_shortlist] == hit_tgt).float().argmax(dim=-1)
        cond_nll = float(F.cross_entropy(hit_scores, hit_pos).item())
    else:
        cond_nll = float("nan")

    # Per-token RAM read bytes for this head tier
    coarse_bytes = V * (c_coarse // 2 + (c_coarse // 64) * 2)
    fine_rem_bytes = (c_cutie - c_coarse) // 2 + ((c_cutie - c_coarse) // 64) * 2
    fine_tail_bytes = (d - c_cutie) + 4
    rd_bytes = coarse_bytes + M * (fine_rem_bytes + fine_tail_bytes)

    return {
        "c": float(c_coarse),
        "M": float(M),
        "exact_nll": exact_nll,
        "cond_nll": cond_nll,
        "delta_nll_cond": cond_nll - exact_nll,
        "tgt_recall_pct": tgt_recall,
        "ref_top1_in_shortlist_pct": ref1_recall,
        "top1_agree_pct": top1_agree,
        "top5_agree_pct": top5_agree,
        "ref_top1_in_pred_top5_pct": top5_hit,
        "ram_kib_per_tok": rd_bytes / 1024.0,
    }


class RHTKVSketch:
    """Per-token 2-bit Lloyd-Max Hadamard-Sketch KV index (18 B/tok/layer for d_h=64).

    No block chunking, no centroids. Stores:
      - codes_packed: [N, d_h // 4] uint8  (16 B/tok @ d_h=64)
      - norms_fp16:   [N] float16          (2 B/tok)
    """

    def __init__(self, head_dim: int = 64, seed: int = 902026, device: torch.device = torch.device("cpu")) -> None:
        if head_dim % 64 != 0:
            raise ValueError(f"head_dim={head_dim} must be a multiple of 64")
        self.head_dim = head_dim
        self.bytes_per_tok = (head_dim // 4) + 2
        self.signs = torch.from_numpy(make_rht_signs(head_dim, seed)).to(device)
        self.centroids = torch.tensor(LLOYD_MAX_2BIT_CENTROIDS, dtype=torch.float32, device=device)
        self.boundaries = torch.tensor(LLOYD_MAX_2BIT_BOUNDARIES, dtype=torch.float32, device=device)

    @torch.no_grad()
    def encode(self, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode post-RoPE keys [..., d_h] -> (packed_codes[..., d_h//4] uint8, norms[...] fp16)."""
        kf = k.float()
        norms = kf.norm(dim=-1).clamp_min(1e-8)
        k_unit = kf / norms.unsqueeze(-1)
        rot = rht_block64_forward(k_unit, self.signs.to(k.device))
        # Scale by sqrt(d_h) so rotated coordinates are ~N(0, 1)
        z = rot * math.sqrt(float(self.head_dim))
        b = self.boundaries.to(k.device)
        codes = torch.bucketize(z, b).to(torch.uint8)  # 0..3
        c_view = codes.view(*codes.shape[:-1], self.head_dim // 4, 4)
        packed = (
            (c_view[..., 0] & 0x3)
            | ((c_view[..., 1] & 0x3) << 2)
            | ((c_view[..., 2] & 0x3) << 4)
            | ((c_view[..., 3] & 0x3) << 6)
        )
        return packed.contiguous(), norms.to(torch.float16).contiguous()

    @torch.no_grad()
    def score(
        self,
        q: torch.Tensor,
        packed_codes: torch.Tensor,
        norms_fp16: torch.Tensor,
    ) -> torch.Tensor:
        """Approximate dot products <q, k> using 2-bit RHT sketch (handles multi-query MQA).

        Args:
          q:            [B, n_q, T_q, d_h]
          packed_codes: [B, T_k, d_h // 4] uint8 (single KV head)
          norms_fp16:   [B, T_k] fp16
        Returns:
          approx_dots:  [B, n_q, T_q, T_k] fp32
        """
        dev = q.device
        q_rot = rht_block64_forward(q.float(), self.signs.to(dev))
        c0 = (packed_codes & 0x3).long()
        c1 = ((packed_codes >> 2) & 0x3).long()
        c2 = ((packed_codes >> 4) & 0x3).long()
        c3 = ((packed_codes >> 6) & 0x3).long()
        codes = torch.stack((c0, c1, c2, c3), dim=-1).view(
            packed_codes.shape[0], packed_codes.shape[1], self.head_dim
        )
        k_hat_rot = self.centroids.to(dev)[codes] * (
            norms_fp16.float().unsqueeze(-1) / math.sqrt(float(self.head_dim))
        )
        return torch.einsum("bhqd,bkd->bhqk", q_rot, k_hat_rot)


@torch.no_grad()
def audit_rht_kv_attention(
    attn: "LocalMQAAttention",
    x: torch.Tensor,
    doc_ids: Optional[torch.Tensor] = None,
    w_loc: int = 64,
    k_fetch: int = 64,
    kv_rht_seed: int = 902026,
) -> Dict[str, float]:
    """Compare exact dense FP32 doc-masked MQA vs W_loc + top-K_fetch 2-bit RHT KV retrieval."""
    B, T, d = x.shape
    h = weighted_rmsnorm(x, attn.norm_w)
    q = weighted_rmsnorm(attn.wq(h).view(B, T, attn.n_q, attn.hd), attn.q_norm_w)
    k = weighted_rmsnorm(attn.wk(h).view(B, T, attn.n_kv, attn.hd), attn.k_norm_w)
    v = attn.wv(h).view(B, T, attn.n_kv, attn.hd)

    pos = torch.arange(T, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, attn.inv_freq.float())
    cos = torch.cos(freqs).view(1, T, 1, attn.hd // 2).type_as(q)
    sin = torch.sin(freqs).view(1, T, 1, attn.hd // 2).type_as(q)
    q = apply_rope(q, cos, sin).transpose(1, 2).float()  # [B, n_q, T, hd]
    k = apply_rope(k, cos, sin).transpose(1, 2).float()  # [B, 1, T, hd]
    v = v.transpose(1, 2).float()                        # [B, 1, T, hd]

    idx = torch.arange(T, device=x.device)
    causal = (idx.unsqueeze(1) - idx.unsqueeze(0)) >= 0
    if doc_ids is not None:
        same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)
        valid_mask = causal.unsqueeze(0) & same_doc  # [B, T, T]
    else:
        valid_mask = causal.unsqueeze(0).expand(B, T, T)

    exact_scores = torch.einsum("bhqd,bkd->bhqk", q, k[:, 0]) * attn.scale  # [B, n_q, T, T]
    exact_scores = exact_scores.masked_fill(~valid_mask.unsqueeze(1), float("-inf"))
    exact_probs = F.softmax(exact_scores, dim=-1)
    exact_out = torch.einsum("bhqk,bkd->bhqd", exact_probs, v[:, 0])

    # 2-bit RHT sketch scoring (shared KV head, pooled max across Q heads for unified fetch set)
    sketch = RHTKVSketch(head_dim=attn.hd, seed=kv_rht_seed, device=x.device)
    packed, norms = sketch.encode(k[:, 0])  # [B, T, hd//4], [B, T]
    approx_dots = sketch.score(q, packed, norms) * attn.scale  # [B, n_q, T, T]

    dist = idx.unsqueeze(1) - idx.unsqueeze(0)
    is_local = (dist >= 0) & (dist < w_loc)
    local_mask = is_local.unsqueeze(0) & valid_mask
    remote_mask = (~is_local).unsqueeze(0) & valid_mask  # strictly causal, same-doc, >= w_loc

    # Pool Q-head sketch scores via max (matches shared MQA KV fetch)
    remote_scores = approx_dots.amax(dim=1).masked_fill(~remote_mask, float("-inf"))
    k_eff = min(k_fetch, T)
    top_remote = remote_scores.topk(k_eff, dim=-1).indices  # [B, T, k_eff]
    fetch_mask = local_mask.clone()
    # Only include retrieved slots that are actually valid (prevents leaking masked positions)
    row_has_remote = remote_mask.any(dim=-1, keepdim=True)
    remote_sel = torch.zeros_like(fetch_mask)
    remote_sel.scatter_(2, top_remote, True)
    fetch_mask = fetch_mask | (remote_sel & remote_mask & row_has_remote)

    sparse_scores = exact_scores.masked_fill(~fetch_mask.unsqueeze(1), float("-inf"))
    sparse_probs = F.softmax(sparse_scores, dim=-1)
    sparse_out = torch.einsum("bhqk,bkd->bhqd", sparse_probs, v[:, 0])

    # Metrics
    out_cos = float(F.cosine_similarity(exact_out.reshape(-1, attn.hd), sparse_out.reshape(-1, attn.hd), dim=-1).mean().item())
    out_rel = float((exact_out - sparse_out).norm().item() / (exact_out.norm().item() + 1e-8))
    # Mass of true exact attention captured inside (W_loc U Top-K_fetch)
    attn_mass_captured = float((exact_probs * fetch_mask.unsqueeze(1).float()).sum(dim=-1).mean().item()) * 100.0
    # Top-1 remote needle recall (positions that actually have >=1 remote same-doc token)
    true_remote_sc = exact_scores.amax(dim=1).masked_fill(~remote_mask, float("-inf"))
    if remote_mask.any():
        has_r = remote_mask.any(dim=-1)
        true_top1 = true_remote_sc.argmax(dim=-1)
        hits = (top_remote == true_top1.unsqueeze(-1)).any(dim=-1)[has_r]
        remote_needle_recall = float(hits.float().mean().item()) * 100.0
    else:
        remote_needle_recall = 100.0

    # Pearson r on valid strictly-remote pairs
    vm = remote_mask.unsqueeze(1).expand_as(exact_scores)
    if vm.any():
        ev = exact_scores[vm]
        av = approx_dots[vm]
        ec = ev - ev.mean()
        ac = av - av.mean()
        pearson_r = float(((ec * ac).sum() / (ec.norm() * ac.norm() + 1e-12)).item())
    else:
        pearson_r = float("nan")

    # Verify zero cross-doc leak
    if doc_ids is not None:
        cross_doc = ~(doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1))
        assert not (fetch_mask & cross_doc).any(), "Cross-document KV leak detected!"

    return {
        "bytes_per_tok_layer": float(sketch.bytes_per_tok),
        "out_cos": out_cos,
        "out_rel_err": out_rel,
        "attn_mass_pct": attn_mass_captured,
        "remote_needle_recall_pct": remote_needle_recall,
        "pearson_r": pearson_r,
    }


class LocalMQAAttention(nn.Module):
    """Causal Multi-Query Attention with Pre-RMSNorm, QK-Norm, RoPE, and FP32 SDPA."""

    def __init__(self, cfg: DrishiV09Config, window: Optional[int] = None) -> None:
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

    def forward(self, x: torch.Tensor, doc_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, d = x.shape
        h = weighted_rmsnorm(x, self.norm_w)

        q = weighted_rmsnorm(self.wq(h).view(B, T, self.n_q, self.hd), self.q_norm_w)
        k = weighted_rmsnorm(self.wk(h).view(B, T, self.n_kv, self.hd), self.k_norm_w)
        v = self.wv(h).view(B, T, self.n_kv, self.hd)

        pos = torch.arange(T, device=x.device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.float())
        cos = torch.cos(freqs).view(1, T, 1, self.hd // 2).type_as(q)
        sin = torch.sin(freqs).view(1, T, 1, self.hd // 2).type_as(q)

        q = apply_rope(q, cos, sin).transpose(1, 2)
        k = apply_rope(k, cos, sin).transpose(1, 2)
        v = v.transpose(1, 2)

        allow = self._get_allow_mask(T, x.device)
        if doc_ids is not None:
            same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)
            mask = (allow.unsqueeze(0) & same_doc).unsqueeze(1)
        else:
            mask = allow.view(1, 1, T, T)

        # Always exact FP32 SDPA (avoids T4 FP16 overflow under GradScaler)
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
        return x + self.gamma_attn.type_as(x) * self.wo(out)


class _FastBucketBankFn(torch.autograd.Function):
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
            main_pos = order
            flat_slot = sb * mc + lp
            x_main = x_ord
            ov_info, ov_idx_t = [], None
        else:
            in_main = lp < mc
            main_pos = order[in_main]
            flat_slot = sb[in_main] * mc + lp[in_main]
            x_main = x_ord[in_main]
            ov_buckets = torch.nonzero(counts > mc, as_tuple=False).squeeze(-1).tolist()
            ov_info, ov_pos_list, ov_x_list, ov_pre_list, ov_sig_list, ov_act_list, ov_out_list = (
                [], [], [], [], [], [], [],
            )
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
        # Dynamic zero-sync GPU grad scaling (overflow-proof under GradScaler=131072 + hot buckets;
        # keeps scale=1.0 on non-finite grad_out so upstream inf/nan always propagates).
        go_f = grad_out.float()
        go_max = go_f.abs().max()
        go_finite = torch.isfinite(go_max)
        go_scale = torch.where(go_finite, (go_max * 0.5).clamp_min(1.0), go_max.new_tensor(1.0))
        go_c = (go_f / go_scale).to(cdt)

        dpo = torch.zeros((C * mc, d), device=go_c.device, dtype=cdt)
        dpo.index_copy_(0, flat_slot, go_c.index_select(0, main_pos))
        dpo3 = dpo.view(C, mc, d)

        d_act = torch.bmm(dpo3, VT.transpose(1, 2))
        d_VT = torch.bmm(act.transpose(1, 2), dpo3).float()
        d_pre = d_act * (sig * (1.0 + pre * (1.0 - sig)))
        d_px = torch.bmm(d_pre, U)
        d_U = torch.bmm(d_pre.transpose(1, 2), px3).float()

        dx = torch.empty((N, d), device=go_c.device, dtype=cdt)
        dx.index_copy_(0, main_pos, d_px.view(C * mc, d).index_select(0, flat_slot))

        if has_overflow:
            ov_pos_list, ov_x_list, ov_pre_list, ov_sig_list, ov_act_list = ctx.ov_tensors
            for (b, _s0, _e0), pos_b, xb, pre_b, sig_b, act_b in zip(
                ctx.ov_info, ov_pos_list, ov_x_list, ov_pre_list, ov_sig_list, ov_act_list
            ):
                go_b = go_c.index_select(0, pos_b)
                d_act_b = go_b.mm(VT[b].t())
                d_VT[b] = d_VT[b] + act_b.t().mm(go_b).float()
                d_pre_b = d_act_b * (sig_b * (1.0 + pre_b * (1.0 - sig_b)))
                dx_b = d_pre_b.mm(U[b])
                d_U[b] = d_U[b] + d_pre_b.t().mm(xb).float()
                dx.index_copy_(0, pos_b, dx_b)

        dx = dx.float() * go_scale
        d_U = d_U * go_scale
        d_VT = d_VT * go_scale
        d_blk = torch.cat([d_U, d_VT], dim=1)
        return dx.to(x_dt), None, d_blk.to(b_dt), None, None


class _FusedKCBmmFn(torch.autograd.Function):
    """Fused K-bank batched GEMM (1 argsort + 1 bmm pair per layer) with FP32-safe grad scaling.

    Zero-sync GPU go_scale keeps FP16 Tensor Core bmm(act^T, dpo) / bmm(dpre^T, px)
    well inside FP16 range even under GradScaler=131072 and hot buckets (mc>=2048),
    while propagating upstream inf/nan verbatim (never silently zeroed).
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        idxs: torch.Tensor,
        banks_kc: torch.Tensor,
        m: int,
    ) -> torch.Tensor:
        N, d = x.shape
        K, C = banks_kc.shape[0], banks_kc.shape[1]
        C_tot = K * C
        device = x.device
        use_fp16 = x.is_cuda and torch.is_autocast_enabled()
        cdt = torch.get_autocast_gpu_dtype() if use_fp16 else x.dtype

        k_off = (torch.arange(K, device=device, dtype=torch.int64) * C).unsqueeze(0)
        idx_flat = (idxs + k_off).reshape(-1)
        order = torch.argsort(idx_flat.to(torch.int32))
        sb = idx_flat.index_select(0, order)
        counts = torch.bincount(sb, minlength=C_tot)
        mc = int(counts.max().item())
        if mc == 0:
            ctx.empty = True
            return torch.zeros_like(x)
        ctx.empty = False

        starts = torch.cumsum(counts, dim=0) - counts
        lp = torch.arange(N * K, device=device) - starts.index_select(0, sb)
        flat_slot = sb * mc + lp
        tok_pos = order // K

        x_c = x.to(cdt)
        b_flat = banks_kc.view(C_tot, 2 * m, d).to(cdt)
        U = b_flat[:, :m, :]
        VT = b_flat[:, m:, :]

        px = torch.zeros((C_tot * mc, d), device=device, dtype=cdt)
        px.index_copy_(0, flat_slot, x_c.index_select(0, tok_pos))
        px3 = px.view(C_tot, mc, d)

        pre = torch.bmm(px3, U.transpose(1, 2))
        sig = torch.sigmoid(pre)
        act = pre * sig
        po = torch.bmm(act, VT).view(C_tot * mc, d).index_select(0, flat_slot)

        out = torch.zeros((N, d), device=device, dtype=cdt)
        out.index_add_(0, tok_pos, po)

        ctx.save_for_backward(px3, pre, U, VT, tok_pos, flat_slot)
        ctx.meta = (N, K, C, C_tot, mc, d, m, x.dtype, banks_kc.dtype, cdt)
        return out.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.empty:
            return torch.zeros_like(grad_out), None, None, None
        px3, pre, U, VT, tok_pos, flat_slot = ctx.saved_tensors
        N, K, C, C_tot, mc, d, m, x_dt, b_dt, cdt = ctx.meta
        device = grad_out.device
        sig = torch.sigmoid(pre)
        act = pre * sig

        # Dynamic zero-sync GPU grad scaling (identical safety rule to _TritonSparseBankFn).
        go_f = grad_out.float()
        go_max = go_f.abs().max()
        go_finite = torch.isfinite(go_max)
        # Keep scaled grads <= 2.0 so hot buckets (mc>=2048) cannot overflow FP16 Tensor Cores.
        go_scale = torch.where(go_finite, (go_max * 0.5).clamp_min(1.0), go_max.new_tensor(1.0))
        go_s = (go_f / go_scale).to(cdt)

        dpo = torch.zeros((C_tot * mc, d), device=device, dtype=cdt)
        dpo.index_copy_(0, flat_slot, go_s.index_select(0, tok_pos))
        dpo3 = dpo.view(C_tot, mc, d)

        d_act = torch.bmm(dpo3, VT.transpose(1, 2))
        d_VT = torch.bmm(act.transpose(1, 2), dpo3)
        d_pre = d_act * (sig * (1.0 + pre * (1.0 - sig)))
        d_px = torch.bmm(d_pre, U)
        d_U = torch.bmm(d_pre.transpose(1, 2), px3)

        dx_flat = d_px.view(C_tot * mc, d).index_select(0, flat_slot)
        dx = torch.zeros((N, d), device=device, dtype=torch.float32)
        dx.index_add_(0, tok_pos, dx_flat.float())
        dx = dx * go_scale

        d_U_f = d_U.float() * go_scale
        d_VT_f = d_VT.float() * go_scale
        d_blk = torch.cat([d_U_f, d_VT_f], dim=1).view(K, C, 2 * m, d)
        return dx.to(x_dt), None, d_blk.to(b_dt), None


def bucket_grouped_sparse_bank(
    s_tilde: torch.Tensor,
    idx_k: torch.Tensor,
    bank_blocks: torch.Tensor,
    m: int,
) -> torch.Tensor:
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
    """Nullspace-proof soft SimHash marginal balance + standardized cross-bit decorrelation."""
    N, _K, B = dots.shape
    z = torch.tanh((dots.float() - tau.detach().float().unsqueeze(0)) / float(t_soft))
    z_mean = z.mean(dim=0)
    bal_term = z_mean.pow(2).mean()
    if N <= 1 or B <= 1:
        return bal_term
    z_c = z - z_mean.unsqueeze(0)
    z_std = z_c.std(dim=0, unbiased=False, keepdim=True) + 1e-4
    z_n = (z_c / z_std).permute(1, 0, 2)  # [K, N, B]
    corr = torch.bmm(z_n.transpose(1, 2), z_n) / float(N)
    eye_b = torch.eye(B, device=dots.device, dtype=torch.float32).unsqueeze(0)
    off_corr = corr * (1.0 - eye_b)
    decorr_term = off_corr.pow(2).sum(dim=(-1, -2)).mean() / float(B * (B - 1))
    return bal_term + decorr_term


class DrishiV09(nn.Module):
    """Drishiシ v0.9 locked A1 architecture (d=384, L=12, K=8/2, Matryoshka tied head)."""

    def __init__(self, cfg: DrishiV09Config, seed: int = 12122026) -> None:
        super().__init__()
        self.cfg = cfg
        g = torch.Generator().manual_seed(seed)

        # Frozen orthogonalized Rademacher compasses [L, K_max, B, d] in {-1, +1}
        c_np = make_ortho_rademacher_compass(cfg.L, cfg.K_max, cfg.B, cfg.d, seed=seed)
        self.register_buffer("compass", torch.from_numpy(c_np))

        # Running EMA stats (FP32, non-trainable): mu is [L, d], tau is [L, K_max, B]
        self.register_buffer("mu", torch.zeros(cfg.L, cfg.d, dtype=torch.float32))
        self.register_buffer("tau", torch.zeros(cfg.L, cfg.K_max, cfg.B, dtype=torch.float32))

        # Fixed Rotary-Decay mixer angles (FP32)
        half = cfg.d // 2
        p = torch.arange(half, dtype=torch.float64)
        th = 10000.0 ** (-2.0 * p / float(cfg.d))
        self.register_buffer("mixer_cos", torch.cos(th).float(), persistent=False)
        self.register_buffer("mixer_sin", torch.sin(th).float(), persistent=False)
        self.register_buffer("bit_shifts", torch.arange(cfg.B, dtype=torch.int64), persistent=False)

        # Single tied embedding / Matryoshka LM head [V, d] (NO separate proj_lite / w_head_lite!)
        self.emb = nn.Parameter(torch.randn(cfg.vocab, cfg.d, generator=g) * (1.0 / math.sqrt(cfg.d)))

        # Rotary-Decay mixer + gating + anti-thrashing residual scales
        frac = torch.linspace(0.0, 1.0, half)
        wd_init = (-2.0 + 6.0 * frac).unsqueeze(0).repeat(cfg.L, 1)  # spans lam ~ 0.12..0.98
        self.w_decay = nn.Parameter(wd_init)
        self.w_gate = nn.Parameter(torch.zeros(cfg.L, cfg.d))
        self.b_gate = nn.Parameter(torch.ones(cfg.L, cfg.d))
        self.gamma = nn.Parameter(torch.full((cfg.L, cfg.d), 0.1))
        self.norm_final_w = nn.Parameter(torch.ones(cfg.d))

        # Sparse micro-blocks as L*K_max leaf parameters [2^B, 2*m, d]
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

        # Tier-gated MQA Attention layers (Cutie: [1,3,5,7,9,11], Lite: [1,5,9,11])
        self.cutie_attn_layers = cfg.cutie_attn_layers
        self.lite_attn_set = set(cfg.lite_attn_layers)
        self.layer_to_attn: Dict[int, int] = {l: i for i, l in enumerate(self.cutie_attn_layers)}
        self.attn_blocks = nn.ModuleList([
            LocalMQAAttention(cfg, window=cfg.window)
            for _ in range(len(self.cutie_attn_layers))
        ])

        self.step_count = 0

    def tier_spec(self, tier: str) -> Tuple[int, bool]:
        if tier == "cutie":
            return self.cfg.K_max, True
        if tier == "lite":
            return self.cfg.K_lite, False
        raise ValueError(f"Unknown tier={tier!r}; expected 'cutie' or 'lite'")

    def active_non_emb_params(self, tier: str = "cutie") -> int:
        cfg = self.cfg
        active_k, is_cutie = self.tier_spec(tier)
        n_attn = len(cfg.cutie_attn_layers) if is_cutie else len(cfg.lite_attn_layers)
        sparse = cfg.L * active_k * cfg.num_blocks * 0  # per-token loads 1 block per bank
        del sparse
        sparse_tok = cfg.L * active_k * (2 * cfg.m * cfg.d)
        attn_tok = n_attn * (
            cfg.d * cfg.d + 2 * cfg.d * cfg.kv_dim + cfg.d * cfg.d
            + cfg.d + 2 * cfg.head_dim + cfg.d
        )
        rot_tok = cfg.L * (cfg.d // 2 + 3 * cfg.d) + cfg.d
        return sparse_tok + attn_tok + rot_tok

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        tier: str = "cutie",
        collect_stats: bool = False,
        reset_on_eos: bool = True,
    ) -> Tuple[torch.Tensor, Optional[dict]]:
        cfg = self.cfg
        active_k, is_cutie = self.tier_spec(tier)
        B, T = input_ids.shape
        N = B * T
        device = input_ids.device

        x_curr = F.embedding(input_ids, self.emb)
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
        bit_bal_loss = x_curr.new_zeros((), dtype=torch.float32)

        for l in range(cfg.L):
            # Tier-gated MQA attention (Cutie: all 6 slots; Lite: [1,5,9,11] subset)
            if l in self.layer_to_attn and (is_cutie or l in self.lite_attn_set):
                x_curr = self.attn_blocks[self.layer_to_attn[l]](x_curr, doc_ids=doc_ids)

            # Stage A: FP32 Rotary-Decay mixer on ALL L=12 layers
            lam_l = torch.sigmoid(self.w_decay[l].float())
            s = complex_rotary_decay_scan(
                x_curr, lam_l, self.mixer_cos, self.mixer_sin, reset_before=reset_before
            )

            # Stage B: Centering + Weightless RMSNorm (FP32)
            s_tilde_f = weightless_rmsnorm(s - self.mu[l].float())
            s_tilde_flat_f = s_tilde_f.reshape(N, cfg.d)
            s_tilde_flat = s_tilde_flat_f.to(x_curr.dtype)

            # Stage C: SimHash routing in true FP32 (zero learned router weights)
            comp_k = self.compass[l, :active_k].float()
            with torch.amp.autocast("cuda", enabled=False):
                dots = torch.einsum("nd,kbd->nkb", s_tilde_flat_f, comp_k)
                if collect_stats and self.training:
                    bit_bal_loss = bit_bal_loss + compute_bit_balance_loss(dots, self.tau[l, :active_k])
                bits = (dots > self.tau[l, :active_k].float().unsqueeze(0)).long()
            idxs = (bits << self.bit_shifts.view(1, 1, cfg.B)).sum(dim=-1)

            if collect_stats:
                with torch.no_grad():
                    mu_means.append(s.reshape(N, cfg.d).mean(dim=0))
                    tau_dots.append(dots.detach())
                    lc = torch.zeros((active_k, cfg.num_blocks), device=device, dtype=torch.int64)
                    for k in range(active_k):
                        lc[k] = torch.bincount(idxs[:, k], minlength=cfg.num_blocks)
                    hit_counts.append(lc)

            l_base = l * cfg.K_max
            if _BANK_BACKEND == "fused_bmm" and active_k > 1:
                banks_kc = torch.stack([self.banks[l_base + k] for k in range(active_k)], dim=0)
                acc = _FusedKCBmmFn.apply(s_tilde_flat, idxs, banks_kc, cfg.m)
            else:
                acc = torch.zeros((N, cfg.d), device=device, dtype=s_tilde_flat.dtype)
                for k in range(active_k):
                    acc = acc + bucket_grouped_sparse_bank(
                        s_tilde_flat, idxs[:, k], self.banks[l_base + k], cfg.m
                    )

            g = torch.sigmoid(self.w_gate[l].type_as(acc) * s_tilde_flat + self.b_gate[l].type_as(acc))
            dx = F.silu(acc * inv_sqrt_k) * g

            # Stage D: Anti-Thrashing Residual Chaining
            x_curr = x_curr + self.gamma[l].type_as(x_curr) * weightless_rmsnorm(dx).view(B, T, cfg.d)

        x_norm = weighted_rmsnorm(x_curr, self.norm_final_w)

        stats = None
        if collect_stats:
            stats = {
                "mu_means": torch.stack(mu_means, dim=0),      # [L, d]
                "tau_dots": torch.stack(tau_dots, dim=0),      # [L, N, K_max, B]
                "hit_counts": torch.stack(hit_counts, dim=0),  # [L, active_k, num_blocks]
                "bit_bal_loss": bit_bal_loss / float(cfg.L),
            }
        return x_norm, stats

    def logits_full(self, x_norm: torch.Tensor) -> torch.Tensor:
        return F.linear(x_norm, self.emb.type_as(x_norm))

    def logits_prefix(self, x_norm: torch.Tensor, c: int) -> torch.Tensor:
        gamma_c = math.sqrt(float(self.cfg.d) / float(c))
        return F.linear(x_norm[..., :c], self.emb[:, :c].type_as(x_norm)) * gamma_c

    @torch.no_grad()
    def update_ema_stats(self, stats: dict, ema_rate: float) -> None:
        oma = 1.0 - ema_rate
        self.mu.mul_(oma).add_(stats["mu_means"].float(), alpha=ema_rate)
        if "tau_med" in stats:
            med = stats["tau_med"].float()
        else:
            med = torch.median(stats["tau_dots"].float(), dim=1).values
        self.tau.mul_(oma).add_(med, alpha=ema_rate)

    @torch.no_grad()
    def probe_routing(self, probe_ids: torch.Tensor, tier: str = "cutie") -> torch.Tensor:
        cfg = self.cfg
        active_k, is_cutie = self.tier_spec(tier)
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
            if l in self.layer_to_attn and (is_cutie or l in self.lite_attn_set):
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
        return torch.stack(all_idx, dim=0)


def chunked_ce_loss(
    x_norm: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 1024,
    ignore_index: int = -100,
) -> torch.Tensor:
    xf = x_norm.reshape(-1, x_norm.shape[-1])
    tf = targets.reshape(-1)
    N = xf.shape[0]
    if N <= chunk_size:
        return F.cross_entropy(F.linear(xf, weight.type_as(xf)).float(), tf, ignore_index=ignore_index)

    total_loss = xf.new_zeros((), dtype=torch.float32)
    total_cnt = (tf != ignore_index).sum().clamp_min(1).float()
    for s in range(0, N, chunk_size):
        e = min(s + chunk_size, N)
        logits = F.linear(xf[s:e], weight.type_as(xf)).float()
        total_loss = total_loss + F.cross_entropy(logits, tf[s:e], ignore_index=ignore_index, reduction="sum")
    return total_loss / total_cnt


def chunked_matryoshka_cutie_loss(
    xn_cutie: torch.Tensor,
    emb: torch.Tensor,
    targets: torch.Tensor,
    c_cutie: int = 128,
    c_lite: int = 64,
    lam_cutie: float = 0.08,
    lam_lite_on_cutie: float = 0.05,
    chunk_size: int = 1024,
    ignore_index: int = -100,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-sync, bounded-VRAM Cutie Matryoshka loss (full + c_cutie + c_lite prefixes).

    Returns: (total_obj, ce_full_det, ce_c_cutie_det, ce_c_lite_det).
    """
    xf = xn_cutie.reshape(-1, xn_cutie.shape[-1])
    tf = targets.reshape(-1)
    N, d = xf.shape
    g_c = math.sqrt(float(d) / float(c_cutie))
    g_l = math.sqrt(float(d) / float(c_lite))

    w_full = emb.type_as(xf)
    w_c = w_full[:, :c_cutie]
    w_l = w_full[:, :c_lite]

    valid_tot = (tf != ignore_index).sum().clamp_min(1).float()
    sum_full = xf.new_zeros((), dtype=torch.float32)
    sum_c = xf.new_zeros((), dtype=torch.float32)
    sum_l = xf.new_zeros((), dtype=torch.float32)

    for s in range(0, N, chunk_size):
        e = min(s + chunk_size, N)
        xb = xf[s:e]
        tb = tf[s:e]
        lf = F.linear(xb, w_full).float()
        sum_full = sum_full + F.cross_entropy(lf, tb, ignore_index=ignore_index, reduction="sum")
        if lam_cutie > 0.0:
            lc = F.linear(xb[:, :c_cutie], w_c).float() * g_c
            sum_c = sum_c + F.cross_entropy(lc, tb, ignore_index=ignore_index, reduction="sum")
        if lam_lite_on_cutie > 0.0:
            ll = F.linear(xb[:, :c_lite], w_l).float() * g_l
            sum_l = sum_l + F.cross_entropy(ll, tb, ignore_index=ignore_index, reduction="sum")

    ce_full = sum_full / valid_tot
    ce_c = sum_c / valid_tot
    ce_l = sum_l / valid_tot
    total = ce_full + lam_cutie * ce_c + lam_lite_on_cutie * ce_l
    return total, ce_full.detach(), ce_c.detach(), ce_l.detach()


def chunked_matryoshka_lite_loss(
    xn_lite: torch.Tensor,
    emb: torch.Tensor,
    xn_cutie_detached: torch.Tensor,
    targets: torch.Tensor,
    c_lite: int = 64,
    lam_lite: float = 0.10,
    kl_alpha: float = 0.50,
    temperature: float = 2.0,
    chunk_size: int = 1024,
    ignore_index: int = -100,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-sync, bounded-VRAM Lite loss: full CE + detached Cutie KL + c_lite prefix CE.

    Teacher logits always use detached xn_cutie and detached emb; student gradients flow
    into Lite's backbone AND the shared tied embedding (including nested prefix 0..c_lite).
    Returns: (total_obj, ce_full_det, ce_c_lite_det).
    """
    sx = xn_lite.reshape(-1, xn_lite.shape[-1])
    tx = xn_cutie_detached.reshape(-1, xn_cutie_detached.shape[-1])
    tf = targets.reshape(-1)
    N, d = sx.shape
    g_l = math.sqrt(float(d) / float(c_lite))

    w_full = emb.type_as(sx)
    w_l = w_full[:, :c_lite]
    w_teacher = emb.detach().type_as(tx)

    valid_tot = (tf != ignore_index).sum().clamp_min(1).float()
    ce_full_sum = sx.new_zeros((), dtype=torch.float32)
    ce_l_sum = sx.new_zeros((), dtype=torch.float32)
    kl_sum = sx.new_zeros((), dtype=torch.float32)
    inv_t = 1.0 / float(temperature)
    t_sq = float(temperature * temperature)

    for s in range(0, N, chunk_size):
        e = min(s + chunk_size, N)
        xb = sx[s:e]
        tb = tf[s:e]
        s_logits = F.linear(xb, w_full).float()
        ce_full_sum = ce_full_sum + F.cross_entropy(s_logits, tb, ignore_index=ignore_index, reduction="sum")

        if kl_alpha > 0.0:
            with torch.no_grad():
                t_logits = F.linear(tx[s:e], w_teacher).float()
                t_prob = F.softmax(t_logits * inv_t, dim=-1)
            s_logp = F.log_softmax(s_logits * inv_t, dim=-1)
            kl_tok = F.kl_div(s_logp, t_prob, reduction="none").sum(dim=-1) * t_sq
            kl_sum = kl_sum + (kl_tok * (tb != ignore_index).float()).sum()

        if lam_lite > 0.0:
            ll = F.linear(xb[:, :c_lite], w_l).float() * g_l
            ce_l_sum = ce_l_sum + F.cross_entropy(ll, tb, ignore_index=ignore_index, reduction="sum")

    ce_full = ce_full_sum / valid_tot
    ce_l = ce_l_sum / valid_tot
    kl = kl_sum / valid_tot
    total = ce_full + kl_alpha * kl + lam_lite * ce_l
    return total, ce_full.detach(), ce_l.detach()
