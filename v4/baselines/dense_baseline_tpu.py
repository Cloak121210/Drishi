#!/usr/bin/env python3
"""Pure JAX (+ optional Optax fallback) Iso-Data Dense Llama-style Transformer baseline on Kaggle TPU v5e-8.

Strict apples-to-apples design matching Drishiシ v0.8 Stage-1:
  - Same 750,004,891-token corpus (train_stage1.bin) & 5 per-domain held-out val rulers (val_*.bin)
  - Same deterministic window permutation (seed=12122026, seq_len=1024, global_batch=32 -> 8 cores x 4)
  - Same <eos> document-boundary causal masking (eos at t increments doc_id at t+1)
  - Same schedule: 22,888 steps, warmup=450, cosine LR 1.2e-3 -> 1.2e-4
  - Same AdamW: beta1=0.9, beta2=0.95, eps=1e-8, grad_clip=1.0, wd=0.05 on 2D+ matrices only (0.0 on RMSNorms)
  - Master weights & AdamW moments in FP32; matmuls in BF16; attention softmax & CE loss in FP32.
  - Emits exact stage1_metrics.jsonl schema every 1,000 steps (+ final step) for direct overlay plots.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import jax
import jax.numpy as jnp

try:
    import optax  # type: ignore
    _HAS_OPTAX = True
except Exception:
    optax = None
    _HAS_OPTAX = False


# ---------------------------------------------------------------------------
# Data & Deterministic Sampler (bit-identical window order to train_v4.py)
# ---------------------------------------------------------------------------

def build_epoch_perm(data_len: int, seq_len: int, seed: int, epoch: int) -> Tuple[int, np.ndarray]:
    rng = np.random.default_rng(int(seed) + 100003 * int(epoch))
    offset = int(rng.integers(0, seq_len)) if epoch > 0 else 0
    usable = data_len - 1 - offset
    n_win = usable // seq_len
    if n_win <= 0:
        raise ValueError(f"data_len={data_len} too small for seq_len={seq_len}")
    return offset, rng.permutation(n_win).astype(np.int64)


class ExactWindowSampler:
    """Matches train_v4.py DeterministicBatchSampler (unordered 32-window global batch per step)."""

    def __init__(self, data_len: int, seq_len: int, seed: int) -> None:
        self.data_len = int(data_len)
        self.seq_len = int(seq_len)
        self.seed = int(seed)
        self.epoch = 0
        self.pos = 0
        self.offset, self.perm = build_epoch_perm(self.data_len, self.seq_len, self.seed, 0)

    def next_starts(self, batch_size: int) -> np.ndarray:
        starts = np.empty(batch_size, dtype=np.int64)
        out_i = 0
        while out_i < batch_size:
            rem = int(self.perm.shape[0]) - self.pos
            if rem <= 0:
                self.epoch += 1
                self.offset, self.perm = build_epoch_perm(self.data_len, self.seq_len, self.seed, self.epoch)
                self.pos = 0
                rem = int(self.perm.shape[0])
            take = min(batch_size - out_i, rem)
            win_idx = self.perm[self.pos : self.pos + take]
            starts[out_i : out_i + take] = self.offset + win_idx * self.seq_len
            self.pos += take
            out_i += take
        return starts


def deterministic_eval_batches(
    data: np.memmap, batch_size: int, seq_len: int, max_batches: int
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Exact replica of train_v4.py _deterministic_eval_batches (NumPy arrays)."""
    max_win = (len(data) - 1) // seq_len
    n_batches = min(max_batches, max(1, max_win // batch_size))
    eff_bs = min(batch_size, max_win)
    stride = max(1, max_win // max(n_batches * eff_bs, 1))
    out: List[Tuple[np.ndarray, np.ndarray]] = []
    idx = 0
    for _ in range(n_batches):
        starts = []
        for _b in range(eff_bs):
            w_i = min(idx, max_win - 1)
            starts.append(w_i * seq_len)
            idx += stride
        x_np = np.stack([np.asarray(data[s : s + seq_len], dtype=np.int32) for s in starts])
        y_np = np.stack([np.asarray(data[s + 1 : s + 1 + seq_len], dtype=np.int32) for s in starts])
        out.append((x_np, y_np))
    return out


# ---------------------------------------------------------------------------
# Pure JAX Llama-style Dense Transformer (GQA + RoPE + RMSNorm + SwiGLU)
# ---------------------------------------------------------------------------

def init_params(
    key: jax.Array,
    vocab: int,
    L: int,
    d: int,
    n_h: int,
    n_kv: int,
    d_ff: int,
) -> Dict[str, Any]:
    hd = d // n_h
    kv = n_kv * hd
    keys = jax.random.split(key, 1 + L * 7)
    k_i = 0

    def next_k() -> jax.Array:
        nonlocal k_i
        k = keys[k_i]
        k_i += 1
        return k

    emb = jax.random.normal(next_k(), (vocab, d), dtype=jnp.float32) * (1.0 / math.sqrt(d))
    layers = []
    proj_std = 1.0 / math.sqrt(d)
    out_std = proj_std / math.sqrt(2.0 * L)
    ff_out_std = (1.0 / math.sqrt(d_ff)) / math.sqrt(2.0 * L)
    for _ in range(L):
        layers.append({
            "norm1": jnp.ones((d,), dtype=jnp.float32),
            "wq": jax.random.normal(next_k(), (d, d), dtype=jnp.float32) * proj_std,
            "wk": jax.random.normal(next_k(), (d, kv), dtype=jnp.float32) * proj_std,
            "wv": jax.random.normal(next_k(), (d, kv), dtype=jnp.float32) * proj_std,
            "wo": jax.random.normal(next_k(), (d, d), dtype=jnp.float32) * out_std,
            "norm2": jnp.ones((d,), dtype=jnp.float32),
            "w_gate": jax.random.normal(next_k(), (d, d_ff), dtype=jnp.float32) * proj_std,
            "w_up": jax.random.normal(next_k(), (d, d_ff), dtype=jnp.float32) * proj_std,
            "w_down": jax.random.normal(next_k(), (d_ff, d), dtype=jnp.float32) * ff_out_std,
        })
    return {
        "emb": emb,
        "layers": layers,
        "norm_final": jnp.ones((d,), dtype=jnp.float32),
    }


def count_params(params: Dict[str, Any]) -> Tuple[int, int, int]:
    leaves = jax.tree_util.tree_leaves(params)
    total = int(sum(int(x.size) for x in leaves))
    emb = int(params["emb"].size)
    return total, emb, total - emb


def rmsnorm(x: jax.Array, w: jax.Array, eps: float = 1e-6) -> jax.Array:
    xf = x.astype(jnp.float32)
    rms = jnp.sqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return ((xf / rms) * w.astype(jnp.float32)).astype(x.dtype)


def precompute_rope(seq_len: int, head_dim: int, theta: float = 10000.0) -> Tuple[jax.Array, jax.Array]:
    pos = jnp.arange(seq_len, dtype=jnp.float32)
    p = jnp.arange(head_dim // 2, dtype=jnp.float32)
    inv_freq = theta ** (-2.0 * p / float(head_dim))
    freqs = jnp.outer(pos, inv_freq)  # [T, hd/2]
    return jnp.cos(freqs), jnp.sin(freqs)


def apply_rope(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    # x: [B, T, H, hd], cos/sin: [T, hd/2]
    c = cos[None, :, None, :].astype(x.dtype)
    s = sin[None, :, None, :].astype(x.dtype)
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    return jnp.stack([y0, y1], axis=-1).reshape(x.shape)


def build_doc_causal_mask(input_ids: jax.Array, eos_id: int) -> jax.Array:
    """Boolean mask [B, 1, T, T] where True = attend.

    Matches Drishi v0.8: <eos> at t finishes the doc; token t+1 starts doc_id + 1.
    Diagonal i == j is always True so no row is ever fully masked.
    """
    B, T = input_ids.shape
    reset_before = jnp.zeros((B, T), dtype=jnp.int32)
    if T > 1:
        reset_before = reset_before.at[:, 1:].set((input_ids[:, :-1] == eos_id).astype(jnp.int32))
    doc_ids = jnp.cumsum(reset_before, axis=1)  # [B, T]
    idx = jnp.arange(T)
    causal = (idx[:, None] >= idx[None, :])[None, :, :]  # [1, T, T]
    same_doc = (doc_ids[:, :, None] == doc_ids[:, None, :])  # [B, T, T]
    return (causal & same_doc)[:, None, :, :]


def forward_logits(
    params: Dict[str, Any],
    input_ids: jax.Array,
    n_h: int,
    n_kv: int,
    eos_id: int,
    cos: jax.Array,
    sin: jax.Array,
) -> jax.Array:
    """Forward pass: BF16 matmuls, FP32 RMSNorm/RoPE/attention softmax, returns FP32 logits."""
    B, T = input_ids.shape
    d = params["emb"].shape[1]
    hd = d // n_h
    rep = n_h // n_kv
    scale = 1.0 / math.sqrt(float(hd))

    mask = build_doc_causal_mask(input_ids, eos_id)  # [B, 1, T, T] bool
    x = jnp.take(params["emb"].astype(jnp.bfloat16), input_ids, axis=0)  # [B, T, d] bf16

    for lyr in params["layers"]:
        # Pre-RMSNorm + GQA Self-Attention
        h = rmsnorm(x, lyr["norm1"]).astype(jnp.bfloat16)
        q = (h @ lyr["wq"].astype(jnp.bfloat16)).reshape(B, T, n_h, hd)
        k = (h @ lyr["wk"].astype(jnp.bfloat16)).reshape(B, T, n_kv, hd)
        v = (h @ lyr["wv"].astype(jnp.bfloat16)).reshape(B, T, n_kv, hd)

        q = apply_rope(q.astype(jnp.float32), cos[:T], sin[:T])
        k = apply_rope(k.astype(jnp.float32), cos[:T], sin[:T])
        v = v.astype(jnp.float32)

        if rep > 1:
            k = jnp.repeat(k, rep, axis=2)  # [B, T, n_h, hd]
            v = jnp.repeat(v, rep, axis=2)

        q_t = jnp.transpose(q, (0, 2, 1, 3))  # [B, n_h, T, hd]
        k_t = jnp.transpose(k, (0, 2, 1, 3))
        v_t = jnp.transpose(v, (0, 2, 1, 3))

        # FP32 attention softmax with exact doc-boundary causal mask
        scores = jnp.einsum("bhtd,bhsd->bhts", q_t, k_t) * scale
        scores = jnp.where(mask, scores, jnp.float32(-1e9))
        probs = jax.nn.softmax(scores, axis=-1)
        attn_out = jnp.einsum("bhts,bhsd->bhtd", probs, v_t)
        attn_out = jnp.transpose(attn_out, (0, 2, 1, 3)).reshape(B, T, d).astype(jnp.bfloat16)
        x = x + (attn_out @ lyr["wo"].astype(jnp.bfloat16))

        # Pre-RMSNorm + SwiGLU MLP
        h2 = rmsnorm(x, lyr["norm2"]).astype(jnp.bfloat16)
        gate = h2 @ lyr["w_gate"].astype(jnp.bfloat16)
        up = h2 @ lyr["w_up"].astype(jnp.bfloat16)
        ff = jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16) * up
        x = x + (ff @ lyr["w_down"].astype(jnp.bfloat16))

    x_norm = rmsnorm(x, params["norm_final"]).astype(jnp.bfloat16)
    logits = (x_norm @ params["emb"].astype(jnp.bfloat16).T).astype(jnp.float32)
    return logits


def ce_loss_fp32(
    params: Dict[str, Any],
    x: jax.Array,
    y: jax.Array,
    n_h: int,
    n_kv: int,
    eos_id: int,
    cos: jax.Array,
    sin: jax.Array,
) -> jax.Array:
    logits = forward_logits(params, x, n_h, n_kv, eos_id, cos, sin)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    nll = -jnp.take_along_axis(log_probs, y[..., None], axis=-1).squeeze(-1)
    return jnp.mean(nll)


# ---------------------------------------------------------------------------
# Schedule & Pure-JAX AdamW Fallback (FP32 master weights & moments)
# ---------------------------------------------------------------------------

def get_lr(step: int, total_steps: int, warmup: int, peak_lr: float, min_lr_ratio: float) -> float:
    if step <= warmup:
        return peak_lr * (step / max(warmup, 1))
    prog = min(1.0, (step - warmup) / max(total_steps - warmup, 1))
    cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def make_wd_mask(params: Dict[str, Any]) -> Any:
    """True for 2D+ matrices (emb, wq/wk/wv/wo, w_gate/w_up/w_down), False for 1D RMSNorms."""
    return jax.tree_util.tree_map(lambda p: p.ndim >= 2, params)


def init_adamw_state(params: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "m": jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, dtype=jnp.float32), params),
        "v": jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, dtype=jnp.float32), params),
        "t": jnp.array(0, dtype=jnp.int32),
    }


def adamw_update(
    params: Dict[str, Any],
    grads: Dict[str, Any],
    opt_state: Dict[str, Any],
    wd_mask: Any,
    lr: jax.Array,
    wd: float,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1e-8,
    grad_clip: float = 1.0,
) -> Tuple[Dict[str, Any], Dict[str, Any], jax.Array]:
    g_sq = sum(jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree_util.tree_leaves(grads))
    gnorm = jnp.sqrt(g_sq)
    clip_coef = jnp.minimum(1.0, grad_clip / (gnorm + 1e-6))
    grads_c = jax.tree_util.tree_map(lambda g: g.astype(jnp.float32) * clip_coef, grads)

    t = opt_state["t"] + 1
    m = jax.tree_util.tree_map(lambda mi, gi: beta1 * mi + (1.0 - beta1) * gi, opt_state["m"], grads_c)
    v = jax.tree_util.tree_map(lambda vi, gi: beta2 * vi + (1.0 - beta2) * (gi * gi), opt_state["v"], grads_c)
    bc1 = 1.0 - (beta1 ** t.astype(jnp.float32))
    bc2 = 1.0 - (beta2 ** t.astype(jnp.float32))

    def upd(p: jax.Array, mi: jax.Array, vi: jax.Array, do_wd: bool) -> jax.Array:
        p_f = p.astype(jnp.float32)
        if do_wd:
            p_f = p_f * (1.0 - lr * wd)
        m_hat = mi / bc1
        v_hat = vi / bc2
        return p_f - lr * m_hat / (jnp.sqrt(v_hat) + eps)

    new_params = jax.tree_util.tree_map(upd, params, m, v, wd_mask)
    return new_params, {"m": m, "v": v, "t": t}, gnorm


# ---------------------------------------------------------------------------
# Pre-flight <eos> doc-boundary causal mask self-test
# ---------------------------------------------------------------------------

def self_test_doc_mask(eos_id: int) -> None:
    # Two docs inside one sequence: [tok0, tok1, <eos>, tok3, tok4]
    ids = jnp.array([[10, 11, eos_id, 13, 14]], dtype=jnp.int32)
    mask = np.asarray(build_doc_causal_mask(ids, eos_id))[0, 0]  # [5, 5]
    # Diagonal always True
    assert bool(np.all(np.diag(mask))), "Mask has a False diagonal entry (all-masked row risk)!"
    # Token 2 (<eos>) belongs to doc 0 -> can attend 0, 1, 2
    assert list(mask[2]) == [True, True, True, False, False], f"Bad <eos> row: {mask[2]}"
    # Token 3 starts doc 1 -> MUST NOT attend 0, 1, or <eos> (2)
    assert list(mask[3]) == [False, False, False, True, False], f"Cross-doc leak at tok 3: {mask[3]}"
    assert list(mask[4]) == [False, False, False, True, True], f"Cross-doc leak at tok 4: {mask[4]}"
    print("[SelfTest] <eos> document-boundary causal mask PASSED (zero leak, diag=True)", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Iso-Data Dense Llama-style TPU v5e-8 Baseline (JAX)")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--work-dir", default="/kaggle/working")
    p.add_argument("--run-name", default="dense_6m")
    p.add_argument("--metrics-jsonl", default=None)
    p.add_argument("--L", type=int, default=6)
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-kv-heads", type=int, default=1)
    p.add_argument("--d-ff", type=int, default=256)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--global-batch", type=int, default=32)
    p.add_argument("--steps", type=int, default=22888)
    p.add_argument("--stop-at", type=int, default=0, help="0 = run full --steps")
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--min-lr-ratio", type=float, default=0.10)
    p.add_argument("--warmup-steps", type=int, default=450)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--eval-micro-batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=12122026)
    p.add_argument("--expect-devices", type=int, default=8)
    p.add_argument("--no-optax", action="store_true")
    p.add_argument("--run-probes", action="store_true", help="Print 4 qualitative completions at end")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    os.makedirs(args.work_dir, exist_ok=True)
    metrics_path = args.metrics_jsonl or os.path.join(args.work_dir, f"{args.run_name}_metrics.jsonl")

    devices = jax.devices()
    n_dev = len(devices)
    print(f"[TPU] run={args.run_name} | jax={jax.__version__} | optax={_HAS_OPTAX and not args.no_optax} | n_dev={n_dev} | devices={[d.device_kind for d in devices]}", flush=True)
    if args.expect_devices > 0 and n_dev != args.expect_devices:
        raise RuntimeError(f"Expected {args.expect_devices} TPU devices, got {n_dev}")
    assert args.global_batch % n_dev == 0, f"global_batch={args.global_batch} not divisible by n_dev={n_dev}"
    per_dev_bs = args.global_batch // n_dev

    data_dir = Path(args.data_dir)
    man = json.loads((data_dir / "DATASET_MANIFEST.json").read_text(encoding="utf-8"))
    vocab = int(man["vocab_size"])
    eos_id = int(man.get("special_tokens", {}).get("<eos>", 1))
    print(
        f"[Data] train_tokens={man['train_tokens']:,} | val_tokens={man['val_tokens']:,} | "
        f"vocab={vocab} | eos_id={eos_id} | tokhash={man['tok_sha256_prefix']}",
        flush=True,
    )

    self_test_doc_mask(eos_id)

    train_data = np.memmap(str(data_dir / "train_stage1.bin"), dtype="<u2", mode="r")
    val_domains: Dict[str, Dict[str, Any]] = {}
    for dom, info in man["domains"].items():
        vp = data_dir / info["val_file"]
        mm = np.memmap(str(vp), dtype="<u2", mode="r")
        val_domains[dom] = {
            "batches": deterministic_eval_batches(mm, args.eval_micro_batch, args.seq_len, args.eval_batches),
            "bytes_per_tok": float(info["val_bytes_per_tok"]),
            "weight": float(info["weight"]),
        }

    # Init FP32 master weights
    key = jax.random.PRNGKey(args.seed)
    params = init_params(key, vocab, args.L, args.d, args.n_heads, args.n_kv_heads, args.d_ff)
    tot_p, emb_p, non_emb_p = count_params(params)
    print(
        f"[Model] {args.run_name} | L={args.L} d={args.d} h={args.n_heads}/{args.n_kv_heads} d_ff={args.d_ff} | "
        f"TOTAL={tot_p:,} ({tot_p/1e6:.2f}M) | emb={emb_p:,} ({emb_p/1e6:.2f}M) | non_emb={non_emb_p:,} ({non_emb_p/1e6:.2f}M)",
        flush=True,
    )

    cos, sin = precompute_rope(args.seq_len, args.d // args.n_heads)
    wd_mask = make_wd_mask(params)
    use_optax = _HAS_OPTAX and (not args.no_optax)

    if use_optax:
        sched = optax.warmup_cosine_decay_schedule(
            init_value=0.0,
            peak_value=args.lr,
            warmup_steps=args.warmup_steps,
            decay_steps=args.steps,
            end_value=args.lr * args.min_lr_ratio,
        )
        tx = optax.chain(
            optax.clip_by_global_norm(args.grad_clip),
            optax.adamw(
                learning_rate=sched,
                b1=args.beta1,
                b2=args.beta2,
                eps=1e-8,
                weight_decay=args.wd,
                mask=wd_mask,
            ),
        )
        opt_state = tx.init(params)
    else:
        tx = None
        opt_state = init_adamw_state(params)

    # Replicate across 8 TPU cores
    rep_params = jax.device_put_replicated(params, devices)
    rep_opt = jax.device_put_replicated(opt_state, devices)
    rep_cos = jax.device_put_replicated(cos, devices)
    rep_sin = jax.device_put_replicated(sin, devices)

    loss_grad_fn = jax.value_and_grad(ce_loss_fp32)

    @functools.partial(jax.pmap, axis_name="dp")
    def train_step(p, os_st, x, y, c, s, lr_arr):
        loss, grads = loss_grad_fn(p, x, y, args.n_heads, args.n_kv_heads, eos_id, c, s)
        loss = jax.lax.pmean(loss, axis_name="dp")
        grads = jax.lax.pmean(grads, axis_name="dp")
        if use_optax:
            g_sq = sum(jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree_util.tree_leaves(grads))
            gnorm = jnp.sqrt(g_sq)
            updates, new_os = tx.update(grads, os_st, p)
            new_p = optax.apply_updates(p, updates)
            return new_p, new_os, loss, gnorm
        new_p, new_os, gnorm = adamw_update(
            p, grads, os_st, wd_mask, lr_arr,
            wd=args.wd, beta1=args.beta1, beta2=args.beta2, eps=1e-8, grad_clip=args.grad_clip,
        )
        return new_p, new_os, loss, gnorm

    @functools.partial(jax.pmap, axis_name="dp")
    def eval_step(p, x, y, c, s):
        return jax.lax.pmean(ce_loss_fp32(p, x, y, args.n_heads, args.n_kv_heads, eos_id, c, s), axis_name="dp")

    def run_eval() -> Tuple[float, Dict[str, float]]:
        ln2 = math.log(2.0)
        dom_bpb: Dict[str, float] = {}
        agg_nll = 0.0
        agg_bpt = 0.0
        w_sum = 0.0
        for dom, info in val_domains.items():
            nll_s = 0.0
            n_b = 0
            for xb, yb in info["batches"]:
                # Shard [eval_micro_batch, T] across n_dev if divisible, else pad to n_dev
                bs = xb.shape[0]
                if bs % n_dev == 0:
                    xs = xb.reshape(n_dev, bs // n_dev, args.seq_len)
                    ys = yb.reshape(n_dev, bs // n_dev, args.seq_len)
                else:
                    pad = n_dev - (bs % n_dev)
                    xs = np.concatenate([xb, xb[:pad]], axis=0).reshape(n_dev, -1, args.seq_len)
                    ys = np.concatenate([yb, yb[:pad]], axis=0).reshape(n_dev, -1, args.seq_len)
                lv = float(eval_step(rep_params, xs, ys, rep_cos, rep_sin)[0])
                nll_s += lv
                n_b += 1
            mean_nll = nll_s / max(n_b, 1)
            bpt = info["bytes_per_tok"]
            wt = info["weight"]
            dom_bpb[dom] = mean_nll / (ln2 * bpt)
            agg_nll += wt * mean_nll
            agg_bpt += wt * bpt
            w_sum += wt
        agg_nll /= max(w_sum, 1e-12)
        agg_bpt /= max(w_sum, 1e-12)
        agg_bpb = agg_nll / (ln2 * agg_bpt)
        return agg_bpb, dom_bpb

    sampler = ExactWindowSampler(len(train_data), args.seq_len, args.seed)
    end_step = args.steps if args.stop_at <= 0 else min(args.stop_at, args.steps)
    toks_per_step = args.global_batch * args.seq_len

    acc_loss = 0.0
    acc_gnorm = 0.0
    acc_steps = 0
    acc_toks = 0
    best_bpb = float("inf")
    t_log = time.perf_counter()

    # Fresh metrics file per run
    if os.path.exists(metrics_path):
        os.remove(metrics_path)

    print(f"[Train] Starting {args.run_name}: steps 1..{end_step}/{args.steps} | global_batch={args.global_batch} ({per_dev_bs}/core) | toks/step={toks_per_step:,}", flush=True)
    for step in range(1, end_step + 1):
        starts = sampler.next_starts(args.global_batch)
        sl = args.seq_len
        x_np = np.stack([np.asarray(train_data[s : s + sl], dtype=np.int32) for s in starts]).reshape(n_dev, per_dev_bs, sl)
        y_np = np.stack([np.asarray(train_data[s + 1 : s + 1 + sl], dtype=np.int32) for s in starts]).reshape(n_dev, per_dev_bs, sl)
        lr_val = get_lr(step, args.steps, args.warmup_steps, args.lr, args.min_lr_ratio)
        lr_rep = np.full((n_dev,), lr_val, dtype=np.float32)

        rep_params, rep_opt, loss_v, gn_v = train_step(rep_params, rep_opt, x_np, y_np, rep_cos, rep_sin, lr_rep)
        lv = float(loss_v[0])
        gv = float(gn_v[0])
        if not math.isfinite(lv):
            raise RuntimeError(f"Non-finite loss ({lv}) at step {step}")
        acc_loss += lv
        acc_gnorm += gv
        acc_steps += 1
        acc_toks += toks_per_step

        if step == 1 or step % args.log_every == 0 or step == end_step:
            dt = max(time.perf_counter() - t_log, 1e-6)
            tps = acc_toks / dt
            print(
                f"step {step:5d}/{args.steps} (ep={sampler.epoch} pos={sampler.pos}) | lr={lr_val:.2e} | "
                f"loss={acc_loss/acc_steps:.4f} | gnorm={acc_gnorm/acc_steps:.2f} | {tps:,.0f} tok/s",
                flush=True,
            )
            last_tps = tps
            acc_loss = 0.0
            acc_gnorm = 0.0
            acc_steps = 0
            acc_toks = 0
            t_log = time.perf_counter()

        if step % args.eval_every == 0 or step == end_step:
            agg_bpb, dom_bpb = run_eval()
            if agg_bpb < best_bpb:
                best_bpb = agg_bpb
            dmsg = " | ".join(f"{d}={b:.3f}" for d, b in dom_bpb.items())
            print(f"  [Val step {step}] agg: bpb={agg_bpb:.4f} (best={best_bpb:.4f}) | {dmsg}", flush=True)
            rec = {
                "step": int(step),
                "tokens_seen": int(step * toks_per_step),
                "epoch": int(sampler.epoch),
                "cursor_pos": int(sampler.pos),
                "lr": float(lr_val),
                "tok_s": round(float(last_tps), 1),
                "cutie_bpb": round(float(agg_bpb), 5),  # schema-compatible key for overlay plot
                "domain_bpb": {d: round(float(b), 5) for d, b in dom_bpb.items()},
            }
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

    print(f"[Done] {args.run_name} finished {end_step} steps in {(time.perf_counter()-t0)/60.0:.2f} min | best_agg_bpb={best_bpb:.4f}", flush=True)

    # Optional 4 qualitative completion probes (exact same prompts as Drishiシ v0.8)
    if args.run_probes:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(data_dir / "tokenizer_v08.json"))
        host_p = jax.tree_util.tree_map(lambda a: np.asarray(a[0]), rep_params)
        p_dev = jax.device_put(host_p, devices[0])

        @jax.jit
        def probe_logits(p, x_pad, c, s):
            return forward_logits(p, x_pad, args.n_heads, args.n_kv_heads, eos_id, c, s)

        def sample_tok(lg_np: np.ndarray, seen: List[int], temp: float, top_p: float, rep: float, rng: np.random.Generator) -> int:
            lg = lg_np.astype(np.float64).copy()
            if rep > 1.0 and seen:
                for tid in set(seen[-64:]):
                    lg[tid] = lg[tid] / rep if lg[tid] > 0 else lg[tid] * rep
            if temp <= 0.0:
                return int(np.argmax(lg))
            lg = lg / temp
            lg -= lg.max()
            pr = np.exp(lg)
            pr /= pr.sum()
            ord_i = np.argsort(-pr)
            sp = pr[ord_i]
            cdf = np.cumsum(sp)
            keep = cdf <= top_p
            keep[0] = True
            sp = sp * keep
            sp /= sp.sum()
            return int(rng.choice(ord_i, p=sp))

        probes = [
            ("Prose", "Photosynthesis is the process by which", 0.7),
            ("Wiki", "Albert Einstein was a German-born theoretical physicist who", 0.7),
            ("Python", "def fibonacci(n):\n    if n <= 1:\n        return n\n    return", 0.2),
            ("Math", "If a train travels 60 miles per hour for 2 hours, the total distance is", 0.0),
        ]
        print(f"\n=== QUALITATIVE PROBES ({args.run_name}, step {end_step}) ===", flush=True)
        for tag, pr, temp in probes:
            ids = tok.encode(pr).ids
            gen = list(ids)
            rng = np.random.default_rng(42)
            for _ in range(48):
                cur_len = len(gen)
                if cur_len >= 128:
                    break
                x_pad = np.zeros((1, 128), dtype=np.int32)
                x_pad[0, :cur_len] = np.asarray(gen, dtype=np.int32)
                lg_full = np.asarray(probe_logits(p_dev, x_pad, cos[:128], sin[:128]))
                nxt = sample_tok(lg_full[0, cur_len - 1], gen, temp, 0.9, 1.15, rng)
                if nxt == eos_id:
                    break
                gen.append(nxt)
            print(f"\n[{tag} | temp={temp}] PROMPT: {pr!r}\n  GEN: {tok.decode(gen[len(ids):])!r}", flush=True)


if __name__ == "__main__":
    main()
