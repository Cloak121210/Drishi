#!/usr/bin/env python3
"""Drishiシ v0.9 (GCLM-Compass) 2x T4 DDP Trainer — locked SPEC_v0.9.md (`A1`, 310.37M).

Built cleanly on v0.8's proven 0-skip infrastructure (22,888/22,888 steps, 0 skips):
  - FP16 AMP (T4 SM75) + GradScaler (init=16384, max_cap=32768).
  - Exact FP32 SDPA (enable_gqa=True), Rotary-Decay scan, RMSNorm, SimHash routing,
    EMA mu/tau balancing, and chunked CE/KL/Matryoshka losses.
  - Two tiers (Cutie K=8, 6L attn [1,3,5,7,9,11] | Lite K=2, 4L attn [1,5,9,11])
    sharing one tied d=384 Matryoshka embedding (c_lite=64 subset c_cutie=128 subset 384).
  - Deadlock-proof coalesced grad all-reduce over deterministic full parameter list,
    synced gnorm_finite, per-rank CUDA RNG save/restore, best_train_cutie persistence,
    Rank-0 eval/save error broadcasts, synced circuit breakers, wall-clock guard.
  - Multi-domain held-out val BPB + optional Prefix-Split Head Recall & 2-bit RHT KV audits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import queue
import random
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist

from model_v09 import (
    DrishiV09,
    DrishiV09Config,
    audit_matryoshka_head_recall,
    audit_rht_kv_attention,
    chunked_ce_loss,
    chunked_matryoshka_cutie_loss,
    chunked_matryoshka_lite_loss,
    has_triton,
    pack_matryoshka_head,
    set_fast_kernels,
)

REQUIRED_RESUME_KEYS = {
    "cfg",
    "model",
    "optimizer",
    "scaler",
    "step",
    "best_val_bpb",
    "rng",
    "cursor",
    "bad_evals",
    "stats_frozen",
    "freeze_step",
    "is_warm_start",
    "train_args",
}
REQUIRED_RNG_KEYS = {"python", "numpy", "torch", "cuda"}


def _tok_sha256_hex(
    data_dir: str,
    meta: Optional[Dict[str, Any]] = None,
    explicit_tok: Optional[str] = None,
) -> Optional[str]:
    candidates: List[str] = []
    if explicit_tok:
        candidates.append(explicit_tok)
    if meta and meta.get("tokenizer_file"):
        candidates.append(os.path.join(data_dir, str(meta["tokenizer_file"])))
    candidates.extend([
        os.path.join(data_dir, "tokenizer_v08.json"),
        os.path.join(data_dir, "tokenizer.json"),
    ])
    for tp in candidates:
        if tp and os.path.exists(tp):
            with open(tp, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()[:16]
    return None


def compute_weighted_bpb(
    domain_nlls: Dict[str, float],
    domain_bpts: Dict[str, float],
    domain_weights: Dict[str, float],
) -> Tuple[Dict[str, float], float, float]:
    w_sum = sum(float(domain_weights[d]) for d in domain_nlls)
    if w_sum <= 0.0:
        raise ValueError("Domain weights must sum > 0")
    dom_bpb: Dict[str, float] = {}
    agg_nll = 0.0
    agg_bpt = 0.0
    ln2 = math.log(2.0)
    for d, nll in domain_nlls.items():
        bpt = float(domain_bpts[d])
        w = float(domain_weights[d]) / w_sum
        dom_bpb[d] = float(nll) / (ln2 * bpt)
        agg_nll += w * float(nll)
        agg_bpt += w * bpt
    agg_bpb = agg_nll / (ln2 * agg_bpt)
    return dom_bpb, agg_nll, agg_bpb


def truncate_metrics_jsonl(path: str, max_step: int) -> int:
    if not os.path.exists(path):
        return 0
    kept: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if int(rec.get("step", -1)) <= int(max_step):
                kept.append(json.dumps(rec))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for k in kept:
            f.write(k + "\n")
    os.replace(tmp, path)
    return len(kept)


def append_metrics_jsonl(path: str, record: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()


def load_dataset_bundle(
    data_dir: str,
    train_bin_arg: Optional[str] = None,
    val_bin_arg: Optional[str] = None,
    val_manifest_arg: Optional[str] = None,
    val_dir_arg: Optional[str] = None,
    tokenizer_arg: Optional[str] = None,
) -> Dict[str, Any]:
    man_path = val_manifest_arg
    if man_path is None:
        cand_man = os.path.join(data_dir, "DATASET_MANIFEST.json")
        if os.path.exists(cand_man):
            man_path = cand_man

    if man_path and os.path.exists(man_path):
        with open(man_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        man_dir = os.path.dirname(os.path.abspath(man_path))
        train_path = train_bin_arg or os.path.join(data_dir, meta.get("train_file", "train_stage1.bin"))
        val_root = val_dir_arg or (
            man_dir if os.path.exists(os.path.join(man_dir, meta.get("val_file", "val_stage1.bin"))) else data_dir
        )
        val_path = val_bin_arg or os.path.join(val_root, meta.get("val_file", "val_stage1.bin"))
        val_domains: Dict[str, Dict[str, Any]] = {}
        for dom, info in (meta.get("domains") or {}).items():
            vf = info.get("val_file")
            if not vf:
                continue
            vp = os.path.join(val_root, vf)
            if os.path.exists(vp):
                val_domains[dom] = {
                    "path": vp,
                    "bytes_per_tok": float(info["val_bytes_per_tok"]),
                    "weight": float(info.get("weight", 1.0)),
                }
        val_bpt = float(meta.get("val_weighted_bytes_per_tok", meta.get("val_bytes_per_tok", 4.0)))
        tok_sha = _tok_sha256_hex(data_dir, meta=meta, explicit_tok=tokenizer_arg)
        if tok_sha is None and meta.get("tok_sha256_prefix"):
            tok_sha = str(meta["tok_sha256_prefix"])
        sp = meta.get("special_tokens") or {}
        return {
            "meta": meta,
            "vocab_size": int(meta.get("vocab_size", 16384)),
            "eos_id": int(sp.get("<eos>", sp.get("eos", 1))),
            "pad_id": int(sp.get("<pad>", sp.get("pad", 0))),
            "train_path": train_path,
            "val_path": val_path,
            "val_bpt": val_bpt,
            "val_domains": val_domains,
            "tok_sha": tok_sha,
            "manifest_path": man_path,
        }

    with open(os.path.join(data_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    return {
        "meta": meta,
        "vocab_size": int(meta["vocab_size"]),
        "eos_id": int(meta["special_tokens"].get("<eos>", 1)),
        "pad_id": int(meta["special_tokens"].get("<pad>", 0)),
        "train_path": train_bin_arg or os.path.join(data_dir, "train.bin"),
        "val_path": val_bin_arg or os.path.join(data_dir, "val.bin"),
        "val_bpt": float(meta["val"]["bytes_per_tok"]),
        "val_domains": {},
        "tok_sha": _tok_sha256_hex(data_dir, meta=meta, explicit_tok=tokenizer_arg),
        "manifest_path": None,
    }


class DeterministicBatchSampler:
    """Zero-overlap shuffled-window epoch cursor with disjoint multi-rank sharding."""

    def __init__(
        self,
        data_len: int,
        seq_len: int,
        seed: int,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        if data_len <= seq_len + 1:
            raise ValueError(f"data_len={data_len} too small for seq_len={seq_len}")
        if not (0 <= rank < world_size):
            raise ValueError(f"Invalid rank={rank} for world_size={world_size}")
        self.data_len = int(data_len)
        self.seq_len = int(seq_len)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.epoch = 0
        self.pos = 0
        self._offset = 0
        self._perm = np.empty(0, dtype=np.int64)
        self._n_windows_global = 0
        self._build_epoch(0)

    def _build_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        rng = np.random.default_rng(self.seed + 100003 * self.epoch)
        self._offset = int(rng.integers(0, self.seq_len)) if self.epoch > 0 else 0
        usable = self.data_len - 1 - self._offset
        n_win = usable // self.seq_len
        if n_win <= 0:
            raise ValueError("No valid training windows after epoch offset")
        perm_global = rng.permutation(n_win).astype(np.int64)
        self._n_windows_global = int(perm_global.shape[0])
        if self.world_size > 1:
            usable_g = (self._n_windows_global // self.world_size) * self.world_size
            self._perm = perm_global[self.rank : usable_g : self.world_size]
        else:
            self._perm = perm_global
        self.pos = 0

    def next_starts(self, batch_size: int) -> np.ndarray:
        starts = np.empty(batch_size, dtype=np.int64)
        out_i = 0
        while out_i < batch_size:
            rem = int(self._perm.shape[0]) - self.pos
            if rem <= 0:
                self._build_epoch(self.epoch + 1)
                rem = int(self._perm.shape[0])
            take = min(batch_size - out_i, rem)
            win_idx = self._perm[self.pos : self.pos + take]
            starts[out_i : out_i + take] = self._offset + win_idx * self.seq_len
            self.pos += take
            out_i += take
        return starts

    def next_batch(
        self,
        data: np.memmap,
        batch_size: int,
        device: torch.device,
        pin_memory: bool = False,
        loss_mask: Optional[np.memmap] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        starts = self.next_starts(batch_size)
        sl = self.seq_len
        x_np = np.stack([np.asarray(data[s : s + sl], dtype=np.int64) for s in starts])
        y_np = np.stack([np.asarray(data[s + 1 : s + 1 + sl], dtype=np.int64) for s in starts])
        if loss_mask is not None:
            m_np = np.stack([np.asarray(loss_mask[s + 1 : s + 1 + sl], dtype=np.uint8) for s in starts])
            y_np[m_np == 0] = -100
        xt = torch.from_numpy(x_np)
        yt = torch.from_numpy(y_np)
        if pin_memory and device.type == "cuda":
            xt = xt.pin_memory()
            yt = yt.pin_memory()
        return xt.to(device, non_blocking=True), yt.to(device, non_blocking=True)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "data_len": self.data_len,
            "seq_len": self.seq_len,
            "seed": self.seed,
            "rank": self.rank,
            "world_size": self.world_size,
            "epoch": self.epoch,
            "pos": self.pos,
            "offset": self._offset,
            "n_windows": int(self._perm.shape[0]),
        }

    def load_state_dict(self, st: Dict[str, Any]) -> None:
        required = {"data_len", "seq_len", "seed", "epoch", "pos", "offset", "n_windows"}
        missing = required - set(st.keys())
        if missing:
            raise ValueError(f"Incomplete cursor state; missing keys: {sorted(missing)}")
        if (
            int(st["data_len"]) != self.data_len
            or int(st["seq_len"]) != self.seq_len
            or int(st["seed"]) != self.seed
        ):
            raise ValueError(
                f"Cursor mismatch: ckpt=(len={st['data_len']}, seq={st['seq_len']}, seed={st['seed']}) "
                f"!= current=(len={self.data_len}, seq={self.seq_len}, seed={self.seed})"
            )
        if int(st.get("world_size", 1)) != self.world_size:
            raise ValueError(
                f"Cursor world_size mismatch: ckpt={st.get('world_size', 1)} != current={self.world_size}"
            )
        self._build_epoch(int(st["epoch"]))
        if int(st["offset"]) != self._offset or int(st["n_windows"]) != int(self._perm.shape[0]):
            raise ValueError("Cursor epoch rebuild mismatch")
        pos = int(st["pos"])
        if not (0 <= pos <= int(self._perm.shape[0])):
            raise ValueError(f"Cursor pos={pos} out of bounds [0, {self._perm.shape[0]}]")
        self.pos = pos


class PrefetchedBatchQueue:
    """Background pinned-memory prefetcher mirroring DeterministicBatchSampler exactly."""

    def __init__(
        self,
        sampler: DeterministicBatchSampler,
        data: np.memmap,
        batch_size: int,
        device: torch.device,
        depth: int = 2,
        loss_mask: Optional[np.memmap] = None,
    ) -> None:
        self.sampler = sampler
        self.data = data
        self.loss_mask = loss_mask
        self.batch_size = int(batch_size)
        self.device = device
        self.pin = device.type == "cuda"
        self._worker_sampler = DeterministicBatchSampler(
            sampler.data_len, sampler.seq_len, sampler.seed, sampler.rank, sampler.world_size
        )
        self._worker_sampler.load_state_dict(sampler.state_dict())
        self._q: "queue.Queue[Optional[Tuple[torch.Tensor, torch.Tensor]]]" = queue.Queue(maxsize=max(depth, 1))
        self._stop = threading.Event()
        self._err: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            sl = self._worker_sampler.seq_len
            while not self._stop.is_set():
                starts = self._worker_sampler.next_starts(self.batch_size)
                x_np = np.stack([np.asarray(self.data[s : s + sl], dtype=np.int64) for s in starts])
                y_np = np.stack([np.asarray(self.data[s + 1 : s + 1 + sl], dtype=np.int64) for s in starts])
                if self.loss_mask is not None:
                    m_np = np.stack([np.asarray(self.loss_mask[s + 1 : s + 1 + sl], dtype=np.uint8) for s in starts])
                    y_np[m_np == 0] = -100
                xt = torch.from_numpy(x_np)
                yt = torch.from_numpy(y_np)
                if self.pin:
                    xt = xt.pin_memory()
                    yt = yt.pin_memory()
                while not self._stop.is_set():
                    try:
                        self._q.put((xt, yt), timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except BaseException as e:
            self._err = e
            try:
                self._q.put(None, timeout=0.2)
            except queue.Full:
                pass

    def next(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._err is not None:
            raise self._err
        item = self._q.get()
        if item is None:
            if self._err is not None:
                raise self._err
            raise RuntimeError("Prefetch queue terminated unexpectedly")
        self.sampler.next_starts(self.batch_size)
        xt, yt = item
        return xt.to(self.device, non_blocking=True), yt.to(self.device, non_blocking=True)

    def close(self) -> None:
        self._stop.set()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


def _all_reduce_avg(t: torch.Tensor) -> None:
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return
    if dist.get_backend() == "nccl":
        dist.all_reduce(t, op=dist.ReduceOp.AVG)
    else:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        t.div_(float(dist.get_world_size()))


def coalesced_all_reduce_grads(
    params: List[torch.nn.Parameter],
    bucket_bytes: int = 32 * 1024 * 1024,
) -> None:
    """Deadlock-proof coalesced AVG all-reduce (zero-fills any rare None grad)."""
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return
    bucket: List[torch.Tensor] = []
    bucket_params: List[torch.nn.Parameter] = []
    cur_bytes = 0

    def flush() -> None:
        nonlocal cur_bytes
        if not bucket:
            return
        flat = torch.cat([g.reshape(-1) for g in bucket], dim=0)
        _all_reduce_avg(flat)
        off = 0
        for p, g in zip(bucket_params, bucket):
            n = g.numel()
            if p.grad is None:
                p.grad = flat[off : off + n].view_as(p).clone()
            else:
                p.grad.copy_(flat[off : off + n].view_as(p))
            off += n
        bucket.clear()
        bucket_params.clear()
        cur_bytes = 0

    for p in params:
        if not p.requires_grad:
            continue
        g = p.grad if p.grad is not None else torch.zeros_like(p.data)
        g_bytes = g.numel() * g.element_size()
        if bucket and cur_bytes + g_bytes > bucket_bytes:
            flush()
        bucket.append(g)
        bucket_params.append(p)
        cur_bytes += g_bytes
    flush()


def all_active_params(model: DrishiV09) -> List[torch.nn.Parameter]:
    """Deterministic full parameter list (Cutie touches every param on every step)."""
    params: List[torch.nn.Parameter] = [
        model.emb,
        model.w_decay,
        model.w_gate,
        model.b_gate,
        model.gamma,
        model.norm_final_w,
    ]
    for ab in model.attn_blocks:
        params.extend([
            ab.norm_w, ab.q_norm_w, ab.k_norm_w, ab.gamma_attn,
            ab.wq.weight, ab.wk.weight, ab.wv.weight, ab.wo.weight,
        ])
    for bk in model.banks:
        params.append(bk)
    return params


def _parse_layer_mask(spec: str) -> int:
    s = spec.strip()
    if s.startswith("0x") or s.startswith("0X"):
        return int(s, 16)
    if s.startswith("mask:"):
        return int(s[5:].strip())
    if not s:
        return 0
    mask = 0
    for tok in s.split(","):
        tok = tok.strip()
        if tok:
            mask |= 1 << int(tok)
    return mask


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Drishiシ v0.9 (A1 310.37M, locked SPEC_v0.9.md)")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--save-dir", default=None)
    p.add_argument("--work-dir", default=None)
    p.add_argument("--train-bin", default=None)
    p.add_argument("--train-mask-bin", default=None, help="Optional uint8 loss mask (1=compute loss, 0=ignore_index=-100) for SFT")
    p.add_argument("--val-bin", default=None)
    p.add_argument("--val-mask-bin", default=None, help="Optional uint8 loss mask for SFT val")
    p.add_argument("--val-manifest", default=None)
    p.add_argument("--val-dir", default=None)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--metrics-jsonl", default=None)
    p.add_argument("--resume", default=None, help="Exact mid-run resume path (or 'auto')")
    p.add_argument("--warm-start", default=None, help="Weights-only new-stage start")
    p.add_argument("--stop-at", type=int, default=0, help="Clean stop step (< --steps) for chunking")

    # Locked v0.9 A1 architecture
    p.add_argument("--vocab", type=int, default=0)
    p.add_argument("--d", type=int, default=384)
    p.add_argument("--L", type=int, default=12)
    p.add_argument("--B", type=int, default=7)
    p.add_argument("--K-max", type=int, default=8)
    p.add_argument("--K-lite", type=int, default=2)
    p.add_argument("--m", type=int, default=32)
    p.add_argument("--n-q", type=int, default=6)
    p.add_argument("--n-kv", type=int, default=1)
    p.add_argument("--window", type=int, default=1024)
    p.add_argument("--cutie-attn-layers", default="1,3,5,7,9,11")
    p.add_argument("--lite-attn-layers", default="1,5,9,11")
    p.add_argument("--c-lite", type=int, default=64)
    p.add_argument("--c-cutie", type=int, default=128)
    p.add_argument("--M-lite", type=int, default=256)
    p.add_argument("--M-cutie", type=int, default=512)
    p.add_argument("--lam-cutie", type=float, default=0.08)
    p.add_argument("--lam-lite-on-cutie", type=float, default=0.05)
    p.add_argument("--lam-lite", type=float, default=0.10)
    p.add_argument("--head-rht-seed", type=int, default=901026)
    p.add_argument("--kv-rht-seed", type=int, default=902026)
    p.add_argument("--w-loc", type=int, default=64)
    p.add_argument("--k-fetch", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.0)

    # Locked v0.9 training recipe (750M tokens, 22,888 steps, global_batch=32)
    p.add_argument("--steps", type=int, default=22888)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--min-lr-ratio", type=float, default=0.10)
    p.add_argument("--warmup-steps", type=int, default=450)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--sparse-wd", type=float, default=0.02)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--loss-chunk", type=int, default=1024)

    # Cutie + Lite schedule & KL
    p.add_argument("--tier-weight", type=float, default=0.40)
    p.add_argument("--tier-schedule", choices=["full", "fast-pretrain"], default="fast-pretrain")
    p.add_argument("--tier2-prob", type=float, default=0.25)
    p.add_argument("--fast-pretrain-frac", type=float, default=0.80)
    p.add_argument("--kl-alpha", type=float, default=0.50)
    p.add_argument("--kl-temp", type=float, default=2.0)

    # Fast kernels (FP32 SDPA always enforced)
    p.add_argument("--triton-scan", dest="triton_scan", action="store_true", default=True)
    p.add_argument("--no-triton-scan", dest="triton_scan", action="store_false")
    p.add_argument("--bank-backend", choices=["legacy", "bmm_dyn", "triton", "fused_bmm"], default="triton")
    p.add_argument("--no-prefetch", action="store_true")
    p.add_argument("--ddp-bucket-mb", type=int, default=32)

    # Proven 0-skip stability & routing balance
    p.add_argument("--stats-ema", type=float, default=0.02)
    p.add_argument("--stats-freeze-frac", type=float, default=0.80)
    p.add_argument("--bit-balance-weight", type=float, default=0.05)
    p.add_argument("--scaler-init-scale", type=float, default=16384.0)
    p.add_argument("--scaler-max-scale", type=float, default=32768.0)
    p.add_argument("--max-runtime-minutes", type=float, default=660.0)
    p.add_argument("--early-stop-patience", type=int, default=0)

    # Eval, audits & checkpoints
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--audit-on-eval", action="store_true", help="Run Matryoshka head + 2-bit RHT KV audits on eval")
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--seed", type=int, default=12122026)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--device", default="auto")
    return p.parse_args()


def sample_eval_batch(
    data: np.memmap,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
    loss_mask: Optional[np.memmap] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_start = len(data) - seq_len - 1
    starts = rng.integers(0, max_start + 1, size=batch_size)
    x_np = np.stack([np.asarray(data[s : s + seq_len], dtype=np.int64) for s in starts])
    y_np = np.stack([np.asarray(data[s + 1 : s + 1 + seq_len], dtype=np.int64) for s in starts])
    if loss_mask is not None:
        m_np = np.stack([np.asarray(loss_mask[s + 1 : s + 1 + seq_len], dtype=np.uint8) for s in starts])
        y_np[m_np == 0] = -100
    return torch.from_numpy(x_np).to(device, non_blocking=True), torch.from_numpy(y_np).to(device, non_blocking=True)


def get_lr(step: int, total_steps: int, warmup: int, peak_lr: float, min_lr_ratio: float) -> float:
    if step <= warmup:
        return peak_lr * (step / max(warmup, 1))
    prog = min(1.0, (step - warmup) / max(total_steps - warmup, 1))
    cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def _train_args_snapshot(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "steps": int(args.steps),
        "seq_len": int(args.seq_len),
        "micro_batch": int(args.micro_batch),
        "grad_accum": int(args.grad_accum),
        "lr": float(args.lr),
        "min_lr_ratio": float(args.min_lr_ratio),
        "warmup_steps": int(args.warmup_steps),
        "stats_ema": float(args.stats_ema),
        "stats_freeze_frac": float(args.stats_freeze_frac),
        "seed": int(args.seed),
        "tier_mode": "cutie-lite",
        "arch": "v09-A1",
    }


def _validate_cfg_match(ckpt_cfg: Dict[str, Any], cur_cfg: DrishiV09Config, label: str) -> None:
    cur = cur_cfg.to_dict()
    keys = (
        "vocab", "d", "L", "B", "K_max", "K_lite", "m", "n_q", "n_kv",
        "cutie_attn_mask", "lite_attn_mask", "c_lite", "c_cutie", "eos_id", "pad_id",
    )
    mismatches = [(k, ckpt_cfg.get(k), cur.get(k)) for k in keys if ckpt_cfg.get(k) != cur.get(k)]
    if mismatches:
        raise ValueError(f"{label} config mismatch: {mismatches}")


def save_checkpoint(
    path: str,
    model: DrishiV09,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    step: int,
    best_val_bpb: float,
    bad_evals: int,
    stats_frozen: bool,
    freeze_step: int,
    is_warm_start: bool,
    prev_probe: torch.Tensor,
    cursor_state: Dict[str, Any],
    rng_state: dict,
    train_args: Dict[str, Any],
    tok_sha: Optional[str],
    best_train_cutie: float = float("inf"),
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save({
        "schema_version": 3,
        "arch": "drishi-v0.9-A1",
        "cfg": model.cfg.to_dict(),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "step": int(step),
        "best_val_bpb": float(best_val_bpb),
        "best_train_cutie": float(best_train_cutie),
        "bad_evals": int(bad_evals),
        "stats_frozen": bool(stats_frozen),
        "freeze_step": int(freeze_step),
        "is_warm_start": bool(is_warm_start),
        "prev_probe": prev_probe.detach().cpu(),
        "cursor": cursor_state,
        "rng": rng_state,
        "train_args": train_args,
        "tokenizer_sha256_prefix": tok_sha,
    }, tmp)
    os.replace(tmp, path)


def save_weights_only(
    path: str,
    model: DrishiV09,
    step: int,
    best_val_bpb: float,
    tok_sha: Optional[str],
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save({
        "schema_version": 3,
        "arch": "drishi-v0.9-A1",
        "cfg": model.cfg.to_dict(),
        "model": model.state_dict(),
        "step": int(step),
        "best_val_bpb": float(best_val_bpb),
        "tokenizer_sha256_prefix": tok_sha,
    }, tmp)
    os.replace(tmp, path)


def _deterministic_eval_batches(
    data: np.memmap, batch_size: int, seq_len: int, max_batches: int, device: torch.device
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    max_win = (len(data) - 1) // seq_len
    if max_win <= 0:
        raise ValueError(f"Eval bin too small (len={len(data)}) for seq_len={seq_len}")
    eff_bs = min(batch_size, max_win)
    n_batches = min(max_batches, max(1, max_win // eff_bs))
    stride = max(1, max_win // max(n_batches * eff_bs, 1))
    out: List[Tuple[torch.Tensor, torch.Tensor]] = []
    idx = 0
    for _ in range(n_batches):
        starts = []
        for _b in range(eff_bs):
            starts.append(min(idx, max_win - 1) * seq_len)
            idx += stride
        x_np = np.stack([np.asarray(data[s : s + seq_len], dtype=np.int64) for s in starts])
        y_np = np.stack([np.asarray(data[s + 1 : s + 1 + seq_len], dtype=np.int64) for s in starts])
        out.append((torch.from_numpy(x_np).to(device, non_blocking=True), torch.from_numpy(y_np).to(device, non_blocking=True)))
    return out


@torch.no_grad()
def run_on_demand_audits(
    model: DrishiV09,
    val_data: np.memmap,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, Any]:
    """Quick Prefix-Split Head Recall & 2-bit RHT KV Needle audits on fixed val slice."""
    cfg = model.cfg
    sl = min(cfg.window, len(val_data) - 1)
    x = torch.from_numpy(np.asarray(val_data[:sl], dtype=np.int64)).unsqueeze(0).to(device)
    y = torch.from_numpy(np.asarray(val_data[1 : sl + 1], dtype=np.int64)).unsqueeze(0).to(device)

    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        xn_c, _ = model.forward_hidden(x, tier="cutie", collect_stats=False, reset_on_eos=True)
        xn_l, _ = model.forward_hidden(x, tier="lite", collect_stats=False, reset_on_eos=True)

    packed = pack_matryoshka_head(model.emb, c_cutie=cfg.c_cutie, head_rht_seed=cfg.head_rht_seed)
    head_c = audit_matryoshka_head_recall(xn_c, model.emb, y, packed, cfg.c_cutie, cfg.M_cutie)
    head_l = audit_matryoshka_head_recall(xn_l, model.emb, y, packed, cfg.c_lite, cfg.M_lite)

    # 2-bit RHT KV audit on first and last MQA layers (at input embedding scale as clean probe)
    reset_before = torch.zeros((1, sl), device=device, dtype=torch.bool)
    if sl > 1:
        reset_before[:, 1:] = x[:, :-1] == cfg.eos_id
    doc_ids = torch.cumsum(reset_before.long(), dim=1)
    emb_x = torch.nn.functional.embedding(x, model.emb).float()
    kv_audits: Dict[str, Dict[str, float]] = {}
    if len(model.attn_blocks) > 0:
        slots = [0] if len(model.attn_blocks) == 1 else [0, len(model.attn_blocks) - 1]
        for slot in slots:
            l_idx = model.cutie_attn_layers[slot]
            kv_audits[f"L{l_idx}"] = audit_rht_kv_attention(
                model.attn_blocks[slot], emb_x, doc_ids=doc_ids,
                w_loc=cfg.w_loc, k_fetch=cfg.k_fetch, kv_rht_seed=cfg.kv_rht_seed,
            )
    return {"head_cutie": head_c, "head_lite": head_l, "kv": kv_audits}


@torch.no_grad()
def evaluate(
    model: DrishiV09,
    val_data: np.memmap,
    bytes_per_tok: float,
    args: argparse.Namespace,
    device: torch.device,
    use_amp: bool,
    val_domains: Optional[Dict[str, Dict[str, Any]]] = None,
    val_mask: Optional[np.memmap] = None,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    model.eval()
    tiers = [("lite", model.cfg.K_lite), ("cutie", model.cfg.K_max)]
    results: Dict[str, Dict[str, float]] = {}
    domain_bpb_by_tier: Dict[str, Dict[str, float]] = {}

    if val_domains:
        dom_batches: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
        dom_bpts: Dict[str, float] = {}
        dom_weights: Dict[str, float] = {}
        for dom, info in val_domains.items():
            mm = np.memmap(info["path"], dtype="<u2", mode="r")
            dom_batches[dom] = _deterministic_eval_batches(mm, args.micro_batch, args.seq_len, args.eval_batches, device)
            dom_bpts[dom] = float(info["bytes_per_tok"])
            dom_weights[dom] = float(info["weight"])

        for name, ak in tiers:
            dom_nlls: Dict[str, float] = {}
            for dom, batches in dom_batches.items():
                nll_sum = 0.0
                for x, y in batches:
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        xn, _ = model.forward_hidden(x, tier=name, collect_stats=False, reset_on_eos=True)
                        loss = chunked_ce_loss(xn, model.emb, y, chunk_size=args.loss_chunk)
                    nll_sum += float(loss.item())
                dom_nlls[dom] = nll_sum / len(batches)
            dom_bpbs, agg_nll, agg_bpb = compute_weighted_bpb(dom_nlls, dom_bpts, dom_weights)
            results[name] = {"nll": agg_nll, "bpb": agg_bpb, "k": ak}
            domain_bpb_by_tier[name] = dom_bpbs
    else:
        rng = np.random.default_rng(9991)
        batches = [sample_eval_batch(val_data, args.micro_batch, args.seq_len, rng, device, loss_mask=val_mask) for _ in range(args.eval_batches)]
        for name, ak in tiers:
            nll_sum = 0.0
            for x, y in batches:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    xn, _ = model.forward_hidden(x, tier=name, collect_stats=False, reset_on_eos=True)
                    loss = chunked_ce_loss(xn, model.emb, y, chunk_size=args.loss_chunk)
                nll_sum += float(loss.item())
            avg_nll = nll_sum / len(batches)
            results[name] = {"nll": avg_nll, "bpb": avg_nll / (math.log(2.0) * bytes_per_tok), "k": ak}

    model.train()
    return results, domain_bpb_by_tier


def build_optimizer(model: DrishiV09, args: argparse.Namespace, device: torch.device) -> torch.optim.AdamW:
    decay_2d, decay_sparse, no_decay = [], [], []
    no_decay_names = {"w_decay", "b_gate", "gamma"}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("banks."):
            decay_sparse.append(p)
        elif name in no_decay_names or p.ndim < 2 or "bias" in name or "norm" in name or "gamma" in name:
            no_decay.append(p)
        else:
            decay_2d.append(p)
    groups = [
        {"params": decay_2d, "weight_decay": args.wd},
        {"params": decay_sparse, "weight_decay": args.sparse_wd},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    use_fused = device.type == "cuda"
    return torch.optim.AdamW(groups, lr=args.lr, betas=(args.beta1, args.beta2), eps=1e-8, fused=use_fused)


def _setup_distributed(device_arg: str) -> Tuple[bool, int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        use_cuda = (device_arg != "cpu") and torch.cuda.is_available()
        backend = "nccl" if use_cuda else "gloo"
        if use_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        if not dist.is_initialized():
            dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
        return True, rank, local_rank, world_size, device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device_arg == "auto" else torch.device(device_arg)
    return False, 0, 0, 1, device


def _broadcast_model_state(model: DrishiV09, src: int = 0) -> None:
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return
    with torch.no_grad():
        for p in model.parameters():
            dist.broadcast(p.data, src=src)
        for b in model.buffers():
            dist.broadcast(b.data, src=src)


def _broadcast_bool(val: bool, device: torch.device) -> bool:
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return val
    t = torch.tensor([1 if val else 0], dtype=torch.int64, device=device if dist.get_backend() == "nccl" else "cpu")
    dist.broadcast(t, src=0)
    return int(t.item()) != 0


def main() -> None:
    args = parse_args()
    if args.save_dir is None:
        if args.work_dir is not None:
            args.save_dir = args.work_dir
        else:
            raise SystemExit("Either --save-dir or --work-dir is required")
    elif args.work_dir is not None and os.path.abspath(args.save_dir) != os.path.abspath(args.work_dir):
        raise SystemExit(f"Conflicting --save-dir ({args.save_dir}) and --work-dir ({args.work_dir})")

    is_ddp, rank, local_rank, world_size, device = _setup_distributed(args.device)
    is_rank0 = rank == 0
    if is_rank0:
        os.makedirs(args.save_dir, exist_ok=True)
    if is_ddp:
        dist.barrier()

    use_amp = (device.type == "cuda") and (not args.no_amp)
    set_fast_kernels(triton_scan=args.triton_scan, bank_backend=args.bank_backend)

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    random.seed(args.seed + rank)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed + rank)
        torch.backends.cuda.matmul.allow_tf32 = True

    bundle = load_dataset_bundle(
        args.data_dir,
        train_bin_arg=args.train_bin,
        val_bin_arg=args.val_bin,
        val_manifest_arg=args.val_manifest,
        val_dir_arg=args.val_dir,
        tokenizer_arg=args.tokenizer,
    )
    vocab = int(bundle["vocab_size"]) if args.vocab == 0 else args.vocab
    val_bpt = float(bundle["val_bpt"])
    tok_sha = bundle["tok_sha"]
    val_domains: Dict[str, Dict[str, Any]] = bundle["val_domains"]

    metrics_jsonl_path = args.metrics_jsonl
    if metrics_jsonl_path is None and val_domains:
        metrics_jsonl_path = os.path.join(args.save_dir, "stage1_metrics.jsonl")

    train_data = np.memmap(bundle["train_path"], dtype="<u2", mode="r")
    val_data = np.memmap(bundle["val_path"], dtype="<u2", mode="r")
    train_mask = np.memmap(args.train_mask_bin, dtype=np.uint8, mode="r") if args.train_mask_bin else None
    val_mask = np.memmap(args.val_mask_bin, dtype=np.uint8, mode="r") if args.val_mask_bin else None
    if train_mask is not None and len(train_mask) != len(train_data):
        raise ValueError(f"train_mask len ({len(train_mask)}) != train_data len ({len(train_data)})")
    if val_mask is not None and len(val_mask) != len(val_data):
        raise ValueError(f"val_mask len ({len(val_mask)}) != val_data len ({len(val_data)})")

    cfg = DrishiV09Config(
        vocab=vocab,
        d=args.d,
        L=args.L,
        B=args.B,
        K_max=args.K_max,
        K_lite=args.K_lite,
        m=args.m,
        n_q=args.n_q,
        n_kv=args.n_kv,
        window=args.window,
        cutie_attn_mask=_parse_layer_mask(args.cutie_attn_layers),
        lite_attn_mask=_parse_layer_mask(args.lite_attn_layers),
        c_lite=args.c_lite,
        c_cutie=args.c_cutie,
        M_lite=args.M_lite,
        M_cutie=args.M_cutie,
        lam_cutie=args.lam_cutie,
        lam_lite_on_cutie=args.lam_lite_on_cutie,
        lam_lite=args.lam_lite,
        head_rht_seed=args.head_rht_seed,
        w_loc=args.w_loc,
        k_fetch=args.k_fetch,
        kv_rht_seed=args.kv_rht_seed,
        eos_id=int(bundle["eos_id"]),
        pad_id=int(bundle["pad_id"]),
        dropout=args.dropout,
    )

    if is_rank0:
        print(
            f"[Train] Drishiシ v0.9 (A1) | Device={device} (world={world_size}, ddp={is_ddp}) | AMP={use_amp} | "
            f"kernels=(triton_scan={args.triton_scan and has_triton()}, bank={args.bank_backend}, sdpa=fp32) | "
            f"d={cfg.d} L={cfg.L} K={cfg.K_max}/{cfg.K_lite} attn_c={cfg.cutie_attn_layers} attn_l={cfg.lite_attn_layers} | "
            f"prefix=(c_l={cfg.c_lite}, c_c={cfg.c_cutie}, M_l={cfg.M_lite}, M_c={cfg.M_cutie}) | "
            f"train={len(train_data):,} toks | val={len(val_data):,} toks | tok={tok_sha}"
        )

    resume_path: Optional[str] = None
    if args.resume is not None:
        if args.resume == "auto":
            cand = os.path.join(args.save_dir, "latest_resume.pt")
            if os.path.exists(cand):
                resume_path = cand
        else:
            if not os.path.exists(args.resume):
                raise FileNotFoundError(f"Explicit --resume checkpoint not found: {args.resume}")
            resume_path = args.resume

    if resume_path is not None and args.warm_start is not None:
        raise ValueError(f"Ambiguous startup: both --resume ({resume_path}) and --warm-start ({args.warm_start}) set.")
    if args.warm_start is not None and not os.path.exists(args.warm_start):
        raise FileNotFoundError(f"Explicit --warm-start checkpoint not found: {args.warm_start}")

    model = DrishiV09(cfg, seed=args.seed).to(device)
    if is_rank0:
        n_params = sum(p.numel() for p in model.parameters())
        print(
            f"[Train] Total params: {n_params:,} ({n_params/1e6:.2f}M) | "
            f"Active non-emb: Cutie={model.active_non_emb_params('cutie')/1e6:.2f}M | "
            f"Lite={model.active_non_emb_params('lite')/1e6:.2f}M"
        )

    optimizer = build_optimizer(model, args, device)
    scaler = torch.amp.GradScaler("cuda", init_scale=args.scaler_init_scale, enabled=use_amp)
    sampler = DeterministicBatchSampler(len(train_data), args.seq_len, args.seed, rank=rank, world_size=world_size)
    rng = np.random.default_rng(args.seed + 1337)

    probe_ids = torch.from_numpy(np.asarray(val_data[:64], dtype=np.int64)).to(device)
    prev_probe = model.probe_routing(probe_ids, "cutie") if is_rank0 else torch.empty(0, dtype=torch.int64)

    start_step = 0
    best_val_bpb = float("inf")
    best_train_cutie = float("inf")
    bad_evals = 0
    freeze_step = int(args.steps * args.stats_freeze_frac)
    stats_frozen = freeze_step <= 0
    is_warm_start = False
    cur_train_args = _train_args_snapshot(args)

    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        missing = REQUIRED_RESUME_KEYS - set(ckpt.keys())
        if missing:
            raise ValueError(f"Incomplete --resume checkpoint {resume_path}; missing: {sorted(missing)}")
        missing_rng = REQUIRED_RNG_KEYS - set(ckpt["rng"].keys())
        if missing_rng:
            raise ValueError(f"Incomplete RNG state in {resume_path}; missing: {sorted(missing_rng)}")
        _validate_cfg_match(ckpt["cfg"], cfg, "RESUME")
        if ckpt.get("tokenizer_sha256_prefix") and tok_sha and ckpt["tokenizer_sha256_prefix"] != tok_sha:
            raise ValueError(f"Tokenizer mismatch on resume: ckpt={ckpt['tokenizer_sha256_prefix']} != data={tok_sha}")
        saved_ta = ckpt["train_args"]
        for k in ("steps", "seq_len", "micro_batch", "grad_accum", "lr", "min_lr_ratio", "warmup_steps", "stats_freeze_frac", "seed"):
            if saved_ta.get(k) != cur_train_args.get(k):
                raise ValueError(f"Resume schedule mismatch on '{k}': ckpt={saved_ta.get(k)} != current={cur_train_args.get(k)}")

        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_step = int(ckpt["step"])
        best_val_bpb = float(ckpt["best_val_bpb"])
        best_train_cutie = float(ckpt.get("best_train_cutie", float("inf")))
        bad_evals = int(ckpt["bad_evals"])
        stats_frozen = bool(ckpt["stats_frozen"])
        freeze_step = int(ckpt["freeze_step"])
        is_warm_start = bool(ckpt["is_warm_start"])
        if is_rank0:
            prev_probe = ckpt["prev_probe"].to(device)
        sampler.load_state_dict(ckpt["cursor"])
        random.setstate(ckpt["rng"]["python"])
        rng.bit_generator.state = ckpt["rng"]["numpy"]
        torch.set_rng_state(ckpt["rng"]["torch"].cpu())
        if device.type == "cuda" and ckpt["rng"].get("cuda") is not None:
            if is_ddp:
                if rank < len(ckpt["rng"]["cuda"]):
                    torch.cuda.set_rng_state(ckpt["rng"]["cuda"][rank].cpu(), device=device)
            else:
                torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["rng"]["cuda"]])
        if is_rank0:
            if metrics_jsonl_path and os.path.exists(metrics_jsonl_path):
                kept = truncate_metrics_jsonl(metrics_jsonl_path, start_step)
                print(f"[Train] Synced {metrics_jsonl_path}: kept {kept} rows (<= step {start_step})")
            print(
                f"[Train] MODE=RESUME {resume_path} | step={start_step}/{args.steps} | "
                f"best_val_bpb={best_val_bpb:.4f} | cursor=(ep={sampler.epoch}, pos={sampler.pos}) | "
                f"stats_frozen={stats_frozen} (freeze_step={freeze_step})"
            )
    elif args.warm_start is not None:
        ckpt = torch.load(args.warm_start, map_location=device, weights_only=False)
        if "model" not in ckpt or "cfg" not in ckpt:
            raise ValueError(f"Invalid --warm-start checkpoint: {args.warm_start}")
        _validate_cfg_match(ckpt["cfg"], cfg, "WARM-START")
        if ckpt.get("tokenizer_sha256_prefix") and tok_sha and ckpt["tokenizer_sha256_prefix"] != tok_sha:
            raise ValueError(f"Tokenizer mismatch on warm-start: ckpt={ckpt['tokenizer_sha256_prefix']} != data={tok_sha}")
        model.load_state_dict(ckpt["model"])
        is_warm_start = True
        if is_rank0:
            prev_probe = model.probe_routing(probe_ids, "cutie")
            print(f"[Train] MODE=WARM-START from {args.warm_start} | fresh LR/opt/cursor | freeze_step={freeze_step}")
    else:
        if is_rank0:
            print(f"[Train] MODE=FRESH | cosine LR={args.lr:.2e} -> {args.lr*args.min_lr_ratio:.2e} | freeze_step={freeze_step}")

    if is_ddp:
        _broadcast_model_state(model, src=0)
        dist.barrier()

    prefetch = (
        PrefetchedBatchQueue(sampler, train_data, args.micro_batch, device, depth=2, loss_mask=train_mask)
        if (not args.no_prefetch and device.type == "cuda")
        else None
    )

    total_blks = cfg.L * cfg.K_max * cfg.num_blocks
    hit_accum = torch.zeros((cfg.L, cfg.K_max, cfg.num_blocks), device=device, dtype=torch.int64)
    acc_cutie_t = torch.zeros((), device=device, dtype=torch.float32)
    acc_c128_t = torch.zeros((), device=device, dtype=torch.float32)
    acc_c64_t = torch.zeros((), device=device, dtype=torch.float32)
    acc_lite_t = torch.zeros((), device=device, dtype=torch.float32)
    acc_lite_c64_t = torch.zeros((), device=device, dtype=torch.float32)
    acc_aux_t = torch.zeros((), device=device, dtype=torch.float32)
    acc_tier_steps = 0
    acc_gnorm = 0.0
    acc_gnorm_finite_steps = 0
    acc_skipped_steps = 0
    consec_skips = 0
    collapse_streak = 0
    last_step_healthy = True
    acc_steps = 0
    acc_toks = 0
    t_start = time.perf_counter()
    t_log = t_start
    ddp_bucket_bytes = max(1, int(args.ddp_bucket_mb)) * 1024 * 1024
    fast_pretrain_end = int(args.steps * args.fast_pretrain_frac)
    toks_per_step = args.micro_batch * args.grad_accum * args.seq_len * world_size
    last_health: Dict[str, Any] = {
        "tok_s": 0.0, "vram_gb": 0.0, "util_pct": 0.0, "ent_pct": 0.0, "dead": 0, "flip_pct": 0.0,
    }
    phase_logged = (args.tier_schedule != "fast-pretrain") or (start_step > fast_pretrain_end)
    freeze_logged = stats_frozen
    sync_params = all_active_params(model)
    end_step = args.steps if args.stop_at <= 0 else min(args.stop_at, args.steps)

    model.train()
    try:
        for step in range(start_step + 1, end_step + 1):
            lr = get_lr(step, args.steps, args.warmup_steps, args.lr, args.min_lr_ratio)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            if args.tier_schedule == "fast-pretrain" and (not phase_logged) and step > fast_pretrain_end:
                phase_logged = True
                if is_rank0:
                    print(f"[Phase] step {step}: fast-pretrain -> full (tier2_prob={args.tier2_prob} -> 1.0)")
            if step > freeze_step:
                stats_frozen = True
                if not freeze_logged:
                    freeze_logged = True
                    if is_rank0:
                        print(f"[Stats] step {step}: mu/tau EMA frozen (freeze_step={freeze_step})")
            update_stats = (args.stats_ema > 0.0) and (not stats_frozen)

            run_lite = True
            if is_rank0 and args.tier_schedule == "fast-pretrain" and step <= fast_pretrain_end:
                run_lite = float(rng.random()) < args.tier2_prob
            if is_ddp:
                run_lite = _broadcast_bool(run_lite, device)

            w_cutie = ((1.0 - args.tier_weight) if run_lite else 1.0) / args.grad_accum
            w_lite = args.tier_weight / args.grad_accum
            mu_list: List[torch.Tensor] = []
            dot_list: List[torch.Tensor] = []

            for _mb in range(args.grad_accum):
                if prefetch is not None:
                    x, y = prefetch.next()
                else:
                    x, y = sampler.next_batch(
                        train_data, args.micro_batch, device,
                        pin_memory=(device.type == "cuda"), loss_mask=train_mask,
                    )

                # Pass 1: Cutie (K=8, 6L attn) + Matryoshka (full + c_cutie + c_lite)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    xn_c, stats = model.forward_hidden(x, tier="cutie", collect_stats=True, reset_on_eos=True)
                    loss_c_obj, ce_c_full, ce_c_128, ce_c_64 = chunked_matryoshka_cutie_loss(
                        xn_c, model.emb, y,
                        c_cutie=cfg.c_cutie, c_lite=cfg.c_lite,
                        lam_cutie=cfg.lam_cutie, lam_lite_on_cutie=cfg.lam_lite_on_cutie,
                        chunk_size=args.loss_chunk,
                    )
                    aux_loss = loss_c_obj.new_zeros((), dtype=torch.float32)
                    if stats is not None and args.bit_balance_weight > 0.0:
                        aux_loss = aux_loss + args.bit_balance_weight * stats["bit_bal_loss"]
                    teacher_xn = xn_c.detach() if run_lite else None
                scaler.scale((loss_c_obj + aux_loss) * w_cutie).backward()
                acc_cutie_t.add_(ce_c_full, alpha=1.0 / args.grad_accum)
                acc_c128_t.add_(ce_c_128, alpha=1.0 / args.grad_accum)
                acc_c64_t.add_(ce_c_64, alpha=1.0 / args.grad_accum)
                acc_aux_t.add_(aux_loss.detach(), alpha=1.0 / args.grad_accum)
                del xn_c, loss_c_obj, aux_loss

                # Pass 2: Lite (K=2, 4L attn) + full CE + detached Cutie KL + c_lite prefix CE
                if run_lite:
                    assert teacher_xn is not None
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        xn_l, _ = model.forward_hidden(x, tier="lite", collect_stats=False, reset_on_eos=True)
                        loss_l_obj, ce_l_full, ce_l_64 = chunked_matryoshka_lite_loss(
                            xn_l, model.emb, teacher_xn, y,
                            c_lite=cfg.c_lite, lam_lite=cfg.lam_lite,
                            kl_alpha=args.kl_alpha, temperature=args.kl_temp,
                            chunk_size=args.loss_chunk,
                        )
                    scaler.scale(loss_l_obj * w_lite).backward()
                    acc_lite_t.add_(ce_l_full, alpha=1.0 / args.grad_accum)
                    acc_lite_c64_t.add_(ce_l_64, alpha=1.0 / args.grad_accum)
                    del xn_l, loss_l_obj, teacher_xn

                assert stats is not None
                hit_accum.add_(stats["hit_counts"])
                if update_stats:
                    mu_list.append(stats["mu_means"])
                    dot_list.append(stats["tau_dots"])

            if run_lite:
                acc_tier_steps += 1

            if is_ddp:
                coalesced_all_reduce_grads(sync_params, bucket_bytes=ddp_bucket_bytes)

            scaler.unscale_(optimizer)
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
            gnorm_finite = math.isfinite(gnorm)
            if is_ddp:
                gf_t = torch.tensor(
                    [1 if gnorm_finite else 0],
                    dtype=torch.int32,
                    device=device if dist.get_backend() == "nccl" else "cpu",
                )
                dist.all_reduce(gf_t, op=dist.ReduceOp.MIN)
                gnorm_finite = int(gf_t.item()) != 0
            scaler.step(optimizer)
            scaler.update()
            if use_amp and scaler._scale is not None and args.scaler_max_scale > 0.0:
                scaler._scale.clamp_(max=float(args.scaler_max_scale))
            model.step_count = step
            last_step_healthy = gnorm_finite

            if update_stats and mu_list and gnorm_finite:
                if is_warm_start:
                    ema_rate = args.stats_ema
                elif step <= 50:
                    ema_rate = max(args.stats_ema, 0.10)
                elif step <= 200:
                    ema_rate = max(args.stats_ema, 0.05)
                else:
                    ema_rate = args.stats_ema
                mu_mean = torch.stack(mu_list, dim=0).mean(dim=0)
                tau_med = torch.median(torch.cat(dot_list, dim=1).float(), dim=1).values
                if is_ddp:
                    _all_reduce_avg(mu_mean)
                    _all_reduce_avg(tau_med)
                model.update_ema_stats({"mu_means": mu_mean, "tau_med": tau_med}, ema_rate)

            if gnorm_finite:
                acc_gnorm += gnorm
                acc_gnorm_finite_steps += 1
                consec_skips = 0
            else:
                acc_skipped_steps += 1
                consec_skips += 1
            acc_steps += 1
            acc_toks += toks_per_step

            time_stop = False
            if args.max_runtime_minutes > 0.0:
                elapsed_min = (time.perf_counter() - t_start) / 60.0
                time_stop = _broadcast_bool(is_rank0 and elapsed_min >= args.max_runtime_minutes, device)

            if step == 1 or step % args.log_every == 0 or step == end_step or time_stop:
                if is_ddp:
                    dist.all_reduce(hit_accum, op=dist.ReduceOp.SUM)
                abort_reason = ""
                if is_rank0:
                    dt = max(time.perf_counter() - t_log, 1e-6)
                    tps = acc_toks / dt
                    active_blks = int((hit_accum > 0).sum().item())
                    util_pct = 100.0 * active_blks / total_blks
                    dead = total_blks - active_blks
                    p_blk = hit_accum.float()
                    p_n = p_blk / p_blk.sum(dim=-1, keepdim=True).clamp_min(1.0)
                    ent = -(p_n * torch.log2(p_n.clamp_min(1e-12))).sum(dim=-1) / float(cfg.B)
                    ent_pct = 100.0 * float(ent.mean().item())
                    max_share = 100.0 * float((p_n.max(dim=-1).values).mean().item())

                    curr_probe = model.probe_routing(probe_ids, "cutie")
                    flip_pct = 100.0 * float((curr_probe != prev_probe).float().mean().item())
                    prev_probe = curr_probe

                    cutie_avg = float(acc_cutie_t.item()) / max(acc_steps, 1)
                    c128_avg = float(acc_c128_t.item()) / max(acc_steps, 1)
                    c64_avg = float(acc_c64_t.item()) / max(acc_steps, 1)
                    aux_avg = float(acc_aux_t.item()) / max(acc_steps, 1)
                    lite_avg = (float(acc_lite_t.item()) / acc_tier_steps) if acc_tier_steps > 0 else 0.0
                    lc64_avg = (float(acc_lite_c64_t.item()) / acc_tier_steps) if acc_tier_steps > 0 else 0.0
                    gnorm_avg = (acc_gnorm / acc_gnorm_finite_steps) if acc_gnorm_finite_steps > 0 else float("nan")
                    scale_val = float(scaler.get_scale()) if use_amp else 1.0
                    vram_gb = (torch.cuda.max_memory_allocated() / (1024**3)) if device.type == "cuda" else 0.0
                    last_health = {
                        "tok_s": float(tps), "vram_gb": float(vram_gb),
                        "util_pct": float(util_pct), "ent_pct": float(ent_pct),
                        "dead": int(dead), "flip_pct": float(flip_pct),
                    }
                    print(
                        f"step {step:5d}/{args.steps} (ep={sampler.epoch} pos={sampler.pos}) | lr={lr:.2e} | "
                        f"cutie={cutie_avg:.4f}(c{cfg.c_cutie}={c128_avg:.3f},c{cfg.c_lite}={c64_avg:.3f}) "
                        f"lite={lite_avg:.4f}(c{cfg.c_lite}={lc64_avg:.3f}) aux={aux_avg:.4f} | "
                        f"gnorm={gnorm_avg:.2f} skip={acc_skipped_steps}(c={consec_skips}) scale={scale_val:.0f} | "
                        f"util={util_pct:.1f}% (dead={dead}) ent={ent_pct:.1f}% max={max_share:.1f}% | "
                        f"flip={flip_pct:.1f}% | {tps:.0f} tok/s | vram={vram_gb:.2f}G"
                    )
                    if step >= 500 and (max_share > 12.0 or ent_pct < 85.0 or dead > int(0.05 * total_blks)):
                        collapse_streak += 1
                    else:
                        collapse_streak = 0
                    if not math.isfinite(cutie_avg):
                        abort_reason = f"Non-finite cutie loss ({cutie_avg}) at step {step}"
                    elif step >= 500 and math.isfinite(best_train_cutie) and (cutie_avg - best_train_cutie) > 1.5:
                        abort_reason = f"Sudden loss spike at step {step}: {cutie_avg:.4f} > {best_train_cutie:.4f}+1.5"
                    elif acc_skipped_steps >= 20 or consec_skips >= 10:
                        abort_reason = f"Excessive skips (win={acc_skipped_steps}, consec={consec_skips}) at step {step}"
                    elif use_amp and scale_val < 16.0:
                        abort_reason = f"GradScaler collapsed (scale={scale_val}) at step {step}"
                    elif collapse_streak >= 3:
                        abort_reason = f"Sustained routing collapse at step {step}: ent={ent_pct:.1f}% max={max_share:.1f}% dead={dead}"
                    elif math.isfinite(cutie_avg) and cutie_avg < best_train_cutie:
                        best_train_cutie = cutie_avg

                if _broadcast_bool(is_rank0 and bool(abort_reason), device):
                    raise RuntimeError(abort_reason or f"Rank 0 abort at step {step}")

                acc_cutie_t.zero_()
                acc_c128_t.zero_()
                acc_c64_t.zero_()
                acc_lite_t.zero_()
                acc_lite_c64_t.zero_()
                acc_aux_t.zero_()
                acc_tier_steps = 0
                acc_gnorm = 0.0
                acc_gnorm_finite_steps = 0
                acc_skipped_steps = 0
                acc_steps = 0
                acc_toks = 0
                hit_accum.zero_()
                t_log = time.perf_counter()

            if step % args.eval_every == 0 or step == end_step or time_stop:
                eval_err = ""
                if is_rank0:
                    try:
                        ev, dom_bpb_by_tier = evaluate(
                            model, val_data, val_bpt, args, device, use_amp,
                            val_domains=val_domains or None,
                            val_mask=val_mask,
                        )
                        print("  [Val step %d] %s" % (step, " | ".join(f"{k}: bpb={v['bpb']:.4f}" for k, v in ev.items())))
                        cutie_dom = dom_bpb_by_tier.get("cutie", {})
                        if cutie_dom:
                            print("    [Domains cutie] " + " | ".join(f"{d}={b:.4f}" for d, b in cutie_dom.items()))
                        audit_res = None
                        if args.audit_on_eval:
                            audit_res = run_on_demand_audits(model, val_data, device, use_amp)
                            hc, hl = audit_res["head_cutie"], audit_res["head_lite"]
                            print(
                                f"    [HeadAudit] Cutie(c={int(hc['c'])},M={int(hc['M'])}): "
                                f"tgt_rec={hc['tgt_recall_pct']:.1f}% top1={hc['top1_agree_pct']:.1f}% "
                                f"({hc['ram_kib_per_tok']:.1f} KiB/tok) | "
                                f"Lite(c={int(hl['c'])},M={int(hl['M'])}): "
                                f"tgt_rec={hl['tgt_recall_pct']:.1f}% top1={hl['top1_agree_pct']:.1f}% "
                                f"({hl['ram_kib_per_tok']:.1f} KiB/tok)"
                            )
                            for ln, kd in audit_res["kv"].items():
                                print(
                                    f"    [KVAudit {ln}] r={kd['pearson_r']:.3f} needle={kd['remote_needle_recall_pct']:.1f}% "
                                    f"mass={kd['attn_mass_pct']:.1f}% cos={kd['out_cos']:.4f} ({kd['bytes_per_tok_layer']:.0f} B/tok/L)"
                                )

                        cutie_bpb = ev["cutie"]["bpb"]
                        lite_bpb = ev["lite"]["bpb"]
                        if metrics_jsonl_path:
                            rec: Dict[str, Any] = {
                                "step": int(step),
                                "tokens_seen": int(step * toks_per_step),
                                "epoch": int(sampler.epoch),
                                "cursor_pos": int(sampler.pos),
                                "lr": float(lr),
                                "tok_s": round(last_health["tok_s"], 1),
                                "vram_gb": round(last_health["vram_gb"], 3),
                                "util_pct": round(last_health["util_pct"], 2),
                                "ent_pct": round(last_health["ent_pct"], 2),
                                "dead": int(last_health["dead"]),
                                "flip_pct": round(last_health["flip_pct"], 2),
                                "cutie_bpb": round(float(cutie_bpb), 5),
                                "lite_bpb": round(float(lite_bpb), 5),
                                "domain_bpb": {d: round(float(b), 5) for d, b in cutie_dom.items()} if cutie_dom else None,
                                "domain_bpb_lite": (
                                    {d: round(float(b), 5) for d, b in dom_bpb_by_tier["lite"].items()}
                                    if "lite" in dom_bpb_by_tier else None
                                ),
                            }
                            if audit_res is not None:
                                rec["audit"] = audit_res
                            append_metrics_jsonl(metrics_jsonl_path, rec)

                        if cutie_bpb < best_val_bpb:
                            best_val_bpb = cutie_bpb
                            bad_evals = 0
                            save_weights_only(os.path.join(args.save_dir, "best_weights.pt"), model, step, best_val_bpb, tok_sha)
                            print(f"  -> new best_weights.pt (cutie val BPB={best_val_bpb:.4f})")
                        else:
                            bad_evals += 1
                            print(f"  -> no val improvement ({bad_evals}/{args.early_stop_patience or 'inf'})")
                    except BaseException as e:
                        eval_err = f"Rank 0 eval failed at step {step}: {type(e).__name__}: {e}"
                if _broadcast_bool(is_rank0 and bool(eval_err), device):
                    raise RuntimeError(eval_err or f"Rank 0 eval failed at step {step}")

            if step % args.save_every == 0 or step == end_step or time_stop:
                cuda_rng_all = None
                if device.type == "cuda":
                    local_crng = torch.cuda.get_rng_state(device).cpu()
                    if is_ddp:
                        gathered: List[Optional[torch.Tensor]] = [None] * world_size if is_rank0 else []
                        dist.gather_object(local_crng, gathered if is_rank0 else None, dst=0)
                        if is_rank0:
                            cuda_rng_all = [g for g in gathered if g is not None]
                    else:
                        cuda_rng_all = [local_crng]
                save_err = ""
                if is_rank0:
                    try:
                        cur_scale = float(scaler.get_scale()) if use_amp else 1.0
                        if (not last_step_healthy) or consec_skips > 0 or (use_amp and cur_scale < 16.0):
                            print(
                                f"  [WARN] Skipping latest_resume.pt save at step {step} "
                                f"(healthy={last_step_healthy}, consec_skips={consec_skips}, scale={cur_scale:.0f})"
                            )
                        else:
                            rng_st = {
                                "python": random.getstate(),
                                "numpy": rng.bit_generator.state,
                                "torch": torch.get_rng_state(),
                                "cuda": cuda_rng_all,
                            }
                            save_checkpoint(
                                os.path.join(args.save_dir, "latest_resume.pt"),
                                model, optimizer, scaler, step, best_val_bpb,
                                bad_evals, stats_frozen, freeze_step, is_warm_start,
                                prev_probe, sampler.state_dict(), rng_st, cur_train_args, tok_sha,
                                best_train_cutie=best_train_cutie,
                            )
                            print(f"  -> saved latest_resume.pt (step={step}, ep={sampler.epoch}, pos={sampler.pos})")
                    except BaseException as e:
                        save_err = f"Rank 0 save failed at step {step}: {type(e).__name__}: {e}"
                if _broadcast_bool(is_rank0 and bool(save_err), device):
                    raise RuntimeError(save_err or f"Rank 0 save failed at step {step}")

            if time_stop:
                if is_rank0:
                    print(f"[WallClock] Reached --max-runtime-minutes={args.max_runtime_minutes:.1f}; clean exit at step {step}")
                break

            if args.early_stop_patience > 0 and _broadcast_bool(is_rank0 and bad_evals >= args.early_stop_patience, device):
                if is_rank0:
                    print(f"[EarlyStop] Stopping at step {step}; best cutie val BPB={best_val_bpb:.4f}")
                break
    finally:
        if prefetch is not None:
            prefetch.close()
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
