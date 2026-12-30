#!/usr/bin/env python3
"""Drishi v0.6 シ (drishi/v4 pipeline) Colab T4 / CUDA PyTorch trainer.

Key features:
  - FP16 AMP (T4 SM75 native FP16 Tensor Cores) + GradScaler.
  - FP32 forced inside Rotary-Decay scan, RMSNorm, SimHash routing, EMA mu/tau, and CE/KL loss.
  - Elastic-K stochastic 2-pass per step:
      * Pass 1 (always): K=16 Cutie + tied Full Head (updates EMA mu/tau until freeze_step)
      * Pass 2 (sampled): K=2 Lite + Lite Head (50%, chunked KL distill from detached K=16)
                          K=4 Core + Full Head (25%)
                          K=8 Deep + Full Head (25%)
  - Deterministic shuffled-window epoch cursor persisted inside latest_resume.pt along with
    Python, NumPy, PyTorch CPU, and CUDA RNG states so chunked runs never repeat or starve batches.
  - Strict fail-loud separation between --resume (exact mid-run recovery) and --warm-start
    (weights-only new-stage start with fresh cosine LR, steady 0.02 EMA, and fresh cursor).
  - Crash-safe private HF sync using staging verification + server-side LFS rotation (v06/).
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

from model_v4 import (
    DrishiV4,
    DrishiV4Config,
    chunked_ce_and_kl_loss,
    chunked_ce_loss,
    has_triton,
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
    """Compute per-domain BPB and exact mix-weighted aggregate (agg_nll, agg_bpb)."""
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
    """Keep only valid JSONL metric rows with `step <= max_step` (crash-safe resume)."""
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
    """Load either v0.8 DATASET_MANIFEST.json (multi-domain) or legacy meta.json."""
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
        val_root = val_dir_arg or (man_dir if os.path.exists(os.path.join(man_dir, meta.get("val_file", "val_stage1.bin"))) else data_dir)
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
        return {
            "meta": meta,
            "vocab_size": int(meta["vocab_size"]),
            "eos_id": int(meta["special_tokens"].get("<eos>", 1)),
            "pad_id": int(meta["special_tokens"].get("<pad>", 0)),
            "train_path": train_path,
            "val_path": val_path,
            "val_bpt": val_bpt,
            "val_domains": val_domains,
            "tok_sha": tok_sha,
            "manifest_path": man_path,
        }

    # Legacy meta.json path (v0.4 / v0.6 untouched)
    with open(os.path.join(data_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    train_path = train_bin_arg or os.path.join(data_dir, "train.bin")
    val_path = val_bin_arg or os.path.join(data_dir, "val.bin")
    val_domains = {}
    if val_dir_arg and os.path.isdir(val_dir_arg):
        cand_m = os.path.join(val_dir_arg, "DATASET_MANIFEST.json")
        if os.path.exists(cand_m):
            with open(cand_m, "r", encoding="utf-8") as f:
                vm = json.load(f)
            for dom, info in (vm.get("domains") or {}).items():
                vp = os.path.join(val_dir_arg, info["val_file"])
                if os.path.exists(vp):
                    val_domains[dom] = {
                        "path": vp,
                        "bytes_per_tok": float(info["val_bytes_per_tok"]),
                        "weight": float(info.get("weight", 1.0)),
                    }
    return {
        "meta": meta,
        "vocab_size": int(meta["vocab_size"]),
        "eos_id": int(meta["special_tokens"].get("<eos>", 1)),
        "pad_id": int(meta["special_tokens"].get("<pad>", 0)),
        "train_path": train_path,
        "val_path": val_path,
        "val_bpt": float(meta["val"]["bytes_per_tok"]),
        "val_domains": val_domains,
        "tok_sha": _tok_sha256_hex(data_dir, meta=meta, explicit_tok=tokenizer_arg),
        "manifest_path": None,
    }


class DeterministicBatchSampler:
    """Zero-overlap shuffled-window epoch cursor reproducible from a tiny state dict.

    Supports disjoint multi-rank sharding via `rank` and `world_size` so DDP ranks
    never see duplicate training windows while preserving exact resume state.
    """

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
        self, data: np.memmap, batch_size: int, device: torch.device, pin_memory: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        starts = self.next_starts(batch_size)
        sl = self.seq_len
        x_np = np.stack([np.asarray(data[s : s + sl], dtype=np.int64) for s in starts])
        y_np = np.stack([np.asarray(data[s + 1 : s + 1 + sl], dtype=np.int64) for s in starts])
        xt = torch.from_numpy(x_np)
        yt = torch.from_numpy(y_np)
        if pin_memory and device.type == "cuda":
            xt = xt.pin_memory()
            yt = yt.pin_memory()
        return (
            xt.to(device, non_blocking=True),
            yt.to(device, non_blocking=True),
        )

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
        ckpt_ws = int(st.get("world_size", 1))
        if ckpt_ws != self.world_size:
            raise ValueError(
                f"Cursor world_size mismatch: ckpt={ckpt_ws} != current={self.world_size}"
            )
        self._build_epoch(int(st["epoch"]))
        if int(st["offset"]) != self._offset or int(st["n_windows"]) != int(self._perm.shape[0]):
            raise ValueError("Cursor epoch rebuild mismatch")
        pos = int(st["pos"])
        if not (0 <= pos <= int(self._perm.shape[0])):
            raise ValueError(f"Cursor pos={pos} out of bounds [0, {self._perm.shape[0]}]")
        self.pos = pos


class PrefetchedBatchQueue:
    """Background CPU pinned-memory prefetcher backed by a cloned DeterministicBatchSampler.

    Advances the main `sampler` deterministically on every `next()` call so checkpointed
    cursor state ALWAYS equals the exact consumed position (zero race conditions).
    """

    def __init__(
        self,
        sampler: DeterministicBatchSampler,
        data: np.memmap,
        batch_size: int,
        device: torch.device,
        depth: int = 2,
    ) -> None:
        self.sampler = sampler
        self.data = data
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
        # Mirror exact cursor advancement on main thread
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
    """Deadlock-proof coalesced AVG all-reduce over a deterministic active parameter list.

    Zero-fills any rare `None` gradient on a single rank so NCCL collectives never hang
    when asymmetric Elastic-K passes touch different subsets of parameters.
    """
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
            p.grad = flat[off : off + n].view_as(p).clone() if p.grad is None else p.grad.copy_(flat[off : off + n].view_as(p))
            off += n
        bucket.clear()
        bucket_params.clear()
        cur_bytes = 0

    for p in params:
        if not p.requires_grad:
            continue
        g = p.grad
        if g is None:
            g = torch.zeros_like(p.data)
        g_bytes = g.numel() * g.element_size()
        if bucket and cur_bytes + g_bytes > bucket_bytes:
            flush()
        bucket.append(g)
        bucket_params.append(p)
        cur_bytes += g_bytes
    flush()


def active_params_for_tier(model: DrishiV4, tier_name: str, cfg: DrishiV4Config) -> List[torch.nn.Parameter]:
    """Deterministic active parameter list matching exactly Pass 1 (K_max) + optional Pass 2."""
    # Always touched by Pass 1 (Cutie K=K_max): emb, w_decay, w_gate, b_gate, gamma, norm_final_w, attn_blocks, all banks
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
    if tier_name == "lite":
        params.extend([model.proj_lite, model.w_head_lite])
    return params


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Drishi v0.6 シ on GPU (Colab T4 optimized)")
    p.add_argument("--data-dir", required=True, help="Directory with DATASET_MANIFEST.json/train_stage1.bin OR legacy meta.json/train.bin")
    p.add_argument("--save-dir", default=None, help="Writable checkpoint/output dir (e.g. /kaggle/working/v08)")
    p.add_argument("--work-dir", default=None, help="Alias for --save-dir (clean /kaggle/input -> /kaggle/working separation)")
    p.add_argument("--train-bin", default=None, help="Optional explicit train .bin path")
    p.add_argument("--val-bin", default=None, help="Optional explicit single val .bin path")
    p.add_argument("--val-manifest", default=None, help="Optional path to DATASET_MANIFEST.json for multi-domain val BPB")
    p.add_argument("--val-dir", default=None, help="Optional directory containing per-domain val_*.bin files")
    p.add_argument("--tokenizer", default=None, help="Optional explicit tokenizer json path for SHA-256 fingerprint")
    p.add_argument("--metrics-jsonl", default=None, help="Optional path for resume-safe per-eval JSONL telemetry (default <save-dir>/stage1_metrics.jsonl when multi-domain)")
    p.add_argument("--resume", default=None, help="Exact mid-run resume path (or 'auto' for latest_resume.pt)")
    p.add_argument("--warm-start", default=None, help="Weights-only new-stage start (fresh cosine LR, steady EMA, fresh cursor)")
    p.add_argument("--hf-repo", default=None, help="Private HF model repo (e.g. user/drishi-v04-checkpoints)")
    p.add_argument("--hf-prefix", default="v06", help="Subdir prefix inside HF repo (default v06)")
    p.add_argument("--hf-pull-resume", action="store_true", help="Pull latest_resume.pt (with prev fallback) from HF on startup")
    p.add_argument("--hf-push-on-save", action="store_true", help="Atomically push latest_resume.pt (and best_weights.pt) to HF")
    p.add_argument("--stop-at", type=int, default=0, help="Pause cleanly at this step (< --steps) for chunked runs")

    # Model architecture (Drishi v0.6 / v0.4 layout)
    p.add_argument("--vocab", type=int, default=0, help="0 = read from meta.json")
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--L", type=int, default=6)
    p.add_argument("--B", type=int, default=7)
    p.add_argument("--K-max", type=int, default=16)
    p.add_argument("--m", type=int, default=32)
    p.add_argument("--d-lite", type=int, default=64)
    p.add_argument("--n-q", type=int, default=4)
    p.add_argument("--n-kv", type=int, default=1)
    p.add_argument("--window", type=int, default=64)
    p.add_argument("--attn-windows", default=None, help="Optional comma-separated per-slot windows, e.g. '64,1024'")
    p.add_argument("--attn-mask", type=int, default=(1 << 1) | (1 << 4), help="Bitmask of attention layers (default L1 & L4)")
    p.add_argument("--n-clusters", type=int, default=256)
    p.add_argument("--hot-k", type=int, default=256)
    p.add_argument("--group-size", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--svd-init-lite", action="store_true", help="Warm-start proj_lite/w_head_lite via SVD of emb")

    # Training schedule
    p.add_argument("--steps", type=int, default=3400)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--min-lr-ratio", type=float, default=0.08)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--sparse-wd", type=float, default=0.02)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--loss-chunk", type=int, default=1024, help="Token chunk size for CE/KL to bound T4 VRAM")

    # Elastic-K + Lite distillation
    p.add_argument("--tier-mode", choices=["all", "cutie-lite"], default="all",
                   help="all: 4-tier Lite/Core/Deep/Cutie (default); cutie-lite: 100%% of Pass 2 distills Cutie->Lite")
    p.add_argument("--tier-weight", type=float, default=0.40, help="Loss weight on sampled secondary tier (K=2/4/8)")
    p.add_argument("--tier-schedule", choices=["full", "fast-pretrain"], default="full",
                   help="full: 2-pass every step; fast-pretrain: Cutie (+tier2-prob lower tier) for first frac, full for tail")
    p.add_argument("--tier2-prob", type=float, default=0.0, help="Probability of running secondary tier during fast-pretrain")
    p.add_argument("--fast-pretrain-frac", type=float, default=0.80, help="Fraction of steps in fast-pretrain before switching to full")
    p.add_argument("--p-lite", type=float, default=0.50)
    p.add_argument("--p-core", type=float, default=0.25)
    p.add_argument("--kl-alpha", type=float, default=0.50, help="KL distillation weight vs CE for K=2 Lite head")
    p.add_argument("--kl-temp", type=float, default=2.0)

    # Fast kernels / compilation / prefetch
    p.add_argument("--triton-scan", dest="triton_scan", action="store_true", default=True, help="Use fused Triton Rotary-Decay scan on CUDA")
    p.add_argument("--no-triton-scan", dest="triton_scan", action="store_false", help="Disable Triton Rotary-Decay scan")
    p.add_argument("--bank-backend", choices=["legacy", "bmm_dyn", "triton"], default="legacy", help="Sparse micro-block backend")
    p.add_argument("--fp16-sdpa", action="store_true", help="Run Local MQA SDPA in FP16 Tensor Cores (T4 SM75)")
    p.add_argument("--compile", choices=["none", "attn"], default="none", help="Optional torch.compile target")
    p.add_argument("--no-prefetch", action="store_true", help="Disable pinned-memory background prefetcher")
    p.add_argument("--ddp-bucket-mb", type=int, default=32, help="Coalesced grad all-reduce bucket size (MB)")

    # EMA stats + routing balance regularizer
    p.add_argument("--stats-ema", type=float, default=0.02)
    p.add_argument("--stats-freeze-frac", type=float, default=0.80)
    p.add_argument("--bit-balance-weight", type=float, default=0.05, help="Nullspace-proof soft SimHash balance+decorrelation aux weight")
    p.add_argument("--iso-weight", type=float, default=0.0, help="Legacy pairwise covariance iso loss weight (default 0.0; disabled)")
    p.add_argument("--scaler-init-scale", type=float, default=16384.0, help="GradScaler init scale (default 16384)")
    p.add_argument("--scaler-max-scale", type=float, default=32768.0, help="GradScaler max scale clamp (default 32768)")
    p.add_argument("--max-runtime-minutes", type=float, default=660.0, help="Clean checkpoint+exit wall-clock guard (0=off)")
    p.add_argument("--early-stop-patience", type=int, default=0, help="Stop after N evals without val BPB gain (0=off)")

    # Logging & checkpointing
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=12122026)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--device", default="auto")
    return p.parse_args()


def sample_eval_batch(
    data: np.memmap, batch_size: int, seq_len: int, rng: np.random.Generator, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_start = len(data) - seq_len - 1
    starts = rng.integers(0, max_start + 1, size=batch_size)
    x_np = np.stack([np.asarray(data[s : s + seq_len], dtype=np.int64) for s in starts])
    y_np = np.stack([np.asarray(data[s + 1 : s + 1 + seq_len], dtype=np.int64) for s in starts])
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
        "tier_mode": str(args.tier_mode),
    }


def _validate_cfg_match(
    ckpt_cfg: Dict[str, Any],
    cur_cfg: DrishiV4Config,
    label: str,
    allow_window_change: bool = False,
) -> None:
    cur = cur_cfg.to_dict()
    keys = (
        "vocab", "d", "L", "B", "K_max", "m", "d_lite",
        "n_q", "n_kv", "attn_mask", "eos_id", "pad_id",
    )
    if not allow_window_change:
        keys = keys + ("window", "attn_windows")
    mismatches = []
    for k in keys:
        cv = tuple(ckpt_cfg.get(k)) if (k == "attn_windows" and ckpt_cfg.get(k) is not None) else ckpt_cfg.get(k)
        nv = tuple(cur.get(k)) if (k == "attn_windows" and cur.get(k) is not None) else cur.get(k)
        if cv != nv:
            mismatches.append((k, cv, nv))
    if mismatches:
        raise ValueError(f"{label} config mismatch: {mismatches}")
    if allow_window_change:
        old_w = ckpt_cfg.get("attn_windows") or tuple([ckpt_cfg.get("window", 64)] * cur_cfg.n_attn)
        new_w = cur_cfg.effective_attn_windows
        if tuple(old_w) != tuple(new_w):
            print(f"[Train] {label} attention window update: {tuple(old_w)} -> {tuple(new_w)}")


def save_checkpoint(
    path: str,
    model: DrishiV4,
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
    payload = {
        "schema_version": 2,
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
    }
    torch.save(payload, tmp)
    os.replace(tmp, path)


def save_weights_only(
    path: str,
    model: DrishiV4,
    step: int,
    best_val_bpb: float,
    tok_sha: Optional[str],
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    payload = {
        "cfg": model.cfg.to_dict(),
        "model": model.state_dict(),
        "step": int(step),
        "best_val_bpb": float(best_val_bpb),
        "tokenizer_sha256_prefix": tok_sha,
    }
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _deterministic_eval_batches(
    data: np.memmap, batch_size: int, seq_len: int, max_batches: int, device: torch.device
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Non-overlapping contiguous eval chunks (low-variance, reproducible across steps)."""
    max_win = (len(data) - 1) // seq_len
    if max_win <= 0:
        raise ValueError(f"Eval bin too small (len={len(data)}) for seq_len={seq_len}")
    n_batches = min(max_batches, max(1, max_win // batch_size))
    # Fallback to smaller batch size if bin < batch_size * seq_len
    eff_bs = min(batch_size, max_win)
    stride = max(1, max_win // max(n_batches * eff_bs, 1))
    out: List[Tuple[torch.Tensor, torch.Tensor]] = []
    idx = 0
    for _ in range(n_batches):
        starts = []
        for _b in range(eff_bs):
            w_i = min(idx, max_win - 1)
            starts.append(w_i * seq_len)
            idx += stride
        x_np = np.stack([np.asarray(data[s : s + seq_len], dtype=np.int64) for s in starts])
        y_np = np.stack([np.asarray(data[s + 1 : s + 1 + seq_len], dtype=np.int64) for s in starts])
        out.append((torch.from_numpy(x_np).to(device, non_blocking=True), torch.from_numpy(y_np).to(device, non_blocking=True)))
    return out


@torch.no_grad()
def evaluate(
    model: DrishiV4,
    val_data: np.memmap,
    bytes_per_tok: float,
    args: argparse.Namespace,
    device: torch.device,
    use_amp: bool,
    val_domains: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """Evaluate active tiers on either a single val bin or 5 per-domain held-out val bins.

    Returns `(aggregate_tiers, per_domain_tier_bpb)` where `per_domain_tier_bpb[tier][dom] = bpb`.
    """
    model.eval()
    if getattr(args, "tier_mode", "all") == "cutie-lite":
        tiers = [
            ("lite", min(2, model.cfg.K_max), True),
            ("cutie", model.cfg.K_max, False),
        ]
    else:
        tiers = [
            ("lite", min(2, model.cfg.K_max), True),
            ("core", min(4, model.cfg.K_max), False),
            ("deep", min(8, model.cfg.K_max), False),
            ("cutie", model.cfg.K_max, False),
        ]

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

        for name, ak, is_lite in tiers:
            dom_nlls: Dict[str, float] = {}
            for dom, batches in dom_batches.items():
                nll_sum = 0.0
                for x, y in batches:
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        xn, _ = model.forward_hidden(x, active_k=ak, collect_stats=False, reset_on_eos=True)
                        w = model.w_head_lite if is_lite else model.emb
                        h = torch.nn.functional.linear(xn, model.proj_lite.type_as(xn)) if is_lite else xn
                        loss = chunked_ce_loss(h, w, y, chunk_size=args.loss_chunk)
                    nll_sum += float(loss.item())
                dom_nlls[dom] = nll_sum / len(batches)
            dom_bpbs, agg_nll, agg_bpb = compute_weighted_bpb(dom_nlls, dom_bpts, dom_weights)
            results[name] = {"nll": agg_nll, "bpb": agg_bpb, "k": ak}
            domain_bpb_by_tier[name] = dom_bpbs
    else:
        rng = np.random.default_rng(9991)
        batches = [sample_eval_batch(val_data, args.micro_batch, args.seq_len, rng, device) for _ in range(args.eval_batches)]
        for name, ak, is_lite in tiers:
            nll_sum = 0.0
            for x, y in batches:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    xn, _ = model.forward_hidden(x, active_k=ak, collect_stats=False, reset_on_eos=True)
                    w = model.w_head_lite if is_lite else model.emb
                    h = torch.nn.functional.linear(xn, model.proj_lite.type_as(xn)) if is_lite else xn
                    loss = chunked_ce_loss(h, w, y, chunk_size=args.loss_chunk)
                nll_sum += float(loss.item())
            avg_nll = nll_sum / len(batches)
            bpb = avg_nll / (math.log(2.0) * bytes_per_tok)
            results[name] = {"nll": avg_nll, "bpb": bpb, "k": ak}

    model.train()
    return results, domain_bpb_by_tier


def build_optimizer(model: DrishiV4, args: argparse.Namespace, device: torch.device) -> torch.optim.AdamW:
    decay_2d, decay_sparse, no_decay = [], [], []
    no_decay_names = {"w_decay", "b_gate", "gamma"}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name == "blocks" or name.startswith("banks."):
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
    is_ddp = world_size > 1
    if is_ddp:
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
    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)
    return False, 0, 0, 1, device


def _broadcast_model_state(model: DrishiV4, src: int = 0) -> None:
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return
    with torch.no_grad():
        for p in model.parameters():
            dist.broadcast(p.data, src=src)
        for b in model.buffers():
            dist.broadcast(b.data, src=src)


def _broadcast_tier_choice(
    is_rank0: bool,
    run_tier2: bool,
    tier_code: int,
    device: torch.device,
) -> Tuple[bool, int]:
    """Broadcast sampled tier decision from rank 0 so all ranks touch identical params."""
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return run_tier2, tier_code
    t = torch.tensor([1 if run_tier2 else 0, int(tier_code)], dtype=torch.int64, device=device if dist.get_backend() == "nccl" else "cpu")
    dist.broadcast(t, src=0)
    return bool(int(t[0].item()) != 0), int(t[1].item())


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
    is_rank0 = (rank == 0)
    if is_rank0:
        os.makedirs(args.save_dir, exist_ok=True)
    if is_ddp:
        dist.barrier()

    use_amp = (device.type == "cuda") and (not args.no_amp)
    set_fast_kernels(
        triton_scan=args.triton_scan,
        bank_backend=args.bank_backend,
        fp16_sdpa=args.fp16_sdpa,
    )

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
    eos_id = int(bundle["eos_id"])
    pad_id = int(bundle["pad_id"])
    tok_sha = bundle["tok_sha"]
    val_domains: Dict[str, Dict[str, Any]] = bundle["val_domains"]

    metrics_jsonl_path = args.metrics_jsonl
    if metrics_jsonl_path is None and val_domains:
        metrics_jsonl_path = os.path.join(args.save_dir, "stage1_metrics.jsonl")

    train_data = np.memmap(bundle["train_path"], dtype="<u2", mode="r")
    val_data = np.memmap(bundle["val_path"], dtype="<u2", mode="r")
    if is_rank0:
        dom_info = f"domains={list(val_domains.keys())}" if val_domains else "single_val"
        print(
            f"[Train] Drishiシ | Device={device} (world={world_size}, ddp={is_ddp}) | AMP(fp16)={use_amp} | "
            f"kernels=(triton_scan={args.triton_scan and has_triton()}, bank={args.bank_backend}, fp16_sdpa={args.fp16_sdpa}, compile={args.compile}) | "
            f"tier_mode={args.tier_mode} tier_sched={args.tier_schedule}(p2={args.tier2_prob}) | "
            f"train={len(train_data):,} toks | val={len(val_data):,} toks ({dom_info}) | val_B/tok={val_bpt:.3f} | tok={tok_sha}"
        )

    attn_windows = None
    if args.attn_windows:
        attn_windows = tuple(int(x.strip()) for x in args.attn_windows.split(",") if x.strip())

    cfg = DrishiV4Config(
        vocab=vocab,
        d=args.d,
        L=args.L,
        B=args.B,
        K_max=args.K_max,
        m=args.m,
        d_lite=args.d_lite,
        n_q=args.n_q,
        n_kv=args.n_kv,
        window=args.window,
        attn_mask=args.attn_mask,
        attn_windows=attn_windows,
        n_clusters=args.n_clusters,
        hot_k=args.hot_k,
        group_size=args.group_size,
        eos_id=eos_id,
        pad_id=pad_id,
        dropout=args.dropout,
    )

    # Optional HF pull before resolving resume mode (rank 0 downloads once)
    if args.hf_repo and args.hf_pull_resume:
        if args.warm_start:
            raise ValueError("Cannot combine --hf-pull-resume with --warm-start; pick one startup mode")
        if is_rank0:
            from hf_sync import pull_file, pull_resume_with_fallback
            local_latest = os.path.join(args.save_dir, "latest_resume.pt")
            if not os.path.exists(local_latest):
                pull_resume_with_fallback(
                    args.hf_repo, args.save_dir, remote_prefix=args.hf_prefix, dest_name="latest_resume.pt"
                )
            if metrics_jsonl_path and not os.path.exists(metrics_jsonl_path):
                m_name = os.path.basename(metrics_jsonl_path)
                m_remote = f"{args.hf_prefix.strip('/')}/{m_name}" if args.hf_prefix.strip("/") else m_name
                pull_file(args.hf_repo, m_remote, args.save_dir, dest_path=metrics_jsonl_path)
        if is_ddp:
            dist.barrier()

    # Strictly separate --resume vs --warm-start (no silent fallbacks!)
    resume_path: Optional[str] = None
    if args.resume is not None:
        if args.resume == "auto":
            for name in ("latest_resume.pt", "latest.pt"):
                cand = os.path.join(args.save_dir, name)
                if os.path.exists(cand):
                    resume_path = cand
                    break
        else:
            if not os.path.exists(args.resume):
                raise FileNotFoundError(f"Explicit --resume checkpoint not found: {args.resume}")
            resume_path = args.resume

    if resume_path is not None and args.warm_start is not None:
        raise ValueError(
            f"Ambiguous startup: both resume ({resume_path}) and --warm-start ({args.warm_start}) are active."
        )
    if args.warm_start is not None and not os.path.exists(args.warm_start):
        raise FileNotFoundError(f"Explicit --warm-start checkpoint not found: {args.warm_start}")

    model = DrishiV4(cfg, seed=args.seed).to(device)
    if args.svd_init_lite and resume_path is None and args.warm_start is None and is_rank0:
        print("[Train] Warm-starting Lite head via truncated SVD of tied emb...")
        model.init_lite_head_from_svd()

    if is_rank0:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[Train] Model params: {n_params:,} ({n_params/1e6:.2f}M) | attn_layers={cfg.attn_layers} | attn_windows={cfg.effective_attn_windows}")

    optimizer = build_optimizer(model, args, device)
    scaler = torch.amp.GradScaler("cuda", init_scale=args.scaler_init_scale, enabled=use_amp)
    sampler = DeterministicBatchSampler(len(train_data), args.seq_len, args.seed, rank=rank, world_size=world_size)
    rng = np.random.default_rng(args.seed + 1337)

    # Fixed val probe for routing flip%
    probe_ids = torch.from_numpy(np.asarray(val_data[:64], dtype=np.int64)).to(device)
    prev_probe = model.probe_routing(probe_ids, cfg.K_max) if is_rank0 else torch.empty(0, dtype=torch.int64)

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
            raise ValueError(
                f"Incomplete --resume checkpoint {resume_path}; missing keys: {sorted(missing)}"
            )
        missing_rng = REQUIRED_RNG_KEYS - set(ckpt["rng"].keys())
        if missing_rng:
            raise ValueError(
                f"Incomplete RNG state in {resume_path}; missing keys: {sorted(missing_rng)}"
            )
        _validate_cfg_match(ckpt["cfg"], cfg, "RESUME")
        if ckpt.get("tokenizer_sha256_prefix") and tok_sha and ckpt["tokenizer_sha256_prefix"] != tok_sha:
            raise ValueError(
                f"Tokenizer mismatch on resume: ckpt={ckpt['tokenizer_sha256_prefix']} != data={tok_sha}"
            )
        saved_ta = ckpt["train_args"]
        for k in ("steps", "seq_len", "micro_batch", "grad_accum", "lr", "min_lr_ratio", "warmup_steps", "stats_freeze_frac", "seed"):
            if saved_ta.get(k) != cur_train_args.get(k):
                raise ValueError(
                    f"Resume schedule mismatch on '{k}': ckpt={saved_ta.get(k)} != current={cur_train_args.get(k)}"
                )
        if saved_ta.get("tier_mode", "all") != cur_train_args.get("tier_mode"):
            raise ValueError(
                f"Resume tier_mode mismatch: ckpt={saved_ta.get('tier_mode', 'all')} != current={cur_train_args.get('tier_mode')}"
            )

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
                kept_rows = truncate_metrics_jsonl(metrics_jsonl_path, start_step)
                print(f"[Train] Synced {metrics_jsonl_path}: kept {kept_rows} rows (<= step {start_step})")
            print(
                f"[Train] MODE=RESUME from {resume_path} | step={start_step}/{args.steps} | "
                f"best_val_bpb={best_val_bpb:.4f} | cursor=(epoch={sampler.epoch}, pos={sampler.pos}) | "
                f"stats_frozen={stats_frozen} (freeze_step={freeze_step}) | warm_start={is_warm_start}"
            )
    elif args.warm_start is not None:
        ckpt = torch.load(args.warm_start, map_location=device, weights_only=False)
        if "model" not in ckpt or "cfg" not in ckpt:
            raise ValueError(f"Invalid --warm-start checkpoint {args.warm_start}; expected 'model' and 'cfg'")
        _validate_cfg_match(ckpt["cfg"], cfg, "WARM-START", allow_window_change=True)
        if ckpt.get("tokenizer_sha256_prefix") and tok_sha and ckpt["tokenizer_sha256_prefix"] != tok_sha:
            raise ValueError(
                f"Tokenizer mismatch on warm-start: ckpt={ckpt['tokenizer_sha256_prefix']} != data={tok_sha}"
            )
        model.load_state_dict(ckpt["model"])
        is_warm_start = True
        stats_frozen = freeze_step <= 0
        if is_rank0:
            prev_probe = model.probe_routing(probe_ids, cfg.K_max)
            print(
                f"[Train] MODE=WARM-START weights from {args.warm_start} "
                f"(prev step={ckpt.get('step', '?')}, prev best_bpb={ckpt.get('best_val_bpb', '?')}) | "
                f"fresh cosine LR, optimizer, cursor, steady EMA={args.stats_ema}, mu/tau unfrozen until step {freeze_step}"
            )
    else:
        if is_rank0:
            print(
                f"[Train] MODE=FRESH | cosine LR={args.lr:.2e} over {args.steps} steps | "
                f"mu/tau unfrozen until step {freeze_step}"
            )

    # Guarantee bit-identical starting weights + mu/tau/compass buffers across all DDP ranks
    if is_ddp:
        _broadcast_model_state(model, src=0)
        dist.barrier()

    # Optional selective torch.compile (after startup broadcast / state_dict load)
    if args.compile == "attn":
        for i in range(len(model.attn_blocks)):
            model.attn_blocks[i] = torch.compile(model.attn_blocks[i], mode="default")

    prefetch = (
        PrefetchedBatchQueue(sampler, train_data, args.micro_batch, device, depth=2)
        if (not args.no_prefetch and device.type == "cuda")
        else None
    )

    total_blks = cfg.L * cfg.K_max * cfg.num_blocks
    hit_accum = torch.zeros((cfg.L, cfg.K_max, cfg.num_blocks), device=device, dtype=torch.int64)
    acc_cutie_t = torch.zeros((), device=device, dtype=torch.float32)
    acc_tier_t = torch.zeros((), device=device, dtype=torch.float32)
    acc_aux_t = torch.zeros((), device=device, dtype=torch.float32)
    acc_tier_steps = 0
    acc_gnorm = 0.0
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
    acc_gnorm_finite_steps = 0
    acc_skipped_steps = 0
    consec_skips = 0
    collapse_streak = 0
    last_step_healthy = True
    phase_logged = (args.tier_schedule != "fast-pretrain") or (start_step > fast_pretrain_end)
    freeze_logged = stats_frozen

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
                    print(f"[Phase] step {step}: fast-pretrain -> full (tier2_prob={args.tier2_prob} -> 1.0, avg Lite weight 0.10 -> {args.tier_weight:.2f})")
            if step > freeze_step:
                stats_frozen = True
                if not freeze_logged:
                    freeze_logged = True
                    if is_rank0:
                        print(f"[Stats] step {step}: mu/tau EMA frozen (freeze_step={freeze_step})")
            update_stats = (args.stats_ema > 0.0) and (not stats_frozen)

            # Determine & broadcast secondary Elastic-K tier choice from rank 0
            run_tier2 = True
            tier_code = 0  # 0=lite, 1=core, 2=deep
            if is_rank0:
                if args.tier_schedule == "fast-pretrain" and step <= fast_pretrain_end:
                    run_tier2 = float(rng.random()) < args.tier2_prob
                if run_tier2:
                    if args.tier_mode == "cutie-lite":
                        tier_code = 0  # 100% of Pass 2 distills Cutie -> Lite
                    else:
                        u = float(rng.random())
                        if u < args.p_lite:
                            tier_code = 0
                        elif u < args.p_lite + args.p_core:
                            tier_code = 1
                        else:
                            tier_code = 2
            if is_ddp:
                run_tier2, tier_code = _broadcast_tier_choice(is_rank0, run_tier2, tier_code, device)

            if not run_tier2:
                tier_name, tier_k, tier_lite = "none", 0, False
            elif tier_code == 0:
                tier_name, tier_k, tier_lite = "lite", min(2, cfg.K_max), True
            elif tier_code == 1:
                tier_name, tier_k, tier_lite = "core", min(4, cfg.K_max), False
            else:
                tier_name, tier_k, tier_lite = "deep", min(8, cfg.K_max), False

            w_full = ((1.0 - args.tier_weight) if run_tier2 else 1.0) / args.grad_accum
            w_tier = args.tier_weight / args.grad_accum
            mu_list: List[torch.Tensor] = []
            dot_list: List[torch.Tensor] = []

            for _mb in range(args.grad_accum):
                if prefetch is not None:
                    x, y = prefetch.next()
                else:
                    x, y = sampler.next_batch(train_data, args.micro_batch, device, pin_memory=(device.type == "cuda"))

                # Pass 1: Cutie (K=K_max) + tied Full Head -> backward IMMEDIATELY to free graph!
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    xn_full, stats = model.forward_hidden(
                        x, active_k=cfg.K_max, collect_stats=True, reset_on_eos=True
                    )
                    loss_full = chunked_ce_loss(xn_full, model.emb, y, chunk_size=args.loss_chunk)
                    aux_loss = loss_full.new_zeros((), dtype=torch.float32)
                    if stats is not None:
                        if args.bit_balance_weight > 0.0:
                            aux_loss = aux_loss + args.bit_balance_weight * stats["bit_bal_loss"]
                        if args.iso_weight > 0.0:
                            aux_loss = aux_loss + args.iso_weight * stats["iso_loss"]
                    loss_full_obj = loss_full + aux_loss
                    teacher_xn = xn_full.detach() if (run_tier2 and tier_lite) else None
                scaler.scale(loss_full_obj * w_full).backward()
                acc_cutie_t.add_(loss_full.detach(), alpha=1.0 / args.grad_accum)
                acc_aux_t.add_(aux_loss.detach(), alpha=1.0 / args.grad_accum)
                del xn_full, loss_full, loss_full_obj, aux_loss

                # Pass 2: Optional sampled Elastic-K tier
                if run_tier2:
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        xn_tier, _ = model.forward_hidden(
                            x, active_k=tier_k, collect_stats=False, reset_on_eos=True
                        )
                        if tier_lite:
                            assert teacher_xn is not None
                            x_lite = torch.nn.functional.linear(xn_tier, model.proj_lite.type_as(xn_tier))
                            loss_tier_obj, loss_tier_ce = chunked_ce_and_kl_loss(
                                x_lite, model.w_head_lite,
                                teacher_xn, model.emb.detach(),
                                y,
                                kl_alpha=args.kl_alpha,
                                temperature=args.kl_temp,
                                chunk_size=args.loss_chunk,
                            )
                        else:
                            loss_tier_obj = chunked_ce_loss(xn_tier, model.emb, y, chunk_size=args.loss_chunk)
                            loss_tier_ce = loss_tier_obj.detach()
                    scaler.scale(loss_tier_obj * w_tier).backward()
                    acc_tier_t.add_(loss_tier_ce, alpha=1.0 / args.grad_accum)
                    del xn_tier, loss_tier_obj, teacher_xn

                assert stats is not None
                hit_accum.add_(stats["hit_counts"])
                if update_stats:
                    mu_list.append(stats["mu_means"])
                    dot_list.append(stats["tau_dots"])

            if run_tier2:
                acc_tier_steps += 1

            # Deadlock-proof coalesced grad sync BEFORE unscale/clip/step
            if is_ddp:
                active_p = active_params_for_tier(model, tier_name, cfg)
                coalesced_all_reduce_grads(active_p, bucket_bytes=ddp_bucket_bytes)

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

            # Post-step EMA stats update — NEVER update mu/tau on skipped / non-finite steps!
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
            acc_toks += args.micro_batch * args.grad_accum * args.seq_len * world_size

            # Synced wall-clock guard (clean checkpoint + exit before Kaggle 12h kill)
            time_stop = False
            if args.max_runtime_minutes > 0.0:
                elapsed_min = (time.perf_counter() - t_start) / 60.0
                ts_t = torch.tensor(
                    [1 if (is_rank0 and elapsed_min >= args.max_runtime_minutes) else 0],
                    device=device if (is_ddp and dist.get_backend() == "nccl") else "cpu",
                )
                if is_ddp:
                    dist.broadcast(ts_t, src=0)
                time_stop = int(ts_t.item()) != 0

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
                    p_sum = p_blk.sum(dim=-1, keepdim=True).clamp_min(1.0)
                    p_n = p_blk / p_sum
                    ent = -(p_n * torch.log2(p_n.clamp_min(1e-12))).sum(dim=-1) / float(cfg.B)
                    ent_pct = 100.0 * float(ent.mean().item())
                    max_share = 100.0 * float((p_n.max(dim=-1).values).mean().item())

                    curr_probe = model.probe_routing(probe_ids, cfg.K_max)
                    flip_pct = 100.0 * float((curr_probe != prev_probe).float().mean().item())
                    prev_probe = curr_probe

                    cutie_avg = float(acc_cutie_t.item()) / max(acc_steps, 1)
                    aux_avg = float(acc_aux_t.item()) / max(acc_steps, 1)
                    tier_avg = (float(acc_tier_t.item()) / acc_tier_steps) if acc_tier_steps > 0 else 0.0
                    gnorm_avg = (acc_gnorm / acc_gnorm_finite_steps) if acc_gnorm_finite_steps > 0 else float("nan")
                    scale_val = float(scaler.get_scale()) if use_amp else 1.0
                    vram_gb = (torch.cuda.max_memory_allocated() / (1024**3)) if device.type == "cuda" else 0.0
                    last_health = {
                        "tok_s": float(tps),
                        "vram_gb": float(vram_gb),
                        "util_pct": float(util_pct),
                        "ent_pct": float(ent_pct),
                        "dead": int(dead),
                        "flip_pct": float(flip_pct),
                    }
                    print(
                        f"step {step:5d}/{args.steps} (ep={sampler.epoch} pos={sampler.pos}) | lr={lr:.2e} | "
                        f"cutie={cutie_avg:.4f} aux={aux_avg:.4f} tier({tier_name})={tier_avg:.4f} | "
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
                        abort_reason = f"Sudden loss spike at step {step}: cutie={cutie_avg:.4f} > best={best_train_cutie:.4f} + 1.5"
                    elif acc_skipped_steps >= 20 or consec_skips >= 10:
                        abort_reason = f"Excessive GradScaler overflow skips (win={acc_skipped_steps}, consec={consec_skips}) at step {step}"
                    elif use_amp and scale_val < 16.0:
                        abort_reason = f"GradScaler collapsed below floor (scale={scale_val}) at step {step}"
                    elif collapse_streak >= 3:
                        abort_reason = f"Sustained routing collapse ({collapse_streak} intervals): ent={ent_pct:.1f}% max={max_share:.1f}% dead={dead} at step {step}"
                    elif math.isfinite(cutie_avg) and cutie_avg < best_train_cutie:
                        best_train_cutie = cutie_avg

                abort_t = torch.tensor(
                    [1 if (is_rank0 and abort_reason) else 0],
                    device=device if (is_ddp and dist.get_backend() == "nccl") else "cpu",
                )
                if is_ddp:
                    dist.broadcast(abort_t, src=0)
                if int(abort_t.item()) != 0:
                    raise RuntimeError(abort_reason or f"Rank 0 triggered safety abort at step {step}")

                acc_cutie_t.zero_()
                acc_aux_t.zero_()
                acc_tier_t.zero_()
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
                        )
                        msg = " | ".join(f"{k}: bpb={v['bpb']:.3f}" for k, v in ev.items())
                        print(f"  [Val step {step}] {msg}")
                        cutie_dom = dom_bpb_by_tier.get("cutie", {})
                        if cutie_dom:
                            dmsg = " | ".join(f"{d}={b:.3f}" for d, b in cutie_dom.items())
                            print(f"    [Domains cutie] {dmsg}")
                        cutie_bpb = ev["cutie"]["bpb"]
                        lite_bpb = ev["lite"]["bpb"] if "lite" in ev else None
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
                                "lite_bpb": round(float(lite_bpb), 5) if lite_bpb is not None else None,
                                "domain_bpb": {d: round(float(b), 5) for d, b in cutie_dom.items()} if cutie_dom else None,
                                "domain_bpb_lite": (
                                    {d: round(float(b), 5) for d, b in dom_bpb_by_tier["lite"].items()}
                                    if "lite" in dom_bpb_by_tier else None
                                ),
                            }
                            if "core" in ev:
                                rec["core_bpb"] = round(float(ev["core"]["bpb"]), 5)
                            if "deep" in ev:
                                rec["deep_bpb"] = round(float(ev["deep"]["bpb"]), 5)
                            append_metrics_jsonl(metrics_jsonl_path, rec)
                        if cutie_bpb < best_val_bpb:
                            best_val_bpb = cutie_bpb
                            bad_evals = 0
                            best_p = os.path.join(args.save_dir, "best_weights.pt")
                            save_weights_only(best_p, model, step, best_val_bpb, tok_sha)
                            print(f"  -> new best_weights.pt (weights-only, cutie val BPB={best_val_bpb:.4f})")
                            if args.hf_repo and args.hf_push_on_save:
                                from hf_sync import push_files
                                up_files = [best_p]
                                if metrics_jsonl_path and os.path.exists(metrics_jsonl_path):
                                    up_files.append(metrics_jsonl_path)
                                push_files(
                                    args.hf_repo,
                                    up_files,
                                    remote_prefix=args.hf_prefix,
                                    commit_message=f"best_weights step={step} bpb={best_val_bpb:.4f}",
                                )
                        else:
                            bad_evals += 1
                            print(f"  -> no val improvement ({bad_evals}/{args.early_stop_patience or 'inf'})")
                    except BaseException as e:
                        eval_err = f"Rank 0 eval failed at step {step}: {type(e).__name__}: {e}"
                err_t = torch.tensor(
                    [1 if (is_rank0 and eval_err) else 0],
                    device=device if (is_ddp and dist.get_backend() == "nccl") else "cpu",
                )
                if is_ddp:
                    dist.broadcast(err_t, src=0)
                if int(err_t.item()) != 0:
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
                            cursor_st = sampler.state_dict()
                            lat_p = os.path.join(args.save_dir, "latest_resume.pt")
                            save_checkpoint(
                                lat_p, model, optimizer, scaler, step, best_val_bpb,
                                bad_evals, stats_frozen, freeze_step, is_warm_start,
                                prev_probe, cursor_st, rng_st, cur_train_args, tok_sha,
                                best_train_cutie=best_train_cutie,
                            )
                            print(f"  -> saved latest_resume.pt (step={step}, ep={sampler.epoch}, pos={sampler.pos})")
                            if args.hf_repo and args.hf_push_on_save:
                                from hf_sync import atomic_push_resume, push_files
                                if metrics_jsonl_path and os.path.exists(metrics_jsonl_path):
                                    push_files(
                                        args.hf_repo,
                                        [metrics_jsonl_path],
                                        remote_prefix=args.hf_prefix,
                                        commit_message=f"metrics step={step}",
                                    )
                                atomic_push_resume(
                                    args.hf_repo,
                                    lat_p,
                                    remote_prefix=args.hf_prefix,
                                    metadata={
                                        "step": step,
                                        "best_val_bpb": best_val_bpb,
                                        "cursor": cursor_st,
                                        "stats_frozen": stats_frozen,
                                        "tokenizer_sha256_prefix": tok_sha,
                                    },
                                    commit_message=f"latest_resume step={step} ep={sampler.epoch} pos={sampler.pos}",
                                )
                    except BaseException as e:
                        save_err = f"Rank 0 save failed at step {step}: {type(e).__name__}: {e}"
                err_t = torch.tensor(
                    [1 if (is_rank0 and save_err) else 0],
                    device=device if (is_ddp and dist.get_backend() == "nccl") else "cpu",
                )
                if is_ddp:
                    dist.broadcast(err_t, src=0)
                if int(err_t.item()) != 0:
                    raise RuntimeError(save_err or f"Rank 0 save failed at step {step}")

            if time_stop:
                if is_rank0:
                    print(f"[WallClock] Reached --max-runtime-minutes={args.max_runtime_minutes:.1f}; clean exit at step {step}")
                break

            if args.early_stop_patience > 0:
                stop_flag = torch.tensor([1 if (is_rank0 and bad_evals >= args.early_stop_patience) else 0], device=device if (is_ddp and dist.get_backend() == "nccl") else "cpu")
                if is_ddp:
                    dist.broadcast(stop_flag, src=0)
                if int(stop_flag.item()) != 0:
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
