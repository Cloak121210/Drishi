#!/usr/bin/env python3
"""Phase 1 CUDA profiler for Drishi v0.6 シ training step (Tesla T4 / SM75).

Measures exact per-section GPU time (via CUDA Events), host wall-time vs GPU
bubble (host-device sync stalls), peak VRAM, tok/s, and torch.profiler top ops.

Usage (on Colab T4):
    python3 -u profile_train_v4.py --data-dir data --warmup 5 --steps 10 \
        --seq-len 1024 --micro-batch 4 --grad-accum 2 --attn-windows 64,1024
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from model_v4 import (
    DrishiV4,
    DrishiV4Config,
    bucket_grouped_sparse_bank,
    chunked_ce_and_kl_loss,
    chunked_ce_loss,
    complex_rotary_decay_scan,
    weighted_rmsnorm,
    weightless_rmsnorm,
)
from train_v4 import DeterministicBatchSampler, build_optimizer


class CudaSectionTimer:
    """Low-overhead CUDA Event timer collecting per-section durations across steps."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.events: List[Tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        self.totals_ms: Dict[str, float] = defaultdict(float)

    def start(self, name: str):
        if not self.enabled:
            return None
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        return (name, s, e)

    def stop(self, token) -> None:
        if token is None:
            return
        name, s, e = token
        e.record()
        self.events.append((name, s, e))

    def flush(self) -> None:
        if not self.enabled or not self.events:
            return
        torch.cuda.synchronize()
        for name, s, e in self.events:
            self.totals_ms[name] += float(s.elapsed_time(e))
        self.events.clear()

    def reset(self) -> None:
        self.events.clear()
        self.totals_ms.clear()


def forward_instrumented(
    model: DrishiV4,
    input_ids: torch.Tensor,
    active_k: int,
    collect_stats: bool,
    timer: CudaSectionTimer,
    reset_on_eos: bool = True,
) -> Tuple[torch.Tensor, Optional[dict]]:
    """Exact mirror of DrishiV4.forward_hidden with per-stage CUDA Event markers."""
    cfg = model.cfg
    B, T = input_ids.shape
    N = B * T
    device = input_ids.device

    tk = timer.start("emb_and_reset")
    x_curr = F.embedding(input_ids, model.emb)
    reset_before = None
    doc_ids = None
    if reset_on_eos:
        reset_before = torch.zeros((B, T), device=device, dtype=torch.bool)
        if T > 1:
            reset_before[:, 1:] = input_ids[:, :-1] == cfg.eos_id
        doc_ids = torch.cumsum(reset_before.long(), dim=1)
    timer.stop(tk)

    inv_sqrt_k = 1.0 / math.sqrt(float(active_k))
    mu_means: List[torch.Tensor] = []
    tau_dots: List[torch.Tensor] = []
    hit_counts: List[torch.Tensor] = []
    iso_loss = x_curr.new_zeros((), dtype=torch.float32)

    for l in range(cfg.L):
        if l in model.layer_to_attn:
            tk = timer.start("mqa_sdpa")
            slot = model.layer_to_attn[l]
            x_curr = model.attn_blocks[slot](x_curr, doc_ids=doc_ids)
            timer.stop(tk)

        tk = timer.start("rotary_scan")
        lam_l = torch.sigmoid(model.w_decay[l].float())
        s = complex_rotary_decay_scan(
            x_curr, lam_l, model.mixer_cos, model.mixer_sin, reset_before=reset_before
        )
        timer.stop(tk)

        tk = timer.start("routing_simhash_iso")
        centered = s - model.mu[l].float()
        s_tilde_f = weightless_rmsnorm(centered)
        s_tilde_flat_f = s_tilde_f.reshape(N, cfg.d)
        s_tilde_flat = s_tilde_flat_f.to(x_curr.dtype)

        if collect_stats and model.training:
            stride = max(1, N // 512)
            sub = s_tilde_flat_f[::stride]
            sub_mean = sub.mean(dim=0)
            sub_c = sub - sub_mean.unsqueeze(0)
            cov = (sub_c.T @ sub_c) / float(max(sub.shape[0], 1))
            off = cov - torch.diag(torch.diag(cov))
            iso_loss = iso_loss + (off.pow(2).mean() + sub_mean.pow(2).mean())

        comp_k = model.compass[l, :active_k].float()
        with torch.amp.autocast("cuda", enabled=False):
            dots = torch.einsum("nd,kbd->nkb", s_tilde_flat_f, comp_k)
            bits = (dots > model.tau[l, :active_k].float().unsqueeze(0)).long()
        idxs = (bits << model.bit_shifts.view(1, 1, cfg.B)).sum(dim=-1)

        if collect_stats:
            with torch.no_grad():
                mu_means.append(s.reshape(N, cfg.d).mean(dim=0))
                tau_dots.append(dots.detach())
                lc = torch.zeros((active_k, cfg.num_blocks), device=device, dtype=torch.int64)
                for k in range(active_k):
                    lc[k] = torch.bincount(idxs[:, k], minlength=cfg.num_blocks)
                hit_counts.append(lc)
        timer.stop(tk)

        tk = timer.start("bucket_bmm")
        acc = torch.zeros((N, cfg.d), device=device, dtype=s_tilde_flat.dtype)
        l_base = l * cfg.K_max
        for k in range(active_k):
            acc = acc + bucket_grouped_sparse_bank(
                s_tilde_flat, idxs[:, k], model.banks[l_base + k], cfg.m
            )
        timer.stop(tk)

        tk = timer.start("gate_and_res")
        g = torch.sigmoid(model.w_gate[l].type_as(acc) * s_tilde_flat + model.b_gate[l].type_as(acc))
        dx = F.silu(acc * inv_sqrt_k) * g
        dx_norm = weightless_rmsnorm(dx).view(B, T, cfg.d)
        x_curr = x_curr + model.gamma[l].type_as(x_curr) * dx_norm
        timer.stop(tk)

    tk = timer.start("gate_and_res")
    x_norm = weighted_rmsnorm(x_curr, model.norm_final_w)
    timer.stop(tk)

    stats = None
    if collect_stats:
        stats = {
            "mu_means": torch.stack(mu_means, dim=0),
            "tau_dots": torch.stack(tau_dots, dim=0),
            "hit_counts": torch.stack(hit_counts, dim=0),
            "iso_loss": iso_loss,
        }
    return x_norm, stats


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--attn-windows", default="64,1024")
    p.add_argument("--loss-chunk", type=int, default=1024)
    p.add_argument("--lr", type=float, default=6.5e-4)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--sparse-wd", type=float, default=0.02)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--tier-weight", type=float, default=0.40)
    p.add_argument("--kl-alpha", type=float, default=0.50)
    p.add_argument("--kl-temp", type=float, default=2.0)
    p.add_argument("--iso-weight", type=float, default=0.25)
    p.add_argument("--stats-ema", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=12122026)
    p.add_argument("--force-tier", choices=["mix", "lite", "core", "deep"], default="mix")
    p.add_argument("--torch-profiler", action="store_true", help="Also run 2 steps under torch.profiler")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    assert torch.cuda.is_available(), "CUDA required for T4 profiler"
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    with open(os.path.join(args.data_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    vocab = int(meta["vocab_size"])
    eos_id = int(meta["special_tokens"].get("<eos>", 1))
    pad_id = int(meta["special_tokens"].get("<pad>", 0))
    train_data = np.memmap(os.path.join(args.data_dir, "train.bin"), dtype="<u2", mode="r")

    attn_windows = tuple(int(x.strip()) for x in args.attn_windows.split(",") if x.strip())
    cfg = DrishiV4Config(
        vocab=vocab, d=256, L=6, B=7, K_max=16, m=32, d_lite=64,
        n_q=4, n_kv=1, window=64, attn_mask=(1 << 1) | (1 << 4),
        attn_windows=attn_windows, eos_id=eos_id, pad_id=pad_id,
    )
    model = DrishiV4(cfg, seed=args.seed).to(device)
    model.train()
    optimizer = build_optimizer(model, args, device)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    sampler = DeterministicBatchSampler(len(train_data), args.seq_len, args.seed)
    rng = np.random.default_rng(args.seed + 1337)
    hit_accum = torch.zeros((cfg.L, cfg.K_max, cfg.num_blocks), device=device, dtype=torch.int64)
    total_blks = cfg.L * cfg.K_max * cfg.num_blocks

    # Deterministic tier cycle for reproducible profiling (50% lite, 25% core, 25% deep)
    tier_cycle = [
        ("lite", 2, True),
        ("core", 4, False),
        ("lite", 2, True),
        ("deep", 8, False),
    ]

    print(
        f"[Profile] GPU={torch.cuda.get_device_name(0)} | PyTorch={torch.__version__} | "
        f"T={args.seq_len} mb={args.micro_batch} ga={args.grad_accum} windows={attn_windows} "
        f"warmup={args.warmup} steps={args.steps} force_tier={args.force_tier}",
        flush=True,
    )

    timer = CudaSectionTimer(enabled=False)
    torch.cuda.reset_peak_memory_stats()
    t_wall_start = 0.0
    gnorms: List[float] = []
    cutie_losses: List[float] = []

    def run_step(step_idx: int, tm: CudaSectionTimer, use_instrumented: bool) -> Tuple[float, float]:
        optimizer.zero_grad(set_to_none=True)
        if args.force_tier == "lite":
            tier_name, tier_k, tier_lite = ("lite", 2, True)
        elif args.force_tier == "core":
            tier_name, tier_k, tier_lite = ("core", 4, False)
        elif args.force_tier == "deep":
            tier_name, tier_k, tier_lite = ("deep", 8, False)
        else:
            tier_name, tier_k, tier_lite = tier_cycle[step_idx % len(tier_cycle)]

        step_cutie = 0.0
        mu_list: List[torch.Tensor] = []
        dot_list: List[torch.Tensor] = []
        fwd_fn = forward_instrumented if use_instrumented else (
            lambda m, x, ak, cs, _tm, reset_on_eos=True: m.forward_hidden(x, active_k=ak, collect_stats=cs, reset_on_eos=reset_on_eos)
        )

        for _mb in range(args.grad_accum):
            tk = tm.start("data_h2d")
            x, y = sampler.next_batch(train_data, args.micro_batch, device)
            tm.stop(tk)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
                xn_full, stats = fwd_fn(model, x, cfg.K_max, True, tm, True)
                tk = tm.start("head_ce_kl")
                loss_full = chunked_ce_loss(xn_full, model.emb, y, chunk_size=args.loss_chunk)
                iso_term = stats["iso_loss"] if (stats is not None and args.iso_weight > 0.0) else 0.0
                loss_full_obj = loss_full + args.iso_weight * iso_term
                w_full = (1.0 - args.tier_weight) / args.grad_accum
                teacher_xn = xn_full.detach() if tier_lite else None
                tm.stop(tk)
            tk = tm.start("backward")
            scaler.scale(loss_full_obj * w_full).backward()
            tm.stop(tk)
            step_cutie += float(loss_full.detach().item()) / args.grad_accum
            del xn_full, loss_full, loss_full_obj

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
                xn_tier, _ = fwd_fn(model, x, tier_k, False, tm, True)
                tk = tm.start("head_ce_kl")
                if tier_lite:
                    assert teacher_xn is not None
                    x_lite = F.linear(xn_tier, model.proj_lite.type_as(xn_tier))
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
                w_tier = args.tier_weight / args.grad_accum
                tm.stop(tk)
            tk = tm.start("backward")
            scaler.scale(loss_tier_obj * w_tier).backward()
            tm.stop(tk)
            _ = float(loss_tier_ce.item())
            del xn_tier, loss_tier_obj, teacher_xn

            assert stats is not None
            hit_accum.add_(stats["hit_counts"])
            mu_list.append(stats["mu_means"])
            dot_list.append(stats["tau_dots"])

        tk = tm.start("optim_clip_ema")
        scaler.unscale_(optimizer)
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
        scaler.step(optimizer)
        scaler.update()
        agg = {
            "mu_means": torch.stack(mu_list, dim=0).mean(dim=0),
            "tau_dots": torch.cat(dot_list, dim=1),
        }
        model.update_ema_stats(agg, args.stats_ema)
        tm.stop(tk)
        return step_cutie, gn

    # Warmup
    for i in range(args.warmup):
        run_step(i, timer, use_instrumented=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    hit_accum.zero_()

    # Timed instrumented run
    timer = CudaSectionTimer(enabled=True)
    t_wall_start = time.perf_counter()
    for i in range(args.steps):
        lc, gn = run_step(args.warmup + i, timer, use_instrumented=True)
        assert math.isfinite(lc) and math.isfinite(gn), f"NaN/Inf at step {i}: loss={lc} gnorm={gn}"
        cutie_losses.append(lc)
        gnorms.append(gn)
    timer.flush()
    wall_ms_total = (time.perf_counter() - t_wall_start) * 1000.0
    wall_ms_step = wall_ms_total / args.steps
    tok_per_step = args.micro_batch * args.grad_accum * args.seq_len
    tps = (tok_per_step * args.steps) / (wall_ms_total / 1000.0)
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)

    active_blks = int((hit_accum > 0).sum().item())
    util_pct = 100.0 * active_blks / total_blks
    p_blk = hit_accum.float()
    p_n = p_blk / p_blk.sum(dim=-1, keepdim=True).clamp_min(1.0)
    ent_pct = 100.0 * float((-(p_n * torch.log2(p_n.clamp_min(1e-12))).sum(dim=-1) / float(cfg.B)).mean().item())
    max_share = 100.0 * float(p_n.max(dim=-1).values.mean().item())

    print(f"\n=== BASELINE SUMMARY ({args.steps} timed steps) ===", flush=True)
    print(f"Wall ms/step : {wall_ms_step:.2f} ms | Throughput: {tps:.0f} tok/s | Peak VRAM: {peak_gb:.2f} GiB", flush=True)
    print(f"Loss mean    : {np.mean(cutie_losses):.4f} | gnorm mean: {np.mean(gnorms):.2f} | util={util_pct:.1f}% (dead={total_blks-active_blks}) ent={ent_pct:.1f}% max={max_share:.1f}%", flush=True)

    ordered = [
        "data_h2d",
        "emb_and_reset",
        "mqa_sdpa",
        "rotary_scan",
        "routing_simhash_iso",
        "bucket_bmm",
        "gate_and_res",
        "head_ce_kl",
        "backward",
        "optim_clip_ema",
    ]
    print("\n=== PER-SECTION CUDA EVENT BREAKDOWN (avg ms/step) ===", flush=True)
    gpu_sum = 0.0
    for k in ordered:
        ms = timer.totals_ms.get(k, 0.0) / args.steps
        gpu_sum += ms
        print(f"  {k:<22s}: {ms:8.2f} ms  ({100.0*ms/wall_ms_step:5.1f}% of wall)", flush=True)
    gap = wall_ms_step - gpu_sum
    print(f"  {'SUM (CUDA events)':<22s}: {gpu_sum:8.2f} ms  ({100.0*gpu_sum/wall_ms_step:5.1f}% of wall)", flush=True)
    print(f"  {'HOST / EVENT GAP':<22s}: {gap:8.2f} ms  ({100.0*gap/wall_ms_step:5.1f}% of wall)", flush=True)

    if args.torch_profiler:
        print("\n=== TORCH PROFILER (2 steps: 1 lite, 1 core) ===", flush=True)
        tm_off = CudaSectionTimer(enabled=False)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False,
            profile_memory=False,
        ) as prof:
            run_step(0, tm_off, use_instrumented=False)
            run_step(1, tm_off, use_instrumented=False)
            torch.cuda.synchronize()
        print("\n--- TOP 20 CUDA OPS (self CUDA time) ---", flush=True)
        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=20), flush=True)
        print("\n--- TOP 15 CPU OPS (self CPU time) ---", flush=True)
        print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=15), flush=True)


if __name__ == "__main__":
    main()
