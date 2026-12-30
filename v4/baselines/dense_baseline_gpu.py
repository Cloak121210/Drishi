#!/usr/bin/env python3
"""PyTorch 2x Tesla T4 DDP Iso-Data Dense Llama-style Transformer baseline for Drishiシ v0.8.

Strict apples-to-apples design matching Drishiシ v0.8 Stage-1:
  - Same 750,004,891-token corpus (train_stage1.bin) & 5 per-domain held-out val rulers (val_*.bin)
  - Same deterministic window permutation (seed=12122026, seq_len=1024, global_batch=32 -> 16/GPU x 2)
  - Same <eos> document-boundary causal masking (eos at t increments doc_id at t+1)
  - Same schedule: 22,888 steps, warmup=450, cosine LR 1.2e-3 -> 1.2e-4
  - Same AdamW: beta1=0.9, beta2=0.95, eps=1e-8, grad_clip=1.0, wd=0.05 on 2D+ matrices only (0.0 on RMSNorms)
  - FP32 master weights, AdamW moments, RMSNorm, softmax, and CE loss; FP16 autocast matmuls.
  - Emits exact stage1_metrics.jsonl schema every 1,000 steps (+ final step) + 4 qualitative probes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP


# ---------------------------------------------------------------------------
# Deterministic Data & Eval (bit-identical to train_v4.py)
# ---------------------------------------------------------------------------

def build_epoch_perm(data_len: int, seq_len: int, seed: int, epoch: int, rank: int, world_size: int) -> Tuple[int, np.ndarray]:
    rng = np.random.default_rng(int(seed) + 100003 * int(epoch))
    offset = int(rng.integers(0, seq_len)) if epoch > 0 else 0
    usable = data_len - 1 - offset
    n_win = usable // seq_len
    if n_win <= 0:
        raise ValueError(f"data_len={data_len} too small for seq_len={seq_len}")
    perm_global = rng.permutation(n_win).astype(np.int64)
    if world_size > 1:
        usable_g = (len(perm_global) // world_size) * world_size
        return offset, perm_global[rank:usable_g:world_size]
    return offset, perm_global


class ShardedWindowSampler:
    def __init__(self, data_len: int, seq_len: int, seed: int, rank: int, world_size: int) -> None:
        self.data_len = int(data_len)
        self.seq_len = int(seq_len)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.epoch = 0
        self.pos = 0
        self.offset, self.perm = build_epoch_perm(self.data_len, self.seq_len, self.seed, 0, self.rank, self.world_size)

    def next_starts(self, batch_size: int) -> np.ndarray:
        starts = np.empty(batch_size, dtype=np.int64)
        out_i = 0
        while out_i < batch_size:
            rem = int(self.perm.shape[0]) - self.pos
            if rem <= 0:
                self.epoch += 1
                self.offset, self.perm = build_epoch_perm(self.data_len, self.seq_len, self.seed, self.epoch, self.rank, self.world_size)
                self.pos = 0
                rem = int(self.perm.shape[0])
            take = min(batch_size - out_i, rem)
            win_idx = self.perm[self.pos : self.pos + take]
            starts[out_i : out_i + take] = self.offset + win_idx * self.seq_len
            self.pos += take
            out_i += take
        return starts


def deterministic_eval_batches(
    data: np.memmap, batch_size: int, seq_len: int, max_batches: int, device: torch.device
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    max_win = (len(data) - 1) // seq_len
    n_batches = min(max_batches, max(1, max_win // batch_size))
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
        out.append((torch.from_numpy(x_np).to(device), torch.from_numpy(y_np).to(device)))
    return out


# ---------------------------------------------------------------------------
# Modern Llama-style Dense Transformer (GQA + RoPE + RMSNorm + SwiGLU)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).type_as(x)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, T, H, hd], cos/sin: [1, T, 1, hd/2]
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return torch.stack((y0, y1), dim=-1).flatten(-2)


def build_doc_causal_mask(input_ids: torch.Tensor, eos_id: int) -> torch.Tensor:
    """Boolean mask [B, 1, T, T] (True = attend). <eos> at t finishes doc; t+1 starts doc+1."""
    B, T = input_ids.shape
    reset_before = torch.zeros((B, T), dtype=torch.bool, device=input_ids.device)
    if T > 1:
        reset_before[:, 1:] = input_ids[:, :-1] == eos_id
    doc_ids = torch.cumsum(reset_before.long(), dim=1)
    idx = torch.arange(T, device=input_ids.device)
    causal = idx.unsqueeze(1) >= idx.unsqueeze(0)  # [T, T]
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)  # [B, T, T]
    return (causal.unsqueeze(0) & same_doc).unsqueeze(1)


class LlamaBlock(nn.Module):
    def __init__(self, d: int, n_h: int, n_kv: int, d_ff: int, L: int) -> None:
        super().__init__()
        self.n_h = n_h
        self.n_kv = n_kv
        self.hd = d // n_h
        kv = n_kv * self.hd
        self.scale = 1.0 / math.sqrt(float(self.hd))

        self.norm1 = RMSNorm(d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, kv, bias=False)
        self.wv = nn.Linear(d, kv, bias=False)
        self.wo = nn.Linear(d, d, bias=False)

        self.norm2 = RMSNorm(d)
        self.w_gate = nn.Linear(d, d_ff, bias=False)
        self.w_up = nn.Linear(d, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d, bias=False)

        proj_std = 1.0 / math.sqrt(d)
        out_std = proj_std / math.sqrt(2.0 * L)
        ff_out_std = (1.0 / math.sqrt(d_ff)) / math.sqrt(2.0 * L)
        for m in (self.wq, self.wk, self.wv, self.w_gate, self.w_up):
            nn.init.normal_(m.weight, std=proj_std)
        nn.init.normal_(self.wo.weight, std=out_std)
        nn.init.normal_(self.w_down.weight, std=ff_out_std)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        h = self.norm1(x)
        q = self.wq(h).view(B, T, self.n_h, self.hd)
        k = self.wk(h).view(B, T, self.n_kv, self.hd)
        v = self.wv(h).view(B, T, self.n_kv, self.hd)

        q = apply_rope(q.float(), cos, sin).transpose(1, 2)
        k = apply_rope(k.float(), cos, sin).transpose(1, 2)
        v = v.float().transpose(1, 2)

        # FP32 SDPA with native GQA for numerical parity & zero T4 FP16 overflow
        with torch.amp.autocast("cuda", enabled=False):
            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=mask,
                dropout_p=0.0,
                is_causal=False,
                scale=self.scale,
                enable_gqa=(self.n_h != self.n_kv),
            )
        out = out.type_as(x).transpose(1, 2).contiguous().view(B, T, d)
        x = x + self.wo(out)

        h2 = self.norm2(x)
        ff = F.silu(self.w_gate(h2)) * self.w_up(h2)
        return x + self.w_down(ff)


class DenseLlama(nn.Module):
    def __init__(self, vocab: int, L: int, d: int, n_h: int, n_kv: int, d_ff: int, seq_len: int, eos_id: int) -> None:
        super().__init__()
        self.vocab = vocab
        self.L = L
        self.d = d
        self.eos_id = eos_id
        hd = d // n_h

        self.emb = nn.Parameter(torch.randn(vocab, d) * (1.0 / math.sqrt(d)))
        self.blocks = nn.ModuleList([LlamaBlock(d, n_h, n_kv, d_ff, L) for _ in range(L)])
        self.norm_final = RMSNorm(d)

        pos = torch.arange(seq_len, dtype=torch.float64)
        p = torch.arange(hd // 2, dtype=torch.float64)
        inv_freq = 10000.0 ** (-2.0 * p / float(hd))
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("rope_cos", torch.cos(freqs).float().view(1, seq_len, 1, hd // 2), persistent=False)
        self.register_buffer("rope_sin", torch.sin(freqs).float().view(1, seq_len, 1, hd // 2), persistent=False)

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        T = input_ids.shape[1]
        x = F.embedding(input_ids, self.emb)
        mask = build_doc_causal_mask(input_ids, self.eos_id)
        cos = self.rope_cos[:, :T]
        sin = self.rope_sin[:, :T]
        for blk in self.blocks:
            x = blk(x, cos, sin, mask)
        return self.norm_final(x)

    def logits(self, x_norm: torch.Tensor) -> torch.Tensor:
        return F.linear(x_norm, self.emb.type_as(x_norm)).float()


def chunked_ce(x_norm: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    xf = x_norm.reshape(-1, x_norm.shape[-1])
    tf = targets.reshape(-1)
    N = xf.shape[0]
    if N <= chunk:
        return F.cross_entropy(F.linear(xf, weight.type_as(xf)).float(), tf)
    tot = xf.new_zeros((), dtype=torch.float32)
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        lg = F.linear(xf[s:e], weight.type_as(xf)).float()
        tot = tot + F.cross_entropy(lg, tf[s:e], reduction="sum")
    return tot / float(N)


def get_lr(step: int, total_steps: int, warmup: int, peak_lr: float, min_lr_ratio: float) -> float:
    if step <= warmup:
        return peak_lr * (step / max(warmup, 1))
    prog = min(1.0, (step - warmup) / max(total_steps - warmup, 1))
    cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def self_test_doc_mask(eos_id: int) -> None:
    ids = torch.tensor([[10, 11, eos_id, 13, 14]], dtype=torch.long)
    mask = build_doc_causal_mask(ids, eos_id)[0, 0].tolist()
    assert all(mask[i][i] for i in range(5)), "Diagonal must be True"
    assert mask[2] == [True, True, True, False, False], f"Bad <eos> row: {mask[2]}"
    assert mask[3] == [False, False, False, True, False], f"Cross-doc leak at 3: {mask[3]}"
    assert mask[4] == [False, False, False, True, True], f"Cross-doc leak at 4: {mask[4]}"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PyTorch 2x T4 DDP Dense Llama Baseline")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--work-dir", default="/kaggle/working")
    p.add_argument("--run-name", default="dense_6m")
    p.add_argument("--L", type=int, default=6)
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-kv-heads", type=int, default=1)
    p.add_argument("--d-ff", type=int, default=256)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--micro-batch", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--steps", type=int, default=22888)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--min-lr-ratio", type=float, default=0.10)
    p.add_argument("--warmup-steps", type=int, default=450)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--seed", type=int, default=12122026)
    p.add_argument("--run-probes", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    if is_ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_r0 = (rank == 0)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True

    os.makedirs(args.work_dir, exist_ok=True)
    metrics_path = os.path.join(args.work_dir, f"{args.run_name}_metrics.jsonl")
    if is_r0 and os.path.exists(metrics_path):
        os.remove(metrics_path)

    data_dir = Path(args.data_dir)
    man = json.loads((data_dir / "DATASET_MANIFEST.json").read_text(encoding="utf-8"))
    vocab = int(man["vocab_size"])
    eos_id = int(man.get("special_tokens", {}).get("<eos>", 1))

    if is_r0:
        self_test_doc_mask(eos_id)
        print(f"[SelfTest] <eos> document-boundary causal mask PASSED", flush=True)

    train_data = np.memmap(str(data_dir / "train_stage1.bin"), dtype="<u2", mode="r")
    val_domains: Dict[str, Dict[str, Any]] = {}
    if is_r0:
        for dom, info in man["domains"].items():
            mm = np.memmap(str(data_dir / info["val_file"]), dtype="<u2", mode="r")
            val_domains[dom] = {
                "batches": deterministic_eval_batches(mm, 16, args.seq_len, args.eval_batches, device),
                "bytes_per_tok": float(info["val_bytes_per_tok"]),
                "weight": float(info["weight"]),
            }

    model = DenseLlama(vocab, args.L, args.d, args.n_heads, args.n_kv_heads, args.d_ff, args.seq_len, eos_id).to(device)
    if is_r0:
        tot = sum(p.numel() for p in model.parameters())
        emb_p = model.emb.numel()
        print(
            f"[Dense] {args.run_name} | L={args.L} d={args.d} h={args.n_heads}/{args.n_kv_heads} d_ff={args.d_ff} | "
            f"TOTAL={tot:,} ({tot/1e6:.2f}M) | emb={emb_p:,} ({emb_p/1e6:.2f}M) | non_emb={tot-emb_p:,} ({(tot-emb_p)/1e6:.2f}M) | "
            f"world={world_size} mb={args.micro_batch} ga={args.grad_accum} toks/step={args.micro_batch*args.grad_accum*args.seq_len*world_size:,}",
            flush=True,
        )

    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(args.beta1, args.beta2), eps=1e-8, fused=(device.type == "cuda"),
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=16384.0, enabled=(device.type == "cuda"))
    ddp_model = DDP(model, device_ids=[local_rank]) if is_ddp else model
    sampler = ShardedWindowSampler(len(train_data), args.seq_len, args.seed, rank, world_size)

    @torch.no_grad()
    def run_eval() -> Tuple[float, Dict[str, float]]:
        model.eval()
        ln2 = math.log(2.0)
        dom_bpb: Dict[str, float] = {}
        agg_nll = 0.0
        agg_bpt = 0.0
        w_sum = 0.0
        for dom, info in val_domains.items():
            nll_s = 0.0
            for xb, yb in info["batches"]:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    xn = model.forward_hidden(xb)
                    lv = chunked_ce(xn, model.emb, yb)
                nll_s += float(lv.item())
            mean_nll = nll_s / len(info["batches"])
            bpt = info["bytes_per_tok"]
            wt = info["weight"]
            dom_bpb[dom] = mean_nll / (ln2 * bpt)
            agg_nll += wt * mean_nll
            agg_bpt += wt * bpt
            w_sum += wt
        model.train()
        agg_bpb = (agg_nll / w_sum) / (ln2 * (agg_bpt / w_sum))
        return agg_bpb, dom_bpb

    toks_per_step = args.micro_batch * args.grad_accum * args.seq_len * world_size
    acc_loss = 0.0
    acc_gnorm = 0.0
    acc_steps = 0
    acc_toks = 0
    best_bpb = float("inf")
    last_tps = 0.0
    t_log = time.perf_counter()

    model.train()
    for step in range(1, args.steps + 1):
        lr_val = get_lr(step, args.steps, args.warmup_steps, args.lr, args.min_lr_ratio)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_val
        optimizer.zero_grad(set_to_none=True)

        step_loss = 0.0
        for mb in range(args.grad_accum):
            starts = sampler.next_starts(args.micro_batch)
            sl = args.seq_len
            x_np = np.stack([np.asarray(train_data[s : s + sl], dtype=np.int64) for s in starts])
            y_np = np.stack([np.asarray(train_data[s + 1 : s + 1 + sl], dtype=np.int64) for s in starts])
            x = torch.from_numpy(x_np).to(device, non_blocking=True)
            y = torch.from_numpy(y_np).to(device, non_blocking=True)

            ctx = ddp_model.no_sync() if (is_ddp and mb < args.grad_accum - 1) else torch.enable_grad()
            with ctx:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    xn = ddp_model.module.forward_hidden(x) if is_ddp else ddp_model.forward_hidden(x)
                    loss = chunked_ce(xn, model.emb, y) / args.grad_accum
                scaler.scale(loss).backward()
            step_loss += float(loss.detach().item())

        scaler.unscale_(optimizer)
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
        scaler.step(optimizer)
        scaler.update()
        if scaler._scale is not None:
            scaler._scale.clamp_(max=32768.0)

        acc_loss += step_loss
        if math.isfinite(gn):
            acc_gnorm += gn
        acc_steps += 1
        acc_toks += toks_per_step

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            if is_r0:
                dt = max(time.perf_counter() - t_log, 1e-6)
                last_tps = acc_toks / dt
                vram = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
                print(
                    f"step {step:5d}/{args.steps} (ep={sampler.epoch} pos={sampler.pos}) | lr={lr_val:.2e} | "
                    f"loss={acc_loss/acc_steps:.4f} | gnorm={acc_gnorm/acc_steps:.2f} | "
                    f"{last_tps:,.0f} tok/s | vram={vram:.2f}G",
                    flush=True,
                )
            acc_loss = 0.0
            acc_gnorm = 0.0
            acc_steps = 0
            acc_toks = 0
            t_log = time.perf_counter()

        if step % args.eval_every == 0 or step == args.steps:
            if is_r0:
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
                    "cutie_bpb": round(float(agg_bpb), 5),
                    "domain_bpb": {d: round(float(b), 5) for d, b in dom_bpb.items()},
                }
                with open(metrics_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
            if is_ddp:
                dist.barrier()

    if is_r0:
        print(f"[Done] {args.run_name} finished {args.steps} steps in {(time.perf_counter()-t0)/60.0:.2f} min | best_agg_bpb={best_bpb:.4f}", flush=True)
        if args.run_probes:
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(str(data_dir / "tokenizer_v08.json"))
            model.eval()
            probes = [
                ("Prose", "Photosynthesis is the process by which", 0.7),
                ("Wiki", "Albert Einstein was a German-born theoretical physicist who", 0.7),
                ("Python", "def fibonacci(n):\n    if n <= 1:\n        return n\n    return", 0.2),
                ("Math", "If a train travels 60 miles per hour for 2 hours, the total distance is", 0.0),
            ]
            print(f"\n=== QUALITATIVE PROBES ({args.run_name}, step {args.steps}) ===", flush=True)
            for tag, pr, temp in probes:
                ids = tok.encode(pr).ids
                gen = list(ids)
                g_rng = torch.Generator().manual_seed(42)
                with torch.no_grad():
                    for _ in range(48):
                        x_t = torch.tensor([gen], dtype=torch.long, device=device)
                        xn = model.forward_hidden(x_t)
                        lg = model.logits(xn[:, -1:, :]).squeeze(0).squeeze(0).cpu()
                        for tid in set(gen[-64:]):
                            lg[tid] = lg[tid] / 1.15 if lg[tid] > 0 else lg[tid] * 1.15
                        if temp <= 0.0:
                            nxt = int(torch.argmax(lg).item())
                        else:
                            prb = torch.softmax(lg / temp, dim=-1)
                            sp, si = torch.sort(prb, descending=True)
                            keep = torch.cumsum(sp, dim=-1) <= 0.9
                            keep[0] = True
                            sp = sp * keep.float()
                            sp = sp / sp.sum()
                            nxt = int(si[int(torch.multinomial(sp, 1, generator=g_rng).item())].item())
                        if nxt == eos_id:
                            break
                        gen.append(nxt)
                print(f"\n[{tag} | temp={temp}] PROMPT: {pr!r}\n  GEN: {tok.decode(gen[len(ids):])!r}", flush=True)

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
