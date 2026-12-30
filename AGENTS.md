# AGENTS.md — Drishiシ (`GCLM-Compass`) Engineering Guide

This file is the single source of truth for AI coding agents and contributors working in `Drishiシ`. Read this before modifying any model, trainer, exporter, or C++ runtime code.

---

## 1. Repository Map & Ownership

| Directory | Generation | Purpose | Status |
| :--- | :--- | :--- | :--- |
| `v9/` | `v0.9` (`A1` `310M` & `Cutie-50M`) | Latest `GCLM-Compass` model, `bmm_dyn` trainer, SFT builder, `DRSH v6` exporter, C++20 NEON runtime (`FLAG_EMB_INT8`, 2-bit RHT KV, Matryoshka head) | **Active** |
| `v4/` | `v0.4` / `v0.6` / `v0.8` | Frozen earlier generations (`DRSH v4/v5`), Triton kernels, `750M` corpus builder, `tokenizer_v08.json`, iso-data Dense baselines (`v4/baselines/`) | **Frozen reference** (do not break backward compatibility) |
| `trainer/` | `v0.1` | Original pure-C++ byte-level trainer, forward/backward headers, `grad_check`, `parity_dump` | Frozen archive |
| `infer/` | `v0.1` | Original Python `mmap` reference inference | Frozen archive |
| `docs/` | `v0.8`, `v0.9` | Locked specs (`SPEC_v0.9.md`), devlogs, SVG charts | Update when shipping milestones |

---

## 2. Hard Guardrails

1. **Never commit large binaries or secrets.** `.drishi` weights, `.pt`/`.pth` checkpoints, `parity*.bin`, compiled executables, raw `.bin`/`.npy` datasets, `.cache/`, and tokens (`HF_TOKEN`, `kaggle.json`, `.env`) are `.gitignore`d and must stay out of Git. Pretrained binaries belong on Hugging Face (`Cloak121210/Drishi_*`).
2. **Never break backward compatibility** of older `.drishi` formats (`DRSH v4`, `DRSH v5`, `DRSH v6`). Whenever adding a header flag (e.g., `FLAG_EMB_INT8 = 1 << 2`), preserve legacy code paths and verify existing binaries still pass parity.
3. **Do not silently alter frozen `v0.4` / `v0.6` / `v0.8` scripts or specs.** Put new experiments or versions in a new versioned directory/flag rather than overwriting historical baselines.
4. **Never confuse `GCLM-Compass` with MoE.** Routing uses **frozen orthogonalized Rademacher SimHash compasses** + EMA `μ`/`τ` balancing — zero learned router weights, zero router bias hacks, zero frequency-hardcoded vocabulary tables.

---

## 3. Core Mathematical & Numerical Invariants

All of the following were discovered via real bugs/audits and eliminated overflow skips across `74,743` consecutive training steps:

1. **FP16 Overflow Protection (Sparse Banks):**
   - Under `GradScaler` (`init=16384`, `max_cap=32768`), keep `dU`/`dVT` accumulators in **FP32**.
   - In `_FastBucketBankFn` (`bmm_dyn`, `v9/model_v09.py`) and `_TritonSparseBankFn` (`v4/model_v4.py`), use dynamic `go_scale` and multiply it back **exactly once** on FP32 output grads.
   - **Never swallow upstream `Inf`/`NaN`:** always preserve non-finite gradients so `GradScaler` catches and skips the step.
2. **Nullspace-Proof Cross-Bit Decorrelation:**
   - Because `K_max * B < d`, unnormalized covariance of SimHash bits allows activations to collapse into the compass nullspace (`dots → 0`).
   - Always standardize centered soft-bits (`z_c / (z_c.std(dim=0, keepdim=True) + 1e-4)`) before penalizing off-diagonal correlation.
3. **Weight Decay Exclusions:**
   - Apply `wd` only to 2D+ weight matrices. Exclude biases, RMSNorm gains, `w_decay`, `b_gate`, and `gamma` from weight decay (decaying `w_decay` silently shrinks Rotary-Decay memory!).
4. **DDP + `GradScaler` Sync Discipline:**
   - Exact order: `backward` → coalesced `all_reduce` → `scaler.unscale_` → `clip_grad_norm_` → `scaler.step` → `scaler.update` → `update_ema_stats`.
   - Sync `found_inf` / finite flags across all DDP ranks before branching on skip/abort/EMA updates so ranks never hang inside NCCL collectives.
   - Skip `update_ema_stats()` and `latest_resume.pt` writes on non-finite steps.
5. **SimHash Quantization-Cascade Rule:**
   - Early-layer noise flips SimHash routing decisions and cascades downstream.
   - `v0.8` (`DRSH v5`): always export with `--attn-int8` (per-row INT8 `wq/wk/wv/wo`).
   - `v0.9` (`DRSH v6`): use `--emb-int8` (`FLAG_EMB_INT8`) on compact models (`Cutie-50M`) to cut `L0` SimHash flips `7×` (`14.7% → 2.1%`).
6. **Document Boundary Masking:**
   - Both `LocalMQAAttention` and Rotary-Decay scans must reset/mask strictly at `<eos>` (token ID `1` in `tokenizer_v08.json`) so zero cross-document context leaks.
7. **Tokenizer Integrity:**
   - `tokenizer_v08.json` (`V=16,384`, real `\n`, `0..7` reserved specials: `<pad>=0, <eos>=1, <user>=2, <bot>=3, <sys>=4`).
   - Never rename or reorder special IDs without rebuilding datasets and updating `tok_sha256_prefix` (`2b7543a6221c0c6b` LE64 in DRSH headers).

---

## 4. Build, Run & Verification Commands

### Compile C++20 Inference Runtime
```bash
# v0.9 (ARM64 w/ dotprod)
clang++ -std=c++20 -O3 -march=armv8.2-a+dotprod+fp16 -pthread -Wall -Wextra \
  -o v9/drishi_v09 v9/drishi_v09.cpp

# v0.4 / v0.6 / v0.8 (ARM64 w/ dotprod)
clang++ -std=c++20 -O3 -march=armv8.2-a+dotprod+fp16 -pthread -Wall -Wextra \
  -o v4/drishi_v4 v4/drishi_v4.cpp
```
*(Expect **`0` compiler warnings** under `-Wall -Wextra`.)*

### Parity Check (`DPR6` / `DPR4`)
```bash
./v9/drishi_v09 --model <path/to/model.drishi> --parity <path/to/parity.bin>
```
Requirements after any runtime/exporter change:
- `idx_mismatch == 0` across every layer, token, and tier.
- Keep `F32` max error tight (existing `v0.9 A1`: `<= 6.02e-5`; `Cutie-50M`: `<= 1.99e-4` with `idx_mismatch=0`).
- Verify `HYB` (quantized Q8 head) passes with `idx_mismatch == 0`.

### Python Syntax & Test Suites
```bash
# Syntax check
python3 -m py_compile v9/*.py v4/*.py v4/baselines/*.py

# Local CPU regression tests (no GPU needed)
python3 v4/test_local_v4.py

# GPU unit & stress tests (run on CUDA + Triton before any multi-hour training job)
python3 v4/test_torch_v4.py
python3 v9/test_torch_v09.py
```

### Training Defaults & Circuit Breakers
- Always run extreme-scale (`131,072×`), hot-bucket (`2,048` toks), upstream-`Inf`, and `<eos>` masking stress tests before spending GPU quota.
- Keep synced circuit breakers enabled (`NaN/Inf` loss, consecutive `GradScaler` skips, sustained routing collapse, wall-clock guard before session limit).

---

## 5. Conventions

- **Inference defaults:** `v9/chat_v09.py` uses `llama.cpp` default sampling (`temp=0.8, top_k=40, top_p=0.95, rep_penalty=1.0`).
- **Mobile threading:** On Android big.LITTLE ARM64 CPUs, `T=2` (SpinPool) consistently outperforms `T=4` for compact models due to zero little-core straggler stalls.
- **Metrics honesty:** Report exact numbers straight from JSONL logs; disclose approximations clearly (e.g., `4.0 B/tok` fallback on `Cutie-50M` SFT val BPB, or `CUTIE F32 1.593e-04` parity delta).
