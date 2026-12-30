# Drishiシ v0.9 — Locked Architecture & Execution Spec

> **Model Family:** `GCLM-Compass` (Ultra-Sparse Geometric Context-Lookup Language Model)  
> **Status:** **`[LOCKED]` — Phase 0 Complete (Single Source of Truth)**  
> **Date Locked:** `2026-12-26`  
> **Reuses Corpus/Tokenizer:** `Drishiシ v0.8` Stage-1 (`750,004,891` tokens, `tok_sha256_prefix=2b7543a6221c0c6b`)  
> **Guardrail:** All frozen `v0.4`, `v0.6`, and `v0.8` binaries, scripts, logs, and HF repos stay untouched.

---

## 1. Core Paradigm & Anti-Drift Rejections

### Core Paradigm `[LOCKED]`
- **Pure compute-address & load-on-demand** via frozen orthogonalized Rademacher `HashCompassMemoryBank` (SimHash + EMA `μ`/`τ` balancing).
- **Zero learned router weights**, **zero MoE load-balancing bias hacks**, and **zero data/frequency hardcoding** (no Hot-Core vocabulary frequency tables).
- **Two runtime tiers** from one shared checkpoint: **`Cutie`** and **`Lite`**.

### Explicitly Rejected Drift (Forensic Audit — [Gemini Investigation.md](file:///storage/emulated/0/Download/Gemini%20Investigation.md))
Do **NOT** reintroduce any of the following drifted proposals from the pre-recovery chat:
1. Learned-router MoE (`BalancedSparseFFN` with `router_w`/`router_bias`).
2. Misreading active Attention layer count (`6` Cutie / `4` Lite) as total spine depth `L=6` (locked spine is **`L=12`**).
3. Dropping the `Rotary-Decay` state mixer (locked: **KEEP** on all `12` layers).
4. Shrinking sparse micro-blocks to `n_blocks=128, r=128` (`84M` draft) or referring to `v0.8` as a single `11-bit` bank (`v0.8` is `16×128` `7-bit` SimHash).
5. Impossible `Lite` attention layer placement (e.g., layer `5` absent in `Cutie`).
6. Speculative Decoding (rejected) and Looped Transformer (deferred until after `v0.9`).
7. Unproven `Hot-Core` vocab tables or `1-bit` symmetric KV sketch (`48.5–69.7%` recall).

---

## 2. Locked Architecture (`A1` — `310.37M` Sparse)

| Property | Locked Value | Notes |
| :--- | :--- | :--- |
| Hidden Dim / Spine Depth | **`d=384`, `L=12`** | Deepened from `v0.8` (`d=256, L=6`). |
| Vocabulary / Special Tokens | **`V=16,384`** (`0..7` reserved) | Real `\n` ByteLevel BPE (`tokenizer_v08.json`, `tok_sha256_prefix=2b7543a6221c0c6b`). |
| Embedding / Full LM Head | **Tied** (`emb` / `lm_head`) | `V × d = 6,291,456` params. |
| Tiers | **`Cutie` (`K=8`)**, **`Lite` (`K=2`)** | Single shared checkpoint (`tier-mode cutie-lite`). |
| Sparse Memory Layout (**`A1`**) | **`B=7` (`128` blks/bank), `K_max=8`, `m=32`** | `12 × 8 × 128 = 12,288` micro-blocks (`[128, 2m, d]` per bank = `24,576` params/blk). |
| Routing & Compasses | Frozen orthogonalized Rademacher SimHash | Bit-packed LSB-first (`L × K_max × B × d` bits = `31.5 KiB`). |
| State Mixer | **Rotary-Decay** on **all `L=12` layers** | Tied `λ₀ = λ₁` per RoPE pair (`w_decay[L, d/2]`), FP32 Triton complex-scalar scan, `<eos>` reset. |
| Attention (MQA, `d_h=64`) | **`n_heads=6`, `n_kv_heads=1`** (`kv_dim=64`) | Pre-RMSNorm + QK-Norm + RoPE + `γ_attn=0.1` + `<eos>` doc-boundary mask. |
| `Cutie` Attention Layers (`6`) | **`[1, 3, 5, 7, 9, 11]`** | Full INT8 per-row `wq/wk/wv/wo`. |
| `Lite` Attention Layers (`4`) | **`[1, 5, 9, 11]`** | Valid strict subset of `Cutie` attention layers. |
| Attention Quantization | **Per-row symmetric INT8 (`--attn-int8`)** | **Mandatory** in `DRSH v6` (see `v0.8` INT4 routing-cascade finding in [DEVLOG_v0.8.md](file:///data/data/com.termux/files/home/drishi/docs/v0.8/DEVLOG_v0.8.md)). |

---

## 3. Locked On-Demand Algorithms

### 3.1 Prefix-Split (Matryoshka) On-Demand LM Head
Zero data/frequency hardcoding. Nested prefix dims inside the single tied `d=384` embedding matrix:
- **Coarse Prefix (`Cutie`):** **`c_cutie = 128`**, shortlist **`M_cutie = 512`**
- **Coarse Prefix (`Lite`):** **`c_lite = 64`** (nested prefix `0..64 ⊂ 0..128`), shortlist **`M_lite = 256`**
- **Offline Storage:**
  - Prefix `0..128` (`V × 128`): block-64 **RHT-INT4** (`gs=64`, FP16 scales) — covers **both** `Lite` (`0..64`) and `Cutie` (`0..128`) with zero duplication.
  - Tail `128..384` (`V × 256`): **per-row symmetric INT8** (FP32 row scale).
  - For `Lite` fine rescoring on its `M_lite=256` shortlist rows, read dims `64..128` from the prefix slab + `128..384` from the INT8 tail (`~294 B/row` total vs `~324 B/row` if duplicated as INT8).
  - For `Cutie` fine rescoring on its `M_cutie=512` shortlist rows, read dims `128..384` from the INT8 tail (`~260 B/row`).
- **Training Loss Weights & Scaling:**
  - `γ(c) = sqrt(d / c)` (`γ(128) = sqrt(3) ≈ 1.7321`, `γ(64) = sqrt(6) ≈ 2.4495`)
  - **`lam_cutie = 0.08`** (prefix `c=128` CE on `Cutie` pass)
  - **`lam_lite_on_cutie = 0.05`** (prefix `c=64` CE on `Cutie` pass)
  - **`lam_lite = 0.10`** (prefix `c=64` CE on `Lite` pass)
  - Exact softmax full-vocab logits during training (clean gradients + Matryoshka auxiliary pressure); sparse shortlist used at eval audit and `DRSH v6` inference.

### 3.2 Per-Token 2-Bit Hadamard-Sketch On-Demand KV-Cache
- **No block chunking, no centroids.** Every token in an attention layer writes:
  - **2-bit Lloyd-Max Gaussian post-RoPE RHT sketch:** **`18 B/tok/layer`** (verified `r=0.9498`, `97–100%` needle recall at `SNR >= 0.60` in Phase 1 math test).
  - **Exact FP16 `(K, V)` cache:** `2 × d_h × 2 = 256 B/tok/layer`.
- **Fetch Budget:** **`W_loc = 64`** (always-read local sliding window) + **`K_fetch = 64`** (top-K non-local tokens retrieved on demand from the 2-bit RHT sketch).
- **Training vs Inference Policy:**
  - **Train:** Exact doc-masked **FP32 SDPA** (`enable_gqa=True`, `seq_len=1,024`, zero cross-`<eos>` leak).
  - **Eval / Inference:** Enable 2-bit RHT KV first as a drop-in module, measuring exact recall & BPB delta vs dense FP32/FP16 attention before deciding whether any training-time sketch exposure is ever needed.

---

## 4. Exact Verified Parameters, File Size & Bandwidth Math

All values computed directly from the `DrishiV4` / `v0.9` tensor layout (`b_int4 = 0.5 + 2/64 = 0.53125 B/param`, `b_int8_row = 1.0 + 4/dim B/param`):

### 4.1 Parameter Breakdown
| Component | Shape / Formula | Params | Active (`Cutie`) | Active (`Lite`) |
| :--- | :--- | ---: | ---: | ---: |
| Tied Emb / Full LM Head | `16,384 × 384` | `6,291,456` | *(emb row + prefix/tail)* | *(emb row + prefix/tail)* |
| Sparse Micro-Blocks (`A1`) | `12 × 8 × 128 × (2 × 32 × 384)` | `301,989,888` | `2,359,296` (`96` blks) | `589,824` (`24` blks) |
| MQA Attention (`wq,wk,wv,wo` + norms) | `6 × (2d² + 2d·64 + 2d + 2·64)` | `2,069,760` | `2,069,760` (`6L`) | `1,379,840` (`4L`) |
| Rotary-Decay + gates + `γ` + `norm_final` | `12 × (d/2 + 3d) + d` | `16,512` | `16,512` | `16,512` |
| **Total Model Params** | — | **`310,367,616` (`310.37M`)** | **`4.45M` non-emb** | **`1.99M` non-emb** |

### 4.2 Estimated `DRSH v6` File Size
| Section | Quantization | Size |
| :--- | :--- | ---: |
| Sparse Micro-Blocks (`301.99M`) | INT4 `gs=64` (FP16 scale) | `160.43 MB` (`153.00 MiB`) |
| Tied Emb / Matryoshka Head (`c=128` + tail `256`) | RHT-INT4 `gs=64` + per-row INT8 | `5.37 MB` (`5.12 MiB`) |
| MQA Attention (`6` layers) | Per-row INT8 (`wq,wk,wv,wo`) + FP32 norms | `2.11 MB` (`2.01 MiB`) |
| Compasses (`L×K_max×B×d` bits) | LSB-first bit-packed `±1` | `31.5 KiB` |
| Rotary-Decay, `μ`, `τ`, norms, header | FP32 (aligned) | `~85.1 KiB` |
| **Estimated Total (`DRSH v6`)** | — | **`~168.03 MB` (`~160.25 MiB`)** |

### 4.3 Per-Token RAM Read Budget (Upper Bound, FP32 Misc)
| Component | `Cutie` (`K=8, 6L, c=128, M=512`) | `Lite` (`K=2, 4L, c=64, M=256`) |
| :--- | ---: | ---: |
| Active sparse micro-blocks (INT4 `gs=64`) | `1,224.0 KiB` | `306.0 KiB` |
| Active MQA attention (per-row INT8 + norms) | `2,058.0 KiB` | `1,372.0 KiB` |
| Prefix-Split LM head (RHT-INT4 slab + INT8 tail) | `1,218.0 KiB` | `625.0 KiB` *(or `~617 KiB` w/ shared slab)* |
| RHT KV Cache **`@T=1,024`** (`18 B` sketch + `128` FP16) | `300.0 KiB` | `200.0 KiB` |
| Misc (Rotary-Decay, `μ`/`τ`, compass, emb row, RoPE) | `118.4 KiB` | `92.9 KiB` |
| **Total `@T=1,024`** | **`~4,918.4 KiB` (`4.80 MiB/tok`)** | **`~2,595.9 KiB` (`2.54 MiB/tok`)** |
| **Total `@T=8,192`** | **`~5,674.4 KiB` (`5.54 MiB/tok`)** | **`~3,099.9 KiB` (`3.03 MiB/tok`)** |

*(Notes: Earlier `[p. 7]` PDF `~401 KB/tok` counted LM head only at `d=256, c=32`; earlier `[p. 50]` `~4,132 KiB/tok` was the rejected `84M L=6` draft without Rotary-Decay.)*

---

## 5. Dataset, Tokenizer & Proven 0-Skip Training Recipe

### Dataset (`cloak121210/drishi-v0-8-stage-1-dataset-build` — exact verified manifest)
- **Train:** `train_stage1.bin` — **`750,004,891` tokens** (`822,384` docs, `1,500,009,782` B, `train_bpt = 4.1288`, `val_train_hash_overlap = 0`):
  - `fineweb`: `337,500,141` (`45.0%`) | `cosmopedia`: `225,000,693` (`30.0%`) | `code`: `90,001,704` (`12.0%`) | `math`: `60,000,285` (`8.0%`) | `wiki`: `37,502,068` (`5.0%`)
- **Val:** `val_stage1.bin` — **`1,905,271` tokens** (`2,109` docs, `val_weighted_bpt = 4.1096`), 5 per-domain rulers (`~380k–384k` tokens each).
- **Special tokens (`0..7`):** `<pad>=0, <eos>=1, <user>=2, <bot>=3, <sys>=4, <|rsv1|>=5, <|rsv2|>=6, <|rsv3|>=7`.

### Training Hyperparameters (Carried Over from Proven 0-Skip `v0.8`)
- **Global Batch & Horizon:** `seq_len=1,024`, `global_batch=32` (`32,768 tok/step`), **`22,888` steps** (`~750M` tokens, 1 full deterministic pass).
  - Adjust `micro_batch × grad_accum × 2 GPUs = 32` to fit `<= 12–13 GiB/GPU` on Tesla T4 (measure exact optimal split in Phase 2 `Step 100` check).
- **LR Schedule:** Peak **`1.2e-3`** → cosine decay to **`1.2e-4`**, linear **`warmup=450`** steps (anchored to full `22,888`-step horizon across chunks).
- **Optimizer & Weight Decay:** `AdamW(fused=True)` if available, **`wd=0.05`** on 2D+ matrices only; **`wd=0.0`** on RMSNorms, biases, **`w_decay`**, **`b_gate`**, and **`gamma`**.
- **Precision & Safety:**
  - `GradScaler` init **`16384`**, max cap **`32768`**.
  - **FP32 SDPA** (`enable_gqa=True`) inside `autocast("cuda", enabled=False)`.
  - `_TritonSparseBankFn` with dynamic zero-sync GPU `go_scale` (`max/8.0`, clamped `>=1.0`, kept `1.0` on non-finite) and **FP32 `dpre`/`gx`/`DU`/`DVT`**.
  - Synced `gnorm_finite` (`MIN` all-reduce), per-rank CUDA RNG save/restore, `best_train_cutie` persistence, Rank-0 eval/save error broadcast, synced circuit breakers, `--max-runtime-minutes 660`.
- **Routing Balance & Schedule:**
  - Nullspace-proof standardized soft SimHash **`--bit-balance-weight 0.05`** (`--iso-weight 0.0`).
  - EMA stats `mu`/`tau` frozen at **80%** (**`step 18,310`**); steady `--stats-ema 0.02`.
  - `--tier-mode cutie-lite --tier-schedule fast-pretrain --tier2-prob 0.25 --fast-pretrain-frac 0.80` (with Matryoshka losses active on both passes).
- **Runtime / Quota:** Kaggle `2× Tesla T4`, private kernels/datasets only. Fresh quota verified: **`GPU 30.00h / 30.00h`** (resets `2027-01-02T00:00:00+00:00`).

---

## 6. Verification Gates & Verified Comparison Rulers

All baseline numbers below were read directly from local verified `.jsonl` logs (`stage1_metrics.jsonl`, `dense_6m_metrics.jsonl`, `dense_25m_metrics.jsonl`):

| Model | Params (non-emb / total) | Step `8,000` Agg BPB | Step `9,000` Agg BPB | Step `22,888` Final BPB | FineWeb | Cosmo | Code | Math | Wiki |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Dense-6M` (Llama, T4) | `2.17M` / `6.36M` | `1.3317` | `1.3214` | **`1.2352`** | `1.3868` | `0.9904` | `1.1705` | `1.4076` | `1.4406` |
| `Drishi v0.8 Cutie` (`K=16`) | `~2.4M` / `206.92M` | `1.2917` | `1.2799` | **`1.2071`** | `1.3666` | `0.9518` | `1.1475` | `1.3724` | `1.4136` |
| `Drishi v0.8 Lite` (`K=2`) | `~0.9M` / `206.92M` | `1.5627` | `1.5430` | **`1.4311`** | `1.5622` | `1.1984` | `1.4157` | `1.6099` | `1.6466` |
| `Dense-25M` (Llama, T4) | `16.33M` / `24.71M` | `1.2049` | `1.1910` | **`1.0813`** | `1.2453` | `0.8299` | `0.9962` | `1.2354` | `1.2761` |

*(Target for `Drishiシ v0.9 Cutie`: decisively widen the win over `Drishi v0.8 Cutie` (`1.2071`) and `Dense-6M` (`1.2352`), closing aggressively toward `Dense-25M` (`1.0813`) while keeping pure Hash-Compass on-demand reads.)*

---

## 7. `DRSH v6` Binary Format & Phase 0–5 Roadmap

### `DRSH v6` Header Additions (Plan — Read-Only Compat for `v4`/`v5`)
- Keep magic `DRSH`, bump version `6`, retain `128+` byte 64-byte-aligned header carrying:
  - `tok_sha256_prefix` (`2b7543a6221c0c6b`), `d=384, L=12, K_max=8, K_lite=2, B=7, m=32`,
  - Cutie/Lite attention layer bitmasks (`[1,3,5,7,9,11]` and `[1,5,9,11]`) + mandatory `FLAG_ATTN_INT8`,
  - Matryoshka head metadata (`c_lite=64, c_cutie=128, M_lite=256, M_cutie=512`, RHT sign seed / block-64 offsets, tail INT8 offsets),
  - 2-bit Lloyd-Max RHT KV metadata (`W_loc=64, K_fetch=64`, codebook, RHT seed, `18 B/tok/layer`),
  - `DPR6` parity dump format covering both tiers + sparse head + RHT KV.

### Execution Phases
- **Phase 0 — Lock Spec `[DONE]`:** This file (`drishi/docs/v0.9/SPEC_v0.9.md`).
- **Phase 1 — Build & Unit-Verify (`model_v09.py`, `train_v09.py`, `test_torch_v09.py`):**
  - Clean `v0.9` modules reusing `v0.8`'s proven Triton rotary scan, dynamic-`go_scale` FP32-grad sparse bank, `compute_bit_balance_loss`, and synced DDP/GradScaler guards.
  - Add: `L=12, d=384`, tier-gated MQA (`[1,3,5,7,9,11]` / `[1,5,9,11]`), Matryoshka prefix losses, offline block-64 RHT-INT4 + INT8 tail packer, and 2-bit Lloyd-Max RHT KV eval module.
  - Pass full GPU test suite on Kaggle 2× T4: scan/SDPA/bank parity, `131,072×` hot-bucket backward, upstream-`inf` propagation, `cutie-lite` DDP sync, and `Chunk 1 → Chunk 2` deterministic resume.
- **Phase 2 — `Step 100` Sanity Gate (Kaggle 2× T4):**
  - Verify exact `micro_batch × grad_accum`, `tok/s`, peak VRAM (`<= 12–13 GiB/GPU`), `dead=0`, `skip=0`, `ent%`, `max%`, `aux=` balance loss, Matryoshka prefix CE norms, and finite grads across both tiers.
  - Run early **Prefix-Split Head Recall Audit** & **2-bit RHT KV Needle Audit**.
- **Phase 3 — `Step 8,000` Proxy Eval Gate:**
  - Compare directly against `Dense-6M (1.3317)`, `Drishi v0.8 Cutie (1.2917)` / `Lite (1.5627)`, and `Dense-25M (1.2049)`.
  - Explicit go/no-go check on routing health (`dead=0`, `max%`, `skip=0`) and scaling trajectory before committing remaining GPU hours.
- **Phase 4 — Full Run to `Step 22,888` (`750M` Tokens):**
  - Resume cleanly from `Step 8,000 → 22,888` (`mu`/`tau` frozen at `18,310`), logging per-domain `stage1_metrics.jsonl` for direct overlay against `v0.8`, `Dense-6M`, and `Dense-25M`.
- **Phase 5 — `DRSH v6` Export, ARM64 Runtime & Release:**
  - Export with INT4 `gs=64` blocks + `--attn-int8` + RHT-INT4/INT8 Matryoshka head + 2-bit RHT KV metadata.
  - Run CPU quantization-delta matrix (`FP32` vs `DRSH v6`, Cutie & Lite, per-layer `flip%`, Prefix-Split head recall vs exact, 2-bit RHT KV recall vs dense).
  - Add ARM64 NEON kernels for RHT-INT4 coarse slab & 2-bit RHT KV sketch in C++, pass strict `DPR6` parity (`idx_mismatch == 0`), benchmark warm & live ARM64 `tok/s` + `KB/tok`, write `DEVLOG_v0.9.md`, and push to HF.

---

## 8. Non-Negotiable Guardrails
- Never overwrite frozen local baselines (`drishi_v04_int4.drishi`, `drishi_v06.drishi`, `drishi_v06_e1_baseline.drishi`, `drishi_v08_stage1.drishi`, `parity_*.bin`, `drishi/v4/data/*`, `drishi/v4/data_v08/*`) or existing HF repos/folders.
- Never hardcode or print `HF_TOKEN` or Kaggle credentials; keep all Kaggle datasets/kernels `is_private: true`.
- Respect Termux disk limits (~4.7 GB free): never download `.bin` or `.pt` checkpoints locally — only logs, JSON metrics, manifests, and final quantized `.drishi` binaries.
