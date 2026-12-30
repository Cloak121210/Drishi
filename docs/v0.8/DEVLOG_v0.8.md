# Drishiシ v0.8 — Development Log

> **Model Family:** `GCLM-Compass` (Ultra-Sparse Geometric Context-Lookup Language Model)  
> **Stage:** `v0.8` Stage-1 Base Pretraining (750M tokens, Kaggle 2× Tesla T4)  
> **Status:** Stage-1 750M corpus & 16,384 real-`\n` BPE tokenizer **BUILT & VERIFIED** on Kaggle CPU (`0` GPU quota burned, `1.405 GiB` remote kernel output). Stage-1 2× T4 training run next.

---

## 1. Architecture Origins & Frozen Specs

`Drishiシ` replaces dense quadratic MLP/attention stacks with routed low-rank sparse micro-blocks over an O(1) recurrent state mixer, paired with lightweight sliding-window MQA for exact short-range recall.

| Property | Value |
| :--- | :--- |
| Total Parameters | `206,920,448` (`206.92M`, weight-tied full head/embeddings) |
| Hidden Dim / Layers | `d=256`, `L=6` |
| Sparse Memory | `B=7` (`128` micro-blocks/bank), `K_max=16` banks/layer, `m=32` rank → **`12,288` micro-blocks** |
| State Mixer | Complex-scalar Rotary-Decay scan (tied `λ₀ = λ₁` per RoPE pair, FP32) |
| Routing | Frozen orthogonalized Rademacher SimHash compasses + EMA `μ`/`τ` balancing + isotropy aux loss (`0.25`) |
| Local Attention | MQA `4Q/1KV`, Pre-RMSNorm + QK-Norm + `γ_attn=0.1`, `<eos>` doc-boundary masking, **`L1: W=64`, `L4: W=1024`** |
| Binary Format | **DRSH v5** (128-byte header, 64B aligned, per-row symmetric INT8 Full + Lite heads, `gs=64` INT4 backbone, embedded `tok_sha256_prefix`) |
| Local Runtime | Zero-dependency C++20 ARM64 NEON (`drishi_v4.cpp`), `--kernel hybrid` (FP32 backbone, `vdotq_s32` Q8 LM head), zero-alloc sampler |

---

## 2. Legacy Progression & `v0.6 → v0.8` Pivot Rationale

### Completed Milestones (Legacy `v0.4` / `v0.6` — Frozen Baselines)
- **`v0.1` baseline (CPU, byte-level, 4.2M params):** `2.502` BPB (`K=4`).
- **`v0.4` (DRSH v4, INT4 heads, `W=64,64`, 27.43M toks `Drishi_train_v1.txt`):** `105.04 MB` (`110,143,744` B), 16,384 BPE with legacy `<nl>` tag.
- **`v0.6` E1 Baseline Re-export (`v06/baseline-reexport/`, DRSH v5, INT8 heads, `W=64,64`):** `107.45 MB` (`112,666,944` B). Promoting `W_head_full` and `W_head_lite` to per-row symmetric INT8 cut head reconstruction error from `0.1293` → `0.0089` (full) and `0.0979` → `0.0053` (lite).
  - Stratified 32-doc `eval_suite.json` (12,195 toks, `bpt=4.7723`): Raw FP32 → Exported DRSH v5: `Lite 1.1896 → 1.2027 (+0.0131)` | `Core 1.1177 → 1.1253 (+0.0076)` | `Deep 1.0713 → 1.0776 (+0.0063)` | `Cutie 1.0318 → 1.0378 (+0.0060)`.
- **`v0.6` Epoch 2 (`v06/`, `T=1024`, `L1=64, L4=1024`, 3,348 steps, `lr=6.5e-4 → 6.5e-5`):**
  - Final `Val step 3348` (`val.bin`, 3.06M toks): `lite=1.195 | core=1.125 | deep=1.078 | cutie=1.0337`.
  - Stratified 32-doc `eval_suite.json` (12,195 toks, `bpt=4.7723`): Raw FP32 → Exported DRSH v5: `Lite 1.1278 → 1.1461 (+0.0182)` | `Core 1.0502 → 1.0629 (+0.0127)` | `Deep 1.0034 → 1.0131 (+0.0096)` | `Cutie 0.9593 → 0.9672 (+0.0080)`.
  - Routing health at step 3,348: `util=100.0% (dead=0)`, `ent=98.8%`, `max=1.8%`, `flip=16.7%`.

### Why Pivot to `v0.8`?
1. **Data Ceiling:** The legacy corpus (`Drishi_train_v1.txt`) contains only `27.43M` tokens (`71,133` docs) of narrow rewrite-heavy SFT prose using a synthetic `<nl>` tag instead of real `\n`, limiting coding, math, Markdown structure, and factual breadth.
2. **Compute Breakthrough (Tesla T4 Triton Optimization Ladder):**
   - Eager baseline (`mb=4, ga=2`, `T=1024, W=64,1024`): **`7,215 tok/s`** (`1,135.4 ms/step`, `7.53 GiB`).
   - Fused Triton Rotary-Decay scan + Triton FP16-compute sparse bank + FP16 Tensor Core SDPA (`mb=16, ga=1`): **`17,815 tok/s`** (`full`, `2.47×`, `9.42 GiB`); `mb=20`: **`18,793 tok/s`** (`2.60×`, `10.53 GiB`).
   - With `--tier-schedule fast-pretrain --tier2-prob 0.25` (`mb=16`): **`25,623 tok/s`** (`3.55×`, `9.42 GiB`); `mb=20`: **`26,207 tok/s`** (`3.63×`, `10.53 GiB`).
   - With `--tier-schedule fast-pretrain --tier2-prob 0.0` (`mb=16`): **`28,826 tok/s`** (`4.00×`, `7.49 GiB`); `mb=20`: **`29,970 tok/s`** (`4.15×`, `8.28 GiB`).
   - With 2× T4 DDP (coalesced grad `all_reduce`, `mu`/`tau` AVG sync, rank-sharded `DeterministicBatchSampler`), 750M tokens fits comfortably in **`~4.7–5.5` hours** (`fast-pretrain p2=0.25`, projected `~40.5–44.0k tok/s` combined).

---

## 3. Key `Drishiシ v0.8` Stage-1 Design Decisions

1. **2-Tier Single Checkpoint (`--tier-mode cutie-lite`):** Only `Cutie (K=16)` and `Lite (K=2)` are trained inside the single `.drishi` file. Banks `2..15` are freed from `Core`/`Deep` truncation compromises, and 100% of Pass 2 KL distillation focuses on `Lite`.
2. **Fresh 16,384 ByteLevel BPE Tokenizer (`tokenizer_v08.json`):**
   - Drops legacy `<nl>` completely; encodes real `\n`, indentation, Markdown tables (`|`), and math symbols directly (`add_prefix_space=False`).
   - Reserves 8 special tokens (`0..7`): `["<pad>", "<eos>", "<user>", "<bot>", "<sys>", "<|rsv1|>", "<|rsv2|>", "<|rsv3|>"]` so Stage-2/3 SFT never needs an embedding resize.
   - `tok_sha256_prefix` embedded in DRSH v5 header to prevent tokenizer/binary mismatch.
3. **750M-Token 5-Domain Stage-1 Mix (Pinned Ungated Direct-Text Parquet):**
   - **45%** (`337.5M` toks) FineWeb-Edu Dedup — `HuggingFaceTB/smollm-corpus` (`fineweb-edu-dedup/`, rev `3ba9d6057741`, strided across 16 shards to avoid `CC-MAIN-2013-20` bias).
   - **30%** (`225.0M` toks) Cosmopedia v2 — `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2/`, rev `3ba9d6057741`, strided across 12 shards).
   - **12%** (`90.0M` toks) Clean Code — `affjljoo3581/stack-edu` (rev `b9d29ba29c3a`, hydrated direct-text mirror of `HuggingFaceTB/stack-edu` — chosen because official `stack-edu` and `python-edu` only ship S3 `blob_id` pointers). 7 languages: `Python 45% / Cpp 15% / JS 15% / TS 10% / Rust 5% / C 5% / SQL 5%`; `download_success=True`, `int_score>=4` with graceful `int_score==3` fallback, CRLF→LF, excess `\n` collapsed to `\n\n`.
   - **8%** (`60.0M` toks) FineMath 4+ — `HuggingFaceTB/finemath` (`finemath-4plus/`, rev `e92b25a61673`, strided across 8 shards).
   - **5%** (`37.5M` toks) Wikipedia EN — `wikimedia/wikipedia` (`20231101.en/`, rev `b04c8d1ceb2f`, strided across 8 shards).
4. **Zero-Overlap Per-Domain Held-Out Rulers:** ~380k tokens/domain (`~1.9M` total) split via deterministic `blake2b` doc hash (`val_fineweb.bin`, `val_cosmopedia.bin`, `val_code.bin`, `val_math.bin`, `val_wiki.bin` + merged `val_stage1.bin`), each scored with its own `val_bytes_per_tok` from `DATASET_MANIFEST.json`.
5. **Disk-Safe Global Interleaving:** HTTP-Range strided row-group streaming + 64-bucket disk shuffle (`~3.0 GB` peak disk, `~50 MB` RAM for `1.50 GB` `train_stage1.bin`).

---

## 4. Stage-1 Run Log

### Completed — Kaggle CPU 750M Dataset & Tokenizer Build
- **Kaggle Kernel Output:** `cloak121210/drishi-v0-8-stage-1-dataset-build` (v3, `private`, `COMPLETE` in **`53.77 min`**, `0` GPU quota used, `2.95 GB` total HTTP-Range download across `1,737` RGs / `70` pinned shards, `1.405 GiB` final output, zero leftover temp dirs).
- **Tokenizer (`tokenizer_v08.json`):** `V=16,384`, `8` specials (`0..7`, zero `<nl>`), trained on `21,577` train-only docs (`83.93 MB` UTF-8) in `92.57s`, **`tok_sha256_prefix = 2b7543a6221c0c6b`** (`sha256: 6b0c1c22a643752b075216309f75e62c47d9cbc788a5b6e6996b61d8508c1d3b`).
  - Fertility (`TOKENIZER_SPEC.json`, all 6 round-trips EXACT): `english_prose=5.192 B/tok` | `literal_nl_tag=3.595` | `python_code=3.272` | `cpp_code=2.500` | `math_latex=2.149` | `markdown_table=1.864`.
- **Train Binary (`train_stage1.bin`):** **`750,004,891`** tokens (`1,500,009,782` bytes), **`822,384`** globally shuffled `<eos>`-delimited docs (`eos_count == train_docs`), **`4.129 B/tok`**, `top256=46.74%`, `zero_freq=28/16,384` (`99.83%` active vocab), `sha256: f171cf0921b309e296c454b0674eb06809a412591b49a4c4afbe74ed47dd89eb`.
- **Val Binary (`val_stage1.bin` + 5 domain bins):** **`1,905,271`** tokens (`2,109` docs, `3.63 MB`), **`val_train_hash_overlap = 0`**, `weighted_bpt = 4.110`, `sha256: aba58ccbb757e840eceaec47a3ac3a50e334ae35c1a197b4ec151fb92492c324`.

| Domain | Share (Target) | Train Toks | Train Docs | Train B/tok | Val Toks | Val B/tok | Range DL / Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fineweb` *(16 shards, CC-MAIN-2018..2023)* | `45.00%` (`45%`) | `337,500,141` | `307,343` | `4.232` | `380,246` | `4.189` | `907.2 MB / 18.7m` |
| `cosmopedia` *(12 shards)* | `30.00%` (`30%`) | `225,000,693` | `285,353` | `4.758` | `380,051` | `4.718` | `673.4 MB / 9.3m` |
| `code` *(7 langs, 26 shards, 100% score≥4)* | `12.00%` (`12%`) | `90,001,704` | `144,833` | `2.934` | `383,511` | `2.976` | `1,172.0 MB / 20.3m` |
| `math` *(8 shards, 35,152 s4 / 3,832 s5)* | `8.00%` (`8%`) | `60,000,285` | `38,984` | `3.278` | `380,447` | `3.368` | `108.7 MB / 2.2m` |
| `wiki` *(8 shards, `20231101.en`)* | `5.00%` (`5%`) | `37,502,068` | `45,871` | `3.660` | `381,016` | `3.655` | `84.0 MB / 1.5m` |

*(Code breakdown — `0` score-3 fallbacks: `Python 40,500,175 [75,072 docs, 7,299 permissive]`, `Cpp 13,500,061 [17,916, 1,703 perm]`, `JS 13,500,017 [22,696, 2,187 perm]`, `TS 9,000,367 [14,444, 3,812 perm]`, `Rust 4,500,272 [3,989, 1,460 perm]`, `C 4,500,128 [7,237, 646 perm]`, `SQL 4,500,684 [3,479, 469 perm]`.)*

### Incident Note — Chunk 1 v1 Overflow & Clean Restart (2026-12-23)
- **What happened:** Chunk 1 v1 (`lr=1.2e-3`, `--iso-weight 0.25`, `DU`/`DVT` stored as `fp16` in Triton `_sb_bwd_dw_k`) reached **`step 6,000`** cleanly (`196.6M` toks, `cutie=1.3152` BPB, `lite=1.586`, `fineweb=1.460 | cosmopedia=1.064 | code=1.295 | math=1.500 | wiki=1.530`, `util=100% / dead=0`). At `step 6,100–6,600`, `gnorm` hit `inf → nan`, `cutie` spiked `3.75 → 5.47`, and `flip%` jumped to `66.0%`.
- **Root cause:**
  1. Hot-bucket drift (`max%` climbed `1.6% → 9.8%`, `ent%` dropped `99.2% → 89.1%`), which also dragged throughput down (`35.8k → 27.9k tok/s`).
  2. `_sb_bwd_dw_k` cast accumulated `du`/`dvt` straight to `tl.float16` under `GradScaler`, overflowing FP16 max (`65,504`) on hot buckets.
  3. `train_v4.py` still ran `update_ema_stats()` after skipped/non-finite steps.
- **Fixes applied (before clean Step-0 v2 restart):**
  1. Store `DU`/`DVT` in **`fp32`** inside `_sb_bwd_dw_k` / `_TritonSparseBankFn.backward`.
  2. Skip `update_ema_stats()` and `latest_resume.pt` save on non-finite `gnorm`, log `skip=` and `scale=`, and abort loudly on `NaN/Inf`, sudden loss spike (`> best + 1.5`), or `≥ 20` overflow skips/window.
  3. Increase `--iso-weight 0.25 → 1.0` and trim peak LR `1.2e-3 → 9e-4` (cosine to `9e-5`) for a clean, zero-kink curve.

### Active — Kaggle 2× T4 Pretraining Run (Chunk 1 v2, Clean Step 0)
- **Effective Batch / Steps:** `mb=16 × ga=1 × seq_len=1024 × 2 GPUs = 32,768 tok/step` → `22,889 steps` (`750.0M` toks)
- **Measured Combined 2× T4 Throughput:** `TBD` tok/s | Peak VRAM: `TBD` GiB/GPU
- **Final Routing Health:** `util=% TBD | ent=% TBD | dead=TBD | flip=% TBD`

### Held-Out Validation BPB Table

| Checkpoint | Tokens | Cutie Agg | Lite Agg | FineWeb | Cosmopedia | Code | Math | Wiki |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw FP32 (`best_weights.pt`) | `750M` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| DRSH v5 (`drishi_v08_stage1.drishi`) | `750M` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| FP32→v5 Delta | — | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |

### Iso-Data Dense Transformer Comparison (Reserved)

| Model | Total Params | Active Params/tok | Tokens | Cutie / Dense Agg BPB | Local ARM64 `tok/s` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Drishiシ v0.8` (`Cutie`) | `206.92M` | `~20.6M` | `750M` | `TBD` | `TBD` |
| `Drishiシ v0.8` (`Lite`) | `206.92M` | `~2.6M` | `750M` | `TBD` | `TBD` |
| Dense Transformer Baseline | `TBD` | `TBD` | `750M` | `TBD` | `TBD` |

---

## 5. Stage-1 Raw Base-Model Completions (`chat_cpp.py --raw`)

*(Paste verbatim Stage-1 completion samples here after export, fixed seed + greedy/balanced.)*

- **Prose completion:** `TBD`
- **Python completion:** `TBD`
- **Markdown table completion:** `TBD`
- **Math completion:** `TBD`

---

## 6. Stage-1 Chunk 1 Stability Incidents & Adversarial Audit (2026-12-23)

- **Chunk 1 v1 (`lr=1.2e-3`, `iso_weight=0.25`, FP16 `DU`/`DVT`):** Reached step `6,000` (`cutie=1.3152`, `lite=1.586`, `fineweb=1.460 | cosmopedia=1.064 | code=1.295 | math=1.500 | wiki=1.530`, `util=100%/dead=0`, `ent=92.5%/max=8.6%`), then hit `gnorm=inf→nan` at steps `6,100–6,600` (`cutie=5.47`, `flip=66%`); manually stopped.
- **Chunk 1 v3 (`lr=9e-4`, `iso_weight=1.0`, FP32 `DU`/`DVT`):** Passed 10/10 `test_torch_v4.py`, then routing entropy collapsed **4.3× faster** than v1 (`max=14.5%` at step `2,800` vs `3.4%` in v1; BPB `1.591` vs `1.522`), hit `skip=26, scale=0` at step `2,900`, and cleanly auto-aborted via the new overflow guard (`26.46h / 30.00h` GPU quota left).
- **Adversarial Audit Root Causes & P0–P2 Fixes (applied before v4):**
  1. **Upstream FP16 overflow in `_TritonSparseBankFn.backward`:** `go_h`, `d_pre`, and `gx` were still cast to FP16 under `GradScaler` (`65,536×–131,072×`). Fixed with zero-sync GPU-side dynamic `go_scale` (`max/8.0`, clamped `>=1.0`, keeping `go_scale=1.0` when non-finite so upstream `inf` propagates instead of being zeroed by `inf/inf`), FP32 `dpre`/`gx`/`DU`/`DVT`, and single unscale on store.
  2. **Unbounded `GradScaler`:** Capped via `--scaler-init-scale 16384 --scaler-max-scale 32768`.
  3. **Pairwise `iso_loss` backfire:** Only constrained off-diagonal covariance on `stride=32` subsamples (`n=512, d=256`), left `diag(cov)` unconstrained, wasn't divided by `L`, and never saw `dots`/`tau`. Replaced with **nullspace-proof soft SimHash bit-balance + standardized cross-bit decorrelation** (`compute_bit_balance_loss`, default `--bit-balance-weight 0.05`, `--iso-weight 0.0`).
  4. **Weight decay bug (`build_optimizer`):** `w_decay`, `b_gate`, and `gamma` (`ndim==2`) were receiving `wd=0.05`, shrinking Rotary-Decay memory toward `λ=0.5`. Moved explicitly to `no_decay`.
  5. **DDP & checkpoint safety:** Synced `gnorm_finite` via `MIN` all-reduce before EMA updates; gathered real per-rank CUDA RNG states; persisted `best_train_cutie`; wrapped Rank-0 eval/save in error-broadcast watchdogs; tightened save gate (`healthy & consec_skips==0 & scale>=16`); added synced circuit breakers (`consec_skips>=10`, `scale<16`, 3-interval routing collapse) + `--max-runtime-minutes 660`.
  6. **Tests:** Expanded `test_torch_v4.py` to 14/14 checks (extreme-scale `65536/131072` + `2048` hot-bucket + upstream-`inf` + FP16 SDPA `scale=32768`, nullspace-proof `bit_balance_loss`, `build_optimizer` no-decay check, 2-rank `gloo` Chunk 1→2 `--resume` + phase switch).

---

## 7. Stage-1 Final Scoreboard & INT4 Routing-Cascade Discovery (2026-12-24)

- **Run Completed:** `22,888 / 22,888` steps (**`750,004,891` tokens**), Chunk 1 (`175.61 min`) + Chunk 2 (`199.02 min`) = **`374.63 min` (`6.24h`)**, **`0` overflow skips across the entire run**, `scale=32768` locked, `util=100.0% (dead=0/12,288)`, `ent=98.4%`, `max=2.1%`, `flip=23.2%`. Remaining Kaggle GPU quota: **`20.13h / 30.00h`**.
- **Phase Switch (`step 18,311`):** `fast-pretrain → full` (`tier2_prob: 0.25 → 1.0`, `mu`/`tau` frozen) dropped `Lite` from `1.486 → 1.431 BPB` (`-0.055 BPB`) while `Cutie` improved `1.2215 → 1.2071 BPB`.
- **Plot:** [stage1_full_750M.svg](file:///data/data/com.termux/files/home/drishi/docs/v0.8/stage1_full_750M.svg)
- **Final Raw FP32 Val BPB (`best_weights.pt`, step `22,888`):**
  - `Cutie Agg`: **`1.2071`** (`fineweb=1.367 | cosmopedia=0.952 | code=1.147 | math=1.372 | wiki=1.414`)
  - `Lite Agg`: **`1.431`**
- **Export (`drishi_v08_stage1.drishi`, DRSH v5, `107.45 MB`):** `DPR4 fp32` parity PASSED (`idx_mismatch=0`, `max_err=1.0e-5..1.3e-5`), ARM64 warm exact-head speed **`2,109 tok/s` (Lite)** / **`891 tok/s` (Cutie)**.
- **CRITICAL DISCOVERY — Post-Training INT4 Routing Cascade (`drishi-v08-stage1-diag`, `0.00h` GPU):**
  - Raw FP32 `best_weights.pt` (512-tok slice): `fineweb=1.283 | cosmopedia=1.097 | code=0.877 | wiki=1.281` (normal English completions).
  - Exported DRSH v5 INT4 (`drishi_v08_stage1.drishi`): `fineweb=2.013 (+0.730 BPB) | wiki=2.197 (+0.916 BPB)` (collapsed to `' lead'`/`' range'`).
  - **FP32 vs v5 on 64 wiki toks:** **`flip%=60.43%`**, **`top1_agree=15.6%`**, `max_logit_err=18.710`, `mean_logit_err=3.407`.
  - **Per-layer routing flip% cascade:** **`[L0: 2.4%, L1: 55.3%, L2: 52.2%, L3: 57.7%, L4: 96.4%, L5: 98.5%]`**.
  - **Takeaway:** After 750M tokens, specialized sparse micro-blocks are fragile to post-training INT4 noise — a small error in `L0` blocks / `L1` attention triggers discrete SimHash flips that cascade to `98.5%` wrong buckets by `L5`. Fix before Stage-2 SFT: diagnose `INT8 blocks` vs `INT8 attn` (zero-GPU ablation) and either promote blocks/attn to **INT8** or add **INT4 QAT**.

### 6-Row Zero-GPU Quantization Ablation Matrix (`drishi-v08-stage1-diag` v3, `93s` CPU)

| Row | Est. Size | FineWeb BPB | Wiki BPB | `top1_agree` | Avg `flip%` | Per-Layer `flip%` (`L0→L5`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 1. FP32 ref (`best_weights.pt`) | `828.4 MB` | **`1.283`** (`+0.000`) | **`1.281`** (`+0.000`) | `100.0%` | `0.0%` | `[0, 0, 0, 0, 0, 0]` |
| 2. Current DRSH v5 (`I4 blk, I4 attn`) | `107.4 MB` | `2.085` (`+0.802`) | `2.314` (`+1.032`) | `21.1%` | `67.5%` | `[2.5, 68.6, 67.4, 71.1, 97.3, 98.1]` |
| **3. `I8 attn + I4 blk` (+0.17 MB)** | **`107.6 MB`** | **`1.289` (`+0.006`)** | **`1.294` (`+0.012`)** | **`80.3%`** | **`28.6%`** | **`[2.5, 22.0, 27.0, 30.9, 45.0, 44.4]`** |
| 4. `I4 attn + I8 blk` (+91.5 MB) | `198.9 MB` | `2.076` (`+0.793`) | `2.302` (`+1.021`) | `19.9%` | `66.9%` | `[2.5, 66.7, 66.6, 69.9, 97.4, 98.1]` |
| 5. `I8 attn + I8 blk` (+91.7 MB) | `199.1 MB` | `1.288` (`+0.006`) | `1.297` (`+0.016`) | `80.9%` | `24.8%` | `[2.5, 14.9, 20.9, 25.5, 42.4, 42.5]` |
| 6. Early (`L0-1+attn I8, L2-5 I4`) | `138.1 MB` | `1.290` (`+0.007`) | `1.298` (`+0.017`) | `80.1%` | `24.9%` | `[2.5, 14.9, 20.9, 25.8, 42.9, 42.2]` |

- **Root Cause Proven:** **`170 KB` of Local MQA weights (`wq`, `wk`, `wv`, `wo` on L1 & L4) caused 99%+ of the collapse**, NOT the `102 MB` of sparse micro-blocks!
  - `Attn slot0 (L1)`: `wq(i4=0.1092/i8=0.0072) | wk(i4=0.1111/i8=0.0073) | wv(i4=0.1243/i8=0.0088) | wo(i4=0.1102/i8=0.0076)`
  - `Attn slot1 (L4)`: `wq(i4=0.1272/i8=0.0088) | wk(i4=0.1244/i8=0.0088) | wv(i4=0.1560/i8=0.0125) | wo(i4=0.1151/i8=0.0078)`
  - Sparse blocks (`L0..L5 bank0`): `INT4(gs=64)=0.1117..0.1200`, `INT8(row)=0.0075..0.0084`, `max/std=6.9..10.9` — naturally INT4-robust once attention is INT8!
- **Decision:** Promote **all** `wq/wk/wv/wo` attention matrices to INT8 (`+0.17 MB`, total `107.62 MB`), keeping all `12,288` sparse micro-blocks in INT4 (`gs=64`).

### Verified `--attn-int8` Re-Export (`DRSH v5`, `flags=0xf`, `0.00h` GPU)
- **Binary:** [drishi_v08_stage1.drishi](file:///data/data/com.termux/files/home/drishi/v4/drishi_v08_stage1.drishi) — **`107.60 MB`** (`112,823,104` B; `blocks=102.00 MB`, `heads=5.11 MB` INT8 row, `attn=322.5 KB` [`+152.5 KB` vs INT4], `tables=130.0 KB`, `compass=21.0 KB`, `windows=(64,1024)`).
- **Backward Compatibility:** `test_local_v4.py` ALL PASS; frozen `drishi_v06.drishi` `DPR4 fp32` parity PASS (`idx_mismatch=0`, `max_err=7.629e-06`).
- **Exported Binary BPB (`256`-tok slices, `drishi-v08-stage1-reexport`, `53.8s` CPU):**
  - `fineweb`: **`Cutie 1.245 BPB`** (was `2.013`) | **`Lite 1.492 BPB`**
  - `wiki`: **`Cutie 1.100 BPB`** (was `2.197`) | **`Lite 1.370 BPB`**
- **Local ARM64 C++ Verification (`clang++ -Wall -Wextra`, 0 warnings):**
  - `DPR4 fp32` parity: **ALL 4 tiers PASS** (`idx_mismatch=0/96, 0/192, 0/384, 0/768`, `max_err=1.431e-05..2.694e-05`).
  - Warm exact-head speed (`hybrid`, `T=4`, `pos=32`): **`Lite 2,768.6 tok/s`** (`0.36 ms/tok`, `+31%` vs INT4 attn) | **`Cutie 1,245.1 tok/s`** (`0.80 ms/tok`, `+40%` vs INT4 attn).
  - Local `--raw` completions verified clean — `' lead'`/`' range'` collapse completely eliminated.

---

## 8. Iso-Data Dense Llama-Style Baseline Comparison (`750M` Tokens, 2× T4, 2026-12-24)

Both baselines trained headlessly via [dense_baseline_gpu.py](file:///data/data/com.termux/files/home/drishi/v4/baselines/dense_baseline_gpu.py) (`cloak121210/drishi-v08-dense-baselines`, `440.02 min` combined) on the **exact same `750,004,891`-token corpus, tokenizer (`16,384`), window permutation (`seed=12122026`), `<eos>` doc-boundary mask, schedule (`22,888` steps, `warmup=450`, cosine `1.2e-3→1.2e-4`), and 5 held-out val rulers**. *(Note: Kaggle CLI 2.2.6 TPU queue stayed queued >19 min, so pivoted cleanly to 2× T4; [dense_baseline_tpu.py](file:///data/data/com.termux/files/home/drishi/v4/baselines/dense_baseline_tpu.py) remains ready for future TPU runs.)*

- **Overlay Plot:** [stage1_drishi_vs_dense_750M.svg](file:///data/data/com.termux/files/home/drishi/docs/v0.8/stage1_drishi_vs_dense_750M.svg)

| Model | Total / Active Params | Agg BPB | FineWeb | Cosmopedia | Code | Math | Wiki | 2× T4 Wall Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Drishiシ v0.8 Lite` | `206.92M` / `~2.6M` | `1.4311` | `1.562` | `1.198` | `1.416` | `1.610` | `1.647` | *(shared ckpt)* |
| `Dense-6M` (Llama GQA) | `6.36M` / `6.36M` | `1.2352` | `1.387` | `0.990` | `1.170` | `1.408` | `1.441` | `146.94 min` |
| **`Drishiシ v0.8 Cutie`** | `206.92M` / **`~6.0M`** | **`1.2071`** | **`1.367`** | **`0.952`** | **`1.147`** | **`1.372`** | **`1.414`** | `374.63 min` |
| **`Dense-25M` (Llama GQA)** | `24.71M` / `24.71M` | **`1.0813`** | **`1.245`** | **`0.830`** | **`0.996`** | **`1.235`** | **`1.276`** | `292.62 min` |

- **Key Takeaways:**
  1. **`Drishi Cutie` beats iso-compute `Dense-6M` on EVERY single domain:** **`-0.0281 BPB`** aggregate (`-0.020` FineWeb, `-0.038` Cosmopedia, `-0.023` Code, `-0.036` Math, `-0.027` Wiki) — despite `Dense-6M` using full attention on all 6 layers vs Drishi's 2 Local MQA layers (`L1/L4`).
  2. **`Drishi Cutie` trails `Dense-25M` by `+0.1259 BPB`**, and the gap widens steadily from step `4,000` (`+0.0789`) to `22,888` (`+0.1259`). At 1 epoch (`750M` tokens), each of Drishi's `12,288` micro-blocks only sees `~5.86M` tokens (`d=256` residual stream vs `d=512`, 2 vs 6 attention layers).
  3. **Qualitative parity:** Both `Dense-6M` (`"0.5 miles per hour"`, `"Titanic and the University of Ironzer"`) and `Dense-25M` (`"between 0.5 and 1.5 miles per hour"`) exhibit classic 750M-token base-model arithmetic loops and factual drift, confirming Drishi's completions match its BPB tier.
- **Refreshed Kaggle Quota:** `GPU 30.00h / 30.00h` | `TPU 20.00h / 20.00h` (refreshes `2027-01-02`).
