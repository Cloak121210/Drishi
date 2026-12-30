# Drishiシ v0.9 — Development Log (`A1`, `310.37M` Sparse)

> **Model Family:** `GCLM-Compass` (Ultra-Sparse Geometric Context-Lookup Language Model)  
> **Spec:** [SPEC_v0.9.md](file:///data/data/com.termux/files/home/drishi/docs/v0.9/SPEC_v0.9.md)  
> **Status:** **Stage-1 COMPLETE (`22,888 / 22,888` steps, `750M` tokens, `0` skips) | Exported `DRSH v6` (`168.03 MB`) | `DPR6` Parity PASS | ARM64 Verified**  
> **Date:** `2026-12-28`

---

## 1. Architecture Summary (`A1`)

- **Spine:** `d=384`, `L=12`, tied `emb`/`lm_head` (`V=16,384`, real-`\n` ByteLevel BPE, `tok_sha256_prefix=2b7543a6221c0c6b`).
- **Tiers (single shared checkpoint):**
  - **`Cutie`:** `K=8`, `6` MQA layers `[1, 3, 5, 7, 9, 11]` (`4,445,568` active non-emb, `1.43%` of `310.37M`).
  - **`Lite`:** `K=2`, `4` MQA layers `[1, 5, 9, 11]` (`1,986,176` active non-emb, `0.64%` of `310.37M`).
- **Total Params:** **`310,367,616` (`310.37M`)** (`12 × 8 × 128 = 12,288` micro-blocks, `m=32`).
- **State Mixer:** Complex-scalar Rotary-Decay on **all `L=12` layers** (FP32 Triton scan, `<eos>` reset).
- **Routing:** Frozen orthogonalized Rademacher SimHash compasses (`31.5 KiB` bit-packed, zero learned router weights) + nullspace-proof `compute_bit_balance_loss(weight=0.05)` + EMA `μ`/`τ` (frozen at `step 18,310`).
- **On-Demand LM Head:** Nested Matryoshka tied embedding (`0..64 ⊂ 0..128 ⊂ 0..384`), stored zero-duplication as block-64 **RHT-INT4 `gs=64` prefix** (`1.11 MB`) + **per-row INT8 tail** (`4.26 MB`).
- **On-Demand KV-Cache:** Per-token **2-bit Lloyd-Max RHT sketch** (`18 B/tok/layer`, `W_loc=64 + K_fetch=64`, zero training-time sketch exposure).

---

## 2. Pre-Flight GPU Verification & Bug Caught

- **Colab T4 (`PyTorch 2.14.1+cu130`, `Triton 3.8.0`):** `test_torch_v09.py` passed **`10/10`** (after catching & fixing `_parse_layer_mask("1")` treating a comma-less single layer index as bitmask `1` instead of `1 << 1`).
- **Kaggle `2× T4` (`PyTorch 2.11.0+cu130`):** Pre-flight `test_torch_v09.py` passed in **`35.0s`** before Chunk 1 launched.

---

## 3. Stage-1 Training (`22,888` Steps, `750,004,891` Tokens, Kaggle `2× T4`)

| Chunk | Steps | Wall Time | GPU Quota Used | Overflow Skips | `dead` Blocks | Peak VRAM / GPU |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Chunk 1 | `0 → 8,000` | `283.29 min` | `4.73h` | **`0`** | **`0`** | `10.84 GiB` |
| Chunk 2 | `8,000 → 15,500` | `270.12 min` | `4.50h` | **`0`** | **`0`** | `11.99 GiB` |
| Chunk 3 | `15,500 → 22,888` | `312.20 min` | `5.21h` | **`0`** | **`0`** | `11.99 GiB` |
| **Total** | **`22,888`** | **`865.61 min`** | **`14.44h`** | **`0`** | **`0`** | `11.99 GiB` |

*(Combined with `v0.8`: **`45,776` consecutive zero-skip steps!** Remaining weekly GPU quota: `15.56h / 30.00h`.)*

---

## 4. Final `Step 22,888` Scoreboard (Exact Verified Logs)

| Model | Active Non-Emb | Agg BPB | FineWeb | Cosmo | Code | Math | Wiki |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Drishi v0.8 Lite` (`207M`) | `~0.9M` | `1.4311` | `1.5622` | `1.1984` | `1.4157` | `1.6099` | `1.6466` |
| **`Drishi v0.9 Lite` (`310M`)** | **`1.99M`** | **`1.2415`** | **`1.3783`** | `1.0136` | **`1.1615`** | `1.4362` | `1.4636` |
| `Dense-6M` (`6.36M`) | `2.17M` | `1.2352` | `1.3868` | `0.9904` | `1.1705` | `1.4076` | `1.4406` |
| `Drishi v0.8 Cutie` (`207M`) | `~2.4M` | `1.2071` | `1.3665` | `0.9518` | `1.1475` | `1.3724` | `1.4136` |
| **`Drishi v0.9 Cutie` (`310M`)** | **`4.45M`** | **`1.1471`** | **`1.2952`** | **`0.9090`** | **`1.0540`** | **`1.3365`** | **`1.3659`** |
| `Dense-25M` (`24.71M`) | `16.33M` | `1.0813` | `1.2453` | `0.8299` | `0.9962` | `1.2354` | `1.2761` |

- **`v0.9 Cutie` vs `v0.8 Cutie`:** **`-0.0601 BPB`** (wins every domain)
- **`v0.9 Cutie` vs `Dense-6M`:** **`-0.0882 BPB`** (wins every domain; Code `-0.1165`!)
- **Gap to `Dense-25M` closed:** `+0.1259` (`v0.8`) → **`+0.0658` (`v0.9`, `47.7%` closed!)**
- **`v0.9 Lite` vs `v0.8 Lite`:** **`-0.1896 BPB`**; beats `Dense-6M` on FineWeb (`1.3783` vs `1.3868`) & Code (`1.1615` vs `1.1705`).
- **`Cutie`-to-`Lite` gap:** `+0.2239` (`v0.8`) → **`+0.0944` (`v0.9`, `-58%`!)**.

### On-Demand Audits at `Step 22,888`
- `HeadAudit Cutie (c=128, M=512)`: `ref_top1_in_shortlist=100.0%`, `top1_agree=90.3%`, `tgt_rec=91.1%` (`1,218.0 KiB/tok`)
- `HeadAudit Lite (c=64, M=256)`: `ref_top1_in_shortlist=100.0%`, `top1_agree=88.8%`, `tgt_rec=82.0%` (`617.5 KiB/tok`)
- `KVAudit L1 / L11 (18 B/tok/L)`: `r=0.956 / 0.961`, `needle=99.5% / 99.2%`, `out_cos=0.9957 / 0.9702`

---

## 5. Phase 5 — Zero-GPU Quantization Matrix, `DRSH v6` & ARM64 Benchmarks

### Quantization Matrix (`drishi-v09-a1-diag`, `225.5s` CPU, `1,024`-tok FW/WK slices)
| Config | Cutie FW (Δ) | Cutie WK (Δ) | Lite FW (Δ) | Lite WK (Δ) |
| :--- | ---: | ---: | ---: | ---: |
| `Row1_FP32_ref` | `1.2892` (`+0.0000`) | `1.3060` (`+0.0000`) | `1.3996` (`+0.0000`) | `1.4043` (`+0.0000`) |
| `Row2_INT4blk_INT4attn` | `1.9887` (`+0.6995`) | `2.1648` (`+0.8588`) | `2.1673` (`+0.7678`) | `2.4330` (`+1.0287`) |
| **`Row3_INT4blk_INT8attn` (`DRSH v6`)** | **`1.3171` (`+0.0279`)** | **`1.3283` (`+0.0223`)** | **`1.4107` (`+0.0111`)** | **`1.4473` (`+0.0431`)** |
| `Row4_INT8blk_INT8attn` (`~2×` size) | `1.2975` (`+0.0082`) | `1.3010` (`-0.0049`) | `1.3936` (`-0.0060`) | `1.4131` (`+0.0088`) |

### End-to-End 2-Bit RHT KV BPB Delta (`18 B/tok/L`, `W_loc=64 + K_fetch=64`)
- `Cutie`: FW `1.3171 → 1.3228` (**`+0.0057`**, `t1=84.3%`) | WK `1.3283 → 1.3319` (**`+0.0037`**, `t1=83.2%`)
- `Lite`: FW `1.4107 → 1.4197` (**`+0.0090`**, `t1=81.9%`) | WK `1.4473 → 1.4576` (**`+0.0103`**, `t1=83.7%`)

### Exported `drishi_v09_stage1.drishi` (`DRSH v6`, `21.5s` CPU)
- **Exact size:** **`168,033,920 bytes` (`160.25 MiB` / `168.03 MB`)** — exact match to `SPEC_v0.9.md`!
- Sections: `head_p=1.11 MB`, `head_t=4.26 MB`, `attn=2.11 MB`, `blocks=160.43 MB`, `tokhash=2b7543a6221c0c6b`.
- **C++20 ARM64 NEON (`drishi_v09`, `-march=armv8.2-a+dotprod+fp16`, `0` warnings):**
  - `[PARITY CUTIE] idx_mismatch=0 max_err=3.815e-05 -> PASS`
  - `[PARITY LITE ] idx_mismatch=0 max_err=6.020e-05 -> PASS`

### Warm ARM64 Benchmarks (`256` toks, `64` warmup — `drishi_v09`, `0` warnings)
| Mode | Head | KV Mode | Kernel / Threads | `ms/tok` | **`tok/s`** | Total `KiB/tok` | Breakdown (`sp / at / hd / kv`) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **`lite`** | **`matryoshka`** (`M=256`) | `rht2` | **`hybrid T=2` (SpinPool)** | **`1.09`** | **`917.0`** | **`2,410.1`** | `306.0 / 1,358.0 / 617.5 / 128.6` |
| `lite` | `matryoshka` (`M=256`) | `rht2` | `hybrid T=1` | `1.25` | `801.6` | `2,410.1` | `306.0 / 1,358.0 / 617.5 / 128.6` |
| `lite` | `matryoshka` (`M=256`) | `rht2` | `fp32 T=1` (LUT baseline) | `1.64` | `609.4` | `2,410.1` | `306.0 / 1,358.0 / 617.5 / 128.6` |
| `lite` | `exact` | `rht2` | `hybrid T=4` | `1.37` | `731.4` | `7,040.6` | `306.0 / 1,358.0 / 5,248.0 / 128.6` |
| **`cutie`** | **`matryoshka`** (`M=512`) | `rht2` | **`hybrid T=2` (SpinPool)** | **`2.16`** | **`463.3`** | **`4,671.9`** | `1,224.0 / 2,037.0 / 1,218.0 / 192.9` |
| `cutie` | `matryoshka` (`M=512`) | `rht2` | `hybrid T=1` | `2.48` | `402.9` | `4,671.9` | `1,224.0 / 2,037.0 / 1,218.0 / 192.9` |
| `cutie` | `matryoshka` (`M=512`) | `rht2` | `fp32 T=1` (LUT baseline) | `3.53` | `283.2` | `4,671.9` | `1,224.0 / 1,358+679 / 1,218.0 / 192.9` |
| `cutie` | `exact` | `rht2` | `hybrid T=4` | `3.04` | `329.1` | `8,701.9` | `1,224.0 / 2,037.0 / 5,248.0 / 192.9` |

*(Optimization delta: `Cutie` **`283.2 → 463.3 tok/s (+63.6%)`**, `Lite` **`609.4 → 917.0 tok/s (+50.5%)`**. `T=2` beats `T=4` on Android big.LITTLE cores due to zero little-core straggler stall. `DPR6` parity: `F32` `idx_mismatch=0, max_err<=6.02e-5`; `HYB` `idx_mismatch=0, max_err<=0.183`.)*

---

## 6. Key Training Throughput Insight (For `v1.0`)
Verified `2× T4` measured speeds across the 750M runs:
- `Dense-6M` (`6.36M`): `92,976 tok/s` (`2.24h`)
- `Dense-25M` (`24.71M`): `47,669 tok/s` (`4.37h`)
- `Drishi v0.8 Cutie` (`206.9M`): `34,720 tok/s` (`6.00h`)
- `Drishi v0.9 Cutie` (`310.4M`): `15,495 tok/s` (`~14.4h`)

Primary `v1.0` levers: larger `grad_accum` (amortizes `310M` AdamW + `1.24 GB` DDP `all_reduce`), fused multi-bank Triton dispatch, `BF16` FlashAttention on `L4`/`A100`/`H100`, and dynamic per-token `K` escalation.
