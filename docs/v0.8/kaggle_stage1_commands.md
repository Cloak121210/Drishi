# Drishiシ v0.8 — Kaggle Stage-1 Copy-Paste Commands

> **Guardrails:** Never hardcode `HF_TOKEN` inside any notebook cell or `.py` file — store it in **Kaggle Secrets** (`HF_TOKEN`) and load it via `UserSecretsClient`. Never overwrite HF prefixes `sprint-600/`, `run-3400/`, or `v06/` — all `v0.8` artifacts live under **`v08/`**.

---

## 1. Completed — Kaggle CPU 750M Dataset & Tokenizer Output

Already built and verified privately (`53.77 min`, `0` GPU quota burned, `1.405 GiB` final output):
- **Code Dataset:** `cloak121210/drishi-v08-code` (mounted at `/kaggle/input/datasets/cloak121210/drishi-v08-code`)
- **Stage-1 Dataset Kernel Output:** `cloak121210/drishi-v0-8-stage-1-dataset-build` (`tokhash=2b7543a6221c0c6b`, `750,004,891` train toks, `1,905,271` val toks, `val_overlap=0`)
- Mount directly into any 2× T4 training kernel via `kernel-metadata.json`:
  ```json
  "dataset_sources": ["cloak121210/drishi-v08-code"],
  "kernel_sources": ["cloak121210/drishi-v0-8-stage-1-dataset-build"]
  ```
- Launch headless on **2× Tesla T4** via Kaggle CLI 2.2.6:
  ```bash
  kaggle kernels push -p <dir> --accelerator NvidiaTeslaT4
  ```

*(Auto-discover both mount paths in Python since newer Kaggle mounts place datasets under `/kaggle/input/datasets/<owner>/<slug>` and kernel outputs under `/kaggle/input/notebooks/<owner>/<slug>` or `/kaggle/input/<slug>`.)*

---

## 2. Kaggle 2× Tesla T4 — Stage-1 Pretraining (`cutie-lite`)

Select **Accelerator: GPU T4 x2** (`--accelerator NvidiaTeslaT4`) + Internet ON.
- Effective batch: `micro_batch=16 × grad_accum=1 × seq_len=1024 × 2 GPUs = 32,768 tok/step`.
- 1.00 epoch over 750M tokens: `750,004,891 / 32,768 = 22,889 steps`.
- Projected wall-clock (Phase 2 T4 Triton benchmarks): ~4.7–5.5 hrs total with `--tier-schedule fast-pretrain --tier2-prob 0.25`.
- Suggested safe session chunks: `5,800` → `11,600` → `17,400` → `22,889` steps (atomic HF `v08/` rotation every `500` steps).

```python
# Cell 1: Load HF_TOKEN strictly from Kaggle Secrets + auto-discover mount paths
import os
from pathlib import Path
from kaggle_secrets import UserSecretsClient

os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
CODE_DIR = next(Path("/kaggle/input").rglob("train_v4.py")).parent
DATA_DIR = next(Path("/kaggle/input").rglob("DATASET_MANIFEST.json")).parent
print("CODE_DIR:", CODE_DIR, "| DATA_DIR:", DATA_DIR)
```

```bash
# Cell 2: Quick GPU check, copy training scripts to /kaggle/working/code, and run full test_torch_v4.py pre-flight
nvidia-smi
mkdir -p /kaggle/working/code /kaggle/working/v08
cp /kaggle/input/datasets/cloak121210/drishi-v08-code/*.py /kaggle/working/code/
cd /kaggle/working/code && python3 test_torch_v4.py
```

```bash
# Cell 3A — CHUNK 1 ONLY (Fresh Start, step 1 -> 5800)
DATA_DIR="$(dirname "$(find /kaggle/input -name DATASET_MANIFEST.json | head -n 1)")"
CODE_DIR="$(dirname "$(find /kaggle/input -name train_v4.py | head -n 1)")"
mkdir -p /kaggle/working/code /kaggle/working/v08
cp "$CODE_DIR"/*.py /kaggle/working/code/
cd /kaggle/working/code
torchrun --nproc_per_node=2 train_v4.py \
  --data-dir "$DATA_DIR" \
  --work-dir /kaggle/working/v08 \
  --hf-repo Cloak121210/drishi-v04-checkpoints \
  --hf-prefix v08 \
  --hf-push-on-save \
  --metrics-jsonl /kaggle/working/v08/stage1_metrics.jsonl \
  --steps 22889 \
  --stop-at 5800 \
  --seq-len 1024 \
  --attn-windows 64,1024 \
  --micro-batch 16 \
  --grad-accum 1 \
  --lr 1.5e-3 \
  --min-lr-ratio 0.08 \
  --warmup-steps 400 \
  --wd 0.05 \
  --sparse-wd 0.02 \
  --iso-weight 0.25 \
  --stats-ema 0.02 \
  --stats-freeze-frac 0.80 \
  --triton-scan \
  --bank-backend triton \
  --fp16-sdpa \
  --tier-mode cutie-lite \
  --tier-schedule fast-pretrain \
  --tier2-prob 0.25 \
  --fast-pretrain-frac 0.80 \
  --tier-weight 0.40 \
  --kl-alpha 0.50 \
  --kl-temp 2.0 \
  --log-every 50 \
  --eval-every 500 \
  --eval-batches 8 \
  --save-every 500 \
  --seed 12122026
```

```bash
# Cell 3B — CHUNK 2..FINAL (Exact Crash-Safe Resume from HF v08/latest_resume.pt)
# Adjust --stop-at (11600, 17400, 22889). NEVER pass --warm-start on resume!
DATA_DIR="$(dirname "$(find /kaggle/input -name DATASET_MANIFEST.json | head -n 1)")"
cd /kaggle/working/code
torchrun --nproc_per_node=2 train_v4.py \
  --data-dir "$DATA_DIR" \
  --work-dir /kaggle/working/v08 \
  --hf-repo Cloak121210/drishi-v04-checkpoints \
  --hf-prefix v08 \
  --hf-pull-resume \
  --hf-push-on-save \
  --resume auto \
  --metrics-jsonl /kaggle/working/v08/stage1_metrics.jsonl \
  --steps 22889 \
  --stop-at 22889 \
  --seq-len 1024 \
  --attn-windows 64,1024 \
  --micro-batch 16 \
  --grad-accum 1 \
  --lr 1.5e-3 \
  --min-lr-ratio 0.08 \
  --warmup-steps 400 \
  --wd 0.05 \
  --sparse-wd 0.02 \
  --iso-weight 0.25 \
  --stats-ema 0.02 \
  --stats-freeze-frac 0.80 \
  --triton-scan \
  --bank-backend triton \
  --fp16-sdpa \
  --tier-mode cutie-lite \
  --tier-schedule fast-pretrain \
  --tier2-prob 0.25 \
  --fast-pretrain-frac 0.80 \
  --tier-weight 0.40 \
  --kl-alpha 0.50 \
  --kl-temp 2.0 \
  --log-every 50 \
  --eval-every 500 \
  --eval-batches 8 \
  --save-every 500 \
  --seed 12122026
```

---

## 3. Post-Run DRSH v5 Export, Raw FP32 Gate & Plots

```bash
# Export DRSH v5 with embedded tokenizer_v08.json fingerprint + raw FP32-vs-export gate
DATA_DIR="$(dirname "$(find /kaggle/input -name DATASET_MANIFEST.json | head -n 1)")"
cd /kaggle/working/code
python3 export_v4.py /kaggle/working/v08/best_weights.pt \
  --out /kaggle/working/v08/drishi_v08_stage1.drishi \
  --token-freq "$DATA_DIR/token_freq_v08.npy" \
  --tokenizer "$DATA_DIR/tokenizer_v08.json" \
  --gs 64 \
  --wo-int8 auto \
  --head-full-dtype int8 \
  --head-lite-dtype int8 \
  --dump-parity /kaggle/working/v08/parity_v08.bin \
  --verify-against-ckpt \
  --eval-data "$DATA_DIR/val_stage1.bin" \
  --verify-tokens 16384

# Generate SVG + PNG training curves
python3 plot_v08_metrics.py /kaggle/working/v08/stage1_metrics.jsonl \
  --out-svg /kaggle/working/v08/stage1_metrics.svg \
  --out-png /kaggle/working/v08/stage1_metrics.png

# Push final export + parity + plots + metrics to HF v08/
python3 hf_sync.py push --repo Cloak121210/drishi-v04-checkpoints --prefix v08 \
  --msg "Drishi v0.8 Stage-1 final export & metrics" \
  /kaggle/working/v08/drishi_v08_stage1.drishi \
  /kaggle/working/v08/parity_v08.bin \
  /kaggle/working/v08/stage1_metrics.jsonl \
  /kaggle/working/v08/stage1_metrics.svg \
  /kaggle/working/v08/stage1_metrics.png
```

---

## 4. Local ARM64 Verification & Raw Base Completion Probes

```bash
# 1. Verify DPR4 parity & warm exact-head tok/s on phone ARM64
drishi/v4/drishi_v4 drishi/v4/drishi_v08_stage1.drishi --parity drishi/v4/parity_v08.bin --kernel fp32 --threads 4
drishi/v4/drishi_v4 drishi/v4/drishi_v08_stage1.drishi --bench --mode cutie --head exact --kernel hybrid --threads 4 --tokens 512 --warmup 64
drishi/v4/drishi_v4 drishi/v4/drishi_v08_stage1.drishi --bench --mode lite  --head exact --kernel hybrid --threads 2 --tokens 512 --warmup 64

# 2. Raw Stage-1 base completions (bypasses <user>...<bot> wrapper)
python3 drishi/v4/chat_cpp.py \
  --model drishi/v4/drishi_v08_stage1.drishi \
  --tokenizer drishi/v4/data_v08/tokenizer_v08.json \
  --mode cutie --head exact --kernel hybrid --raw --temp 0.6 --min-p 0.05 --tokens 128 \
  --prompt $'def binary_search(nums, target):\n'
```
