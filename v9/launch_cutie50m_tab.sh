#!/data/data/com.termux/files/home/usr/bin/bash
set -euo pipefail
cd /data/data/com.termux/files/home
clear
echo "=== Drishiシ v0.9 Cutie-50M SFT (55.52M, DRSH v6 FLAG_EMB_INT8, ~32.16 MB!) ==="
echo "Chat mode ON (<user>\\n...\\n<bot>\\n). Try:"
echo "  - Write a Python function to check if a number is prime."
echo "  - Give me 3 quick tips to focus while studying."
echo "  - /temp 0.8  |  /rp 1.0  |  /head exact  |  /kv dense  |  /chat off  |  /quit"
echo ""
exec python3 drishi/v9/chat_v09.py \
  --model drishi/v9/drishi_v09_cutie50m_sft_i8e.drishi \
  --tokenizer drishi/v4/data_v08/tokenizer_v08.json \
  --chat \
  --mode cutie \
  --head exact \
  --kv-mode rht2 \
  --kernel hybrid \
  --threads 2 \
  --temp 0.8 \
  --top-k 40 \
  --top-p 0.95 \
  --rep-penalty 1.0 \
  --max-new 128
