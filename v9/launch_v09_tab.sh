#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail
cd /data/data/com.termux/files/home
clear
echo "=== Drishiシ v0.9 (A1, 310.37M, DRSH v6, 168.03 MB) ==="
echo "Tip: Stage-1 base model (raw completion). Try:"
echo "  - Photosynthesis is the process by which plants"
echo "  - def fibonacci(n):"
echo "  - /mode lite  |  /mode cutie  |  /head exact  |  /kv dense  |  /temp 0.7  |  /quit"
echo ""
exec python3 drishi/v9/chat_v09.py \
  --model drishi/v9/drishi_v09_stage1.drishi \
  --tokenizer drishi/v4/data_v08/tokenizer_v08.json \
  --mode cutie \
  --head matryoshka \
  --kv-mode rht2 \
  --kernel hybrid \
  --threads 2 \
  --temp 0.7 \
  --top-p 0.9 \
  --rep-penalty 1.15 \
  --max-new 96
