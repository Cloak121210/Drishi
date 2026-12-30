#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail
cd /data/data/com.termux/files/home
clear
echo "=== Launching Drishiシ v0.8 Stage-1 (750M, --attn-int8, 107.60 MB) ==="
echo "Tip: Stage-1 is a base completion model (--raw mode). Try prompts like:"
echo "  - Photosynthesis is the process by which"
echo "  - def fibonacci(n):"
echo "  - /mode lite   |   /mode cutie   |   /temp 0.7   |   /stats   |   /reset"
echo ""
exec python3 drishi/v4/chat_cpp.py \
  --model drishi/v4/drishi_v08_stage1.drishi \
  --tokenizer drishi/v4/data_v08/tokenizer_v08.json \
  --mode cutie \
  --kernel hybrid \
  --head exact \
  --threads 4 \
  --temp 0.7 \
  --top-p 0.9 \
  --rep-penalty 1.15 \
  --tokens 128 \
  --raw
