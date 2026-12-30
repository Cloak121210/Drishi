#!/usr/bin/env bash
set -euo pipefail
cd /data/data/com.termux/files/home
exec python3 /data/data/com.termux/files/home/drishi/v4/infer_v4.py \
  --cli /data/data/com.termux/files/home/drishi/v4/drishi_v04_int4.drishi \
  --tokenizer /data/data/com.termux/files/home/drishi/v4/data/tokenizer.json \
  --mode "${1:-cutie}" \
  --exact-head
