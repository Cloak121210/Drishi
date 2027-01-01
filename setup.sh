#!/usr/bin/env bash
set -euo pipefail

REPO_URL="https://github.com/LevitatingCloak/Drishi.git"
INSTALL_DIR="${DRISHI_DIR:-$PWD/Drishi}"

HF_50M_URL="https://huggingface.co/Cloak121210/Drishi_v0.9_50M/resolve/main/weights/drishi_v09_cutie50m_sft_i8e.drishi"
HF_A1_URL="https://huggingface.co/Cloak121210/Drishi_v0.9_checkpoint/resolve/main/weights/drishi_v09_stage1.drishi"

echo "=== Drishiシ Quick Setup ==="

# 1. Detect environment (Termux / Linux / macOS)
IS_TERMUX=0
if [ -n "${PREFIX:-}" ] && [[ "$PREFIX" == *"com.termux"* ]]; then
  IS_TERMUX=1
fi

OS="$(uname -s)"
ARCH="$(uname -m)"

# 2. Check / install basic dependencies
need_cmd() {
  command -v "$1" >/dev/null 2>&1
}

if [ "$IS_TERMUX" -eq 1 ]; then
  MISSING_PKGS=()
  need_cmd git     || MISSING_PKGS+=(git)
  need_cmd curl    || MISSING_PKGS+=(curl)
  need_cmd clang++ || MISSING_PKGS+=(clang)
  need_cmd python3 || MISSING_PKGS+=(python)
  if [ "${#MISSING_PKGS[@]}" -gt 0 ]; then
    echo "Installing Termux packages: ${MISSING_PKGS[*]}"
    pkg update -y && pkg install -y "${MISSING_PKGS[@]}"
  fi
else
  for cmd in git curl python3; do
    if ! need_cmd "$cmd"; then
      echo "Error: '$cmd' is required. Please install it and re-run." >&2
      exit 1
    fi
  done
fi

# Pick C++20 compiler
CXX=""
if need_cmd clang++; then
  CXX="clang++"
elif need_cmd g++; then
  CXX="g++"
else
  echo "Error: Neither clang++ nor g++ was found. Please install a C++20 compiler." >&2
  exit 1
fi

# 3. Clone or update repo
if [ -d "$INSTALL_DIR/.git" ]; then
  echo "Updating existing repo at $INSTALL_DIR..."
  git -C "$INSTALL_DIR" pull --ff-only || true
else
  echo "Cloning Drishi into $INSTALL_DIR..."
  git clone --depth 1 "$REPO_URL" "$INSTALL_DIR"
fi

cd "$INSTALL_DIR"

# 4. Install Python 'tokenizers' (required by v9/chat_v09.py)
if ! python3 -c "import tokenizers" >/dev/null 2>&1; then
  echo "Installing Python 'tokenizers' package..."
  python3 -m pip install --user tokenizers 2>/dev/null \
    || python3 -m pip install --break-system-packages --user tokenizers 2>/dev/null \
    || python3 -m pip install tokenizers
fi

# 5. Compile C++20 runtime (v9/drishi_v09)
echo "Compiling v9/drishi_v09 with $CXX ($OS / $ARCH)..."
if [ "$OS" = "Linux" ] && { [ "$ARCH" = "aarch64" ] || [ "$ARCH" = "arm64" ]; }; then
  $CXX -std=c++20 -O3 -march=armv8.2-a+dotprod+fp16 -pthread -Wall -Wextra \
    v9/drishi_v09.cpp -o v9/drishi_v09 \
  || $CXX -std=c++20 -O3 -march=native -pthread -Wall -Wextra \
    v9/drishi_v09.cpp -o v9/drishi_v09
elif [ "$OS" = "Darwin" ] && [ "$ARCH" = "arm64" ]; then
  $CXX -std=c++20 -O3 -pthread -Wall -Wextra \
    v9/drishi_v09.cpp -o v9/drishi_v09
else
  $CXX -std=c++20 -O3 -march=native -pthread -Wall -Wextra \
    v9/drishi_v09.cpp -o v9/drishi_v09
fi

# 6. Pick & download reference checkpoint
CHOICE="1"
if [ -r /dev/tty ]; then
  echo ""
  echo "Pick a Drishi v0.9 checkpoint to download:"
  echo "  1) Drishi-0.9-50M SFT  (32.2 MB, chat-tuned, fastest) [default]"
  echo "  2) Drishi-0.9-A1 Base  (168 MB, 310M sparse, Cutie/Lite)"
  printf "Enter 1 or 2 [1]: " > /dev/tty
  read -r CHOICE < /dev/tty || CHOICE="1"
fi

if [ "$CHOICE" = "2" ]; then
  MODEL_PATH="v9/drishi_v09_stage1.drishi"
  MODEL_URL="$HF_A1_URL"
  CHAT_ARGS=(
    --model "$MODEL_PATH"
    --tokenizer "v4/data_v08/tokenizer_v08.json"
    --mode cutie
    --head matryoshka
    --kv-mode rht2
    --kernel hybrid
    --threads 2
    --temp 0.7
    --top-p 0.9
    --rep-penalty 1.15
    --max-new 96
  )
else
  MODEL_PATH="v9/drishi_v09_cutie50m_sft_i8e.drishi"
  MODEL_URL="$HF_50M_URL"
  CHAT_ARGS=(
    --model "$MODEL_PATH"
    --tokenizer "v4/data_v08/tokenizer_v08.json"
    --chat
    --mode cutie
    --head exact
    --kv-mode rht2
    --kernel hybrid
    --threads 2
    --temp 0.8
    --top-k 40
    --top-p 0.95
    --rep-penalty 1.0
    --max-new 128
  )
fi

if [ ! -s "$MODEL_PATH" ]; then
  echo "Downloading $(basename "$MODEL_PATH")..."
  curl -fL --progress-bar "$MODEL_URL" -o "$MODEL_PATH"
else
  echo "Checkpoint already exists at $MODEL_PATH, skipping download."
fi

echo ""
echo "Setup complete! Launching Drishiシ..."
echo "Tip: Next time, run directly from $INSTALL_DIR:"
echo "  python3 v9/chat_v09.py ${CHAT_ARGS[*]}"
echo ""

if [ -r /dev/tty ]; then
  exec python3 v9/chat_v09.py "${CHAT_ARGS[@]}" < /dev/tty
else
  exec python3 v9/chat_v09.py "${CHAT_ARGS[@]}"
fi
