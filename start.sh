#!/bin/sh
# One-command launcher for the Shale CUDA 13 sm_75 offline bundle.
set -eu

script_root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
root=${BUNDLE_ROOT:-$script_root}
model=${MODEL_PATH:-}
vision_mode=${VISION_MODE:-off}
mmproj=${MMPROJ_PATH:-}

usage() {
  cat <<'EOF'
Usage:
  MODEL_PATH=/models/Qwen4-...-00001-of-00002.gguf ./start.sh
  VISION_MODE=gpu MMPROJ_PATH=/models/mmproj-BF16.gguf MODEL_PATH=/models/Qwen4-...-00001-of-00002.gguf ./start.sh

Environment:
  MODEL_PATH    Required: local IQ3_S first GGUF shard.
  MMPROJ_PATH   Required only when VISION_MODE=cpu or gpu.
  VISION_MODE   off (default), cpu, or gpu.
  BUNDLE_ROOT   Optional: extracted offline bundle directory. Defaults to this script's directory.
  HOST / PORT   Optional API bind address and port (127.0.0.1 / 8080 by default).

The first run builds the matching tokenizer and 131K EN+ZH draft vocabulary locally.
The model's second PLE/ngram shard must be beside the first shard under its expected -00002-of-00002.gguf name.
EOF
}

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  usage
  exit 0
fi

case "$vision_mode" in
  off|cpu|gpu) ;;
  *) echo "VISION_MODE must be off, cpu, or gpu (got: $vision_mode)" >&2; exit 2 ;;
esac

if [ -z "$model" ]; then
  echo "MODEL_PATH is required. Use --help to see an example." >&2
  exit 2
fi
if [ ! -f "$model" ]; then
  echo "Model first shard not found: $model" >&2
  exit 2
fi
model=$(CDPATH= cd -- "$(dirname -- "$model")" && pwd -P)/$(basename -- "$model")
case "$model" in
  *-00001-of-00002.gguf) companion=${model%-00001-of-00002.gguf}-00002-of-00002.gguf ;;
  *)
    echo "MODEL_PATH must end in -00001-of-00002.gguf." >&2
    exit 2
    ;;
esac
if [ ! -f "$companion" ]; then
  model_dir=$(dirname -- "$model")
  echo "Model's second PLE/ngram shard is missing: $companion" >&2
  printf 'Create its expected link to your local Q8_0 n-gram table:\n  ln -s %s %s\n' \
    "'$model_dir/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf'" "'$companion'" >&2
  exit 2
fi

if [ ! -x "$root/python/bin/python3.12" ] || [ ! -x "$root/engine/strata-poly" ]; then
  echo "Offline bundle runtime not found under: $root" >&2
  echo "Extract the complete offline package, or set BUNDLE_ROOT=/path/to/unpacked/bundle." >&2
  exit 2
fi
if [ "$vision_mode" != off ]; then
  if [ -z "$mmproj" ] || [ ! -f "$mmproj" ]; then
    echo "Set MMPROJ_PATH to your local Qwen4 mmproj-BF16.gguf for VISION_MODE=$vision_mode." >&2
    exit 2
  fi
  if [ ! -x "$root/engine/strata-vision" ]; then
    echo "Vision reader not found: $root/engine/strata-vision" >&2
    echo "Use the vision-enabled offline bundle." >&2
    exit 2
  fi
fi

vocab="$root/model-data/qwen4-draft-131072-enzh.bin"
tokenizer="$root/model-data/tokenizer/vocab.json"
if [ ! -f "$vocab" ] && [ ! -f "$tokenizer" ]; then
  echo "Preparing the local tokenizer and 131K EN+ZH draft vocabulary (offline)..."
  "$root/tools/prepare_qwen4_draft_vocab.sh" "$model"
elif [ ! -f "$vocab" ] || [ ! -f "$tokenizer" ]; then
  echo "Incomplete model-data state: expected both $vocab and $tokenizer." >&2
  echo "Move aside the incomplete generated file/directory, then run start.sh again." >&2
  exit 2
fi

echo "Starting Shale API: vision=$vision_mode, model=$model"
if [ "$vision_mode" != off ]; then
  echo "Using local mmproj: $mmproj"
fi
export MODEL_PATH="$model"
export VISION_MODE="$vision_mode"
export MMPROJ_PATH="$mmproj"
export PYTHONNOUSERSITE=1
exec "$root/tools/run_qwen4_server.sh" "$@"
