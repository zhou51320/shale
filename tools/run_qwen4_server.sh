#!/bin/sh
# Start the bundled Shale API server against a model already present on disk.
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
model=${MODEL_PATH:-}
vocab=${DRAFT_VOCAB:-"$root/model-data/qwen4-draft-131072-enzh.bin"}
tokenizer="$root/model-data/tokenizer"
python="$root/python/bin/python3.12"
vision_mode=${VISION_MODE:-off}
mmproj=${MMPROJ_PATH:-}

if [ -z "$model" ] || [ ! -f "$model" ]; then
  echo "Set MODEL_PATH to your local IQ3_S GGUF first shard (the second PLE/ngram shard must be beside it)." >&2
  exit 2
fi
model=$(CDPATH= cd -- "$(dirname -- "$model")" && pwd -P)/$(basename -- "$model")
case "$model" in
  *-00001-of-00002.gguf) companion=${model%-00001-of-00002.gguf}-00002-of-00002.gguf ;;
  *)
    echo "MODEL_PATH must name the IQ3_S first shard ending in -00001-of-00002.gguf." >&2
    exit 2
    ;;
esac
if [ ! -f "$companion" ]; then
  model_dir=$(dirname -- "$model")
  echo "The model's second GGUF shard is missing: $companion" >&2
  echo "ModelScope stores the shared Q8_0 n-gram table under ngram/. Create the expected shard link with:" >&2
  printf '  ln -s %s %s\n' \
    "'$model_dir/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf'" \
    "'$companion'" >&2
  echo "If your n-gram file is elsewhere, replace the first path with its actual location." >&2
  exit 2
fi
if [ ! -f "$vocab" ] || [ ! -f "$tokenizer/vocab.json" ]; then
  echo "Prepare the local model's tokenizer and 131K draft vocabulary with:" >&2
  echo "  $root/tools/prepare_qwen4_draft_vocab.sh '$model'" >&2
  exit 2
fi

export PYTHONHOME="$root/python"
export PYTHONPATH="$root/python-packages:$root/terminal:$root/terminal/tools"
export PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH="$root/lib:$root/python/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

config="$root/model-data/serve-config.json"
config_args=""
if [ "$vision_mode" = off ]; then
  "$python" -S "$root/tools/configure_qwen4_server.py" \
    --bundle-root "$root" --model "$model" --vocab "$vocab" --tokenizer "$tokenizer" \
    --vision-mode off --host "${HOST:-127.0.0.1}" --port "${PORT:-8080}"
else
  if [ -z "$mmproj" ]; then
    echo "Set MMPROJ_PATH to your local Qwen4 mmproj-BF16.gguf when VISION_MODE=cpu or gpu." >&2
    exit 2
  fi
  "$python" -S "$root/tools/configure_qwen4_server.py" \
    --bundle-root "$root" --model "$model" --vocab "$vocab" --tokenizer "$tokenizer" \
    --vision-mode "$vision_mode" --mmproj "$mmproj" \
    --host "${HOST:-127.0.0.1}" --port "${PORT:-8080}"
fi

exec "$python" -S -m serve.server --engine strata --config "$config" \
  --offline --host "${HOST:-127.0.0.1}" --port "${PORT:-8080}" "$@"
