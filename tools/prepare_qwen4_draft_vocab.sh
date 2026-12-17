#!/bin/sh
# Extract the exact Qwen4 tokenizer from a local GGUF shard and build Shale's
# compact, wave-aligned 80,512-entry EN+ZH draft vocabulary. This script uses only files in the
# offline bundle; it never contacts Hugging Face, ModelScope, or the network.
set -eu

usage() {
  cat <<'EOF'
Usage: tools/prepare_qwen4_draft_vocab.sh MODEL-IQ3_S-00001-of-00002.gguf [OUTPUT.bin]

The first GGUF shard contains the tokenizer metadata. The default output is
<bundle>/model-data/qwen4-draft-80512-bilingual.bin. The original model and its
second PLE/ngram shard stay in their existing local directory. The extracted
tokenizer is kept at <bundle>/model-data/tokenizer for the API server.
EOF
}

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ] || [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  usage
  [ "$#" -eq 1 ] && exit 0
  exit 2
fi

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
model=$(CDPATH= cd -- "$(dirname -- "$1")" && pwd -P)/$(basename -- "$1")
out=${2:-"$root/model-data/qwen4-draft-80512-bilingual.bin"}
mkdir -p "$(dirname -- "$out")" "$root/model-data"

if [ ! -f "$model" ]; then
  echo "error: model shard not found: $model" >&2
  exit 2
fi
if [ ! -x "$root/python/bin/python3.12" ]; then
  echo "error: bundled Python runtime is missing; extract the complete offline bundle" >&2
  exit 2
fi
if [ -e "$out" ]; then
  echo "error: refusing to overwrite existing vocabulary: $out" >&2
  exit 2
fi
if [ -e "$root/model-data/tokenizer" ]; then
  echo "error: refusing to overwrite existing tokenizer: $root/model-data/tokenizer" >&2
  exit 2
fi

export PYTHONHOME="$root/python"
export PYTHONPATH="$root/python-packages:$root/terminal:$root/terminal/tools"
export PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH="$root/lib:$root/python/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONHASHSEED=0

work=$(mktemp -d "$root/model-data/tokenizer.XXXXXX")
trap 'rm -rf "$work"' EXIT HUP INT TERM

"$root/python/bin/python3.12" -S "$root/terminal/tools/strata_tokenizer.py" --gguf "$model" --out "$work"
"$root/python/bin/python3.12" -S "$root/tools/build_draft_vocab.py" \
  --k 80512 --mode bilingual-balanced --wave-align 2176 \
  --tokenizer "$work/tokenizer" --out "$work/draft.bin"

expected_bytes=$((80512 * 4))
actual_bytes=$(wc -c < "$work/draft.bin" | tr -d '[:space:]')
if [ "$actual_bytes" -ne "$expected_bytes" ]; then
  echo "error: expected an 80,512-entry int32 vocabulary ($expected_bytes bytes); got $actual_bytes bytes" >&2
  exit 1
fi
mv "$work/draft.bin" "$out"
mv "$work/tokenizer" "$root/model-data/tokenizer"
sha256sum "$out"
echo "Draft vocabulary ready: $out"
