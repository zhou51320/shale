#!/bin/sh
# Start the bundled Shale API server against a model already present on disk.
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
model=${MODEL_PATH:-}
vocab=${DRAFT_VOCAB:-"$root/model-data/qwen4-draft-131072-enzh.bin"}
tokenizer="$root/model-data/tokenizer"
python="$root/python/bin/python3.12"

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
export LD_LIBRARY_PATH="$root/lib:$root/python/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

config="$root/model-data/serve-config.json"
MODEL_PATH="$model" DRAFT_VOCAB="$vocab" TOKENIZER_PATH="$tokenizer" \
  BUNDLE_ROOT="$root" "$python" - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["BUNDLE_ROOT"])
config = json.loads((root / "presets/rtx2080ti-22gb-mod.json").read_text(encoding="utf-8"))
config.pop("_comment", None)
config["exe"] = str(root / "engine/strata-poly")
config["model"] = os.environ["MODEL_PATH"]
config["tokenizer"] = os.environ["TOKENIZER_PATH"]
config["host"] = os.environ.get("HOST", "127.0.0.1")
config["port"] = int(os.environ.get("PORT", "8080"))
config["env"]["STRATA_GDN_MMA"] = "1"
args = config["args"]
clean = []
i = 0
while i < len(args):
    if args[i] == "--draft-model":
        i += 2
        continue
    if args[i] == "--draft-vocab-file":
        clean.extend((args[i], os.environ["DRAFT_VOCAB"]))
        i += 2
        continue
    clean.append(args[i])
    i += 1
config["args"] = clean
(root / "model-data").mkdir(exist_ok=True)
(root / "model-data/serve-config.json").write_text(
    json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
PY

exec "$python" -m serve.server --engine strata --config "$config" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8080}" "$@"
