#!/bin/sh
# Start the offline Shale API with a persistent, user-edited JSON run config.
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
config=${1:-"$root/config/qwen4-iq3-s-vision.json"}
if [ "$#" -gt 0 ]; then shift; fi
case "$config" in
  /*) ;;
  *) config="$root/$config" ;;
esac

python="$root/python/bin/python3.12"
if [ ! -x "$python" ]; then
  echo "Bundled Python runtime not found: $python" >&2
  echo "Extract the complete Shale offline bundle first." >&2
  exit 2
fi
if [ ! -f "$config" ]; then
  echo "Run config not found: $config" >&2
  exit 2
fi

cd "$root"
export PYTHONHOME="$root/python"
export PYTHONPATH="$root/python-packages:$root/terminal:$root/terminal/tools"
export PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH="$root/lib:$root/python/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

exec "$python" -S -m serve.server --engine strata --config "$config" --offline "$@"
