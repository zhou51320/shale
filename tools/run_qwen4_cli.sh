#!/bin/sh
# Run Shale's Qwen4 22 GB single-card profile directly (without the HTTP server).
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
model=${MODEL_PATH:-}
vocab=${DRAFT_VOCAB:-"$root/model-data/qwen4-draft-131072-enzh.bin"}
if [ -z "$model" ] || [ ! -f "$model" ]; then
  echo "Set MODEL_PATH to your local IQ3_S GGUF first shard." >&2
  exit 2
fi
if [ ! -f "$vocab" ]; then
  echo "Prepare the local model's 131K draft vocabulary with:" >&2
  echo "  $root/tools/prepare_qwen4_draft_vocab.sh '$model'" >&2
  exit 2
fi

export LD_LIBRARY_PATH="$root/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export STRATA_GDN_MMA=1
export STRATA_GDN_MMA_TURING=1
export STRATA_PF_I8MMA_TURING=1
export STRATA_Q8_V70=1
export STRATA_DECODE_GRAPH_SM75=1
export STRATA_DECODE_KERNELS_SM75=1
export STRATA_DECODE_P3_SM75=1
export STRATA_LMHEAD_PRUNE_SM75=1
export STRATA_PF_SM75_COMPACT=1
export STRATA_DECODE_V02_SM75=1
export STRATA_UVA_QSA=1
export STRATA_SPEC_REJECT=1
export STRATA_TAIL_GRAPH=1
export STRATA_Q6K_IMMA_ALLM=1
export STRATA_DENSE_SPLITK4=1
export STRATA_QSA_INDEX_OPT=1

exec "$root/engine/strata-poly" \
  --model "$model" \
  --kv q8_0 \
  --kv-resident 131072 \
  --max-context 524288 \
  --prompt-batch 2048 \
  --lookup 3 \
  --window 8 \
  --vram-pool \
  --expert-swaps 0 \
  --cpu-share 0 \
  --draft-vocab-file "$vocab" \
  "$@"
