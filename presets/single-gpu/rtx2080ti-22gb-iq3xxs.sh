#!/usr/bin/env bash
# Shale v0.6.1-single-gpu Preset: 1x Modded NVIDIA RTX 2080 Ti 22GB (sm_75, 616 GB/s)
# Model: ISTA-DASLab Qwen4-35B-A3B GSQ-RCO IQ3_XXS (ONLY adapted single-GPU model; blk.40 MTP is BUILT IN — NO separate MTP download needed!)
# Note: qwen4-draft-80512-bilingual.bin is a ~315 KB locally generated draft vocab table (tools/build_draft_vocab.py), NOT an MTP model.
set -euo pipefail

SHALE_BIN="${SHALE_BIN:-./build-shale-sm75/strata-poly}"
MODEL_PATH="${MODEL_PATH:-/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"
DRAFT_VOCAB="${DRAFT_VOCAB:-/path/to/qwen4-draft-80512-bilingual.bin}"

if [[ ! -x "${SHALE_BIN}" ]]; then
  echo "[ERROR] Missing strata-poly binary: ${SHALE_BIN}" >&2
  echo "        Build first: cmake -S engine -B build-shale-sm75 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75-real -DSTRATA_GEOMETRY=flash_next -DSTRATA_ENABLE_CUDA=ON && cmake --build build-shale-sm75 --target strata-poly -j" >&2
  exit 1
fi
if [[ ! -s "${MODEL_PATH}" ]]; then
  echo "[ERROR] Missing model GGUF: ${MODEL_PATH} (see MODELS.md for verified HF / hf-mirror URLs)" >&2
  exit 1
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export STRATA_PF_I8MMA_TURING=1
export STRATA_Q8_V70=1
export STRATA_GDN_MMA_TURING=1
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
export STRATA_DENSE_V05=1
export STRATA_GR_V05=15
export STRATA_GDN_V05=1
export STRATA_D4_V05=15
export STRATA_MOE_V05=1
export STRATA_D6B_V05=7
export STRATA_GPU_PENALTY_V05=1
export STRATA_PF_LONGCTX_V06=3
export STRATA_MOE_CTA_V06=1
export STRATA_PF_512K_V06=1
export STRATA_DHQ4_FINALIZE_FAST=1
export STRATA_DECODE_BUBBLE_V06=15
export STRATA_DEC_512K_V06=3
export STRATA_BF16_GEMV_V06=3

EXTRA_ARGS=()
if [[ -s "${DRAFT_VOCAB}" ]]; then
  EXTRA_ARGS+=(--draft-vocab-file "${DRAFT_VOCAB}")
else
  echo "[INFO] Draft vocab not found at ${DRAFT_VOCAB}; falling back to --draft-vocab 151552 (generate via tools/build_draft_vocab.py for +34.6% draft speed)." >&2
  EXTRA_ARGS+=(--draft-vocab 151552)
fi

exec "${SHALE_BIN}" \
  --model "${MODEL_PATH}" \
  --kv q8_0 \
  --kv-resident 262144 \
  --max-context 524288 \
  --prompt-batch 2048 \
  --lookup 3 \
  --window 8 \
  --vram-pool \
  --expert-swaps 0 \
  --cpu-share 0 \
  --temperature 0.7 \
  --top-p 0.9 \
  "${EXTRA_ARGS[@]}" \
  "$@"
