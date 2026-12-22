#!/usr/bin/env bash
# Shale v0.8.2-tp2 Preset: 2x Modded NVIDIA RTX 2080 Ti 22GB NVLink TP=2 (sm_75, 44 GiB VRAM, stock 250W PL)
# Model: ISTA-DASLab Qwen4-35B-A3B-GSQ-RCO-Q4_K_S (20.92 GiB, 39/40 IQ4_XS 0-spill SoA MoE, BUILT-IN blk.40 MTP!)
# Verified Metrics (Pure-VRAM 1M 19.3/19.5 GiB, 0 eviction):
#   - Built-in blk.40 MTP W=16 CODE16K Peak (NO external MTP needed!): 958.8 tok/s (T=0.7, PF 9,847) / 941.9 (T=0.0)
#   - DFlash2 W=8 Daily / CODE16K: 432-444 tok/s / 697.9 tok/s
#   - True 1M Full-VRAM Cold PF / Decode: 6,107 / 272 tok/s
# Usage:
#   DRAFT_MODE=df2 bash presets/dual-gpu-tp2/rtx2080ti-22gb-tp2-gsq-q4ks-1m.sh  # Daily DFlash2 W=8 (default)
#   DRAFT_MODE=mtp bash presets/dual-gpu-tp2/rtx2080ti-22gb-tp2-gsq-q4ks-1m.sh  # Built-in blk.40 MTP W=16 peak
set -euo pipefail

SHALE_BIN="${SHALE_BIN:-./build-shale-sm75/strata-poly}"
MODEL_PATH="${MODEL_PATH:-/path/to/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf}"
DRAFT_VOCAB="${DRAFT_VOCAB:-/path/to/qwen4-draft-80512-bilingual.bin}"
DRAFT_MODE="${DRAFT_MODE:-df2}"                        # df2 (DFlash2 W=8) | mtp (built-in blk.40 W=16)
DFLASH2_DIR="${DFLASH2_DIR:-/path/to/dflash2}"

if [[ ! -x "${SHALE_BIN}" ]]; then
  echo "[ERROR] Missing strata-poly binary: ${SHALE_BIN}" >&2
  exit 1
fi
if [[ ! -s "${MODEL_PATH}" ]]; then
  echo "[ERROR] Missing model GGUF: ${MODEL_PATH} (see MODELS.md; also ensure shard 00002 symlink -> ngram-BF16.gguf exists in same dir)" >&2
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
export STRATA_MOE_CTA_V06=2
export STRATA_PF_512K_V06=15
export STRATA_DHQ4_FINALIZE_FAST=1
export STRATA_DECODE_BUBBLE_V06=15
export STRATA_DEC_512K_V06=3
export STRATA_BF16_GEMV_V06=3
export STRATA_Q8_OUTPUT_SOA=1
export STRATA_KQ_SOA=1
export STRATA_MOE_DET=1
export STRATA_SUFFIX_CURSOR=0
export STRATA_PF_F16ACC_SM75=3
export STRATA_PF_F16ACC_MIN_N=256
export STRATA_TP2_HC_SPLIT=1
export STRATA_TP2_MOE64=1
export STRATA_GR_UP_512=1
export STRATA_GR_UP_TC_512=1
export STRATA_GR_DOWN_SPLITS=16
export STRATA_TP2_AG_SKIP_F32=1
export STRATA_TP2_FO_F16=1
export STRATA_TP2_F16W_CACHE=1
export STRATA_TP2_DRAFT_HEAD_SPLIT=1
export STRATA_TP2_ASYNC_NVLINK=1
export STRATA_TP2_GR_DIRECT_F16=1
export STRATA_TP2_GR_LO_F16=1
export STRATA_GR_BF16_TC=1
export STRATA_TP2_BEHIND_STATES=1
export STRATA_Q8_SOA_SMEM=1
export STRATA_GR_BF16_TO_Q8=1
export STRATA_Q6K_M8_4W=1
export STRATA_Q6K_M16_4W=1
export STRATA_SHEXP_M16=1
export STRATA_Q8_IMMA_BFLY=1
export STRATA_BF16_M16=1
export STRATA_BF16_M16_U4=0
export STRATA_POLY_DF2_QUANT=q4_0
export STRATA_DCUT=1
export STRATA_DF2_BREAKER=0
export STRATA_DCUT_SLOPE_FLOOR=0.03
export STRATA_SPEC_ALPHA=1.00
export STRATA_TP2_MOE_CTAS=102
export STRATA_TP2_MTP=1
export STRATA_GPU_SAMPLE=1
export STRATA_TP2_GPU_SAMPLE=1
export STRATA_TP2_TOPK32_1PASS=1
export STRATA_TP2_MTP_SPEC=1

DRAFT_ARGS=()
if [[ "${DRAFT_MODE}" == "mtp" ]]; then
  # Uses built-in blk.40 MTP inside GSQ-RCO-Q4_K_S (NO --draft-model needed!)
  DRAFT_ARGS+=(--window 16)
elif [[ "${DRAFT_MODE}" == "df2" ]]; then
  if [[ ! -s "${DFLASH2_DIR}/model.safetensors" ]]; then
    echo "[ERROR] Missing DFlash2 weights in ${DFLASH2_DIR} (see MODELS.md, or set DRAFT_MODE=mtp to use built-in MTP)" >&2
    exit 1
  fi
  DRAFT_ARGS+=(--dflash2 "${DFLASH2_DIR}" --window 8)
else
  echo "[ERROR] Unsupported DRAFT_MODE=${DRAFT_MODE} (use df2 or mtp)" >&2
  exit 1
fi

VOCAB_ARGS=()
if [[ -s "${DRAFT_VOCAB}" ]]; then
  VOCAB_ARGS+=(--draft-vocab-file "${DRAFT_VOCAB}")
else
  VOCAB_ARGS+=(--draft-vocab 151552)
fi

exec "${SHALE_BIN}" \
  --tp 2 \
  --model "${MODEL_PATH}" \
  --kv q8_0 \
  --vram-pool \
  --max-context 1048576 \
  --vram-reserve-mib 256 \
  --prompt-batch 4096 \
  --lookup 3 \
  --expert-swaps 0 \
  --cpu-share 0 \
  "${VOCAB_ARGS[@]}" \
  --temperature 0.7 \
  --top-p 0.9 \
  "${DRAFT_ARGS[@]}" \
  "$@"
