#!/usr/bin/env bash
# Shale v0.8.2-tp2 Preset: 2x Modded NVIDIA RTX 2080 Ti 22GB NVLink TP=2 (sm_75, 44 GiB VRAM, stock 250W PL)
# Model: Qwen4-35B-A3B v4-Standard-Mixed-Q4_K_M + 39G Native BF16 PLE + DFlash2 (W=8) or External MTP (W=16)
# Verified Metrics (0-spill sm_75, Pure-VRAM 1M 20.0/19.4 GiB):
#   - MTP W=16 CODE16K Peak: 996.9 tok/s (T=0.7) / 980.8 tok/s (T=0.0, PF 8546-9719)
#   - DFlash2 W=8 Daily / CODE16K: 438-452 tok/s / 706.8 tok/s
#   - True 1M Cold PF / Decode: 6,138 / 254 tok/s (6/6 odd-tail NIAH 3/3)
# Usage:
#   DRAFT_MODE=df2  bash presets/dual-gpu-tp2/rtx2080ti-22gb-tp2-v4-q4km.sh   # Daily all-round + 1M (default)
#   DRAFT_MODE=mtp  MTP_SIDECAR=/path/to/mtp-Qwen4-35B-A3B-Q4_K.gguf bash ... # Code peak W=16 (996.9 tok/s)
set -euo pipefail

SHALE_BIN="${SHALE_BIN:-./build-shale-sm75/strata-poly}"
MODEL_PATH="${MODEL_PATH:-/path/to/Qwen4-35B-A3B-v4-Standard-Mixed-Q4_K_M.gguf}"
PLE_GGUF="${PLE_GGUF:-/path/to/Qwen4-35B-A3B-ngram-BF16.gguf}"
DRAFT_VOCAB="${DRAFT_VOCAB:-/path/to/qwen4-draft-80512-bilingual.bin}"
DRAFT_MODE="${DRAFT_MODE:-df2}"                        # df2 (daily default) | mtp (code peak W=16)
DFLASH2_DIR="${DFLASH2_DIR:-/path/to/dflash2}"
MTP_SIDECAR="${MTP_SIDECAR:-}"

if [[ ! -x "${SHALE_BIN}" ]]; then
  echo "[ERROR] Missing strata-poly binary: ${SHALE_BIN}" >&2
  exit 1
fi
if [[ ! -s "${MODEL_PATH}" ]]; then
  echo "[ERROR] Missing model GGUF: ${MODEL_PATH} (see MODELS.md for verified HF / hf-mirror URLs)" >&2
  exit 1
fi
if [[ -n "${PLE_GGUF}" ]]; then
  if [[ ! -s "${PLE_GGUF}" ]]; then
    echo "[ERROR] Missing PLE GGUF: ${PLE_GGUF} (see MODELS.md)" >&2
    exit 1
  fi
  if [[ "${PLE_GGUF}" == *PLE-Q4* || "${PLE_GGUF}" == *ple-q4* ]]; then
    echo "[WARN] Detected 4-bit PLE (${PLE_GGUF})! Strongly recommend native 39G BF16 PLE or 21.8G PLE-Q8_0 to avoid quality degradation." >&2
  fi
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
export STRATA_SPEC_ALPHA=0.88
export STRATA_TP2_MOE_CTAS=102
export STRATA_TP2_MTP=1
export STRATA_GPU_SAMPLE=1
export STRATA_TP2_GPU_SAMPLE=1
export STRATA_TP2_TOPK32_1PASS=1
export STRATA_TP2_MTP_SPEC=1

DRAFT_ARGS=()
if [[ "${DRAFT_MODE}" == "mtp" ]]; then
  if [[ -z "${MTP_SIDECAR}" || ! -s "${MTP_SIDECAR}" ]]; then
    echo "[ERROR] Missing external MTP file: ${MTP_SIDECAR:-<unset>} (see MODELS.md for mtp-Qwen4-35B-A3B-Q4_K.gguf)" >&2
    exit 1
  fi
  DRAFT_ARGS+=(--draft-model "${MTP_SIDECAR}" --window 16)
elif [[ "${DRAFT_MODE}" == "df2" ]]; then
  if [[ ! -s "${DFLASH2_DIR}/model.safetensors" ]]; then
    echo "[ERROR] Missing DFlash2 weights in ${DFLASH2_DIR} (see MODELS.md)" >&2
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

PLE_ARGS=()
if [[ -n "${PLE_GGUF}" ]]; then
  PLE_ARGS+=(--ple-gguf "${PLE_GGUF}")
fi

exec "${SHALE_BIN}" \
  --tp 2 \
  --model "${MODEL_PATH}" \
  "${PLE_ARGS[@]}" \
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
