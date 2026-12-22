#!/usr/bin/env bash
# Shale v0.6 Preset: NVIDIA Tesla T4 16GB (sm_75, 320 GB/s, 70W TDP)
# Status: VRAM-BUDGET REFERENCE PRESET (not locally benchmarked on physical T4 hardware)
#
# Memory Budget Notes (16 GiB VRAM):
# - Fixed non-expert Qwen4-35B-A3B IQ3_XXS/IQ3_S weights + workspace + 8K q8_0 KV ring ≈ ~5.5–6.0 GiB.
# - Leaves ~9.5–10 GiB for Strata's dynamic VRAM expert pool (~75–85% of routed experts resident in VRAM;
#   LRU/prefetch swaps remaining cold experts over PCIe).
# - Disabling STRATA_LMHEAD_PRUNE_SM75=0 returns 225.6 MiB directly to the expert pool;
#   set =1 if you prefer faster greedy LM Head over ~180 extra resident experts.
# - Using IQ2_S / IQ2_XXS GGUF enables near-100% VRAM residency on 16 GB T4.
set -euo pipefail

SHALE_BIN="${SHALE_BIN:-./build-shale-sm75/strata-poly}"
MODEL_PATH="${MODEL_PATH:-/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf}"
DRAFT_VOCAB="${DRAFT_VOCAB:-/path/to/qwen4-draft-80512-bilingual.bin}"

export STRATA_PF_I8MMA_TURING=1
export STRATA_Q8_V70=1
export STRATA_GDN_MMA_TURING=1
export STRATA_DECODE_GRAPH_SM75=1
export STRATA_DECODE_KERNELS_SM75=1
export STRATA_DECODE_P3_SM75=1
export STRATA_LMHEAD_PRUNE_SM75=0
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

# Default non-greedy sampling avoids long-context greedy loops; pass --temperature 0 for deterministic runs.
exec "${SHALE_BIN}" \
  --model "${MODEL_PATH}" \
  --kv q8_0 \
  --kv-resident 8192 \
  --max-context 131072 \
  --prompt-batch 1024 \
  --lookup 3 \
  --window 6 \
  --vram-pool \
  --draft-vocab-file "${DRAFT_VOCAB}" \
  --temperature 0.7 \
  --top-p 0.9 \
  "$@"
