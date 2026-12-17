# Shale v0.6 Hardware Presets (`sm_75` Turing)

> **Honesty & Verification Policy**: We strictly label which presets have been **locally benchmarked on physical hardware** vs. which are **VRAM-budgeted reference configurations** calculated from model/KV/expert memory footprints. We never fabricate throughput numbers for untested cards. All paths use `/path/to/...` placeholders.

| Preset File | Target GPU (`sm_75`) | VRAM / Bandwidth | Status | Recommended Quant & Strategy |
| :--- | :--- | :---: | :---: | :--- |
| [`rtx2080ti-22gb-mod.sh`](./rtx2080ti-22gb-mod.sh) / [`.json`](./rtx2080ti-22gb-mod.json) | **Modded RTX 2080 Ti 22GB** | 22 GiB / 616 GB/s *(sweet spot: 7400 MHz MEM / +90 MHz GR)* | **Hardware-Verified (`v0.6`)** | `Qwen4-35B-A3B` (`SC117` abliterated `GSQ-RCO IQ3_XXS`) + `qwen4-draft-80512-bilingual.bin` + `1207 MTP`, **10,496/10,496 experts 100% VRAM-resident**, **`256K` pure VRAM hot ring (`--kv-resident 262144`) + `512K` UVA hybrid ring (`--max-context 524288`)**, steady peak **`~21.0–21.3 GiB`**, `T=0.7, top_p=0.9`, `answer_room: false`, `min_max_tokens: 32768`. |
| [`tesla-t4-16gb.sh`](./tesla-t4-16gb.sh) | **NVIDIA Tesla T4 16GB** | 16 GiB / 320 GB/s | **VRAM-Budget Reference** *(untested locally)* | `Qwen4-35B-A3B` (`IQ3_XXS` / `IQ2_S`) with `--vram-pool` dynamic expert streaming (`--kv-resident 8192`, `STRATA_LMHEAD_PRUNE_SM75=0` to save 225 MiB for resident experts). |
| [`rtx2080ti-11gb.sh`](./rtx2080ti-11gb.sh) | **Stock RTX 2080 Ti 11GB** | 11 GiB / 616 GB/s | **VRAM-Budget Reference** *(untested locally)* | `Qwen4-35B-A3B` (`IQ3_XXS` / `IQ2_XXS`) with partial VRAM expert pool + CPU/PCIe expert offload (`--kv-resident 4096`, `STRATA_LMHEAD_PRUNE_SM75=0`), or 7B–14B dense / smaller MoE models 100% in VRAM. |

> **Generating `qwen4-draft-80512-bilingual.bin`**: Use [`tools/build_draft_vocab.py`](../tools/build_draft_vocab.py) with `--k 80512 --mode bilingual-balanced --wave-align 2176` to build the compact `80,512`-row wave-aligned EN+ZH+Code draft vocabulary (saving `84 MiB` VRAM and cutting Draft Head time by `-34.6%` vs 131K), or omit `--draft-vocab-file` and pass `--draft-vocab 151552`.

> **Quantized Model & Anti-Reasoning-Loop Notice**: For best stability, match the verified **`GSQ-RCO IQ3_XXS` (`3.25 bpw` mixed-precision)** quant (or use a higher-bit quant like `Q4_K_M` / `UD-Q4_K_XL` if VRAM permits) — other aggressive `IQ3_XXS` builds (e.g., `UD-IQ3_XXS`) are far more prone to repetitive thinking and CoT collapse. Always keep non-greedy sampling (`T=0.7, top_p=0.9`) and `"reasoning_loop_recovery": "recover"` enabled in server mode; avoid high default `presence_penalty` unless troubleshooting an alternative quant.

> **Do NOT Enable GPU Vision Tower Yet**: Shale has not yet developed a dedicated GPU vision tower co-residency path for 22GB single-card setups. Enabling `vision.gpu: true` consumes `~1.1 GiB` extra VRAM (causing OOM with `256K` hot-ring KV or severe throughput drops). Keep `"vision": { "gpu": false }` (CPU vision) or disable vision for text-only deployments.

> **Preventing Client 4K/8K Truncation (`min_max_tokens`)**: Many OpenAI-compatible frontends send small default `max_tokens` (e.g. `4096` or `8192`), which silently truncates long `<think>` + code responses. Setting `"min_max_tokens": 32768` and `"answer_room": false` in the server JSON automatically raises client requests with `256 <= max_tokens < 32768` up to `min(32768, remaining_context)` while leaving short probes (`< 256`) untouched.

> **Clock Sweet Spot (Modded 2080 Ti 22GB)**: In P2 compute state, `MEM=+1200` (~7,400 MHz effective) + `GR=+90 MHz` delivers the best sustained throughput without thermal throttling. Higher core offsets (`GR=+120 MHz`) hit 75–77°C under sustained load and throttle below `+90 MHz`.

## Environment Variable Reference (`v0.1` → `v0.6`)

Every Shale optimization can be individually disabled with `=0` for strict A/B testing (`ALL=0` cleanly reverts to the unmodified baseline).

### Core Baseline (`v0.1` → `v0.3.5`)

| Env Var | Default | Release | Effect |
| :--- | :---: | :---: | :--- |
| `STRATA_PF_I8MMA_TURING` | `1` | `v0.1` | Turing `sm_75` INT8 TC prefill GEMM |
| `STRATA_Q8_V70` | `1` | `v0.1` | Vectorized `q8_0` KV attention |
| `STRATA_GDN_MMA_TURING` | `1` | `v0.1` | Turing FP16 dual-`m16n8k8` GDN prefill (`2.95×` GDN speedup) |
| `STRATA_DECODE_GRAPH_SM75` | `1` | `v0.1` | Whole-Trunk 40-layer CUDA Graphs + Lazy Hot-Ring KV Mirror |
| `STRATA_DECODE_KERNELS_SM75` | `1` | `v0.1` | Bank-free 128-th `m8n8k16` INT8 TC dense & GR kernels |
| `STRATA_DECODE_P3_SM75` | `1` | `v0.1` | `IQ3_S/XXS` grouped MoE INT8 TC + `n_out=2048` K-split |
| `STRATA_LMHEAD_PRUNE_SM75` | `1` | `v0.1` | Exact Split-3/3 pruned LM Head (`temp==0` only; costs 225.6 MiB VRAM) |
| `STRATA_PF_SM75_COMPACT` | `1` | `v0.2` | 64 KiB SMEM compaction unlocking `NJ=8 / 512 th` for `Q5_K/Q4_K` prefill |
| `STRATA_DECODE_V02_SM75` | `1` | `v0.2` | Decode glue fusion (`route_and_group`, `q4_gr_norm_v4`, `combine_v4`, `gr_down >= 3`) |
| `STRATA_IQ3_SOA` / `STRATA_IQ2_SOA` | `1` | `v0.3` / `v0.3.3` | Tile-Local SoA + universal `5×5` persistent `IQ2/IQ3` MoE megakernel (`39/40` layers) |
| `STRATA_DENSE_SOA` / `STRATA_Q8_DENSE_SOA` | `1` | `v0.3` | `0 B`-padding `R_TILE=32` K-Quant/`IQ4_XS` & Dual-Plane `Q8_0` SoA dense kernels |
| `STRATA_GPU_SAMPLE` | `1` | `v0.3` | Full-vocab GPU `T > 0` sampling eliminating 320 MB D2H copies |
| `STRATA_UVA_QSA` | `1` | `v0.3.1` | UVA hybrid hot/cold ring QSA (`256K` VRAM hot ring + `512K` UVA, `0 B` extra VRAM) |
| `STRATA_SPEC_REJECT` | `1` | `v0.3.4` | 100% lossless GPU Leviathan speculative rejection sampling + `0.90` 1-hot gate |
| `STRATA_TAIL_GRAPH` | `1` | `v0.3.4` | Verify-Tail CUDA Graph capturing `copy2 → output_rows → LM head → gpu_sample` |
| `STRATA_Q6K_IMMA_ALLM` | `1` | `v0.3.4` | `Q6_K IMMA.8816` persistent LM Head across all `M=3..8` |
| `STRATA_DENSE_SPLITK4` | `1` | `v0.3.4` | 68-SM deterministic 4-Warp Split-K wave-tail fix |
| `STRATA_QSA_INDEX_OPT` | `1` | `v0.3.5` | 8-lane subwarp `__ldcs` QSA score + 3-kernel Turing `MATCH.ANY` Split-N Top-K (`2.09×`) |

### Prefill Overhaul (`v0.4` · `M1–M15`, `2.11×` 16K Cold Prefill, `0 B` Extra VRAM)

| Env Var | Default | Milestone | Effect |
| :--- | :---: | :---: | :--- |
| `STRATA_PF_QSA_UNION` | `1` | `M1` | QSA Union SMEM bitmap sparse-page prefetch |
| `STRATA_PF_I8M_M2A` / `STRATA_PF_I8M_K128` | `1` | `M2` | Compact MoE task table + zero-spill `i8m_k128` (`NJ=8` 2-CTA / `NJ=2` 3-CTA) |
| `STRATA_PF_GDN_SM75` | `1` | `M3` | Turing `sm_75` 2-CTA/SM zero-spill GDN MMA kernel (`1.49×` GDN speedup) |
| `STRATA_PF_M4_FUSE` .. `STRATA_PF_M6_OPT` | `1` / `15` | `M4–M6` | Zero-ULP in-place GR/GDN `i8m` fusion, `gemm_f32_n1_v4`, `cublasSgemm`, 16 MB embed broadcast |
| `STRATA_PF_M7_OPT` / `STRATA_PF_M9_OPT` | `1` | `M7, M9` | Full-rate Turing FP16 TC for BF16 GEMM (`zero-VRAM xh_f16`) & QSA indexer score (`4.65×`) |
| `STRATA_PF_M8_OPT` | `7` | `M8` | Fused sliding-window `conv4+gdn_norm`, `mul_sigmoid_v4+i8m` & async DMA state D2H |
| `STRATA_PF_M10_FP16TC` | `1` | `M10` | Full-rate FP16TC dense K-quant & `Q8_0` SoA dequant + direct FP16 epilogue (`+421.7 tok/s`) |
| `STRATA_PF_M11_OPT` | `7` | `M11` | GR FP16 pipeline, `256/4` `down_inject` FP16TC split & `moe_sum` `mul_sigmoid` fusion |
| `STRATA_PF_M12_OPT` | `15` | `M12` | MoE `{32,64}` binning, `NJ=4`, SMEM codebooks & native `IQ1_M (T=29)` `i8m_k128` |
| `STRATA_PF_M13_OPT` | `15` | `M13` | Single-plane FP16TC GDN, `B.wqkv_gate`/`gdn_out_v4` direct FP16 & dead FP32 skip |
| `STRATA_PF_M14_OPT` | `7` | `M14` | MoE `dx_/gu_` FP16 128-bit dead-SMEM epilogue, `swiglu_f16` & Dual-KV `Bc=16` QSA Union |
| `STRATA_PF_M15_OPT` | `14` | `M15` | GDN `qkv_` FP16 direct, `B.wo` direct FP16→GR & half-size FP16 Embed H2D (`bit0` opt-in) |

### Decode & GPU Penalty Overhaul (`v0.5` · `D1–D6-D`)

| Env Var | Default | Milestone | Effect |
| :--- | :---: | :---: | :--- |
| `STRATA_DENSE_V05` | `1` | `D1` | Converged dense SoA Split-K 2W/16W & BF16 router Split-K |
| `STRATA_GR_V05` | `15` | `D2` | Fused GR down TC, deferred MoE+GR norm, multi-CTA `gate_mean` & SharedExp SwiGLU+Q8_1 |
| `STRATA_GDN_V05` | `1` | `D3` | Zero-snapshot GDN ping-pong state banks + lightweight 0-ULP replay |
| `STRATA_D4_V05` | `15` | `D4` | Single-graph GDN bank swap, `1× embed+at_` fusion, zero-memcpy tail, Layer-0 PLE overlap & spin sync |
| `STRATA_MOE_V05` | `1` | `D5` | Multi-CTA zeroing + SMEM bitmask dedup for `route_and_group_lpt` |
| `STRATA_D6B_V05` | `7` | `D6-B` | Fused K+V UVA ring store, 68-SM `fdec` Split-KV & `reduce+gate+Q8_1` fusion |
| `STRATA_GPU_PENALTY_V05` | `1` | `D6-D` | Zero-spill full-GPU sliding-window penalty kernel, Tail Graph mode 4 & lossless spec-reject under penalties |

### 512K Long-Context, Decode-Bubble & Draft-Head Overhaul (`v0.6` · `5,955 tok/s` 16K PF / `583.8 tok/s` Code / `510K` `3,988` PF & `188` DEC)

| Env Var | Default | Milestone | Effect |
| :--- | :---: | :---: | :--- |
| `STRATA_PF_LONGCTX_V06` | `3` | `v0.6` | `bit0`: 2-pass `float4` + `MATCH.ANY` SMEM QSA Top-K; `bit1`: L2-friendly multi-T FP16 TC QSA Score (`0-ULP`) |
| `STRATA_MOE_CTA_V06` | `1` | `v0.6` | Universal SM-aware persistent MoE CTA sizing (`2×SM@M2..6`, `3×SM@M7..8`) |
| `STRATA_PF_512K_V06` | `1` | `v0.6` | `bit0`: Coalesced 2KB/block UVA cold-KV burst staging pool (`+34.5%` 510K PF); `bit1` (`=3` opt-in): FP16 `idx_pool` (`-266 MiB` net VRAM) |
| `STRATA_DHQ4_FINALIZE_FAST` | `1` | `v0.6 A-1` | `O(1)` 1-hot early exit (`top1_raw >= 0.90`) + 4-pass `MATCH.ANY` Top-64 bitonic `spec_finalize` (`-34.6%` Draft Head time with `80,512` bilingual vocab) |
| `STRATA_DECODE_BUBBLE_V06` | `15` | `v0.6 A-2a` | Eliminate CUDA Graph recaptures (`room >= 2048`), RAM poll stalls & embed→L0 gap via `O(1)` flat caches |
| `STRATA_DEC_512K_V06` | `3` | `v0.6` | `0 B`-extra-VRAM per-layer GPU cross-step cold-block cache & 15-bit QSA Top-K for `256K–512K` decode (`188.0 tok/s` at `510K`) |
| `STRATA_BF16_GEMV_V06` | `3` | `v0.6 A-3a` | Low-register Split-K (`bit0`: `M2..8`) & `uint4` 4-row BF16 GEMV (`bit1`: `M1`) for `sm_75` |
