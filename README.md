# Shale (v0.5)

**High-efficiency LLM inference engine pushing legacy & budget NVIDIA GPUs to their silicon limits — engineered at the register & SASS level for NVIDIA Turing (`sm_75`).**

> **Upstream Attribution & License**: **Shale** is a downstream fork of **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)** (by VecSzn and the PolyStrata contributors) and **[Strata](https://github.com/Niko1221/Strata)** (by Niko1221 and the Strata contributors). Full upstream Git commit history and the original MIT [`LICENSE`](./LICENSE) are preserved intact.

[中文文档 (`README_ZH.md`)](./README_ZH.md) · [Hardware Presets (`presets/`)](./presets/README.md) · [131K Bilingual Draft Vocab Builder (`tools/build_draft_vocab.py`)](./tools/build_draft_vocab.py) · [Reproducible Quality & Profiling Benchmarks (`benchmarks/shale_v02/`)](./benchmarks/shale_v02/README.md) · [TU102 `IMMA.8832.S4` Experiment (`experiments/turing_int4_tc/`)](./experiments/turing_int4_tc/README.md)

---

## Headline Results — Single Modded RTX 2080 Ti 22GB (`sm_75`, 320W) · `Qwen4-35B-A3B`

- **Hardware**: Single modded **NVIDIA RTX 2080 Ti 22GB** (`TU102`, Turing `sm_75`, 68 SMs, 352-bit GDDR6 **616 GB/s** @ 7400 MHz MEM / +90 MHz GR sweet spot, 320W TDP, 64 KiB max dynamic SMEM, no `cp.async`, no native BF16/FP8) + Intel Xeon E5-2698B v3 (2014 Haswell-EP) + 128 GB DDR3 + PCIe 3.0.
- **Model & Memory Footprint**: `Qwen4-35B-A3B` (`SC117` weight-level abliterated **`GSQ-RCO IQ3_XXS`**, 40 Trunk layers [30 GDN + 10 QSA] + 1 MTP layer `qwen4-mtp-1207.gguf`, 256 routed experts / 8 active), **`10,496 / 10,496` experts 100% VRAM-resident** (`0` CPU spill), **`128K` pure VRAM hot ring (`--kv-resident 131072`) + `512K` UVA hybrid ring (`--max-context 524288`)**, steady peak **`~19.3 GiB`** VRAM.

| Workload (`Shale v0.5`, single RTX 2080 Ti 22GB, 320W) | Setting | Measured Throughput / Result |
| :--- | :---: | :--- |
| **16K Cold Prefill (`code16k`)** | `cached=0`, 16,384 tok | **`5,711–5,737 tok/s`** steady · **`5,941.6 tok/s` peak** (**`2.76 s`**, **`2.11×`** vs `v0.3.5`; `nsys` strict PF **`5,806.6 tok/s`**) |
| **4K Code Decode (Production Sampling)** | `T=0.7, top_p=0.9` | **`534.1 tok/s`** (non-greedy production sampling breaks 530+ tok/s) |
| **16K Long-Context Code Decode** | `T=0`, 16K ctx | **`505.8–511.1 tok/s`** (`cf128` short code fix **`461.7–464.7 tok/s`**) |
| **40-Turn Live Complex Task (3D Pelican)** | `T=0.7, top_p=0.9`, 61,299 output tok | **`245.93 tok/s`** weighted avg across **40 turns** (`56.8K` ctx): Turn 1 thinking `23,094 tok @ 207.2` · Turn 2 main code `24,831 tok @ 309.4` (**peak `315.3 tok/s`**), self-debugged 2-Bone IK rig |
| **Bilingual Chat & Full-GPU Sliding-Window Penalties** | `T=0.7` / `T=0.8 + P=0.6 (D6-D)` | Chinese **`242.1–259.2 tok/s`** · Penalized Chinese **`250.64 tok/s`** (**`+18.1%`** vs CPU fallback) · Penalized Code **`305.10 tok/s`** (**`+15.5%`**) |
| **Cross-Ring 16K UVA Overflow (`--kv-resident 8192`)** | `2×` hot-ring overflow, `STRATA_UVA_QSA=1` | Decode **`311.97 tok/s`** (**`2.34×`** vs `UVA=0` `133.14`) · Prefill **`3,417.2 tok/s`** (**`9.37×`** vs `UVA=0` `364.5`), bit-exact SHA |

### Why `GSQ-RCO IQ3_XXS` Retains ~100% BF16 Quality (Not Uniform Lossy 3-Bit)
Seeing `IQ3` in the filename often triggers skepticism about severe accuracy loss. This production stack runs ISTA-DASLab's **non-uniform mixed-precision `GSQ-RCO` allocation (`3.25 bpw` across 911 tensors)** combined with **SC117 surgical weight-level abliteration**:
- **100% BF16 / F32**: `token_embd` (`1.02 GB`), the 20.5B N-gram table (`40.96 GB`), and all norms/routers (`413` tensors) remain untouched at native precision.
- **`Q8_0` (`280` tensors) & `Q6_K / Q5_K / Q4_K` (`78` tensors)**: Shared experts, GR attention projections, and the LM Head (`output.weight: Q6_K`) stay at high precision; Gumbel-Softmax optimized codebooks (`IQ3/IQ2`) compress only the redundant 256-way routed MoE experts.
- **Verified Fidelity + Zero Refusal**: Official ISTA-DASLab benchmark average is **`76.08` vs `75.91` native BF16 (`100.2%` retention)**; `Shale v0.5` full-stack 8K audit achieves **`Top-1 = 256/256 (100.00%)`** and `meanKLD = 3.619e-06`; SC117 abliterated weights pass **`5/5`** strict boundary prompts with `0%` refusal and zero IQ drop.

---

## Version Evolution (`v0.1` → `v0.5`)

> **Benchmark Discipline**: `v0.1`–`v0.3.1` progression was measured on frozen `Qwen4-35B-A3B` (`IQ3_S`) cleanly separating Pure-SW vs `+1207 MTP`. From `v0.3.3`–`v0.5`, universal `5×5` persistent `IQ2/IQ3` MoE and the `128K` pure VRAM hot ring run `SC117` abliterated `GSQ-RCO IQ3_XXS` + `1207 MTP` + `qwen4-draft-131072-enzh.bin` with all `10,496/10,496` experts resident in VRAM.

| Release / Tag | Key Turing (`sm_75`) Architectural Breakthroughs | Verified Highlights |
| :--- | :--- | :--- |
| **`v0.1`** (`shale-v0.1-frozen`, C8–C13) | `sm_75` FP16 GDN Tensor Core (`2.95×`), Whole-Trunk 40-layer Decode CUDA Graph, bank-free 128-th `m8n8k16` INT8 TC dense/GR & `IQ3_S` MoE, 0-ULP Split-3/3 pruned LM Head (`T=0`). | Pure SW `299.1 tok/s` (`+MTP` `326.5 / 338.5 tok/s` `cf128`); `19.23 GiB` VRAM. |
| **`v0.2`** (`shale-v0.2-release`, C14–C15) | Turing 64 KiB SMEM compaction (`+640 B` fix unlocking `NJ=8 / 512 th` for `Q4_K/Q5_K` prefill), decode glue fusion (`route_and_group`, `q4_gr_norm_v4`, `combine_v4`), `float4` vectorization. | 16K prefill **`2,543.9 tok/s`**; `cf128` Pure SW **`301.0`** / `+MTP` **`342.8 tok/s`**; `19.19–19.21 GiB`. |
| **`v0.3`** (`shale-v0.3-release`, `76f086807`) | Tile-Local SoA + `S=8` Persistent MoE Megakernel (`Arch 1+2`); `sm_75` INT8-TC Flash-Decode & FP16-TC FlashAttention (`Arch 4/4B`); 1-Step MTP CUDA Graph & adaptive window (`Arch 3`); `0 B`-padding Dense/`Q8_0` Dual-Plane SoA + full-vocab GPU `T>0` sampling (`Arch 5`). | 16K prefill **`2,891.8 tok/s`**; `cf128` **`403.3 tok/s`** (`+MTP`); `D2H` cut **`-99.69%`** (`320.8 → 0.99 MB`); `18.40 GiB` VRAM. |
| **`v0.3.1`–`v0.3.5`** (`v0.3.5`, `db36253f1`) | **512K UVA hybrid hot/cold ring QSA** (`STRATA_UVA_QSA=1`), **universal `5×5` persistent `IQ2/IQ3` MoE (`39/40` layers)**, **`99.61%` Verify-Tail CUDA Graph**, **100% lossless GPU Leviathan spec-reject**, **`Q6_K IMMA.8816` all-M**, **Turing `MATCH.ANY` Split-N QSA Indexer (`2.09×`)**, and **`131,072` EN+ZH bilingual draft vocab** (fixing `-26.4 tok/s` Chinese truncation). | 16K prefill **`2,819.5 tok/s`**; live 3D pelican **`240.1 tok/s`**; `code16k` **`466.9 tok/s`**; `128K` hot ring + `512K` UVA in **`18.85 GiB`**. |
| **`v0.4`** (`shale-v0.4-m15-hotfix-release`, `M1–M15`) | **End-to-end Turing FP16 Tensor Core prefill pipeline (`0 B` extra VRAM)**: QSA Union bitmap (`M1`), zero-spill `i8m_k128` + `IQ1_M (T=29)` (`M2/M12`), 2-CTA single-plane FP16TC GDN (`M3/M13`), full-rate FP16TC Dense K-Quant/`Q8_0`/BF16 (`M7/M10`), FP16TC QSA indexer (`M9`, `4.65×`), MoE 128-bit dead-SMEM FP16 epilogue + Dual-KV `Bc=16` (`M14`), GDN `qkv_`/B.wo FP16 direct + half-size FP16 Embed H2D (`M15`). | 16K cold prefill **`2,808 → 5,571.7 med / 5,637.6–5,941.6 peak tok/s`** (**`2.00×–2.11×`**), `nsys` strict PF **`5,806.6 tok/s`**, `0.0%` M=1 decode regression, `0 B` extra VRAM. |
| **`v0.5`** (`v0.5.0`, `D1–D6-D` + `81a234f42`) | **Six-stage Turing decode & penalty overhaul**: converged Dense SoA & BF16 Router Split-K (`D1`), fused GR down TC & SharedExp SwiGLU+Q8_1 (`D2`), **zero-snapshot GDN ping-pong banks** (`D3`), single-graph bank swap + Layer-0 PLE overlap + spin sync (`D4`), SMEM bitmask `route_and_group_lpt` (`D5`), fused K+V UVA store + 68-SM `fdec` Split-KV (`D6-B`), **zero-spill full-GPU sliding-window penalty kernel + Tail Graph Mode 4 + lossless spec-reject under penalties (`D6-D`)**, plus `gdn_mma_supports_qkv_f16()` & `lin_i8m` safety guards (`81a234f42`). | 4K `T=0.7` code **`534.1 tok/s`**; 16K code **`505.8–511.1 tok/s`**; penalized ZH **`250.64 tok/s` (`+18.1%`)** & code **`305.10 tok/s` (`+15.5%`)**; 40-turn 3D pelican **`245.93 tok/s`** avg (peak **`315.3`**); 16K PF peak **`5,941.6 tok/s`**. |

### Why the `131,072` Bilingual Draft Vocabulary Matters
In `Qwen4-35B-A3B`'s 248,320-token vocabulary, IDs `[0..95k)` cover English/code/bytes while core Chinese multi-character tokens reside in `[95k..152k)`. A 98,304-row English-only draft vocabulary drops `96.6%–99.1%` of `[100k..152k)`, causing a **`-26.4 tok/s`** penalty on Chinese `<think>` segments. Building a compact **`131,072`-row bilingual draft vocabulary** (`qwen4-draft-131072-enzh.bin`, only `+36 MiB` over 98K) restores Chinese parity without slowing down English/code drafting.

---

## Verification, Quality & Zero-Spill Audit (100% PASS)

| Audit Dimension | Protocol & Scope | Verified Result | Verdict |
| :--- | :--- | :--- | :---: |
| **SASS Zero-Spill Audit** | `cuobjdump -res-usage` & `-sass` across every `v0.1`–`v0.5` Shale CUDA kernel (`i8_mma`, `gdn_mma`, `iq3_soa_moe`, `dense_soa_sm75`, `gpu_sample_sm75`, `fdec_int8tc_sm75`, `fattn_q8_sm75`, `qwen4`, `kernels`) | **`STACK == 0 && LOCAL == 0 && LDL == 0 && STL == 0`** (`0` violations across all kernels) | **PASS** |
| **`v0.5` Long-Context Logits Audit (`8K+256`)** | Full production `v0.5` all-on (`81a234f42`) vs `v0.3.5` reference (`window=1`, 8,192 prompt + 256 steps) | **`Top-1 = 256 / 256 (100.00%)`**, **`meanKLD = 3.619e-06`**, **`ΔPPL = +0.000%`**, `5,410.9 tok/s` 8K PF | **PASS** |
| **`ALL=0` 0-ULP Baseline Fallback** | All `v0.4`/`v0.5` switches `=0`, `window=1`, `2K+512` continuation vs reference | **`512 / 512` `0-ULP` bit-exact** (`meanKLD = 0.000e+00`, `ΔPPL = +0.000%`) | **PASS** |
| **Weight-Level Abliteration (`SC117`) & `GSQ-RCO`** | ISTA-DASLab official benchmark + 5-prompt boundary suite + Python `min_window` execution + 40-turn 61.3K-tok Three.js 2-Bone IK self-debug | **`76.08` vs `75.91` BF16 (`100.2%`)**; **`5 / 5`** zero refusal; `min_window` 3/3 PASS; 40-turn complex coding PASS | **PASS** |
| **`66K` Cross-32K Boundary NIAH & Cross-Ring UVA** | Multi-needle cold+hot retrieval across `--kv-resident 32768` + `16K` ctx across `--kv-resident 8192` (`2×` overflow) | **`4 / 4` (100%) exact recall**; `2×` UVA overflow **`312.0 tok/s` dec (`2.34×`) / `3,417.2 tok/s` PF (`9.37×`)**, bit-exact SHA | **PASS** |
| **Determinism & Stability (`7400/+90` Sweet Spot)** | `3/3` repeated runs + `D6-D` GPU sliding-window penalty `M=1` exactness vs CPU | **`3 / 3` bitwise exact SHA**; `M=1` GPU vs CPU penalty **`256 / 256` exact match** | **PASS** |

---

## Quick Build, 131K Bilingual Draft Vocab & Run (`sm_75` Turing)

### 1. Build (`sm_75`)
```bash
cmake -S engine -B build-shale-sm75 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="75-real" \
  -DSTRATA_GEOMETRY=flash_next \
  -DSTRATA_ENABLE_CUDA=ON

cmake --build build-shale-sm75 --target strata-poly -j $(nproc)
```

### 2. Generate the `131,072` Bilingual Draft Vocabulary (`qwen4-draft-131072-enzh.bin`)
```bash
python3 tools/build_draft_vocab.py \
  --k 131072 \
  --mode cjk-hybrid \
  --tokenizer /path/to/qwen4/tokenizer \
  --out /path/to/qwen4-draft-131072-enzh.bin
```
> Pass additional domain text directories via `--corpus /path/to/docs /path/to/code` if desired, or omit `--draft-vocab-file` and pass `--draft-vocab 151552` to use the built-in `[0..151,552)` EN+ZH prefix directly.

### 3. Run (Single Modded RTX 2080 Ti 22GB `v0.5` Preset)
```bash
export SHALE_BIN=./build-shale-sm75/strata-poly
export MODEL_PATH=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf
export DRAFT_VOCAB=/path/to/qwen4-draft-131072-enzh.bin
export MTP_SIDECAR=/path/to/qwen4-mtp-1207.gguf   # optional

./presets/rtx2080ti-22gb-mod.sh --prompt "Write a CUDA kernel for warp-level reduction." --max-new 256
```

See [`presets/README.md`](./presets/README.md) for **Modded RTX 2080 Ti 22GB** (hardware-verified `v0.5` config with `--kv-resident 131072` and `--max-context 524288`), **Tesla T4 16GB**, and **Stock RTX 2080 Ti 11GB** presets, plus the complete `v0.1`–`v0.5` environment-variable toggle matrix (`=0` cleanly reverts any individual feature).

---

## Credits & License

- Built on **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)** and **[Strata](https://github.com/Niko1221/Strata)**, with quantization foundations from GGML.
- Released under the MIT License — see [`LICENSE`](./LICENSE).
