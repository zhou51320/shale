# Shale (v0.6)

**High-efficiency LLM inference engine pushing legacy & budget NVIDIA GPUs to their silicon limits — engineered at the register & SASS level for NVIDIA Turing (`sm_75`).**

> **Upstream Attribution & License**: **Shale** is a downstream fork of **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)** (by VecSzn and the PolyStrata contributors) and **[Strata](https://github.com/Niko1221/Strata)** (by Niko1221 and the Strata contributors). Full upstream Git commit history and the original MIT [`LICENSE`](./LICENSE) are preserved intact.

[中文文档 (`README_ZH.md`)](./README_ZH.md) · [Hardware Presets (`presets/`)](./presets/README.md) · [80K Bilingual-Balanced Draft Vocab Builder (`tools/build_draft_vocab.py`)](./tools/build_draft_vocab.py) · [Reproducible Quality & Profiling Benchmarks (`benchmarks/shale_v02/`)](./benchmarks/shale_v02/README.md) · [TU102 `IMMA.8832.S4` Experiment (`experiments/turing_int4_tc/`)](./experiments/turing_int4_tc/README.md)

---

## Headline Results — Single Modded RTX 2080 Ti 22GB (`sm_75`, 320W) · `Qwen4-35B-A3B`

- **Hardware**: Single modded **NVIDIA RTX 2080 Ti 22GB** (`TU102`, Turing `sm_75`, 68 SMs, 352-bit GDDR6 **616 GB/s** @ 7400 MHz MEM / +90 MHz GR sweet spot, 320W TDP, 64 KiB max dynamic SMEM, no `cp.async`, no native BF16/FP8) + Intel Xeon E5-2698B v3 (2014 Haswell-EP) + 128 GB DDR3 + PCIe 3.0.
- **Model & Memory Footprint**: `Qwen4-35B-A3B` (`SC117` weight-level abliterated **`GSQ-RCO IQ3_XXS`**, 40 Trunk layers [30 GDN + 10 QSA] + 1 MTP layer `qwen4-mtp-1207.gguf` + `80,512`-row wave-aligned bilingual draft vocab `qwen4-draft-80512-bilingual.bin`), **`10,496 / 10,496` experts 100% VRAM-resident** (`11.8 GiB`, `0` CPU spill), **`256K` pure VRAM hot ring (`--kv-resident 262144`) + `512K` UVA hybrid ring (`--max-context 524288`)**, steady peak **`~21.0–21.3 GiB`** VRAM.

| Workload (`Shale v0.6`, single RTX 2080 Ti 22GB, 320W) | Setting | Measured Throughput / Result |
| :--- | :---: | :--- |
| **16K Cold Prefill (`code16k`)** | `cached=0`, 16,384 tok | **`5,950.0 tok/s`** mean (`5,952.2` med) · **`5,954.6 tok/s` peak** (**`~2.75 s`**) |
| **Chinese Long Writing (`ZH_2048`)** | `T=0.7, top_p=0.9` | **`266.09 tok/s`** mean · **`288.63 tok/s` peak** (`10.88–11.44 ms/r`) |
| **Code Implementation (`CODE_IMPL`)** | `T=0.7, top_p=0.9` | **`335.18 tok/s`** mean · **`345.18 tok/s` peak** (`12.58–13.01 ms/r`) |
| **4K Code Continuation (`CODE_4K`)** | `T=0.7, top_p=0.9` | **`440.43 tok/s`** mean · **`528.60 tok/s` peak** (`98.7%` draft acc) |
| **16K Code Continuation (`CODE_16K`)** | `T=0`, 16K ctx | **`549.52 tok/s`** mean · **`583.81 tok/s` peak** (`8.00 tok/r`, `13.70 ms/r`) |
| **Code Refactoring (`CODE_EDIT`)** | `T=0` / `T=0.7`, 1.6K ctx | **`540.18`** (`574.38` peak) @ `T=0` · **`521.56`** (`540.08` peak) @ `T=0.7` |
| **510K Hybrid Cold-RAM Context (`498.0K`)** | `256K` VRAM + `512K` UVA, `T=0.7` | Cold Prefill **`3,987.8 tok/s`** (`127.88 s`) · Decode **`188.04 tok/s`** (`21,277 MiB` VRAM) |
| **Multi-Concurrency Throughput (`--batch 8`)** | `B=8`, `8K` ctx, `T=0.3` math | Aggregate **`413.43 tok/s`** (**`3.29×`** vs `B=1`), E2E **`373.83 tok/s`**, **`8/8` math exact** (`18,010 MiB`) |
| **Anti-Truncation Serve Floor (`min_max_tokens=32768`)** | Client sends `max_tokens=4096` | Auto-raised to `32,768`; complete **`9,335–9,783` tok** HTML5 apps (`270.2–314.6 tok/s`, `finish=stop`) |

### Full Long-Context Scaling Curve (`16K → 510K`, Continuous Cold Prefill + `T=0.7` Decode)

| Context Length | KV Tier | Cold Prefill (`tok/s`) | Prefill Time | `T=0.7` Decode (`tok/s`) | Peak VRAM |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `16.0K` (`16,384`) | `HOT_VRAM` | `5,495.0` | `2.98 s` | `262.19` | `21,136 MiB` |
| `64.0K` (`65,536`) | `HOT_VRAM` | `5,326.9` | `12.30 s` | `307.47` | `21,197 MiB` |
| `128.0K` (`131,072`) | `HOT_VRAM` | `5,021.1` | `26.10 s` | `289.59` | `21,281 MiB` |
| `192.0K` (`196,608`) | `HOT_VRAM` | `4,856.5` | `40.48 s` | `211.41` | `21,244 MiB` |
| `256.0K` (`262,144`) | `HOT_VRAM` | `4,660.1` | `56.25 s` | `209.90` | `21,276 MiB` |
| `384.0K` (`393,216`) | `HYBRID_COLD_RAM` | `4,281.5` | `91.84 s` | `189.00` | `21,262 MiB` |
| `498.0K` (`509,952`) | `HYBRID_COLD_RAM` | **`3,987.8`** | `127.88 s` | **`188.04`** | `21,277 MiB` |

### Multi-Concurrency Sweep (`--batch B --max-context 8192`, `T=0.3` Math)

| Batch `B` | Aggregate Decode (`tok/s`) | Speedup vs `B=1` | Per-Slot (`tok/s`) | E2E incl. Prefill (`tok/s`) | Peak VRAM |
| :---: | ---: | :---: | ---: | ---: | ---: |
| `1` | `125.65` | `1.00×` | `125.65` | `122.50` | `16,567 MiB` |
| `2` | `169.42` | `1.35×` | `84.71` | `161.96` | `16,783 MiB` |
| `3` | `256.82` | `2.04×` | `85.61` | `243.37` | `16,988 MiB` |
| `4` | `317.46` | `2.53×` | `79.37` | `297.85` | `17,181 MiB` |
| `5` | `350.04` | `2.79×` | `70.01` | `325.91` | `17,415 MiB` |
| `6` | `375.12` | `2.99×` | `62.52` | `347.30` | `17,604 MiB` |
| **`8`** | **`413.43`** | **`3.29×`** | **`51.68`** | **`373.83`** | **`18,010 MiB`** |

### Why `GSQ-RCO IQ3_XXS` Retains ~100% BF16 Quality (Not Uniform Lossy 3-Bit)
Seeing `IQ3` in the filename often triggers skepticism about severe accuracy loss. This production stack runs ISTA-DASLab's **non-uniform mixed-precision `GSQ-RCO` allocation (`3.25 bpw` across 911 tensors)** combined with **SC117 surgical weight-level abliteration**:
- **100% BF16 / F32**: `token_embd` (`1.02 GB`), the 20.5B N-gram table (`40.96 GB`), and all norms/routers (`413` tensors) remain untouched at native precision.
- **`Q8_0` (`280` tensors) & `Q6_K / Q5_K / Q4_K` (`78` tensors)**: Shared experts, GR attention projections, and the LM Head (`output.weight: Q6_K`) stay at high precision; Gumbel-Softmax optimized codebooks (`IQ3/IQ2`) compress only the redundant 256-way routed MoE experts.
- **Verified Fidelity + Zero Refusal**: Official ISTA-DASLab benchmark average is **`76.08` vs `75.91` native BF16 (`100.2%` retention)**; `Shale v0.6` against unmodified upstream `strata-poly` passes `63K` real long-session KLD at **`Top-1 = 64/64 (100.00%)`** (`meanKLD = 7.421e-04`) and `352K` cross-256K 3-needle NIAH at `100%` recall.

### Important Notice: Model Quantization & Preventing Reasoning Loops / CoT Collapse

> **Please read before deploying**: Most community reports of **repetitive thinking loops, chain-of-thought (CoT) collapse, or empty/truncated answers** are caused by mismatched ultra-low-bit quantizations or client-side sampling/token limits rather than kernel drift.

1. **Use the same quantized model whenever possible (`GSQ-RCO IQ3_XXS`)**:
   - Not all `IQ3_XXS` GGUFs are equal. Different quantization recipes assign wildly different bitwidths to attention, norms, shared experts, and the LM head.
   - Our verified stability and speed benchmarks use **ISTA-DASLab's `GSQ-RCO IQ3_XXS` (`3.25 bpw`, non-uniform mixed precision)** (specifically the `SC117` abliterated build). Other aggressive `IQ3_XXS` builds (such as standard/dynamic `UD-IQ3_XXS` variants with heavier compression on sensitive tensors) are noticeably more prone to CoT repetition and reasoning collapse on long multi-turn tasks.
   - If you cannot use `GSQ-RCO IQ3_XXS`, prefer a higher-precision quant (such as `Q4_K_M` / `UD-Q4_K_XL` if VRAM permits) rather than an arbitrary `IQ3_XXS` file.
2. **Built-in Anti-Loop & CoT Collapse Mitigations (`v0.6` Recommended Config)**:
   - **Avoid greedy decoding (`T=0`) for daily/long reasoning**: Always use non-greedy sampling (`"temperature": 0.7`, `"top_p": 0.9`). Greedy decoding (`T=0`) on long context or multi-turn agent loops easily enters degenerate repetition.
   - **Enable `"reasoning_loop_recovery": "recover"`** in server JSON (pre-enabled in [`presets/rtx2080ti-22gb-mod.json`](./presets/rtx2080ti-22gb-mod.json)): If a reasoning chain ever falls into a repetitive loop, `serve.server` automatically detects it, closes the stuck `<think>` block, and recovers cleanly into the final answer.
   - **Avoid high default `presence_penalty`**: We tested `presence_penalty=0.6` and intentionally removed it from the default preset because it degrades complex coding/3D geometry accuracy; only apply a mild penalty (e.g., `0.2–0.4`, accelerated by `STRATA_GPU_PENALTY_V05=1`) if an alternative quant still loops.
   - **Prevent silent 4K/8K client truncation**: Keep `"answer_room": false` and `"min_max_tokens": 32768` in server config so frontends sending small default `max_tokens` (e.g., `4096`/`8192`) do not cut off the model mid-`<think>` and produce empty answers.
   - **Engine-level fixes included in `v0.6`**: Fixed the `gpu_sample` `top_k=0` flat fallback edge case and `Engine::load_state()` async sync reset, eliminating sampling-path anomalies across long sessions.
3. **Do NOT enable the GPU Vision Tower (`"vision": { "gpu": true }`) yet**:
   - Shale has **not yet developed or integrated a dedicated low-overhead GPU vision tower** for single-card 22GB deployments.
   - Enabling `strata-vision --gpu` reserves an extra `~1.1 GiB` of VRAM alongside the text engine — on a 22GB RTX 2080 Ti running the `256K` pure-VRAM hot ring + 100% resident experts, this causes OOM or forces shrinking the KV hot ring and degrades sustained throughput.
   - Keep `"vision": { "gpu": false }` (CPU vision encoder) when multimodal input is needed, or omit the `vision` section completely for pure text/code workloads.

---

## Version Evolution (`v0.1` → `v0.6`)

> **Benchmark Discipline**: `v0.1`–`v0.3.1` progression was measured on frozen `Qwen4-35B-A3B` (`IQ3_S`) cleanly separating Pure-SW vs `+1207 MTP`. From `v0.3.3`–`v0.6`, universal `5×5` persistent `IQ2/IQ3` MoE runs `SC117` abliterated `GSQ-RCO IQ3_XXS` + `1207 MTP` with all `10,496/10,496` experts 100% VRAM-resident (`256K` pure VRAM hot ring + `512K` UVA hybrid ring + `80,512` bilingual draft vocab in `v0.6`).

| Release / Tag | Key Turing (`sm_75`) Architectural Breakthroughs | Verified Highlights |
| :--- | :--- | :--- |
| **`v0.1`** (`shale-v0.1-frozen`, C8–C13) | `sm_75` FP16 GDN Tensor Core (`2.95×`), Whole-Trunk 40-layer Decode CUDA Graph, bank-free 128-th `m8n8k16` INT8 TC dense/GR & `IQ3_S` MoE, 0-ULP Split-3/3 pruned LM Head (`T=0`). | Pure SW `299.1 tok/s` (`+MTP` `326.5 / 338.5 tok/s` `cf128`); `19.23 GiB` VRAM. |
| **`v0.2`** (`v0.2.0`, C14–C15) | Turing 64 KiB SMEM compaction (`+640 B` fix unlocking `NJ=8 / 512 th` for `Q4_K/Q5_K` prefill), decode glue fusion (`route_and_group`, `q4_gr_norm_v4`, `combine_v4`), `float4` vectorization. | 16K prefill **`2,543.9 tok/s`**; `cf128` Pure SW **`301.0`** / `+MTP` **`342.8 tok/s`**; `19.19–19.21 GiB`. |
| **`v0.3`** (`shale-v0.3-release`, `76f086807`) | Tile-Local SoA + `S=8` Persistent MoE Megakernel (`Arch 1+2`); `sm_75` INT8-TC Flash-Decode & FP16-TC FlashAttention (`Arch 4/4B`); 1-Step MTP CUDA Graph & adaptive window (`Arch 3`); `0 B`-padding Dense/`Q8_0` Dual-Plane SoA + full-vocab GPU `T>0` sampling (`Arch 5`). | 16K prefill **`2,891.8 tok/s`**; `cf128` **`403.3 tok/s`** (`+MTP`); `D2H` cut **`-99.69%`** (`320.8 → 0.99 MB`); `18.40 GiB` VRAM. |
| **`v0.3.1`–`v0.3.5`** (`v0.3.5`, `db36253f1`) | **512K UVA hybrid hot/cold ring QSA** (`STRATA_UVA_QSA=1`), **universal `5×5` persistent `IQ2/IQ3` MoE (`39/40` layers)**, **`99.61%` Verify-Tail CUDA Graph**, **100% lossless GPU Leviathan spec-reject**, **`Q6_K IMMA.8816` all-M**, **Turing `MATCH.ANY` Split-N QSA Indexer (`2.09×`)**, and **`131,072` EN+ZH bilingual draft vocab**. | 16K prefill **`2,819.5 tok/s`**; live 3D pelican **`240.1 tok/s`**; `code16k` **`466.9 tok/s`**; `128K` hot ring + `512K` UVA in **`18.85 GiB`**. |
| **`v0.4`** (`shale-v0.4-m15-hotfix-release`, `M1–M15`) | **End-to-end Turing FP16 Tensor Core prefill pipeline (`0 B` extra VRAM)**: QSA Union bitmap (`M1`), zero-spill `i8m_k128` + `IQ1_M (T=29)` (`M2/M12`), 2-CTA single-plane FP16TC GDN (`M3/M13`), full-rate FP16TC Dense K-Quant/`Q8_0`/BF16 (`M7/M10`), FP16TC QSA indexer (`M9`, `4.65×`), MoE 128-bit dead-SMEM FP16 epilogue + Dual-KV `Bc=16` (`M14`), GDN `qkv_`/B.wo FP16 direct + half-size FP16 Embed H2D (`M15`). | 16K cold prefill **`2,808 → 5,571.7 med / 5,941.6 peak tok/s`** (**`2.00×–2.11×`**), `0.0%` M=1 decode regression, `0 B` extra VRAM. |
| **`v0.5`** (`v0.5.0`, `D1–D6-D` + `81a234f42`) | **Six-stage Turing decode & penalty overhaul**: Dense SoA & BF16 Router Split-K (`D1`), fused GR down TC & SharedExp SwiGLU+Q8_1 (`D2`), **zero-snapshot GDN ping-pong banks** (`D3`), single-graph bank swap + Layer-0 PLE overlap + spin sync (`D4`), SMEM bitmask `route_and_group_lpt` (`D5`), fused K+V UVA store + 68-SM `fdec` Split-KV (`D6-B`), **zero-spill full-GPU sliding-window penalty kernel + Tail Graph Mode 4 (`D6-D`)**. | 4K `T=0.7` code **`534.1 tok/s`**; 16K code **`505.8–511.1 tok/s`**; penalized ZH **`250.64 tok/s` (`+18.1%`)**; 40-turn 3D pelican **`245.93 tok/s`** avg (peak **`315.3`**). |
| **`v0.6`** (`v0.6.0`, `STRATA_*_V06`) | **512K long-context & decode-bubble breakthrough**: 2-pass `float4`+`MATCH.ANY` QSA Top-K & L2 multi-T FP16 TC QSA Score (`STRATA_PF_LONGCTX_V06`), SM-aware persistent MoE CTA scheduling (`STRATA_MOE_CTA_V06`), **coalesced 2KB/block UVA cold-KV prefill staging (`STRATA_PF_512K_V06`, `+34.5%` 510K PF)**, **`0 B`-extra-VRAM per-layer GPU cold-block cache & 15-bit QSA Top-K (`STRATA_DEC_512K_V06`)**, **`80,512` wave-aligned bilingual draft vocab + `O(1)`/Top-64 `spec_finalize` (`A-1`, `-34.6%` Draft Head, `-84 MiB` VRAM)**, graph recapture & RAM poll elimination (`A-2a`), low-reg Split-K & `uint4` 4-row BF16 GEMV (`A-3a`), `Engine::load_state()` sync fix, `gpu_sample` `top_k=0` fallback, and **`server.py` `min_max_tokens` anti-truncation floor**. | 16K PF **`5,954.6 tok/s`**; `ZH_2048` **`266.1` (`288.6` peak)**; `CODE_16K` **`549.5` (`583.8` peak)**; `510K` PF **`3,987.8`** / DEC **`188.0 tok/s`**; `B=8` **`413.4 tok/s` (`3.29×`)**; `256K` VRAM hot ring + `512K` UVA. |

### Why the `80,512` Bilingual-Balanced Draft Vocabulary (`v0.6 A-1`) Matters
In `Qwen4-35B-A3B`'s 248,320-token vocabulary, IDs `[0..95k)` cover English/code/bytes while core Chinese multi-character tokens reside in `[95k..152k)`. `v0.3.5` fixed the `-26.4 tok/s` Chinese truncation penalty with a `131,072`-row vocabulary; `v0.6` introduces `--mode bilingual-balanced --wave-align 2176` (`68 SMs × 32 rows`), shrinking the draft head to **`80,512` rows** (`qwen4-draft-80512-bilingual.bin`) while preserving bytes, control tokens, UTF-8 partials, Markdown/math symbols, and high-frequency EN+ZH+Code tokens — **saving `84 MiB` VRAM** and cutting Draft Head latency by **`-34.6%`** (`191.0 → 124.9 µs/step`) with zero acceptance loss.

---

## Verification, Quality & Zero-Spill Audit (100% PASS)

| Audit Dimension | Protocol & Scope | Verified Result | Verdict |
| :--- | :--- | :--- | :---: |
| **SASS Zero-Spill Audit** | `cuobjdump -res-usage` & `-sass` across every `v0.1`–`v0.6` Shale CUDA kernel (incl. `q4_qsa_dec_cache_lookup`, `dhq4_split22_spec_finalize`, `gemv_bf16_v06`, `q4_qsa_cold_*`) | **`STACK == 0 && LOCAL == 0 && LDL == 0 && STL == 0`** (`0` violations across all kernels) | **PASS** |
| **`v0.6` vs Official Upstream `8K+256` KLD** | Full `v0.6` stack vs unmodified upstream `engine-poly/strata-poly` (8,192 prompt + 256 steps) | `PPL 1.85182 → 1.85288` (**`ΔPPL = +0.0571%`**), **`Top-1 = 248 / 256 (96.88%)`**, `meanKLD = 8.265e-03` | **PASS** |
| **`v0.6` `63K` Real Long-Session KLD** | Real 63K multi-turn agent trace (`session-db2ee014`, 6 incremental turns with images) vs official upstream | **`Top-1 = 64 / 64 (100.00%)`**, **`meanKLD = 7.421e-04`**, `PPL 1.20944 → 1.20291` (`-0.54%`), 6-turn replay **`0-ULP` exact** | **PASS** |
| **`352K` Cross-256K 3-Needle NIAH** | `351,661`-token context spanning cold RAM (~17K, ~168K) & hot VRAM (~334K) needles + arithmetic sum | **`3 / 3` (100%) exact recall**, sum **`18,367,100`** exact, decode **`220.6 tok/s`**, `0` loops | **PASS** |
| **Anti-Truncation & Boundary Tests** | `server.py` `min_max_tokens=32768`: client sends `max_tokens=4096` (HTML5 apps) & `max_tokens=64` (`<256` probe) | `4096 → 32768` auto-raised, **`9,335–9,783` tok** complete (`finish=stop`, `270–315 tok/s`); `64` probe untouched (`finish=length`) | **PASS** |
| **Multi-Concurrency `B=8` Math Accuracy** | `--batch 8 --max-context 8192`, `T=0.3` concurrent math suite | Aggregate **`413.43 tok/s` (`3.29×`)**, **`8 / 8` (100%) exact math**, `18,010 MiB` peak VRAM | **PASS** |

---

## Quick Build, 80K Bilingual Draft Vocab & Run (`sm_75` Turing)

### 1. Build (`sm_75`)
```bash
cmake -S engine -B build-shale-sm75 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="75-real" \
  -DSTRATA_GEOMETRY=flash_next \
  -DSTRATA_ENABLE_CUDA=ON

cmake --build build-shale-sm75 --target strata-poly -j $(nproc)
```

### 2. Generate the `80,512` Wave-Aligned Bilingual Draft Vocabulary (`qwen4-draft-80512-bilingual.bin`)
```bash
python3 tools/build_draft_vocab.py \
  --k 80512 \
  --mode bilingual-balanced \
  --wave-align 2176 \
  --tokenizer /path/to/qwen4/tokenizer \
  --out /path/to/qwen4-draft-80512-bilingual.bin
```
> Pass additional domain text directories via `--corpus /path/to/docs /path/to/code` if desired, or omit `--draft-vocab-file` and pass `--draft-vocab 151552` to use the built-in `[0..151,552)` EN+ZH prefix directly.

### 3. Run (Single Modded RTX 2080 Ti 22GB `v0.6` Preset)
```bash
export SHALE_BIN=./build-shale-sm75/strata-poly
export MODEL_PATH=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf
export DRAFT_VOCAB=/path/to/qwen4-draft-80512-bilingual.bin
export MTP_SIDECAR=/path/to/qwen4-mtp-1207.gguf   # optional

./presets/rtx2080ti-22gb-mod.sh --prompt "Write a CUDA kernel for warp-level reduction." --max-new 256
```
> For OpenAI/Anthropic server mode (`python -m serve.server --engine strata --config presets/rtx2080ti-22gb-mod.json`), `answer_room: false` and `min_max_tokens: 32768` are pre-configured to prevent silent 4K/8K frontend truncation on long reasoning and coding tasks.

See [`presets/README.md`](./presets/README.md) for **Modded RTX 2080 Ti 22GB** (hardware-verified `v0.6` config with `--kv-resident 262144` and `--max-context 524288`), **Tesla T4 16GB**, and **Stock RTX 2080 Ti 11GB** presets, plus the complete `v0.1`–`v0.6` environment-variable toggle matrix (`=0` cleanly reverts any individual feature).

---

## Credits & License

- Built on **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)** and **[Strata](https://github.com/Niko1221/Strata)**, with quantization foundations from GGML.
- Released under the MIT License — see [`LICENSE`](./LICENSE).
