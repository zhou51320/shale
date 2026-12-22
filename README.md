# Shale — High-Performance Local LLM Engine for NVIDIA Turing (`sm_75`) RTX 2080 Ti 22GB

**English** · [简体中文](./README_ZH.md) · [Model & BF16 Table Manifest (`MODELS.md`)](./MODELS.md) · [Speed Reproduction (`BENCHMARK_REPRO_GUIDE.md`)](./BENCHMARK_REPRO_GUIDE.md) · [AI Agent Setup (`AGENTS.md`)](./AGENTS.md) · [Presets (`presets/`)](./presets/README.md)

> **📌 Quick Track Routing (Read Before Downloading)**
> - **🟢 Single-GPU (1× RTX 2080 Ti 22GB) → Use `v0.6.1-single-gpu` (branch `single-gpu`)**: Latest single-GPU stable hotfix, **ONLY adapted for `GSQ-RCO IQ3_XXS`** (no other quants adapted), with deterministic `T=0` decoding, `max_tokens <= 2048` compaction exemption, and `--batch 8` concurrency.
> - **🔵 Dual-GPU NVLink (2× RTX 2080 Ti 22GB + NVLink) → Use `v0.8.2-tp2` (branch `main`)**: Unified 0-spill binary supporting **all 3 verified models** (`v4-Q4_K_M` peak **`996.9 tok/s`**, `GSQ-RCO-Q4_K_S` 39/40 `IQ4_XS` built-in MTP **`958.8 tok/s`**, `v4-Q6_K` Plan-1 6-bit 1M **`913.6 tok/s`**) with true 1M context and co-resident CUDA GPU vision.
> - **⚡ Drafter Recommendation (Peak vs Daily)**: **Peak speeds (`913–997 tok/s`) are measured with `MTP W=16`**; for **daily coding, multi-task, and long-horizon work, the default `DFlash2 W=8` preset is recommended** (`396–452 tok/s` aggregate, steadier and easier to live with). See **[`BENCHMARK_REPRO_GUIDE.md`](./BENCHMARK_REPRO_GUIDE.md)** to switch to `MTP W=16`.
> - **⚠️ Do NOT download a separate MTP file for `GSQ-RCO` models (`IQ3_XXS` / `Q4_K_S`)!** Their `blk.40` MTP draft weights are **already built into the main GGUF** (do NOT pass `--draft-model`). `qwen4-draft-80512-bilingual.bin` is a 315 KB locally generated draft vocabulary table, NOT an MTP model. See **[`MODELS.md`](./MODELS.md)**.
> - **🤖 Deploying with an AI Agent?** Point Claude Code / Cursor / Codex / `dsh` to **[`AGENTS.md`](./AGENTS.md)** and **[`presets/models.json`](./presets/models.json)** directly (do NOT run upstream PolyStrata's `START-HERE.bat` or `docs/AI_SETUP.md`).

---

## Edition Matrix: Single-GPU (`v0.6.1`) vs Dual-GPU (`v0.8.2-tp2`)

| Dimension | 🟢 **Single-GPU: `v0.6.1-single-gpu`** | 🔵 **Dual-GPU: `v0.8.2-tp2`** |
| :--- | :--- | :--- |
| **Target Hardware** | **1× RTX 2080 Ti 22GB** (`sm_75`) | **2× RTX 2080 Ti 22GB + NVLink NV2** (44 GB, stock 250W) |
| **Branch / Tag** | **`single-gpu`** · **`v0.6.1-single-gpu`** | **`main`** · **`v0.8.2-tp2`** |
| **Adapted Model(s)** | **`GSQ-RCO IQ3_XXS` ONLY** (built-in `blk.40` MTP) | **3 verified models**: `v4-Q4_K_M` / `GSQ-RCO-Q4_K_S` / `v4-Q6_K` |
| **Preset Folder** | [`presets/single-gpu/`](./presets/single-gpu/) | [`presets/dual-gpu-tp2/`](./presets/dual-gpu-tp2/) |
| **16K Cold Prefill** | `5,954.6 tok/s` | **`8,355 – 9,847 tok/s`** |
| **Peak Decode (`MTP W=16`)** | `583.8 tok/s` (`W=8`) | **`996.9`** (`v4-Q4_K_M`) / **`958.8`** (`GSQ-Q4_K_S`) / **`913.6`** (`v4-Q6_K`) |
| **Daily Decode (`DFlash2 W=8`)** | `266 – 345 tok/s` | **`396 – 452 tok/s`** (`294 – 349 tok/s` E2E on 75K AIME reasoning) |
| **True 1M Context (`q8_0`)** | **`510K`** UVA hybrid (`3,988 PF / 188 DEC`) | `Q4_K_M 6138/254` · `GSQ 6107/272` · `Q6_K 5559/194` |
| **GPU Vision (`strata-vision`)** | Keep `gpu: false` on 22GB single-GPU | ✅ Co-resident `gpu: true` (`0.53–0.71 s`, use `--vram-reserve-mib 1536`) |

See **[`BENCHMARK_REPRO_GUIDE.md`](./BENCHMARK_REPRO_GUIDE.md)** for full speed reproduction commands and troubleshooting.

---

## Quick Start

1. **Build (`sm_75` Turing)**:
   ```bash
   git clone https://github.com/2954-ly/shale.git && cd shale
   # Single-GPU: git checkout single-gpu
   # Dual-GPU:   git checkout v0.8.2-tp2
   cmake -S engine -B build-shale-sm75 -G Ninja \
     -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="75-real" \
     -DSTRATA_GEOMETRY=flash_next -DSTRATA_ENABLE_CUDA=ON
   cmake --build build-shale-sm75 --target strata-poly -j "$(nproc)"
   ```
2. **Download Models, BF16 Table & Build Draft Vocab**: Follow **[`MODELS.md`](./MODELS.md)** (verified direct HuggingFace + `hf-mirror.com` URLs for all models and the 39.06 GB BF16 N-gram/PLE table) or parse **[`presets/models.json`](./presets/models.json)**.
3. **Launch Server**: Use [`presets/single-gpu/`](./presets/single-gpu/) or [`presets/dual-gpu-tp2/`](./presets/dual-gpu-tp2/) (full `STRATA_*` env blocks are embedded directly inside every JSON preset). Step-by-step dual-GPU guide: [`presets/TP2_DEPLOY_GUIDE_ZH.md`](./presets/TP2_DEPLOY_GUIDE_ZH.md).

---

## Loop-Guard Defaults & Client Vision Sync

- **Loop Guards (All Opt-In, OFF by Default)**: `terminal/serve/server.py` provides all 4 loop guards (`reasoning_loop_recovery`, `reasoning_plan_loop_recovery`, `content_loop_recovery`, `tool_loop_guard`) and every preset defaults all 4 to `false` so native model behavior is untouched unless you explicitly opt in via JSON.
- **Client Vision Config (DeepSeek Harness `dsh`)**: Enabling `"vision": { "gpu": true }` on the server is not enough on its own — your client model profile MUST also declare `input: ["text", "image"]` (plus `contextWindow: 1048576`, `maxTokens: 131072` on TP=2) so `read_image` is not rejected locally with `MODEL_DOES_NOT_SUPPORT_IMAGES`.

## Credits
Built on the open-source **PolyStrata / Strata** engine architecture. Upstream multi-language READMEs are archived under `docs/upstream_readmes/`.
