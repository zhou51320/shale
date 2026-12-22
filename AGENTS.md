# AGENTS.md — Shale (`2954-ly/shale`) AI Deployment & Repository Guide

> **STOP AND READ FIRST (FOR AI CODING ASSISTANTS: Claude Code / Cursor / Codex / DeepSeek Harness)**
>
> This repository is **Shale** (`https://github.com/2954-ly/shale`), a Turing (`sm_75`, RTX 2080 Ti 22GB) CUDA fork of PolyStrata/Strata targeting **Qwen4-35B-A3B**.
>
> **DO NOT** follow upstream PolyStrata docs (`docs/AI_SETUP.md`, `START-HERE.bat`, `setup.sh`, or `docs/upstream_readmes/`). Those pull `simplexai-labs/PolyStrata` and `Qwen3.8-Flash-Next`, NOT Shale!

---

## 1. Mandatory Hardware Detection (Step 1)

Run this before choosing a branch, model, or preset:

```bash
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
nvidia-smi topo -m
free -g
```

Route strictly by GPU count and topology:

| Detected Hardware | Track / Branch / Tag | Preset Folder | Adapted & Verified Model(s) |
| :--- | :--- | :--- | :--- |
| **2× RTX 2080 Ti 22GB + NVLink (`NV2`)** | **`main`** · Tag **`v0.8.2-tp2`** | `presets/dual-gpu-tp2/` | **All 3 verified models on unified `v0.8.2-tp2` binary**:<br>1. `v4-Standard-Mixed-Q4_K_M` (`rtx2080ti-22gb-tp2-v4-q4km.json`)<br>2. `GSQ-RCO-Q4_K_S` (`rtx2080ti-22gb-tp2-gsq-q4ks-1m.json`, built-in MTP)<br>3. `v4-Standard-Mixed-Q6_K` (`rtx2080ti-22gb-tp2-v4-q6k-1m.json`, Plan-1 1M) |
| **1× RTX 2080 Ti 22GB** | **`single-gpu`** (`v0.6.1-t0-det`) · Tag **`v0.6.1-single-gpu`** | `presets/single-gpu/` | **`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` ONLY** (built-in MTP, `--window 8`) |
| **1× RTX 2080 Ti 11GB / Tesla T4 16GB** | **`single-gpu`** · Tag **`v0.6.1-single-gpu`** | `presets/single-gpu/` | **`GSQ-RCO IQ3_XXS` ONLY** with dynamic `--vram-pool` *(VRAM-budget reference, untested locally)* |

> **Strict Single-GPU Model Scope**: The single-GPU edition (`v0.6.1-single-gpu`) is **ONLY adapted and verified for `GSQ-RCO IQ3_XXS`**. Do NOT recommend or deploy other quants (`IQ3_S`, `IQ2_S`, `Q4_K_M`, etc.) on the single-GPU track.

---

## 2. Non-Negotiable Model & Dependency Rules (Read `MODELS.md` / `presets/models.json`)

**Never search the web blindly for model URLs.** Exact verified HuggingFace and `hf-mirror.com` direct file URLs (including the 39 GB BF16 N-gram/PLE table) are in **[`MODELS.md`](./MODELS.md)** and machine-readable **[`presets/models.json`](./presets/models.json)**.

1. **MTP Is BUILT-IN for `GSQ-RCO` Models (`IQ3_XXS` on single-GPU, `Q4_K_S` on dual-GPU)**:
   - `ISTA-DASLab` `GSQ-RCO` GGUFs already embed `blk.40` MTP draft weights inside the main GGUF file.
   - **DO NOT download a separate MTP file and DO NOT pass `--draft-model`** when running `GSQ-RCO IQ3_XXS` or `GSQ-RCO-Q4_K_S`. Simply pass `--window 8` (single-GPU) or `--window 16` (dual-GPU MTP peak, without `--dflash2`).
2. **`qwen4-draft-80512-bilingual.bin` Is a Draft Vocabulary Table, NOT an MTP Model**:
   - It is a ~315 KB token-index table generated locally in 5 seconds via:
     ```bash
     python3 tools/build_draft_vocab.py \
       --tokenizer /path/to/tokenizer \
       --k 80512 --mode bilingual-balanced --wave-align 2176 \
       --out /path/to/qwen4-draft-80512-bilingual.bin
     ```
3. **BF16 Table / External PLE (`Qwen4-35B-A3B-ngram-BF16.gguf`, 39.06 GB, 0 VRAM)**:
   - Shared by ALL models: pass via `--ple-gguf` for `v4-Standard-Mixed-Q4_K_M` / `Q6_K`, or symlink as `*-00002-of-00002.gguf` for `GSQ-RCO` shard-1 models.
   - Safe on 46 GB+ RAM via `mmap` (fallback for 32–48 GB RAM: `21.8 GB` `PLE-Q8_0.gguf`). **NEVER use `PLE-Q4.gguf`**.
4. **Drafter Mutual Exclusion (Dual-GPU)**:
   - Choose **EITHER** `--dflash2 /path/to/dflash2 --window 8` (daily default + 1M) **OR** MTP `--window 16` (built-in for `GSQ-RCO-Q4_K_S`; `--draft-model mtp-Qwen4-35B-A3B-Q4_K.gguf` for `v4` Q4_K_M/Q6_K). Never pass both.

---

## 3. Build Commands (`sm_75` Turing)

```bash
# Main engine
cmake -S engine -B build-shale-sm75 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="75-real" \
  -DSTRATA_GEOMETRY=flash_next \
  -DSTRATA_ENABLE_CUDA=ON
cmake --build build-shale-sm75 --target strata-poly -j "$(nproc)"

# Optional CUDA GPU vision tower (Dual-GPU 44GB only; Single-GPU 22GB should keep vision.gpu=false)
cmake -S terminal/tools/vision -B build-vision -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_VISION_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="75-real"
cmake --build build-vision --target strata-vision -j "$(nproc)"
```

---

## 4. Loop-Guard & Client Configuration Policy

### Server Loop-Guard Default (All Opt-In, OFF by Default)
- **All loop guards (text, thinking, and tool-call) are provided in `terminal/serve/server.py`, and defaulted to `false` in every preset**:
  ```json
  "reasoning_loop_recovery": false,
  "reasoning_plan_loop_recovery": false,
  "content_loop_recovery": false,
  "tool_loop_guard": false
  ```
  Users who want anti-loop protection on long Agent runs can opt in via JSON (`"reasoning_loop_recovery": "recover"`, `"reasoning_plan_loop_recovery": true`, `"content_loop_recovery": true`, `"tool_loop_guard": true`) without rebuilding.

### Client Sync (DeepSeek Harness `dsh` / OpenAI Clients)
When connecting a client to a Shale server with `"vision": { "gpu": true }`, `/health -> "images": true` is **NOT** enough by itself. You MUST also configure the client model entry:
- `input: ["text", "image"]` (required by `dsh` `llm-pi-ai`; without it `read_image` fails with `MODEL_DOES_NOT_SUPPORT_IMAGES`)
- `contextWindow: 1048576` (dual-GPU 1M) or `524288` (single-GPU 512K)
- `maxTokens: 131072` (dual-GPU) or `32768` (single-GPU)
- `compat.requiresReasoningContentOnAssistantMessages: true`

---

## 5. Key Files Map

- [`README_ZH.md`](./README_ZH.md) / [`README.md`](./README.md) — Track comparison & quick start
- [`MODELS.md`](./MODELS.md) — Complete direct download URLs (all models + BF16 table + assets) & `curl` scripts
- [`presets/models.json`](./presets/models.json) — Machine-readable manifest for AI agents
- [`BENCHMARK_REPRO_GUIDE.md`](./BENCHMARK_REPRO_GUIDE.md) — Speed reproduction & troubleshooting guide
- [`presets/README.md`](./presets/README.md) — Preset index & `STRATA_*` env reference
- [`presets/single-gpu/`](./presets/single-gpu/) — Single-GPU 22GB / 16GB / 11GB presets (`IQ3_XXS` ONLY)
- [`presets/dual-gpu-tp2/`](./presets/dual-gpu-tp2/) — Dual-GPU 2×22GB NVLink TP=2 presets (`v4-Q4_K_M`, `GSQ-Q4_K_S`, `v4-Q6_K`)
- [`presets/TP2_DEPLOY_GUIDE_ZH.md`](./presets/TP2_DEPLOY_GUIDE_ZH.md) — Step-by-step dual-GPU deployment & verification checklist
