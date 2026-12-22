# Shale Hardware Presets (`sm_75` Turing)

> **Single Source of Truth for Model URLs & Built-in MTP Rules**: [`../MODELS.md`](../MODELS.md) · [`./models.json`](./models.json)
> **Dual-GPU TP=2 Step-by-Step Guide (ZH / AI-ready)**: [`./TP2_DEPLOY_GUIDE_ZH.md`](./TP2_DEPLOY_GUIDE_ZH.md)

---

## 1. Directory Layout & Preset Index

| Track / Directory | Preset Files | Target GPU (`sm_75`) | Status | Default Model & Drafter |
| :--- | :--- | :--- | :---: | :--- |
| **`presets/dual-gpu-tp2/`** | [`rtx2080ti-22gb-tp2-v4-q4km.json`](./dual-gpu-tp2/rtx2080ti-22gb-tp2-v4-q4km.json)<br>[`rtx2080ti-22gb-tp2-v4-q4km.sh`](./dual-gpu-tp2/rtx2080ti-22gb-tp2-v4-q4km.sh) | **2× RTX 2080 Ti 22GB + NVLink** (44 GiB, stock 250W) | **Hardware-Verified (`v0.8.2-tp2`)** | `v4-Standard-Mixed-Q4_K_M` + `39G BF16 PLE` + `DFlash2 (W=8)` / `MTP W=16` (`996.9 tok/s` peak) + Pure-VRAM `1M` + GPU vision |
| **`presets/dual-gpu-tp2/`** | [`rtx2080ti-22gb-tp2-gsq-q4ks-1m.json`](./dual-gpu-tp2/rtx2080ti-22gb-tp2-gsq-q4ks-1m.json)<br>[`rtx2080ti-22gb-tp2-gsq-q4ks-1m.sh`](./dual-gpu-tp2/rtx2080ti-22gb-tp2-gsq-q4ks-1m.sh) | **2× RTX 2080 Ti 22GB + NVLink** (44 GiB, stock 250W) | **Hardware-Verified (`v0.8.2-tp2`)** | `GSQ-RCO-Q4_K_S` (39/40 `IQ4_XS` 0-spill, **built-in `blk.40` MTP `958.8 tok/s`**, Pure-VRAM `1M` `19.3/19.5 GiB`) + GPU vision |
| **`presets/dual-gpu-tp2/`** | [`rtx2080ti-22gb-tp2-v4-q6k-1m.json`](./dual-gpu-tp2/rtx2080ti-22gb-tp2-v4-q6k-1m.json)<br>[`rtx2080ti-22gb-tp2-v4-q6k-1m.sh`](./dual-gpu-tp2/rtx2080ti-22gb-tp2-v4-q6k-1m.sh) | **2× RTX 2080 Ti 22GB + NVLink** (44 GiB, stock 250W) | **Hardware-Verified (`v0.8.2-tp2`)** | `v4-Standard-Mixed-Q6_K` (40/40 0-spill, Plan-1 `256K` VRAM hot ring + `1M` UVA, `913.6 tok/s` peak, `dsh` `12/12`) + GPU vision |
| **`presets/single-gpu/`** | [`rtx2080ti-22gb-iq3xxs.json`](./single-gpu/rtx2080ti-22gb-iq3xxs.json)<br>[`rtx2080ti-22gb-iq3xxs.sh`](./single-gpu/rtx2080ti-22gb-iq3xxs.sh) | **1× RTX 2080 Ti 22GB** (22 GiB) | **Hardware-Verified (`v0.6.1-single-gpu`)** | **`GSQ-RCO IQ3_XXS` ONLY** (**built-in `blk.40` MTP `--window 8` — DO NOT pass `--draft-model`!**) + `256K` VRAM hot ring / `512K` UVA |
| **`presets/single-gpu/`** | [`tesla-t4-16gb.sh`](./single-gpu/tesla-t4-16gb.sh) | **NVIDIA Tesla T4 16GB** | **VRAM-Budget Reference** *(untested locally)* | `GSQ-RCO IQ3_XXS` + dynamic `--vram-pool` |
| **`presets/single-gpu/`** | [`rtx2080ti-11gb.sh`](./single-gpu/rtx2080ti-11gb.sh) | **Stock RTX 2080 Ti 11GB** | **VRAM-Budget Reference** *(untested locally)* | `GSQ-RCO IQ3_XXS` + partial VRAM pool + CPU offload |

*(Legacy top-level preset paths `presets/rtx2080ti-22gb-mod.{json,sh}` and `presets/rtx2080ti-22gb-tp2-nvlink.{json,sh}` are kept synchronized as compatibility copies so older scripts and bookmarks continue to work.)*

---

## 2. Core Configuration Policy

1. **Strict Single-GPU Model Scope & Built-in MTP**:
   - Single-GPU `v0.6.1-single-gpu` is **ONLY adapted for `GSQ-RCO IQ3_XXS`** (other quants are NOT adapted on single-GPU).
   - `GSQ-RCO IQ3_XXS` (single-GPU) and `GSQ-RCO-Q4_K_S` (dual-GPU) **embed `blk.40` MTP weights inside the GGUF** — never download a separate MTP file or pass `--draft-model` for them.
   - Dual-GPU `v4-Standard-Mixed-Q4_K_M` / `Q6_K` have no built-in MTP — use `--dflash2 /path/to/dflash2 --window 8` (daily default) OR `--draft-model /path/to/mtp-Qwen4-35B-A3B-Q4_K.gguf --window 16` (code peak). Never pass both.
   - `qwen4-draft-80512-bilingual.bin` (~315 KB) is a locally generated draft vocabulary file (`tools/build_draft_vocab.py`), NOT an MTP model.
2. **Loop-Guard Defaults (All Opt-In, OFF by Default)**:
   - All preset JSONs ship with `"reasoning_loop_recovery": false`, `"reasoning_plan_loop_recovery": false`, `"content_loop_recovery": false`, and `"tool_loop_guard": false` so native model outputs and tool calls are never altered unless you opt in.
   - All 4 guards are implemented in `terminal/serve/server.py` and can be toggled on per preset JSON without rebuilding.
3. **DeepSeek Harness (`dsh`) Client Snippet (Vision + Anti-Early-Compaction)**:
   ```yaml
   - id: llm-pi-ai
     config:
       providers:
         shale-tp2:
           displayName: Shale TP2 (2x 2080 Ti 22GB)
           apiKeyEnv: SHALE_API_KEY
           api: openai-completions
           baseURL: http://127.0.0.1:8081/v1
           models:
             - id: qwen4-35b-a3b-shale-v08-tp2
               name: Qwen4-35B-A3B Q4_K_M (Shale v0.8.1-tp2)
               contextWindow: 1048576
               maxTokens: 131072
               input:
                 - text
                 - image
               reasoningEfforts:
                 off: off
                 low: low
                 medium: medium
                 high: high
           compat:
             supportsDeveloperRole: false
             supportsStore: false
             maxTokensField: max_tokens
             requiresReasoningContentOnAssistantMessages: true
   ```
   > Without `input: [text, image]`, `dsh` blocks `read_image` locally with `MODEL_DOES_NOT_SUPPORT_IMAGES` even when the server reports `"images": true`.

---

## 3. Environment Variable Summary (`v0.1` → `v0.8.1-tp2`)

Every preset JSON embeds its complete `"env"` map so `python3 -m serve.server --engine strata --config <preset.json>` injects all required `STRATA_*` switches automatically. Key switches:

- **Core Turing (`sm_75`) `v0.1–v0.6`**: `STRATA_PF_I8MMA_TURING=1`, `STRATA_Q8_V70=1`, `STRATA_GDN_MMA_TURING=1`, `STRATA_DECODE_GRAPH_SM75=1`, `STRATA_DECODE_KERNELS_SM75=1`, `STRATA_DECODE_P3_SM75=1`, `STRATA_UVA_QSA=1`, `STRATA_SPEC_REJECT=1`, `STRATA_TAIL_GRAPH=1`, `STRATA_GPU_PENALTY_V05=1`, `STRATA_PF_LONGCTX_V06=3`, `STRATA_PF_512K_V06=15` (TP=2) / `1` (single-GPU 22GB), `STRATA_DEC_512K_V06=3`.
- **Dual-GPU NVLink TP=2 (`v0.8–v0.8.1-tp2`)**: `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `STRATA_Q8_OUTPUT_SOA=1`, `STRATA_KQ_SOA=1`, `STRATA_MOE_DET=1`, `STRATA_SUFFIX_CURSOR=0`, `STRATA_PF_F16ACC_SM75=3`, `STRATA_TP2_HC_SPLIT=1`, `STRATA_TP2_MOE64=1`, `STRATA_GR_UP_512=1`, `STRATA_TP2_AG_SKIP_F32=1`, `STRATA_TP2_MOE_CTAS=102`, `STRATA_POLY_DF2_QUANT=q4_0`, `STRATA_DCUT=1`, `STRATA_DF2_BREAKER=0`, `STRATA_DCUT_SLOPE_FLOOR=0.03`, `STRATA_GPU_SAMPLE=1`, `STRATA_TP2_GPU_SAMPLE=1`.
- **Single-GPU `T=0` Determinism (`v0.6.1-single-gpu`)**: Automatically enabled on `temperature <= 0` (`STRATA_T0_FIXED=1` / `STRATA_GUESS_FIXED=1` default ON).
