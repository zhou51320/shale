# Shale（页岩）— 面向 NVIDIA Turing (`sm_75`) RTX 2080 Ti 22GB 的极速本地大模型引擎

**简体中文** · [English](./README.md) · [模型与 BF16 表格直链 (`MODELS.md`)](./MODELS.md) · [复测速度说明 (`BENCHMARK_REPRO_GUIDE.md`)](./BENCHMARK_REPRO_GUIDE.md) · [AI 自动部署入口 (`AGENTS.md`)](./AGENTS.md) · [预设目录 (`presets/`)](./presets/README.md)

> **📌 先选版本线，再下模型（30 秒避坑）**
> - **🟢 单卡用户（1× RTX 2080 Ti 22GB）→ 使用 `v0.6.1-single-gpu`（分支 `single-gpu`）**：单卡稳定热修版，**仅适配 `GSQ-RCO IQ3_XXS`**（未适配其他量化），含 `T=0` 逐字节确定性修复、`dsh` 自动压缩 `min_max_tokens` 豁免与 `--batch 8` 多并发。
> - **🔵 双卡用户（2× RTX 2080 Ti 22GB + NVLink）→ 使用 `v0.8.2-tp2`（分支 `main`）**：统一 0-Spill 引擎二进制通吃 **3 大实测模型**（`v4-Q4_K_M` 峰值 **`996.9 tok/s`**、`GSQ-RCO-Q4_K_S` 39/40 `IQ4_XS` 内置 MTP **`958.8 tok/s`**、`v4-Q6_K` Plan-1 6-bit 1M **`913.6 tok/s`**），全部支持真 1M 上下文与 GPU 视觉同驻。
> - **⚡ 草稿器选型提示（峰值 vs 日常）**：**极限峰值速度（`913–997 tok/s`）是在 `MTP W=16` 下测得**；**日常编码、多任务与长程干活仍推荐预设默认的 `DFlash2 W=8`**（综合 `396–452 tok/s`，吞吐更稳、回退开销更低、干活更轻松）。切换方法见 **[`BENCHMARK_REPRO_GUIDE.md`](./BENCHMARK_REPRO_GUIDE.md)**。
> - **⚠️ 别再给 `GSQ-RCO`（单卡 `IQ3_XXS` / 双卡 `Q4_K_S`）单独下 MTP！** 它们的 **`blk.40` MTP 权重已内置在主 GGUF 中**，不要传 `--draft-model`；`qwen4-draft-80512-bilingual.bin` 只是本地生成的 315 KB 草稿词表，不是 MTP 模型。详见 **[`MODELS.md`](./MODELS.md)**。
> - **🤖 用 AI 帮你自动部署？** 直接让你的 Claude Code / Cursor / Codex / `dsh` 先读根目录 **[`AGENTS.md`](./AGENTS.md)** 与 **[`presets/models.json`](./presets/models.json)**（切勿运行上游 PolyStrata 的 `START-HERE.bat` / `docs/AI_SETUP.md`）。

---

## 一、双轨版本矩阵（按显卡数量对号入座）

| 维度 | 🟢 **单卡稳定轨：`v0.6.1-single-gpu`** | 🔵 **双卡 NVLink 轨：`v0.8.2-tp2`** |
| :--- | :--- | :--- |
| **适用硬件** | **1× RTX 2080 Ti 22GB** (`sm_75`) | **2× RTX 2080 Ti 22GB + NVLink NV2** (44 GB，默频 250W) |
| **对应分支 / Tag** | **`single-gpu`** · **`v0.6.1-single-gpu`** | **`main`** · **`v0.8.2-tp2`** |
| **已适配模型** | **`GSQ-RCO IQ3_XXS`（仅此 1 个** · 内置 `blk.40` MTP） | **统一二进制通吃 3 模型**：`v4-Q4_K_M` / `GSQ-RCO-Q4_K_S` / `v4-Q6_K` |
| **预设目录** | [`presets/single-gpu/`](./presets/single-gpu/) | [`presets/dual-gpu-tp2/`](./presets/dual-gpu-tp2/)（含 3 套完整预设） |
| **16K 冷预填充** | `5,954.6 tok/s` | **`8,355 – 9,847 tok/s`** |
| **峰值解码 (`MTP W=16`)** | `583.8 tok/s` (`W=8`) | **`996.9`** (`v4-Q4_K_M`) / **`958.8`** (`GSQ-Q4_K_S` 内置) / **`913.6`** (`v4-Q6_K`) |
| **日常解码 (`DFlash2 W=8`)** | `266 – 345 tok/s` | 综合 **`396 – 452 tok/s`**（AIME 75K 长思考 E2E **`294 – 349 tok/s`**） |
| **真 1M 长上下文 (`q8_0`)** | **`510K`** UVA 混合（`3,988 PF / 188 DEC`） | **真 `1M` (`1,048K`)**：`Q4_K_M 6138/254` · `GSQ 6107/272` · `Q6_K 5559/194` |
| **GPU 视觉 (`strata-vision`)** | 保持 `gpu: false`（22G 单卡留给 256K 热环） | ✅ 全系同驻 `gpu: true`（`0.53–0.71 s` 识图，需 `--vram-reserve-mib 1536`） |

> 完整复测命令、16K→1M 实测阶梯与掉速排查清单见 **[`BENCHMARK_REPRO_GUIDE.md`](./BENCHMARK_REPRO_GUIDE.md)**。

---

## 二、快速上手（3 步跑通）

### 1. 编译（Linux + CUDA 12.x，`sm_75`）

```bash
git clone https://github.com/2954-ly/shale.git
cd shale
# 单卡切换：git checkout single-gpu
# 双卡保持 main 或：git checkout v0.8.2-tp2

cmake -S engine -B build-shale-sm75 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="75-real" \
  -DSTRATA_GEOMETRY=flash_next \
  -DSTRATA_ENABLE_CUDA=ON
cmake --build build-shale-sm75 --target strata-poly -j "$(nproc)"
```

双卡如需 GPU 视觉，再编 `strata-vision`（~15 秒）：
```bash
cmake -S terminal/tools/vision -B build-vision -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_VISION_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="75-real"
cmake --build build-vision --target strata-vision -j "$(nproc)"
```

### 2. 下载模型、BF16 表格与生成草稿词表
所有已验证的 HuggingFace 与国内 `hf-mirror.com` **文件直链**（含 `39.06 GB` BF16 表格 `Qwen4-35B-A3B-ngram-BF16.gguf`、3 个双卡模型、单卡 `IQ3_XXS`、草稿器、视觉权重、5 个 Tokenizer 文件）与一键 `curl` 脚本全部集中在 **[`MODELS.md`](./MODELS.md)**（AI 可直接解析 **[`presets/models.json`](./presets/models.json)**）。

### 3. 启动服务与复测速度
- **单卡 22GB**：使用 [`presets/single-gpu/rtx2080ti-22gb-iq3xxs.json`](./presets/single-gpu/rtx2080ti-22gb-iq3xxs.json)（已内嵌 `STRATA_*` 环境变量）。
- **双卡 2×22GB NVLink**：按模型选用 [`presets/dual-gpu-tp2/`](./presets/dual-gpu-tp2/) 下对应 `.json`/`.sh` 与 **[`presets/TP2_DEPLOY_GUIDE_ZH.md`](./presets/TP2_DEPLOY_GUIDE_ZH.md)**。

---

## 三、防循环开关策略与客户端视觉必配项

1. **所有防循环护栏均已内置提供，且全部默认关闭（按需在 JSON 中开启）**：
   - `terminal/serve/server.py` 完整提供文字/思考防循环与工具调用防循环 4 项开关，全部预设默认关闭（不干预原生输出）：
     ```json
     "reasoning_loop_recovery": false,
     "reasoning_plan_loop_recovery": false,
     "content_loop_recovery": false,
     "tool_loop_guard": false
     ```
   - 如在超长 Agent 会话中遇到复读或工具卡死，无需重编，直接在 JSON 中按需改为 `"reasoning_loop_recovery": "recover"` / `"tool_loop_guard": true` 即可启用。
2. **DeepSeek Harness (`dsh`) 客户端必配视觉字段**：
   - 仅在服务端配置 `"vision": { "gpu": true }` 不足以让 `dsh` 发图；还必须在客户端模型配置里显式声明 **`input: [text, image]`**（否则调用 `read_image` 会报 `MODEL_DOES_NOT_SUPPORT_IMAGES`），并把双卡 `contextWindow` 设为 `1048576`、`maxTokens` 设为 `131072`。

---

## 致谢
基于开源 **PolyStrata / Strata** 引擎架构面向 NVIDIA Turing (`sm_75`) 深度定制。上游多语言原始 README 已归档至 `docs/upstream_readmes/`。
