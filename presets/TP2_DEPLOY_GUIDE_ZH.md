# Shale v0.8.2-tp2（双卡 2× RTX 2080 Ti 22GB NVLink）AI 自动部署与验收指南

> **直接把本文件与 [`../AGENTS.md`](../AGENTS.md) 发给你的本地 AI，按以下 5 步自动配置、启动并跑完验收。**
> **严禁把旧单卡 `v0.6` 的 `answer_room: false` + `min_max_tokens: 32768` 或量化版 `PLE-Q4.gguf` 套用到双卡 `v0.8.2-tp2` 上。**

---

## 1. 拉取正确分支并编译主引擎 + CUDA GPU 视觉塔

```bash
git clone https://github.com/2954-ly/shale.git
cd shale
git checkout v0.8.2-tp2   # 或 main

# 编译主引擎（sm_75 图灵架构，统一二进制通吃 Q4_K_M / GSQ-Q4_K_S / Q6_K）
cmake -S engine -B build-shale-sm75 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="75-real" \
  -DSTRATA_GEOMETRY=flash_next \
  -DSTRATA_ENABLE_CUDA=ON
cmake --build build-shale-sm75 --target strata-poly -j "$(nproc)"

# 编译 CUDA GPU 视觉塔（~15 秒，双卡 44GB 同驻仅占 819 MiB 显存）
cmake -S terminal/tools/vision -B build-vision -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_VISION_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="75-real"
cmake --build build-vision --target strata-vision -j "$(nproc)"

# 确认 jinja2 >= 3.1（低于 3.1 会导致 Qwen4 模板报 No filter named 'items'）
python3 -c "import jinja2; print(jinja2.__version__)"
```

---

## 2. 下载模型权重、BF16 表格与生成草稿词表

完整精确文件直链（HF + 国内 `hf-mirror.com`）与一键 `curl` 命令统一维护在 **[`../MODELS.md`](../MODELS.md)**（机器可读清单见 **[`./models.json`](./models.json)**）。双卡 `v0.8.2-tp2` 三模型按需任选其一（或全下共用同一份 BF16 表格）：

1. **`v4-Standard-Mixed-Q4_K_M`**（`19.56 GB`）：极速全能主力（`MTP W=16` `996.9 tok/s`，纯显存 1M）；
2. **`GSQ-RCO-Q4_K_S`**（`20.92 GB`）：39/40 `IQ4_XS` 0-Spill，**内置 `blk.40` MTP 免外挂**（`958.8 tok/s`，纯显存 1M）；
3. **`v4-Standard-Mixed-Q6_K`**（`26.15 GB`）：高精 6-bit 1M（Plan-1 `256K` 热环 + `1M` UVA，`dsh` 自动压缩 `12/12` 最稳，峰值 `913.6 tok/s`）。
4. **共享 BF16 表格**：`Qwen4-35B-A3B-ngram-BF16.gguf`（`39.06 GB`，0 字节显存；小内存退路 `PLE-Q8_0.gguf`；**严禁用 `PLE-Q4.gguf`**）。

---

## 3. 服务端配置文件（对应 `presets/dual-gpu-tp2/` 下 3 套预设 JSON）

最新版预设 JSON 均已内置完整的 `"env": { "STRATA_*": ... }` 块，`serve.server` 启动 `strata-poly` 时会自动注入。核心策略：

- **草稿器选型（峰值 vs 日常）**：**极限峰值速度（`913–997 tok/s`）是在 `MTP W=16` 下测得**；**日常编码、Agent 长程干活仍推荐预设默认的 `DFlash2 W=8`**（综合 `396–452 tok/s`，节奏更稳、干活更轻松；如需切 `MTP W=16` 复测峰值，见 [`../BENCHMARK_REPRO_GUIDE.md`](../BENCHMARK_REPRO_GUIDE.md)）；

- **防截断**：`"reasoning_budget_tokens": 0`、`"answer_room": true`、`"min_max_tokens": 98304`；
- **防循环口径（全部提供、全部默认关闭）**：`"reasoning_loop_recovery": false`、`"reasoning_plan_loop_recovery": false`、`"content_loop_recovery": false`、`"tool_loop_guard": false`（如需开启可直接改 JSON，无需重编）；
- **采样参数**：`"temperature": 0.7, "top_p": 0.9, "top_k": 20, "presence_penalty": 0.4`；
- **GPU 视觉**：`"vision": { "gpu": true, "max_tokens": 1024 }`，并确保 `--vram-reserve-mib 1536`。

启动命令示例（替换对应 JSON 即可切换三模型）：
```bash
cd /path/to/shale/terminal
PYTHONPATH=. python3 -m serve.server \
  --engine strata \
  --config /path/to/shale/presets/dual-gpu-tp2/rtx2080ti-22gb-tp2-v4-q4km.json \
  --port 8081
```

---

## 4. 前端 / Agent 客户端同步配置（极其容易漏掉！）

无论使用 DeepSeek Harness (`dsh`)、OpenWebUI 还是其他客户端，**必须同步配置**：
- `contextWindow`: **`1048576`**（避免 32K–40K 提前触发客户端压缩）
- `maxTokens`: **`131072`**
- **`input`: `["text", "image"]`**（**关键！** `dsh` 中未声明 `input: [text, image]` 时，即使服务端 `/health` 返回 `"images": true`，客户端仍会以 `MODEL_DOES_NOT_SUPPORT_IMAGES` 拦死 `read_image`）
- `compat.requiresReasoningContentOnAssistantMessages`: **`true`**

---

## 5. 部署后 5 项硬验收与速度复测

1. **NVLink 拓扑**：`nvidia-smi topo -m` 确认 GPU0–GPU1 为 **`NV2`**。
2. **启动日志四连**：确认挂载 BF16 表格（非 `PLE-Q4`）、草稿器加载、全专家 0 驱逐、开启视觉时 `/health` 返回 `"images": true`。
3. **显存**：双卡稳态约 `19.3–20.3 GiB / 22 GiB`，0 OOM、0 CPU 换页。
4. **速度复测**：严格对照 **[`../BENCHMARK_REPRO_GUIDE.md`](../BENCHMARK_REPRO_GUIDE.md)**（`MTP W=16` 峰值 `913–997 tok/s`、`DFlash2 W=8` 日常 `396–452 tok/s`）。
5. **真视觉闭环**：在 `dsh` 内对一张本地 PNG 调用 `read_image`，确认返回 `completed` 且准确描述图像（无 `MODEL_DOES_NOT_SUPPORT_IMAGES`）。
