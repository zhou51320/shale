# Shale v0.8.2-tp2 复测速度与精度说明（Speed & Benchmark Reproduction Guide）

本说明用于帮助双卡（`2× RTX 2080 Ti 22GB + NVLink NV2`）与单卡（`1× RTX 2080 Ti 22GB`）用户**严格复现本仓库公布的所有速度数据**，并避免因草稿器选择、环境变量遗漏或测试口径混淆导致的测速偏差。

---

## 一、官方实测基准口径与参考数据（`2× RTX 2080 Ti 22GB NVLink`，默频 `250W`，零超频，`HEAD=v0.8.2-tp2`）

### 1. 峰值模式（`MTP W=16`）vs 日常模式（`DFlash2 W=8`）速查

> **注意：草稿器互斥！** `MTP W=16` 与 `DFlash2 W=8` 不可同时开启。
> - 测 **900–997 tok/s 代码峰值** 时请用 **`DRAFT_MODE=mtp`**（`--window 16`）；
> - 测 **日常综合 / 1M 长文** 时请用 **`DRAFT_MODE=df2`**（`--dflash2 ... --window 8`）。

| 测试口径（`tok/s`） | `v4-Q4_K_M` | `GSQ-RCO-Q4_K_S` | `v4-Q6_K` (Plan-1) | 备注 |
| :--- | :---: | :---: | :---: | :--- |
| **`MTP W=16` 峰值 (`CODE16K`, `T=0.7 pp=0.4`)** | **`996.9`** (`PF 9,719`) | **`958.8`** (`PF 9,847`) | **`913.6`** (`PF 9,138`) | `acc=100%`；`GSQ` 用内置 `blk.40` 免外挂 |
| **`MTP W=16` 峰值 (`CODE16K`, `T=0.0`)** | `980.8` (`PF 8,546`) | `941.9` (`PF 9,442`) | `870.2` (`PF 8,121`) | 三模型输出校验和全一致 |
| **`DFlash2 W=8` 代码峰值 (`CODE16K`, `T=0.7`)** | **`706.8`** (`PF 8,883`) | `697.9` (`PF 9,107`) | `620.5` (`PF 7,548`) | 日常默认配置 |
| **日常多任务综合 (`DFlash2 W=8`)** | **`438 – 452`** | `432 – 444` | `396 – 397` | 含中英文/代码/数学/IFEval |
| **超长思考端到端（AIME 压轴, `54K–75K` tok）** | **`349.2`** | **`337.8`** | **`294.0`** | 经 HTTP `serve.server` 实测 |
| **真实日常聊天 / 中长代码 (`T=0.7`, HTTP)** | 聊天 `250–300` / 代码 `350–450` | 聊天 `250–300` / 代码 `350–450` | 聊天 `220–270` / 代码 `310–400` | 与任务熵值和草稿接受率强相关 |
| **GPU 视觉识图耗时 (`384×384 PNG`)** | `0.70 s` | `0.71 s` | **`0.53 s`** | `strata-vision --gpu` |

### 2. `16K → 1M` 真冷预填充与长文解码阶梯（`DFlash2 W=8`, `T=0.7 pp=0.4`, `reused=0`, 奇数尾块）

| 上下文档位 | `v4-Q4_K_M` (PF / DEC) | `GSQ-RCO-Q4_K_S` (PF / DEC) | `v4-Q6_K` (PF / DEC) |
| :--- | :---: | :---: | :---: |
| **`16K`** | `8,964 / 239` | **`9,124 / 247`** | `8,355 / 195` |
| **`64K`** | `8,897 / 272` | **`9,058 / 338`** | `8,562 / 193` |
| **`128K`** | `8,557 / 246` | **`8,695 / 332`** | `8,250 / 274` |
| **`256K`** | `8,065 / 249` | **`8,162 / 302`** | `7,831 / 257` |
| **`512K`** | `7,306 / 234` | **`7,332 / 329`** | `7,018 / 254` |
| **`1M` (`1,048K`)** | **`6,138`** (`170.7s`) / `254` | `6,107` (`171.6s`) / **`272`** | `5,559` (`188.5s`) / `194` |
| **`1M` 双卡显存占用** | `20.0 / 19.4 GiB` | **`19.3 / 19.5 GiB`** | `20.3 / 19.6 GiB` |

---

## 二、复测前置体检（30 秒确认硬件无瓶颈）

```bash
# 1. 确认两张卡之间为 NV2（若显示 PHB / NODE / SYS 说明未走 NVLink，速度会大打折扣）
nvidia-smi topo -m

# 2. 确认显存、功耗墙与空载温度（官方全部数据均在默频 250W 下测得，无需超频）
nvidia-smi --query-gpu=index,name,memory.total,power.limit,temperature.gpu --format=csv

# 3. 确认可执行文件与模型权重均就位（见 MODELS.md）
ls -lh ./build-shale-sm75/strata-poly
```

---

## 三、三步直接复测命令

### 复测 1：直测 `MTP W=16` 代码峰值（`913 – 997 tok/s`）

以预设脚本传 `--prompt`（或 `--prompt-file`）配合 `-n 256` 直接在终端打印精确的 `prompt`（Prefill）与 `eval`（Decode）吞吐及草稿接受率：

```bash
# 1) v4-Standard-Mixed-Q4_K_M（外挂 Q4_K MTP，目标峰值 ~980–997 tok/s）
DRAFT_MODE=mtp \
MODEL_PATH=/path/to/Qwen4-35B-A3B-v4-Standard-Mixed-Q4_K_M.gguf \
PLE_GGUF=/path/to/Qwen4-35B-A3B-ngram-BF16.gguf \
MTP_SIDECAR=/path/to/mtp-Qwen4-35B-A3B-Q4_K.gguf \
DRAFT_VOCAB=/path/to/qwen4-draft-80512-bilingual.bin \
bash presets/dual-gpu-tp2/rtx2080ti-22gb-tp2-v4-q4km.sh \
  --max-context 65536 -n 256 --prompt-file /path/to/your_16k_code_prompt.txt

# 2) GSQ-RCO-Q4_K_S（使用内置 blk.40 MTP，无需 MTP_SIDECAR！目标峰值 ~942–959 tok/s）
DRAFT_MODE=mtp \
MODEL_PATH=/path/to/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf \
DRAFT_VOCAB=/path/to/qwen4-draft-80512-bilingual.bin \
bash presets/dual-gpu-tp2/rtx2080ti-22gb-tp2-gsq-q4ks-1m.sh \
  --max-context 65536 -n 256 --prompt-file /path/to/your_16k_code_prompt.txt

# 3) v4-Standard-Mixed-Q6_K（外挂 Q4_K MTP，目标峰值 ~870–914 tok/s）
DRAFT_MODE=mtp \
MODEL_PATH=/path/to/Qwen4-35B-A3B-v4-Standard-Mixed-Q6_K.gguf \
PLE_GGUF=/path/to/Qwen4-35B-A3B-ngram-BF16.gguf \
MTP_SIDECAR=/path/to/mtp-Qwen4-35B-A3B-Q4_K.gguf \
DRAFT_VOCAB=/path/to/qwen4-draft-80512-bilingual.bin \
bash presets/dual-gpu-tp2/rtx2080ti-22gb-tp2-v4-q6k-1m.sh \
  --max-context 65536 -n 256 --prompt-file /path/to/your_16k_code_prompt.txt
```

> **提示**：首次推理会触发 CUDA Graph 录制（约多花 0.5–1 秒），复测稳态速度时建议连续跑 2 轮或使用 `--serve` 模式先发一条 16 token 短预热请求，再测正式 Prompt（并注意交替不同前缀以保证 `reused=0` 纯冷预填充）。

### 复测 2：直测 `DFlash2 W=8` 日常综合与 `16K → 1M` 长文速度

把上面命令的 `DRAFT_MODE=mtp` 改为 `DRAFT_MODE=df2` 并去掉 `--max-context 65536`（预设默认即为 `1048576` = 1M，`v4_q6k` 自动带 `--kv-resident 262144`）：

```bash
DRAFT_MODE=df2 \
MODEL_PATH=/path/to/Qwen4-35B-A3B-v4-Standard-Mixed-Q4_K_M.gguf \
PLE_GGUF=/path/to/Qwen4-35B-A3B-ngram-BF16.gguf \
DFLASH2_DIR=/path/to/dflash2 \
DRAFT_VOCAB=/path/to/qwen4-draft-80512-bilingual.bin \
bash presets/dual-gpu-tp2/rtx2080ti-22gb-tp2-v4-q4km.sh \
  -n 256 --prompt-file /path/to/your_long_prompt.txt
```

### 复测 3：HTTP 服务真实端到端测速（`serve.server` + `curl`）

1. 按对应模型 JSON 启动服务（JSON 已内嵌全部 `STRATA_*` 环境变量）：
   ```bash
   cd terminal
   PYTHONPATH=. python3 -m serve.server \
     --engine strata \
     --config ../presets/dual-gpu-tp2/rtx2080ti-22gb-tp2-v4-q4km.json \
     --port 8081
   ```
2. 发送一条真实长代码请求并直接观察服务端终端打印的 `strata serve:` 实测行（含 `prompt tok/s`、`decode tok/s`、`drafts accepted %`、`expert cache hit %`）：
   ```bash
   curl -sS http://127.0.0.1:8081/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{
       "model": "qwen4-35b-a3b-v4-q4km-shale-v082-tp2",
       "temperature": 0.7,
       "top_p": 0.9,
       "max_tokens": 4096,
       "messages": [{"role": "user", "content": "Write a complete, well-tested Python 3 implementation of a thread-safe LRU cache with TTL expiration and O(1) operations."}]
     }' | python3 -c "import sys,json; d=json.load(sys.stdin); print('usage:', d.get('usage')); print('finish:', d['choices'][0]['finish_reason'])"
   ```

---

## 四、复测速度偏低时的 6 项秒查清单

如果复测时速度明显低于上表，按顺序逐项排查：

1. **解码只有 `~130 tok/s`**：草稿器未生效或 `STRATA_*` 环境变量未导出。检查启动日志是否出现 `DFlash2 drafter loaded` 或 `draft head`，并确认使用新版带 `"env"` 块的预设 JSON（或通过 `.sh` 启动）。
2. **`T=0.7` 比 `T=0.0` 慢很多**：核对环境变量是否包含 `STRATA_GPU_SAMPLE=1`、`STRATA_TP2_GPU_SAMPLE=1`、`STRATA_TP2_TOPK32_1PASS=1`、`STRATA_SPEC_REJECT=1`、`STRATA_TP2_MTP_SPEC=1`。
3. **16K Prefill 只有 4,000–6,000 而非 8,300–9,800**：检查 `nvidia-smi topo -m` 是否为 **`NV2`**（PCIe P2P 会大幅拖慢 AllReduce），并核对 `--prompt-batch 4096` 与 `STRATA_TP2_ASYNC_NVLINK=1`。
4. **`v4_q6k` 在 1M 下 OOM 或掉速**：必须同时带 `--kv-resident 262144`（Plan-1 256K 显存热环 + 1M UVA 冷环）和 `STRATA_BF16_M16=0`。
5. **模型回答变傻或 CPU 负载飙高**：检查是否误用了 `PLE-Q4.gguf`（必须换回 `39.06 GB` 原生 BF16 表格 `Qwen4-35B-A3B-ngram-BF16.gguf` 或 `21.8 GB` `PLE-Q8_0.gguf`），或是否漏了 `--expert-swaps 0 --cpu-share 0` 导致专家被换出到内存。
6. **高熵闲聊速度 ≠ 代码峰值速度**：中文发散聊天草稿接受率约 `50%–55%`（实测 `250–300 tok/s`），常规写码约 `65%–75%`（`350–450 tok/s`），高度结构化续写 / `CODE16K` 配合 `MTP W=16` 才会冲上 `900–997 tok/s`，这是投机解码的正常物理规律。
