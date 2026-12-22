# Shale 模型与外置权重唯一真值清单（`MODELS.md`）

> **⚠️ 最常见的三大误解（部署前必读，看完少走 90% 弯路）**
>
> 1. **单卡版（`v0.6.1-single-gpu`）目前仅适配 `GSQ-RCO IQ3_XXS`！**
>    单卡线未适配 `IQ3_S`、`IQ2_S`、`Q4_K_M` 等其他量化模型，请严格选用 **`GSQ-RCO IQ3_XXS`**。
> 2. **不要给 `GSQ-RCO` 模型（单卡 `IQ3_XXS` / 双卡 `Q4_K_S`）单独下载 MTP！**
>    `ISTA-DASLab` 的 `GSQ-RCO` 主 GGUF **早已内置 `blk.40` MTP 投机权重**。单卡 `IQ3_XXS` **严禁传 `--draft-model`**（直接 `--window 8`）；双卡 `GSQ-RCO-Q4_K_S` 跑峰值模式也只需 `--window 16`（不传 `--dflash2`、无需外挂 MTP）。
> 3. **`qwen4-draft-80512-bilingual.bin` 不是 MTP 模型，只是 315 KB 的双语草稿词表！**
>    它无需外网下载，装好官方 `tokenizer/` 后用本仓库 `tools/build_draft_vocab.py` 5 秒即可本地生成（也可省略改用 `--draft-vocab 151552`）。

---

## 一、按硬件选模型总表（全量已适配模型 · 内置 vs 必下 vs 互斥）

| 适用硬件 | 已适配模型（主干） | BF16 表格 / 外置 PLE | MTP 草稿权重 | DFlash2（日常加速） | 80512 草稿词表 | 视觉 `mmproj` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **🟢 单卡 22GB**<br>(`v0.6.1-single-gpu`) | **`GSQ-RCO IQ3_XXS`**<br>(`~15 GB`，单卡唯一已适配) | **📦 配套分片 `00002`**<br>（软链至下方 `39 GB` BF16 表格） | **✅ 已内置（`blk.40`）**<br>**严禁再下独立 MTP / 禁传 `--draft-model`** | ➖ 不必装（直接用内置 MTP `--window 8`） | 🛠️ 本地脚本生成（推荐） | ➖ 仅 CPU 视觉（`gpu: false`），22G 单卡勿开 GPU 视觉 |
| **🔵 双卡 2×22GB NVLink**<br>(`v0.8.2-tp2` · 极速全能) | **`v4-Standard-Mixed-Q4_K_M`**<br>(`19.56 GB`，纯显存 1M / 峰值 `996.9`) | **⬇️ 必下** `39 GB` BF16 表格（小内存备选 `PLE-Q8_0`；**禁用 `PLE-Q4`**） | 🔀 **互斥二选一**：峰值模式用外挂 `mtp-Qwen4-35B-A3B-Q4_K.gguf` (`--window 16`) | **⬇️ 日常首选**<br>`DFlash2` (`754 MB`, `--window 8`)，与 MTP 互斥 | 🛠️ 本地脚本生成（必配） | ⬇️ 可选 `mmproj-Q8_0`（双卡原生 `"gpu": true`） |
| **🔵 双卡 2×22GB NVLink**<br>(`v0.8.2-tp2` · 免外挂 MTP) | **`GSQ-RCO-Q4_K_S`**<br>(`20.92 GB`，39/40 `IQ4_XS` 0-Spill / 纯显存 1M / 峰值 `958.8`) | **📦 配套分片 `00002`**<br>（软链至下方 `39 GB` BF16 表格） | **✅ 已内置（`blk.40`）**<br>**无需另下外挂 MTP**；`DRAFT_MODE=mtp` 直接 `--window 16` | ⬇️ 日常可选 `DFlash2` (`--window 8`)，与内置 MTP 互斥 | 🛠️ 本地脚本生成（必配） | ⬇️ 可选 `mmproj-Q8_0`（双卡原生 `"gpu": true`） |
| **🔵 双卡 2×22GB NVLink**<br>(`v0.8.2-tp2` · 高精 6-bit 1M) | **`v4-Standard-Mixed-Q6_K`**<br>(`26.15 GB`，Plan-1 256K 热环 + 1M UVA / 峰值 `913.6` / `dsh` 12/12) | **⬇️ 必下** `39 GB` BF16 表格（**禁用 `PLE-Q4`**） | 🔀 **互斥二选一**：峰值模式用外挂 `mtp-Qwen4-35B-A3B-Q4_K.gguf` (`--window 16`) | **⬇️ 日常首选**<br>`DFlash2` (`754 MB`, `--window 8`)，与 MTP 互斥 | 🛠️ 本地脚本生成（必配） | ⬇️ 可选 `mmproj-Q8_0`（双卡原生 `"gpu": true`，`0.53s`） |

> 机器可读清单：AI 助手可直接解析 **[`presets/models.json`](./presets/models.json)**。

### Q4 / Q6 一键下载脚本

脚本会下载所选的 **Yanyun233 Pi-Agent v4 主模型**、两者共用的 BF16 PLE、DFlash2 和 tokenizer；默认不下载视觉 mmproj（可用已有文件）。支持断点续传，主模型会核对 SHA-256：

```bash
# Q4，默认写入 ~/qwen4-tp2
tools/download_qwen4_tp2.sh q4

# Q6，指定目录
tools/download_qwen4_tp2.sh q6 /data/models/qwen4

# 如需同时下载 Q8_0 mmproj
WITH_MMPROJ=1 tools/download_qwen4_tp2.sh q4 /data/models/qwen4
```

脚本来源：[`tools/download_qwen4_tp2.sh`](./tools/download_qwen4_tp2.sh)。

---

## 二、全套文件精确下载地址（已验证，全部为文件直链，含国内镜像 `hf-mirror.com`）

### 1. 主干模型文件（按硬件严格对号入座）

| 文件名 | 适用版本 | 大小 | 国内镜像直链（`hf-mirror.com`） | HuggingFace 原站 | 备注 |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **`Qwen4-35B-A3B-v4-Standard-Mixed-Q4_K_M.gguf`** | **双卡 `v0.8.2-tp2`** | `19.56 GB` | https://hf-mirror.com/Yanyun233/Qwen4-35B-A3B-Pi-Agent-v4-Mixed-GGUF/resolve/main/Qwen4-35B-A3B-v4-Standard-Mixed-Q4_K_M.gguf | [HF 直链](https://huggingface.co/Yanyun233/Qwen4-35B-A3B-Pi-Agent-v4-Mixed-GGUF/resolve/main/Qwen4-35B-A3B-v4-Standard-Mixed-Q4_K_M.gguf) | 双卡极速全能主力（需配下方 BF16 表格） |
| **`Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf`** | **双卡 `v0.8.2-tp2`** | `20.92 GB` | https://hf-mirror.com/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf | [HF 直链](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf) | 双卡 39/40 `IQ4_XS` 0-Spill，**内置 `blk.40` MTP**；分片 `00002` 软链下方 BF16 表格 |
| **`Qwen4-35B-A3B-v4-Standard-Mixed-Q6_K.gguf`** | **双卡 `v0.8.2-tp2`** | `26.15 GB` | https://hf-mirror.com/Yanyun233/Qwen4-35B-A3B-Pi-Agent-v4-Mixed-GGUF/resolve/main/Qwen4-35B-A3B-v4-Standard-Mixed-Q6_K.gguf | [HF 直链](https://huggingface.co/Yanyun233/Qwen4-35B-A3B-Pi-Agent-v4-Mixed-GGUF/resolve/main/Qwen4-35B-A3B-v4-Standard-Mixed-Q6_K.gguf) | 双卡高精 6-bit 1M（Plan-1，需配下方 BF16 表格） |
| **`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`** | **单卡 `v0.6.1-single-gpu`** | `~15 GB` | https://hf-mirror.com/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf | [HF 直链](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) | **单卡唯一已适配模型，内置 `blk.40` MTP（禁下独立 MTP）**；分片 `00002` 软链下方 BF16 表格 |

### 2. 共享外置组件（BF16 表格 / PLE / 草稿器 / 视觉 / Tokenizer 全部直链）

| 组件 | 文件名 / 大小 | 国内镜像直链（`hf-mirror.com`） | HuggingFace 原站 | 关键说明 |
| :--- | :--- | :--- | :--- | :--- |
| **BF16 表格 / 原生无损 BF16 PLE（首选，即 `00002-of-00002.gguf`）** | `Qwen4-35B-A3B-ngram-BF16.gguf` (`39.06 GB`) | https://hf-mirror.com/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-BF16.gguf | [HF 直链](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-BF16.gguf) | **防降智核心！0 字节显存**，仅走主机内存 `mmap`（46 GB+ 内存放 NVMe 自动防 OOM）；`v4_*` 直接 `--ple-gguf` 挂载，`GSQ-RCO` 软链为 `*-00002-of-00002.gguf` 即可共用此一份 |
| **小内存备选 PLE（Q8_0 表格）** | `Qwen4-35B-A3B-PLE-Q8_0.gguf` (`21.8 GB`) | https://hf-mirror.com/strata-engine/Qwen4-35B-A3B-Strata/resolve/main/Qwen4-35B-A3B-PLE-Q8_0.gguf | [HF 直链](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main/Qwen4-35B-A3B-PLE-Q8_0.gguf) | 适合 32–48 GB 内存机器；**严禁使用 `PLE-Q4.gguf`** |
| **DFlash2 草稿器（双卡日常首选）** | `config.json` + `model.safetensors` (`754 MB`) | https://hf-mirror.com/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/config.json <br> https://hf-mirror.com/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/model.safetensors | [config.json](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/config.json) / [model.safetensors](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/model.safetensors) | 放进同一个 `dflash2/` 目录，配 `--dflash2 ... --window 8` |
| **外挂 MTP（仅双卡 `v4-Q4_K_M` / `v4-Q6_K` 峰值模式需要）** | `mtp-Qwen4-35B-A3B-Q4_K.gguf` (`1.58 GB`) | https://hf-mirror.com/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf | [HF 直链](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf) | 给 `v4` 模型跑 `W=16` 代码峰值用；**`GSQ-RCO` 系列（单卡 `IQ3_XXS` / 双卡 `Q4_K_S`）绝对无需下载！** |
| **GPU 视觉投影权重（可选）** | `mmproj-Qwen4-35B-A3B-Q8_0.gguf` (`586 MB`) | https://hf-mirror.com/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf | [HF 直链](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) | 开启视觉必配（双卡可开 `"gpu": true`；单卡 22G 保持 `"gpu": false`） |
| **官方 Tokenizer（5 个文件直链）** | `tokenizer.json`<br>`tokenizer_config.json`<br>`vocab.json`<br>`merges.txt`<br>`chat_template.jinja` | https://hf-mirror.com/Qwen/Qwen4-35B-A3B/resolve/main/tokenizer.json <br> https://hf-mirror.com/Qwen/Qwen4-35B-A3B/resolve/main/tokenizer_config.json <br> https://hf-mirror.com/Qwen/Qwen4-35B-A3B/resolve/main/vocab.json <br> https://hf-mirror.com/Qwen/Qwen4-35B-A3B/resolve/main/merges.txt <br> https://hf-mirror.com/Qwen/Qwen4-35B-A3B/resolve/main/chat_template.jinja | [HF 仓库](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main) | 放进同一个 `tokenizer/` 目录；核对特殊 ID：`eos=248046`、`pad=248044`、`<think>=248068`、`</think>=248069` |
| **80,512 双语草稿词表** | `qwen4-draft-80512-bilingual.bin` (`~315 KB`) | 本地仓库脚本 5 秒生成（不需外网） | 本地生成 | 见下方命令，省 84 MiB 显存并提速草稿头 34.6% |

---

## 三、一键下载与本地生成草稿词表脚本（国内 `hf-mirror.com` 断点续传）

### A. 双卡 2×22GB 共享底座 + 按需三选一（可全下共用同一份 BF16 表格！）

```bash
MODELS_DIR="${MODELS_DIR:-$HOME/qwen4/models}"
mkdir -p "$MODELS_DIR/dflash2" "$MODELS_DIR/tokenizer"

# 1. 共享 BF16 表格（39.06 GB，单/双卡全部模型共用这一份；32G小内存可改下 PLE-Q8_0.gguf）
curl -fL -C - -o "$MODELS_DIR/Qwen4-35B-A3B-ngram-BF16.gguf" \
  "https://hf-mirror.com/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-BF16.gguf"

# 2. 按需下载 1–3 个双卡模型（可按喜好注释不需要的）：
# (2a) v4-Standard-Mixed-Q4_K_M (19.56 GB · 极速全能 996.9 tok/s)
curl -fL -C - -o "$MODELS_DIR/Qwen4-35B-A3B-v4-Standard-Mixed-Q4_K_M.gguf" \
  "https://hf-mirror.com/Yanyun233/Qwen4-35B-A3B-Pi-Agent-v4-Mixed-GGUF/resolve/main/Qwen4-35B-A3B-v4-Standard-Mixed-Q4_K_M.gguf"

# (2b) GSQ-RCO-Q4_K_S (20.92 GB · 内置 blk.40 MTP 免外挂 958.8 tok/s) + 软链分片 00002
curl -fL -C - -o "$MODELS_DIR/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf" \
  "https://hf-mirror.com/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf"
ln -sf "Qwen4-35B-A3B-ngram-BF16.gguf" \
  "$MODELS_DIR/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00002-of-00002.gguf"

# (2c) v4-Standard-Mixed-Q6_K (26.15 GB · 高精 6-bit Plan-1 1M / dsh 12/12 最稳)
curl -fL -C - -o "$MODELS_DIR/Qwen4-35B-A3B-v4-Standard-Mixed-Q6_K.gguf" \
  "https://hf-mirror.com/Yanyun233/Qwen4-35B-A3B-Pi-Agent-v4-Mixed-GGUF/resolve/main/Qwen4-35B-A3B-v4-Standard-Mixed-Q6_K.gguf"

# 3. DFlash2 日常草稿器 (754 MB) + 外挂 MTP (1.58 GB，仅 v4-Q4_K_M / v4-Q6_K 测 W=16 峰值用)
curl -fL -C - -o "$MODELS_DIR/dflash2/config.json" \
  "https://hf-mirror.com/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/config.json"
curl -fL -C - -o "$MODELS_DIR/dflash2/model.safetensors" \
  "https://hf-mirror.com/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/model.safetensors"
curl -fL -C - -o "$MODELS_DIR/mtp-Qwen4-35B-A3B-Q4_K.gguf" \
  "https://hf-mirror.com/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf"

# 4. GPU 视觉权重 (586 MB，可选)
curl -fL -C - -o "$MODELS_DIR/mmproj-Qwen4-35B-A3B-Q8_0.gguf" \
  "https://hf-mirror.com/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf"

# 5. 官方 Tokenizer 5 个文件
for f in tokenizer.json tokenizer_config.json vocab.json merges.txt chat_template.jinja; do
  curl -fL -C - -o "$MODELS_DIR/tokenizer/$f" \
    "https://hf-mirror.com/Qwen/Qwen4-35B-A3B/resolve/main/$f"
done

# 6. 本地生成 80,512 双语草稿词表（不是 MTP！）
python3 tools/build_draft_vocab.py \
  --tokenizer "$MODELS_DIR/tokenizer" \
  --k 80512 --mode bilingual-balanced --wave-align 2176 \
  --out "$MODELS_DIR/qwen4-draft-80512-bilingual.bin"
```

### B. 单卡 22GB 一键下载脚本（`GSQ-RCO IQ3_XXS` 内置 MTP + BF16 表格 + Tokenizer + 草稿词表）

```bash
MODELS_DIR="${MODELS_DIR:-$HOME/qwen4/models}"
mkdir -p "$MODELS_DIR/tokenizer"

# 1. 单卡唯一已适配主干：GSQ-RCO IQ3_XXS (~15 GB，已内置 blk.40 MTP，勿下独立 MTP！)
curl -fL -C - -o "$MODELS_DIR/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" \
  "https://hf-mirror.com/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"

# 2. BF16 表格（39.06 GB 原生 BF16 PLE 查表，0 字节显存）并零拷贝软链为分片 00002
curl -fL -C - -o "$MODELS_DIR/Qwen4-35B-A3B-ngram-BF16.gguf" \
  "https://hf-mirror.com/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
ln -sf "Qwen4-35B-A3B-ngram-BF16.gguf" \
  "$MODELS_DIR/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"

# 3. 官方 Tokenizer 5 个文件
for f in tokenizer.json tokenizer_config.json vocab.json merges.txt chat_template.jinja; do
  curl -fL -C - -o "$MODELS_DIR/tokenizer/$f" \
    "https://hf-mirror.com/Qwen/Qwen4-35B-A3B/resolve/main/$f"
done

# 4. 本地生成 80,512 双语草稿词表（不是 MTP！）
python3 tools/build_draft_vocab.py \
  --tokenizer "$MODELS_DIR/tokenizer" \
  --k 80512 --mode bilingual-balanced --wave-align 2176 \
  --out "$MODELS_DIR/qwen4-draft-80512-bilingual.bin"
```

套用预设 [`presets/single-gpu/rtx2080ti-22gb-iq3xxs.json`](./presets/single-gpu/rtx2080ti-22gb-iq3xxs.json) 即可直接启动。
