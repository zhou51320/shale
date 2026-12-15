# Shale（页岩引擎 · v0.5）

**专为老旧与高性价比 NVIDIA GPU 打造的极限大模型推理引擎，将 NVIDIA Turing (`sm_75`) 架构硅片算力压榨至寄存器与 SASS 指令级。**

> **上游致谢与开源协议**：**Shale** 基于 **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)**（VecSzn 及 PolyStrata 贡献者）与 **[Strata](https://github.com/Niko1221/Strata)**（Niko1221 及 Strata 贡献者）深度分叉构建，完整保留上游全部 Git 提交历史与原始 MIT [`LICENSE`](./LICENSE)。

[English README (`README.md`)](./README.md) · [硬件配置预设 (`presets/`)](./presets/README.md) · [131K 双语草稿词表脚本 (`tools/build_draft_vocab.py`)](./tools/build_draft_vocab.py) · [可复现质量审计与性能剖析 (`benchmarks/shale_v02/`)](./benchmarks/shale_v02/README.md) · [TU102 `IMMA.8832.S4` 硅片原型 (`experiments/turing_int4_tc/`)](./experiments/turing_int4_tc/README.md)

---

## 核心战绩 — 单张魔改 RTX 2080 Ti 22GB (`sm_75`, 320W) · `Qwen4-35B-A3B`

- **实测平台**：单张魔改 **NVIDIA RTX 2080 Ti 22GB**（`TU102`，Turing `sm_75`，68 SM，352-bit GDDR6 **616 GB/s**，甜点频点 7400 MHz MEM / +90 MHz GR，320W 功耗墙，单块最大动态共享内存 64 KiB，无 `cp.async`、无原生 BF16/FP8）+ Intel Xeon E5-2698B v3（2014 年 Haswell-EP）+ 128 GB DDR3 + PCIe 3.0。
- **测试模型与显存占用**：`Qwen4-35B-A3B`（`SC117` 权重级去拒绝 **`GSQ-RCO IQ3_XXS`**，40 Trunk 层 [30 GDN + 10 QSA] + 1 MTP 侧载层 `qwen4-mtp-1207.gguf`，256 路由专家 / 8 激活），**`10,496 / 10,496` 全专家 100% 常驻显存**（`0` CPU 溢出），**`128K` 纯显存热环（`--kv-resident 131072`）+ `512K` UVA 混合环（`--max-context 524288`）**，稳态峰值显存 **`~19.3 GiB`**。

| 实测场景（`Shale v0.5`，单张魔改 RTX 2080 Ti 22GB，320W） | 采样 / 口径 | 实测吞吐与结果 |
| :--- | :---: | :--- |
| **16K 冷启动预填充（`code16k`）** | `cached=0`, 16,384 tok | 稳态 **`5,711–5,737 tok/s`** · 峰值 **`5,941.6 tok/s`**（仅 **`2.76 s`**，较 `v0.3.5` 达 **`2.11×`**；`nsys` 纯 PF **`5,806.6 tok/s`**） |
| **4K 代码解码（生产非贪心采样）** | `T=0.7, top_p=0.9` | **`534.1 tok/s`**（生产随机采样直接冲破 530+ tok/s） |
| **16K 长上下文代码解码** | `T=0`, 16K ctx | **`505.8–511.1 tok/s`**（短代码修复 `cf128` **`461.7–464.7 tok/s`**） |
| **40 轮真机复杂开发实战（3D 鹈鹕）** | `T=0.7, top_p=0.9`，输出 61,299 tok | 全程加权均值 **`245.93 tok/s`**（上下文 56.8K）：Turn 1 深度思考 `23,094 tok @ 207.2` · Turn 2 写主代码 `24,831 tok @ 309.4`（**峰值 `315.3 tok/s`**），自主定位修复 2-Bone IK 骨骼 Bug |
| **中文长写 & 全 GPU 滑窗惩罚（`D6-D`）** | `T=0.7` / `T=0.8 + P=0.6` | 日常中文 **`242.1–259.2 tok/s`** · 开惩罚中文 **`250.64 tok/s`**（比 CPU 回退快 **`+18.1%`**）· 开惩罚代码 **`305.10 tok/s`**（**`+15.5%`**） |
| **跨 2× 热环 16K UVA 压测（`--kv-resident 8192`）** | `STRATA_UVA_QSA=1` vs 原版 `0` | 解码 **`311.97 tok/s`**（原版 **`2.34×`**）· 预填充 **`3,417.2 tok/s`**（原版 **`9.37×`**），逐位哈希完全一致 |

### 辟谣：为什么 `GSQ-RCO IQ3_XXS` 不是掉光智商的普通 3-bit？
很多人看到文件名里的 `IQ3` 就以为是把精度砍废的极限压缩版。本生产栈挂载的是 ISTA-DASLab 的 **非均匀混合精度 `GSQ-RCO` 方案（全模型 911 个张量，均摊 `3.25 bpw`）** + **SC117 权重级外科去拒绝**：
- **100% 保留原版 BF16 / F32**：词嵌入（`1.02 GB`）、20.5B N-gram 查表（`40.96 GB`）及全部 Norm/Router（`413` 个张量）零压缩保留原生精度。
- **核心层锁死 `Q8_0`（280 个）与 `Q6_K / Q5_K / Q4_K`（78 个）**：共享专家、GR 注意力投影与输出头（`output.weight: Q6_K`）死保逻辑推理精度；仅对高度冗余的 256 选 8 路由专家使用 Gumbel-Softmax 优化码本压缩。
- **精度与无审查铁证**：ISTA-DASLab 官方全套基准均分 **`76.08` vs 原版 BF16 `75.91`（保留率 `100.2%`）**；`Shale v0.5` 满开 8K 审计 **`Top-1 = 256/256 (100.00%)`**、`meanKLD = 3.619e-06`；SC117 权重级去拒绝 `5/5` 边界压测零拒答零说教、不降智。

---

## 版本演进表（`v0.1` → `v0.5`）

> **严谨口径**：`v0.1`–`v0.3.1` 演进基线采用封存 `Qwen4-35B-A3B`（`IQ3_S`），纯软件与 `+1207 MTP` 严格分列；`v0.3.3`–`v0.5` 借助通用 `5×5` 持久化 `IQ2/IQ3` MoE 与 `128K` 纯显存热环，单卡即可 100% 显存常驻运行 `SC117` 去拒绝 `GSQ-RCO IQ3_XXS` + `1207 MTP` + `qwen4-draft-131072-enzh.bin`。

| 版本 / 标签 | 核心 Turing (`sm_75`) 架构突破 | 实测里程碑 |
| :--- | :--- | :--- |
| **`v0.1`** (`shale-v0.1-frozen`, C8–C13) | `sm_75` FP16 GDN Tensor Core（`2.95×`）、全 Trunk 40 层 Decode CUDA Graph、无 Bank 冲突 128 线程 `m8n8k16` INT8 TC 稠密/GR 与 `IQ3_S` MoE、0-ULP 精确 Split-3/3 剪枝 LM Head（`T=0`）。 | 纯软件 `299.1 tok/s`（`+MTP` `326.5 / 338.5 tok/s` `cf128`）；峰值 `19.23 GiB`。 |
| **`v0.2`** (`shale-v0.2-release`, C14–C15) | Turing 64 KiB SMEM 紧缩（修复 `+640 B` 溢出，解锁 `Q4_K/Q5_K` `NJ=8 / 512 th` Prefill）、Decode 胶水核融合与 `float4` 向量化。 | 16K Prefill **`2,543.9 tok/s`**；`cf128` 纯软件 **`301.0`** / `+MTP` **`342.8 tok/s`**；`19.19–19.21 GiB`。 |
| **`v0.3`** (`shale-v0.3-release`, `76f086807`) | Tile-Local SoA + `S=8` 持久化 MoE 巨核（`Arch 1+2`）；`sm_75` INT8-TC Flash-Decode 与 FP16-TC FlashAttention（`Arch 4/4B`）；1-Step MTP CUDA Graph（`Arch 3`）；`0 B` 填充 Dense/`Q8_0` 双平面 SoA + 全词表 GPU `T>0` 采样（`Arch 5`）。 | 16K Prefill **`2,891.8 tok/s`**；`cf128` **`403.3 tok/s`**（`+MTP`）；D2H 直降 **`-99.69%`**；`18.40 GiB`。 |
| **`v0.3.1`–`v0.3.5`** (`v0.3.5`, `db36253f1`) | **UVA 512K 混合热冷环 QSA**、**5×5 通用持久化 `IQ2/IQ3` MoE（`39/40` 层）**、**`99.61%` Verify-Tail CUDA Graph**、**100% 无损 GPU Leviathan 投机拒绝采样**、**`Q6_K IMMA.8816` 全 `M=3..8`**、**Turing `MATCH.ANY` QSA Indexer（`2.09×`）** 与 **`131,072` 双语草稿词表**（根治中文 `-26.4 tok/s` 暗坑）。 | 16K Prefill **`2,819.5 tok/s`**；实机 3D 鹈鹕 **`240.1 tok/s`**；`code16k` **`466.9 tok/s`**；`128K` 热环 + `512K` UVA 仅 **`18.85 GiB`**。 |
| **`v0.4`** (`shale-v0.4-m15-hotfix-release`, `M1–M15`) | **全链路 Turing FP16 Tensor Core 预填充重构（`0 B` 额外常驻显存）**：QSA Union SMEM 位图（`M1`）、零溢出 `i8m_k128` + 原生 `IQ1_M (T=29)`（`M2/M12`）、2-CTA 单平面 FP16TC GDN（`M3/M13`）、满速 FP16TC Dense K-Quant/`Q8_0`/BF16（`M7/M10`）、FP16TC QSA 索引器（`M9`, `4.65×`）、MoE 复用死 SMEM 128-bit FP16 写回 + Dual-KV `Bc=16`（`M14`）、GDN `qkv_`/B.wo 直出 FP16 + 半尺寸 FP16 Embed H2D（`M15`）。 | 16K 冷预填充 **`2,808 → 稳态 5,571.7–5,737 / 峰值 5,941.6 tok/s`**（**`2.00×–2.11×`**），`nsys` 纯 PF **`5,806.6 tok/s`**，`M=1` 解码 `0.0%` 回归，`0 B` 额外显存。 |
| **`v0.5`** (`v0.5.0`, `D1–D6-D` + `81a234f42`) | **六阶段图灵解码与全 GPU 滑窗惩罚攻坚**：Dense SoA & BF16 Router Split-K（`D1`）、融合 GR Down TC 与 SharedExp SwiGLU+Q8_1（`D2`）、**零快照 GDN 乒乓状态 Bank**（`D3`）、单图切 Bank + Layer-0 PLE 重叠 + Spin Sync（`D4`）、SMEM 位图去重 `route_and_group_lpt`（`D5`）、融合 K+V UVA 写入 + 68-SM `fdec` Split-KV（`D6-B`）、**全 GPU 零溢出滑窗惩罚核 + Tail Graph Mode 4 + 惩罚下数学无损投机拒绝采样（`D6-D`）**，及 `gdn_mma_supports_qkv_f16()` 与 `lin_i8m` 防劫持修复（`81a234f42`）。 | 4K `T=0.7` 代码 **`534.1 tok/s`**；16K 代码 **`505.8–511.1 tok/s`**；开惩罚中文 **`250.64 tok/s`（`+18.1%`）**、代码 **`305.10 tok/s`（`+15.5%`）**；40 轮 3D 鹈鹕均值 **`245.93 tok/s`**（峰 **`315.3`**）；16K PF 峰 **`5,941.6 tok/s`**。 |

### 为什么需要 `131,072` 双语草稿词表？
在 `Qwen4-35B-A3B` 的 248,320 词表中，`[0..95k)` 为英文/代码/单字节，而核心中文多字词集中在 `[95k..152k)`。原 `98,304` 英文草稿词表截断了 `[100k..152k)` 中 `96.6%–99.1%` 的中文词，导致纯中文 `<think>` 段白丢 **`-26.4 tok/s`**。构建紧凑的 **`131,072` 行中英双语草稿词表**（`qwen4-draft-131072-enzh.bin`，比 98K 仅多 `+36 MiB` 显存）即可让中文长创作与英文彻底拉平，同时不拖慢英文与代码草稿头带宽。

---

## 质量铁证与全核零溢出审计（100% PASS）

| 审计维度 | 测试口径与覆盖范围 | 实测铁证 | 判定 |
| :--- | :--- | :--- | :---: |
| **SASS 全核零溢出审计** | 对全部 `v0.1`–`v0.5` Shale CUDA 核执行 `cuobjdump -res-usage / -sass` | 全核严格满足 **`STACK == 0 && LOCAL == 0 && LDL == 0 && STL == 0`**（`0` 违规） | **PASS** |
| **`v0.5` 长文 8K 精度审计** | 满开 `v0.5` 生产二进制（`81a234f42`）对拍 `v0.3.5`（`window=1`，8,192 prompt + 256 步） | **`Top-1 = 256 / 256 (100.00%)`**，**`meanKLD = 3.619e-06`**，**`ΔPPL = +0.000%`**，8K PF `5,410.9 tok/s` | **PASS** |
| **`ALL=0` 0-ULP 回退验证** | 全部 `v0.4`/`v0.5` 开关置 `0`，`window=1`，`2K+512` 对拍基线 | **`512 / 512` `0-ULP` 逐比特一致**（`meanKLD = 0.000e+00`, `ΔPPL = +0.000%`） | **PASS** |
| **GSQ-RCO 精度 & `SC117` 无审查** | ISTA-DASLab 官方基准 + 5 题边界压测 + Python `min_window` + 40 轮 61.3K-tok Three.js 2-Bone IK 自修 | **`76.08` vs `75.91` BF16（`100.2%`）**；**`5 / 5`** 零拒答；算法 3/3 PASS；40 轮复杂工程 PASS | **PASS** |
| **`66K` 跨边界 NIAH & 跨热环 UVA** | `--kv-resident 32768` 跨边界多针召回 + `16K` 跨 `--kv-resident 8192`（2× 溢出） | **`4 / 4`（100%）全召回**；跨 2× 热环解码 **`312.0 tok/s`（`2.34×`）** / 预填充 **`3,417.2 tok/s`（`9.37×`）**，逐位 SHA 一致 | **PASS** |
| **确定性与 GPU 惩罚精确对拍** | `7400/+90` 频点 3 轮确定性复测 + `D6-D` GPU vs CPU 滑窗惩罚 `M=1` 对拍 | **`3 / 3` 逐比特一致 SHA**；`M=1` GPU 与 CPU 惩罚 **`256 / 256` 逐词完全一致** | **PASS** |

---

## 快速编译、生成 131K 双语草稿词表与运行（`sm_75` Turing）

### 固定配置启动（离线包）

离线包提供 `config/qwen4-iq3-s-vision.json` 和 `run-qwen4iq3.sh`。先编辑 JSON 中的 `model`、`args` 里的 `--model`、`vision.mmproj` 和 `vision.gpu`；启动脚本只读取该文件，不会重写配置或启动参数：

```bash
cd /path/to/shale-sm75-ubuntu24.04-cuda13-offline
./run-qwen4iq3.sh config/qwen4-iq3-s-vision.json
```

纯文本模式可复制一份 JSON，删除 `vision` 节并保留 `--model`、`--draft-vocab-file`；CPU 视觉模式把 `vision.gpu` 改为 `false`。模型文件仍放在你自己的模型目录，`model-data/` 只保存 tokenizer、草稿词表和日志。

### 1. 编译（`sm_75`）
```bash
cmake -S engine -B build-shale-sm75 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="75-real" \
  -DSTRATA_GEOMETRY=flash_next \
  -DSTRATA_ENABLE_CUDA=ON

cmake --build build-shale-sm75 --target strata-poly -j $(nproc)
```

### 2. 生成 `131,072` 双语草稿词表（`qwen4-draft-131072-enzh.bin`）
```bash
python3 tools/build_draft_vocab.py \
  --k 131072 \
  --mode cjk-hybrid \
  --tokenizer /path/to/qwen4/tokenizer \
  --out /path/to/qwen4-draft-131072-enzh.bin
```
> 如需加入自定义语料，可附加 `--corpus /path/to/docs /path/to/code`；也可省略 `--draft-vocab-file`，直接使用 `--draft-vocab 151552` 零文件覆盖完整 `[0..151,552)` 中英前缀。

### 3. 运行（单卡魔改 RTX 2080 Ti 22GB `v0.5` 预设）
```bash
export SHALE_BIN=./build-shale-sm75/strata-poly
export MODEL_PATH=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf
export DRAFT_VOCAB=/path/to/qwen4-draft-131072-enzh.bin
export MTP_SIDECAR=/path/to/qwen4-mtp-1207.gguf   # 可选

./presets/rtx2080ti-22gb-mod.sh --prompt "用 CUDA 写一个 warp 级归约内核。" --max-new 256
```

更多显存档位预设（**22GB 魔改 2080 Ti `v0.5` 实测配置**［`--kv-resident 131072 --max-context 524288`］、**16GB Tesla T4** 与 **11GB 2080 Ti** 显存预算参考预设）及全部 `v0.1`–`v0.5` 可独立开关的环境变量矩阵详见 [`presets/README.md`](./presets/README.md)。

---

## 致谢与协议

- 本项目基于 **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)** 与 **[Strata](https://github.com/Niko1221/Strata)** 打造，量化基础来自 GGML。
- 采用 MIT 开源协议，详见根目录 [`LICENSE`](./LICENSE)。
