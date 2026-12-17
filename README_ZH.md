# Shale（页岩引擎 · v0.6）

**专为老旧与高性价比 NVIDIA GPU 打造的极限大模型推理引擎，将 NVIDIA Turing (`sm_75`) 架构硅片算力压榨至寄存器与 SASS 指令级。**

> **上游致谢与开源协议**：**Shale** 基于 **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)**（VecSzn 及 PolyStrata 贡献者）与 **[Strata](https://github.com/Niko1221/Strata)**（Niko1221 及 Strata 贡献者）深度分叉构建，完整保留上游全部 Git 提交历史与原始 MIT [`LICENSE`](./LICENSE)。

[English README (`README.md`)](./README.md) · [硬件配置预设 (`presets/`)](./presets/README.md) · [80K 双语平衡草稿词表脚本 (`tools/build_draft_vocab.py`)](./tools/build_draft_vocab.py) · [可复现质量审计与性能剖析 (`benchmarks/shale_v02/`)](./benchmarks/shale_v02/README.md) · [TU102 `IMMA.8832.S4` 硅片原型 (`experiments/turing_int4_tc/`)](./experiments/turing_int4_tc/README.md)

---

## 核心战绩 — 单张魔改 RTX 2080 Ti 22GB (`sm_75`, 320W) · `Qwen4-35B-A3B`

- **实测平台**：单张魔改 **NVIDIA RTX 2080 Ti 22GB**（`TU102`，Turing `sm_75`，68 SM，352-bit GDDR6 **616 GB/s**，甜点频点 7400 MHz MEM / +90 MHz GR，320W 功耗墙，单块最大动态共享内存 64 KiB，无 `cp.async`、无原生 BF16/FP8）+ Intel Xeon E5-2698B v3（2014 年 Haswell-EP）+ 128 GB DDR3 + PCIe 3.0。
- **测试模型与显存占用**：`Qwen4-35B-A3B`（`SC117` 权重级去拒绝 **`GSQ-RCO IQ3_XXS`**，40 Trunk 层 [30 GDN + 10 QSA] + 1 MTP 侧载层 `qwen4-mtp-1207.gguf` + `80,512` 行波次对齐双语草稿词表 `qwen4-draft-80512-bilingual.bin`），**`10,496 / 10,496` 全专家 100% 常驻显存**（`11.8 GiB`，`0` CPU 溢出），**`256K` 纯显存热环（`--kv-resident 262144`）+ `512K` UVA 混合环（`--max-context 524288`）**，稳态峰值显存 **`~21.0–21.3 GiB`**。

| 实测场景（`Shale v0.6`，单张魔改 RTX 2080 Ti 22GB，320W） | 采样 / 口径 | 实测吞吐与结果 |
| :--- | :---: | :--- |
| **16K 冷启动预填充（`code16k`）** | `cached=0`, 16,384 tok | 均值 **`5,950.0 tok/s`**（中位 `5,952.2`）· 峰值 **`5,954.6 tok/s`**（仅 **`~2.75 s`** 读完 16K） |
| **中文长写（`ZH_2048`）** | `T=0.7, top_p=0.9` | 均值 **`266.09 tok/s`** · 峰值 **`288.63 tok/s`**（`10.88–11.44 ms/r`） |
| **代码实现（`CODE_IMPL`）** | `T=0.7, top_p=0.9` | 均值 **`335.18 tok/s`** · 峰值 **`345.18 tok/s`**（`12.58–13.01 ms/r`） |
| **4K 代码续写（`CODE_4K`）** | `T=0.7, top_p=0.9` | 均值 **`440.43 tok/s`** · 峰值 **`528.60 tok/s`**（草稿接受率 `98.7%`） |
| **16K 代码续写（`CODE_16K`）** | `T=0`, 16K ctx | 均值 **`549.52 tok/s`** · 峰值 **`583.81 tok/s`**（净产出 `8.00 tok/r`，`13.70 ms/r`） |
| **代码重构（`CODE_EDIT`）** | `T=0` / `T=0.7`, 1.6K ctx | `T=0` **`540.18`**（峰 **`574.38`**）· `T=0.7` **`521.56`**（峰 **`540.08`**） |
| **510K 跨界长上下文（`498.0K`）** | `256K` 显存 + `512K` 内存，`T=0.7` | 冷预填充 **`3,987.8 tok/s`**（`127.88 s`）· 解码 **`188.04 tok/s`**（显存 `21,277 MiB`） |
| **多并发聚合吞吐（`--batch 8`）** | `B=8`，`8K` ctx，`T=0.3` 数学 | 聚合 **`413.43 tok/s`**（**`3.29×`** vs `B=1`），E2E **`373.83 tok/s`**，数学 **`8/8` 全对**（`18,010 MiB`） |
| **防前端小上限截断（`min_max_tokens=32768`）** | 客户端刻意传 `max_tokens=4096` | 自动抬升至 `32,768`；完整输出 **`9,335–9,783` tok** 单文件 HTML5（`270.2–314.6 tok/s`，`finish=stop`） |

### 长上下文全梯度实测曲线（`16K → 510K`，同机连续冷预填充 + `T=0.7` 解码）

| 上下文规模 | 层级 | 冷预填充 (`tok/s`) | 预填充耗时 | `T=0.7` 解码 (`tok/s`) | 峰值显存 |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `16.0K` (`16,384`) | `HOT_VRAM` | `5,495.0` | `2.98 s` | `262.19` | `21,136 MiB` |
| `64.0K` (`65,536`) | `HOT_VRAM` | `5,326.9` | `12.30 s` | `307.47` | `21,197 MiB` |
| `128.0K` (`131,072`) | `HOT_VRAM` | `5,021.1` | `26.10 s` | `289.59` | `21,281 MiB` |
| `192.0K` (`196,608`) | `HOT_VRAM` | `4,856.5` | `40.48 s` | `211.41` | `21,244 MiB` |
| `256.0K` (`262,144`) | `HOT_VRAM` | `4,660.1` | `56.25 s` | `209.90` | `21,276 MiB` |
| `384.0K` (`393,216`) | `HYBRID_COLD_RAM` | `4,281.5` | `91.84 s` | `189.00` | `21,262 MiB` |
| `498.0K` (`509,952`) | `HYBRID_COLD_RAM` | **`3,987.8`** | `127.88 s` | **`188.04`** | `21,277 MiB` |

### 多并发聚合吞吐（`--batch B --max-context 8192`，`T=0.3` 数学题）

| 并发数 `B` | 聚合解码 (`AGG tok/s`) | 相对 `B=1` 倍率 | 单路速度 (`tok/s`) | 含 Prefill 端到端 (`E2E tok/s`) | 峰值显存 |
| :---: | ---: | :---: | ---: | ---: | ---: |
| `1` | `125.65` | `1.00×` | `125.65` | `122.50` | `16,567 MiB` |
| `2` | `169.42` | `1.35×` | `84.71` | `161.96` | `16,783 MiB` |
| `3` | `256.82` | `2.04×` | `85.61` | `243.37` | `16,988 MiB` |
| `4` | `317.46` | `2.53×` | `79.37` | `297.85` | `17,181 MiB` |
| `5` | `350.04` | `2.79×` | `70.01` | `325.91` | `17,415 MiB` |
| `6` | `375.12` | `2.99×` | `62.52` | `347.30` | `17,604 MiB` |
| **`8`** | **`413.43`** | **`3.29×`** | **`51.68`** | **`373.83`** | **`18,010 MiB`** |

### 辟谣：为什么 `GSQ-RCO IQ3_XXS` 不是掉光智商的普通 3-bit？
很多人看到文件名里的 `IQ3` 就以为是把精度砍废的极限压缩版。本生产栈挂载的是 ISTA-DASLab 的 **非均匀混合精度 `GSQ-RCO` 方案（全模型 911 个张量，均摊 `3.25 bpw`）** + **SC117 权重级外科去拒绝**：
- **100% 保留原版 BF16 / F32**：词嵌入（`1.02 GB`）、20.5B N-gram 查表（`40.96 GB`）及全部 Norm/Router（`413` 个张量）零压缩保留原生精度。
- **核心层锁死 `Q8_0`（280 个）与 `Q6_K / Q5_K / Q4_K`（78 个）**：共享专家、GR 注意力投影与输出头（`output.weight: Q6_K`）死保逻辑推理精度；仅对高度冗余的 256 选 8 路由专家使用 Gumbel-Softmax 优化码本压缩。
- **精度与无审查铁证**：ISTA-DASLab 官方全套基准均分 **`76.08` vs 原版 BF16 `75.91`（保留率 `100.2%`）**；`Shale v0.6` 对拍未修改官方上游在 `63K` 真实长对话取得 **`Top-1 = 64/64 (100.00%)`**（`meanKLD = 7.421e-04`），`352K` 跨 256K 边界三针 NIAH 100% 精确召回。

### 重要声明：量化模型选型与防重复思考 / 思考链崩塌指南

> **部署前必读**：社区反馈的**“重复思考 / 思考链（CoT）崩塌 / 只思考不输出正文或中途截断”**问题，绝大多数并非内核计算漂移，而是由**低比特量化版本不一致**、**贪心采样**或**前端小 `max_tokens` 截断**导致。为避免踩坑，请务必按以下说明配置：

1. **量化模型尽量与本仓库实测版本保持一致（强烈推荐 `GSQ-RCO IQ3_XXS`）**：
   - 同名 `IQ3_XXS` 的不同量化配方差异极大。本仓库全部质量审计与测速基于 **ISTA-DASLab 非均匀混合精度 `GSQ-RCO IQ3_XXS`（均摊 `3.25 bpw`）**（`SC117` 去拒绝版），其词嵌入、Norm、Router、共享专家、注意力投影与输出头均保持高比特精度。
   - 其他激进压缩的普通 / 动态低比特 `IQ3_XXS` 变体（例如对敏感层压缩过重的 `UD-IQ3_XXS`）在多轮长考任务中**显著更容易出现重复思考与思考链崩塌**。
   - 若无法使用同款 `GSQ-RCO IQ3_XXS`，建议优先换用更高精度的量化（如显存允许时选 `Q4_K_M` / `UD-Q4_K_XL`），避免混用未验证的极限 `IQ3_XXS` 权重。
2. **防重复思考、思考链崩塌与截断的推荐配置（`v0.6` 已内置）**：
   - **日常/长考严禁贪心采样（`T=0`）**：请使用预设非贪心参数（`"temperature": 0.7`, `"top_p": 0.9`）；长上下文与多轮 Agent 下开 `T=0` 极易陷入死循环复读。
   - **开启服务端自动破环 `"reasoning_loop_recovery": "recover"`**（[`presets/rtx2080ti-22gb-mod.json`](./presets/rtx2080ti-22gb-mod.json) 已默认开启）：一旦检测到 `<think>` 陷入重复思考循环，服务端会自动收束思考链并恢复正常正文输出，避免无限烧 token。
   - **不要默认拉高 `presence_penalty`**：实测 `presence_penalty=0.6` 会损伤复杂工程/3D 代码质量，因此默认预设保持关闭；仅当你换用了其他量化且仍偶发复读时，再轻度开启（如 `0.2–0.4`，配合 `STRATA_GPU_PENALTY_V05=1` 全 GPU 加速）。
   - **开启防前端小上限截断**：服务端保持 `"answer_room": false` + `"min_max_tokens": 32768`，避免聊天前端默认下发 `4096`/`8192` 的 `max_tokens` 把长思考直接腰斩导致空回复或代码未闭合。
   - **`v0.6` 引擎底层已同步修复**：补齐了 `gpu_sample` `top_k=0` 溢出回退与 `Engine::load_state()` 状态同步重置，消除长会话下的采样路径异常。
3. **现阶段请勿开启 GPU 视觉塔（`"vision": { "gpu": true }`）**：
   - Shale 目前**尚未专门开发与适配可直接共存的 GPU 视觉塔方案**。
   - 强行开启 `strata-vision --gpu` 会额外常驻占用约 `1.1 GiB` 显存，在单卡 22GB 跑 `256K` 纯显存热环 + 100% 全专家常驻时会直接 OOM，或被迫压缩热环导致实机速度暴跌。
   - 如需看图，请保持 `"vision": { "gpu": false }`（走 CPU 视觉编码）；纯文本/代码场景可直接不配置 `vision` 段。

---

## 版本演进表（`v0.1` → `v0.6`）

> **严谨口径**：`v0.1`–`v0.3.1` 演进基线采用封存 `Qwen4-35B-A3B`（`IQ3_S`），纯软件与 `+1207 MTP` 严格分列；`v0.3.3`–`v0.6` 借助通用 `5×5` 持久化 `IQ2/IQ3` MoE，单卡 100% 显存常驻运行 `SC117` 去拒绝 `GSQ-RCO IQ3_XXS` + `1207 MTP`（`v0.6` 升级为 `256K` 纯显存热环 + `512K` UVA 混合环 + `80,512` 双语平衡草稿词表）。

| 版本 / 标签 | 核心 Turing (`sm_75`) 架构突破 | 实测里程碑 |
| :--- | :--- | :--- |
| **`v0.1`** (`shale-v0.1-frozen`, C8–C13) | `sm_75` FP16 GDN Tensor Core（`2.95×`）、全 Trunk 40 层 Decode CUDA Graph、无 Bank 冲突 128 线程 `m8n8k16` INT8 TC 稠密/GR 与 `IQ3_S` MoE、0-ULP 精确 Split-3/3 剪枝 LM Head（`T=0`）。 | 纯软件 `299.1 tok/s`（`+MTP` `326.5 / 338.5 tok/s` `cf128`）；峰值 `19.23 GiB`。 |
| **`v0.2`** (`v0.2.0`, C14–C15) | Turing 64 KiB SMEM 紧缩（修复 `+640 B` 溢出，解锁 `Q4_K/Q5_K` `NJ=8 / 512 th` Prefill）、Decode 胶水核融合与 `float4` 向量化。 | 16K Prefill **`2,543.9 tok/s`**；`cf128` 纯软件 **`301.0`** / `+MTP` **`342.8 tok/s`**；`19.19–19.21 GiB`。 |
| **`v0.3`** (`shale-v0.3-release`, `76f086807`) | Tile-Local SoA + `S=8` 持久化 MoE 巨核（`Arch 1+2`）；`sm_75` INT8-TC Flash-Decode 与 FP16-TC FlashAttention（`Arch 4/4B`）；1-Step MTP CUDA Graph（`Arch 3`）；`0 B` 填充 Dense/`Q8_0` 双平面 SoA + 全词表 GPU `T>0` 采样（`Arch 5`）。 | 16K Prefill **`2,891.8 tok/s`**；`cf128` **`403.3 tok/s`**（`+MTP`）；D2H 直降 **`-99.69%`**；`18.40 GiB`。 |
| **`v0.3.1`–`v0.3.5`** (`v0.3.5`, `db36253f1`) | **UVA 512K 混合热冷环 QSA**、**5×5 通用持久化 `IQ2/IQ3` MoE（`39/40` 层）**、**`99.61%` Verify-Tail CUDA Graph**、**100% 无损 GPU Leviathan 投机拒绝采样**、**`Q6_K IMMA.8816` 全 `M=3..8`**、**Turing `MATCH.ANY` QSA Indexer（`2.09×`）** 与 **`131,072` 双语草稿词表**。 | 16K Prefill **`2,819.5 tok/s`**；实机 3D 鹈鹕 **`240.1 tok/s`**；`code16k` **`466.9 tok/s`**；`128K` 热环 + `512K` UVA 仅 **`18.85 GiB`**。 |
| **`v0.4`** (`shale-v0.4-m15-hotfix-release`, `M1–M15`) | **全链路 Turing FP16 Tensor Core 预填充重构（`0 B` 额外常驻显存）**：QSA Union SMEM 位图（`M1`）、零溢出 `i8m_k128` + 原生 `IQ1_M (T=29)`（`M2/M12`）、2-CTA 单平面 FP16TC GDN（`M3/M13`）、满速 FP16TC Dense K-Quant/`Q8_0`/BF16（`M7/M10`）、FP16TC QSA 索引器（`M9`, `4.65×`）、MoE 128-bit FP16 写回 + Dual-KV `Bc=16`（`M14`）、GDN `qkv_`/B.wo 直出 FP16 + 半尺寸 FP16 Embed H2D（`M15`）。 | 16K 冷预填充 **`2,808 → 稳态 5,571.7 / 峰值 5,941.6 tok/s`**（**`2.00×–2.11×`**），`M=1` 解码 `0.0%` 回归，`0 B` 额外显存。 |
| **`v0.5`** (`v0.5.0`, `D1–D6-D` + `81a234f42`) | **六阶段图灵解码与全 GPU 滑窗惩罚攻坚**：Dense SoA & BF16 Router Split-K（`D1`）、融合 GR Down TC 与 SharedExp SwiGLU+Q8_1（`D2`）、**零快照 GDN 乒乓状态 Bank**（`D3`）、单图切 Bank + Layer-0 PLE 重叠 + Spin Sync（`D4`）、SMEM 位图去重 `route_and_group_lpt`（`D5`）、融合 K+V UVA 写入 + 68-SM `fdec` Split-KV（`D6-B`）、**全 GPU 零溢出滑窗惩罚核 + Tail Graph Mode 4（`D6-D`）**。 | 4K `T=0.7` 代码 **`534.1 tok/s`**；16K 代码 **`505.8–511.1 tok/s`**；开惩罚中文 **`250.64 tok/s`（`+18.1%`）**；40 轮 3D 鹈鹕均值 **`245.93 tok/s`**（峰 **`315.3`**）。 |
| **`v0.6`** (`v0.6.0`, `STRATA_*_V06`) | **512K 跨界长上下文与解码气泡全面攻坚**：2-Pass `float4`+`MATCH.ANY` QSA Top-K 与 L2 多 T FP16 TC QSA Score（`STRATA_PF_LONGCTX_V06`）、SM 感知持久化 MoE CTA 调度（`STRATA_MOE_CTA_V06`）、**2KB 合并突发 UVA 冷 KV 预填充暂存池（`STRATA_PF_512K_V06`，510K 预填充 `+34.5%`）**、**零额外显存每层 GPU 跨步冷块缓存 + 15-bit QSA Top-K（`STRATA_DEC_512K_V06`）**、**`80,512` 波次对齐双语草稿词表 + `O(1)`/Top-64 `spec_finalize`（`A-1`，草稿头降耗 `-34.6%`、省 `84 MiB` 显存）**、消除图重捕与内存轮询气泡（`A-2a`）、低寄存器 Split-K 与 `uint4` 4 行 BF16 GEMV（`A-3a`）、`Engine::load_state()` 同步状态修复、`gpu_sample` `top_k=0` 兜底及 **`server.py` `min_max_tokens` 防客户端小上限截断**。 | 16K PF 峰值 **`5,954.6 tok/s`**；中文长写 **`266.1`（峰 `288.6`）**；16K 代码 **`549.5`（峰 `583.8`）**；510K PF **`3,987.8`** / 解码 **`188.0 tok/s`**；`B=8` 聚合 **`413.4 tok/s`（`3.29×`）**；`256K` 显存热环 + `512K` UVA。 |

### 为什么升级到 `80,512` 双语平衡草稿词表（`v0.6 A-1`）？
在 `Qwen4-35B-A3B` 的 248,320 词表中，`[0..95k)` 为英文/代码/单字节，核心中文多字词集中在 `[95k..152k)`。`v0.3.5` 用 131K 双语词表根治了中文 `-26.4 tok/s` 暗坑；`v0.6` 进一步推出 `--mode bilingual-balanced --wave-align 2176`（对齐 68 SM × 32 行 Turing 波次），在完整保留字节、控制符、UTF-8 半字节、Markdown/数学符号及高频中英代码词的前提下，将草稿头压缩至 **`80,512` 行**（`qwen4-draft-80512-bilingual.bin`），**再省 `84 MiB` 显存**，同时把草稿头延迟砍掉 **`-34.6%`**（`191.0 → 124.9 µs/step`），接受率无损。

---

## 质量铁证与全核零溢出审计（100% PASS）

| 审计维度 | 测试口径与覆盖范围 | 实测铁证 | 判定 |
| :--- | :--- | :--- | :---: |
| **SASS 全核零溢出审计** | 对全部 `v0.1`–`v0.6` Shale CUDA 核（含 512K 冷块缓存、`spec_finalize`、`gemv_bf16_v06` 等）执行 `cuobjdump -res-usage / -sass` | 全核严格满足 **`STACK == 0 && LOCAL == 0 && LDL == 0 && STL == 0`**（`0` 违规） | **PASS** |
| **`v0.6` 对拍官方上游 `8K+256` KLD** | 满开 `v0.6` 对拍未修改官方上游 `engine-poly/strata-poly`（8,192 prompt + 256 步） | `PPL 1.85182 → 1.85288`（**`ΔPPL = +0.0571%`**），**`Top-1 = 248 / 256 (96.88%)`**，`meanKLD = 8.265e-03` | **PASS** |
| **`v0.6` `63K` 真实长对话 KLD** | 63K 真实多轮 Agent 会话（`session-db2ee014`，含 6 轮带图短增量）对拍官方上游 | **`Top-1 = 64 / 64 (100.00%)`**，**`meanKLD = 7.421e-04`**，`PPL 1.20944 → 1.20291`（`-0.54%`），6 轮带图重放 **`0-ULP` 完全一致** | **PASS** |
| **`352K` 跨 256K 边界三针 NIAH** | `351,661` tokens，三枚密钥分别埋于冷内存（~17K、~168K）与热显存（~334K）并做金额求和 | **`3 / 3`（100%）全召回**，总和 **`18,367,100` 元**完全算对，解码 **`220.6 tok/s`**，`0` 复读 | **PASS** |
| **防截断与短探测边界测试** | `server.py` 配置 `min_max_tokens=32768`：分别传 `max_tokens=4096`（单文件 HTML5）与 `64`（短探测） | `4096 → 32768` 自动抬升，完整生成 **`9,335–9,783` tok**（`270–315 tok/s`，`finish=stop`）；`64` 保持原上限不被误抬 | **PASS** |
| **`B=8` 并发数学准确性** | `--batch 8 --max-context 8192`，`T=0.3` 并发数学题压测 | 聚合 **`413.43 tok/s`（`3.29×`）**，数学 **`8 / 8`（100%）全对**，峰值显存 `18,010 MiB` | **PASS** |

---

## 快速编译、生成 80K 双语草稿词表与运行（`sm_75` Turing）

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

### 2. 生成 `80,512` 波次对齐双语草稿词表（`qwen4-draft-80512-bilingual.bin`）
```bash
python3 tools/build_draft_vocab.py \
  --k 80512 \
  --mode bilingual-balanced \
  --wave-align 2176 \
  --tokenizer /path/to/qwen4/tokenizer \
  --out /path/to/qwen4-draft-80512-bilingual.bin
```
> 如需加入自定义语料，可附加 `--corpus /path/to/docs /path/to/code`；也可省略 `--draft-vocab-file`，直接使用 `--draft-vocab 151552` 零文件覆盖完整 `[0..151,552)` 中英前缀。

### 3. 运行（单卡魔改 RTX 2080 Ti 22GB `v0.6` 预设）
```bash
export SHALE_BIN=./build-shale-sm75/strata-poly
export MODEL_PATH=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf
export DRAFT_VOCAB=/path/to/qwen4-draft-80512-bilingual.bin
export MTP_SIDECAR=/path/to/qwen4-mtp-1207.gguf   # 可选

./presets/rtx2080ti-22gb-mod.sh --prompt "用 CUDA 写一个 warp 级归约内核。" --max-new 256
```
> 若使用 OpenAI/Anthropic 服务端模式（`python -m serve.server --engine strata --config presets/rtx2080ti-22gb-mod.json`），预设已默认配置 `"answer_room": false` 与 `"min_max_tokens": 32768`，避免前端默认 4K/8K `max_tokens` 把长思考或完整代码静默截断。

更多显存档位预设（**22GB 魔改 2080 Ti `v0.6` 实测配置**［`--kv-resident 262144 --max-context 524288`］、**16GB Tesla T4** 与 **11GB 2080 Ti** 显存预算参考预设）及全部 `v0.1`–`v0.6` 可独立开关的环境变量矩阵详见 [`presets/README.md`](./presets/README.md)。

---

## 致谢与协议

- 本项目基于 **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)** 与 **[Strata](https://github.com/Niko1221/Strata)** 打造，量化基础来自 GGML。
- 采用 MIT 开源协议，详见根目录 [`LICENSE`](./LICENSE)。
