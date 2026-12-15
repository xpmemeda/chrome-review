---
name: llm-roofline-throughput
description: 基于业界标准 Roofline 模型（显存带宽、Tensor Core 算力、NVLink/PCIe 跨卡通信）估算大模型推理服务的 Decode 理论吞吐（tok/s）、Prefill 理论吞吐（tok/s）、PD 混部 QPS 上限与 MBU/MFU 达成率。适用于 Dense/MoE、FA+SWA、YOCO KV 共享、MTP 投机解码及 TP/EP 多卡部署的性能天花板评估与瓶颈定位；不用于纯静态参数量或显存容量文档排版（与 model-architecture-sizing 互补）。
---

# 大模型 Prefill / Decode 理论吞吐 Roofline 建模

## 概述

采用业界通用的 **Roofline 性能建模（显存带宽墙 + 算力墙 + 跨卡通信墙）** 与 **MBU（Model Bandwidth Utilization）** 方法，基于模型真实配置、modeling 源码和硬件拓扑，定量估算推理服务的理论极限吞吐，并与实测对比定位瓶颈（算力受限、HBM 带宽受限、KV 读流量受限或 PCIe/NVLink 通信受限）。

## 工作流程

### 1. 核实三类输入（禁止凭印象拍参数）

1. **模型架构与并行切分（优先读 `config.json` 与 modeling 源码）**：
   - 层数、隐层维度 `H`、`head_dim`、Q/KV head 数、MoE 专家总数 `E` / `top_k` / 专家维度 `I`、词表大小。
   - 并行方式：`TP` / `EP` / `DP`，以及每个 rank 实际加载的权重字节数（可直接对照启动日志 `Model loading took X GiB`）。
   - 量化位宽与额外元数据：
     - `BF16` = `2 B/param`；`FP8` / `INT8` ≈ `1 B/param`；
     - `INT4` 分组量化（如 group64 + BF16 scale/zero）= `0.5 + 4/64 = 0.5625 B/param`（不可漏算 scale/zero）。
   - 特殊推理路径（**必须查源码确认**）：
     - **YOCO / KV 共享**：物理存储层数少于逻辑层数，但 Decode 长上下文前向时，共享层仍需从 HBM 重读锚点层的 K/V。
     - **KV-only Prefill / Last-token Suffix**：非尾 chunk 是否在 `share_start` 短路跳过后续层；按 chunk 权重计算有效计算层数 $L_{\text{eff}}$。
     - **MTP / 投机解码**：draft 步数 $K$（每步校验 $K+1$ 个 token）、额外 MTP 层权重与 KV、实际自然接受长度 $\text{AL}$。
     - **SWA（滑动窗口注意力）**：窗口大小 `W_swa`，与 Full Attention 分开计账。

2. **硬件规格与拓扑核验（有实机时优先命令核实）**：
   ```bash
   nvidia-smi --query-gpu=name,clocks.max.sm,power.limit,pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.current --format=csv
   nvidia-smi topo -m
   python3 -c 'import torch; p = torch.cuda.get_device_properties(0); print(p.name, f"cc={p.major}.{p.minor}", f"SMs={p.multi_processor_count}")'
   ```
   - 显存带宽 `BW_HBM`（按芯片手册十进制 `TB/s` 或 `GB/s`，计算时与二进制 `GiB` 精确换算：`1 GiB = 1.073741824 GB`）。
   - 单卡 Tensor Core 峰值算力（按持续功耗墙下频率估算 BF16 / FP8 / INT8 `TFLOPS`）。
   - 准确解读 `nvidia-smi topo -m` 互联标签：
     - `NV#`：NVLink 直连（数百 GB/s，通常不是瓶颈）；
     - `PIX`：同 PCIe Switch；
     - `NODE`：**单机同 NUMA 内跨 PCIe Host Bridge / Switch**（并非跨机器，但多卡共享上行链路进 CPU Root Complex，存在争抢）；
     - `SYS`：跨 NUMA / 跨 CPU 槽（走 UPI/QPI）。

3. **业务请求形态**：
   - 上下文总长度 `ctx`、前缀缓存命中率 `h`、未命中长度 `L_uncached = ctx * (1 - h)`、Prefill `chunk_size`、平均输出长度 `L_out`、并发数 `B`。

---

### 2. Decode 理论吞吐（Memory-Bound Roofline）

Decode 阶段算术强度极低，完全受限于单卡显存带宽 `BW_HBM`。按**单卡每个 Decode Step 的总访存字节数**建模：

#### 2.1 单卡权重读取量 $W_{\text{rank}}(B)$

- **稠密权重**：每步必读 Attention QKV/O、Router、LM Head 分片等（可用 `总加载显存 - MoE 总权重 - MTP 权重` 交叉校验）。
- **MoE 权重**（均匀路由期望近似）：
  - 每步送入 MoE 的 token 数为 $T = B \cdot (K + 1)$（无 MTP 时 $K=0$，MTP K1 时 $K=1$）；
  - 单个专家在当前 step 被至少 1 个 token 命中的期望概率：
    $$p_{\text{hit}} = 1 - \left(1 - \frac{\text{top\_k}}{E}\right)^{B \cdot (K + 1)}$$
  - 单卡 MoE 读取量：$W_{\text{moe,rank}} = L \cdot \frac{E}{\text{EP}} \cdot (3 \cdot H \cdot I \cdot b_{\text{moe}}) \cdot p_{\text{hit}}$。
- **MTP 额外权重**：开启 MTP 时加上每卡 MTP 权重 $W_{\text{mtp,rank}}$。

#### 2.2 单卡 KV Cache 读取量 $\text{KV}_{\text{rank}}(B, \text{ctx})$

> **关键防坑**：必须从 modeling 源码确认**每层前向实际读取的 KV head 数**，切勿直接拿锚点层的物理存储 head 数乘以所有共享层（例如 TP8 下 compact anchor 可能在锚点层存 2 个 head，但每层前向只读 1 个 head）。

- **Full Attention KV 读取 / token / rank**：
  $$\text{kv\_full\_read\_per\_tok} = \sum_{l \in \text{Full}} h_{\text{kv,read}}^{(l)} \cdot \text{head\_dim} \cdot 2 \cdot b_{\text{kv}}$$
  其中 `2` 代表 K 与 V，$b_{\text{kv}}$ 为单元素字节数（FP8 = 1 B，BF16/FP16 = 2 B）。
- **SWA KV 读取 / seq / rank**：
  $$\text{kv\_swa\_read\_per\_seq} = \sum_{l \in \text{SWA}} h_{\text{swa,read}}^{(l)} \cdot \text{head\_dim} \cdot 2 \cdot b_{\text{kv}} \cdot W_{\text{swa}}$$
- **总 KV 读取量**：
  $$\text{KV}_{\text{rank}}(B, \text{ctx}) = B \cdot \left(\text{ctx} \cdot \text{kv\_full\_read\_per\_tok} + \text{kv\_swa\_read\_per\_seq}\right) \cdot \left(1 + \frac{L_{\text{mtp,kv}}}{L}\right)$$
  （投机解码 / MTP 的 $K+1$ 个校验 token 共享同一份 KV 读取量，仅增加极少量 draft 层 KV）。

#### 2.3 Decode 理论吞吐与 MBU

$$T_{\text{ideal}} = \frac{W_{\text{rank}}(B) + \text{KV}_{\text{rank}}(B, \text{ctx})}{\text{BW}_{\text{HBM}}}, \qquad \text{TPS}_{\text{ideal}}(B) = \frac{B \cdot \text{AL}}{T_{\text{ideal}}}$$

- **渐近极限（$B \to \infty$，仅剩 KV 墙）**：$\text{TPS}_{\infty} = \frac{\text{AL} \cdot \text{BW}_{\text{HBM}}}{\text{KV\_read\_per\_seq}}$。
- **MBU（Model Bandwidth Utilization）**：$\text{MBU} = \frac{\text{TPS}_{\text{实测}}}{\text{TPS}_{\text{ideal}}}$。
  - 工程优秀水平通常在 **70%–85% MBU**；
  - 剩余 ~15%–25% 来自跨卡 AllReduce（尤其无 NVLink 的 PCIe 机器）、实际 HBM 有效利用率与核函数/采样开销；
  - 若存在大比例跨请求共享前缀，L2 Cache 复用会使实测表观 MBU 略高于公式值（最高可接近 ~90%）。

---

### 3. Prefill 理论吞吐（三墙 Roofline：算力 + 显存 + 通信）

以单次 `chunk_size`（如 `4,096` tokens）为单位，分别算清三项下界。先按实际执行路径求**有效计算层数 $L_{\text{eff}}$**（存在 `KV-only prefill` 时按各 chunk 实际层数加权）。

#### 3.1 纯算力下界 $T_{\text{comp}}$（每卡 = 全局 FLOPs / 卡数）

对单 token、单层（全局 8 卡总计）：
- **MoE**：$2 \times 3 \cdot H \cdot I \cdot \text{top\_k}$
- **Attention 线性投影（QKV + O）**：$2 \cdot H \cdot \big((h_q^{\text{full}} + h_q^{\text{swa}}) \cdot 2 + 2(h_{\text{kv}}^{\text{full}} + h_{\text{kv}}^{\text{swa}})\big) \cdot \text{head\_dim}$
- **Causal Full Attention（$QK^T + PV$）**：
  - 当总长 `ctx`、前缀命中率 `h` 时，未命中后缀区间 $[h\cdot\text{ctx},\,\text{ctx}]$ 的**平均 attended KV 长度**为：
    $$\bar{L}_{\text{kv}} = \frac{h \cdot \text{ctx} + \text{ctx}}{2}$$
  - 每 token 每层 FLOPs：$4 \cdot h_q^{\text{full}} \cdot \text{head\_dim} \cdot \bar{L}_{\text{kv}}$
- **SWA Attention（$QK^T + PV$）**：$4 \cdot h_q^{\text{swa}} \cdot \text{head\_dim} \cdot W_{\text{swa}}$

按各算子实际计算精度（BF16 / FP8 / INT8）除以单卡对应 Tensor Core 峰值，汇总得 $T_{\text{comp}}$。

#### 3.2 显存带宽下界 $T_{\text{mem}}$ 与 MoE 算术强度校验

- 每专家分配到的 token 数：$M = \frac{\text{chunk\_size} \cdot \text{top\_k}}{E}$。
- MoE 算术强度：$\text{AI}_{\text{moe}} = \frac{M \cdot 6 \cdot H \cdot I}{3 \cdot H \cdot I \cdot b_{\text{moe}}} = \frac{2 M}{b_{\text{moe}}}$（FLOPs/Byte）。
- 与硬件拐点 $\text{Ridge} = \frac{\text{TFLOPS}_{\text{gpu}}}{\text{BW}_{\text{HBM}}}$ 对比：若 $\text{AI}_{\text{moe}} < \text{Ridge}$，则 MoE 仍偏访存受限，单 chunk 耗时受 $T_{\text{mem,moe}} = \frac{W_{\text{moe,chunk}}}{\text{BW}_{\text{HBM}}}$ 制约；单层取 $\max(T_{\text{comp}}, T_{\text{mem}})$。

#### 3.3 跨卡 AllReduce 通信下界 $T_{\text{comm}}$

- 每 chunk AllReduce 次数（Attention O + MoE Combine）：$N_{\text{AR}} = 2 \cdot L_{\text{eff}}$。
- 单次负载：$\text{Payload} = \text{chunk\_size} \cdot H \cdot b_{\text{reduce}}$（FP16 归约 `b_reduce = 2 B`）。
- Ring AllReduce 单卡总线流量：$\text{BusBytes}_{\text{AR}} = 2 \cdot \frac{N_{\text{gpu}} - 1}{N_{\text{gpu}}} \cdot \text{Payload}$。
- 总通信耗时：$T_{\text{comm}} = \frac{N_{\text{AR}} \cdot \text{BusBytes}_{\text{AR}}}{\text{BW}_{\text{bus}}}$。
  - **NVLink 机型**：$\text{BW}_{\text{bus}}$ 数百 GB/s，$T_{\text{comm}}$ 通常很小；
  - **无 NVLink PCIe 机型**：必须给出两档带宽——单链理论极限（Gen4 ~25 GB/s，Gen5 ~55 GB/s）与双 Switch `NODE` 实测有效带宽（Gen5 通常 ~30–40 GB/s，Gen4 ~18–22 GB/s）。

#### 3.4 Prefill 分档输出（避免误导）

报告 Prefill 理论性能时，**必须同时给出三档并标明含义**：
1. **纯 GPU 算力+访存上限（零通信）**：$\text{chunk} / T_{\text{gpu,100\%}}$（用于对照，无 NVLink 机型不可达）；
2. **纸面绝对上限（100% TC/HBM + 100% 标称链路带宽，不重叠）**：$\text{chunk} / (T_{\text{gpu,100\%}} + T_{\text{comm,ideal}})$；
3. **现实工程上限（35%–55% GPU 利用率 + 实测有效互联带宽）**：$\text{chunk} / (T_{\text{gpu,prac}} + T_{\text{comm,prac}})$；若做计算/通信异步重叠，另注明 $\max(T_{\text{gpu}}, T_{\text{comm}})$ 的进阶上限。

---

### 4. PD 混部 QPS 理论上限与反演校验

单节点同时承担 Prefill 和 Decode 时（Chunked Prefill 时间片互斥）：

$$\text{QPS}_{\text{PD}} \approx \frac{1}{\frac{L_{\text{uncached}}}{P_{\max}} + \frac{L_{\text{out}}}{D_{\max}(B)}}$$

- 由此可直接算出 Prefill 与 Decode 各自占用的 GPU 时间比例，明确优化 Prefill 还是优化 Decode/KV 收益更大。
- 有实测日志（如 vLLM `Engine 000` 每 10 秒的 `prompt_tps, gen_tps`）时，用线性回归 $\frac{\text{prompt\_tps}}{P_{\max}} + \frac{\text{gen\_tps}}{D_{\max}(B)} = 1$ 反解真实 $P_{\max}$ 和 $D_{\max}(B)$，与 Roofline 理论值做闭环核验。

---

### 5. 强制核查护栏（Sanity Checks）

1. **绝不允许实测大幅超过 100% 理论上限**：若某项实测 TPS > 100% 理想上限（且超过共享前缀 L2 复用能解释的 ~10% 范围），必须停下来回查 `kv_layout`、有效层数 $L_{\text{eff}}$、量化字节数或 TP/EP 切分口径，确认无误后再输出结论。
2. **明确列出近似假设与误差来源**：均匀 MoE 路由期望、忽略共享前缀 L2 Cache 复用、YOCO 共享层重读 HBM、是否计入尾块碎片与框架调度。
3. **输出风格**：先给一页核心结论，再用对齐的 Markdown 表格列出中间访存/算力/通信项、理论值、实测值（若有）与达成率，并给出可落地的瓶颈排序和优化收益估算。
