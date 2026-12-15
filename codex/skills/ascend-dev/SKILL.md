---
name: ascend-dev
description: 华为昇腾（Ascend NPU）开发、适配、迁移、量化、算子开发与性能优化的统一入口路由 Skill。当任务涉及昇腾 NPU、torch_npu、CANN、vLLM-Ascend、msmodelslim、TorchAir、aclgraph/GE 图模式、msprof、AscendC、CATLASS、Triton-Ascend、CUDA 迁移到昇腾或 NPU 显存/精度/性能诊断时触发，按场景从 `~/workspace/github/skill-packages/ascend` 按需读取对应的专项子 Skill 执行。不用于纯 NVIDIA CUDA/GPU 或非昇腾平台的开发与调优。
---

# 昇腾（Ascend NPU）开发统一入口

本 Skill 作为懒加载路由器，将昇腾相关专项 Skill 统一收纳在外部仓库 `~/workspace/github/skill-packages`（远端：`https://github.com/xpmemeda/skill-packages`），避免在全局加载过多子 Skill。

## Skill 包位置

- 默认路径：`~/workspace/github/skill-packages/ascend`
- 若该目录不存在，先向用户确认或从 `git@github.com:xpmemeda/skill-packages.git` 克隆到 `~/workspace/github/skill-packages`。

## 使用流程

1. **按场景匹配子 Skill**：先根据下方路由表确定 1–2 个最匹配的子 Skill（若用户直接点名某个子 Skill，或仓库后续新增了未收录目录，可用 `ls ~/workspace/github/skill-packages/ascend` 核对）。
2. **读取子 Skill 正文**：直接读取 `~/workspace/github/skill-packages/ascend/<skill-dir>/SKILL.md`，严格按其中的步骤、模板与验收标准执行。
3. **解析配套文件**：子 Skill 中提到的 `references/`、`reference/`、`scripts/`、`evidence/` 或同级 `.md`/`.json` 文件，统一以 `~/workspace/github/skill-packages/ascend/<skill-dir>/` 为基准路径定位。
4. **解析跨 Skill 引用**：部分子 Skill（如 `model-infer-optimize`、`ascend-optimization`、`triton-operator-dev`）会在正文中引用其他 `/xxx` 或 `<skill-name>`。因为这些子 Skill 未在全局注册，**直接按 `~/workspace/github/skill-packages/ascend/<skill-name>/SKILL.md` 读取**；若包内不存在该子 Skill，不要反复查找或报错，直接告知用户缺失项并按上下文继续。

---

## 子 Skill 路由索引（共 25 个）

### 1. vLLM-Ascend 模型适配、部署验证、量化与调优

| 目录名 | 适用场景与选型说明 |
| --- | --- |
| `adapt-agent` | 将新的 HF 或本地模型架构适配到 vLLM-Ascend（10 步适配流程、兼容性门控、加载排障） |
| `verify-agent` | 在 Atlas 800 A2/A3 上自动化验证 vLLM-Ascend 模型部署与服务可用性 |
| `quantify-agent` | vLLM-Ascend 推理工具链入口：vLLM 安装/运行、msmodelslim 量化、ais_bench 评测、NPU 常见报错排查 |
| `optimizer-agent` | 交互式 vLLM-Ascend 性能优化助手：收集部署配置、出方案并经确认后执行调优与验证（偏端到端执行） |
| `vllm-ascend-performance-optimization` | vLLM-Ascend 性能调优顾问：分析启动脚本并基于案例给出吞吐/TPOT 优化建议（偏配置分析与建议） |
| `w8a8-llm-quant-npu` | W8A8（compressed-tensors INT8）量化 LLM 落地：HF 权重获取、CPU 离线反量化、CPU/NPU 精度对照与基准测试 |

### 2. PyTorch 昇腾通用迁移、优化、显存、融合与 Profiling

| 目录名 | 适用场景与选型说明 |
| --- | --- |
| `ascend-cuda-porting` | 将 PyTorch CUDA 训练/推理代码迁移到昇腾 NPU（`torch.cuda` API 映射、算子降级、分布式迁移、精度对齐） |
| `ascend-profiling` | NPU 性能分析指南（L0/L1/L2 profiling 采集、`cluster.db`/CSV/Chrome trace 解析、auto-tuning 闭环） |
| `ascend-npu-memory-tuning` | 训练与推理显存诊断与优化（OOM 恢复、显存碎片、分配策略、KV Cache 溢出、显存估算） |
| `ascend-operator-fusion` | 昇腾算子融合方法论与 CANN 图融合（ACL Graph / atc 融合规则、`fusion_switch.cfg`、`msprof` 融合收益剖析） |
| `ascend-optimization` | **通用 PyTorch 仓库**的昇腾推理优化（亲和算子替换、TaskQueue/流并行、CPU 绑核、内存分配器、baseline/perf 对比） |
| `ascend-affinity-operator` | **含 `model_files/` 与 `accuracy_run*.py` 规范目录**的 PyTorch 推理亲和算子替换专项流程（通用仓库优先用 `ascend-optimization`） |
| `ascend-history-to-skill` | 从本机 Codex/Claude/OpenCode/Cursor 历史记录中检索过往昇腾适配优化过程，沉淀为模型专属 Skill |

### 3. PyTorch 昇腾大模型推理专项优化（`model-infer-*` 体系）

| 目录名 | 适用场景与选型说明 |
| --- | --- |
| `model-infer-optimize` | PyTorch NPU 大模型推理**端到端**多阶段优化编排（调度分析/实施/验证子流程；单点优化直接用下方专项 Skill） |
| `model-infer-fusion` | 识别 MoE/Attention/FFN/Norm 计算模式并替换为 `torch_npu` 融合算子 |
| `model-infer-graph-mode` | `torch.compile` 图模式适配（`npugraph_ex` / GE / aclgraph、修复 Graph Break） |
| `model-infer-multi-stream` | 多流整网优化、双流 stream overlap、控核（`limit_core_num`）与 TorchAir 多流改造 |
| `model-infer-prefetch` | MatMul/QBMM/GMM memory-bound 热点添加 `torch_npu.npu_prefetch` 权重预取 |
| `model-infer-superkernel` | Atlas A3 + `ge_graph` 模式下启用 SuperKernel 二进制融合以优化 Decode 阶段调度开销 |
| `model-infer-precision-debug` | 推理优化后的精度诊断（KVCache/FlashAttention、Prefill/Decode 不一致、NaN/Inf、量化精度异常） |

### 4. 昇腾底层算子开发与性能调优（AscendC / CATLASS / Triton）

| 目录名 | 适用场景与选型说明 |
| --- | --- |
| `ascendc-operator-design` | AscendC 算子架构设计、接口定义、核间/核内两级 Tiling 策略与内存规划 |
| `ascendc-operator-performance-optim` | AscendC kernel 性能排查与调优（Tiling、流水线、数据搬运、内存访问优化） |
| `catlass-operator-performance-optim` | CATLASS 矩阵计算算子性能调优（Tiling 迭代、profiler 基线与对比报告） |
| `triton-operator-dev` | 昇腾 Triton 算子从零到一全流程开发编排（环境→设计→实现→检视→精度→性能） |
| `triton-operator-performance-optim` | 昇腾亲和 Triton 算子性能优化（解决 UB 溢出、提升 Cube 利用率、Tiling 策略） |

---

## 选型快速指引

- **不确定从哪下手做 NPU 推理优化**：先读 `ascend-profiling` 定位热点；通用 PyTorch 仓库读 `ascend-optimization`，需要系统性分阶段改造大模型推理读 `model-infer-optimize`。
- **vLLM-Ascend 场景**：新模型适配用 `adapt-agent`，部署验证用 `verify-agent`，调参提速用 `optimizer-agent`（需动手改）或 `vllm-ascend-performance-optimization`（仅评估建议），量化/报错排查用 `quantify-agent`。
- **CUDA 代码迁移**：先读 `ascend-cuda-porting`，遇 OOM 接 `ascend-npu-memory-tuning`，遇精度异常接 `model-infer-precision-debug`。
