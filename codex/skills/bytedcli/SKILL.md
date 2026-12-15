---
name: bytedcli
description: 字节内部研发平台与日志检索（`bytedcli` / `bytedance-log`）统一入口路由 Skill。涉及字节内部研发平台、CIS 主数据、Codebase、Bytediff、Bits/SCM/Devflow、Meego、TCE/TCC、ByteCloud/Volcano、Merlin/MaaS/Primus/Forge、TOS/ByteHouse/Hive/Dorado/Aeolus、Slardar/APM/Argus、Log/Footprint/Viewlog/TCE 日志检索（按 PSM/LogID/instance/pod 查日志或下载独立 Footprint/mljob-log-proxy 日志）、Lark Oncall、Guardian/星环等任务时触发。按场景从 `~/workspace/github/skill-packages/bytedcli` 按需读取对应的主文档与 234 个平台子域指南。
---

# `bytedcli` 统一入口

本 Skill 作为懒加载路由器，将完整的 `bytedcli`（含 234 个平台子域 `references/subskills/`）与 `bytedance-log` 文档收纳在外部私有仓库 `~/workspace/github/skill-packages/bytedcli`（远端：`https://github.com/xpmemeda/skill-packages`），避免在主仓库中保存大体积参考文档。

## Skill 包位置

- 主入口与全平台指南：`~/workspace/github/skill-packages/bytedcli/bytedcli/`
  - 总览与命令域路由：`~/workspace/github/skill-packages/bytedcli/bytedcli/SKILL.md`
  - 全量命令面路由表：`~/workspace/github/skill-packages/bytedcli/bytedcli/references/command-surface.md`
  - 234 个子域文档路径索引：`~/workspace/github/skill-packages/bytedcli/bytedcli/references/subskills-index.md`
  - 子域详细指南：`~/workspace/github/skill-packages/bytedcli/bytedcli/references/subskills/<domain>/GUIDE.md`
  - 调用与排障：`references/invocation.md`、`references/troubleshooting.md`
- 日志专项 Skill（`bytedance-log`）：`~/workspace/github/skill-packages/bytedcli/bytedance-log/SKILL.md`（配套文档在同级 `references/`）

若 `~/workspace/github/skill-packages/bytedcli` 不存在，可从 `git@github.com:xpmemeda/skill-packages.git` 克隆到 `~/workspace/github/skill-packages`，或执行 `bytedcli self skill install -s bytedcli bytedance-log -a universal` 重新生成。

## 使用流程

1. **日志 / Footprint / Pod 日志任务**：优先读取 `~/workspace/github/skill-packages/bytedcli/bytedance-log/SKILL.md`（若涉及 Primus executor/redirect_log/含 Primus 上下文的 mljob URL，改读 `~/workspace/github/skill-packages/bytedcli/bytedcli/references/subskills/bytedance-primus/GUIDE.md`）。
2. **其他字节内部研发平台任务**：
   - 先用关键字检索 `~/workspace/github/skill-packages/bytedcli/bytedcli/references/subskills-index.md` 或 `command-surface.md` 定位目标子域；
   - 再直接读取对应子域的 `GUIDE.md`（以及 `bytedcli/SKILL.md` 了解通用规则）；
   - 需要了解具体命令参数时可直接运行 `bytedcli <domain> --help`，需要机器可读输出时在 `<domain>` 前加 `--json`。
3. **默认调用方式**：优先直接调用全局安装的 `bytedcli`（不要在日常或自动化里写 `npx -y @bytedance-dev/bytedcli@latest`，仅在无法全局安装的受限环境作为 fallback）。
4. **解析配套引用**：文档中提到的相对路径 `references/...` 均以 `~/workspace/github/skill-packages/bytedcli/bytedcli/`（或 `bytedance-log/`）为基准路径读取。
