---
name: lark-cli
description: 飞书（Lark / Feishu）与 `lark-cli` 全能力统一入口路由 Skill。当任务涉及飞书云文档（docx/wiki/markdown/whiteboard）、电子表格（sheets）、多维表格（Base/bitable）、幻灯片（slides）、云空间（drive）、即时通讯（IM 群聊/消息/卡片）、邮箱（mail）、日历与会议室（calendar）、视频会议与妙记（meeting/minutes/vc）、任务（task）、审批（approval）、OKR、通讯录（contact）、考勤打卡（attendance）、实时事件订阅（event）、妙搭应用（Spark/Miaoda）、飞书认证授权（lark-cli auth）或原生 OpenAPI 探索，或用户给出飞书 / `doubao.com` 的 `/docx/`、`/wiki/`、`/sheets/`、`/base/`、`/slides/`、`/page/` 等链接时触发。按场景从 `~/workspace/github/skill-packages/lark` 按需读取对应的专项子 Skill 执行。
---

# 飞书（Lark / `lark-cli`）统一入口

本 Skill 作为懒加载路由器，将 28 个 `lark-*` 专项 Skill 统一收纳在 `~/workspace/github/skill-packages/lark`（远端：`https://github.com/xpmemeda/skill-packages`），避免在全局加载过多子 Skill。

## Skill 包位置

- 默认路径：`~/workspace/github/skill-packages/lark`
- 若该目录不存在，先向用户确认或从 `git@github.com:xpmemeda/skill-packages.git` 克隆到 `~/workspace/github/skill-packages`。

## 使用流程

1. **按场景或 URL 路径匹配子 Skill**：根据下方路由表确定 1–2 个最匹配的子 Skill（若用户给出链接，**按路径模式和 token 路由，不要因为域名是 `doubao.com` 等而回退到 WebFetch**）。
2. **读取子 Skill 正文**：直接读取 `~/workspace/github/skill-packages/lark/<skill-dir>/SKILL.md`，严格按其中的命令、参数与约束执行。
3. **解析配套文件**：子 Skill 中引用的 `references/`、`scripts/`、`scenes/`、`assets/`、`routes/`、`elements/`、`creative-design/` 等文件，均以 `~/workspace/github/skill-packages/lark/<skill-dir>/` 为基准路径读取。
4. **解析跨 Skill 跳转**：当某个子 Skill 提示"转 `lark-drive`"、"认证走 `lark-shared`"、"统一交由 `lark-meeting` 处理"等时，直接读取 `~/workspace/github/skill-packages/lark/<target-skill>/SKILL.md`，不依赖全局注册。

## URL / Token 快速路由规则

| 链接路径 / 特征 | 目标子 Skill |
| --- | --- |
| `/docx/`、文档内正文/图片/思维笔记 | `lark-doc` |
| `/wiki/`（正文读写走 `lark-doc`，知识空间/节点/成员管理走 `lark-wiki`） | `lark-wiki` / `lark-doc` |
| `/sheets/` | `lark-sheets` |
| `/base/`、BaseApp/AppMode `/app/` | `lark-base` |
| `/slides/` | `lark-slides` |
| 妙搭 `/app/app_xxx`、`/page/<token>`、`*.aiforce.cloud` | `lark-apps` |
| 妙记/会议 URL、`meeting_id`、`minute_token`、`note_id`、`vc-node-id` | `lark-meeting` |
| 不确定链接类型 / 云盘搜索 / 权限 / 独立评论 / 本地文件导入导出 | `lark-drive` |

---

## 子 Skill 路由索引（共 28 个）

### 1. 文档、表格、知识库与云空间

| 目录名 | 适用场景 |
| --- | --- |
| `lark-doc` | 飞书云文档（Docx / Wiki）正文读写、编辑、图片附件与思维笔记 |
| `lark-wiki` | 知识空间创建/查询、空间成员管理、知识库节点层级与移动复制 |
| `lark-drive` | 云空间文件/文件夹管理、搜索、权限/密级标签、独立评论、版本、本地文件导入导出 |
| `lark-sheets` | 飞书电子表格：行列结构、单元格/公式/样式、图表/透视表/筛选、Excel/CSV 互转、财务建模 |
| `lark-base` | 飞书多维表格（Base/bitable）：表/字段/记录/视图/公式/仪表盘/workflow/BaseApp 应用模式 |
| `lark-slides` | 飞书幻灯片创建、读取与页面增删改 |
| `lark-whiteboard` | 飞书云文档画板：查看、导出预览图或节点结构、编辑画板内容 |
| `lark-markdown` | 飞书云端原生 Markdown 文件查看、创建、上传、编辑与 diff（非纯本地 MD） |

### 2. 沟通、会议与日程协作

| 目录名 | 适用场景 |
| --- | --- |
| `lark-im` | 飞书消息与群聊：发消息/回复、搜聊天记录、群管理、文件图片、加急、交互卡片与回调、Feed 置顶 |
| `lark-mail` | 飞书邮箱：草稿、收发/回复/转发、搜索邮件、文件夹/标签/联系人/收信规则 |
| `lark-calendar` | 飞书日历与会议室：日程增删改查、参会人、忙闲查询与会议室预定 |
| `lark-meeting` | 飞书视频会议与妙记：会议记录/纪要/逐字稿/妙记检索编辑、实时会中问答/聊天、机器人入会 |
| `lark-minutes` | 兼容别名：仅显式指定时使用，统一转交 `lark-meeting` |
| `lark-note` | 兼容别名：仅显式指定时使用，统一转交 `lark-meeting` |
| `lark-vc` | 兼容别名：仅显式指定时使用，统一转交 `lark-meeting` |
| `lark-vc-agent` | 兼容别名：仅显式指定时使用，统一转交 `lark-meeting` |
| `lark-contact` | 通讯录：姓名/邮箱 ↔ `open_id` 查询、部门/联系方式/状态查询、搜索机器人/智能体 |

### 3. 办公事务与工作流

| 目录名 | 适用场景 |
| --- | --- |
| `lark-task` | 飞书任务与清单：待办增删改、子任务、协作成员、附件、任务智能体 |
| `lark-approval` | 飞书审批：审批待办/已办/实例查询、搜索审批定义并发起原生审批 |
| `lark-okr` | 飞书 OKR：周期、目标、KR、对齐关系、量化指标与进展记录 |
| `lark-attendance` | 飞书考勤打卡记录查询 |
| `lark-workflow-meeting-summary` | 会议纪要整理工作流：按时间范围汇总纪要并生成结构化报告/周报 |
| `lark-workflow-standup-report` | 日程待办摘要：编排日历与任务生成今天/明天/本周安排摘要 |

### 4. 应用开发、事件订阅、认证与扩展

| 目录名 | 适用场景 |
| --- | --- |
| `lark-apps` | 妙搭（Spark/Miaoda）全栈应用开发托管、创意原型/页面设计、日志监控、权限与自动化触发器 |
| `lark-event` | 飞书实时事件流订阅消费（`lark-cli event consume`，NDJSON 输出，适用于机器人/触发器） |
| `lark-shared` | `lark-cli` 认证与配置（login/status/logout、用户/机器人身份、`--domain` 权限、缺失 scope、`_notice`） |
| `lark-openapi-explorer` | 当现有 `lark-*` 或 CLI 命令无法满足时，从官方文档库检索并调用原生飞书 OpenAPI |
| `lark-skill-maker` | 封装飞书 API 为自定义可复用 `lark-cli` Skill |
