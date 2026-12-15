---
name: llm-benchmark
description: 使用 ocean.ocean-benchmark，通过 OpenAI 兼容接口（含 ModelAPI）或 llmhub（Ultraman gRPC）客户端压测大模型推理服务，分别测试 Prefill 或 Decode 吞吐。
---

# 大模型推理服务性能测试（Prefill / Decode）

在 `~/workspace/byted/ocean.ocean-benchmark` 中执行测试。PD 分离部署时分别测量 Prefill 和 Decode 节点；用户也可能指定只测量 Prefill 或者 Decode。

按用户提供的信息选择客户端：

- 用户提供 llmhub `IP:port` 或明确指定 Ultraman 时，使用 `--client ultraman`。
- 用户提供 OpenAI 兼容服务的 base URL（如 `http://<host>:<port>/v1`）时，使用 `--client openai --base-url <URL> --model <MODEL>`；服务需要鉴权时加 `--api-key <KEY>`，不要把密钥写入结果目录、日志或回复。
- 否则使用 `--client modelapi`，并要求用户指定 `--model` 和 `--modelapi-env`。

有几个注意事项：

1. 场景或客户端类型尚不明确时，先向用户确认；当前对话已明确提供的参数直接复用。需要询问的参数（客户端地址、模型名、环境、Decode 的 context-len 等）在开测前一次性问完，不要测到一半再停下来询问。
2. 测试如果有失败，需要向用户包括失败的类型。目前已知的有如下几种。
   只有 code = 1 的错误是可以容忍的，其他错误可能暗示着服务已经被压挂了，需要重点提醒用户。
  - rpc error: code = 1 desc = Cancelled by backend [biz error]
  - rpc error: code = 14 desc = Socket closed [biz error]

## Prefill 测试

### 标准 Prefill 吞吐测试（默认）

直接测 Prefill TPS 时，使用 `benchmark-closeloop.py` 发送固定长度纯文本请求，并设置 `--max-tokens 1`，避免绑定复杂的多轮 VLM 模板或远程 ViT 依赖。

核心参数：

- `-d synthetic-txt`：纯文本合成请求。
- `--synthetic-txt-num-prompt-tokens <CONTEXT_LEN>`：上下文长度，未指定时默认 `32768`（32K）。
- `--synthetic-txt-prompt-prefix-hit-rate 0.0`：默认 0% 前缀复用，确保每条请求独立触发真实 Prefill 计算（若需测特定缓存命中率可按需调整）。
- `--max-tokens 1`：只生成 1 个 token，隔离 Decode 耗时。
- `--warmup-requests 1`：先预热，避免冷启动影响首档。
- `--concurrency-sweep` 与 `--num-requests-sweep`：从低并发（如 `1 2 4 8 16`）逐步增加，直到 `uncached_prefill_tokens_per_sec` 趋于饱和；每档请求数建议至少为并发数的 2–4 倍（单卡或小并发至少 4 条），保证跑出稳定吞吐。
- 客户端支持 `ultraman`、`openai`（支持 `--api-key`）和 `modelapi`，与上方通用客户端规则一致。

基础命令示例：

```bash
# llmhub / localhub (Ultraman)
python benchmark-closeloop.py -d synthetic-txt --synthetic-txt-num-prompt-tokens 32768 --synthetic-txt-prompt-prefix-hit-rate 0.0 --client ultraman --ultraman-host <IP> --ultraman-port <PORT> --max-tokens 1 --warmup-requests 1 --concurrency-sweep 1 2 4 8 16 --num-requests-sweep 4 8 16 32 64 --timeout 180 --jsonl /path/to/prefill.jsonl

# OpenAI 兼容服务（需要鉴权时追加 --api-key <KEY>）
python benchmark-closeloop.py -d synthetic-txt --synthetic-txt-num-prompt-tokens 32768 --synthetic-txt-prompt-prefix-hit-rate 0.0 --client openai --base-url <URL> --model <MODEL> --max-tokens 1 --warmup-requests 1 --concurrency-sweep 1 2 4 8 16 --num-requests-sweep 4 8 16 32 64 --timeout 180 --jsonl /path/to/prefill.jsonl

# ModelAPI
python benchmark-closeloop.py -d synthetic-txt --synthetic-txt-num-prompt-tokens 32768 --synthetic-txt-prompt-prefix-hit-rate 0.0 --client modelapi --model <MODEL> --modelapi-env <ENV> --max-tokens 1 --warmup-requests 1 --concurrency-sweep 1 2 4 8 16 --num-requests-sweep 4 8 16 32 64 --timeout 180 --jsonl /path/to/prefill.jsonl
```

结果交付：按并发档位汇报 `uncached_prefill_tokens_per_sec`（主指标，按服务端返回 `input_tokens - cached_tokens` 计算）、`ttft_p50`、`ttft_p99`、`qps` 与 `success/total`，并保留原始 JSONL 与日志；若服务端未返回缓存命中字段，改用总输入 token 估算并在结果中注明。


## Decode 测试

使用 `benchmark-dec.py --mode steady` 测量 Decode 吞吐，所有命令必须显式指定 `--mode steady`。该脚本为每个 client 建立独立 session：warmup 使用 `system -> user`，之后每轮累计追加 `assistant("hi") -> user("hi")`。
测试的参数如下：

- ModelAPI：传入用户指定的 `--model`、`--modelapi-env` 和 `--client modelapi`。
- llmhub：传入 `--client ultraman --ultraman-host <IP> --ultraman-port <PORT>`；不要沿用模板中的 ModelAPI 模型名或环境。
- OpenAI 兼容服务：传入 `--client openai --base-url <URL> --model <MODEL>`，需要鉴权时加 `--api-key <KEY>`。
- min-tokens: 默认 1024；若因共同窗口不足 10 秒调大了 `max-tokens`，同步将 `min-tokens` 调整为一致。
- max-tokens: 默认 1024，用于延长每个 client 的 Decode 统计窗口；当某档并发（常见于高并发或高解码速率场景）实测共同窗口总时长 `window_s < 10` 秒时，应适当增大 `--max-tokens`（如增至 `2048` 或更高，并同步调整 `--min-tokens`，必要时一并放宽 `--steady-duration-sec` 与 `--timeout`）重测该档位，使共同窗口时长达到 `>= 10` 秒，避免流式回传短时积压被超短窗口放大。
- context-len: 询问用户。
- 测量时段：每档并发只测 1 次；使用统一的测量起止时间，默认测量 60 秒，用户指定时使用用户时长。
- steady-trim-sec: 每个成功窗口两端各裁剪 0.3 秒。
- steady-max-retries: 失败后最多额外重试 2 次。
- concurrency-sweep: 不限制在 1–64；默认从 `1 2 4 8 16 32 64` 起步按顺序测试，结合 `steady_tps`、`tpot_p50`、共同窗口时长及服务容量（如 `dp_size * max_batch_size`）判断是否饱和；若吞吐仍在明显上升，则继续向上追加并发档位（如 `128 256 512 ...`），直到吞吐饱和、出现明显拐点或触及服务上限/不可容忍错误为止。

使用 `--steady-duration-sec 60 --steady-waves 1` 指定每档并发统一测量 60 秒、只测 1 次。`steady-waves` 表示统一测量时段数，不是每个 client 的请求数。

ModelAPI 基础参数：

```bash
python benchmark-dec.py --mode steady --context-len <CONTEXT_LEN> --client modelapi --model <MODEL> --modelapi-env <ENV> --concurrency-sweep 1 2 4 8 16 32 64 --steady-duration-sec 60 --steady-waves 1 --steady-trim-sec 0.3 --steady-max-retries 2 --min-tokens 1024 --max-tokens 1024 --timeout 180 --jsonl /path/to/steady.jsonl
```

llmhub 基础参数：

```bash
python benchmark-dec.py --mode steady --context-len <CONTEXT_LEN> --client ultraman --ultraman-host <IP> --ultraman-port <PORT> --concurrency-sweep 1 2 4 8 16 32 64 --steady-duration-sec 60 --steady-waves 1 --steady-trim-sec 0.3 --steady-max-retries 2 --min-tokens 1024 --max-tokens 1024 --timeout 180 --jsonl /path/to/steady.jsonl
```

OpenAI 兼容服务基础参数（需要鉴权时追加 `--api-key <KEY>`）：

```bash
python benchmark-dec.py --mode steady --context-len <CONTEXT_LEN> --client openai --base-url <URL> --model <MODEL> --concurrency-sweep 1 2 4 8 16 32 64 --steady-duration-sec 60 --steady-waves 1 --steady-trim-sec 0.3 --steady-max-retries 2 --min-tokens 1024 --max-tokens 1024 --timeout 180 --jsonl /path/to/steady.jsonl
```

OpenAI 兼容服务不一定支持 `min_tokens`；与 Ultraman 一样，记录并报告实际输出长度。

Ultraman gRPC 客户端不能保证 `--min-tokens` 生效；记录实际输出长度，不能将短输出称为固定长度结果，但可以使用其成功生成的实际时间窗口计算吞吐。

每次测量预热后，协调所有 client 使用统一的测量起止时间。测量期间每个 client 独立持续请求，单个请求完成后继续发下一次，不在请求轮次之间等待其他 client；不因某个 client 先完成固定请求数而提前退出。到达统一截止时间后停止补发和重试，允许在途请求收尾，但统计窗口必须裁剪到统一测量时段内。

每个 client 失败时在同一 session 上重试（最多额外 2 次，递增退避），保留所有尝试的错误和成功窗口，不因一个请求失败或短输出而废弃整个测量时段。每个成功请求提供自己的 Decode 时间窗口，两端按 `--steady-trim-sec` 裁剪；没有足够长度的窗口单独排除。

统计时先将每个 client 的成功窗口在时间轴上合并，再对所有目标 client 的窗口集合取交集。共同窗口可以由多段不连续时间组成；仅统计这些共同窗口内所有 client 实际收到的输出 token，总数除以共同窗口总时长得到 `steady_tps`。窗口采用左闭右开区间 `[start, end)`，分子和分母必须使用同一组共同窗口。不得将全部 client 的窗口取并集作为 steady 吞吐的分母，也不得把共同窗口之外的 token 计入分子。

单个请求失败或短输出不使整段测量作废；独立重试后取得的成功窗口照常参与交集。但必须包含全部目标 client，不能悄悄移除失败 client 来凑出窗口。若某个 client 全程没有有效成功窗口，或各 client 的成功窗口完全没有共同时间，则该测量没有满并发样本，标为无效并说明原因。

必须报告共同窗口总时长；若共同窗口总时长 `< 10` 秒，优先增大 `--max-tokens`（同步调整 `--min-tokens`）重测至 `>= 10` 秒，无法重测时需在说明中指出窗口过短、代表性有限。`span_tps` 仅为共同窗口 token 数除以最早共同窗口开始到最晚共同窗口结束的跨度，不替代 `steady_tps`。流式 chunk 合并时 token 时间按整请求 token/chunk 比例估算，应披露此限制。

### Decode 结果交付

最终用一张纯英文、列宽对齐的 Markdown 表格交付所有已测并发档位的实际测试结果，格式如下。以下仅为格式模板，不是测试数据；无有效窗口时填 `N/A` 并说明原因。

| concurrency | valid_waves | window_s | tpot_p50 | steady_tps | concurrency/tpot | success/total |
| ----------- | ----------- | -------- | -------- | ---------- | ---------------- | ------------- |
| 1           | -           | -        | -        | -          | -                | -             |
| 2           | -           | -        | -        | -          | -                | -             |
| 4           | -           | -        | -        | -          | -                | -             |
| 8           | -           | -        | -        | -          | -                | -             |
| 16          | -           | -        | -        | -          | -                | -             |
| 32          | -           | -        | -        | -          | -                | -             |
| 64          | -           | -        | -        | -          | -                | -             |
| ...         | -           | -        | -        | -          | -                | -             |

字段口径：

- `valid_waves`：存在全部目标 client 同时成功生成的共同窗口的测量时段数 / 计划测量时段数，默认只测 1 次，取值为 `1/1` 或 `0/1`；不要求每个请求成功，不表示 client 的请求轮次。只测 1 次没有重复样本，结果可能受偶发波动影响，异常档位应在说明中指出。
- `window_s`：所有有效测量时段的共同窗口时长之和，单位秒；每个时段独立取全部目标 client 的窗口交集，再相加。
- `tpot_p50` 与 `steady_tps` 使用同一组共同有效窗口。对每个成功请求，将其裁剪后的 Decode 窗口与共同窗口相交，累加所有重叠片段的时长和其中的输出 token 数。该请求的稳态 TPOT = 重叠总时长 / 片段内 token 总数（秒/token），片段之间的空档不计时。汇集该并发档所有有效测量时段中贡献了 token 的请求，每个请求计一个样本，取中位数。整段请求的 TPOT 单独记为 `request_tpot`，用于分析单请求体验。
- `steady_tps`：所有有效测量时段共同窗口内所有目标 client 的输出 token 总数 / `window_s`，单位 tokens/s；按窗口时长加权，不直接平均各次 TPS。
- `concurrency/tpot` 用目标并发除以窗口内的 `tpot_p50` 估算吞吐（tokens/s）。它取决于请求 TPOT 的中位数，可能与按窗口总 token 数计算的 `steady_tps` 有差异。
- `success/total`：测量请求成功数 / 实际尝试总数，包含失败重试，不包含预热。

随表保留原始结果与 JSONL，包含各次测量的起止时间、成功窗口、实际输出长度、失败类型和重试数、`span_tps`。文字简要说明吞吐最高档位、共同窗口时长、失败情况，以及实际输出长度与目标 `--max-tokens` 的偏差（若有档位因共同窗口 `< 10` 秒而增大了 `--max-tokens`，需注明对应档位的参数）。
