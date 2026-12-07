# 轨迹日志 schema

文件：`logs/trajectory-YYYY-MM-DD.jsonl`，每轮请求一行 JSON（UTF-8，中文不转义）。

`schema` 字段是 `st-director.trajectory.v1`。以后字段只会**新增**，不改名不删；破坏性改动会换版本号。

## 顶层字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `schema` | string | schema 版本 |
| `turn_id` | string(uuid) | 这一轮的唯一 id。**日志之间、UI 之间引用同一轮时用它** |
| `ts_start` / `ts_end` | ISO8601 | 请求开始 / 结束（UTC） |
| `duration_ms` | number | 端到端耗时（含上游） |
| `conv_fingerprint` | string(16 hex) | 会话归组用的启发式指纹，见下文 |
| `client` | object | `ip`、`ua` |
| `request` | object | ST 发来的请求 |
| `director` | object | `enabled`、`notes`（钩子运行情况、出错信息） |
| `upstream` | object | `base_url`、`status`（上游 HTTP 状态码；没连上时为 `null`） |
| `response` | object \| null | 拼装后的完整响应 |
| `signals` | object \| null | 奖励/偏好信号的预留位，目前为 `null` |
| `error` | object \| null | 出错时的 `stage` / `message` / `body` |

## `request`

| 字段 | 说明 |
|---|---|
| `model` | ST 里选的模型名 |
| `upstream_model` | 映射后真正发给上游的模型名 |
| `stream` | 是否流式 |
| `params` | 除 `messages` / `model` / `stream` 之外的**所有**参数原样留档（`temperature`、`tools`、`tool_choice`、`stop`、`stream_options`…），方便以后精确回放 |
| `messages` | 完整 prompt。`LOG_PROMPTS=false` 时不写这一项，改为写 `summary` |
| `summary` | 仅在关闭 prompt 记录时出现：`message_count`、`roles`、`prompt_chars`、`last_user_chars` |

## `response`

| 字段 | 说明 |
|---|---|
| `id` / `model` | 上游返回的 id 与模型名 |
| `finish_reason` | `stop` / `length` / `tool_calls` / … |
| `content` | 助手回复全文。**流式请求也会被拼成全文** |
| `reasoning_content` | 思维链全文。OpenAI 官方叫 `reasoning_content`，Ollama 叫 `reasoning`，两种都归一到这个字段 |
| `reasoning_source_key` | 上游实际用的字段名（`reasoning_content` / `reasoning` / `null`） |
| `tool_calls` | 数组，含 `index` / `id` / `type` / `function.name` / `function.arguments`（分片已拼接） |
| `usage` | 上游返回的 token 用量 |
| `sse_chunks` | 仅流式：解析到的 `data:` 事件数 |

## `error.stage`

| 值 | 含义 |
|---|---|
| `upstream_connect` | 连上游失败（DNS、超时、被中断） |
| `upstream_response` | 上游返回非 2xx；`body` 里是上游错误内容 |
| `upstream_body` | 非流式读取响应体时出错 |
| `stream` | 流式传输中途出错（含客户端断开） |
| `parse` | 上游返回的不是 JSON |

## 反馈日志

`logs/feedback-YYYY-MM-DD.jsonl`，每条一行，由 ST 扩展上报（swipe / 编辑 / 删除 / 点赞）：

```json
{"schema":"st-director.feedback.v1","ts":"2026-12-07T10:00:00.000Z","action":"swipe","turn_id":"372c2430-…","matched":true,"assistant_sha1":"…","swipe_index":2,"swipe_count":3,"note":null,"source":"st-extension"}
```

关联键是**助手回复正文的 sha1**：ST 的浏览器拿不到代理的响应头（请求是 ST 后端发的），
所以两边都算正文哈希来对齐。`turn_id` 为 `null` 表示没匹配上（反馈照样保留）。

## 关于 `conv_fingerprint`

ST 每轮都发全量历史，但**不传会话 id**，所以代理只能自己猜：取 `messages` 的前两条（通常是
system + 第一句 user）做 SHA1 取前 16 位。

- 用途：把同一条对话的多个 turn 归到一起，做会话级统计和长程 RL 的轨迹切分。
- 局限：同一段开场白的不同会话会撞到一起；改了开头的 system prompt 就会断。
- 后续如果写 ST 扩展，可以把 ST 的 `chatId` / 群聊 id 通过自定义头传进来，替换掉这个启发式。

## 之后要补的字段（做 RL 必需）

现在缺的**不是**模型侧数据，而是**用户侧反馈**。这些靠代理拿不到，需要一个 ST 扩展旁路上报：

| 想加的 | 为什么要 |
|---|---|
| `swipe_index` / `swipe_count` | 用户在几个备选里选了哪个 = 最干净的偏好对 |
| `user_action` | `send` / `swipe` / `edit` / `delete` / `regenerate`，区分正常对话和纠正行为 |
| `next_user_reply_at` / `reply_latency_s` | 用户多久回、回了多长 → 参与度奖励 |
| `session_id` | 跨会话留存计算 |
| `reward` / `judge_scores` | 一致性、人设保真等由评估器算出的分数 |

这些字段的落点就是 `signals`。写 ST 扩展时，让它用 `turn_id` 把事件关联回日志里的那一轮。
