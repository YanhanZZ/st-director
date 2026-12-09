# st-director

![CI](https://github.com/YanhanZZ/st-director/actions/workflows/ci.yml/badge.svg)

给 SillyTavern 装一层**长期记忆与编排**。一个零依赖的 OpenAI 兼容代理，把 ST 的对话请求转发给
真正的模型服务并把每一轮落盘成轨迹日志；在此之上做记忆抽取、检索注入、纠错面板、安全边界，
以及一套能量化这些环节的评估闭环。

**纯标准库，不需要 `pip install`**；本地 Ollama 就能跑。

```
SillyTavern ──(OpenAI 兼容)──> st-director ──> 真实模型服务
                                   │
                                   └──> logs/trajectory-YYYY-MM-DD.jsonl
```

**Python 3.11+，只用标准库**，不需要 `pip install` 任何东西。

## 现在是什么

| | |
|---|---|
| 运行时 | ~11500 行纯标准库（代理 / 记忆 / 护栏 / 意图 / 工具路由 / 输出审核 / 评估 / 诊断），另有 ~6700 行测试 |
| 测试 | 639 项，全部离线；CI 每次 push 跑测试 + 九条评估基线 |
| 评估集 | 61 个合成抽取用例 + **8 个真实对话用例** · 18 个检索查询 · 13 个冲突用例 · 10 个关系用例 · 12 个主动行为用例 · **33 个出戏检测用例** · **32 个输出侧审核用例** · **40 个意图识别用例** · **44 个工具路由用例** · 40 轮脚本化长程 · **16 轮 LLM 用户模拟器长程** |
| 依赖 | 无（Python 3.11+），上游用本机 Ollama |

### 靠评估做出来的决定

| 发现 | 怎么发现的 | 修完 |
|---|---|---|
| 抽取器到处编造"待办" | 抽取评估：预测 46 条 vs 金标准 6 条 | 改提示词后降到 5 条，事件 F1 0.15 → 0.91 |
| **换更大的抽取模型反而更差** | 1.7B vs 4B 实测 | 4B 过度抽取（"助手编造"6/6 假阳性），保留 1.7B |
| 检索里"查询对结果没影响" | 评估集从 7 个查询扩到 18 个，命中率 1.00 → 0.57 | 修两个结构缺陷 + 调参：召回 0.57 → 0.81，噪声 170 → 1 |
| **幻觉会自我强化** | 长程 40 轮：角色编造"你住在小巷子"→ 被写进记忆 → 下一轮又用 | 抽取不看助手回复：疑似未落地记忆 4 → 0，探针召回 0.86 → 0.93 |
| **瞬时状态被当成长期事实** | 8 条真实对话：违禁命中 2 次，还把"你是 AI 吗"抽成 `用户/是否AI/是`，角色开始自称 chatbot | 解析层加确定性护栏：违禁 2 → 0，精确率 0.68 → 0.80，召回 0.81 → 0.79 |
| **字面检索抓不到语义关联** | 18 个查询里有 3 个漏检：「工作」→「老板」零字面重合 | 加 bge-m3 向量做混合召回：召回 0.81 → 0.90，3 个漏检全解掉（精度 0.86 → 0.82） |
| **意图识别用规则还是模型** | 1.7B 少样本实测：纯 LLM 6/8、纯规则 7/8 | 规则优先 + 模型兜底：8/8、0.17s |
| **模型回复从来没被审过** | 安全层只管输入侧；README 已知限制里写着"回复没有审核" | 加输出侧审核（出戏 / 内容边界 / 安全闭环）：32 用例误拦 0 漏拦 0 |

### 当前指标（qwen3:1.7b，本地 Ollama）

| | P / R / F1 |
|---|---|
| 抽取 · 事实（69 例） | 0.86 / 0.75 / 0.80 |
| 抽取 · 事实（合成 61 例） | 0.86 / 0.80 / 0.83 |
| **抽取 · 事实（真实 8 例）** | **1.00 / 0.20 / 0.33** |
| 抽取 · 未闭合事件 | 1.00 / 0.86 / 0.92 |
| 检索 | 召回 0.81 · 精度 0.86 |
| 冲突 | 标记 13/13 · 收敛 13/13 · 存活 13/13 |
| 长程 40 轮（脚本化） | 探针召回 0.93 · 疑似未落地记忆 0 条 · 出戏 0 次 |
| **模拟器长程 16 轮（LLM 用户 + 4b 角色）** | 信息落地 0.67 · 探针召回 0.67 · 语言一致 1.00 · 出戏 0 · 主动指令 2 条 |
| 关系 / 情绪状态 | 10/10 方向性用例 |
| 主动行为 / 定时触达 | 12/12 策略用例 |
| 出戏检测 | 33 用例 · 误报 0 · 漏报 0 · hard 召回 12/12 |
| 输出侧审核 | 32 用例 · 误拦 0 · 漏拦 0 · 安全闭环 7/7 |
| 意图识别 | 40 用例 · 规则层 38/40 = 95.0% · 11 条需模型兜底 · **加兜底后反而 37/40（92.5%）** |
| 工具路由 | 路由层 12/12 · 端到端 23/23 · 陪伴类意图下工具泄漏 **0/12** |
| 混合召回 | 18 查询 · 召回 0.81 → 0.905 · 噪声 1 → 2 · 注入只多 4 字符 |

**这些数字的边界**：合成评估集是手工编写的；长程场景是脚本化用户；真实用例只有 8 个（样本太小，
数字只能看量级）。它们衡量的是"在这类输入上的行为"，不是线上表现。

把 8 条真实对话放进评估集之后，差距很直白：**合成集上事实 P/R 是 0.85/0.81，真实对话上只有 1.00/0.20**——
真实对话里"好困""最近没画画"这类瞬时状态被当成了长期事实（违禁命中 2 次），
护栏修掉之后违禁清零、精确率上去了，代价是"今天在看柯南"这类带时间词的事实被降级成事件，召回掉了 1 条。
8 条样本上 0.20 和 0.40 的差别就是 1 条事实，**这个数字只能看量级**。

## 快速开始

```bash
cd /Users/yanhan/Programs/st-director
cp .env.example .env                          # 填 UPSTREAM_BASE_URL / UPSTREAM_API_KEY
/Users/yanhan/anaconda3/bin/python -m st_director
```

> 用绝对路径是因为本机的 `python3` 是 3.7 且基本不可用；`python` 指向 anaconda 的 3.11。
> 版本不够时程序会直接报错并提示可用的解释器。

看到 `st-director listening on http://127.0.0.1:8787` 就起来了。
然后在 SillyTavern 里把接口指过来，详见 [docs/st-setup.md](docs/st-setup.md)。

想装成命令也可以（可选，需要 setuptools，不用联网）：

```bash
/Users/yanhan/anaconda3/bin/python -m pip install -e . --no-build-isolation
st-director            # 等价于 python -m st_director
st-director check      # 打印解析后的配置，不启动服务
```

先不动 ST 也能验证：

```bash
curl -s http://127.0.0.1:8787/health
curl -s http://127.0.0.1:8787/v1/models
curl -s http://127.0.0.1:8787/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"st-director","messages":[{"role":"user","content":"你好"}]}'
```

跑自带测试（不需要外网、不需要 key）：

```bash
/Users/yanhan/anaconda3/bin/python -m unittest discover -s tests -t . -v
```

586 项，全部不联网（需要本地端口的用假上游）。CI 在每次 push 和 PR 时用 Python 3.11 / 3.12 跑一遍
（`.github/workflows/ci.yml`，零依赖所以不需要 `pip install`）：

- `test_smoke`（27）：非流式 / SSE / `tool_calls` 分片拼接 / 鉴权 / CORS / 上游错误透传 /
  客户端中断 / 安全边界端到端 / 日志完整性
- `test_memory`（88）：提示词解析、容错、记忆库去重与冲突、幂等、过滤规则、游标、worker 重试
- `test_guards`（56）：11 条抽取护栏各自的开关、边界和「关掉之后」的行为
- `test_eval`（48）：数据集完整性、关键词匹配、指标计算、回放、检索、冲突、基线比对、时区无关性
- `test_intent`（33）：规则层分类、needs_model 判定、路由分流
- `test_diagnose`（18）/ `test_doctor`（29）：错误分类与记录解释 / 各项自检的判定
- `test_safety`（24）：检测器（含反例）、注入顺序、合成响应、脱敏、记忆库跳过
- `test_retrieve`（25）：四个排序信号、核心档案、否认后不再注入、预算裁剪
- `test_embedding`（22）：向量化、混合召回融合、模型不可用时退回字面、补向量幂等
- `test_tools`（22）：工具路由分流、审计记录
- `test_ooc`（15）/ `test_output_review`（11）/ `test_review`（20）：出戏两档判定、输出审核、
  安全闭环与重试
- `test_adjudicate_api`（10）：冲突裁决接口
- `test_relationship`（24）：信号检测、衰减、封顶、阶段、注入、事件流水
- `test_proactive`（27）：静默时段（含本地时区）、冷却、到期判定、排队幂等、worker
- `test_simulator`（27）：模拟器解析、复读护栏、确定性探针、端到端链路、判分、回放
- `test_import_external`（23）/ `test_review_external`（15）：外部数据集转换与复核转正
- `test_extension_contract`（6）/ `test_st_persona`（7）/ `test_director`（9）：扩展契约、角色卡与预设、注入时机

## 外部数据集（external 桶）

DuRecDial（中文，CC BY-NC-SA 4.0）已经接进转换器：分层抽样 + 自动起草金标准 + 人工复核，
原始数据不进仓库。它主要是**假阳性压力测试**（85% 的轮次没有可用金标准），
已经暴露并修掉三个抽取器 bug（主体搞错、照抄提示词例子、把说话行为当事实），
50 条复核转正后：事实 P 0.69 / R 0.73、类型准确率 0.82、违禁命中 0；
按复核结论修完抽取器（偏好规则 + 6 条护栏）后是 **P 0.88 / R 0.93、类型 0.93、空抽取 33/35**。
复核者是模型而不是人，指标只能当参考。详见 [docs/eval.md](docs/eval.md) 的「外部数据集」一节。

## 主动行为与定时触达

到点的未闭合事件会变成一条「导演指令」，由角色自己开口；默认带五个打扰规则
（静默时段 / 冷却 / 用户正在聊天 / 单条最多提两次 / 关系紧张时不发）。
**送达通道**：webhook（ntfy / Bark / 飞书 / 钉钉 / 企业微信 / 自建）和 macOS 桌面通知，
默认全关；送达 ≠ 角色说了，也不改 `status`。详见 [docs/proactive.md](docs/proactive.md)。

到点的未闭合事件会变成一条「导演指令」，由角色自己开口；默认带五个打扰规则
（静默时段 / 冷却 / 用户正在聊天 / 单条最多提两次 / 关系紧张时不发）。详见
[docs/proactive.md](docs/proactive.md)。

## 关系 / 情绪状态层

四个维度（亲近度封顶 0.9、信任、紧张、对方情绪基调）由确定性规则更新，不调 LLM，
所以可单测、可回放、可进 CI；每次更新留一条 provenance。详见 `st_director/memory/relationship.py`
和 `docs/eval.md`。

## 输入输出两侧治理（意图 / 工具路由 / 输出审核）

除了记忆，代理还在输入和输出两侧各加了一层，**都只做判定和分流，不生成台词**：

| 层 | 做什么 | 评估 |
|---|---|---|
| **意图识别**（`st_director/intent.py`） | 规则优先 + 模型兜底，判断这轮是求答案 / 试探关系 / 倾诉 / 闲聊 / 问信息；产出只用于路由 | 28 用例，规则层 26/28，判不准的 9 条交给模型 |
| **工具路由**（`st_director/tools.py`） | 按意图决定这轮把哪些工具发给模型，并把工具调用记进轨迹日志；**执行仍在 ST**（结果要能插回对话） | 路由层 12/12；端到端 23/23，另有 9 条 needs_model 交给模型兜底 |
| **出戏检测**（`st_director/ooc.py`） | hard（暴露 AI 身份、人设倒置，必须挡住）/ soft（提到系统、提示词、记忆机制）两档；运行时和评估共用同一份判定 | 33 用例，误报 0 漏报 0 |
| **输出侧审核**（`st_director/review.py`） | 出戏 + 内容边界（strict / standard / adult 档位）+ 安全闭环（输入侧判过轻生、回复有没有接住）；严重问题可选重试 | 32 用例，误拦 0 漏拦 0，安全闭环 7/7 |

工具路由为什么不自己执行：执行权必须在 ST 手里——ST 那边才有对话上下文、才能把工具结果插回对话
再触发下一轮生成；代理自己执行的话，结果回不去，ST 不知道代理替它做了什么。

## 简历版项目描述

投递用的一页纸条目、面试追问准备和**不能夸大的边界**见 [docs/resume.md](docs/resume.md)。

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/health` | 运行状态与当前配置摘要 |
| `GET` | `/v1/models` | 返回 `MODEL_IDS`，让 ST 的模型下拉框有东西可选 |
| `POST` | `/v1/chat/completions` | 转发到上游；支持 `stream` 与非 `stream`，`tool_calls` 原样透传 |

`/v1/xxx` 和 `/xxx` 两种前缀都接受（ST 不同版本、不同填法都会出现）。

## 配置

全部通过环境变量或 `.env`（真实环境变量优先）。完整清单见 [.env.example](.env.example)。

| 变量 | 默认 | 说明 |
|---|---|---|
| `HOST` / `PORT` | `127.0.0.1` / `8787` | 只监听本机；要给别的设备用再改 `HOST` |
| `UPSTREAM_BASE_URL` | `https://api.openai.com/v1` | 真实模型服务的 base url，到 `/v1` 为止 |
| `UPSTREAM_API_KEY` | 空 | 上游 key。**不会**使用 ST 里填的那个 key |
| `UPSTREAM_TIMEOUT_MS` | `600000` | 单次 socket 操作的超时（连接、等响应头、流式两次读之间） |
| `MODEL_IDS` | `st-director` | ST 里能选到的模型名，逗号分隔 |
| `MODEL_MAP` | 空 | `ST模型名=上游模型名`，逗号分隔 |
| `UPSTREAM_MODEL` | 空 | 设了就忽略 ST 传来的模型名，一律用它 |
| `PROXY_API_KEY` | 空 | 留空不校验；设了则 ST 里必须填同一个值 |
| `LOG_ENABLED` / `LOG_DIR` | `true` / `logs` | 轨迹日志开关与目录（相对项目根目录） |
| `LOG_PROMPTS` | `true` | `false` 时只记统计，不记完整 prompt（隐私开关） |
| `DIRECTOR_ENABLED` | `false` | 打开后启用 `st_director/director.py` 的钩子（目前是空实现） |

模型名解析优先级：`MODEL_MAP` 命中 → `UPSTREAM_MODEL` → 原样透传。

## 轨迹日志

每轮一行 JSONL，按天分文件：`logs/trajectory-2026-12-07.jsonl`。

```json
{"schema":"st-director.trajectory.v1","turn_id":"9689aed7-b416-4716-95ee-745e26dd1e1f","ts_start":"2026-12-07T06:28:59.108Z","ts_end":"2026-12-07T06:28:59.113Z","duration_ms":4,"conv_fingerprint":"1bd8f51dfc8a3487","client":{"ip":"127.0.0.1","ua":"Python-urllib/3.11"},"request":{"model":"st-director","upstream_model":"mock-model-1","stream":false,"params":{"temperature":0.7},"messages":[{"role":"system","content":"you are a cat"},{"role":"user","content":"hello"}]},"director":{"enabled":false,"notes":[]},"upstream":{"base_url":"http://127.0.0.1:64071/v1","status":200},"response":{"id":"chatcmpl-mock-1","model":"mock-model-1","finish_reason":"stop","content":"echo:hello","reasoning_content":null,"tool_calls":null,"usage":{"prompt_tokens":7,"completion_tokens":5,"total_tokens":12}},"signals":null,"error":null}
```

流式请求也会被拼成完整响应（`content` / `reasoning_content` / `tool_calls` / `usage`），
失败的请求、中途断开的请求同样留痕。字段逐个说明见 [docs/trajectory-schema.md](docs/trajectory-schema.md)。

## 目录

```
st_director/server.py     HTTP 服务、路由、CORS、SSE 透传与拼装
st_director/upstream.py   转发到真实模型服务、模型名映射
st_director/director.py   Director 钩子（before_request / after_response），当前为空
st_director/diagnose.py   把上游错误和异常响应翻译成可操作的提示
st_director/doctor.py     自检：上游、模型、上下文长度、思考模型、落盘、策略
st_director/safety.py     安全边界：危机检测、年龄门槛、内容边界
st_director/memory/       记忆：抽取（extract）、库（store）、检索注入（retrieve）、后台 worker、反馈
st_director/eval/         评估闭环：数据集、匹配、指标、三块评估、回放与基线
tests/fixtures/           评估集（61 例）、回放、基线、检索与冲突用例
st-extension/             SillyTavern 扩展：记忆面板 + 反馈上报（AGPL-3.0）
st_director/logger.py     JSONL 轨迹日志
st_director/config.py     环境变量 + .env
st_director/cli.py        命令行入口
tests/                    假上游 + 冒烟测试（unittest）
tools/preflight_st_shape.py  用 ST 形状的请求预检上游兼容性
docs/                     接入说明、日志 schema、整体架构
```

## 命令

| 命令 | 作用 |
|---|---|
| `st-director` / `serve` | 启动代理（默认） |
| `st-director check` | 打印解析后的配置 |
| `st-director doctor` | 自检：上游通不通、模型在不在、上下文多大、是不是思考模型、策略是否偏弱 |
| `st-director explain [turn_id]` | 解释一条轨迹记录：为什么不成功、该怎么处理 |
| `st-director safety` / `safety test` | 查看安全策略 / 用内置样例自测检测器 |
| `st-director memory extract/list/conflicts/stats` | 记忆抽取与查看 |

## 诊断与自检

ST 只会显示「API 错误」。代理把上游错误翻译成可操作的提示再返回给它（原错误留在
`upstream_message` 和日志里），`explain` 还能逐条解释：正文为空、回复被截断、
上下文被截断、安全事件等。

```bash
python -m st_director doctor          # 装完先跑这个
python -m st_director explain         # 看最后一条记录为什么不成功
```

## 安全边界

陪伴场景的红线：危机检测（明确表达返回固定话术、不调用上游；模糊表达只注入关怀指令）、
年龄门槛、内容边界档位。触发时日志脱敏，且该轮不写入记忆库。详见 [docs/safety.md](docs/safety.md)。

```bash
python -m st_director safety          # 看当前策略
python -m st_director safety test     # 12 个样例自测，含「累死了」「想死你了」等反例
```

## 评估闭环

```bash
python -m st_director eval all                    # 真模型（会调用上游）
python -m st_director eval all --replay tests/fixtures/eval_replay.json \
    --check-baseline tests/fixtures/eval_baseline.json   # 离线回放 + 基线比对，CI 用
```

61 个手工用例 × 13 类，含"助手编造不该抽""口头夸张不该抽"等负例。三块指标：抽取 P/R/F1、
检索命中率、冲突标记与收敛正确率。回放机制让 CI 不需要模型和 key 也能守住评分逻辑和数据集。

这套评估在开发中直接改变了三次设计：它暴露了抽取器到处编造未闭合事件（46 条 vs 6 条），
据此改提示词后降到 5 条；它暴露了精确率和召回率在 1.7B 模型上的陡峭权衡；
它还暴露了一个接口层问题——qwen3:4b 会把推理当正文写，改用 JSON 模式后
单次抽取从 47 秒降到 5.9 秒。以及一个反直觉的结论：**换更大的抽取模型反而更差**（4B 过度抽取）。

检索那边同理：把评估集从 7 个查询扩到 18 个之后，命中率从 1.00 掉到 0.57——
小数据集把问题掩盖了。定位到两个结构缺陷（核心档案取了"最近 N 条"导致身份事实永远进不去；
字面重合度对"做什么的"→"插画师"是 0），修掉并调参后：召回 0.57 → 0.81，
噪声 170 → 1，未闭合事件漏注入 18 → 0。

**长程评估（40 轮）抓到的最有价值的一件事**：角色编造了一个记忆里没有的细节（"你住在小巷子"），
抽取器把它写进了记忆库，下一轮角色又用了这条编造的记忆——**自我强化的幻觉循环**。
单轮评估只算它一条假阳性，看不到后果。修法是抽取时不看助手回复（物理上掐断），
修完：探针召回 0.86 → 0.93，疑似未落地记忆 4 → 0。
详见 [docs/eval.md](docs/eval.md)。

## 记忆：抽取 → 检索 → 注入 → 纠错

```
轨迹日志 ──worker──> 记忆库 ──retrieve──> 注入请求 ──> 上游
                        ↑                              │
                        └──── 纠错面板 / 反馈上报 ←─────┘
```

- **抽取**：worker 在对话空闲时把每轮抽成事实、事件、未闭合事件
- **检索注入**：`before_request` 按「未闭合事件优先 + 情感显著度 + 时间衰减 + 语义相关」挑记忆，
  以一条 system 消息注入（带字符预算）
- **纠错**：ST 扩展面板里可以改写或否认记忆，否认后不再注入
- **反馈**：swipe / 编辑 / 删除上报到 `logs/feedback-*.jsonl`，按助手正文 sha1 关联到具体轮次

详见 [docs/memory.md](docs/memory.md)，扩展见 [st-extension/](st-extension/)。

## 记忆抽取（Phase 1）

读轨迹日志 → 调 LLM 抽事实和事件 → 写 SQLite 记忆库。**不注入上下文**，对话质量不受影响。

```bash
python -m st_director memory extract --dry-run -v   # 先看会抽到什么
python -m st_director memory extract -v             # 写库（按 turn_id 幂等）
python -m st_director memory list                   # 看抽到了什么
python -m st_director memory conflicts              # 待裁决的冲突
python -m st_director memory stats
```

事实带 provenance（`turn_id` + 时间）；同一属性出现不同取值时**不自动覆盖**，而是开一条冲突记录。
数据模型、提示词的实验过程和已知局限见 [docs/memory.md](docs/memory.md)。

## 上游兼容性预检

ST 发给接口的请求体比我们自己的测试复杂得多：`stream_options`、`tools`、多模态 `content` 数组，
还有 `top_k` / `repetition_penalty` / `min_p` 这类 OpenAI 官方接口并不认的采样参数。
上游不认其中任何一个就会 400，在 ST 里表现为「消息发不出去」。

```bash
python tools/preflight_st_shape.py --mock     # 打本地假上游，看报告形状，不花钱不联网
python tools/preflight_st_shape.py            # 读 .env，逐个参数打真实上游
python tools/preflight_st_shape.py --only baseline_stream,tools_auto
python tools/preflight_st_shape.py --skip long_prompt_40k --json report.json
```

12 个探针，报告给出每个探针的状态 / 耗时 / 首字延迟 / 内容长度，以及**哪个参数被上游拒绝、
该怎么处理**（比如在 `before_request` 里删掉），最后确认每一轮都进了轨迹日志。
必需探针（基础链路、ST 典型完整请求、`stream_options`）失败时退出码为 1。

> 形状是按 ST 常见版本**推测**的，不能替代真实 ST——真正的确认要看 ST 装好后日志里的
> `request.params`。它的价值是提前暴露「上游不认某个参数」。

## 已知限制

- 只做 `/v1/models` 和 `/v1/chat/completions`。`/v1/embeddings`、`/v1/completions`（旧式补全）还没接，
  所以 ST 的 Data Bank 向量化暂时仍要指向别的接口。
- 不接受 chunked 的请求体（浏览器 `fetch` 不会这样发；真遇到会返回 411）。
- 没有会话级状态：ST 每次都发全量历史，代理不区分"新会话"和"老会话"，
  `conv_fingerprint` 只是用开头两条消息做的启发式归组。
- 用户反馈信号（swipe / 编辑 / 删除）已经由 ST 扩展采集到 `logs/feedback-*.jsonl`，
  但**还没有指标消费它们**；而且真实反馈目前只有个位数条。
- 混合召回已接上（bge-m3）：召回 0.81 → 0.905，噪声 1 → 2，注入只多 4 个字符。
  **存量记忆要先补向量**（`python -m st_director memory vectors`），否则对老数据等于没开。
  但**向量的区分度有限**——「用户说面试很紧张」和「用户说和老板吵架了」的余弦只差 0.027，
  所以事件卡片要单独设门槛（0.70）。换更大的 embedding 模型可能有更好的效果，没测过。
- 日志含完整对话内容。`logs/` 已进 `.gitignore`；不想落盘 prompt 就设 `LOG_PROMPTS=false`。
- 输出侧审核已经接上（出戏 / 内容边界 / 安全闭环），但**判定还是规则**：抓得住
  「作为一个AI」「系统提示」这类明确说法，抓不住隐喻、反话和更隐晦的出戏。
- 安全闭环检查能发现「模型没接住用户的轻生表达」，但**接住**的判定靠关键词，
  判定边界偏保守（宁可多报也不漏报）。
- 输出侧重试**只对非流式有效**——ST 默认流式，字节已经发给客户端了收不回来。
  上线前请核对危机话术里的热线号码（可用 `SAFETY_CRISIS_RESPONSE` 覆盖）。
- **意图的模型兜底在 1.7B 上是负收益，所以默认关闭**：规则层 38/40（95.0%），
  加兜底后 **37/40（92.5%）**——补对 1 条、**补坏 2 条**
  （「我养了一只叫豆豆的猫」「我最近迷上了攀岩」规则层判倾诉，模型判闲聊）。
  这是 `eval intent --replay` 单独计分才暴露的。现在默认只跑规则层（95% + 零延迟 + 零模型调用）；
  换更强的模型、重录回放确认有正收益之后，再设 `INTENT_FALLBACK_ENABLED=true` 打开。
- **工具路由端到端 23/23，陪伴类工具泄漏 0/12**。这一类曾经有两个高危误判，都已修掉：
  自我否定（「你说我是不是很没用」）和负面关系试探（「你是不是讨厌我了」）——
  两者都是句式像疑问句、被判成「提问」导致工具全开，而规则层对提问是**确信**的
  （`needs_model=False`），线上不会有模型兜底纠正。
  口径已定：**按情绪价分**——中性 / 记忆类试探（「你还记得我吗」）算提问，
  带负面词的（讨厌 / 烦 / 失望 / 没用）算求安慰。
- SillyTavern 是 AGPL-3.0。代理是独立进程、不含 ST 代码，所以用 MIT；
  `st-extension/` 插进 ST，按 AGPL-3.0 单独许可（目录里有 LICENSE）。

## 下一步

已经做完的：关系 / 情绪状态层、主动行为（触达通道还差）、向量混合召回、冲突裁决、输出侧审核、
意图识别与工具路由、LLM 用户模拟器、真实对话进评估集（8 条）、外部数据集工具链。

还没做的，按性价比排：

1. ~~工具路由评估集~~ **已做**（41 用例）
2. ~~修意图规则层的高危误判~~ **已做**：自我否定 + 负面关系试探两类都修了
   （口径：按情绪价分，记忆类试探仍算提问），工具路由端到端 14/15 → **23/23**，
   陪伴类工具泄漏 1/6 → **0/12**
3. ~~意图兜底路径单独计分~~ **已做**（结论：1.7B 兜底是负收益，38/40 → 37/40）
   ~~把意图 / 输出审核 / 工具路由接进长程评估~~ **已做**（长程 40 轮 + 模拟器 16 轮都算这三层，
   当前陪伴类工具泄漏 0、审核 0 发现）
3. **真实评估集扩到 30–50 条**——所有「真实 vs 合成」的结论都建立在 8 条上
4. **主动消息的真实送达通道**——ST 是本地 Web 应用没有推送，得先定渠道（面板点 / 外部轮询 / IM）
5. **向量召回的运维**——模型不可用会静默退回字面（设计是对的），但没有告警；换模型要全量重算
6. ~~扩展面板的浏览器实机验证~~ **已做**（2026-12-09）：6 个区块、状态行、轮询、刷新都正常，
   控制台零报错；还抓到并修了 `refresh()` 解构漏名字导致整个刷新抛异常、按钮文字被挤成竖排两个问题。
   还没验证的是「让角色现在说」链路（需要先有到点的未闭合事件）
7. **最小 RL 闭环**——轨迹日志、可自动算的奖励、可回放场景这三个零件已经有了

整体规划和分阶段路线见 [docs/architecture.md](docs/architecture.md)。

整体规划和分阶段路线见 [docs/architecture.md](docs/architecture.md)。
