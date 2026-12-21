# Phase 1：旁路记忆抽取

**做什么**：读轨迹日志 → 调 LLM 抽事实和事件 → 写进 SQLite 记忆库。
**不做什么**：不注入上下文。这一阶段只把记忆存下来，对话质量不受影响。

## 怎么用

```bash
python -m st_director memory extract --dry-run -v      # 先看会抽到什么，不写库
python -m st_director memory extract -v                # 写库
python -m st_director memory extract --since 2026-12-07T08:00:00Z
python -m st_director memory extract --limit 20 --retry-failed
python -m st_director memory list [--kind user_fact]
python -m st_director memory conflicts
python -m st_director memory stats
```

| 参数 | 作用 |
|---|---|
| `--dry-run` | 只打印，不写库、不标记已处理 |
| `--since` | 只处理这个时间（ISO）之后的记录 |
| `--limit N` | 最多处理 N 轮 |
| `--include-preflight` | 也处理预检脚本留下的记录（默认跳过） |
| `--retry-failed` | 重试之前 `llm_error` / `parse_error` 的轮次 |
| `-v` | 打印每轮抽到的内容、告警和错误 |

幂等：每轮按 `turn_id` 记在 `processed_turns` 里，重复跑不会重复抽。

配置（`.env`）：

```
MEMORY_DB=data/memory.sqlite3
MEMORY_MODEL=            # 留空则复用 MODEL_IDS 第一个；抽取建议用更强的模型
MEMORY_REASONING_EFFORT=none
```

## 后台自动抽取

代理内置一个 worker：`MEMORY_AUTO=true`（默认）时，**对话空闲时**自动把新的轨迹记录抽成记忆。

- **只在没有对话请求在飞的时候抽取**。本地 Ollama 只有一个 GPU，抽取请求和主对话会互相排队；
  空闲判断基本避免了拖慢用户的下一句话。
- **游标只读新增日志**，不会每次轮询都重扫全量。
- **失败的轮次进待重试队列**，每轮重试直到成功或达到 `MEMORY_MAX_ATTEMPTS`（默认 3）。
  游标读过就前进，所以不单独维护队列的话 `retry_failed` 形同虚设。
- 抽到东西时代理会在 stderr 打一行：`[memory] 抽取 1 轮：事实 +3，事件 +1，冲突 0`。

| 配置 | 默认 | 说明 |
|---|---|---|
| `MEMORY_AUTO` | `true` | 关掉后要手动跑 `memory extract` |
| `MEMORY_POLL_SECONDS` | `20` | 轮询间隔 |
| `MEMORY_BATCH` | `2` | 每轮最多抽几轮对话 |
| `MEMORY_MAX_ATTEMPTS` | `3` | 单轮失败后最多重试几次 |
| `MEMORY_DB` | `data/memory.sqlite3` | 记忆库位置 |
| `MEMORY_MODEL` | 空 | 抽取用的模型，留空复用 `MODEL_IDS` 第一个 |

触发安全事件的轮次不会进记忆库（见 [safety.md](safety.md)）。

## 检索与注入（Phase 2）

`director.before_request` 在转发前把选中的记忆作为一条 system 消息追加到请求末尾
（安全边界指令在它之后），并把注入摘要写进轨迹日志的 `director.notes`（后面算「记忆命中率」要用）。

四个排序信号：

| 信号 | 实现 | 配置 |
|---|---|---|
| **未闭合事件优先** | `open_loops` 里 `status=open` 的永远排最前 | `MEMORY_OPEN_LOOPS` |
| 语义相关 | 字符二元组 Jaccard（零依赖、中文友好） | 换 embedding 只需替换 `relevance()` |
| 时间衰减 | `0.5 ** (天数 / 半衰期)` | `MEMORY_HALF_LIFE_DAYS` |
| 情感显著度 | 事实用 `confidence`，事件用 `\|valence\|` | — |

**核心档案**（最近 N 条 `user_fact` / `user_preference`）无条件注入：陪伴场景里
「它记得我是谁」比「它记得我上次说了什么」更基础。

预算 `MEMORY_INJECT_MAX_CHARS`（默认 600）：超出时从分数最低的行开始砍，未闭合事件最后才动。

| 配置 | 默认 |
|---|---|
| `MEMORY_INJECT` | `true` |
| `MEMORY_INJECT_MAX_CHARS` | `600` |
| `MEMORY_PROFILE_FACTS` | `5` |
| `MEMORY_CORE_FACTS` | `5` |
| `MEMORY_TOP_K` | `5` |
| `MEMORY_OPEN_LOOPS` | `5` |
| `MEMORY_HALF_LIFE_DAYS` | `30` |
| `MEMORY_MIN_SCORE` | `0.35` |
| `MEMORY_WEIGHTS` | `0.7,0.2,0.1` |

### RAG 进阶与 System-1 二阶段重排

在默认混合召回（字面 IDF 二元组 + `bge-m3` 向量）之上，提供四项默认关闭、按需开启的进阶能力（均在 `st_director/memory/retrieve.py` 与 `st_director/rerank.py`）：

- **Adaptive RAG（`MEMORY_ADAPTIVE_RAG=true`）**：对纯寒暄短句（如「你好呀」「早安」）跳过查询向量计算、事件召回与重排，只保留核心档案和活跃未闭合事件，省延迟且降噪。
- **指代补全（`MEMORY_CONTEXTUAL_QUERY=true`）**：当本轮消息包含代词或追问（「它」「那件事」「后来呢」）时，仅拼接前 1–2 轮**用户**消息辅助检索（不看助手回复，防幻觉回流）。
- **1-Hop 实体图扩展（`MEMORY_GRAPH_EXPAND=true`，`MEMORY_GRAPH_BOOST=0.25`）**：纯 SQLite 三元组 1 跳邻接扩展，仅从高相关种子实体（`relevance >= 0.15` 或原句显式提及）出发扩散，避免把无关近期事实拉进来。
- **二阶段重排（`RERANK_ENABLED=true`）**：对第一阶段混合召回的 Top-N（默认 15）候选做精排，兼容 `cohere`/`http`（vLLM/TEI/Jina/SiliconFlow `/v1/rerank`）、`ollama`（`/api/rerank`）与 `jev`（System-1 `Score`/`Choice` 原语），自带 64 条 LRU 缓存与 `2.5s` 短超时，不可用时静默退回第一阶段召回。

### 待办（`open_loops`）自动闭合与严格 JSON Schema 约束解码

- **自动闭合（`MEMORY_AUTO_CLOSE_LOOPS=true`）**：`extract_turn` 会对早于当前轮的同 `scope` 活跃待办执行确定性闭合检测（`detect_closed_loops`），区分完成（`done`）与取消（`dropped`），严防问句、假设愿望、将来计划、否定句与同轮误关；闭合为 `done` 时自动把 `loops_closed` 传给关系层提升 `trust`。
- **严格 JSON Schema 约束解码 + 独立降级链（`MEMORY_JSON_SCHEMA=true`，`upstream.open_structured_upstream`）**：记忆抽取（`EXTRACTION_JSON_SCHEMA`）、离线整理 ReAct（`CONSOLIDATE_REACT_JSON_SCHEMA`，锁定合法工具名枚举）与意图兜底统一发送 `response_format={"type": "json_schema", ...}`，在 Ollama / vLLM / OpenAI 采样层直接 100% 强制合法字段名与枚举；遇到 `400`/`422` 时按错误提示独立降级（拒收 `json_schema` 时先平滑退回 `json_object` 且保留关思考参数；vLLM 0.11 拒收 `reasoning_effort="none"` 时保留 `json_schema` 自动切换 `chat_template_kwargs={"enable_thinking": False}`）。

### 双时态记忆账本（Bi-Temporal Memory）

借鉴 Zep / Graphiti 范式，为 `facts` 增加 `valid_from`、`valid_until`、`superseded_by` 三列（自动无感迁移存量库），解决「用户换工作、搬家、改偏好后只能暴力覆盖或悬置冲突」的问题：

- **区分「错误否认」与「事实演进」**：用户否认/清洗噪声走 `retract_fact()`（`superseded_by IS NULL`，永不进入历史）；冲突裁决采信较新事实、或调用 `supersede_fact()`、或开启 `MEMORY_BITEMPORAL_AUTO_EVOLVE=true`（职业/城市/公司等单值属性）时，优雅闭合旧事实的 `valid_until` 并指向新事实 `superseded_by`，保留完整时间线。
- **时间点快照与回溯召回**：支持 `st-director memory timeline [--predicate 职业] [--as-of 2026-06-01]` 与 `GET /memory/timeline`；检索侧 `is_retrospective_query()` 在普通对话零开销，仅当用户询问「以前 / 曾经 / 之前 / 换工作前…」时自动召回 `【历史演进】`（含生效区间与变更后现状）。

### Sleep-Time Compute（空闲期反思与预编译记忆卡）

借鉴 Letta / UC Berkeley《Sleep-Time Compute》范式，利用已有前台空闲窗口（`BACKGROUND_IDLE_SECONDS`）把记忆整理与画像综合离线预计算（`st_director/memory/sleeptime.py`）：

```bash
python -m st_director memory sleeptime [--scope 鼠宝] [--llm] [--force]
```

- **指纹幂等与空闲调度**：后台 worker 按 `SLEEPTIME_INTERVAL_MINUTES=30` 自动执行零模型规则清理 + 编译紧凑「核心记忆简报」存入 `compiled_memory_cards`；通过 `memory_fingerprint()` 校验记忆库快照，无变动时 0ms 跳过不唤醒模型。
- **双模式与热路径 0ms 注入**：默认采用零模型确定性 `rule` 编译，也可开启 `SLEEPTIME_USE_LLM=true` 用本地小模型做自然语言反思编译（失败或含 AI 元话术自动兜底回退 `rule`）；开启 `SLEEPTIME_CARD_INJECT=true` 后热路径按主键 0ms 读取 `【核心记忆简报】` 稳定注入，自动替代碎片化的核心档案列表并保留动态待办与相关事件召回。

### 后台离线记忆整理 ReAct Agent

解决单轮抽取无法处理的长期退化（语义近重复事实、后续事件已完成但未闭合的待办、超期滞留待办、可凭时间演进裁决的冲突与多事件偏好提炼），完全离线运行，**零热路径延迟、零角色出戏风险**：

```bash
python -m st_director memory consolidate --mode rule --dry-run   # 零模型预演（不改库，兼容 --rule-only）
python -m st_director memory consolidate --dry-run               # 规则预整理 + ReAct 预演（默认 hybrid）
python -m st_director memory consolidate                         # 正式执行整理
python -m st_director memory feedback --analyze                  # 汇总用户反馈并归因真实 swipe 原因
```

- **三种模式**：`rule`（零模型确定性整理）、`react`（纯有界 ReAct 循环）、`hybrid`（默认：先跑规则预整理，若已健康则直接跳过 LLM）。
- **安全与可逆护栏**：硬限制 `MEMORY_CONSOLIDATE_MAX_STEPS=8` 与 `MEMORY_CONSOLIDATE_MAX_ACTIONS=10`；绝不物理删行（只做带 provenance 备注的 `retract` / `archive` / `close` / `adjudicate`）；禁止跨 `kind` 合并与肯定/否定极性相反的条目误合并（如「有喝奶茶」vs「还没有喝奶茶」）；`promote_fact` 强制校验真实存在的 `evidence_episode_ids` 且取值必须在引用事件摘要中有痕迹；防连续重复调用死循环。
- **面板集成**：ST 扩展顶部已集成 `GET /memory/diagnostics` 实时诊断条与「记忆健康与离线整理」区块（`GET /memory/health` 健康徽标、`POST /memory/consolidate` 预演检查 / 一键整理及行内撤销）。
- **多角色严格隔离与三端对齐**：开启 `MEMORY_SCOPE_BY_CHARACTER=true` 时，代理优先从 SillyTavern 首条主系统提示提取可读角色名（如 `鼠宝` / `林夏`），使聊天链路、ST 面板请求头（`X-St-Director-Character`）与 `st_remember` 工具三端完全对齐，并提供 `MemoryStore.rename_scope` 平滑迁移旧 `persona:<hash>` 数据；再叠加 `MEMORY_SCOPE_STRICT=true` 可将 `user_fact` / `user_preference` 也完全按角色隔离；`apply_episode_guards` 拦截第二人称问句（「你今天出去玩了嘛」）误写成用户事件及纯提问言语行为噪声。

### 记忆面板接口

| 方法 | 路径 | 作用 |
|---|---|---|
| GET | `/memory/stats` | 统计 |
| GET | `/memory/diagnostics?limit=` | 最近轮次实时诊断摘要（模型 / 耗时 / 截断 / 记忆注入 / 上下文压缩 / 重试状态） |
| GET | `/memory/health` | 零模型健康度盘点（重复事实对 / 重复事件 / 已完成或超期待办 / 未决冲突） |
| POST | `/memory/consolidate` | 触发离线记忆整理（默认 `mode="rule"`, `dry_run=true` 防误触） |
| GET | `/memory/timeline?scope=&predicate=&as_of=` | 双时态事实演进时间线，或指定日期/时间点（`as_of`）的有效事实快照 |
| GET | `/memory/card?scope=` | 查询 SQLite 中缓存的 Sleep-Time 预编译核心记忆简报 |
| POST | `/memory/sleeptime` | 手动触发一次 Sleep-Time 空闲规则清理与记忆简报预编译 |
| GET | `/memory/facts?kind=&limit=&include_retracted=` | 事实列表 |
| POST | `/memory/facts` | 手动写入事实（ST 扩展 `st_remember` 工具走这里） |
| POST | `/memory/facts/<id>/retract` | 用户否认，之后不再注入 |
| POST | `/memory/facts/<id>/restore` | 恢复被撤回的事实并重同步冲突 |
| POST | `/memory/facts/<id>/edit` | 用户改写（不动 provenance） |
| GET | `/memory/episodes?limit=&include_archived=` | 近期事件卡片列表 |
| POST | `/memory/episodes/<id>/archive` | 归档重复或无用事件（可逆） |
| POST | `/memory/episodes/<id>/restore` | 恢复已归档的事件卡片 |
| GET | `/memory/open-loops?status=open` | 待跟进的事 |
| POST | `/memory/open-loops/<id>/close` | 标记 `done` / `dropped` |
| GET | `/memory/conflicts` | 待裁决冲突（带两边事实的完整信息） |
| POST | `/memory/conflicts/<id>/resolve` | 人工裁决：`trust_a` / `trust_b` / `keep_both` / `drop_both` |
| POST | `/memory/conflicts/<id>/reopen` | 把已裁决的冲突放回待处理 |
| GET | `/memory/feedback-stats` | 汇总用户反馈统计（swipe / edit / delete / 面板否认） |
| GET | `/memory/intents` | 最近轮次的意图判定记录 |
| GET | `/memory/flagged` | 输出侧审核标记过的回复记录 |
| POST | `/feedback` | 上报 swipe / 编辑 / 删除 |

接口走同一套 CORS 和 `PROXY_API_KEY` 鉴权。ST 扩展见仓库的 `st-extension/`。


## 冲突裁决

抽取器发现同一个 `kind+subject+predicate` 出现两个不同取值时，**不自动覆盖**，
而是记一条冲突留给用户裁决。面板里点一下就能判。

**关键点：裁决必须同时处理两边的事实。** 只把冲突标记成「已解决」是不够的——
两条互相矛盾的事实还在库里，下次抽取又会撞出新的冲突，用户裁决了个寂寞。

四种动作：

| decision | 效果 | 什么时候用 |
|---|---|---|
| `trust_a` / `trust_b` | 采信其中一条，另一条撤回 | 用户改口了（"我以前是插画师，现在不是了"） |
| `keep_both` | 两条都留着 | 这个属性本来就允许多个值（两个职业、两个宠物） |
| `drop_both` | 两条都撤回 | 这条属性整个记错了 |

撤回走 `retract_fact`，所以 provenance 和面板里的「这不是真的」是同一条路径。

裁决后冲突标记为 `resolved=1, resolved_by='manual'`。**人工拍过板的冲突不会被后面的
自动逻辑推翻**——`resolved_by` 就是这个标记。自动收敛（`resolved_by='auto'`）只处理
「用户否认了一条」或「改得和另一条一致」这类不需要判断的情况。

面板里 A / B 只是数据库的两个 id，不代表新旧。面板按时间排并标出「较新 / 较旧」，
免得用户面对两个字母猜哪个是后来的。

```bash
curl -X POST http://127.0.0.1:8787/memory/conflicts/1/resolve \
  -H 'Content-Type: application/json' -d '{"decision":"trust_b","note":"用户说改行了"}'
```


## 数据模型

| 表 | 内容 |
|---|---|
| `facts` | 双时态事实三元组：`kind` / `subject` / `predicate` / `object`，外加 `statement`、`confidence`、`valid_from`、`valid_until`、`superseded_by`、`turn_id`、`turn_ts`（provenance） |
| `compiled_memory_cards` | Sleep-Time 离线预编译核心记忆简报：按 `scope` 缓存 `card_text`、`source_hash`（指纹幂等）、`mode` 与统计计数 |
| `episodes` | 事件卡片：`summary`、`actors`（JSON）、`valence`（-1..1）、`turn_id` |
| `conflicts` | 同一 `kind+subject+predicate` 但取值不同的事实对，**不自动覆盖**，留给后续裁决。另有 `resolved_by`（自动 / 人工）、`decision`、`note` 记录裁决痕迹 |
| `processed_turns` | 每轮的处理状态、计数、以及截断后的模型原始输出（`raw_output`，排错和以后算奖励用） |

`kind` 只有五个取值：`user_fact`（用户真实世界的事实）、`user_preference`（偏好/习惯）、
`promise`（答应要做的事）、`in_fiction`（角色扮演剧情设定）、`world_fact`（故事世界客观设定）。
把 `in_fiction` 和 `user_fact` 分开，是为了避免把用户随口演的设定当成真实画像。

### 为什么发现冲突时不自动覆盖

同一 `kind+subject+predicate` 出现不同取值，有两种可能：用户改口了，或者这个属性本来就允许多个值
（喜欢咖啡、也喜欢茶）。Phase 1 分不清，所以两条都留、另开一条冲突记录。
好处是 provenance 完整、不会静默丢数据；代价是库里会有待裁决的条目。
裁决逻辑（结合时间、置信度、用户是否否认）留给后面——这正好是一个可以训练的决策点。

## 抽取输入与过滤

送进抽取器的是**这一轮的最后一条用户消息 + 助手回复**（各截到 600 字符），
不是整段历史——历史里的内容之前已经抽过，而且小模型上下文放不下。

跳过的记录：上游出错、上游非 200、预检流量（`X-St-Director-Source: preflight`）、
早于 `--since`、已处理过、之前失败过（除非 `--retry-failed`）、没有用户消息、助手正文为空。

## 提示词是实验选出来的

`st_director/memory/extract.py` 里的 `INSTRUCTION` 不是拍脑袋写的。用 4 轮真实对话
（qwen3:1.7b）比较过 6 个变体：

| 变体 | 抽到事实 | 假阳性 |
|---|---|---|
| A 原始指令 | 0 | — |
| B 加一个例子 | 0 | — |
| C 例子 + "必须抽" | 2 | 1（从助手回复里抄的） |
| **D 只认用户说的话（采用）** | **1** | **0** |
| E 摘录里标注助手不算事实 | 1 | 0 |
| F 再加一个"元请求"例子 | 2 | 1 |

关键的一条规则是 D 里的第 1 条：**事实只能来自用户说的话**，助手回复只用来理解上下文。
没有这条，模型会把助手自己编的剧情当成事实写进记忆库。

样本只有 4 轮，结论不能当统计结论用——它的意义是：提示词是这一阶段的主要杠杆，
而抽取质量是可测量的。改提示词或换模型后应该重跑同一批 turn 对比。

## 瞬时状态护栏（提示词之外的第二道防线）

真实对话进评估集之后暴露了一个具体问题：**"好困""最近没画画"这类瞬时状态被当成了长期事实**，
写进记忆库、注入上下文，角色过几天还会问"你最近画画了吗"。更糟的一条是
`用户 / 是否AI / 是`——抽取器把"你是 AI 吗"当成了用户事实，注入之后角色开始自称 chatbot，
下一轮又把这个自称抽回去，形成自强化。

只靠提示词管不住：qwen3:1.7b 不会严格遵守"瞬时状态不进 facts"。所以在 `parse_extraction` 里加了
一层**确定性护栏**（`st_director/memory/extract.py`）：

| 命中 | 处理 | 例子 |
|---|---|---|
| 谓词是时间词 / 状态词（今天、最近、现在、状态、心情…） | 降级成 episode，facts 里不出现 | `用户/状态/好困` |
| object 以时间词开头 | 降级成 episode | `用户/正在做的事/今天在看柯南` |
| subject 是用户且谓词或 object 提到 AI / 机器人 / 语言模型 | 直接丢弃（身份猜测不是用户事实） | `用户/是否AI/是` |

降级而不是删除：信息还在 episodes 里，检索时仍然能命中，只是会随半衰期衰减，不再被当成
"用户一直是这样"。护栏只对 `subject=用户` 生效，戏内的 `world_fact`（"故事里有个 AI 管家"）不受影响。

**代价要说清楚**：护栏是保守的判据，"今天在看柯南剧场版"被降级后，评估集里那条真实用例的
`柯南` 召回就丢了（真实集召回 0.40 → 0.20，8 例里差 1 例）。换来的是违禁命中 2 → 0、
整体精确率 0.68 → 0.80、总召回 0.81 → 0.79。护栏和提示词应该一起调，不该只信其中一层。

**试过但没采用**：把提示词改成"只抽长期有效信息"（v2.1，4 个例子里 2 个输出 `facts: []`）。
1.7b 直接学成了"什么都不抽"——事实召回从 0.81 掉到 0.33，`user_preference` 6 条全丢。
结论：**对小模型，负面规则要放在确定性代码里，不要堆在提示词里。**

## 抽取护栏（外部数据集暴露出来的三个问题）

`st_director/memory/guards.py`，和瞬时状态护栏同一层（解析之后、写库之前），
生产路径和评估路径共用同一个函数：

| 护栏 | 默认 | 拦什么 |
|---|---|---|
| 言语行为 | 开 | 谓词是「说 / 陈述 / 说话者 / 知道 / 评价」这类描述「用户说了话」的 |
| 主体必须是用户 | 开 | 没有第一人称，且取值前紧跟第三人称代词（第三方信息） |
| 例子泄漏 | 开 | 内容来自抽取提示词 few-shot 例子（插画师 / 手冲咖啡 / 周五面试 / 加班 / 报告 / 面试），而原文里没有 |
| 待办可追溯 | 开 | 待办意图在这句话里找不到依据（二元组重合 < 0.5） |
| 事实痕迹 | **关** | 事实在这句话里找不到任何内容痕迹——会误杀同义词，实测 P 0.92 但 R 0.73 |
| 谓词长度 | 开 | 谓词 > 6 字（把整句话塞进谓词） |
| 取值合法性 | 开 | object 是问句残片、指代（「这首歌」）、泛指类别词（「明星」）或超过 16 字（一整句话） |
| 日期依据 | 开 | 待办带了 `due` 但原文没有**具体**时间线索（「以后 / 最近」不算）→ 日期置空 |
| 习惯不是待办 | 开 | 原文是习惯（喜欢 / 每天 / 每周）且没有承诺词（要 / 准备 / 打算） |
| kind 修复 | 开 | 谓词是偏好词而 kind 写成 `user_fact` → 改成 `user_preference`（内容对、类型错） |

另外瞬时状态护栏扩了两类（**只对用户事实生效**，戏内设定不算）：
谓词是「正在 + 动作」，以及取值是状态形容词（「比较忙」「很开心」）。

提示词这一轮只加了一条**正面**规则（夸/贬某个事物 → `user_preference`，谓词写「喜欢」/「讨厌」），
负面约束全部放在代码里——对照实验见 `docs/eval.md`。

配置：`MEMORY_GUARD_GROUNDING`（总开关）、`MEMORY_GUARD_GROUNDING_FACTS`、
`MEMORY_GUARD_GROUNDING_LOOPS`、`MEMORY_GUARD_EXAMPLE_LEAK`、
`MEMORY_GUARD_SPEECH_ACT`、`MEMORY_GUARD_SUBJECT`。消融数据见 `docs/eval.md`。

`EXAMPLE_TOKENS` 是从提示词例子里抄出来的词表，有一条测试守着它和 `INSTRUCTION` 同步：
改了提示词没改词表，测试会红。

## 已知局限

- **护栏是关键词判据**：谓词写得很花的瞬时状态（"感觉""打算"）漏得掉，靠提示词兜底。
- **召回偏低**：qwen3:1.7b 抓不住隐含的偏好。实测"你不能用中文回复吗"这条没被抽成
  `user_preference`（D 变体下 4 轮只抽到 1 条事实）。抽取器建议换成更强的模型，
  用 `MEMORY_MODEL` 单独指定。
- **只看最后一轮**：跨轮的指代（"它""那件事"）可能抽错。
- **跨轮语义去重依赖离线整理**：单轮写入只跳过完全相同的四元组；语义相近事实的合并与超期待办清理需通过 `st-director memory consolidate` 或扩展面板「一键整理」触发。
- **不注入**：记忆还没有被用起来，Phase 1 的价值是"数据先攒起来"。

## 下一步

1. 检索 + 注入：在 `director.before_request` 里按当前用户消息检索相关事实，注入上下文
2. 评估闭环：固定一批 turn 当测试集，量化抽取的准确率/召回率，作为换模型和调提示词的依据
3. 冲突裁决：给 `conflicts` 定规则（时间优先 / 置信度 / 用户否认），并把裁决结果写回
4. 再往后才是 RL：抽取器的"抽不抽、抽什么"就是动作空间，一致性和用户纠正就是奖励
