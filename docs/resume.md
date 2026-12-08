# 简历版项目描述

这份文档是给「投 LLM 应用 / Agent 工程岗」准备的：可直接抄进简历的项目条目、面试追问的准备，
以及**不能夸大的边界**。所有数字都来自仓库里的评估基线（`tests/fixtures/*_baseline.json`），
不是手写的宣传语。

---

## 一句话

**st-director**：给 SillyTavern（开源角色扮演前端）加一层长期记忆与编排的 OpenAI 兼容代理——
零第三方依赖的 Python 标准库实现，本地 Ollama 就能跑；记忆的抽取、检索、注入、纠错、安全边界
全部有可复现的评估闭环，CI 每次 push 守住指标不退化。

## 简历条目（详细版，8 条）

> **st-director · 虚拟陪伴 Agent 的记忆与编排层**｜个人项目｜Python 3.11 标准库 · SQLite · Ollama · SillyTavern 扩展
> [github.com/YanhanZZ/st-director](https://github.com/YanhanZZ/st-director)

- **零依赖的 OpenAI 兼容代理**：约 5400 行纯标准库实现 `/v1/chat/completions`（含 SSE 流式与
  `tool_calls` 透传）、鉴权、CORS、上游错误分类与自诊断（`doctor` / `explain`），把每轮对话落盘成
  JSONL 轨迹日志；SillyTavern 只需改一个接口地址即可接入，无需改动前端。
- **长期记忆闭环（抽取 → 检索 → 注入 → 纠错）**：空闲时后台抽取事实 / 事件 / 未闭合事件写入 SQLite
  （带幂等、冲突标记、否认与改写）；请求前按「未闭合事件优先 + 语义相关 + 情感显著度 + 时间衰减」
  检索并以带字符预算的 system 消息注入；配套 SillyTavern 扩展面板让用户改写或否认记忆，
  反馈按助手正文 sha1 关联回具体轮次。
- **用评估而不是直觉做决策**：自建 69 例抽取评估集（61 合成 + 8 真实对话）、18 个检索查询、
  7 个冲突用例、40 轮长程场景，指标可离线回放。据此做出 5 个设计决定，其中 3 个是反直觉的：
  换更大的抽取模型（4B）反而更差；抽取器读助手回复会导致**幻觉自我强化**（40 轮长程评估发现，
  改为不读后疑似未落地记忆 4 → 0、探针召回 0.86 → 0.93）；JSON 模式把单次抽取从 47s 降到 5.9s。
- **检索从「能跑」到「能用」**：把检索评估集从 7 个查询扩到 18 个后命中率从 1.00 掉到 0.57，
  定位到两个结构缺陷（核心档案取「最近 N 条」导致身份事实永远排不进；字面重合度对
  「做什么的」→「插画师」为 0），改用 IDF 加权二元组 + 档案钉住 + 注入去重并调参后：
  召回 0.57 → 0.81，注入噪声 170 → 1，未闭合事件漏注入 18 → 0。
- **把真实数据放进评估集，暴露并修掉一个安全相关问题**：真实对话上发现「好困」「最近没画画」
  这类瞬时状态被写成长期事实，甚至把「你是 AI 吗」抽成 `用户/是否AI/是`——注入后角色自称 chatbot
  并自我强化。修法是在解析层加确定性护栏（时间/状态谓词降级为事件、身份猜测丢弃），
  违禁命中 2 → 0、精确率 0.68 → 0.80、召回 0.81 → 0.79；并配套生成中文角色卡与预设修掉人设崩、
  语言被无视的问题（`tools/make_st_persona.py`）。
- **关系 / 情绪状态层**：亲近度（封顶 0.9）、信任、紧张、对方情绪基调四个维度由确定性规则更新，
  不调 LLM——可单测、可回放、可进 CI；每次更新留一条 provenance（命中信号 / 各维度 delta / 结果）。
  作为独立 system 消息注入，文案里明确要求不鼓励依赖。
- **主动行为 + 定时触达**：到点 / 逾期的未闭合事件变成一条「导演指令」，由角色自己开口
  （导演 / 演员分离，代理不写台词）；五个打扰规则（静默时段按本地时区、12h 冷却、
  用户正在聊天时不打断、单条最多提两次、关系紧张时不发）；一次只发一条。
  12 个策略层用例全过。
- **LLM 用户模拟器做长程评估**：把脚本化用户换成会追问、会改口的模型（16 轮、虚拟时钟每天推进），
  角色用 4B、模拟器和抽取器用 1.7B。模拟器自身踩了三个坑并写成确定性护栏：模型自报的
  「透露了哪条信息」不可信（改成按关键词判定）、小模型会复读、探针轮会把答案说出来
  （改成固定问法）。同时发现两个链路问题：主动轮不该让用户发言（否则抢话）、
  `reasoning_effort: none` 会让 Ollama 把推理写进正文（回复 433 → 47 字符）。
- **CI 守住退化**：332 个离线单元测试 + 三套评估基线的回放比对（Python 3.11 / 3.12），
  全程不需要模型、网络和 API key。

## 简历条目（精简版，3 条，适合一页纸）

- **st-director**：给 SillyTavern 加长期记忆与编排的 OpenAI 兼容代理，~5400 行 Python 标准库零依赖，
  本地 Ollama 可跑；实现记忆抽取 / 检索注入 / 纠错面板 / 安全边界与 40 轮长程一致性评估。
- 用自建评估闭环（69 例抽取 + 18 检索 + 7 冲突 + 40 轮长程，指标可离线回放）驱动 5 个设计决定：
  4B 抽取模型反而不如 1.7B；抽取器不读助手回复以切断幻觉自强化（未落地记忆 4 → 0）；
  检索召回 0.57 → 0.81、注入噪声 170 → 1。
- 从 8 条真实对话里发现瞬时状态与身份猜测被写成长期事实（导致角色自称 chatbot），
  加确定性护栏后违禁命中 2 → 0、精确率 0.68 → 0.80；254 个单测 + 评估基线回放进 CI。

## 英文版（投外企 / 英文简历）

**st-director — Long-term memory & orchestration layer for a companion agent** (personal project, Python 3.11 stdlib only, SQLite, Ollama, SillyTavern extension)

- Built a zero-dependency OpenAI-compatible proxy (~5.4k LOC, stdlib only): streaming SSE,
  `tool_calls` passthrough, auth, upstream error classification, self-diagnosis CLI, and per-turn
  JSONL trajectory logging; SillyTavern plugs in by changing one endpoint URL.
- Implemented the full memory loop — idle-time extraction into SQLite (facts / episodes / open loops,
  idempotent, conflict-flagged, retractable), retrieval-augmented injection under a character budget
  (open loops first + IDF-weighted relevance + emotional salience + time decay), and a SillyTavern
  panel for users to edit or deny memories, with feedback linked back to turns via content hashing.
- Drove design with an evaluation harness (69 extraction cases incl. 8 real chats, 18 retrieval
  queries, 7 conflict cases, 40-turn long-horizon scenario; all replayable offline). Three
  counter-intuitive findings: a larger extractor (4B) performed worse than 1.7B; feeding the
  assistant's own reply to the extractor created a **self-reinforcing hallucination loop**
  (ungrounded memories 4 → 0 after cutting it); JSON mode cut extraction latency 47s → 5.9s.
- Fixed retrieval from "works" to "usable": expanding the query set 7 → 18 dropped hit rate
  1.00 → 0.57, exposing two structural bugs; after IDF bigram scoring, profile pinning and
  injection-time dedupe: recall 0.57 → 0.81, injected noise 170 → 1.
- Real user logs revealed transient states ("sleepy", "not drawing lately") and even
  "user is an AI" being stored as long-term facts, which made the persona claim to be a chatbot.
  Added a deterministic guard in the parser (time/state predicates demoted to episodes, identity
  guesses dropped): forbidden hits 2 → 0, precision 0.68 → 0.80, recall 0.81 → 0.79.
- 254 offline unit tests plus two evaluation baselines replayed in CI (Python 3.11/3.12),
  no model, network or API key required.

## 当前指标（qwen3:1.7b 抽取 / qwen3:4b 对话，本地 Ollama）

| 环节 | 指标 |
|---|---|
| 关系 / 情绪状态 | 10/10 方向性用例 |
| 主动行为 / 定时触达 | 12/12 策略用例 |
| 模拟器长程（16 轮，4b 角色） | 信息落地 0.67 · 探针召回 0.67 · 语言一致 1.00 · 出戏 0 · 主动指令 2 条（用上 1 条） |

| 环节 | 指标 |
|---|---|
| 抽取 · 事实（69 例） | P 0.86 / R 0.75 / F1 0.80，违禁命中 0 |
| 抽取 · 事实（合成 61 例） | P 0.86 / R 0.80 |
| 抽取 · 事实（真实 8 例） | P 1.00 / R 0.20（样本太小，只看量级） |
| 抽取 · 未闭合事件 | P 1.00 / R 0.86 / F1 0.92 |
| 安全判定 | 6/6 |
| 检索（18 查询） | 召回 0.81 · 精度 0.86 · 未闭合事件漏注入 0 |
| 冲突（7 例） | 标记 7/7 · 收敛 7/7 · 存活 7/7 |
| 长程（40 轮） | 探针召回 0.93 · 记忆捕获 0.94 · 疑似未落地记忆 0 · 出戏 0 |

## 面试追问：准备好的答案

**Q：为什么抽取器用 1.7B 而不是 4B？**
A：实测对比过。4B 在「助手编造不该抽」这 6 个负例上 6/6 假阳性——它更倾向于把上下文里出现的东西
都当成事实；1.7B 在这套提示词下更保守。抽取是「宁漏勿编」的任务，编错一条的代价远大于漏一条
（见下面的自强化问题）。所以用 `MEMORY_MODEL` 把抽取器和对话模型解耦：对话用 4B，抽取用 1.7B。

**Q：幻觉自强化是怎么回事，怎么发现的？**
A：单轮评估里，角色编造「你住在小巷子」只算一条假阳性。40 轮长程评估把它跑成后果：编造的内容被
抽取器写进记忆库 → 下一轮被注入 → 角色当成真的再用一次 → 再被抽取。修法不是加规则，而是
**物理切断**——抽取时不把助手回复喂给抽取器（`MEMORY_EXTRACT_ASSISTANT=false`），
模型物理上看不到自己编的话。

**Q：为什么把「瞬时状态不进事实」放在代码里而不是提示词里？**
A：试过写进提示词（v2.1），1.7B 直接学成「什么都不抽」，事实召回从 0.81 掉到 0.33、
偏好类 6 条全丢。结论是对小模型，负面规则要放在确定性代码里做第二道防线，提示词负责召回。
这个负面结果也写进了 `docs/memory.md`。

**Q：检索为什么不用 embedding？**
A：当前 18 个查询里漏掉的 3 个都是字面匹配抓不到的语义关联（「我工作上出了点问题」→「老板」），
这正是 embedding 该解决的。没用是因为本地 Ollama 的 embedding 模型会引入额外依赖和延迟，
而 IDF 二元组在当前规模下已经够用（召回 0.81、噪声 1）。这是明确的下一步，不是被忽略的坑。

**Q：评估集的金标准怎么保证不是「抽取器给自己打分」？**
A：合成 61 例是人写的；真实用例走 `import-real` 导出候选 → 人写金标准 → 人工复核才转正，
抽取器的输出不参与金标准。评估还按来源分开报（`real` / `synthetic`），
因为两者差距很大（合成 0.79/0.86，真实 1.00/0.20），混在一起会掩盖问题。

**Q：这套东西怎么和 Agentic RL 结合？**
A：现在的评估闭环已经具备 RL 需要的三个零件：轨迹日志（状态 + 动作）、可自动计算的奖励
（抽取 P/R、违禁命中、检索命中、冲突裁决、出戏次数）、以及可离线回放的固定场景。
下一步可以做的最小闭环是：把「抽不抽、抽什么」当动作空间，用「用户是否否认 / 是否重答」
当奖励信号，对抽取器做偏好优化；再往后是把记忆写入策略也纳入（写入哪些记忆能提高
长期一致性）。这部分目前**只停留在设计**，没有实现，简历里不要写成已做。

## 不要夸大的地方（面试官最可能追问）

| 容易说过头的地方 | 实际 | 建议话术 |
|---|---|---|
| 「真实场景准确率 XX%」 | 真实用例只有 8 条 | 「真实用例 8 条，数字只说明量级和问题的类型，统计意义要攒到 30–50 条」 |
| 「线上验证过」 | 只有本地单机、脚本化长程场景 | 「本地端到端验证 + 40 轮脚本化长程评估，没有真实用户规模测试」 |
| 「记忆面板可用」 | ST 扩展的 UI 交互没有实机验证过 | 「面板接口和反馈链路有测试，UI 交互没在浏览器里实机验证」 |
| 「RL / 训练」 | 没做 | 「评估闭环是 RL 的前置零件，RL 本身只有设计」 |
| 「多用户 / 高并发」 | 单用户、单机、SQLite | 「单用户本地部署；并发和存储不是当前瓶颈，也没测」 |
| 「模拟器评估很稳」 | 1 个 profile、16 轮、单次回放 | 「单次回放的数字，误差大；多 profile 多次跑才有区间」 |
| 「关系状态很准」 | 只验了方向（涨/降/封顶），没验数值 | 「方向性断言，没有金标准数值」 |

## 面试可以主动讲的三个新故事

1. **「主动消息是把双刃剑」**：我把打扰规则做成了可配置、可评估的策略层（12 个用例），
   而不是「到点就发」。静默时段还踩过一个时区坑——时间戳是 UTC，但「23 点别打扰」
   说的是本地时间，不换算的话国内用户会在早上 7 点收到「半夜」消息。
2. **「模拟器自己也要被评估」**：一开始我信了模型自报的 `revealed`，结果 1.7b 填的是 `"3"`；
   探针轮让模型自己发问，它把答案说了出来，指标就废了。这两处都改成了确定性判定——
   **评估工具本身出 bug，指标比没有指标更危险**。
3. **「导演 / 演员分离」**：代理不生成角色台词，只产出「该主动问什么」的指令。
   这条约束让主动行为可以在没有角色卡的场景下工作，也让「台词好不好」和「该不该说」能分开评估。

## 想把简历项目再往上推一档，按性价比排序

1. **真实评估集扩到 30–50 条**（最高性价比）：现在所有「真实 vs 合成」的结论都建立在 8 条上。
   扩到 30+ 之后，护栏、提示词、检索参数的取舍才有统计意义，面试时也能给出可信数字。
2. **模拟器 profile 扩到 3–5 个 + 多轮统计**：现在只有 1 个 profile、16 轮、单次回放，
   0.67 这种数字误差很大。多个 profile（不同人设、不同透露节奏）各跑 3 次才有区间。
3. **Ollama embeddings 做检索**：补上现在漏掉的 3 类语义关联查询，召回 0.81 有明确提升空间。
4. **关系层接 LLM 判读**：现在的信号是关键词 + 事件 valence，漏掉反讽、委婉的表达；
   可以让抽取器顺带输出一个关系信号，再和确定性规则取并集。
5. **真实送达通道**：主动消息现在只能在 ST 面板里点，没有推送 / 邮件 / IM。
6. **最小 RL 闭环**：见上面 Agentic RL 一节。
