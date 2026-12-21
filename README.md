# st-director

![CI](https://github.com/YanhanZZ/st-director/actions/workflows/ci.yml/badge.svg)

给 SillyTavern 装一层**长期记忆与编排**。零第三方依赖（Python 3.11+ 纯标准库）的 OpenAI 兼容代理，负责轨迹日志、长期记忆、关系状态、主动触达、输入输出治理与可离线回放的评估闭环；角色台词仍完全交给 SillyTavern 与上游模型（导演 / 演员分离）。

```
SillyTavern（角色卡 / 聊天 UI / 工具执行）
   │  ▲
   │  └── st-extension（实时诊断条 / 健康徽标 / 一键整理与撤销 / 事实与事件纠错 / 反馈上报）
   ▼
st-director 代理（Python 3.11+ 纯标准库，默认 127.0.0.1:8787）
   ├─ 热路径前处理：KV-Cache 前缀稳定化 + Epoch 冻结压缩 → 安全边界 → 意图/工具分流 → 时间/记忆（混合 + 双时态回溯 + 预编译记忆卡）→ 关系/动作骨架抗套路注入
   ├─ 上游转发与后审核：loopback 直连 + 按模型思考控制/Ollama 模板防泄 + JSON Schema 约束解码 + SSE/tool_calls 透传 + 空回复/多轮复读/出戏/安全闭环重试
   └─ 旁路与离线闭环：无缓冲 JSONL 日志 → 前台让路空闲异步抽取 + 护栏/待办闭合 → 双时态 SQLite ← Sleep-Time 空闲预编译 + ReAct 整理 + 评估闭环
   │
   ▼
上游模型服务（Ollama / vLLM / OpenAI 兼容，Actor 只负责「怎么说」）
```

## 快速开始

```bash
cp .env.example .env                      # 配置 UPSTREAM_BASE_URL / UPSTREAM_API_KEY
python3 -m st_director                    # 默认监听 http://127.0.0.1:8787
python3 -m st_director doctor             # 自检上游、模型与配置
```

SillyTavern 接入见 [docs/st-setup.md](docs/st-setup.md)；安装配套记忆面板扩展：

```bash
./st-extension/install.sh /path/to/SillyTavern
```

运行全量离线测试（903 项，不联网、无需 key）：

```bash
python3 -m unittest discover -s tests -t . -v
```

## 核心能力

| 模块 | 做什么 | 文档 |
|---|---|---|
| **OpenAI 兼容代理** | `/v1/chat/completions`（SSE / `tool_calls` 透传）、loopback 直连、按模型思考控制与 Ollama `<think>` 防泄、`max_tokens` 保底、**KV-Cache 前缀稳定化 + Epoch 分段冻结压缩**（`CACHE_STABILIZE_PREFIX`）、前后台错峰让路、本地时间注入（`TIME_INJECT`）、JSONL 轨迹日志 | [docs/architecture.md](docs/architecture.md) |
| **长期记忆与检索** | 空闲后台抽取 + **JSON Schema 约束解码**（`MEMORY_JSON_SCHEMA`）+ 确定性护栏 + `open_loops` 自动闭合；**双时态记忆账本（Bi-Temporal）**（`valid_from`/`valid_until`/`superseded_by` + 时间点快照 + 回溯召回）；字面 + `bge-m3` 混合召回与 RAG 进阶/Rerank；多角色 `scope` 隔离 | [docs/memory.md](docs/memory.md) |
| **Sleep-Time 与面板** | **Sleep-Time Compute** 空闲期自动规则清理 + 指纹幂等预编译「核心记忆简报」（0ms 稳定注入，支持 `rule`/`llm`）；后台 ReAct 整理（`consolidate`）；ST 面板集成实时诊断、`/memory/health`、一键整理与撤销、事件归档/恢复与自动刷新 | [docs/memory.md](docs/memory.md) · [st-extension/](st-extension/) |
| **关系与主动触达** | 确定性四维关系状态机（亲近度 / 信任 / 紧张 / 情绪）；按角色 `scope` 隔离的到点提醒与自然角色拟稿（拟稿失败暂缓防裸发、空闲自动重试），带 5 条打扰门禁与 Webhook / macOS 通知 | [docs/proactive.md](docs/proactive.md) |
| **输入输出治理** | 安全红线（危机两档拦截 / 关怀、内容档位）、意图识别、工具按意图分流、A-B-A 隔轮 + **动作骨架抗套路**动态微调、出戏/多轮隔轮自复读检测与空回复兜底重试（支持流式首段缓冲重试与流尾关怀补发） | [docs/safety.md](docs/safety.md) |
| **评估与 RL 闭环** | 9 条 CI 离线回放基线（抽取 / 检索 / 冲突 / 关系 / 主动 / 出戏 / 审核 / 意图 / 工具 + 40 轮脚本化长程 + 16 轮模拟器长程）与 SEED 两阶段 RL 管线 | [docs/eval.md](docs/eval.md) · [docs/rl.md](docs/rl.md) |

## 当前评估基线（本地 Ollama `qwen3:1.7b` / 确定性规则）

| 维度 | 指标 |
|---|---|
| 记忆抽取（69 例，含 8 例真实对话） | 事实 P `0.86` / R `0.75` / F1 `0.80` · 未闭合事件 F1 `0.92` · 违禁 `0`（真实集 R `0.20`，样本量仅 8 例） |
| 记忆检索（18 查询 + 20 进阶消融） | 字面召回 `0.81` · `bge-m3` 混合 `0.90` · RAG 进阶消融 F1 `0.38 → 0.79`（`+contextual`，寒暄跳过 `100%`，幻觉违禁 `0`） |
| 真实护栏负例（34 例） | 负例拦错 `21/21 (100%)` · 正例保留 `13/13 (100%)`（覆盖本机真实否认与问句/工具噪声全链路） |
| 长程一致性 | 40 轮脚本化探针召回 `0.93`（未落地 `0` / 出戏 `0`）· 16 轮 LLM 模拟器探针 `0.67` |
| 策略与治理 | 冲突 `13/13` · 关系 `10/10` · 主动 `12/12` · 出戏 `33/33` · 输出审核 `32/32` · 意图规则层 `38/40 (95%)` · 工具路由 `23/23`（陪伴泄漏 `0`） |
| 工程覆盖 | ~22100 行纯标准库运行时 · ~13700 行测试 · **903 项离线单测** · CI 覆盖 Python 3.11 / 3.12 |

## 常用命令

| 命令 | 作用 |
|---|---|
| `python3 -m st_director [serve]` | 启动代理（默认） |
| `python3 -m st_director check` / `doctor` | 打印解析后的配置 / 自检上游与环境 |
| `python3 -m st_director explain [turn_id]` | 诊断单条轨迹失败原因 |
| `python3 -m st_director safety [test]` | 查看安全策略 / 运行内置检测样例 |
| `python3 -m st_director memory extract\|list\|conflicts\|stats\|vectors\|migrate-scope` | 记忆抽取、查看、冲突、补向量与跨角色 scope 迁移 |
| `python3 -m st_director memory feedback [--analyze] [--export PATH]` | 用户反馈统计、真实 `swipe` 归因分析与负例草案导出 |
| `python3 -m st_director memory consolidate [--mode rule\|hybrid\|react] [--dry-run]` | 离线记忆健康诊断与 ReAct / 规则整理 |
| `python3 -m st_director memory timeline [--as-of DATE]` / `sleeptime [--llm]` | 查看双时态演进时间线/快照，或手动触发 Sleep-Time 预编译记忆卡 |
| `python3 -m st_director eval all --replay tests/fixtures/eval_replay.json --check-baseline tests/fixtures/eval_baseline.json` | 离线回放并比对评估基线 |

## 配置与接口

- **配置**：全部通过环境变量或 `.env` 控制（真实环境变量优先），完整清单与默认值说明见 [.env.example](.env.example)。
- **OpenAI 接口**：`GET /health`、`GET /v1/models`、`POST /v1/chat/completions`（兼容无 `/v1` 前缀）。
- **记忆与面板接口**：`/memory/diagnostics`、`/memory/stats`、`/memory/health`、`/memory/consolidate`、`/memory/timeline`、`/memory/card`、`/memory/sleeptime`、`/memory/facts`（含 `edit`/`retract`/`restore`）、`/memory/episodes`（含 `archive`/`restore`）、`/memory/open-loops`、`/memory/conflicts`、`/memory/flagged`、`/proactive/*`、`/feedback`，详见 [docs/memory.md](docs/memory.md)。

## 深入文档

- [docs/st-setup.md](docs/st-setup.md) — SillyTavern 接入步骤
- [docs/architecture.md](docs/architecture.md) — 整体架构与分层设计
- [docs/memory.md](docs/memory.md) — 记忆数据模型、护栏、RAG 进阶与离线整理 ReAct
- [docs/safety.md](docs/safety.md) — 安全边界与内容档位策略
- [docs/proactive.md](docs/proactive.md) — 主动触达门禁与推送通道
- [docs/eval.md](docs/eval.md) — 评估集、消融实验与基线口径
- [docs/rl.md](docs/rl.md) — SEED 两阶段 Agentic RL 管线
- [docs/trajectory-schema.md](docs/trajectory-schema.md) — 轨迹日志 JSONL 字段说明

## 许可

主仓库采用 **MIT** 许可；[st-extension/](st-extension/) 为 SillyTavern 插件，单独采用 **AGPL-3.0** 许可（见 `st-extension/LICENSE`）。
