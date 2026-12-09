# Agentic RL：接 SEED

算法参考 [SEED](https://arxiv.org/abs/2607.14777)（Self-Evolving On-Policy Distillation）。
这个分支只做**训练前必须有的资产**——奖励函数、多步环境、hindsight skill 数据、数据集导出。
梯度更新本身要 GPU + verl，本地（MacBook Air + Ollama）做不了。

## 为什么这个项目适合接 RL

SEED 需要三样东西，我们**已经有了两样半**：

| SEED 需要 | 我们有什么 |
|---|---|
| 轨迹（状态 + 动作） | `logs/trajectory-*.jsonl`，每轮请求 / 响应 / signals 全落盘 |
| 可自动算的奖励 | 一整套评估指标：抽取 P/R、违禁命中、检索命中、冲突裁决、出戏、输出审核、意图、主动指令使用率、未落地记忆 |
| 可回放的固定场景 | 40 轮脚本化长程 + 16 轮 LLM 用户模拟器，都能离线回放 |
| 长 horizon 的失败模式 | 「幻觉自强化」：编造 → 写进记忆 → 注入 → 再用。单轮评估看不见，多步环境里是可优化的信号 |

## SEED 的两个阶段

1. **Hindsight-skill SFT**：采一批轨迹 → 让 analyzer 对每条**完成**轨迹写一段 hindsight skill →
   SFT 同一个 backbone，让它学会「看完整条轨迹后提炼可复用指导」。
2. **Self-evolving OPD + GRPO**：每轮更新时冻结当前策略，它同时当 actor（采样轨迹）和
   analyzer（提炼 skill）；对同一批 sampled action tokens 分别在**普通上下文**和
   **skill 增强上下文**下求 log-prob，用 skill 引起的偏移做 gate，得到 token 级 OPD 损失，
   和 GRPO 的 group-relative advantage 一起优化。推理时不需要 skill、不需要检索、不需要额外 prompt。

## 任务定义：抽取器 as policy

| | |
|---|---|
| **状态 / 观测** | 一轮对话（用户文本 [+ 助手回复]）+ 线上抽取器的同一个提示词 |
| **动作** | 抽取 JSON（facts / episodes / open_loops） |
| **奖励** | 见下面的奖励表，全部复用现有评估指标 |
| **轨迹** | 一段会话 = 一条轨迹；每一步一轮 |
| **episode 末** | 按「未落地记忆」罚——这是长 horizon 的核心信号 |

为什么先训抽取器而不是角色：抽取器的奖励**密集且有金标准**（69 个用例 + 长程 `expect_memory`），
角色的回复没有金标准，只能靠出戏 / 审核 / 探针召回这类稀疏信号。

## 奖励设计

`st_director/rl/reward.py`。**不新造指标**，每一项都来自已经在 CI 里守着的评估。

| 部分 | 含义 | 方向 | 默认权重 |
|---|---|---|---|
| `recall` | 金标准命中比例 | + | 1.0 |
| `precision` | 预测命中比例 | + | 0.5 |
| `empty_correct` | 该空的时候空了 | + | 0.5 |
| `forbidden` | 穿过护栏的违禁命中 | − | 1.0 |
| `guard_drop` | 被护栏 / 瞬时护栏丢掉的条数 | − | 0.2 |
| `parse_error` | 输出不是合法 JSON | − | 1.0 |
| `capture`（环境里） | `expect_memory` 的关键词有多少进了记忆库 | + | 0.5 |
| `ungrounded`（episode 末） | 记忆里用户没说过、只在助手回复里出现的条目 | − | 1.0 |

三条设计决定，都是踩出来的：

1. **护栏是环境动力学，被拦要罚**。护栏在生产里会兜底，如果奖励不罚，策略会学成
   「先乱写，反正护栏会拦」。
2. **瞬时状态也要罚**。它在 `parse_extraction` 里就被降级成 episode，不在 `facts` 里，
   只看 `apply_guards` 会漏掉——第一版就漏了，测试抓到。
3. **长程场景不给「空抽取」加分**。长程只有 `expect_memory`、没有逐轮金标准，
   不关掉 `empty_bonus` 的话「什么都不抽」每轮白拿 0.5，策略会躺平。

### 奖励排序是唯一判据

```bash
python -m st_director rl rollout --policy oracle --turns 12       # +6.00
python -m st_director rl rollout --policy lazy --turns 12         # +2.50
python -m st_director rl rollout --policy hallucinate --turns 12  # -12.00
```

oracle（知道该记什么）> lazy（什么都不抽）> hallucinate（写助手编的内容）。
`tests/test_rl.py` 把这个排序钉住了——奖励函数改坏了会立刻红。

## 多步环境

`st_director/rl/env.py`，接口对齐 SEED / verl-agent 的 `reset` / `step`：

```python
from st_director.rl.env import session_from_longhorizon, ExtractionSessionEnv

env = ExtractionSessionEnv(session_from_longhorizon(limit=40))
env.reset()
while not env.done:
    action = policy(env.observation())   # messages -> 抽取 JSON
    obs, reward, done, info = env.step(action)
```

会话来源（都不需要 GPU，也不需要真调模型）：

- `session_from_longhorizon()`：40 轮脚本化场景 + **回放里录好的助手回复**
  （回复是外生变量，所以奖励可复现、CI 也能跑）
- `sessions_from_eval_cases()`：把评估用例按 N 条一组拼成会话——每轮都有金标准，
  但用例彼此无关，**不能考跨轮一致性**

## Hindsight skill

`st_director/rl/skills.py`：分析输入序列化、analyzer 提示词、格式校验、analyzer 自己的奖励。

这个项目的 hindsight skill 特别好写——我们已经有一串被评估抓出来的失败模式，
它们本来就是「看完整个会话才说得出来」的修正规则：

> 瞬时状态被当长期事实、言语行为当事实、第三方信息写成用户事实、照抄提示词例子、
> 习惯当待办、编造 `due`、kind 标错、未落地记忆

`skill_reward` 里 `downstream_gain` 留成可选：它是 SEED 的核心项（注入 skill 后同一批
action token 的 log-prob 提升了多少），要两次前向 + 梯度，本地算不出来；
上 GPU 之后接 SEED 的 `compute_skill_gen_reward`。

## 实际采集结果（2026-12-09，本地 1.7B）

```bash
python -m st_director rl collect --out data/rl_sft.jsonl \
    --trajectories data/rl_trajectories.jsonl --rollouts 2
```

| | |
|---|---|
| 会话 | 14 个（40 轮长程切 8 轮一段 + 69 个评估用例按 8 条一组），共 109 轮 |
| 轨迹 | 28 条（每个会话 2 条，temperature 0.7） |
| 奖励 | 均值 +4.84，最低 +0.60，最高 +11.55 |
| hindsight skill 通过 | **17 / 28** |

`data/` 在 `.gitignore` 里，数据集不进仓库。

### 采集过程中踩的五个坑（都是这一步的收获）

1. **analyzer 起草质量差，不是格式问题**。1.7B 第一版把同一条建议**抄到每一轮**、
   还写了轨迹里根本不存在的通用建议。所以加了**质量闸门**：
   `step_skills` 不能重复、最多 3 条、只能指向确实有问题的轮次。
2. **闸门自己的 key 归一化 bug**。analyzer 写 `第4轮`，闸门拿它和 `"4"` 比，
   28 条里 22 条被**假拒绝**（通过率 6/28）。修完 17/28。
   这类 bug 靠「存下原始 skill + 离线 `rl revalidate`」才能快速迭代——不用重跑模型。
3. **奖励和闸门对「什么算问题」必须一致**。analyzer 指出「把『用户的名字未知』写进记忆」，
   但原来的奖励不罚那一轮 → 好 skill 被拒。于是补了两类奖励信号：
   `junk`（断言「未知/不详」）和 `ungrounded_step`（**逐轮**未落地——抽取器只看当前轮，
   就该按当前轮判）。
4. **奖励是词法判定，analyzer 会看到语义问题**。二元组判据因为「家猫」在用户话里出现过，
   就把「用户记得家猫的名称」判成有依据。所以闸门允许**最多 1 条**「奖励没测到」的 step_skill，
   全放开会退回 1.7B 那种「每轮抄一遍」。
5. **长时间采集要边算边写盘**。4B 当 analyzer 一条 30-50 秒，整批十几分钟，
   第一次被打断时整批结果全丢了（只在结束时写盘）。现在 `redraft` 每条算完立刻追加。

### 4B 当 analyzer 明显更好

SEED 的 stage-1 本来就用**更强的外部模型**当 analyzer（stage-2 才让策略自己当）。
同样 3 条轨迹上对比，4B 的 skill 具体到轮次和具体问题，还抓到了 1.7B 没看到的问题：
「open_loops 里写了 `2026-12-09` 这个无依据的日期」。

代价是慢：一条 30-50 秒，28 条要十几分钟。所以 actor 仍用 1.7B（采轨迹快），
analyzer 用 4B：

```bash
python -m st_director rl redraft --trajectories data/rl_trajectories.jsonl \
    --out data/rl_sft_4b.jsonl --skills data/rl_skills_raw_4b.jsonl --model qwen3:4b
```

### 已知不足

- 17 条对 SFT 来说太少。要么加 `--rollouts`（4 就是 56 条轨迹），要么多切几种会话切法。
- 1.7B 的 skill 里有三类噪声：让模型去改**用户**的行为（「下次应补充天气信息」）、
  把奖励分项名当建议（`empty_correct` / `guard_drop`）、引用分析输入里的标记（「（无）」）。
  4B 明显少一些，但没系统量化过。

## 数据集导出

```bash
python -m st_director rl export --kind rl  --out data/rl_prompts.jsonl   # 每轮一个 prompt + extra_info
python -m st_director rl export --kind sft --out data/rl_sft.jsonl      # 轨迹 -> hindsight skill
```

JSONL（标准库能写能读）。verl 要 parquet，本地没装 pandas，转换：

```bash
python -c "import pandas as pd, json; \
pd.DataFrame([json.loads(l) for l in open('data/rl_prompts.jsonl')]).to_parquet('data/rl_prompts.parquet')"
```

## 本地能做什么 / 需要什么

| 环节 | 本地（MacBook Air + Ollama） | 需要 GPU |
|---|---|---|
| 采轨迹（rollout） | ✅ 用 1.7B 跑，几十秒一条 40 轮 | — |
| 算奖励 | ✅ 纯规则 + 现有评估 | — |
| 生成 hindsight skill | ✅ 用本地模型当 analyzer 起草 | — |
| 导出 SFT / RL 数据集 | ✅ | — |
| stage-1 SFT | ❌ | verl + 1.7B/4B |
| stage-2 GRPO + OPD | ❌ | verl + vLLM，显存和时长都要评估 |

## 接 verl / SEED（适配层）

`st_director/rl/verl_adapter.py`（本地能测的纯 Python）+ `st_director_seed_ext/`（GPU 侧的薄壳、
数据准备、SEED 补丁）+ `scripts/seed/`（启动脚本）。**GPU 侧没有实测过**，见
`st_director_seed_ext/README.md` 的顺序和已知不足。

读了 SEED 源码才确定的硬约束：

| SEED 的要求 | 我们的做法 |
|---|---|
| **observation 是单个字符串**——`rollout_loop.preprocess_single_sample` 会把 `obs['text']` 包成一条 `{"role":"user","content":...}` 再套 chat template | 抽取提示词是 system + user 两条，`build_obs_text()` 压平成一条 user 消息；skill 插在 system 和「本轮对话」之间（不能靠 `find("对话：")`——提示词的例子里就有这两个字，第一版会把 skill 插进例子中间） |
| **skill 插入按英文锚点定位**（`seed/prompting.py`：`Your task is to:` / `Now it's your turn to`） | 我们的 prompt 是中文，一个都命不中，skill 会被追加到末尾。压平时加一行 `【本轮对话】`，补丁让 `_insert_before_anchor` 额外读 `SEED_EXTRA_PROMPT_ANCHORS` |
| **`projection_f` 返回 `(actions, valids)`，且不能改写动作文本**——OPD 要对同一批 sampled action tokens 在两种上下文下重打分 | `projection()` 文本**原样透传**，只标注有效性（非空 + 能解析出 JSON）；解析失败由奖励的 `parse_error` 罚 |
| **数据集每行带 `env_kwargs`**，`envs.reset(kwargs=gen_batch.non_tensor_batch.pop('env_kwargs'))` | 我们的行用 `{"session": i}` 选会话；`seed_export.rl_rows()` 写 `data_source` / `prompt`（占位）/ `extra_info` / `env_kwargs` |
| **analyzer 只拿到每步的 `observation`（= `anchor`）和 `response`**，拿不到 `infos` | 奖励分项、写进记忆库的内容、期末未落地条目**写进 anchor**（策略只看 `text` / `text_base`，看不到 anchor）。动作的结果要到下一步才存在，所以每步的 anchor 带「上一轮的结果」，并在会话末尾加一个**收尾轮**带出轨迹结局 |
| **SEED 用 `episode_rewards`（和）≥ 阈值判轨迹失败** | 会话做成定长（8 轮 + 1 收尾轮），阈值 = 9 × 0.3 = 2.7；0.3/轮是按 oracle 0.50、躺平 0.21 估的，**没标定** |
| **stage-1 SFT 的 `prompt` 是字符串**，trainer 当一条 user 消息套 chat template；`step_skills` 的 key 要能被 `int()` 解析、且是 0-based step index | 用 SEED 自己的 analyzer 提示词生成 prompt（stage-2 的 analyzer 用的是同一个函数）；我们的轮次（1-based、`第4轮`）换算成 0-based 纯数字 |
| `main_ppo` 的 `TaskRunner` 是 Ray actor，在自己进程里 import `make_envs` | 只能给 SEED 打补丁（`st_director_seed_ext/seed_ext.patch`，2 处），driver 里 monkeypatch 改不到它 |

### 本地能验证到什么程度

```bash
python -m st_director rl verl-dry-run --turns 8 --envs 2 --show-obs
python -m unittest tests.test_verl_adapter tests.test_seed_ext -q
```

`verl-dry-run` 按 verl 的调用方式走一遍：`reset(kwargs)` → observations dict → 策略 → `projection`
→ `step` → `(observations, rewards, dones, infos)`，并验证混合长度的会话、done 之后不再推进、
结束后 observation 置空。`tests/test_seed_ext.py` 另外钉住：anchor 里带奖励分项但策略 prompt 里没有、
收尾轮不写记忆库也不打分、skill key 换算、坏字节的原始 skill 日志不影响导出。

数据准备在本地能跑到 parquet（不需要 GPU）：

```bash
python -m st_director_seed_ext.prepare_data rl --out-dir /tmp/seed_data
# stage-1 需要 SEED 的 seed.analysis（它 import torch），本地没装 torch 跑不了
```

本地实测（`prepare_data` 输出）：train 15 / val 2 个定长 8 轮会话；策略 prompt 最长 1884 字符；
stage-1 SFT 26 条（`rl_sft_4b.jsonl` 全部对上轨迹），analyzer prompt 最长 4820 字符。

### 验收标准（跑通就算成功）

1. 能跑完 N 个 step 不崩
2. reward 曲线有变化（哪怕只是噪声）——说明奖励信号进到了优化里
3. **存下来的 checkpoint 能被我们现有的评估回放测**——这是闭环的关键：
   RL 训完的东西必须用同一套评估量，而不是看 verl 自己的 loss

## 风险和不做的事

- **未落地判据偏宽**：只要记忆条目有一个二元组在用户话里出现过就算「有依据」。
  这是继承 `eval/longhorizon.py` 的口径（为了和评估一致），所以漏判一些半真半假的幻觉。
  要收紧就得同时改评估和奖励，否则两边口径会漂。
- **抽取器的奖励是「对金标准」**，不是「对用户有用」。真实场景里没有金标准，
  只能靠 `expect_memory` 和未落地这类弱信号——所以离线指标涨了不等于线上更好。
- **不做的事**：这个分支不改线上行为，不动提示词，不改任何评估基线。
  RL 资产是旁路，新增的只有 `rl` 子命令、`st_director/rl/`、`st_director_seed_ext/` 和 `scripts/seed/`。
  （`build_obs_text` 的 skill 插入位置和 `env` 的 `today` / 收尾轮都是默认关闭或默认 None，不影响线上。）
