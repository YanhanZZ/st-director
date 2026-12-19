# 主动行为与定时触达

陪伴场景里，「记得你说过的事」和「到点主动问你一句」是两种完全不同的能力。
前者已经有了（记忆注入），这里做后者。

## 分工：Director 决定，角色开口

这个项目一贯的约定是**导演 / 演员分离**：代理不生成角色台词。
所以主动行为产出的是一条**导演指令**，不是台词：

```
【导演指令】现在由你主动开口，不要等对方说话。原定 2026-12-12，对方提过「周五面试」
这件事，到现在还没有结果。用你自己的语气自然地问一下进展，一句话就够，别像查户口，
也别复述这条指令本身；如果对方不想说，就此打住。
```

最终那句话有两条路：

1. **扩展面板**里点「让角色现在说」——代理按最近一次轨迹里的角色核心设定（自动过滤注入的记忆/关系/安全/防套路块及 `[Example Chat]`，保留正常思考分离与 `max_tokens=2048`）拟一稿自然台词，插进当前聊天；
2. `PROACTIVE_DRAFT=true` 时，`proactive plan` 顺手把草稿拟好，面板里直接能看到；面板顶部同时提供 **「检查到点提醒」** 与 **「立即触发（忽略冷却）」** 一键按钮，且点击面板顶部「刷新」会同步刷新主动消息区块。

## 触发源

只认**有日期的未闭合事件**（`open_loops.due`）：

| 情况 | 处理 |
|---|---|
| 今天到期 | 排一条 `open_loop_due` |
| 已经逾期 | 排一条 `open_loop_overdue`，指令里写清「已经过去 N 天」 |
| 没有日期 | 不触发——没法定时的事只能等用户自己提 |
| 还没到期 | 不触发 |

手动加提醒（不走抽取器）：

```bash
python -m st_director proactive remind "周五面试" --due 2026-12-12
```

## 打扰规则（默认偏保守）

主动消息是把双刃剑：不主动没有陪伴感，主动过头就是骚扰。

| 规则 | 默认 | 配置 |
|---|---|---|
| 静默时段 | 23:00–08:00（**本地时间**） | `PROACTIVE_QUIET_HOURS=23-8` |
| 冷却 | 12 小时 | `PROACTIVE_COOLDOWN_HOURS` |
| 用户正在聊天 | 30 分钟内有对话就不发 | `PROACTIVE_IDLE_MINUTES` |
| 单条事件最多提 | 2 次 | `PROACTIVE_MAX_NUDGES` |
| 关系紧张 | `tension ≥ 0.5` 不发 | 关系层的状态 |
| 一次一轮 | 只发一条，剩下留到下一轮 | 写死 |

时区这件事踩过一次坑：时间戳是 UTC 存的，但「23 点别打扰」「今天到期」说的都是用户本地时间。
`proactive.local()` 负责换算，`tests/test_proactive.py` 里有专门的用例守着。

## 用法

```bash
python -m st_director proactive list              # 看排队中的主动消息
python -m st_director proactive plan              # 把到点的事排成待发（受打扰规则约束）
python -m st_director proactive plan --force      # 忽略打扰规则（测试 / 手动触发）
python -m st_director proactive ack 3 sent        # 标记已发 / dismissed / snoozed
```

HTTP：`GET /proactive/pending`、`GET /proactive/state`、`POST /proactive/plan`、
`POST /proactive/ack`、`POST /proactive/draft`、`POST /proactive/reminders`。

后台轮询：`PROACTIVE_ENABLED=true` 时代理里起一个线程，默认每 60 秒查一次；仅在前台无对话进行中且满 `BACKGROUND_IDLE_SECONDS`（默认 15s）静默冷却后才执行拟稿与送达。

多角色隔离与拟稿兜底：

- `proactive_messages` 记录对应待办的 `scope`，`/proactive/pending`、`/proactive/state`、`/proactive/plan`、`/proactive/reminders` 均支持按请求头 `X-St-Director-Character` 或 `scope` 参数隔离；`draft_message()` 优先按该 `scope` 从轨迹中提取对应角色设定，避免多角色串台。
- 开启 `PROACTIVE_DRAFT=true` 时，若拟稿超时、出错或返回空串，会**暂缓送达**（绝不裸发原始 `【导演指令】` 到通知栏），并在后续空闲周期自动补拟稿成功后再送达。

## 评估

`python -m st_director eval proactive`：12 个策略层用例，不需要模型——
到点 / 逾期 / 未到期 / 无日期、五个打扰规则、一次只发一条、同一条不重复排队。
它只验「该不该发、指令对不对」，**不验台词好不好**（那需要 LLM judge，目前没有可靠的小模型 judge）。

## 真实送达通道

ST 是本地 Web 应用，**没有推送**。主动消息以前只能靠人在面板里点，或者外部脚本轮询
`/proactive/pending`——等于没有送达。现在有三条通道，都由配置开关控制，**默认全关**：

| 通道 | 配置 | 适合 |
|---|---|---|
| **webhook** | `PROACTIVE_WEBHOOK_URL` + `PROACTIVE_WEBHOOK_KIND` | ntfy / Bark / 飞书 / 钉钉 / 企业微信 / 自建 |
| **macOS 通知** | `PROACTIVE_NOTIFY_MACOS=true` | 本机桌面提醒（`osascript`） |
| **面板** | 扩展轮询（已有） | 人在电脑前时 |

```bash
# ntfy（手机装 App 就能收）
PROACTIVE_WEBHOOK_URL=https://ntfy.sh/你的topic PROACTIVE_WEBHOOK_KIND=ntfy
# Bark（iOS）
PROACTIVE_WEBHOOK_URL=https://api.day.app/你的key PROACTIVE_WEBHOOK_KIND=bark
# 本机桌面通知
PROACTIVE_NOTIFY_MACOS=true
```

手动推一次：`python -m st_director proactive deliver [--id N]`。

三条约定：

1. **送达 ≠ 角色说了**。webhook 只是「通知用户该去看看」，角色台词仍要由 ST 里的角色说。
   所以送达只写 `delivered_at` / `delivered_via`，**不改 `status`**——扩展插入聊天时才 ack `sent`。
2. **送达也算一次提醒**。`nudge_count` 把「已送达」算进去，否则同一条未闭合事件会每 12 小时
   一直推下去（`max_nudges` 永远不涨）。
3. **失败不影响主流程**。超时、没网、`osascript` 不存在——都只记一行说明。

## 扩展与代理的接口契约（活体测试）

扩展和代理是两份代码，约定对不上时**两边都不报错**：工具会被静悄悄过滤，或者面板按钮点了没反应。
`tests/test_extension_contract.py` 从 `index.js` 里自动抽出它调用的每一个端点，
起一个内存里的代理逐个真调一遍，断言不是「路由不存在」。

这个测试已经抓到过一个真 bug：扩展注册了一个「记住这件事」的工具，它 `POST /memory/facts`，
而代理**只有 GET**——模型调那个工具只会拿到 404。现在补上了 `POST /memory/facts`
（会拒绝「用户是 AI」这类身份猜测，防止自强化循环）。

## 当前边界

- 暂未做「用户没回应就自动换话题」的二次策略：同一条待办提够 `PROACTIVE_MAX_NUDGES`（默认 2 次）即停止，避免打扰。
- 扩展面板、macOS `osascript` 通知、角色自然拟稿与一键触发均已在本机实机验证通过。
