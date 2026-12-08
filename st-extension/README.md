# st-director 记忆面板（SillyTavern 扩展）

让用户在 SillyTavern 里**看见并纠正**长期记忆，同时把用户反馈（重答 / 编辑 / 删除）上报给代理。

> 这个目录是插进 SillyTavern 的扩展，按 **AGPL-3.0** 许可（和 ST 一致，见同目录 `LICENSE`）。
> 仓库其余部分是 MIT。两者许可不同，所以分开放。

## 装法

```bash
./st-extension/install.sh /path/to/SillyTavern
# 或者手动复制：
cp -r st-extension /path/to/SillyTavern/public/scripts/extensions/third-party/st-director
```

然后刷新 ST 页面，在「扩展」设置里找 **st-director 记忆面板**。

## 面板能做什么

| 区块 | 操作 |
|---|---|
| 还没完成的事 | 标记「已完成」/「不用管了」 |
| 长期记忆 | 改写、否认（「这不是真的」→ 之后不再注入） |
| 待裁决的冲突 | 采信较新的 / 采信较旧的 / 两条都留 / 两条都不对 |
| 被标记的回复 | 看输出侧审核标记过的回复（出戏 / 越界 / 安全闭环没闭上） |
| 开关 | 是否上报重答（swipe）/ 编辑 / 删除 |

面板顶部的状态行显示 `事实 N（已否认 M）· 未闭合 K · 冲突 J`。

### 裁决冲突

抽取器发现两条记忆互相矛盾时不会自动覆盖，而是记一条冲突。面板里按时间排好、
标出「较新 / 较旧」，然后四个按钮：

| 按钮 | 效果 | 什么时候用 |
|---|---|---|
| 采信较新的 | 较旧的那条撤回 | 用户改口了 |
| 采信较旧的 | 较新的那条撤回 | 新抽错了 |
| 两条都留 | 都不动 | 这个属性本来就允许多个值 |
| 两条都不对 | 都撤回 | 这条属性整个记错了 |

**裁决会同时处理两边的事实**，不只是把冲突标记成已解决——不然两条矛盾的记忆
还在库里，下次抽取又撞出新的冲突。撤回走的是和「这不是真的」同一条路径，
所以 provenance 也留着。

人工拍过板的冲突不会被后台的自动逻辑推翻。

## 反馈是怎么关联到具体轮次的

ST 的浏览器拿不到我们代理的响应头（请求是 ST 后端发的），所以用**助手回复正文的 sha1** 当关联键：
扩展把当前助手消息的正文发到 `POST /feedback`，代理在最近的轨迹记录里找 `response.content` 哈希一致的那一轮。

已知局限：**删除**事件发生时消息已经没了，拿不到正文，所以这类反馈 `turn_id` 是 `null`，
只保留「用户删了一条」这个事实。

## 主动消息

面板顶部多了一个「主动消息（到点的事）」区块，默认每分钟轮询一次 `/proactive/pending`：

| 按钮 | 行为 |
|---|---|
| 让角色现在说 | 让代理按最近一次轨迹里的角色设定拟一稿，插进当前聊天并落盘，然后标记 `sent` |
| 稍后 | 标记 `snoozed` |
| 忽略 | 标记 `dismissed`（这条未闭合事件算提过一次） |

插入聊天失败（ST 版本差异）时退化成「把草稿复制到剪贴板」，不会卡住。
策略和打扰规则见 [docs/proactive.md](../docs/proactive.md)。

## 工具

扩展注册了两个工具（`ToolManager.registerFunctionTool`）：

| 工具 | 什么时候用 | always 标记 |
|---|---|---|
| `st_get_weather` | 用户明确问天气时 | ❌ 只在提问/命令类意图下开放 |
| `st_remember` | 用户顺口说了件值得记的事 | ✅ 任何意图下都开放 |

**工具的注册和执行都在 ST 那边**，代理只做分流：按意图决定这一轮把哪些工具
发给模型。`always` 标记的作用是——用户在倾诉时也会顺口说「我最近戒咖啡了」，
这种话该记下来，所以 `st_remember` 在陪伴类意图下也留着。

分流规则见 [docs/architecture.md](../docs/architecture.md)。

## 我没法替你验证的部分

写这个扩展的环境里没有浏览器，所以**面板的 UI 交互没有实机验证过**——只做了三件事：

- `node --check` 确认 JS 语法（按 ES module 解析）
- 工具注册对照 ST 的 `tool-calling.js` 核对了 import 路径和调用签名
- 对照 ST 源码核对了相对导入路径（`../../../extensions.js`、`../../../../script.js`）
- 用 curl 逐个调过它会用到的接口（`/memory/stats`、`/memory/facts`、`/memory/open-loops`、
  `/memory/conflicts`、`/memory/facts/<id>/retract`、`/memory/open-loops/<id>/close`、
  `/memory/conflicts/<id>/resolve`、`/memory/conflicts/<id>/reopen`、
  `/memory/flagged`、`/feedback`）

装上之后如果面板没出现或报导入错误，把浏览器控制台的报错发我。
