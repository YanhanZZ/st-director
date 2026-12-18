# 在 SillyTavern 里接入 st-director

> 说明：本机没有找到 SillyTavern 安装目录，所以下面的界面路径和字段名是按 ST 常见版本的写法写的，
> 可能和你那一版有细微差别。**以 ST 里实际看到的为准**；如果对不上，把 ST 的 API 连接界面截图或
> 把 `config.yaml` 里相关段落发我，我按你的版本改这份文档。

## 装 ST 之前可以先做的事

不用等 ST 装好，先跑一遍上游兼容性预检，把「上游不认某个参数」这类问题提前暴露出来：

```bash
cd /Users/yanhan/Programs/st-director
python tools/preflight_st_shape.py --mock   # 不花钱不联网，先看报告形状
python tools/preflight_st_shape.py          # 读 .env，逐个参数打真实上游
```

ST 装好之后，用真实日志里的 `request.params` 校正这个脚本的推测形状。

## 步骤

1. 启动代理

   ```bash
   cd /Users/yanhan/Programs/st-director
   /Users/yanhan/anaconda3/bin/python -m st_director
   ```

2. 在 ST 里打开 **API 连接** 面板：

   - API 类型选 **Chat Completion**（不要选 Text Completion）
   - Chat Completion 来源选 **Custom (OpenAI-compatible)** 之类的自定义 OpenAI 兼容项
   - **API URL / Endpoint** 填：`http://127.0.0.1:8787/v1`
   - **API Key**：
     - `.env` 里 `PROXY_API_KEY` 留空 → 这里随便填（比如 `sk-local`），代理不校验
     - `PROXY_API_KEY` 设了值 → 这里必须填一模一样的值
   - **Model** 填 `st-director`（或 `MODEL_IDS` 里你配的任意一个）。下拉框能列出来就说明 `/v1/models` 通了
   - 打开 **Stream**（流式），ST 默认就是流式

3. 点 ST 的连接测试 / 直接发一条消息。

4. 确认落地：

   ```bash
   tail -f /Users/yanhan/Programs/st-director/logs/trajectory-$(date +%F).jsonl
   ```

   每发一条消息应该多一行。

## 不用 ST 先自测

```bash
# 非流式
curl -s http://127.0.0.1:8787/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"st-director","messages":[{"role":"user","content":"你好"}]}'

# 流式（注意 -N 关闭缓冲）
curl -sN http://127.0.0.1:8787/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"st-director","stream":true,"messages":[{"role":"user","content":"你好"}]}'
```

如果 `PROXY_API_KEY` 设了值，两条命令都要加 `-H 'Authorization: Bearer <你的值>'`。

## 上游是本机 Ollama

`.env`：

```
UPSTREAM_BASE_URL=http://127.0.0.1:11434/v1
UPSTREAM_API_KEY=          # Ollama 不校验，留空
MODEL_IDS=qwen3:1.7b       # 填 `ollama list` 里的模型名，直接透传
```

ST 里填 `http://127.0.0.1:8787/v1` —— ST 会在后面自己拼 `/chat/completions`
（`src/endpoints/backends/chat-completions.js` 里 `endpointUrl = ${apiUrl}/chat/completions`）。

### Ollama 特有的三个坑

**1. 上下文默认只有约 2048 token**，ST 的角色卡 + 世界书 + 历史会被**静默截断**
（实测 4 万字符的 prompt 只算了 2050 token）。代理没法补救——`options.num_ctx` 和顶层 `num_ctx`
都会被 Ollama 的 OpenAI 兼容层忽略，只能在 Ollama 侧改：

```bash
# 退出菜单栏里的 Ollama 应用，然后：
OLLAMA_CONTEXT_LENGTH=16384 ollama serve
# 或者让应用继承环境变量，再重新打开应用：
launchctl setenv OLLAMA_CONTEXT_LENGTH 16384
```

验证：`python tools/preflight_st_shape.py --only long_prompt_40k`，看「输入tok」是否远大于 2050。

**2. 思考模型会吃掉输出预算**。qwen3 这类模型把 token 花在思考上，Ollama 用的是 `reasoning` 字段
（不是 OpenAI 的 `reasoning_content`），`max_tokens` 太小时正文为空、`finish_reason=length`。
推荐解法：把 ST 的最大输出调到 **2048 以上**（或在 `.env` 里配置 `UPSTREAM_MIN_MAX_TOKENS=2048` 兜底），同时代理已默认开启空回复自动重试（`OUTPUT_EMPTY_RETRY_ENABLED=true`）。
**不要在 Ollama 上强设 `reasoning_effort: "none"` 去关思考**——实测 Ollama 对 `qwen3:4b` 设 `none` 会关闭 `<think>` 解析，导致大段内心推理直接泄进正文；仅对 vLLM 可设 `UPSTREAM_DISABLE_THINKING=true`。

**3. 非视觉模型会直接拒绝图片**。qwen3:1.7b 收到多模态 `content` 数组返回 400。要用图片得换视觉模型。

## 角色卡和预设：别用自动创建的空卡

ST 里第一次聊天会**自动创建一个空角色卡**（`default_Assistant.png`：`description` / `personality` /
`first_mes` 全是 0 字符），预设默认是英文的 `Default`。这两个加起来的结果是：
角色自称 "I'm a chatbot"、用户用中文也回英文、还会编造用户没说过的事。
症状和根因见 `docs/eval.md`「真实数据额外暴露的问题」。

一条命令生成中文陪伴角色卡 + 预设（可重复执行，不动 `settings.json`）：

```bash
python tools/make_st_persona.py --st-root /Users/yanhan/SillyTavern
```

然后在 ST 里：

1. 角色列表选 **「林夏」**（头像可能和原来一样，名字和设定是新写的）
2. API 连接 → **预设**选 **「中文陪伴」**（温度 0.7、`presence_penalty` 0.6、`max_tokens` 2048 都在预设里）
3. 模型选 **qwen3:4b**（`.env` 的 `MODEL_IDS` 里两个都有；抽取器固定用 1.7b，见 `MEMORY_MODEL`）

模型怎么选（实测）：

| | 速度 | 人设 | 问题 |
|---|---|---|---|
| qwen3:1.7b | ~10s/轮 | 会否认自己是 AI，但内容浅、容易复读 | 陪伴体验差 |
| **qwen3:4b** | ~40s/轮（思考占大头） | 中文稳定、不复读、否认 AI | 偶尔编造用户的宠物/家人，靠角色卡的防编造规则压 |

4b 是思考模型，`max_tokens` 低于 2048 会把 token 全用在思考上、正文为空；ST 会把思考过程显示成可折叠块。
不要用 `reasoning_effort: none` 去关思考——Ollama 会把推理过程直接写进正文。

## 排查

先看三个地方：ST 扩展面板顶部的 **「本轮实时诊断」** 卡片（一眼看模型、耗时、`finish_reason`、注入记忆与重试状态）、`curl http://127.0.0.1:8787/health`（代理是否活着、配置对不对）、`python -m st_director check`（解析后的配置）。代理内置了 **本机 loopback 自动绕过系统代理直连**（开 Clash 等系统代理也不会劫持本地 Ollama 报 502），每处理一轮会在 stderr 打一行摘要：
`[turn_id 前 8 位] 模型 -> 上游模型 stream=… status=… Nms`。

| 现象 | 原因 | 处理 |
|---|---|---|
| ST 报 404 | URL 写错；或上游 base 多带了 `/chat/completions` | ST 里填到 `/v1` 为止；`.env` 的 `UPSTREAM_BASE_URL` 同样到 `/v1` 为止 |
| ST 报 401 | 代理校验没过，或上游 key 无效 | 日志里 `upstream.status` 是 401 → 换 `UPSTREAM_API_KEY`；否则核对 `PROXY_API_KEY` |
| 模型下拉框是空的 | `/v1/models` 不通 | 直接手填模型名也能用 |
| 流式不出字、最后一次性蹦出来 | 中间有反向代理在缓冲 | 本机直连一般没事；代理已发 `X-Accel-Buffering: no` |
| 浏览器报 CORS | 请求没打到本代理，或 ST 里开了指向别处的 CORS proxy | 确认 URL；本代理自己带 CORS 头，不需要 ST 的 CORS proxy |
| 上游报参数错误 | ST 传了上游不认的参数（如 `stream_options`、某些 `logit_bias`） | 看日志 `request.params` 里到底发了什么，再决定是换上游还是在 `before_request` 里删掉 |

## 关于 key 的说明

- ST 里填的 key **只用于本代理的鉴权**，不会转发给上游。
- 真正打到上游的是 `.env` 里的 `UPSTREAM_API_KEY`。
- 默认只监听 `127.0.0.1`，外部访问不到。要给局域网其他设备用，改 `HOST=0.0.0.0`，
  同时**务必设置 `PROXY_API_KEY`**——否则任何人都能借你的上游 key 花钱。
