#!/usr/bin/env python3
"""ST 形状兼容性预检。

SillyTavern 发给 OpenAI 兼容接口的请求体，比我们自己的测试复杂得多：
角色卡 + 世界书拼出来的超长 system prompt、stream_options、tools、多模态 content 数组，
还有一些 OpenAI 官方接口并不认的采样参数（top_k / repetition_penalty / min_p ...）。
上游一旦不认其中某个就会直接 400，在 ST 里表现为「消息发不出去」。

这个脚本按 ST 常见版本的请求形状，逐个参数打一遍真实上游，回答三个问题：
  1. 基础链路（流式 / 非流式）通不通
  2. 哪些参数会被上游拒绝
  3. 我们的代理有没有把每一轮都记进日志

形状是按 ST 常见版本**推测**的，不能替代真实 ST —— 真正的确认要看 ST 装好后
日志里的 request.params。这个脚本的价值是提前暴露「上游不认某个参数」。

用法：
    python tools/preflight_st_shape.py                    # 打真实上游（读 .env）
    python tools/preflight_st_shape.py --mock             # 打本地假上游，不花钱不联网
    python tools/preflight_st_shape.py --only baseline_stream,tools_auto
    python tools/preflight_st_shape.py --skip multimodal_image,long_prompt_40k
    python tools/preflight_st_shape.py --json report.json
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from st_director.config import load_config  # noqa: E402

TINY_PNG = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg=="
)

CHARACTER_CARD = """You are roleplaying as 林夏, a 26-year-old illustrator living in a small rented flat.
Personality: warm, slightly sarcastic, easily distracted, hates small talk but loves deep conversations.
Speaking style: short sentences, often trails off, uses 「……」 when embarrassed.
Stay in character at all times. Never mention that you are an AI.
"""

WORLD_INFO = """[World Info: 城市设定] 故事发生在一座常年阴雨的海边城市「临港」。
[World Info: 咖啡馆] 角色常去的咖啡馆叫「半盏」，老板是个话少的老人。
[World Info: 天气] 最近一周都在下雨，气温 12 度左右。
"""

# 上游报错里出现这些词时，给出对应的处理建议
SUGGESTIONS = [
    ("stream_options", "上游不认 stream_options → 在 director.before_request 里删掉这个字段"),
    ("logit_bias", "上游不认 logit_bias → 在 before_request 里删掉"),
    ("top_k", "上游不认 top_k（OpenAI 官方接口没有这个参数）→ 在 before_request 里删掉"),
    ("repetition_penalty", "上游不认 repetition_penalty → 在 before_request 里删掉"),
    ("min_p", "上游不认 min_p → 在 before_request 里删掉"),
    ("seed", "上游不认 seed → 在 before_request 里删掉"),
    ("max_completion_tokens", "上游要 max_completion_tokens 而不是 max_tokens（o1/o3 类推理模型）→ 在 before_request 里改名"),
    ("max_tokens", "上游不接受 max_tokens → 换成 max_completion_tokens，或在 before_request 里删掉"),
    ("tool", "上游不支持 function calling → 关掉 ST 的工具调用，或换模型"),
    ("image", "上游不支持视觉输入 → 换视觉模型，或在 before_request 里剥掉图片"),
    ("context", "上游上下文长度不够 → 减少注入的记忆 / 世界书，或换长上下文模型"),
    ("api key", "key 无效或没配 → 检查 .env 里的 UPSTREAM_API_KEY"),
    ("model not found", "模型名不对 → 检查 MODEL_MAP / UPSTREAM_MODEL，以及 Ollama 里是否 pull 过"),
    ("unknown model", "模型名不对 → 检查 MODEL_MAP / UPSTREAM_MODEL，以及 Ollama 里是否 pull 过"),
    ("does not exist", "模型名不对 → 检查 MODEL_MAP / UPSTREAM_MODEL，以及 Ollama 里是否 pull 过"),
]


@dataclass
class Probe:
    name: str
    title: str
    body: dict
    stream: bool
    required: bool
    note: str = ""


def long_prompt(target_chars: int) -> str:
    """拼一段接近 ST「角色卡 + 世界书」体积的 system prompt。"""
    filler = (
        "【世界书条目】临港是一座常年阴雨的海边城市，街道狭窄，屋檐下挂满晾不干的衣服。"
        "城里有三家旧书店、一家只在夜里开门的面摊，以及一条据说会通向海边的旧铁路。"
    )
    parts = [CHARACTER_CARD, WORLD_INFO]
    total = sum(len(p) for p in parts)
    while total < target_chars:
        parts.append(filler)
        total += len(filler)
    return "\n".join(parts)


def build_probes(model: str, mock: bool) -> list[Probe]:
    short_system = "You are a helpful assistant."
    ask = "用一句话介绍你自己。"
    base_messages = [
        {"role": "system", "content": short_system},
        {"role": "user", "content": ask},
    ]

    def simple(**extra) -> dict:
        body = {"model": model, "messages": base_messages, "max_tokens": 16}
        body.update(extra)
        return body

    st_messages = [
        {"role": "system", "content": CHARACTER_CARD},
        {"role": "system", "content": WORLD_INFO},
        {"role": "user", "content": "你好，今天过得怎么样？"},
        {"role": "assistant", "content": "还行，刚忙完手头的事。"},
        {"role": "user", "content": "那正好，陪我聊两句。"},
    ]

    tool_question = "tool:weather" if mock else "北京今天天气怎么样？"
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "查询某个城市的天气",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]

    return [
        Probe("baseline_non_stream", "最小非流式", simple(temperature=0.7), False, True),
        Probe("baseline_stream", "最小流式", simple(temperature=0.7, stream=True), True, True),
        Probe(
            "st_full_chat",
            "ST 典型完整请求",
            {
                "model": model,
                "messages": st_messages,
                "temperature": 0.9,
                "top_p": 0.95,
                "max_tokens": 300,
                "presence_penalty": 0.1,
                "frequency_penalty": 0.1,
                "stop": ["\nUser:", "\n你："],
                "stream": True,
            },
            True,
            True,
            "角色卡 + 世界书 + 多轮历史 + 常用采样参数",
        ),
        Probe(
            "stream_options",
            "stream_options",
            simple(stream=True, stream_options={"include_usage": True}),
            True,
            True,
            "较新的 ST 版本会带；不少兼容上游不认",
        ),
        Probe(
            "tools_auto",
            "tools + tool_choice",
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": short_system},
                    {"role": "user", "content": tool_question},
                ],
                "tools": tools,
                "tool_choice": "auto",
                "max_tokens": 64,
                "stream": True,
            },
            True,
            False,
            "上游不支持 function calling 时会 400",
        ),
        Probe(
            "multimodal_image",
            "多模态 content 数组",
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": short_system},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "这张图里有什么？"},
                            {"type": "image_url", "image_url": {"url": TINY_PNG}},
                        ],
                    },
                ],
                "max_tokens": 32,
            },
            False,
            False,
            "1x1 像素 PNG；非视觉模型会拒绝",
        ),
        Probe(
            "long_prompt_40k",
            "4 万字符 system prompt",
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": long_prompt(40_000)},
                    {"role": "user", "content": "你好"},
                ],
                "max_tokens": 32,
            },
            False,
            False,
            "约 1 万 token 输入，用来探上下文上限",
        ),
        Probe("extra_top_k", "额外参数 top_k", simple(top_k=40), False, False),
        Probe("extra_repetition_penalty", "额外参数 repetition_penalty", simple(repetition_penalty=1.05), False, False),
        Probe("extra_min_p", "额外参数 min_p", simple(min_p=0.05), False, False),
        Probe("extra_logit_bias", "额外参数 logit_bias", simple(logit_bias={"50256": -100}), False, False),
        Probe("extra_seed", "额外参数 seed", simple(seed=42), False, False),
    ]


# ---------- 代理 / 假上游的生命周期 ----------


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def health_ok(base: str) -> bool:
    try:
        with urllib.request.urlopen(base + "/health", timeout=2) as resp:
            return resp.status == 200
    except Exception:
        return False


def wait_ok(base: str, timeout: float = 15.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if health_ok(base):
            return
        time.sleep(0.15)
    raise RuntimeError(f"代理没有在 {timeout:.0f}s 内就绪：{base}")


def spawn(args: list[str], env: dict) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, *args],
        cwd=str(ROOT),
        env={**os.environ, **env},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def wait_records(log_dir: Path, target: int, timeout: float = 5.0) -> int:
    """流式请求的日志是在响应发完之后才落盘的，给它一点时间。"""
    deadline = time.time() + timeout
    count = count_records(log_dir)
    while count < target and time.time() < deadline:
        time.sleep(0.1)
        count = count_records(log_dir)
    return count


def count_records(log_dir: Path) -> int:
    total = 0
    for path in log_dir.glob("*.jsonl"):
        try:
            total += sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        except OSError:
            pass
    return total


# ---------- 发请求 ----------


def extract_error(raw: bytes) -> str:
    text = raw.decode("utf-8", "replace")
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return text[:300]
    error = obj.get("error") if isinstance(obj, dict) else None
    if isinstance(error, dict):
        return str(error.get("message") or error)[:300]
    return text[:300]


def run_probe(base: str, probe: Probe, proxy_key: str, timeout: float) -> dict:
    result = {
        "name": probe.name,
        "title": probe.title,
        "required": probe.required,
        "stream": probe.stream,
        "note": probe.note,
        "status": None,
        "ttfb_ms": None,
        "total_ms": None,
        "content_chars": 0,
        "reasoning_chars": 0,
        "prompt_tokens": None,
        "finish_reason": None,
        "usage": None,
        "tool_calls": 0,
        "sse_chunks": 0,
        "error": None,
    }
    payload = json.dumps(probe.body, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(base + "/v1/chat/completions", data=payload, method="POST")
    request.add_header("Content-Type", "application/json")
    request.add_header("X-St-Director-Source", "preflight")
    if proxy_key:
        request.add_header("Authorization", f"Bearer {proxy_key}")

    started = time.time()
    try:
        resp = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as err:
        with err:
            result["status"] = err.code
            result["error"] = extract_error(err.read())
        result["total_ms"] = int((time.time() - started) * 1000)
        return result
    except Exception as err:
        result["error"] = f"{type(err).__name__}: {err}"
        result["total_ms"] = int((time.time() - started) * 1000)
        return result

    result["status"] = resp.status
    try:
        if probe.stream:
            content = ""
            reasoning = ""
            tool_indexes: set[int] = set()
            for raw_line in resp:
                line = raw_line.strip()
                if result["ttfb_ms"] is None:
                    result["ttfb_ms"] = int((time.time() - started) * 1000)
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    continue
                try:
                    obj = json.loads(data.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                result["sse_chunks"] += 1
                if obj.get("usage"):
                    result["usage"] = obj["usage"]
                choices = obj.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason"):
                    result["finish_reason"] = choice["finish_reason"]
                delta = choice.get("delta") or {}
                if isinstance(delta.get("content"), str):
                    content += delta["content"]
                for key in ("reasoning_content", "reasoning"):
                    if isinstance(delta.get(key), str):
                        reasoning += delta[key]
                for call in delta.get("tool_calls") or []:
                    tool_indexes.add(call.get("index", 0))
            result["tool_calls"] = len(tool_indexes)
            result["content_chars"] = len(content)
            result["reasoning_chars"] = len(reasoning)
        else:
            raw = resp.read()
            obj = json.loads(raw.decode("utf-8"))
            choices = obj.get("choices") or []
            if choices:
                message = choices[0].get("message") or {}
                result["content_chars"] = len(message.get("content") or "")
                result["reasoning_chars"] = len(
                    message.get("reasoning_content") or message.get("reasoning") or ""
                )
                result["finish_reason"] = choices[0].get("finish_reason")
                result["tool_calls"] = len(message.get("tool_calls") or [])
            result["usage"] = obj.get("usage")
            if isinstance(result["usage"], dict):
                result["prompt_tokens"] = result["usage"].get("prompt_tokens")
    except Exception as err:
        result["error"] = f"解析响应失败 {type(err).__name__}: {err}"
    finally:
        resp.close()

    result["total_ms"] = int((time.time() - started) * 1000)
    if result["prompt_tokens"] is None and isinstance(result["usage"], dict):
        result["prompt_tokens"] = result["usage"].get("prompt_tokens")
    return result


def suggestions_for(result: dict) -> list[str]:
    haystack = f"{result['name']} {result['error'] or ''}".lower()
    out = []
    for keyword, advice in SUGGESTIONS:
        if keyword.lower() in haystack:
            out.append(advice)
    return out


# ---------- 报告 ----------


def print_report(results: list[dict], before: int, after: int, base: str, upstream: str) -> None:
    print()
    print(f"{'探针':<28}{'状态':>6}{'耗时':>9}{'首字':>8}{'内容':>7}{'思考':>7}{'输入tok':>9}  结论")
    print("-" * 78)
    for r in results:
        status = "-" if r["status"] is None else str(r["status"])
        total = "-" if r["total_ms"] is None else f"{r['total_ms']}ms"
        ttfb = "-" if r["ttfb_ms"] is None else f"{r['ttfb_ms']}ms"
        if r["error"]:
            verdict = "✗ " + (r["error"].splitlines()[0][:40])
        elif r["status"] == 200:
            bits = [f"finish={r['finish_reason']}"]
            if r["tool_calls"]:
                bits.append(f"tool_calls={r['tool_calls']}")
            if r["stream"]:
                bits.append(f"sse={r['sse_chunks']}")
            if r["content_chars"] == 0 and r["reasoning_chars"] > 0:
                bits.append("⚠ 正文为空：思考吃掉了 max_tokens")
            verdict = "✓ " + " ".join(bits)
        else:
            verdict = "✗"
        ptok = "-" if r["prompt_tokens"] is None else str(r["prompt_tokens"])
        print(
            f"{r['name']:<28}{status:>6}{total:>9}{ttfb:>8}"
            f"{r['content_chars']:>7}{r['reasoning_chars']:>7}{ptok:>9}  {verdict}"
        )

    required = [r for r in results if r["required"]]
    required_ok = [r for r in required if r["status"] == 200 and not r["error"]]
    info = [r for r in results if not r["required"]]
    info_ok = [r for r in info if r["status"] == 200 and not r["error"]]

    print()
    print("=== 结论 ===")
    print(f"代理        : {base}")
    print(f"上游        : {upstream}")
    print(f"必需探针    : {len(required_ok)}/{len(required)} 通过")
    print(f"信息探针    : {len(info_ok)}/{len(info)} 通过（失败不一定是问题，取决于模型能力）")
    print(f"轨迹日志    : 新增 {after - before} 条（探针 {len(results)} 个）")

    truncated = [
        r
        for r in results
        if r["name"] == "long_prompt_40k" and r["prompt_tokens"] is not None and r["prompt_tokens"] < 3000
    ]
    for r in truncated:
        print()
        print("⚠ 上下文被截断：long_prompt_40k 发了约 1 万 token 的 prompt，"
              f"上游只算了 {r['prompt_tokens']} token。")
        print("    → Ollama：退出菜单栏应用后用 OLLAMA_CONTEXT_LENGTH=16384 ollama serve 重启，")
        print("      或 launchctl setenv OLLAMA_CONTEXT_LENGTH 16384 再重新打开应用。")

    problems = [r for r in results if r["error"] or (r["status"] and r["status"] != 200)]
    if problems:
        print()
        print("=== 问题与建议 ===")
        for r in problems:
            tag = "必需" if r["required"] else "信息"
            print(f"- [{tag}] {r['name']}（{r['title']}）：{r['error'] or 'HTTP ' + str(r['status'])}")
            for advice in suggestions_for(r):
                print(f"    → {advice}")
            if r["note"]:
                print(f"    （{r['note']}）")
    else:
        print()
        print("所有探针都被上游接受。")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="用 ST 形状的请求预检上游兼容性")
    parser.add_argument("--mock", action="store_true", help="打本地假上游，不花钱不联网")
    parser.add_argument("--only", default="", help="只跑这些探针，逗号分隔")
    parser.add_argument("--skip", default="", help="跳过这些探针，逗号分隔")
    parser.add_argument("--model", default="", help="覆盖要用的模型名（默认取 MODEL_IDS 第一个）")
    parser.add_argument("--timeout", type=float, default=120.0, help="单个探针的超时秒数")
    parser.add_argument("--json", dest="json_path", default="", help="把完整结果写成 JSON")
    return parser.parse_args(argv)


def select_probes(model: str, mock: bool, only: str, skip: str) -> list[Probe] | None:
    probes = build_probes(model, mock)
    only_set = {s.strip() for s in only.split(",") if s.strip()}
    skip_set = {s.strip() for s in skip.split(",") if s.strip()}
    unknown = (only_set | skip_set) - {p.name for p in probes}
    if unknown:
        print(f"未知探针名：{', '.join(sorted(unknown))}", file=sys.stderr)
        print(f"可用：{', '.join(p.name for p in probes)}", file=sys.stderr)
        return None
    if only_set:
        probes = [p for p in probes if p.name in only_set]
    if skip_set:
        probes = [p for p in probes if p.name not in skip_set]
    if not probes:
        print("没有探针可跑", file=sys.stderr)
        return None
    return probes


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config()
    model = args.model or (config.model_ids[0] if config.model_ids else "st-director")

    # 先校验探针名，别为了一次拼写错误白起一个代理
    probes = select_probes(model, args.mock, args.only, args.skip)
    if probes is None:
        return 2

    if not args.mock and not config.upstream_api_key:
        local = "127.0.0.1" in config.upstream_base_url or "localhost" in config.upstream_base_url
        if not local:
            print(
                "没有配置 UPSTREAM_API_KEY。\n"
                "  · 先跑假上游看报告形状：python tools/preflight_st_shape.py --mock\n"
                "  · 或在 .env 里填好真实上游再跑",
                file=sys.stderr,
            )
            return 2

    managed: list[subprocess.Popen] = []
    proxy_key = config.proxy_api_key
    log_dir = config.log_dir

    if not args.mock and health_ok(f"http://127.0.0.1:{config.port}"):
        base = f"http://127.0.0.1:{config.port}"
        upstream = config.upstream_base_url
        print(f"复用已在运行的代理：{base}")
    else:
        port = free_port()
        base = f"http://127.0.0.1:{port}"
        env = {"HOST": "127.0.0.1", "PORT": str(port), "LOG_ENABLED": "true"}
        if args.mock:
            mock_port = free_port()
            managed.append(
                spawn(
                    [str(ROOT / "tests" / "mock_upstream.py")],
                    {"PORT": str(mock_port), "REQUIRE_KEY": "mock-key"},
                )
            )
            log_dir = Path(tempfile.mkdtemp(prefix="st-director-preflight-"))
            env.update(
                {
                    "UPSTREAM_BASE_URL": f"http://127.0.0.1:{mock_port}/v1",
                    "UPSTREAM_API_KEY": "mock-key",
                    "MODEL_MAP": f"{model}=mock-model-1",
                    "PROXY_API_KEY": "",
                    "LOG_DIR": str(log_dir),
                    "DIRECTOR_ENABLED": "false",
                }
            )
            proxy_key = ""
            upstream = f"http://127.0.0.1:{mock_port}/v1（本地假上游）"
        else:
            upstream = config.upstream_base_url
        managed.append(spawn(["-m", "st_director"], env))
        try:
            wait_ok(base)
        except RuntimeError as err:
            for proc in managed:
                proc.terminate()
            print(str(err), file=sys.stderr)
            return 2
        print(f"已启动临时代理：{base}")

    print(f"模型名：{model}    探针 {len(probes)} 个    超时 {args.timeout:.0f}s")
    if not args.mock:
        print("注意：每个探针都会真实消耗上游额度（都很短，但 long_prompt_40k 约 1 万输入 token）")

    before = count_records(log_dir)
    results = []
    for probe in probes:
        print(f"  → {probe.name} …", flush=True)
        results.append(run_probe(base, probe, proxy_key, args.timeout))
    after = wait_records(log_dir, before + len(probes))

    print_report(results, before, after, base, upstream)

    if args.json_path:
        path = Path(args.json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "proxy": base,
                    "upstream": upstream,
                    "model": model,
                    "mock": args.mock,
                    "log_records_added": after - before,
                    "results": results,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\n完整结果已写入 {path}")

    for proc in managed:
        proc.terminate()

    required_failed = [r for r in results if r["required"] and (r["error"] or r["status"] != 200)]
    return 1 if required_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
