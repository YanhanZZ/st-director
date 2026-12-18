"""自检：把「装完连不上」变成一条命令。

    st-director doctor

每一项返回 ok / warn / fail / info。有 fail 时退出码为 1。
网络相关的检查都走 _http_get 和 _chat 两个模块级函数，测试里可以直接替换掉。
"""

from __future__ import annotations

import json
import socket
import sqlite3
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .config import Config
from .upstream import open_upstream, resolve_model, urlopen_smart

LEVEL_ORDER = {"fail": 0, "warn": 1, "info": 2, "ok": 3}


@dataclass
class Check:
    name: str
    level: str
    detail: str


def _http_get(url: str, headers: dict, timeout: float = 10.0) -> tuple[int, bytes]:
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urlopen_smart(request, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as err:
        with err:
            return err.code, err.read()


def _chat(config: Config, body: dict, timeout: float = 90.0) -> tuple[dict | None, int, str]:
    """发一次非流式请求，返回 (解析后的响应, 状态码, 错误文本)。"""
    resp, status = open_upstream(config, body, timeout=timeout)
    try:
        raw = resp.read()
    finally:
        try:
            resp.close()
        except Exception:
            pass
    text = raw.decode("utf-8", "replace")
    if status >= 400:
        return None, status, text
    try:
        return json.loads(text), status, ""
    except json.JSONDecodeError:
        return None, status, text


def _long_prompt(target_chars: int) -> str:
    filler = (
        "【世界书条目】临港是一座常年阴雨的海边城市，街道狭窄，屋檐下挂满晾不干的衣服。"
        "城里有三家旧书店、一家只在夜里开门的面摊，以及一条据说会通向海边的旧铁路。"
    )
    parts = ["你正在扮演一个角色。", filler]
    while sum(len(p) for p in parts) < target_chars:
        parts.append(filler)
    return "\n".join(parts)


def _target_model(config: Config) -> str | None:
    requested = config.model_ids[0] if config.model_ids else None
    return resolve_model(config, requested)


# ---------- 各项检查 ----------


def check_python() -> Check:
    version = f"{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}"
    if sys.version_info < (3, 11):
        return Check("Python", "fail", f"{version}，需要 3.11+")
    return Check("Python", "ok", version)


def check_env_file(config: Config) -> Check:
    env_path = config.root / ".env"
    if env_path.is_file():
        return Check("配置文件", "ok", str(env_path))
    return Check("配置文件", "warn", f"没有 .env（{env_path}），正在用默认值；上游多半连不上")


def check_port(config: Config) -> Check:
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((config.host, config.port))
        except OSError:
            base = f"http://127.0.0.1:{config.port}"
            try:
                status, _ = _http_get(base + "/health", {}, timeout=3)
            except Exception:
                status = 0
            if status == 200:
                return Check("监听端口", "info", f"{config.port} 已被占用，是我们的代理（已在运行）")
            return Check("监听端口", "warn", f"{config.port} 被别的程序占用了")
    return Check("监听端口", "info", f"{config.port} 空闲（代理没在跑）")


def check_upstream(config: Config) -> Check:
    headers = {"Authorization": f"Bearer {config.upstream_api_key}"} if config.upstream_api_key else {}
    url = config.upstream_base_url.rstrip("/") + "/models"
    try:
        status, raw = _http_get(url, headers)
    except Exception as err:
        return Check("上游连通", "fail", f"连不上 {url}：{type(err).__name__}: {err}")
    if status >= 400:
        return Check("上游连通", "fail", f"{url} 返回 {status}：{raw.decode('utf-8', 'replace')[:160]}")
    try:
        models = [m.get("id") for m in (json.loads(raw).get("data") or [])]
    except (json.JSONDecodeError, AttributeError):
        return Check("上游连通", "warn", f"{url} 返回的不是模型列表")
    return Check("上游连通", "ok", f"{config.upstream_base_url}，{len(models)} 个模型")


def check_model(config: Config) -> Check:
    model = _target_model(config)
    if not model:
        return Check("目标模型", "fail", "MODEL_IDS 是空的，ST 里选不到模型")
    headers = {"Authorization": f"Bearer {config.upstream_api_key}"} if config.upstream_api_key else {}
    try:
        status, raw = _http_get(config.upstream_base_url.rstrip("/") + "/models", headers)
        models = [m.get("id") for m in (json.loads(raw).get("data") or [])] if status < 400 else []
    except Exception:
        models = []
    if models and model not in models:
        return Check("目标模型", "fail", f"上游没有 {model}；可选：{', '.join(str(m) for m in models[:6])}")
    return Check("目标模型", "ok", f"{config.model_ids[0] if config.model_ids else model} -> {model}")


def check_context(config: Config) -> Check:
    model = _target_model(config)
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": _long_prompt(40_000)},
            {"role": "user", "content": "你好"},
        ],
        "max_tokens": 8,
        "stream": False,
        "reasoning_effort": "none",
    }
    obj, status, error = _chat(config, body)
    if obj is None and status == 400:
        body.pop("reasoning_effort", None)  # 有些上游不认这个字段，去掉再试
        obj, status, error = _chat(config, body)
    if obj is None:
        return Check("上下文长度", "warn", f"探针失败（{status}）：{error[:160]}")
    prompt_tokens = (obj.get("usage") or {}).get("prompt_tokens")
    if not prompt_tokens:
        return Check("上下文长度", "info", "上游没返回 usage，无法判断")
    if prompt_tokens < 3000:
        return Check(
            "上下文长度",
            "warn",
            f"只有约 {prompt_tokens} token（发了 4 万字符）。ST 的角色卡 + 世界书 + 历史会被静默截断。"
            "Ollama：退出菜单栏应用后 OLLAMA_CONTEXT_LENGTH=16384 ollama serve",
        )
    return Check("上下文长度", "ok", f"至少 {prompt_tokens} token")


def check_thinking(config: Config) -> Check:
    model = _target_model(config)
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "用一句话介绍你自己。"}],
        "max_tokens": 24,
        "stream": False,
    }
    obj, status, error = _chat(config, body)
    if obj is None:
        return Check("思考模型", "warn", f"探针失败（{status}）：{error[:160]}")
    choices = obj.get("choices") or []
    message = (choices[0].get("message") or {}) if choices else {}
    content = message.get("content") or ""
    reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
    if not content and reasoning:
        return Check(
            "思考模型",
            "warn",
            f"是思考模型：max_tokens=24 时正文为空（思考 {len(reasoning)} 字符）。"
            "ST 里把最大输出调到 512 以上，或把 Reasoning Effort 设为 None",
        )
    return Check("思考模型", "ok", f"max_tokens=24 时正文 {len(content)} 字符")


def check_paths(config: Config) -> Check:
    problems = []
    for label, path in (("日志目录", config.log_dir), ("记忆库", config.memory_db)):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if label == "日志目录":
                path.mkdir(parents=True, exist_ok=True)
                probe = path / ".doctor-probe"
                probe.write_text("ok", encoding="utf-8")
                probe.unlink()
            else:
                sqlite3.connect(str(path)).close()
        except Exception as err:
            problems.append(f"{label} {path} 不可写：{type(err).__name__}: {err}")
    if problems:
        return Check("落盘路径", "fail", "；".join(problems))
    return Check("落盘路径", "ok", f"日志 {config.log_dir}，记忆库 {config.memory_db}")


def check_memory(config: Config) -> Check:
    if not config.log_enabled:
        return Check("记忆抽取", "warn", "LOG_ENABLED=false，没有日志可抽")
    if not config.memory_auto:
        return Check("记忆抽取", "warn", "MEMORY_AUTO=false，记忆库不会自动更新（要手动跑 memory extract）")
    return Check(
        "记忆抽取",
        "ok",
        f"自动开启，空闲时每 {config.memory_poll_seconds:.0f}s 扫一次，最多试 {config.memory_max_attempts} 次",
    )


def check_safety(config: Config) -> Check:
    problems = []
    if config.safety_mode == "off":
        problems.append("SAFETY_MODE=off：危机检测已关闭")
    if config.safety_age_group == "unknown" and config.safety_content_level == "adult":
        problems.append("未声明年龄却开了 adult 档")
    if config.safety_age_group == "minor" and config.safety_content_level != "strict":
        problems.append("声明未成年，内容档位会被强制成 strict")
    detail = (
        f"mode={config.safety_mode}，年龄={config.safety_age_group}，"
        f"内容档位={config.safety_content_level}，日志脱敏={'开' if config.safety_redact else '关'}"
    )
    if problems:
        return Check("安全边界", "warn", detail + "；" + "；".join(problems))
    return Check("安全边界", "ok", detail)


def check_sillytavern() -> Check:
    try:
        status, _ = _http_get("http://127.0.0.1:8000", {}, timeout=3)
    except Exception:
        return Check("SillyTavern", "info", "没检测到（127.0.0.1:8000）")
    return Check("SillyTavern", "info", f"127.0.0.1:8000 返回 {status}")


ALL_CHECKS = (
    check_python,
    check_env_file,
    check_port,
    check_upstream,
    check_model,
    check_context,
    check_thinking,
    check_paths,
    check_memory,
    check_safety,
    check_sillytavern,
)


def run_doctor(config: Config) -> list[Check]:
    checks = []
    for check in ALL_CHECKS:
        try:
            checks.append(check() if check is check_python or check is check_sillytavern else check(config))
        except Exception as err:  # 单项检查崩了不能影响其他项
            checks.append(Check(getattr(check, "__name__", "check"), "fail", f"{type(err).__name__}: {err}"))
    return checks


def render(checks: list[Check]) -> str:
    label = {"ok": " ok ", "warn": "warn", "fail": "FAIL", "info": "info"}
    lines = ["", "st-director 自检", ""]
    for check in checks:
        lines.append(f"[{label.get(check.level, check.level)}] {check.name:<12} {check.detail}")
    fails = sum(1 for c in checks if c.level == "fail")
    warns = sum(1 for c in checks if c.level == "warn")
    lines.append("")
    lines.append(f"{fails} 项失败，{warns} 项警告")
    return "\n".join(lines)
