"""主动消息的真实送达通道。

为什么需要：ST 是本地 Web 应用，**没有推送**。主动消息以前只能靠人在扩展面板里点，
或者外部脚本轮询 `/proactive/pending`——等于没有送达。

这里提供三条通道，都由配置开关控制，默认全关：

| 通道 | 配置 | 适合 |
|---|---|---|
| **webhook** | `PROACTIVE_WEBHOOK_URL` + `PROACTIVE_WEBHOOK_KIND` | 推到 ntfy / Bark / 飞书 / 钉钉 / 企业微信 / 自建服务 |
| **macOS 通知** | `PROACTIVE_NOTIFY_MACOS=true` | 本机桌面提醒（`osascript`） |
| **面板** | 扩展轮询（已有） | 人在电脑前时 |

设计约定：

1. **送达 ≠ 角色说了**。webhook 只是「通知用户该去看看」，角色台词仍要由 ST 里的角色说。
   所以送达只写 `delivered_at` / `delivered_via`，不改 `status`——扩展插入聊天时才 ack `sent`。
2. **送达也算一次提醒**。`nudge_count` 把「已送达」算进去，否则同一条未闭合事件会每 12 小时
   一直推送下去（`max_nudges` 永远不涨）。
3. **失败不能影响主流程**。webhook 超时、没网、osascript 不存在——都只记一行警告。
"""

from __future__ import annotations

import json
import platform
import subprocess
import urllib.error
import urllib.request

from .upstream import urlopen_smart

WEBHOOK_KINDS = ("generic", "ntfy", "bark", "feishu", "dingtalk", "wecom")


def build_payload(kind: str, message: dict, *, base_url: str = "") -> tuple[str, str, dict]:
    """按通道类型拼请求。返回 (url 后缀, content_type, body)。"""
    title = "st-director · 该主动找对方聊聊了"
    text = message.get("intent") or ""
    due = message.get("due")
    if due:
        text = f"{text}（原定 {due}）"
    link = f"{base_url.rstrip('/')}/proactive/pending" if base_url else ""

    if kind == "ntfy":
        return "", "text/plain; charset=utf-8", {"__raw__": f"{title}\n{text}"}
    if kind == "bark":
        return "", "application/json", {"title": title, "body": text, "url": link}
    if kind == "feishu":
        return "", "application/json", {"msg_type": "text", "content": {"text": f"{title}\n{text}"}}
    if kind == "dingtalk":
        return "", "application/json", {"msgtype": "text", "text": {"content": f"{title}\n{text}"}}
    if kind == "wecom":
        return "", "application/json", {"msgtype": "text", "text": {"content": f"{title}\n{text}"}}
    return "", "application/json", {
        "id": message.get("id"),
        "intent": text,
        "due": due,
        "directive": message.get("directive"),
        "draft": message.get("draft"),
        "panel_url": link,
    }


def send_webhook(url: str, kind: str, message: dict, *, base_url: str = "", timeout: float = 10.0) -> tuple[bool, str]:
    """推一条 webhook。返回 (成功, 说明)。任何异常都吞掉，只回说明。"""
    if kind not in WEBHOOK_KINDS:
        return False, f"不认识的 PROACTIVE_WEBHOOK_KIND：{kind}"
    suffix, content_type, body = build_payload(kind, message, base_url=base_url)
    data = body.pop("__raw__").encode("utf-8") if "__raw__" in body else json.dumps(body, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url.rstrip("/") + suffix, data=data, method="POST")
    request.add_header("Content-Type", content_type)
    try:
        with urlopen_smart(request, timeout=timeout) as response:
            status = getattr(response, "status", 200)
        return (200 <= status < 300), f"HTTP {status}"
    except urllib.error.HTTPError as err:
        return False, f"HTTP {err.code}"
    except Exception as err:  # 没网 / 超时 / DNS
        return False, f"{type(err).__name__}: {err}"


def notify_macos(message: dict) -> tuple[bool, str]:
    """macOS 桌面通知。非 macOS 直接返回失败，不报错。"""
    if platform.system() != "Darwin":
        return False, "不是 macOS"
    text = message.get("intent") or ""
    due = message.get("due")
    if due:
        text = f"{text}（原定 {due}）"
    # 通过 argv 传给 AppleScript，避免把正文直接拼进脚本字符串导致引号截断或命令注入
    cmd = [
        "osascript",
        "-e",
        "on run argv",
        "-e",
        'display notification (item 1 of argv) with title "st-director"',
        "-e",
        "end run",
        "--",
        text,
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=10)
        return True, "osascript"
    except Exception as err:
        return False, f"{type(err).__name__}: {err}"


def deliver(config, message: dict) -> list[dict]:
    """按配置把所有通道走一遍。返回每个通道的结果，不抛异常。"""
    results: list[dict] = []
    url = getattr(config, "proactive_webhook_url", "") or ""
    if url:
        ok, detail = send_webhook(
            url,
            getattr(config, "proactive_webhook_kind", "generic") or "generic",
            message,
            base_url=getattr(config, "proactive_panel_url", "") or "",
            timeout=float(getattr(config, "proactive_webhook_timeout_s", 10.0)),
        )
        results.append({"via": "webhook", "ok": ok, "detail": detail})
    if getattr(config, "proactive_notify_macos", False):
        ok, detail = notify_macos(message)
        results.append({"via": "macos", "ok": ok, "detail": detail})
    return results
