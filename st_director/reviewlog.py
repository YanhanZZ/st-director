"""被审核标记过的回复。

轨迹日志是 append-only 的事实记录，审核结论写进每轮的 `signals`。
这里提供一个查询：把标记过的回复捞出来给面板显示。

为什么单独一个模块而不是直接扫日志：扫日志的逻辑要复用 `memory/runner.py` 的
`iter_records`（坏行跳过、按时间顺序），而 runner 在 memory 包里、这里在根包，
反向 import 会绕成环，所以把查询逻辑放在根包、runner 只提供读取。
"""

from __future__ import annotations

from pathlib import Path

from .memory.runner import iter_records

# 审核结论在 signals 里的字段名
SIGNAL_KEYS = ("review_blocked", "review_kinds", "review_hard", "review_findings", "review_detail")


def flagged_turns(log_dir: Path | str, limit: int = 50) -> list[dict]:
    """捞出被标记过的回复，最近的排前面。

    只捞「确实发现了问题」的——`review_clean` 的不算，那些是正常的。
    """
    found: list[dict] = []
    for record in iter_records(Path(log_dir)):
        signals = record.get("signals")
        if not isinstance(signals, dict):
            continue
        # 重试修好的也算——用户要知道「这里曾经出过问题」，只是已经被修掉了。
        if not (
            signals.get("review_blocked")
            or signals.get("review_kinds")
            or signals.get("review_retried")
        ):
            continue
        response = record.get("response") or {}
        found.append(
            {
                "turn_id": record.get("turn_id"),
                "ts": record.get("ts_start"),
                "kinds": signals.get("review_kinds") or [],
                "hard": signals.get("review_hard") or 0,
                # findings 是最终状态的问题；first_findings 是重试前发现过的
                "findings": signals.get("review_detail") or [],
                "first_findings": signals.get("review_first_detail") or [],
                "retried": bool(signals.get("review_retried")),
                "retry_fixed": bool(signals.get("review_retry_fixed")),
                "reply": response.get("content") or "",
            }
        )
    found.reverse()
    return found[:limit]


def recent_diagnostics(log_dir: Path | str, limit: int = 5) -> list[dict]:
    """捞出最近若干轮的实时诊断摘要，供 ST 扩展面板顶部「本轮诊断」展示。"""
    records = list(iter_records(Path(log_dir)))
    recent = list(reversed(records))[: max(1, int(limit or 5))]
    items: list[dict] = []

    for record in recent:
        request = record.get("request") or {}
        response = record.get("response") or {}
        signals = record.get("signals") if isinstance(record.get("signals"), dict) else {}
        notes = (record.get("director") or {}).get("notes") or []

        memory_meta = None
        compress_meta = None
        anticliche_meta = None
        prefix_cache_meta = None
        embedding_fallback = False
        embedding_fallback_reason = None
        for note in notes:
            if not isinstance(note, dict):
                continue
            if "memory" in note and isinstance(note["memory"], dict):
                m = note["memory"]
                cc_card = m.get("compiled_card") if isinstance(m.get("compiled_card"), dict) else None
                mem_embed_fb = bool(m.get("embedding_fallback"))
                if mem_embed_fb:
                    embedding_fallback = True
                    embedding_fallback_reason = m.get("embedding_fallback_reason") or embedding_fallback_reason
                memory_meta = {
                    "chars": int(m.get("chars") or 0),
                    "core": len(m.get("core") or []),
                    "relevant": len(m.get("relevant") or []),
                    "episodes": len(m.get("episodes") or []),
                    "open_loops": len(m.get("open_loops") or []),
                    "history": len(m.get("history") or []),
                    "adaptive_skipped": bool(m.get("adaptive_skipped")),
                    "contextual_used": bool(m.get("contextual_query_used")),
                    "graph_hits": int(m.get("graph_hits") or 0),
                    "reranked": bool(m.get("reranked")),
                    **(
                        {
                            "compiled_card": {
                                "chars": int(cc_card.get("chars") or 0),
                                "mode": cc_card.get("mode"),
                            }
                        }
                        if cc_card is not None
                        else {}
                    ),
                    **({"embedding_fallback": True} if mem_embed_fb else {}),
                }
            if "embedding_fallback" in note and isinstance(note["embedding_fallback"], dict):
                ef = note["embedding_fallback"]
                embedding_fallback = True
                embedding_fallback_reason = ef.get("reason") or embedding_fallback_reason
            if "prefix_cache" in note and isinstance(note["prefix_cache"], dict):
                pc = note["prefix_cache"]
                prefix_cache_meta = {
                    "relocated": int(pc.get("relocated") or 0),
                    "kept_prefix": int(pc.get("kept_prefix") or 0),
                    "relocated_chars": int(pc.get("relocated_chars") or 0),
                }
            if "context_compress" in note and isinstance(note["context_compress"], dict):
                cc = note["context_compress"]
                compress_meta = {
                    "compressed_messages": int(cc.get("compressed_messages") or 0),
                    "saved_chars": int(cc.get("saved_chars") or 0),
                    "summary_chars": int(cc.get("summary_chars") or 0),
                    **({"epoch_reused": bool(cc["epoch_reused"])} if "epoch_reused" in cc else {}),
                }
            if "anti_cliche" in note and isinstance(note["anti_cliche"], dict):
                ac = note["anti_cliche"]
                anticliche_meta = {
                    "triggered": bool(ac.get("triggered")),
                    "similarity": float(ac.get("similarity") or 0.0),
                    "opening_similarity": float(ac.get("opening_similarity") or 0.0),
                    **(
                        {"action_similarity": float(ac["action_similarity"])}
                        if "action_similarity" in ac
                        else {}
                    ),
                }

        content = response.get("content") or ""
        reasoning = response.get("reasoning_content") or ""
        tool_calls = response.get("tool_calls") or []
        finish_reason = response.get("finish_reason")
        error_obj = record.get("error")
        error_msg = None
        if isinstance(error_obj, dict):
            error_msg = str(error_obj.get("message") or error_obj.get("stage") or "error")
        elif error_obj:
            error_msg = str(error_obj)

        review_blocked = bool(signals.get("review_blocked"))
        review_kinds = list(signals.get("review_kinds") or [])
        review_retried = bool(signals.get("review_retried"))
        review_retry_fixed = bool(signals.get("review_retry_fixed"))
        first_detail = signals.get("review_first_detail") or []
        first_kinds = sorted(
            {str(item.get("kind")) for item in first_detail if isinstance(item, dict) and item.get("kind")}
        )
        empty_retried = bool(signals.get("empty_reply_retried"))
        empty_fixed = bool(signals.get("empty_reply_retry_fixed"))
        safety_appended = bool(signals.get("review_safety_appended"))

        if error_msg or (not str(content).strip() and not tool_calls):
            status = "error"
        elif (
            finish_reason == "length"
            or review_blocked
            or review_retried
            or empty_retried
            or safety_appended
            or embedding_fallback
        ):
            status = "warn"
        else:
            status = "ok"

        items.append(
            {
                "turn_id": record.get("turn_id"),
                "ts": record.get("ts_start"),
                "model": response.get("model") or request.get("upstream_model") or request.get("model") or "",
                "duration_ms": record.get("duration_ms"),
                "finish_reason": finish_reason,
                "content_chars": len(str(content)),
                "reasoning_chars": len(str(reasoning)),
                "tool_calls": len(tool_calls) if isinstance(tool_calls, list) else 0,
                "intent": signals.get("intent"),
                "intent_source": signals.get("intent_source"),
                "memory": memory_meta,
                "prefix_cache": prefix_cache_meta,
                "context_compress": compress_meta,
                "anti_cliche": anticliche_meta,
                "embedding_fallback": embedding_fallback,
                "embedding_fallback_reason": embedding_fallback_reason,
                "review_blocked": review_blocked,
                "review_kinds": review_kinds,
                "review_retried": review_retried,
                "review_retry_fixed": review_retry_fixed,
                "review_first_kinds": first_kinds,
                "empty_reply_retried": empty_retried,
                "empty_reply_retry_fixed": empty_fixed,
                "safety_appended": safety_appended,
                "error": error_msg,
                "status": status,
            }
        )

    return items
