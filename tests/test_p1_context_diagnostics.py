"""P1 能力测试：
1. 长对话滚动上下文压缩（st_director/context.py + director.before_request）
2. 最近轮次实时诊断聚合（st_director/reviewlog.py::recent_diagnostics）
"""

from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

from st_director import director
from st_director.config import load_config
from st_director.context import SUMMARY_HEADER, compress_history
from st_director.memory.store import MemoryStore
from st_director.reviewlog import recent_diagnostics


def _make_long_chat(turns: int = 10) -> list[dict]:
    msgs: list[dict] = [
        {"role": "system", "content": "你是鼠宝，喜欢珍珠奶茶的小老鼠。"},
        {"role": "system", "content": "[Start a new Chat]"},
    ]
    for i in range(1, turns + 1):
        msgs.append({"role": "user", "content": f"第 {i} 轮用户消息：今天聊一下第 {i} 个不同的日常话题和奶茶安排。"})
        msgs.append(
            {
                "role": "assistant",
                "content": f"第 {i} 轮角色回复：吱～本鼠收到了第 {i} 个话题，一边嘬珍珠奶茶一边陪你聊天，还和阿白分享了小零食。" * 2,
            }
        )
    return msgs


class ContextCompressionTest(unittest.TestCase):
    def test_noop_when_disabled_or_under_budget(self):
        msgs = _make_long_chat(4)
        out, meta = compress_history(msgs, max_history_chars=0)
        self.assertIsNone(meta)
        self.assertEqual(out, msgs)

        out2, meta2 = compress_history(msgs, max_history_chars=99999)
        self.assertIsNone(meta2)
        self.assertEqual(out2, msgs)

    def test_compresses_older_turns_and_preserves_prefix_recent_and_suffix(self):
        msgs = _make_long_chat(10)
        msgs.append({"role": "system", "content": "【尾注】保持原有尾部系统消息"})
        out, meta = compress_history(
            msgs, max_history_chars=400, keep_recent_turns=3, summary_max_chars=320
        )
        self.assertIsNotNone(meta)
        assert meta is not None
        self.assertEqual(meta["compressed_messages"], 14)  # 前 7 轮 × 2
        self.assertEqual(meta["kept_messages"], 6)  # 后 3 轮 × 2
        self.assertGreater(meta["saved_chars"], 0)
        self.assertLessEqual(meta["summary_chars"], 320)

        # 前 2 条系统提示原样保留
        self.assertEqual(out[0]["content"], msgs[0]["content"])
        self.assertEqual(out[1]["content"], msgs[1]["content"])
        # 第 3 条是前情提要
        self.assertEqual(out[2]["role"], "system")
        self.assertTrue(out[2]["content"].startswith(SUMMARY_HEADER))
        # 最近 3 轮完整保留（第 8、9、10 轮）
        self.assertIn("第 8 轮用户消息", out[3]["content"])
        self.assertIn("第 10 轮角色回复", out[-2]["content"])
        # 尾部 system 原样保留
        self.assertEqual(out[-1]["content"], "【尾注】保持原有尾部系统消息")

    def test_deduplicates_consecutive_repeated_assistant_lines_in_summary(self):
        stuck = "*鼠宝 捧着奶茶杯* 吱～今天和阿白一起在外面玩，奶茶分三份！" * 3
        msgs = [
            {"role": "system", "content": "persona"},
            {"role": "user", "content": "话题一"},
            {"role": "assistant", "content": stuck},
            {"role": "user", "content": "话题二"},
            {"role": "assistant", "content": stuck},
            {"role": "user", "content": "话题三"},
            {"role": "assistant", "content": stuck},
            {"role": "user", "content": "最新问题一"},
            {"role": "assistant", "content": "正常最新回复一"},
            {"role": "user", "content": "最新问题二"},
        ]
        out, meta = compress_history(msgs, max_history_chars=100, keep_recent_turns=2, summary_max_chars=500)
        self.assertIsNotNone(meta)
        summary = out[1]["content"]
        # 连续 3 条一模一样的卡死复读在摘要里只应出现 1 次
        self.assertEqual(summary.count("角色："), 1)

    def test_does_not_split_tool_call_and_tool_response(self):
        msgs = [
            {"role": "system", "content": "persona"},
            {"role": "user", "content": "早期消息一" * 20},
            {"role": "assistant", "content": "早期回复一" * 20},
            {"role": "user", "content": "查一下杭州天气" * 10},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "st_get_weather", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "杭州晴 20C"},
            {"role": "assistant", "content": "杭州今天晴天 20 度。"},
            {"role": "user", "content": "最新消息"},
        ]
        out, meta = compress_history(msgs, max_history_chars=120, keep_recent_turns=1, summary_max_chars=300)
        self.assertIsNotNone(meta)
        # 保留的 recent 不应以孤立的 role=tool 开头
        non_sys = [m for m in out if m.get("role") != "system"]
        self.assertNotEqual(non_sys[0]["role"], "tool")

    def test_before_request_wires_context_compression_and_contextual_note(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "m.sqlite3"
            with MemoryStore(db_path) as store:
                store.add_facts(
                    "t0",
                    "2026-12-18T00:00:00Z",
                    [
                        {
                            "kind": "user_fact",
                            "subject": "用户",
                            "predicate": "职业",
                            "object": "插画师",
                            "statement": "用户是一名插画师",
                            "confidence": 0.9,
                        }
                    ],
                )
            cfg = dataclasses.replace(
                load_config(),
                memory_db=db_path,
                memory_inject=True,
                memory_scope_by_character=False,
                memory_scope_strict=False,
                memory_contextual_query=True,
                memory_adaptive_rag=True,
                embedding_enabled=False,
                context_max_history_chars=400,
                context_keep_recent_turns=3,
                context_summary_max_chars=300,
            )
            msgs = _make_long_chat(8)
            msgs.append({"role": "user", "content": "那件事后来怎么样了？"})
            res = director.before_request(body={"messages": msgs}, turn_id="t-dir", config=cfg)
            notes = res["notes"]
            cc_notes = [n["context_compress"] for n in notes if isinstance(n, dict) and "context_compress" in n]
            self.assertEqual(len(cc_notes), 1)
            self.assertGreater(cc_notes[0]["saved_chars"], 0)
            mem_notes = [n["memory"] for n in notes if isinstance(n, dict) and "memory" in n]
            self.assertEqual(len(mem_notes), 1)
            self.assertTrue(mem_notes[0].get("contextual_query_used"))


class RecentDiagnosticsTest(unittest.TestCase):
    def test_recent_diagnostics_summarizes_ok_warn_and_error_turns(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "trajectory-2026-12-18.jsonl"
            records = [
                {
                    "turn_id": "t1",
                    "ts_start": "2026-12-18T10:00:00.000Z",
                    "duration_ms": 4200,
                    "request": {"model": "qwen3:4b", "upstream_model": "qwen3:4b"},
                    "director": {
                        "notes": [
                            {
                                "memory": {
                                    "core": [1, 2],
                                    "relevant": [3],
                                    "episodes": [4],
                                    "open_loops": [],
                                    "chars": 210,
                                    "contextual_query_used": True,
                                    "graph_hits": 1,
                                    "reranked": True,
                                }
                            },
                            {"context_compress": {"compressed_messages": 6, "saved_chars": 980, "summary_chars": 260}},
                        ]
                    },
                    "response": {"model": "qwen3:4b", "finish_reason": "stop", "content": "正常回复内容", "reasoning_content": "想了一下"},
                    "signals": {"intent": "倾诉", "intent_source": "rule", "review_clean": True},
                    "error": None,
                },
                {
                    "turn_id": "t2",
                    "ts_start": "2026-12-18T10:01:00.000Z",
                    "duration_ms": 18500,
                    "request": {"model": "qwen3:4b", "upstream_model": "qwen3:4b"},
                    "director": {"notes": []},
                    "response": {"model": "qwen3:4b", "finish_reason": "stop", "content": "重试后的新回复"},
                    "signals": {
                        "intent": "提问",
                        "review_retried": True,
                        "review_retry_fixed": True,
                        "review_first_detail": [{"kind": "repetition", "level": "hard"}],
                        "empty_reply_retried": True,
                        "empty_reply_retry_fixed": True,
                    },
                    "error": None,
                },
                {
                    "turn_id": "t3",
                    "ts_start": "2026-12-18T10:02:00.000Z",
                    "duration_ms": 51000,
                    "request": {"model": "qwen3:4b", "upstream_model": "qwen3:4b"},
                    "director": {"notes": []},
                    "response": {"model": "qwen3:4b", "finish_reason": "length", "content": "", "reasoning_content": "思考" * 500},
                    "signals": {},
                    "error": None,
                },
            ]
            log_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")

            turns = recent_diagnostics(tmp, limit=5)
            self.assertEqual([t["turn_id"] for t in turns], ["t3", "t2", "t1"])

            # t3: 空正文且无 tool_calls -> error
            self.assertEqual(turns[0]["status"], "error")
            self.assertEqual(turns[0]["finish_reason"], "length")
            self.assertEqual(turns[0]["content_chars"], 0)
            self.assertEqual(turns[0]["reasoning_chars"], 1000)

            # t2: 重试恢复 -> warn，带首轮命中的 repetition 标记
            self.assertEqual(turns[1]["status"], "warn")
            self.assertTrue(turns[1]["review_retried"])
            self.assertEqual(turns[1]["review_first_kinds"], ["repetition"])
            self.assertTrue(turns[1]["empty_reply_retried"])

            # t1: 正常，含记忆与压缩摘要
            self.assertEqual(turns[2]["status"], "ok")
            self.assertEqual(turns[2]["memory"]["chars"], 210)
            self.assertTrue(turns[2]["memory"]["contextual_used"])
            self.assertEqual(turns[2]["memory"]["graph_hits"], 1)
            self.assertTrue(turns[2]["memory"]["reranked"])
            self.assertEqual(turns[2]["context_compress"]["saved_chars"], 980)


if __name__ == "__main__":
    unittest.main()
