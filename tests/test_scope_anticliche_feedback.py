"""测试：
1. 三端角色 scope 对齐（ST 首条 system 提取角色名、fallback persona 哈希、rename_scope 平滑迁移）
2. 抗套路动态导演微调（detect_cliche_groove + before_request 注入 + diagnostics 透出）
3. 负反馈归因分析（analyze_feedback / render_feedback_analysis）与 CLI `memory consolidate --mode`
"""

from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

from st_director import cli, director
from st_director.config import load_config
from st_director.director import detect_cliche_groove, extract_character_name, resolve_scope
from st_director.memory.feedback import analyze_feedback, render_feedback_analysis
from st_director.memory.store import MemoryStore
from st_director.reviewlog import recent_diagnostics


class ScopeAlignmentTest(unittest.TestCase):
    def test_extract_character_name_from_sillytavern_prompt(self):
        msgs = [
            {"role": "system", "content": "Write 鼠宝's next reply in a fictional chat between 鼠宝 and Hayne."},
            {"role": "system", "content": "# 角色档案：奶茶鼠"},
            {"role": "user", "content": "你好"},
        ]
        self.assertEqual(extract_character_name(msgs), "鼠宝")

        cfg_on = dataclasses.replace(load_config(), memory_scope_by_character=True)
        # 无 header 时自动提取可读角色名「鼠宝」，与扩展请求头 X-St-Director-Character 完全对齐
        self.assertEqual(resolve_scope({"messages": msgs}, cfg_on), "鼠宝")
        # 有显式 header 时 header 优先
        self.assertEqual(resolve_scope({"messages": msgs}, cfg_on, "林夏"), "林夏")

    def test_resolve_scope_falls_back_to_persona_hash_for_custom_prompt(self):
        msgs = [{"role": "system", "content": "你是一个安静的旧书店老板。"}]
        cfg_on = dataclasses.replace(load_config(), memory_scope_by_character=True)
        self.assertEqual(extract_character_name(msgs), "")
        self.assertTrue(resolve_scope({"messages": msgs}, cfg_on).startswith("persona:"))

    def test_rename_scope_migrates_all_tables_safely(self):
        with MemoryStore(":memory:") as store:
            store.add_facts(
                "t1",
                "2026-12-18T10:00:00Z",
                [
                    {
                        "kind": "user_preference",
                        "subject": "用户",
                        "predicate": "喜欢",
                        "object": "黑糖珍珠",
                        "statement": "用户喜欢黑糖珍珠",
                        "confidence": 0.9,
                    }
                ],
                scope="persona:abc123",
                strict_scope=True,
            )
            store.add_episodes(
                "t1",
                "2026-12-18T10:00:00Z",
                [{"summary": "用户今天聊到奶茶", "actors": ["用户"], "valence": 0.3}],
                scope="persona:abc123",
            )
            store.add_open_loops(
                "t1",
                "2026-12-18T10:00:00Z",
                [{"subject": "用户", "intent": "明天买珍珠奶茶", "due": "2026-12-19"}],
                scope="persona:abc123",
            )
            store.save_relationship(
                {
                    "closeness": 0.4,
                    "trust": 0.5,
                    "tension": 0.0,
                    "mood": 0.3,
                    "stage": "熟络",
                    "turns": 3,
                    "last_ts": "2026-12-18T10:00:00Z",
                },
                scope="persona:abc123",
            )

            moved = store.rename_scope("persona:abc123", "鼠宝")
            self.assertEqual(moved["facts"], 1)
            self.assertEqual(moved["episodes"], 1)
            self.assertEqual(moved["open_loops"], 1)
            self.assertEqual(moved["relationship_scopes"], 1)

            self.assertEqual(len(store.list_facts(scope="鼠宝", strict_scope=True)), 1)
            self.assertEqual(len(store.list_facts(scope="persona:abc123", strict_scope=True)), 0)
            self.assertEqual(store.get_relationship(scope="鼠宝")["turns"], 3)


class AntiClicheDirectorTest(unittest.TestCase):
    def test_detect_cliche_groove_catches_repeated_opening_actions(self):
        msgs = [
            {"role": "system", "content": "persona"},
            {"role": "user", "content": "圣诞节准备怎么过呀"},
            {
                "role": "assistant",
                "content": "*鼠宝的小圆耳朵抖成小风扇，黑糖珍珠从腮帮子里滚出来，在空中画出一道彩虹。*\n\n今天去彩虹奶茶店！",
            },
            {"role": "user", "content": "明天又要早起"},
            {
                "role": "assistant",
                "content": "*鼠宝的小圆耳朵轻轻抖动，黑糖珍珠从腮帮子里滚出来，在空中画出一道小彩虹。*\n\n别怕，本鼠陪你赖床！",
            },
            {"role": "user", "content": "晚饭吃什么"},
        ]
        hit = detect_cliche_groove(msgs)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertTrue(hit["triggered"])
        self.assertGreaterEqual(hit["opening_similarity"], 0.45)

    def test_detect_cliche_groove_ignores_varied_replies(self):
        msgs = [
            {"role": "user", "content": "今天天气怎么样"},
            {"role": "assistant", "content": "窗外正下着细雨，我刚把热拿铁端到吧台边，要不要先暖暖手？"},
            {"role": "user", "content": "你最近在看什么书"},
            {"role": "assistant", "content": "书架最上层那本旧航海日记刚翻完一半，写临港老码头的部分挺有意思。"},
            {"role": "user", "content": "明天几点开门"},
        ]
        self.assertIsNone(detect_cliche_groove(msgs))

    def test_before_request_injects_anticliche_hint_and_diagnostics_surfaces_it(self):
        cfg = dataclasses.replace(
            load_config(),
            memory_inject=False,
            director_anticliche_enabled=True,
            intent_enabled=False,
            tool_routing_enabled=False,
            context_max_history_chars=0,
        )
        msgs = [
            {"role": "user", "content": "一"},
            {
                "role": "assistant",
                "content": "*鼠宝的小圆耳朵抖成小风扇，黑糖珍珠从腮帮子里滚出来，在空中画出一道彩虹。*\n\n回复一。",
            },
            {"role": "user", "content": "二"},
            {
                "role": "assistant",
                "content": "*鼠宝的小圆耳朵轻轻抖动，黑糖珍珠从腮帮子里滚出来，在空中画出一道小彩虹。*\n\n回复二。",
            },
            {"role": "user", "content": "三"},
        ]
        res = director.before_request(body={"messages": msgs}, turn_id="t-ac", config=cfg)
        self.assertTrue(any("【表达微调】" in str(m.get("content")) for m in res["body"]["messages"]))
        ac_notes = [n for n in res["notes"] if isinstance(n, dict) and "anti_cliche" in n]
        self.assertEqual(len(ac_notes), 1)

        with tempfile.TemporaryDirectory() as tmp:
            rec = {
                "turn_id": "t-ac",
                "ts_start": "2026-12-18T11:00:00.000Z",
                "duration_ms": 5000,
                "request": {"model": "qwen3:4b"},
                "director": {"notes": res["notes"]},
                "response": {"model": "qwen3:4b", "finish_reason": "stop", "content": "全新的开场回复"},
                "signals": {},
                "error": None,
            }
            (Path(tmp) / "trajectory-2026-12-18.jsonl").write_text(
                json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            diag = recent_diagnostics(tmp, limit=1)
            self.assertTrue(diag[0]["anti_cliche"]["triggered"])


class FeedbackAttributionAndCliModeTest(unittest.TestCase):
    def test_analyze_feedback_classifies_repetition_empty_and_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            prev = "*鼠宝 用小短爪拍了拍茶杯，咕嘟咕嘟地吸了一口，露出狡黠笑容。本鼠今天把奶茶分成了三份！*"
            records = [
                {
                    "turn_id": "t-rep",
                    "ts_start": "2026-12-18T08:48:00.000Z",
                    "duration_ms": 9000,
                    "request": {
                        "model": "qwen3:1.7b",
                        "messages": [
                            {"role": "assistant", "content": prev},
                            {"role": "user", "content": "你今天出去玩了嘛"},
                        ],
                    },
                    "response": {"model": "qwen3:1.7b", "finish_reason": "stop", "content": prev},
                    "signals": {},
                },
                {
                    "turn_id": "t-slow-empty",
                    "ts_start": "2026-12-18T09:10:00.000Z",
                    "duration_ms": 48000,
                    "request": {
                        "model": "qwen3:4b",
                        "messages": [{"role": "user", "content": "外星老家找你吗"}],
                    },
                    "response": {"model": "qwen3:4b", "finish_reason": "length", "content": ""},
                    "signals": {},
                },
            ]
            (tmp_path / "trajectory-2026-12-18.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8"
            )
            fbs = [
                {"action": "swipe", "turn_id": "t-rep", "matched": True, "swipe_count": 2},
                {"action": "swipe", "turn_id": "t-slow-empty", "matched": True, "swipe_count": 1},
            ]
            (tmp_path / "feedback-2026-12-18.jsonl").write_text(
                "\n".join(json.dumps(f, ensure_ascii=False) for f in fbs) + "\n", encoding="utf-8"
            )

            report = analyze_feedback(tmp_path)
            self.assertEqual(report["analyzed_turns"], 2)
            self.assertEqual(report["by_reason"]["verbatim_repetition"], 1)
            self.assertEqual(report["by_reason"]["empty_or_truncated"], 1)
            self.assertEqual(report["by_reason"]["slow_latency"], 1)
            self.assertEqual(report["by_model"]["qwen3:1.7b"]["turns"], 1)
            self.assertEqual(report["by_model"]["qwen3:4b"]["turns"], 1)

            rendered = render_feedback_analysis(report)
            self.assertIn("严重自复读", rendered)
            self.assertIn("空回复或长度截断", rendered)

    def test_cli_parses_consolidate_mode_and_feedback_analyze(self):
        parser = cli.build_parser()
        args1 = parser.parse_args(["memory", "consolidate", "--mode", "rule", "--dry-run"])
        self.assertEqual(args1.mode, "rule")
        self.assertTrue(args1.dry_run)

        args2 = parser.parse_args(["memory", "feedback", "--analyze"])
        self.assertTrue(args2.analyze)


if __name__ == "__main__":
    unittest.main()
