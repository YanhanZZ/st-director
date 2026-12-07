"""关系 / 情绪状态层的单元测试：纯规则，不联网、不调模型。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from st_director import director
from st_director.memory import relationship as rel
from st_director.memory.store import MemoryStore


def record(user: str, *, turn_id="t1", ts="2026-12-08T10:00:00Z") -> dict:
    return {
        "turn_id": turn_id,
        "ts_start": ts,
        "request": {"messages": [{"role": "user", "content": user}]},
        "response": {"content": "…"},
    }


class DetectTest(unittest.TestCase):
    def test_affection(self):
        signals = rel.detect("谢谢你，你真好")
        self.assertTrue(any("示好" in r for r in signals.reasons))
        self.assertGreater(signals.closeness, 0)
        self.assertGreater(signals.trust, 0)
        self.assertLess(signals.tension, 0)

    def test_hostility(self):
        signals = rel.detect("你懂什么，烦死了")
        self.assertTrue(any("敌意" in r for r in signals.reasons))
        self.assertGreater(signals.tension, 0.1)
        self.assertLess(signals.closeness, 0)

    def test_repair(self):
        signals = rel.detect("对不起，别生气")
        self.assertLess(signals.tension, 0)
        self.assertGreater(signals.trust, 0)

    def test_distress_and_cheer(self):
        self.assertLess(rel.detect("好难受，想哭").mood, 0)
        self.assertGreater(rel.detect("太好了，哈哈").mood, 0)

    def test_disclosure_from_facts(self):
        signals = rel.detect("随便聊聊", facts=[{"kind": "user_fact"}, {"kind": "user_fact"}])
        self.assertTrue(any("自我披露" in r for r in signals.reasons))
        self.assertGreater(signals.closeness, 0.02)

    def test_episode_valence_wins(self):
        signals = rel.detect("今天挺开心的", episodes=[{"valence": -0.8}])
        self.assertLess(signals.mood, 0)

    def test_no_signal_is_neutral(self):
        signals = rel.detect("嗯")
        self.assertEqual(signals.reasons, [])
        self.assertEqual(signals.closeness, 0.0)
        self.assertIsNone(signals.mood)

    def test_follow_through(self):
        signals = rel.detect("面试办完了")
        self.assertGreater(signals.trust, 0)


class ApplyTest(unittest.TestCase):
    def test_clamps(self):
        state = rel.apply_signals({**rel.INITIAL, "closeness": 0.89}, rel.detect("爱你，抱抱"))
        self.assertLessEqual(state["closeness"], rel.CLOSENESS_CAP)

    def test_stage_boundaries(self):
        self.assertEqual(rel.stage_of(0.0), "初识")
        self.assertEqual(rel.stage_of(0.19), "初识")
        self.assertEqual(rel.stage_of(0.2), "熟络")
        self.assertEqual(rel.stage_of(0.45), "亲近")
        self.assertEqual(rel.stage_of(0.7), "很亲近")

    def test_mood_is_smoothed(self):
        state = {**rel.INITIAL, "mood": 1.0}
        after = rel.apply_signals(state, rel.detect("好难受"))
        self.assertLess(after["mood"], 1.0)
        self.assertGreater(after["mood"], -1.0)


class DecayTest(unittest.TestCase):
    def test_no_decay_within_a_day(self):
        state = {**rel.INITIAL, "tension": 0.6, "last_ts": "2026-12-08T10:00:00Z"}
        from datetime import datetime, timezone

        now = datetime(2026, 12, 8, 20, 0, tzinfo=timezone.utc)
        after, reasons = rel._decay(state, now)
        self.assertEqual(after["tension"], 0.6)
        self.assertEqual(reasons, [])

    def test_tension_decays_fast_closeness_slow(self):
        from datetime import datetime, timezone

        state = {**rel.INITIAL, "closeness": 0.6, "tension": 0.6, "last_ts": "2026-12-01T10:00:00Z"}
        now = datetime(2026, 12, 8, 10, 0, tzinfo=timezone.utc)
        after, reasons = rel._decay(state, now)
        self.assertLess(after["tension"], 0.3)      # 7 天 ≈ 2.3 个半衰期
        self.assertGreater(after["closeness"], 0.55)  # 90 天半衰期，几乎不动
        self.assertTrue(reasons)


class UpdateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = MemoryStore(Path(self.tmp.name) / "memory.sqlite3")

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_first_turn_creates_state_and_event(self):
        state = rel.update_from_turn(self.store, record("我是插画师"), facts=[{"kind": "user_fact"}])
        self.assertEqual(state["turns"], 1)
        self.assertGreater(state["closeness"], rel.INITIAL["closeness"])
        events = self.store.list_relationship_events()
        self.assertEqual(len(events), 1)
        self.assertIn("自我披露", json.dumps(events[0]["reasons"], ensure_ascii=False))

    def test_uses_turn_timestamp_not_wall_clock(self):
        """回放 / 补抽历史日志时，「隔了多久」必须按轮次时间戳算。"""
        rel.update_from_turn(self.store, record("你好", ts="2026-12-01T10:00:00Z"))
        state = rel.update_from_turn(self.store, record("你懂什么", turn_id="t2", ts="2026-12-01T10:05:00Z"))
        # 只隔 5 分钟：紧张涨了，但没有因为「上次说话是 7 天前」而衰减
        self.assertGreater(state["tension"], 0.1)

    def test_hostility_then_apology(self):
        rel.update_from_turn(self.store, record("你懂什么，烦死了"))
        peak = self.store.get_relationship()["tension"]
        state = rel.update_from_turn(self.store, record("对不起，我刚才态度不好", turn_id="t2"))
        self.assertLess(state["tension"], peak)

    def test_turns_increment(self):
        for index in range(3):
            rel.update_from_turn(self.store, record(f"我是插画师{index}", turn_id=f"t{index}"))
        self.assertEqual(self.store.get_relationship()["turns"], 3)
        self.assertEqual(len(self.store.list_relationship_events()), 3)


class RenderTest(unittest.TestCase):
    def test_none_before_first_turn(self):
        self.assertIsNone(rel.render(rel.INITIAL))

    def test_mentions_stage_and_guardrail(self):
        text = rel.render({**rel.INITIAL, "turns": 3, "closeness": 0.5, "stage": "熟络"})
        self.assertIn("熟络", text)
        self.assertIn("不要鼓励对方依赖你", text)
        self.assertFalse(text.endswith("。。"))

    def test_tension_and_mood_lines(self):
        text = rel.render({**rel.INITIAL, "turns": 3, "tension": 0.6, "mood": -0.5})
        self.assertIn("气氛有点紧", text)
        self.assertIn("情绪偏低", text)

    def test_respects_max_chars(self):
        text = rel.render({**rel.INITIAL, "turns": 3, "tension": 0.6, "mood": -0.5}, max_chars=60)
        self.assertLessEqual(len(text), 60)


class InjectTest(unittest.TestCase):
    def test_before_request_injects_relationship_block(self):
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "memory.sqlite3"
            with MemoryStore(db) as store:
                rel.update_from_turn(store, record("我是插画师"), facts=[{"kind": "user_fact"}])
            config = SimpleNamespace(
                memory_inject=True,
                memory_db=db,
                memory_core_facts=5,
                memory_top_k=5,
                memory_open_loops=5,
                memory_half_life_days=30.0,
                memory_min_score=0.35,
                memory_weights=(0.7, 0.2, 0.1),
                memory_profile_predicates="职业,城市",
                memory_profile_facts=5,
                memory_inject_max_chars=600,
                relationship_inject=True,
                relationship_max_chars=220,
            )
            prepared = director.before_request(
                body={"messages": [{"role": "user", "content": "我今天有点累"}]},
                turn_id="x",
                config=config,
            )
            texts = [m["content"] for m in prepared["body"]["messages"] if m["role"] == "system"]
            self.assertTrue(any("【关系状态】" in t for t in texts))
            self.assertTrue(any("relationship" in note for note in prepared["notes"]))

    def test_disabled_by_config(self):
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "memory.sqlite3"
            with MemoryStore(db) as store:
                rel.update_from_turn(store, record("我是插画师"), facts=[{"kind": "user_fact"}])
            config = SimpleNamespace(
                memory_inject=True,
                memory_db=db,
                memory_core_facts=5,
                memory_top_k=5,
                memory_open_loops=5,
                memory_half_life_days=30.0,
                memory_min_score=0.35,
                memory_weights=(0.7, 0.2, 0.1),
                memory_profile_predicates="职业",
                memory_profile_facts=5,
                memory_inject_max_chars=600,
                relationship_inject=False,
                relationship_max_chars=220,
            )
            prepared = director.before_request(
                body={"messages": [{"role": "user", "content": "你好"}]}, turn_id="x", config=config
            )
            texts = [m["content"] for m in prepared["body"]["messages"] if m["role"] == "system"]
            self.assertFalse(any("【关系状态】" in t for t in texts))


class SummarizeTest(unittest.TestCase):
    def test_summarize(self):
        with tempfile.TemporaryDirectory() as tmp:
            with MemoryStore(Path(tmp) / "m.sqlite3") as store:
                for index, text in enumerate(["我是插画师", "谢谢你", "你懂什么"], start=1):
                    rel.update_from_turn(store, record(text, turn_id=f"t{index}"))
                summary = rel.summarize(store.list_relationship_events())
        self.assertEqual(summary["events"], 3)
        self.assertGreaterEqual(summary["tension_max"], 0.1)
        self.assertIsInstance(summary["stage_path"], list)


if __name__ == "__main__":
    unittest.main()
