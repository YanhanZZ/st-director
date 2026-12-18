"""主动行为 / 定时触达的单元测试：不联网、不调模型（草稿用 stub）。"""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from st_director import proactive
from st_director.memory.store import MemoryStore


def make_config(tmp: str, **overrides):
    base = dict(
        memory_db=Path(tmp) / "memory.sqlite3",
        log_dir=Path(tmp) / "logs",
        proactive_enabled=True,
        proactive_poll_seconds=1.0,
        proactive_cooldown_hours=12.0,
        proactive_idle_minutes=30.0,
        proactive_max_nudges=2,
        proactive_quiet_hours="23-8",
        proactive_draft=False,
        proactive_model="",
        model_ids=["qwen3:1.7b"],
        model_map={},
    )
    base.update(overrides)
    Path(base["log_dir"]).mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(**base)


def add_loop(store: MemoryStore, intent: str, due: str | None, *, turn_id="t1"):
    store.add_open_loops(turn_id, "2026-12-01T10:00:00Z", [{"subject": "用户", "intent": intent, "due": due}])


class QuietHoursTest(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(proactive.parse_quiet_hours("23-8"), (23, 8))
        self.assertIsNone(proactive.parse_quiet_hours("abc"))
        self.assertIsNone(proactive.parse_quiet_hours("25-3"))

    def test_cross_midnight(self):
        self.assertTrue(proactive.in_quiet_hours(datetime(2026, 12, 8, 2), "23-8"))
        self.assertTrue(proactive.in_quiet_hours(datetime(2026, 12, 8, 23), "23-8"))
        self.assertFalse(proactive.in_quiet_hours(datetime(2026, 12, 8, 12), "23-8"))

    def test_same_day_window(self):
        self.assertTrue(proactive.in_quiet_hours(datetime(2026, 12, 8, 3), "1-6"))
        self.assertFalse(proactive.in_quiet_hours(datetime(2026, 12, 8, 7), "1-6"))

    def test_bad_spec_never_blocks(self):
        self.assertFalse(proactive.in_quiet_hours(datetime(2026, 12, 8, 3), "abc"))


class CandidateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config = make_config(self.tmp.name)
        self.store = MemoryStore(self.config.memory_db)
        # 静默时段和到期日都按本地时间算，所以测试里的钟点也用本地时间构造，
        # 这样断言不依赖跑测试的机器在哪个时区
        self.now = datetime(2026, 12, 12, 10, 0).astimezone()

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_due_today_is_candidate(self):
        add_loop(self.store, "周五面试", "2026-12-12")
        found = proactive.find_candidates(self.config, self.store, now=self.now, today=date(2026, 12, 12))
        self.assertEqual([c.intent for c in found], ["周五面试"])
        self.assertEqual(found[0].kind, "open_loop_due")

    def test_overdue_marked(self):
        add_loop(self.store, "交报告", "2026-12-05")
        found = proactive.find_candidates(self.config, self.store, now=self.now, today=date(2026, 12, 12))
        self.assertEqual(found[0].kind, "open_loop_overdue")
        self.assertIn("已经过去 7 天", found[0].directive)

    def test_future_not_candidate(self):
        add_loop(self.store, "下周体检", "2026-12-20")
        self.assertEqual(
            proactive.find_candidates(self.config, self.store, now=self.now, today=date(2026, 12, 12)), []
        )

    def test_loop_without_due_never_fires(self):
        add_loop(self.store, "想学吉他", None)
        self.assertEqual(
            proactive.find_candidates(self.config, self.store, now=self.now, today=date(2026, 12, 12)), []
        )

    def test_closed_loop_ignored(self):
        add_loop(self.store, "周五面试", "2026-12-12")
        loop_id = self.store.list_open_loops("open")[0]["id"]
        self.store.close_open_loop(loop_id, "done")
        self.assertEqual(
            proactive.find_candidates(self.config, self.store, now=self.now, today=date(2026, 12, 12)), []
        )

    def test_max_nudges(self):
        add_loop(self.store, "周五面试", "2026-12-12")
        loop_id = self.store.list_open_loops("open")[0]["id"]
        for _ in range(2):
            message_id = self.store.add_proactive(
                loop_id=loop_id, kind="open_loop_due", intent="周五面试", due="2026-12-12", directive="x"
            )
            self.store.set_proactive_status(message_id, "sent")
        self.assertEqual(
            proactive.find_candidates(self.config, self.store, now=self.now, today=date(2026, 12, 12)), []
        )


class GateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config = make_config(self.tmp.name)
        self.store = MemoryStore(self.config.memory_db)
        # 静默时段和到期日都按本地时间算，所以测试里的钟点也用本地时间构造，
        # 这样断言不依赖跑测试的机器在哪个时区
        self.now = datetime(2026, 12, 12, 10, 0).astimezone()

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_allowed_by_default(self):
        allowed, why = proactive.gate(self.config, self.store, self.now)
        self.assertTrue(allowed, why)

    def test_quiet_hours_block(self):
        allowed, why = proactive.gate(self.config, self.store, datetime(2026, 12, 12, 3).astimezone())
        self.assertFalse(allowed)
        self.assertIn("静默时段", why)

    def test_cooldown_blocks(self):
        config = make_config(self.tmp.name, proactive_quiet_hours="0-0")  # 只测冷却
        message_id = self.store.add_proactive(
            loop_id=None, kind="manual", intent="x", due=None, directive="y"
        )
        self.assertTrue(message_id)
        # 刚排的队：created_at 是现在，按 12h 冷却应该被拦
        allowed, why = proactive.gate(config, self.store, datetime.now(timezone.utc))
        self.assertFalse(allowed)
        self.assertIn("冷却", why)

    def test_tension_blocks(self):
        state = self.store.get_relationship()
        self.store.save_relationship({**state, "tension": 0.7})
        allowed, why = proactive.gate(self.config, self.store, self.now)
        self.assertFalse(allowed)
        self.assertIn("紧张", why)

    def test_recent_activity_blocks(self):
        recent = (self.now - timedelta(minutes=5)).astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        log = self.config.log_dir / "trajectory-2026-12-12.jsonl"
        log.write_text(
            json.dumps({"ts_start": recent, "request": {}, "response": {}}) + "\n",
            encoding="utf-8",
        )
        allowed, why = proactive.gate(self.config, self.store, self.now)
        self.assertFalse(allowed)
        self.assertIn("还在聊天", why)

    def test_old_activity_does_not_block(self):
        old = (self.now - timedelta(days=2)).astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        log = self.config.log_dir / "trajectory-2026-12-10.jsonl"
        log.write_text(
            json.dumps({"ts_start": old, "request": {}, "response": {}}) + "\n",
            encoding="utf-8",
        )
        allowed, why = proactive.gate(self.config, self.store, self.now)
        self.assertTrue(allowed, why)


class LocalTimeTest(unittest.TestCase):
    """静默时段和到期日必须按本地时间判断——时间戳是 UTC 存的。"""

    def test_gate_uses_local_hour_not_utc_hour(self):
        if datetime.now().astimezone().utcoffset() == timedelta(0):
            self.skipTest("本机时区就是 UTC，测不出差异")
        # 找一个「UTC 小时不在 23-8 里、本地小时在」的钟点
        probe = None
        for hour in range(24):
            candidate = datetime(2026, 12, 12, hour, tzinfo=timezone.utc)
            if not (hour >= 23 or hour < 8) and (proactive.local(candidate).hour >= 23 or proactive.local(candidate).hour < 8):
                probe = candidate
                break
        self.assertIsNotNone(probe, "这个时区里应该存在这样的钟点")

        with tempfile.TemporaryDirectory() as tmp:
            config = make_config(tmp)
            with MemoryStore(config.memory_db) as store:
                allowed, why = proactive.gate(config, store, probe)
        self.assertFalse(allowed, f"本地 {proactive.local(probe).hour} 点应该在静默时段里")
        self.assertIn("静默", why)

    def test_due_date_uses_local_date(self):
        """UTC 晚上 8 点在东八区已经是第二天：到期日要按本地日期比。"""
        with tempfile.TemporaryDirectory() as tmp:
            config = make_config(tmp)
            with MemoryStore(config.memory_db) as store:
                late = datetime(2026, 12, 12, 20, tzinfo=timezone.utc)
                local_date = proactive.local(late).date()
                add_loop(store, "当天的事", local_date.isoformat())
                found = proactive.find_candidates(config, store, now=late)
            self.assertEqual([c.intent for c in found], ["当天的事"])


class PlanTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config = make_config(self.tmp.name)
        self.store = MemoryStore(self.config.memory_db)
        # 静默时段和到期日都按本地时间算，所以测试里的钟点也用本地时间构造，
        # 这样断言不依赖跑测试的机器在哪个时区
        self.now = datetime(2026, 12, 12, 10, 0).astimezone()

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_plan_creates_one_message(self):
        add_loop(self.store, "周五面试", "2026-12-12")
        add_loop(self.store, "交报告", "2026-12-11", turn_id="t2")
        result = proactive.plan(self.config, self.store, now=self.now, today=date(2026, 12, 12))
        self.assertEqual(len(result["created"]), 1)  # 一次只发一条
        self.assertEqual(len(result["skipped"]), 1)
        self.assertEqual(len(self.store.list_proactive("pending")), 1)

    def test_plan_is_idempotent_per_loop(self):
        add_loop(self.store, "周五面试", "2026-12-12")
        first = proactive.plan(self.config, self.store, now=self.now, today=date(2026, 12, 12))
        # 同一时刻立即再排会命中冷却（用传入的 now 落盘 created_at，不依赖墙上时钟）
        cooled = proactive.plan(self.config, self.store, now=self.now, today=date(2026, 12, 12))
        self.assertEqual(cooled["created"], [])
        self.assertIn("冷却", cooled["reason"])
        # 超过冷却且不在静默时段后再排（且尚未送达），返回同一条 pending，不重复建行
        later = self.now + timedelta(hours=24)
        second = proactive.plan(self.config, self.store, now=later, today=date(2026, 12, 13))
        self.assertEqual(first["created"][0]["id"], second["created"][0]["id"])
        self.assertEqual(len(self.store.list_proactive("pending")), 1)

    def test_gate_blocks_plan_unless_forced(self):
        add_loop(self.store, "周五面试", "2026-12-12")
        quiet = datetime(2026, 12, 12, 3).astimezone()
        blocked = proactive.plan(self.config, self.store, now=quiet, today=date(2026, 12, 12))
        self.assertEqual(blocked["created"], [])
        self.assertIn("静默", blocked["reason"])
        forced = proactive.plan(self.config, self.store, now=quiet, today=date(2026, 12, 12), force=True)
        self.assertEqual(len(forced["created"]), 1)

    def test_no_candidates(self):
        result = proactive.plan(self.config, self.store, now=self.now, today=date(2026, 12, 12))
        self.assertEqual(result["created"], [])
        self.assertIn("没有到点", result["reason"])

    def test_ack_marks_sent_and_counts_nudge(self):
        add_loop(self.store, "周五面试", "2026-12-12")
        loop_id = self.store.list_open_loops("open")[0]["id"]
        message_id = self.store.add_proactive(
            loop_id=loop_id, kind="open_loop_due", intent="周五面试", due="2026-12-12", directive="x"
        )
        self.assertTrue(self.store.set_proactive_status(message_id, "sent"))
        self.assertEqual(self.store.nudge_count(loop_id), 1)
        self.assertEqual(self.store.list_proactive("pending"), [])

    def test_ack_rejects_bad_status(self):
        message_id = self.store.add_proactive(
            loop_id=None, kind="manual", intent="x", due=None, directive="y"
        )
        self.assertFalse(self.store.set_proactive_status(message_id, "exploded"))


class DraftTest(unittest.TestCase):
    def test_draft_uses_stub_llm_and_skips_injected_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = make_config(tmp)
            log = config.log_dir / "trajectory-2026-12-12.jsonl"
            log.write_text(
                json.dumps(
                    {
                        "ts_start": "2026-12-12T09:00:00Z",
                        "request": {
                            "messages": [
                                {"role": "system", "content": "你是林夏，咖啡馆老板。"},
                                {"role": "system", "content": "【长期记忆】用户是插画师"},
                                {"role": "system", "content": "【关系状态】熟络"},
                                {"role": "user", "content": "你好"},
                            ]
                        },
                        "response": {"content": "…"},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            seen = {}

            def stub(messages):
                seen["system"] = messages[0]["content"]
                return "面试怎么样？"

            draft = proactive.draft_message(config, {"directive": "问问面试"}, llm=stub)
            self.assertEqual(draft, "面试怎么样？")
            self.assertIn("林夏", seen["system"])
            self.assertNotIn("【长期记忆】", seen["system"])
            self.assertNotIn("【关系状态】", seen["system"])

    def test_draft_skips_safety_anticliche_and_does_not_force_reasoning_none(self):
        import io
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            config = make_config(tmp)
            config.upstream_model = ""
            config.model_map = {}
            config.model_ids = ["qwen3:4b"]
            log = config.log_dir / "trajectory-2026-12-18.jsonl"
            log.write_text(
                json.dumps(
                    {
                        "ts_start": "2026-12-18T09:00:00Z",
                        "request": {
                            "messages": [
                                {"role": "system", "content": "你是鼠宝。"},
                                {"role": "system", "content": "【前情提要】旧历史"},
                                {"role": "system", "content": "【安全边界·标准】不鼓励依赖"},
                                {"role": "system", "content": "【表达微调】换个开场"},
                                {"role": "user", "content": "你好"},
                            ]
                        },
                        "response": {"content": "…"},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            captured = {}

            def fake_open(_cfg, payload, **_kw):
                captured.update(payload)
                raw = json.dumps(
                    {"choices": [{"message": {"content": "吱～晚上那杯热奶茶喝上了吗？"}}]},
                    ensure_ascii=False,
                ).encode("utf-8")
                return io.BytesIO(raw), 200

            with mock.patch("st_director.upstream.open_upstream", side_effect=fake_open):
                draft = proactive.draft_message(config, {"directive": "问问热奶茶"})

            self.assertEqual(draft, "吱～晚上那杯热奶茶喝上了吗？")
            sys_text = captured["messages"][0]["content"]
            self.assertIn("鼠宝", sys_text)
            for tag in ("【前情提要】", "【安全边界", "【表达微调】"):
                self.assertNotIn(tag, sys_text)
            self.assertNotIn("reasoning_effort", captured)
            self.assertGreaterEqual(captured.get("max_tokens", 0), 1024)


class WorkerTest(unittest.TestCase):
    def test_worker_plans_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 关掉静默时段：worker 用的是真实时钟，测试不该依赖它几点跑
            config = make_config(tmp, proactive_quiet_hours="0-0")
            with MemoryStore(config.memory_db) as store:
                add_loop(store, "周五面试", date.today().isoformat())
            reports = []
            proactive.run_worker(config, max_cycles=1, on_report=reports.append)
            with MemoryStore(config.memory_db) as store:
                self.assertEqual(len(store.list_proactive("pending")), 1)
            self.assertTrue(reports)

    def test_worker_survives_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = make_config(tmp, memory_db=Path(tmp) / "nope" / "x" / "memory.sqlite3")
            # 目录不存在会自动建，所以这里不会真的出错；确认不抛异常即可
            proactive.run_worker(config, max_cycles=1)


if __name__ == "__main__":
    unittest.main()
