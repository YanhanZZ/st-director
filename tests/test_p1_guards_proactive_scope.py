"""P1 优化单元测试：抽取噪声守卫、相对日期纠偏、跨天事件去重、scope 迁移、主动消息防裸发与多角色隔离。"""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from st_director import logger, proactive
from st_director.memory.guards import apply_episode_guards, apply_guards, repair_relative_due
from st_director.memory.store import MemoryStore


class MemoryNoiseGuardsTest(unittest.TestCase):
    def test_rejects_transient_action_weather_and_meta_question_facts(self):
        facts = [
            {"kind": "user_fact", "subject": "用户", "predicate": "动作", "object": "揣大衣兜里", "statement": "用户揣大衣兜里"},
            {"kind": "user_fact", "subject": "用户", "predicate": "天气", "object": "下雨", "statement": "今天下雨"},
            {"kind": "user_fact", "subject": "用户", "predicate": "是否记得", "object": "养的那只狗", "statement": "用户是否记得养的那只狗"},
            {"kind": "user_fact", "subject": "用户", "predicate": "家人", "object": "阿贝贝", "statement": "用户家人是阿贝贝"},
            {"kind": "in_fiction", "subject": "鼠宝", "predicate": "动作", "object": "钻大衣兜", "statement": "鼠宝钻大衣兜"},
        ]
        kept, _, warnings = apply_guards(facts, [], "今天下雨，我还记得你钻进我大衣兜里，顺便问下阿贝贝还好吗")
        self.assertEqual([f["object"] for f in kept], ["阿贝贝", "钻大衣兜"])
        self.assertGreaterEqual(len(warnings), 3)

    def test_rejects_question_and_rp_gag_open_loops(self):
        loops = [
            {"subject": "用户", "intent": "去哪座寺庙化缘", "due": "2026-12-18"},
            {"subject": "用户", "intent": "逃跑", "due": "2026-12-18"},
            {"subject": "用户", "intent": "明天早上九点叫起床", "due": "2026-12-18"},
        ]
        kept, kept_loops, warnings = apply_guards(
            [],
            loops,
            "哈哈我要逃跑去哪座寺庙化缘呢，对了明天早上九点叫起床",
            reference_date=date(2026, 12, 18),
        )
        self.assertEqual(kept, [])
        self.assertEqual(len(kept_loops), 1)
        self.assertEqual(kept_loops[0]["intent"], "明天早上九点叫起床")
        # 相对日期「明天」自动从 2026-12-18 修正为 2026-12-19
        self.assertEqual(kept_loops[0]["due"], "2026-12-19")
        self.assertTrue(any("修正为 2026-12-19" in w for w in warnings))

    def test_repair_relative_due_handles_tomorrow_day_after_and_today(self):
        ref = date(2026, 12, 18)
        self.assertEqual(
            repair_relative_due("明天开会", "我明天要开会", "2026-12-18", ref),
            ("2026-12-19", "明天"),
        )
        self.assertEqual(
            repair_relative_due("后天体检", "后天上午去体检", "2026-12-18", ref),
            ("2026-12-20", "后天"),
        )
        self.assertEqual(
            repair_relative_due("今晚喝奶茶", "今晚想喝热奶茶", "2026-12-18", ref),
            ("2026-12-18", None),
        )
        # 已经是正确日期的不重复偏移
        self.assertEqual(
            repair_relative_due("明天开会", "明天开会", "2026-12-19", ref),
            ("2026-12-19", None),
        )

    def test_episode_guards_drop_clock_and_date_utility_queries(self):
        eps_clock = [{"summary": "用户现在是几点钟", "actors": ["用户"], "valence": 0.0}]
        kept1, w1 = apply_episode_guards(eps_clock, "现在是几点钟")
        self.assertEqual(kept1, [])
        self.assertEqual(len(w1), 1)

        eps_time_ask = [{"summary": "用户想知道当前时间", "actors": ["用户"], "valence": 0.0}]
        kept2, w2 = apply_episode_guards(eps_time_ask, "我想知道具体的时间")
        self.assertEqual(kept2, [])
        self.assertEqual(len(w2), 1)

        eps_real = [{"summary": "用户正在写周报", "actors": ["用户"], "valence": 0.2}]
        kept3, w3 = apply_episode_guards(eps_real, "我今晚八点半前要写完周报")
        self.assertEqual(len(kept3), 1)
        self.assertEqual(w3, [])


class CrossDayEpisodeAndScopeMigrationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / "memory.sqlite3"

    def test_add_episodes_deduplicates_identical_neutral_across_days_and_updates_ts(self):
        with MemoryStore(self.db) as store:
            n1 = store.add_episodes(
                "t1",
                "2026-12-18T10:00:00Z",
                [{"summary": "用户正在写周报", "actors": ["用户"], "valence": 0.0}],
                scope="鼠宝",
            )
            n2 = store.add_episodes(
                "t2",
                "2026-12-19T11:00:00Z",
                [{"summary": "用户正在写周报", "actors": ["用户"], "valence": 0.0}],
                scope="鼠宝",
            )
            self.assertEqual(n1, 1)
            self.assertEqual(n2, 0)
            rows = store.list_episodes(limit=10, scope="鼠宝")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["turn_ts"], "2026-12-19T11:00:00Z")

    def test_migrate_scope_dry_run_and_dedup_merge(self):
        with MemoryStore(self.db) as store:
            store.add_facts(
                "t1",
                "2026-12-18T08:00:00Z",
                [
                    {"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "插画师", "confidence": 0.9},
                    {"kind": "user_preference", "subject": "用户", "predicate": "喜欢", "object": "牛奶", "confidence": 0.9},
                ],
                scope="default",
                strict_scope=True,
            )
            # 目标 scope 里已有一条重复偏好
            store.add_facts(
                "t2",
                "2026-12-18T09:00:00Z",
                [{"kind": "user_preference", "subject": "用户", "predicate": "喜欢", "object": "牛奶", "confidence": 0.9}],
                scope="鼠宝",
                strict_scope=True,
            )
            store.add_open_loops(
                "t1",
                "2026-12-18T08:00:00Z",
                [{"subject": "用户", "intent": "周五面试", "due": "2026-12-20"}],
                scope="default",
            )
            store.add_proactive(
                loop_id=1, kind="open_loop_due", intent="周五面试", due="2026-12-20", directive="问问面试", scope="default"
            )

            preview = store.migrate_scope("default", "鼠宝", dry_run=True)
            self.assertTrue(preview["dry_run"])
            self.assertEqual(preview["facts"], 1)
            self.assertEqual(preview["open_loops"], 1)
            self.assertEqual(preview["proactive_messages"], 1)
            self.assertEqual(preview["skipped_duplicates"], 1)
            # dry_run 不改库
            self.assertEqual(len(store.list_facts(scope="鼠宝", strict_scope=True)), 1)

            applied = store.migrate_scope("default", "鼠宝", dry_run=False)
            self.assertFalse(applied["dry_run"])
            self.assertEqual(applied["facts"], 1)
            self.assertEqual(len(store.list_facts(scope="鼠宝", strict_scope=True)), 2)
            self.assertEqual(len(store.list_open_loops("open", scope="鼠宝")), 1)
            self.assertEqual(store.list_proactive("pending", scope="鼠宝", strict_scope=True)[0]["scope"], "鼠宝")


class ProactiveScopeAndDraftGuardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.db = self.root / "memory.sqlite3"
        self.log_dir = self.root / "logs"
        self.log_dir.mkdir()
        self.cfg = SimpleNamespace(
            memory_db=self.db,
            log_dir=self.log_dir,
            proactive_enabled=True,
            proactive_poll_seconds=0.01,
            proactive_cooldown_hours=12.0,
            proactive_idle_minutes=30.0,
            proactive_max_nudges=2,
            proactive_quiet_hours="23-8",
            proactive_draft=True,
            proactive_model="m",
            model_ids=["m"],
            proactive_webhook_url="",
            proactive_webhook_kind="generic",
            proactive_webhook_timeout_s=5.0,
            proactive_notify_macos=True,
            proactive_panel_url="",
        )

    def test_plan_and_list_proactive_isolate_by_scope(self):
        with MemoryStore(self.db) as store:
            store.add_open_loops(
                "t1", "2026-12-18T10:00:00Z", [{"subject": "用户", "intent": "买坚果", "due": "2026-12-19"}], scope="鼠宝"
            )
            store.add_open_loops(
                "t2", "2026-12-18T10:00:00Z", [{"subject": "用户", "intent": "买猫粮", "due": "2026-12-19"}], scope="小猫"
            )
            store.add_open_loops(
                "t3", "2026-12-18T10:00:00Z", [{"subject": "用户", "intent": "交水电费", "due": "2026-12-19"}], scope="default"
            )
            now = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
            r1 = proactive.plan(self.cfg, store, now=now, today=date(2026, 12, 19), force=True, scope="鼠宝")
            self.assertEqual(r1["created"][0]["scope"], "鼠宝")
            r2 = proactive.plan(self.cfg, store, now=now, today=date(2026, 12, 19), force=True, scope="小猫")
            self.assertEqual(r2["created"][0]["scope"], "小猫")
            r3 = proactive.plan(self.cfg, store, now=now, today=date(2026, 12, 19), force=True, scope="default")
            self.assertEqual(r3["created"][0]["scope"], "default")

            shubao_non_strict = [m["intent"] for m in store.list_proactive("pending", scope="鼠宝")]
            self.assertIn("买坚果", shubao_non_strict)
            self.assertIn("交水电费", shubao_non_strict)
            self.assertNotIn("买猫粮", shubao_non_strict)

            shubao_strict = [m["intent"] for m in store.list_proactive("pending", scope="鼠宝", strict_scope=True)]
            self.assertEqual(shubao_strict, ["买坚果"])

    def test_draft_message_matches_persona_by_scope(self):
        records = [
            {
                "client": {"scope": "鼠宝"},
                "request": {"messages": [{"role": "system", "content": "你是爱吃黑糖珍珠的仓鼠鼠宝。"}]},
            },
            {
                "client": {"scope": "小猫"},
                "request": {"messages": [{"role": "system", "content": "你是高冷傲娇的英短小猫。"}]},
            },
        ]
        (self.log_dir / "trajectory-2026-12-19.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8"
        )
        captured: list[dict] = []

        def fake_llm(messages):
            captured.extend(messages)
            return "吱～坚果买好了吗？"

        out = proactive.draft_message(
            self.cfg,
            {"directive": "问问坚果进展", "scope": "鼠宝"},
            llm=fake_llm,
        )
        self.assertEqual(out, "吱～坚果买好了吗？")
        self.assertIn("仓鼠鼠宝", captured[0]["content"])
        self.assertNotIn("英短小猫", captured[0]["content"])

    def test_worker_does_not_deliver_raw_directive_when_draft_fails_and_retries_next_cycle(self):
        with MemoryStore(self.db) as store:
            store.add_open_loops(
                "t1", "2026-12-18T08:00:00Z", [{"subject": "用户", "intent": "交周报", "due": "2026-12-19"}], scope="鼠宝"
            )

        delivered_items: list[dict] = []
        draft_attempts = {"n": 0}

        def flaky_draft(_cfg, _row):
            draft_attempts["n"] += 1
            if draft_attempts["n"] == 1:
                raise TimeoutError("simulated timeout")
            return "吱～周报写完啦吗？"

        def fake_deliver(_cfg, item):
            delivered_items.append(dict(item))
            return [{"via": "macos", "ok": True, "detail": "osascript"}]

        # 用 15:00 本地中午避开 quiet hours，且无近期聊天
        midday_utc = datetime(2026, 12, 19, 7, 0, tzinfo=timezone.utc)
        with (
            mock.patch("st_director.proactive.draft_message", side_effect=flaky_draft),
            mock.patch("st_director.delivery.deliver", side_effect=fake_deliver),
            mock.patch("st_director.proactive.plan", wraps=proactive.plan) as _p,
        ):
            orig_plan = proactive.plan

            def fixed_plan(cfg, store, **kw):
                return orig_plan(cfg, store, now=midday_utc, today=date(2026, 12, 19), **kw)

            with mock.patch("st_director.proactive.plan", side_effect=fixed_plan):
                # 第 1 个周期：拟稿超时 -> 绝不裸发送达
                proactive.run_worker(self.cfg, max_cycles=1)
                self.assertEqual(len(delivered_items), 0)
                with MemoryStore(self.db) as store:
                    rows = store.list_proactive("pending")
                    self.assertEqual(len(rows), 1)
                    self.assertIsNone(rows[0]["draft"])
                    self.assertIsNone(rows[0]["delivered_at"])

                # 第 2 个周期：自动拾取未送达消息补拟稿并送达
                proactive.run_worker(self.cfg, max_cycles=1)
                self.assertEqual(len(delivered_items), 1)
                self.assertEqual(delivered_items[0]["draft"], "吱～周报写完啦吗？")
                with MemoryStore(self.db) as store:
                    rows = store.list_proactive("pending")
                    self.assertEqual(rows[0]["draft"], "吱～周报写完啦吗？")
                    self.assertIsNotNone(rows[0]["delivered_at"])


class LoggerWriteSafetyTest(unittest.TestCase):
    def test_write_turn_appends_complete_utf8_jsonl_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = SimpleNamespace(log_enabled=True, log_dir=Path(tmp))
            rec = {"turn_id": "t-1", "ts_start": "2026-12-19T12:00:00Z", "msg": "中文测试" * 500}
            logger.write_turn(cfg, rec)
            files = list(Path(tmp).glob("trajectory-*.jsonl"))
            self.assertEqual(len(files), 1)
            raw = files[0].read_text(encoding="utf-8")
            self.assertTrue(raw.endswith("\n"))
            self.assertEqual(json.loads(raw), rec)


if __name__ == "__main__":
    unittest.main(verbosity=2)
