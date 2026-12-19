"""记忆护栏、存量噪声清洗、跨天去重、scope 迁移与主动消息隔离测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from st_director import proactive
from st_director.eval.real_guards import run_real_guards
from st_director.memory.consolidate import analyze_health, find_noise_entries, run_consolidate
from st_director.memory.extract import extract_turn
from st_director.memory.guards import apply_episode_guards, apply_guards, repair_relative_due
from st_director.memory.retrieve import select
from st_director.memory.store import MemoryStore



class EpisodeQuestionGuardAndStrictScopeTest(unittest.TestCase):
    def test_second_person_question_episodes_are_blocked(self):
        cases = [
            ("你今天出去玩了嘛", "用户今天出去玩了"),
            ("你今天有喝奶茶嘛nia", "用户今天有喝奶茶"),
            ("你给阿白吃东西了嘛", "用户给阿白吃东西了"),
            ("你今天是不是很累呀？", "用户今天很累"),
            ("今天天气怎么样啊", "用户今天问天气"),
        ]
        for user_text, bad_summary in cases:
            kept, warnings = apply_episode_guards(
                [{"summary": bad_summary, "actors": ["用户"], "valence": 0.0}],
                user_text,
            )
            self.assertEqual(kept, [], msg=f"应拦截: {user_text!r} -> {bad_summary!r}")
            self.assertTrue(warnings)

    def test_real_user_episodes_are_kept(self):
        cases = [
            ("我今天出去玩了，你呢？", "用户今天出去玩了"),
            ("今天加班好累，想早点睡", "用户今天加班很累"),
            ("我明天要去面试，你能帮我练练吗？", "用户明天要去面试"),
            ("最近一直下雨，烦死了", "用户说最近一直下雨"),
        ]
        for user_text, good_summary in cases:
            kept, _warnings = apply_episode_guards(
                [{"summary": good_summary, "actors": ["用户"], "valence": 0.1}],
                user_text,
            )
            self.assertEqual(len(kept), 1, msg=f"不应误杀: {user_text!r} -> {good_summary!r}")

    def test_colloquial_ma_blocks_interrogative_fact(self):
        facts, _loops, warnings = apply_guards(
            [
                {
                    "kind": "user_fact",
                    "subject": "用户",
                    "predicate": "是否喝奶茶",
                    "object": "今天",
                    "statement": "用户今天喝奶茶",
                    "confidence": 0.8,
                }
            ],
            [],
            "你今天有喝奶茶嘛nia",
        )
        self.assertEqual(facts, [])
        self.assertTrue(warnings)

    def test_extract_turn_applies_episode_guards(self):
        with MemoryStore(":memory:") as store:
            record = {
                "turn_id": "t-ep-q",
                "ts_start": "2026-12-18T08:48:00.000Z",
                "request": {"messages": [{"role": "user", "content": "你今天出去玩了嘛"}]},
                "response": {"content": "本鼠没出门。"},
            }
            fake_json = json.dumps(
                {
                    "facts": [],
                    "episodes": [{"summary": "用户今天出去玩了", "actors": ["用户"], "valence": 0.2}],
                    "open_loops": [],
                },
                ensure_ascii=False,
            )
            res = extract_turn(store, record, llm=lambda _m: fake_json)
            self.assertEqual(res.status, "extracted")
            self.assertEqual(store.list_episodes(), [])
            self.assertTrue(any("第二人称问句" in w for w in res.warnings))

    def test_strict_scope_isolates_user_facts_across_characters(self):
        with MemoryStore(":memory:") as store:
            store.add_facts(
                "t1",
                "2026-12-18T08:00:00Z",
                [
                    {
                        "kind": "user_preference",
                        "subject": "用户",
                        "predicate": "喜欢",
                        "object": "气泡美式",
                        "statement": "用户喜欢喝气泡美式",
                        "confidence": 0.9,
                    }
                ],
                scope="persona:linxia",
                strict_scope=True,
            )
            store.add_facts(
                "t2",
                "2026-12-18T08:05:00Z",
                [
                    {
                        "kind": "user_preference",
                        "subject": "用户",
                        "predicate": "喜欢",
                        "object": "珍珠奶茶",
                        "statement": "用户喜欢喝珍珠奶茶",
                        "confidence": 0.9,
                    }
                ],
                scope="persona:shubao",
                strict_scope=True,
            )

            # 严格模式下：两个角色互相看不到对方的 user_preference
            sel_shubao_strict = select(store, "今天喝什么", scope="persona:shubao", strict_scope=True)
            stmts_strict = [p.text for p in sel_shubao_strict.core + sel_shubao_strict.relevant]
            self.assertIn("用户喜欢喝珍珠奶茶", stmts_strict)
            self.assertNotIn("用户喜欢喝气泡美式", stmts_strict)

            # 非严格模式（默认）仍保持跨角色共享 user_preference
            sel_shubao_shared = select(store, "今天喝什么", scope="persona:shubao", strict_scope=False)
            stmts_shared = [p.text for p in sel_shubao_shared.core + sel_shubao_shared.relevant]
            self.assertTrue(any("珍珠奶茶" in s or "气泡美式" in s for s in stmts_shared))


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

        # 用本机时区 14:00 避开 quiet hours（23-8），兼容 UTC / UTC+8 等任意 CI 时区
        midday_local = datetime(2026, 12, 19, 14, 0).astimezone()
        with (
            mock.patch("st_director.proactive.draft_message", side_effect=flaky_draft),
            mock.patch("st_director.delivery.deliver", side_effect=fake_deliver),
        ):
            orig_plan = proactive.plan

            def fixed_plan(cfg, store, **kw):
                return orig_plan(cfg, store, now=midday_local, today=date(2026, 12, 19), **kw)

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


class ConsolidateNoiseCleanupTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = MemoryStore(Path(self.tmp.name) / "memory.sqlite3")
        self.addCleanup(self.store.close)

    def _seed_mixed_memory(self) -> None:
        self.store.add_facts(
            "t1",
            "2026-12-18T09:00:00Z",
            [
                {"kind": "user_fact", "subject": "用户", "predicate": "动作", "object": "揣大衣兜里", "statement": "用户揣大衣兜里", "confidence": 0.9},
                {"kind": "user_fact", "subject": "用户", "predicate": "天气", "object": "下雨", "statement": "今天下雨", "confidence": 0.9},
                {"kind": "user_fact", "subject": "用户", "predicate": "是否记得", "object": "养的那只狗", "statement": "用户是否记得养的那只狗", "confidence": 0.9},
                {"kind": "user_fact", "subject": "用户", "predicate": "家人", "object": "阿贝贝", "statement": "用户家人是阿贝贝", "confidence": 0.9},
                {"kind": "in_fiction", "subject": "鼠宝", "predicate": "动作", "object": "钻大衣兜", "statement": "鼠宝钻大衣兜", "confidence": 0.9},
            ],
            scope="鼠宝",
        )
        self.store.add_open_loops(
            "t1",
            "2026-12-18T09:00:00Z",
            [
                {"subject": "用户", "intent": "去哪座寺庙化缘", "due": "2026-12-18"},
                {"subject": "用户", "intent": "逃跑", "due": "2026-12-18"},
                {"subject": "用户", "intent": "写周报", "due": "2026-12-20"},
            ],
            scope="鼠宝",
        )
        self.store.add_episodes(
            "t1",
            "2026-12-18T09:00:00Z",
            [
                {"summary": "用户现在是几点钟", "actors": ["用户"], "valence": 0.0},
                {"summary": "用户正在写周报", "actors": ["用户"], "valence": 0.3},
            ],
            scope="鼠宝",
        )

    def test_find_noise_entries_and_rule_consolidation_clean_legacy_noise_reversibly(self):
        self._seed_mixed_memory()
        noise = find_noise_entries(self.store, scope="鼠宝")
        self.assertEqual(len(noise["facts"]), 3)
        self.assertEqual(len(noise["loops"]), 2)
        self.assertEqual(len(noise["episodes"]), 1)

        health = analyze_health(self.store, scope="鼠宝")
        self.assertEqual(health["noise_facts"], 3)
        self.assertEqual(health["noise_loops"], 2)
        self.assertEqual(health["noise_episodes"], 1)
        self.assertEqual(health["noise_entries"], 6)

        # dry_run 仅预演，不改库
        preview = run_consolidate(self.store, mode="rule", dry_run=True, scope="鼠宝", max_actions=20)
        self.assertEqual(len(preview.actions), 6)
        self.assertEqual(len(self.store.list_facts(include_retracted=False, scope="鼠宝")), 5)

        # 真实执行：只清 6 条噪声，合法事实 / 戏内动作 / 真实待办 / 真实事件全部保留
        report = run_consolidate(self.store, mode="rule", dry_run=False, scope="鼠宝", max_actions=20)
        self.assertEqual(len(report.actions), 6)
        kinds = {a.kind for a in report.actions}
        self.assertEqual(kinds, {"retract_noise_fact", "close_loop", "archive_noise_episode"})

        remaining_facts = [f["object"] for f in self.store.list_facts(include_retracted=False, scope="鼠宝")]
        self.assertEqual(sorted(remaining_facts), ["钻大衣兜", "阿贝贝"])
        self.assertEqual(len(self.store.list_facts(include_retracted=True, scope="鼠宝")), 5)
        remaining_loops = [l["intent"] for l in self.store.list_open_loops("open", scope="鼠宝")]
        self.assertEqual(remaining_loops, ["写周报"])
        remaining_eps = [e["summary"] for e in self.store.list_episodes(scope="鼠宝")]
        self.assertEqual(remaining_eps, ["用户正在写周报"])

        # 可逆性验证：任选一条被清洗的事实与事件都能一键恢复
        fact_act = next(a for a in report.actions if a.kind == "retract_noise_fact")
        ep_act = next(a for a in report.actions if a.kind == "archive_noise_episode")
        self.assertTrue(self.store.restore_fact(int(fact_act.target_id), "测试撤销"))
        self.assertTrue(self.store.restore_episode(int(ep_act.target_id), "测试撤销"))


class ExpandedRealGuardsEvalTest(unittest.TestCase):
    def test_expanded_34_real_guard_cases_pass_100_percent(self):
        report = run_real_guards()
        self.assertEqual(report["cases"], 34)
        self.assertEqual(report["negative_total"], 21)
        self.assertEqual(report["positive_total"], 13)
        self.assertEqual(report["negative_block_rate"], 1.0, msg=str(report["misses"]))
        self.assertEqual(report["positive_keep_rate"], 1.0, msg=str(report["misses"]))
        self.assertEqual(report["accuracy"], 1.0)
        self.assertEqual(report["misses"], [])


if __name__ == "__main__":
    unittest.main()
