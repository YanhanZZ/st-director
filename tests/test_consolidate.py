"""后台离线记忆整理 ReAct Agent 单元测试（全部离线，零网络依赖）。"""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from st_director.cli import build_parser
from st_director.memory.consolidate import (
    ConsolidationToolkit,
    analyze_health,
    cmd_consolidate,
    find_duplicate_facts,
    find_stale_loops,
    run_consolidate,
)
from st_director.memory.store import MemoryStore


class DiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = MemoryStore(Path(self.tmp.name) / "memory.sqlite3")
        self.addCleanup(self.store.close)

    def test_find_duplicate_facts_distinguishes_duplicates_from_conflicts(self):
        self.store.add_facts(
            "t1",
            "2026-12-01T08:00:00Z",
            [
                {
                    "kind": "user_preference",
                    "subject": "用户",
                    "predicate": "喜欢",
                    "object": "手冲咖啡",
                    "statement": "用户喜欢手冲咖啡",
                    "confidence": 0.9,
                },
                {
                    "kind": "user_fact",
                    "subject": "用户",
                    "predicate": "所在城市",
                    "object": "上海",
                    "statement": "用户住在上海",
                    "confidence": 0.9,
                },
            ],
        )
        self.store.add_facts(
            "t2",
            "2026-12-02T08:00:00Z",
            [
                {
                    "kind": "user_preference",
                    "subject": "用户",
                    "predicate": "爱喝",
                    "object": "手冲咖啡",
                    "statement": "用户平时非常爱喝手冲咖啡",
                    "confidence": 0.9,
                },
                {
                    "kind": "user_fact",
                    "subject": "用户",
                    "predicate": "所在城市",
                    "object": "杭州",
                    "statement": "用户住在杭州",
                    "confidence": 0.9,
                },
            ],
        )

        pairs = find_duplicate_facts(self.store, threshold=0.65)
        self.assertEqual(len(pairs), 1)
        # 保留信息更丰富的一条，撤回更短的一条
        self.assertIn("非常爱喝手冲咖啡", pairs[0]["keep_statement"])
        self.assertEqual(pairs[0]["drop_statement"], "用户喜欢手冲咖啡")
        # 上海 vs 杭州 是冲突不是重复，不能出现在 pairs 里
        self.assertTrue(all("上海" not in p["drop_statement"] for p in pairs))

    def test_find_stale_loops_catches_episode_completed_and_overdue(self):
        self.store.add_open_loops(
            "t1",
            "2026-11-01T08:00:00Z",
            [
                {"subject": "用户", "intent": "周五去面试", "due": "2026-11-06"},
                {"subject": "用户", "intent": "去医院体检", "due": "2026-11-05"},
                {"subject": "用户", "intent": "下月考驾照", "due": "2026-12-25"},
            ],
        )
        self.store.add_episodes(
            "t2",
            "2026-11-07T10:00:00Z",
            [{"summary": "用户说周五的面试终于结束了，发挥不错", "actors": ["用户"], "valence": 0.7}],
        )

        stale = find_stale_loops(self.store, today=date(2026, 12, 1), stale_days=14)
        by_intent = {item["intent"]: item for item in stale}
        self.assertIn("周五去面试", by_intent)
        self.assertEqual(by_intent["周五去面试"]["reason_kind"], "episode_completed")
        self.assertEqual(by_intent["周五去面试"]["suggested_status"], "done")

        self.assertIn("去医院体检", by_intent)
        self.assertEqual(by_intent["去医院体检"]["reason_kind"], "overdue")
        self.assertGreaterEqual(by_intent["去医院体检"]["overdue_days"], 14)

        self.assertNotIn("下月考驾照", by_intent)


class RuleConsolidationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = MemoryStore(Path(self.tmp.name) / "memory.sqlite3")
        self.addCleanup(self.store.close)
        self.store.add_facts(
            "t1",
            "2026-11-01T08:00:00Z",
            [
                {
                    "kind": "user_preference",
                    "subject": "用户",
                    "predicate": "喜欢",
                    "object": "手冲咖啡",
                    "statement": "用户喜欢手冲咖啡",
                }
            ],
        )
        self.store.add_facts(
            "t2",
            "2026-11-02T08:00:00Z",
            [
                {
                    "kind": "user_preference",
                    "subject": "用户",
                    "predicate": "常喝",
                    "object": "手冲咖啡",
                    "statement": "用户常喝手冲咖啡",
                }
            ],
        )
        self.store.add_open_loops(
            "t1",
            "2026-11-01T08:00:00Z",
            [
                {"subject": "用户", "intent": "周五去面试", "due": "2026-11-06"},
                {"subject": "用户", "intent": "去医院体检", "due": "2026-11-05"},
            ],
        )
        self.store.add_episodes(
            "t3",
            "2026-11-07T09:00:00Z",
            [{"summary": "用户说周五面试顺利通过了", "actors": ["用户"], "valence": 0.8}],
        )

    def test_dry_run_plans_actions_without_modifying_store(self):
        report = run_consolidate(
            self.store,
            mode="rule",
            dry_run=True,
            today=date(2026, 12, 1),
            stale_days=14,
        )
        self.assertTrue(report.dry_run)
        self.assertEqual(report.stopped_reason, "rule_only")
        self.assertEqual(len(report.actions), 2)
        self.assertTrue(all(a.dry_run and not a.applied for a in report.actions))
        # 库内容纹丝不动
        self.assertEqual(len(self.store.list_facts(include_retracted=False)), 2)
        self.assertEqual(len(self.store.list_open_loops("open")), 2)

    def test_rule_mode_merges_duplicates_and_closes_completed_loop(self):
        report = run_consolidate(
            self.store,
            mode="rule",
            dry_run=False,
            today=date(2026, 12, 1),
            stale_days=14,
            auto_drop_overdue=False,
        )
        self.assertEqual(len(self.store.list_facts(include_retracted=False)), 1)
        retracted = [f for f in self.store.list_facts(include_retracted=True) if f["status"] == "retracted"]
        self.assertEqual(len(retracted), 1)
        self.assertIn("整理代理合并", retracted[0]["note"] or "")

        # 事件确认完成的待办被闭合；超期未确认的待办默认保留（auto_drop_overdue=False）
        open_loops = self.store.list_open_loops("open")
        self.assertEqual([l["intent"] for l in open_loops], ["去医院体检"])
        done_loops = self.store.list_open_loops("done")
        self.assertEqual([l["intent"] for l in done_loops], ["周五去面试"])
        self.assertIn("记忆整理完成", report.render())

    def test_auto_drop_overdue_closes_expired_loop(self):
        run_consolidate(
            self.store,
            mode="rule",
            dry_run=False,
            today=date(2026, 12, 1),
            stale_days=14,
            auto_drop_overdue=True,
        )
        self.assertEqual(self.store.list_open_loops("open"), [])
        dropped = self.store.list_open_loops("dropped")
        self.assertEqual([l["intent"] for l in dropped], ["去医院体检"])


class ReActConsolidationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = MemoryStore(Path(self.tmp.name) / "memory.sqlite3")
        self.addCleanup(self.store.close)

    def test_react_loop_resolves_conflict_and_promotes_grounded_fact(self):
        # 造一条冲突（旧住上海 -> 新住杭州）+ 两条同主题事件（日料）
        self.store.add_facts(
            "t1",
            "2026-06-01T08:00:00Z",
            [
                {
                    "kind": "user_fact",
                    "subject": "用户",
                    "predicate": "所在城市",
                    "object": "上海",
                    "statement": "用户住在上海",
                }
            ],
        )
        self.store.add_facts(
            "t2",
            "2026-12-01T08:00:00Z",
            [
                {
                    "kind": "user_fact",
                    "subject": "用户",
                    "predicate": "所在城市",
                    "object": "杭州",
                    "statement": "用户搬到杭州住了",
                }
            ],
        )
        self.store.add_episodes(
            "t3",
            "2026-12-02T12:00:00Z",
            [{"summary": "用户说周末又去吃了日料刺身，超满足", "actors": ["用户"], "valence": 0.7}],
        )
        self.store.add_episodes(
            "t4",
            "2026-12-05T19:00:00Z",
            [{"summary": "用户说下班和朋友约了家日料店", "actors": ["用户"], "valence": 0.6}],
        )

        conflict_id = self.store.list_conflicts()[0]["id"]
        ep_ids = [int(e["id"]) for e in self.store.list_episodes()]

        script = iter(
            [
                json.dumps({"thought": "先查未决冲突", "action": "list_conflicts", "args": {}}, ensure_ascii=False),
                json.dumps(
                    {
                        "thought": "杭州更新且明确搬家，采信较新的 B",
                        "action": "adjudicate_conflict",
                        "args": {"conflict_id": conflict_id, "decision": "trust_b", "reason": "搬到杭州是最新事实"},
                    },
                    ensure_ascii=False,
                ),
                json.dumps({"thought": "看看近期事件有没有重复偏好", "action": "list_episodes", "args": {}}, ensure_ascii=False),
                json.dumps(
                    {
                        "thought": "两条事件都提到吃日料，晋升为偏好",
                        "action": "promote_fact",
                        "args": {
                            "kind": "user_preference",
                            "subject": "用户",
                            "predicate": "喜欢",
                            "obj": "日料",
                            "statement": "用户喜欢吃日料",
                            "evidence_episode_ids": ep_ids,
                            "reason": "多次主动吃日料",
                        },
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {"thought": "整理完成", "action": "finish", "args": {"summary": "已裁决搬家冲突并晋升日料偏好"}},
                    ensure_ascii=False,
                ),
            ]
        )

        report = run_consolidate(
            self.store,
            llm=lambda messages: next(script),
            mode="react",
            dry_run=False,
            max_steps=8,
        )

        self.assertEqual(report.stopped_reason, "finished")
        self.assertEqual(report.summary, "已裁决搬家冲突并晋升日料偏好")
        self.assertEqual(len(self.store.list_conflicts(unresolved_only=True)), 0)
        active_stmts = [f["statement"] for f in self.store.list_facts(include_retracted=False)]
        self.assertIn("用户搬到杭州住了", active_stmts)
        self.assertNotIn("用户住在上海", active_stmts)
        self.assertIn("用户喜欢吃日料", active_stmts)

    def test_hybrid_skips_llm_when_memory_is_already_healthy(self):
        self.store.add_facts(
            "t1",
            "2026-12-01T08:00:00Z",
            [
                {
                    "kind": "user_fact",
                    "subject": "用户",
                    "predicate": "职业",
                    "object": "插画师",
                    "statement": "用户是插画师",
                }
            ],
        )

        def boom(_messages):
            raise AssertionError("记忆库已健康时 hybrid 模式不应调用 LLM")

        report = run_consolidate(self.store, llm=boom, mode="hybrid")
        self.assertEqual(report.stopped_reason, "finished")
        self.assertEqual(report.actions, [])

    def test_guardrails_block_ungrounded_promote_cross_kind_and_write_budget(self):
        self.store.add_facts(
            "t1",
            "2026-12-01T08:00:00Z",
            [
                {
                    "kind": "user_fact",
                    "subject": "用户",
                    "predicate": "职业",
                    "object": "插画师",
                    "statement": "用户是插画师",
                },
                {
                    "kind": "in_fiction",
                    "subject": "用户",
                    "predicate": "职业",
                    "object": "插画师",
                    "statement": "用户是插画师",
                },
            ],
        )
        self.store.add_episodes(
            "t2",
            "2026-12-02T08:00:00Z",
            [{"summary": "用户说今天加班很累", "actors": ["用户"], "valence": -0.5}],
        )
        facts = sorted(self.store.list_facts(include_retracted=False), key=lambda x: x["id"])
        ep_id = int(self.store.list_episodes()[0]["id"])
        tk = ConsolidationToolkit(self.store, max_actions=1)

        # 1) 拒绝跨类型合并
        obs1, m1 = tk.execute(
            "retract_duplicate_fact",
            {"keep_id": facts[0]["id"], "drop_id": facts[1]["id"], "reason": "测试跨类型"},
        )
        self.assertFalse(obs1["ok"])
        self.assertFalse(m1)

        # 2) 拒绝无依据晋升（事件里压根没提过「潜水」）
        obs2, m2 = tk.execute(
            "promote_fact",
            {
                "kind": "user_preference",
                "subject": "用户",
                "predicate": "喜欢",
                "obj": "潜水",
                "statement": "用户喜欢潜水",
                "evidence_episode_ids": [ep_id],
            },
        )
        self.assertFalse(obs2["ok"])
        self.assertFalse(m2)
        self.assertIn("找不到依据", obs2["error"])

        # 3) 拒绝缺少 evidence_episode_ids
        obs3, m3 = tk.execute(
            "promote_fact",
            {
                "kind": "user_preference",
                "subject": "用户",
                "predicate": "喜欢",
                "obj": "加班",
                "statement": "用户喜欢加班",
                "evidence_episode_ids": [],
            },
        )
        self.assertFalse(obs3["ok"])
        self.assertFalse(m3)

        # 4) 写操作上限（max_actions=1）生效
        self.store.add_open_loops("t1", "2026-12-01T08:00:00Z", [{"subject": "用户", "intent": "买猫粮"}])
        self.store.add_open_loops("t1", "2026-12-01T08:00:00Z", [{"subject": "用户", "intent": "寄快递"}])
        loops = self.store.list_open_loops("open")
        ok1, mut1 = tk.execute("close_open_loop", {"loop_id": loops[0]["id"], "status": "done", "reason": "ok"})
        ok2, mut2 = tk.execute("close_open_loop", {"loop_id": loops[1]["id"], "status": "done", "reason": "over"})
        self.assertTrue(ok1["ok"] and mut1)
        self.assertFalse(ok2["ok"] or mut2)
        self.assertIn("上限", ok2["error"])

    def test_react_detects_repeated_call_and_recovers_from_single_bad_json(self):
        script = iter(
            [
                "不是 JSON 的废话",
                json.dumps({"thought": "先看健康度", "action": "inspect_health", "args": {}}, ensure_ascii=False),
                json.dumps({"thought": "再看一次", "action": "inspect_health", "args": {}}, ensure_ascii=False),
                json.dumps({"thought": "结束了", "action": "finish", "args": {"summary": "盘点完毕"}}, ensure_ascii=False),
            ]
        )
        report = run_consolidate(self.store, llm=lambda _: next(script), mode="react", max_steps=6)
        self.assertEqual(report.stopped_reason, "finished")
        self.assertEqual(report.summary, "盘点完毕")
        # 第二次重复 inspect_health 必须被防死循环拦截
        self.assertIn("禁止连续重复", report.steps[1].observation.get("error", ""))

    def test_cli_consolidate_rule_only_dry_run_json(self):
        import io
        from contextlib import redirect_stdout

        parser = build_parser()
        args = parser.parse_args(["memory", "consolidate", "--rule-only", "--dry-run", "--json"])
        cfg = SimpleNamespace(
            memory_db=Path(self.tmp.name) / "memory.sqlite3",
            memory_consolidate_max_steps=8,
            memory_consolidate_max_actions=10,
            memory_consolidate_stale_days=14,
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cmd_consolidate(cfg, args)
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["mode"], "rule")
        self.assertTrue(parsed["dry_run"])
        self.assertIn("health_before", parsed)

    def test_http_health_and_consolidate_routes(self):
        import dataclasses

        from st_director.config import load_config
        from st_director.server import Handler

        cfg = dataclasses.replace(load_config(), memory_db=Path(self.tmp.name) / "memory.sqlite3")
        responses: list[tuple[int, dict]] = []

        handler = Handler.__new__(Handler)
        handler.config = cfg
        handler.headers = {}
        handler.path = "/memory/health"
        handler._send_json = lambda code, data: responses.append((code, data))
        handler._oai_error = lambda code, msg, *a, **kw: responses.append((code, {"error": msg}))

        handler._handle_memory_get("/memory/health", {})
        self.assertEqual(responses[-1][0], 200)
        self.assertIn("health", responses[-1][1])

        handler.path = "/memory/consolidate"
        handler._handle_memory_post("/memory/consolidate", {"mode": "rule", "dry_run": True})
        self.assertEqual(responses[-1][0], 200)
        self.assertEqual(responses[-1][1]["mode"], "rule")
        self.assertTrue(responses[-1][1]["dry_run"])


class EpisodeDedupAndArchiveTest(unittest.TestCase):
    """验证事件同日写入去重与离线重复事件识别/可逆归档。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = MemoryStore(Path(self.tmp.name) / "memory.sqlite3")
        self.addCleanup(self.store.close)

    def test_add_episodes_dedups_same_day_canonical_and_enriches_valence(self):
        n1 = self.store.add_episodes(
            "t1",
            "2026-12-07T08:00:00Z",
            [{"summary": "用户今天被上司骂了，很难受", "actors": ["用户"], "valence": 0.0}],
        )
        # 同日不同 turn_id、去掉「今天」前缀且带真实情绪价 -> 不新增重复行，但补全 valence
        n2 = self.store.add_episodes(
            "t2",
            "2026-12-07T09:00:00Z",
            [{"summary": "用户被上司骂了，很难受", "actors": ["用户"], "valence": -0.6}],
        )
        self.assertEqual(n1, 1)
        self.assertEqual(n2, 0)
        eps = self.store.list_episodes()
        self.assertEqual(len(eps), 1)
        self.assertAlmostEqual(eps[0]["valence"], -0.6)

    def test_consolidate_archives_cross_day_duplicate_episodes_keeping_emotional_one(self):
        from st_director.memory.consolidate import find_duplicate_episodes

        # 模拟跨午夜/清理降级导致的重复事件（带情绪的 12-07 与 valence=0 的 12-08）
        self.store.add_episodes(
            "t1",
            "2026-12-07T23:50:00Z",
            [{"summary": "用户被上司骂了，很难受", "actors": ["用户"], "valence": -0.6}],
        )
        self.store.add_episodes(
            "t2",
            "2026-12-08T00:05:00Z",
            [{"summary": "用户今天被上司骂了，很难受", "actors": ["用户"], "valence": 0.0}],
        )
        # 5 天后的相似事件不应被误合并
        self.store.add_episodes(
            "t3",
            "2026-12-15T10:00:00Z",
            [{"summary": "用户被上司骂了，很难受", "actors": ["用户"], "valence": -0.5}],
        )

        pairs = find_duplicate_episodes(self.store, threshold=0.75, max_day_gap=2)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["keep_summary"], "用户被上司骂了，很难受")
        self.assertEqual(pairs[0]["drop_summary"], "用户今天被上司骂了，很难受")

        health = analyze_health(self.store)
        self.assertEqual(health["duplicate_episodes"], 1)

        report = run_consolidate(self.store, mode="rule", dry_run=False)
        self.assertEqual(len(report.actions), 1)
        self.assertEqual(report.actions[0].kind, "archive_duplicate_episode")
        self.assertEqual(len(self.store.list_episodes()), 2)
        self.assertEqual(self.store.stats()["episodes"], 2)
        self.assertEqual(self.store.stats()["episodes_archived"], 1)
        self.assertEqual(len(self.store.list_episodes(include_archived=True)), 3)

    def test_polarity_conflict_blocks_false_duplicate_facts_and_episodes(self):
        from st_director.memory.consolidate import find_duplicate_episodes, find_duplicate_facts

        # 肯定 vs 否定事件绝不误合并；同为否定的近重复事件仍正常合并
        self.store.add_episodes(
            "t1",
            "2026-12-18T08:40:00Z",
            [{"summary": "用户今天有喝奶茶", "actors": ["用户"], "valence": 0.2}],
        )
        self.store.add_episodes(
            "t2",
            "2026-12-18T08:50:00Z",
            [{"summary": "用户今天还没有喝奶茶", "actors": ["用户"], "valence": -0.1}],
        )
        self.store.add_episodes(
            "t3",
            "2026-12-18T09:00:00Z",
            [{"summary": "用户今天没有喝奶茶", "actors": ["用户"], "valence": 0.0}],
        )
        ep_pairs = find_duplicate_episodes(self.store, threshold=0.75, max_day_gap=2)
        self.assertEqual(len(ep_pairs), 1)
        self.assertNotIn("用户今天有喝奶茶", (ep_pairs[0]["keep_summary"], ep_pairs[0]["drop_summary"]))

        # 肯定 vs 否定偏好事实绝不误判为重复
        self.store.add_facts(
            "f1",
            "2026-12-18T08:00:00Z",
            [
                {
                    "kind": "user_preference",
                    "subject": "用户",
                    "predicate": "喜欢",
                    "object": "牛奶",
                    "statement": "用户喜欢喝牛奶",
                    "confidence": 0.8,
                },
                {
                    "kind": "user_preference",
                    "subject": "用户",
                    "predicate": "不喜欢",
                    "object": "牛奶",
                    "statement": "用户不喜欢喝牛奶",
                    "confidence": 0.9,
                },
            ],
        )
        fact_pairs = find_duplicate_facts(self.store, threshold=0.65)
        self.assertEqual(fact_pairs, [])


if __name__ == "__main__":
    unittest.main()
