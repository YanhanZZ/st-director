"""双时态记忆账本（Bi-Temporal Memory）与 Sleep-Time 预编译记忆卡测试。"""

from __future__ import annotations

import dataclasses
import io
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from st_director import cli, director
from st_director.config import load_config
from st_director.memory.retrieve import HISTORY_HEADER, is_retrospective_query, render, select
from st_director.memory.sleeptime import (
    CARD_HEADER,
    compile_card_llm,
    compile_card_rule,
    render_compiled_card,
    run_sleeptime_cycle,
)
from st_director.memory.store import MemoryStore
from st_director.memory.worker import run_worker
from st_director.server import Handler


class BiTemporalMemoryTest(unittest.TestCase):
    def setUp(self):
        self.store = MemoryStore(":memory:")
        self.addCleanup(self.store.close)

    def test_adjudicate_newer_fact_supersedes_older_and_preserves_timeline(self):
        self.store.add_facts(
            "t1",
            "2026-01-10T08:00:00Z",
            [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "插画师", "statement": "用户是插画师", "confidence": 0.9}],
        )
        self.store.add_facts(
            "t2",
            "2026-08-15T08:00:00Z",
            [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "程序员", "statement": "用户是程序员", "confidence": 0.9}],
        )
        conflicts = self.store.list_conflicts(unresolved_only=True)
        self.assertEqual(len(conflicts), 1)

        # 采信较新的 B：A 应闭合有效期并挂接 superseded_by=B，同时 status 保持 retracted 兼容旧口径
        res = self.store.adjudicate(conflicts[0]["id"], "trust_b", "用户转行了")
        self.assertTrue(res["ok"])

        all_facts = {f["object"]: f for f in self.store.list_facts(include_retracted=True)}
        self.assertEqual(all_facts["插画师"]["status"], "retracted")
        self.assertEqual(all_facts["插画师"]["valid_until"], "2026-08-15T08:00:00Z")
        self.assertEqual(all_facts["插画师"]["superseded_by"], all_facts["程序员"]["id"])

        # 再插入一条误抽并否认（非演进）：不应进入历史时间线
        self.store.add_facts(
            "t3",
            "2026-09-01T08:00:00Z",
            [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "宇航员", "statement": "用户是宇航员", "confidence": 0.6}],
        )
        astro_id = next(f["id"] for f in self.store.list_facts(include_retracted=False) if f["object"] == "宇航员")
        self.store.retract_fact(astro_id, "误抽")

        # 时间线应只含「插画师 -> 程序员」，绝不含误抽的「宇航员」
        history = self.store.list_fact_history(predicate="职业")
        self.assertEqual([h["object"] for h in history], ["插画师", "程序员"])
        self.assertEqual(history[0]["superseded_statement"], "用户是程序员")

        # 双时态时间点快照：2026-03-01 为插画师，2026-10-01 为程序员
        snap_early = self.store.facts_as_of("2026-03-01")
        snap_late = self.store.facts_as_of("2026-10-01")
        self.assertEqual([f["object"] for f in snap_early], ["插画师"])
        self.assertEqual([f["object"] for f in snap_late], ["程序员"])

        # 撤销冲突裁决后，valid_until 和 superseded_by 必须清空
        self.assertTrue(self.store.reopen_conflict(conflicts[0]["id"]))
        reopened = {f["object"]: f for f in self.store.list_facts(include_retracted=True)}
        self.assertEqual(reopened["插画师"]["status"], "active")
        self.assertIsNone(reopened["插画师"]["valid_until"])
        self.assertIsNone(reopened["插画师"]["superseded_by"])

    def test_auto_evolve_closes_single_value_predicates_without_conflict(self):
        r1 = self.store.add_facts(
            "t1",
            "2026-02-01T09:00:00Z",
            [
                {"kind": "user_fact", "subject": "用户", "predicate": "城市", "object": "杭州", "statement": "用户住在杭州", "confidence": 0.9},
                {"kind": "user_preference", "subject": "用户", "predicate": "喜欢", "object": "拿铁", "statement": "用户喜欢拿铁", "confidence": 0.9},
            ],
            auto_evolve=True,
        )
        self.assertEqual(r1.added, 2)

        r2 = self.store.add_facts(
            "t2",
            "2026-10-01T09:00:00Z",
            [
                {"kind": "user_fact", "subject": "用户", "predicate": "城市", "object": "上海", "statement": "用户住在上海", "confidence": 0.9},
                {"kind": "user_preference", "subject": "用户", "predicate": "喜欢", "object": "手冲咖啡", "statement": "用户喜欢手冲咖啡", "confidence": 0.9},
            ],
            auto_evolve=True,
        )
        # 「城市」属于单值谓词，自动演进不产生冲突；「喜欢」允许多个偏好，按原规则挂冲突
        self.assertEqual(r2.added, 2)
        self.assertEqual(r2.conflicts, 1)

        active_cities = [f["object"] for f in self.store.list_facts(include_retracted=False) if f["predicate"] == "城市"]
        self.assertEqual(active_cities, ["上海"])
        superseded = self.store.list_superseded_facts()
        self.assertEqual(len(superseded), 1)
        self.assertEqual(superseded[0]["object"], "杭州")
        self.assertEqual(superseded[0]["valid_until"], "2026-10-01T09:00:00Z")
        self.assertEqual(self.store.stats()["facts_superseded"], 1)

    def test_retrospective_query_recalls_superseded_history_only_when_asked(self):
        self.store.add_facts(
            "t1",
            "2026-01-10T08:00:00Z",
            [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "插画师", "statement": "用户是插画师", "confidence": 0.9}],
            auto_evolve=True,
        )
        self.store.add_facts(
            "t2",
            "2026-09-10T08:00:00Z",
            [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "程序员", "statement": "用户是程序员", "confidence": 0.9}],
            auto_evolve=True,
        )

        self.assertFalse(is_retrospective_query("今天中午吃什么呀？"))
        self.assertTrue(is_retrospective_query("你记得我以前是做什么职业的吗？"))

        now = datetime(2026, 12, 20, tzinfo=timezone.utc)
        # 普通提问：绝不注入历史演进，保持零额外 token
        normal_sel = select(self.store, "今天天气真好", now=now)
        self.assertEqual(normal_sel.history, [])
        normal_text = render(normal_sel) or ""
        self.assertNotIn(HISTORY_HEADER, normal_text)

        # 回溯提问：自动召回历史区间与演进轨迹
        retro_sel = select(self.store, "你记得我以前做什么职业吗？", now=now)
        self.assertEqual(len(retro_sel.history), 1)
        self.assertIn("插画师", retro_sel.history[0].text)
        self.assertIn("2026-01-10 ~ 2026-09-10", retro_sel.history[0].text)
        self.assertIn("用户是程序员", retro_sel.history[0].text)
        retro_text = render(retro_sel, max_chars=800) or ""
        self.assertIn(HISTORY_HEADER, retro_text)
        self.assertIn("插画师", retro_text)


class SleepTimeComputeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / "memory.sqlite3"
        self.cfg = dataclasses.replace(
            load_config(),
            memory_db=self.db,
            log_dir=Path(self.tmp.name) / "logs",
            log_enabled=True,
            memory_inject=True,
            embedding_enabled=False,
            intent_enabled=False,
            tool_routing_enabled=False,
            time_inject=False,
            director_anticliche_enabled=False,
            sleeptime_enabled=True,
            sleeptime_use_llm=False,
            sleeptime_card_inject=True,
            sleeptime_card_max_chars=320,
        )
        with MemoryStore(self.db) as store:
            store.add_facts(
                "t1",
                "2026-01-10T08:00:00Z",
                [
                    {"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "插画师", "statement": "用户是插画师", "confidence": 0.9},
                    {"kind": "user_preference", "subject": "用户", "predicate": "喜欢", "object": "手冲咖啡", "statement": "用户喜欢手冲咖啡", "confidence": 0.9},
                ],
                scope="鼠宝",
                auto_evolve=True,
            )
            store.add_facts(
                "t2",
                "2026-10-10T08:00:00Z",
                [
                    {"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "独立开发者", "statement": "用户是独立开发者", "confidence": 0.9},
                ],
                scope="鼠宝",
                auto_evolve=True,
            )
            store.add_episodes(
                "t2",
                "2026-12-19T10:00:00Z",
                [{"summary": "用户把新版本上线了，心情很开心", "actors": ["用户"], "valence": 0.8}],
                scope="鼠宝",
            )
            store.add_open_loops(
                "t2",
                "2026-12-19T10:00:00Z",
                [{"subject": "用户", "intent": "周五去复查牙齿", "due": "2026-12-25"}],
                scope="鼠宝",
            )
            store.save_relationship(
                {
                    "closeness": 0.5,
                    "trust": 0.5,
                    "tension": 0.0,
                    "mood": 0.4,
                    "stage": "熟络",
                    "turns": 12,
                    "last_ts": "2026-12-19T10:00:00Z",
                },
                scope="鼠宝",
            )

    def test_compile_card_rule_and_llm_with_fallback(self):
        with MemoryStore(self.db) as store:
            text, counts = compile_card_rule(store, scope="鼠宝", max_chars=320)
            self.assertLessEqual(len(text), 320)
            self.assertIn("独立开发者", text)
            self.assertIn("手冲咖啡", text)
            self.assertIn("职业曾为插画师", text)
            self.assertIn("熟络", text)
            self.assertEqual(counts["loops_count"], 1)

            # LLM 模式正常合成 + 剥离 <think>
            llm_text, _, mode = compile_card_llm(
                self.cfg,
                store,
                scope="鼠宝",
                max_chars=260,
                llm=lambda _m: "<think>整理中</think>对方目前是独立开发者（此前做过插画师），喜欢手冲咖啡，最近新版本上线很开心。",
            )
            self.assertEqual(mode, "llm")
            self.assertNotIn("<think>", llm_text)
            self.assertIn("独立开发者", llm_text)

            # LLM 输出含 AI 元话术或异常时自动回退 rule_fallback
            fb_text, _, fb_mode = compile_card_llm(
                self.cfg,
                store,
                scope="鼠宝",
                max_chars=260,
                llm=lambda _m: "作为AI语言模型，根据以上记忆整理如下...",
            )
            self.assertEqual(fb_mode, "rule_fallback")
            self.assertIn("独立开发者", fb_text)

    def test_sleeptime_cycle_is_idempotent_via_fingerprint_and_cleans_noise(self):
        with MemoryStore(self.db) as store:
            # 塞一条可被规则清理的噪声事实（元问句谓词）
            store.add_facts(
                "t-noise",
                "2026-12-19T11:00:00Z",
                [{"kind": "user_fact", "subject": "用户", "predicate": "是否记得", "object": "名字", "statement": "用户问是否记得名字", "confidence": 0.7}],
                scope="鼠宝",
            )
            res1 = run_sleeptime_cycle(self.cfg, store, scope="鼠宝")
            self.assertGreaterEqual(res1["consolidated_actions"], 1)
            self.assertEqual(res1["cards_updated"], 1)
            self.assertEqual(res1["cards_skipped"], 0)
            card = store.get_compiled_card("鼠宝")
            self.assertIsNotNone(card)
            self.assertEqual(card["mode"], "rule")
            self.assertNotIn("是否记得", card["card_text"])

            # 无变动再跑一次：命中指纹缓存，零重算
            res2 = run_sleeptime_cycle(self.cfg, store, scope="鼠宝")
            self.assertEqual(res2["cards_updated"], 0)
            self.assertEqual(res2["cards_skipped"], 1)
            self.assertEqual(res2["cards"][0]["status"], "unchanged")

            # 新增事实后指纹变化 -> 自动触发重编
            store.add_facts(
                "t3",
                "2026-12-20T09:00:00Z",
                [{"kind": "user_preference", "subject": "用户", "predicate": "喜欢", "object": "爵士乐", "statement": "用户喜欢爵士乐", "confidence": 0.9}],
                scope="鼠宝",
            )
            res3 = run_sleeptime_cycle(self.cfg, store, scope="鼠宝")
            self.assertEqual(res3["cards_updated"], 1)
            self.assertIn("爵士乐", store.get_compiled_card("鼠宝")["card_text"])

    def test_before_request_injects_compiled_card_and_avoids_core_duplication(self):
        with MemoryStore(self.db) as store:
            run_sleeptime_cycle(self.cfg, store, scope="鼠宝")

        body = {
            "model": "m",
            "messages": [
                {"role": "system", "content": "Write 鼠宝's next reply in a fictional chat between 鼠宝 and Hayne."},
                {"role": "user", "content": "晚上好呀"},
            ],
        }
        res = director.before_request(body=body, turn_id="t-st", config=self.cfg, scope="鼠宝")
        msgs = res["body"]["messages"]
        card_msgs = [m for m in msgs if CARD_HEADER in str(m.get("content"))]
        self.assertEqual(len(card_msgs), 1)
        self.assertIn("独立开发者", card_msgs[0]["content"])

        mem_note = next(n["memory"] for n in res["notes"] if "memory" in n)
        self.assertIn("compiled_card", mem_note)
        # 静态核心画像已由预编译卡承载，动态列表 core 为空，但 open_loops 仍被动态保留
        self.assertEqual(mem_note["core"], [])
        self.assertEqual(len(mem_note["open_loops"]), 1)

    def test_worker_runs_sleeptime_when_idle(self):
        self.cfg.log_dir.mkdir(parents=True, exist_ok=True)
        reports: list[str] = []
        run_worker(
            self.cfg,
            should_run=lambda: True,
            llm=lambda _m: '{"facts":[],"episodes":[],"open_loops":[]}',
            max_cycles=1,
            on_report=reports.append,
        )
        with MemoryStore(self.db) as store:
            card = store.get_compiled_card("鼠宝")
            self.assertIsNotNone(card)
        self.assertTrue(any("[sleeptime]" in line for line in reports))

    def test_http_endpoints_and_cli_parser_for_timeline_card_and_sleeptime(self):
        def call_handler(method: str, path: str, body: dict | None = None):
            h = Handler.__new__(Handler)
            h.config = self.cfg
            h.path = path
            h.headers = {}
            h.wfile = io.BytesIO()
            captured: dict = {}

            def fake_send_json(status: int, obj: dict):
                captured["status"] = status
                captured["body"] = obj

            h._send_json = fake_send_json
            h._oai_error = lambda s, m, *_a: captured.update({"status": s, "error": m})
            if method == "GET":
                from urllib.parse import parse_qs, urlsplit

                h._handle_memory_get(urlsplit(path).path, parse_qs(urlsplit(path).query))
            else:
                h._handle_memory_post(path, body or {})
            return captured

        # POST /memory/sleeptime
        r_st = call_handler("POST", "/memory/sleeptime", {"scope": "鼠宝", "force": True})
        self.assertEqual(r_st["status"], 200)
        self.assertEqual(r_st["body"]["cards_updated"], 1)

        # GET /memory/card
        r_card = call_handler("GET", "/memory/card?scope=%E9%BC%A0%E5%AE%9D")
        self.assertEqual(r_card["status"], 200)
        self.assertIn("独立开发者", r_card["body"]["card"]["card_text"])

        # GET /memory/timeline (演进列表 + as_of 快照)
        r_tl = call_handler("GET", "/memory/timeline?predicate=%E8%81%8C%E4%B8%9A")
        self.assertEqual(r_tl["status"], 200)
        self.assertEqual([x["object"] for x in r_tl["body"]["history"]], ["插画师", "独立开发者"])

        r_snap = call_handler("GET", "/memory/timeline?as_of=2026-05-01")
        self.assertEqual(r_snap["status"], 200)
        self.assertIn("插画师", [x["object"] for x in r_snap["body"]["facts"]])
        self.assertNotIn("独立开发者", [x["object"] for x in r_snap["body"]["facts"]])

        # CLI 解析器检查
        parser = cli.build_parser()
        a1 = parser.parse_args(["memory", "timeline", "--predicate", "职业", "--as-of", "2026-05-01", "--json"])
        self.assertEqual(a1.memory_command, "timeline")
        self.assertEqual(a1.as_of, "2026-05-01")
        a2 = parser.parse_args(["memory", "sleeptime", "--scope", "鼠宝", "--llm", "--force"])
        self.assertEqual(a2.memory_command, "sleeptime")
        self.assertTrue(a2.llm)
        self.assertTrue(a2.force)

        # render_compiled_card 边界检查
        self.assertIsNone(render_compiled_card(None))
        rendered = render_compiled_card({"card_text": "对方是插画师。"})
        self.assertIn(CARD_HEADER, rendered)


if __name__ == "__main__":
    unittest.main()
