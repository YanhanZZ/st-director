"""记忆模块单元测试：不联网，用 stub LLM。

    python -m unittest tests.test_memory -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from st_director.memory.extract import (
    ParseError,
    build_messages,
    content_to_text,
    extract_turn,
    parse_extraction,
    turn_texts,
)
from st_director.memory.runner import run_extract, skip_reason
from st_director.memory.store import MemoryStore


def make_record(
    turn_id="t1",
    user="我喜欢喝咖啡",
    assistant="好的，我记住了。",
    ts="2026-12-07T08:00:00.000Z",
    status=200,
    error=None,
    source=None,
    content=None,
):
    return {
        "schema": "st-director.trajectory.v1",
        "turn_id": turn_id,
        "ts_start": ts,
        "request": {
            "model": "m",
            "stream": True,
            "params": {},
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": content if content is not None else user},
            ],
        },
        "upstream": {"base_url": "x", "status": status},
        "response": {"content": assistant, "finish_reason": "stop"},
        "client": {"ip": "127.0.0.1", "ua": "node-fetch", "source": source},
        "error": error,
    }


def stub_llm(payload):
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)

    def call(messages):
        return text

    return call


def exploding_llm(message="boom"):
    def call(messages):
        raise RuntimeError(message)

    return call


GOOD_PAYLOAD = {
    "facts": [
        {
            "kind": "user_preference",
            "subject": "用户",
            "predicate": "喜欢",
            "object": "咖啡",
            "statement": "用户喜欢咖啡",
            "confidence": 0.9,
        }
    ],
    "episodes": [{"summary": "用户说自己喜欢喝咖啡", "actors": ["用户"], "valence": 0.4}],
}


class ParseTest(unittest.TestCase):
    def test_plain_json(self):
        facts, episodes, warnings = parse_extraction(json.dumps(GOOD_PAYLOAD, ensure_ascii=False))
        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0]["kind"], "user_preference")
        self.assertEqual(facts[0]["object"], "咖啡")
        self.assertEqual(len(episodes), 1)
        self.assertEqual(warnings, [])

    def test_fenced_json(self):
        text = "```json\n" + json.dumps(GOOD_PAYLOAD, ensure_ascii=False) + "\n```"
        facts, _, warnings = parse_extraction(text)
        self.assertEqual(len(facts), 1)
        self.assertEqual(warnings, [])

    def test_json_with_prose_around(self):
        text = "好的，结果如下：\n" + json.dumps(GOOD_PAYLOAD, ensure_ascii=False) + "\n希望有帮助。"
        facts, _, _ = parse_extraction(text)
        self.assertEqual(len(facts), 1)

    def test_no_json_raises(self):
        with self.assertRaises(ParseError):
            parse_extraction("抱歉，我无法抽取。")

    def test_empty_payload_is_fine(self):
        facts, episodes, _ = parse_extraction('{"facts":[],"episodes":[]}')
        self.assertEqual(facts, [])
        self.assertEqual(episodes, [])

    def test_invalid_kind_dropped_with_warning(self):
        payload = {"facts": [{"kind": "random", "subject": "a", "predicate": "b", "object": "c"}]}
        facts, _, warnings = parse_extraction(json.dumps(payload))
        self.assertEqual(facts, [])
        self.assertTrue(any("kind 非法" in w for w in warnings))

    def test_missing_fields_dropped(self):
        payload = {"facts": [{"kind": "user_fact", "subject": "用户", "predicate": "职业"}]}
        facts, _, warnings = parse_extraction(json.dumps(payload))
        self.assertEqual(facts, [])
        self.assertTrue(any("缺 subject" in w for w in warnings))

    def test_confidence_and_valence_clamped(self):
        payload = {
            "facts": [
                {"kind": "user_fact", "subject": "用户", "predicate": "年龄", "object": "26", "confidence": 7}
            ],
            "episodes": [{"summary": "s", "valence": -9}],
        }
        facts, episodes, _ = parse_extraction(json.dumps(payload))
        self.assertEqual(facts[0]["confidence"], 1.0)
        self.assertEqual(episodes[0]["valence"], -1.0)

    def test_statement_defaults_to_triple(self):
        payload = {"facts": [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "插画师"}]}
        facts, _, _ = parse_extraction(json.dumps(payload))
        self.assertEqual(facts[0]["statement"], "用户职业插画师")

    def test_non_numeric_confidence_falls_back(self):
        payload = {
            "facts": [
                {"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "插画师", "confidence": "高"}
            ]
        }
        facts, _, warnings = parse_extraction(json.dumps(payload))
        self.assertEqual(facts[0]["confidence"], 0.5)
        self.assertTrue(any("不是数字" in w for w in warnings))


class ContentTest(unittest.TestCase):
    def test_content_to_text_handles_parts(self):
        content = [
            {"type": "text", "text": "你好"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,xxx"}},
            {"type": "text", "text": "在吗"},
        ]
        self.assertEqual(content_to_text(content), "你好\n在吗")

    def test_turn_texts_picks_last_user_message(self):
        record = make_record()
        record["request"]["messages"].append({"role": "assistant", "content": "上一轮"})
        record["request"]["messages"].append({"role": "user", "content": "最新这句"})
        user_text, assistant_text = turn_texts(record)
        self.assertEqual(user_text, "最新这句")
        self.assertEqual(assistant_text, "好的，我记住了。")

    def test_build_messages_truncates_long_excerpt(self):
        messages = build_messages("用" * 5000, "助" * 5000)
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("…", messages[1]["content"])
        self.assertLess(len(messages[1]["content"]), 2000)


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = MemoryStore(Path(self.tmp.name) / "memory.sqlite3")
        self.addCleanup(self.store.close)

    def test_dedupes_identical_fact(self):
        fact = {"kind": "user_preference", "subject": "用户", "predicate": "喜欢", "object": "咖啡"}
        first = self.store.add_facts("t1", "2026-12-07T08:00:00.000Z", [fact])
        second = self.store.add_facts("t2", "2026-12-07T08:01:00.000Z", [dict(fact)])
        self.assertEqual((first.added, first.duplicates), (1, 0))
        self.assertEqual((second.added, second.duplicates), (0, 1))
        self.assertEqual(self.store.stats()["facts"], 1)

    def test_normalizes_whitespace(self):
        self.store.add_facts("t1", "ts", [{"kind": "user_fact", "subject": " 用户 ", "predicate": "职业", "object": "插画师"}])
        result = self.store.add_facts("t2", "ts", [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": " 插画师 "}])
        self.assertEqual(result.duplicates, 1)

    def test_flags_conflict_on_different_object(self):
        self.store.add_facts("t1", "ts", [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "插画师"}])
        result = self.store.add_facts("t2", "ts", [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "程序员"}])
        self.assertEqual(result.conflicts, 1)
        conflicts = self.store.list_conflicts()
        self.assertEqual(len(conflicts), 1)
        self.assertIn("插画师", conflicts[0]["a_statement"] + conflicts[0]["b_statement"])

    def test_no_conflict_across_kinds(self):
        self.store.add_facts("t1", "ts", [{"kind": "user_fact", "subject": "用户", "predicate": "喜欢", "object": "咖啡"}])
        result = self.store.add_facts("t2", "ts", [{"kind": "in_fiction", "subject": "用户", "predicate": "喜欢", "object": "咖啡"}])
        self.assertEqual(result.conflicts, 0)

    def test_conflict_pair_not_duplicated(self):
        base = {"kind": "user_fact", "subject": "用户", "predicate": "职业"}
        self.store.add_facts("t1", "ts", [{**base, "object": "插画师"}])
        self.store.add_facts("t2", "ts", [{**base, "object": "程序员"}])
        result = self.store.add_facts("t3", "ts", [{**base, "object": "程序员"}])
        self.assertEqual(result.duplicates, 1)
        self.assertEqual(len(self.store.list_conflicts()), 1)

    def test_episode_dedup_within_turn(self):
        episode = {"summary": "用户说喜欢咖啡", "actors": ["用户"], "valence": 0.4}
        self.assertEqual(self.store.add_episodes("t1", "ts", [episode]), 1)
        self.assertEqual(self.store.add_episodes("t1", "ts", [episode]), 0)

    def test_processed_status_roundtrip(self):
        self.assertIsNone(self.store.processed_status("t1"))
        self.store.mark_processed("t1", "extracted", facts_added=2)
        self.assertEqual(self.store.processed_status("t1"), "extracted")
        self.store.mark_processed("t1", "parse_error", error="bad")
        self.assertEqual(self.store.processed_status("t1"), "parse_error")


class ExtractTurnTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = MemoryStore(Path(self.tmp.name) / "memory.sqlite3")
        self.addCleanup(self.store.close)
        self.record = make_record()

    def test_writes_facts_with_provenance(self):
        result = extract_turn(self.store, self.record, llm=stub_llm(GOOD_PAYLOAD))
        self.assertEqual(result.status, "extracted")
        self.assertEqual(result.added, 1)
        self.assertEqual(result.episodes_added, 1)
        facts = self.store.list_facts()
        self.assertEqual(facts[0]["turn_id"], "t1")
        self.assertEqual(facts[0]["turn_ts"], "2026-12-07T08:00:00.000Z")
        self.assertEqual(self.store.processed_status("t1"), "extracted")

    def test_dry_run_writes_nothing(self):
        result = extract_turn(self.store, self.record, llm=stub_llm(GOOD_PAYLOAD), dry_run=True)
        self.assertEqual(result.status, "dry_run")
        self.assertEqual(len(result.facts), 1)
        self.assertEqual(self.store.stats()["facts"], 0)
        self.assertIsNone(self.store.processed_status("t1"))

    def test_llm_error_is_recorded(self):
        result = extract_turn(self.store, self.record, llm=exploding_llm("connection reset"))
        self.assertEqual(result.status, "llm_error")
        self.assertIn("connection reset", result.error)
        self.assertEqual(self.store.processed_status("t1"), "llm_error")

    def test_parse_error_keeps_raw_output(self):
        result = extract_turn(self.store, self.record, llm=stub_llm("我不知道怎么抽"))
        self.assertEqual(result.status, "parse_error")
        self.assertIn("我不知道", result.raw_output)
        self.assertEqual(self.store.processed_status("t1"), "parse_error")

    def test_warnings_are_returned(self):
        payload = {"facts": [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "插画师"}, {"kind": "bogus"}]}
        result = extract_turn(self.store, self.record, llm=stub_llm(payload))
        self.assertEqual(result.status, "extracted")
        self.assertEqual(result.added, 1)
        self.assertTrue(result.warnings)


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.log_dir = self.root / "logs"
        self.log_dir.mkdir()
        self.config = SimpleNamespace(
            log_dir=self.log_dir, memory_db=self.root / "memory.sqlite3"
        )

    def write(self, records):
        with (self.log_dir / "trajectory-2026-12-07.jsonl").open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def test_skips_preflight_error_and_empty(self):
        self.write(
            [
                make_record(turn_id="ok", user="我喜欢咖啡", assistant="记住了"),
                make_record(turn_id="pre", source="preflight"),
                make_record(turn_id="err", error={"stage": "upstream_response"}),
                make_record(turn_id="bad", status=500),
                make_record(turn_id="empty", assistant=""),
            ]
        )
        report = run_extract(self.config, llm=stub_llm(GOOD_PAYLOAD))
        self.assertEqual(report.scanned, 5)
        self.assertEqual(len(report.results), 1)
        self.assertEqual(report.results[0].turn_id, "ok")
        self.assertEqual(report.skipped.get("预检流量"), 1)
        self.assertEqual(report.skipped.get("上游出错"), 1)
        self.assertEqual(report.skipped.get("助手正文为空"), 1)

    def test_second_run_is_idempotent(self):
        self.write([make_record(turn_id="ok")])
        first = run_extract(self.config, llm=stub_llm(GOOD_PAYLOAD))
        second = run_extract(self.config, llm=stub_llm(GOOD_PAYLOAD))
        self.assertEqual(first.counts()["facts_added"], 1)
        self.assertEqual(second.counts()["facts_added"], 0)
        self.assertEqual(second.skipped.get("已处理过"), 1)

    def test_dry_run_does_not_mark_processed(self):
        self.write([make_record(turn_id="ok")])
        run_extract(self.config, llm=stub_llm(GOOD_PAYLOAD), dry_run=True)
        report = run_extract(self.config, llm=stub_llm(GOOD_PAYLOAD))
        self.assertEqual(report.counts()["facts_added"], 1)

    def test_since_filter(self):
        self.write(
            [
                make_record(turn_id="old", ts="2026-12-07T07:00:00.000Z"),
                make_record(turn_id="new", ts="2026-12-07T09:00:00.000Z"),
            ]
        )
        report = run_extract(self.config, llm=stub_llm(GOOD_PAYLOAD), since="2026-12-07T08:00:00Z")
        self.assertEqual([r.turn_id for r in report.results], ["new"])
        self.assertEqual(report.skipped.get("早于 --since"), 1)

    def test_bad_since_raises(self):
        self.write([make_record()])
        with self.assertRaises(ValueError):
            run_extract(self.config, llm=stub_llm(GOOD_PAYLOAD), since="昨天")

    def test_limit(self):
        self.write([make_record(turn_id=f"t{i}") for i in range(5)])
        report = run_extract(self.config, llm=stub_llm(GOOD_PAYLOAD), limit=2)
        self.assertEqual(len(report.results), 2)
        self.assertEqual(report.skipped.get("超过 --limit"), 3)

    def test_retry_failed(self):
        self.write([make_record(turn_id="ok")])
        run_extract(self.config, llm=exploding_llm())
        blocked = run_extract(self.config, llm=stub_llm(GOOD_PAYLOAD))
        self.assertEqual(len(blocked.results), 0)
        retried = run_extract(self.config, llm=stub_llm(GOOD_PAYLOAD), retry_failed=True)
        self.assertEqual(len(retried.results), 1)
        self.assertEqual(retried.counts()["facts_added"], 1)

    def test_bad_json_line_is_ignored(self):
        path = self.log_dir / "trajectory-2026-12-07.jsonl"
        path.write_text("{不是 json\n" + json.dumps(make_record(turn_id="ok"), ensure_ascii=False) + "\n", encoding="utf-8")
        report = run_extract(self.config, llm=stub_llm(GOOD_PAYLOAD))
        self.assertEqual(report.scanned, 1)
        self.assertEqual(len(report.results), 1)

    def test_skip_reason_returns_none_for_good_record(self):
        self.assertIsNone(
            skip_reason(make_record(), include_preflight=False, since=None, store=None, retry_failed=False)
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
