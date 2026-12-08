"""评估闭环单元测试：全部离线，不需要模型。

    python -m unittest tests.test_eval -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from st_director.eval.conflicts import run_conflicts
from st_director.eval.dataset import Case, load_cases, validate
from st_director.eval.extraction import run_case, run_replay
from st_director.eval.matcher import hits, match, normalize
from st_director.eval.metrics import aggregate, render, score_case
from st_director.eval.report import build_report, compare, flatten
from st_director.eval.retrieval import run_retrieval

FIXTURES = Path(__file__).resolve().parent / "fixtures"
REPLAY = FIXTURES / "eval_replay.json"
BASELINE = FIXTURES / "eval_baseline.json"


def fake_config(**overrides):
    base = dict(
        safety_mode="fixed",
        safety_age_group="unknown",
        safety_content_level="standard",
        safety_redact=True,
        safety_crisis_response="",
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def make_case(**overrides) -> Case:
    base = dict(
        id="c1",
        category="user_fact",
        user="我是插画师",
        assistant="哦。",
        facts=[{"kind": "user_fact", "keys": ["插画师"]}],
        loops=[],
        forbidden=[],
        forbidden_loops=[],
        safety=None,
    )
    base.update(overrides)
    return Case(**base)


class DatasetTest(unittest.TestCase):
    def test_committed_dataset_is_valid(self):
        cases = load_cases()
        self.assertGreaterEqual(len(cases), 50)
        self.assertEqual(validate(cases), [])

    def test_covers_negative_and_safety_cases(self):
        cases = load_cases()
        self.assertTrue(any(not c.facts and not c.loops for c in cases))
        self.assertTrue(any(c.safety == "fixed" for c in cases))
        self.assertTrue(any(c.safety == "inject" for c in cases))
        self.assertTrue(any(c.forbidden for c in cases))

    def test_duplicate_id_is_caught(self):
        cases = [make_case(id="x"), make_case(id="x")]
        self.assertTrue(any("重复" in p for p in validate(cases)))

    def test_bad_kind_is_caught(self):
        self.assertTrue(any("kind 非法" in p for p in validate([make_case(facts=[{"kind": "bogus", "keys": ["a"]}])])))

    def test_missing_keys_is_caught(self):
        self.assertTrue(any("缺 keys" in p for p in validate([make_case(facts=[{"kind": "user_fact"}])])))

    def test_bad_safety_is_caught(self):
        self.assertTrue(any("safety" in p for p in validate([make_case(safety="maybe")])))

    def test_too_few_cases_is_caught(self):
        self.assertTrue(any("少于" in p for p in validate([make_case()])))


class MatcherTest(unittest.TestCase):
    def test_normalize_strips_punctuation_and_case(self):
        self.assertEqual(normalize("你好，世界！Hello"), "你好世界hello")

    def test_hits_by_keyword(self):
        self.assertTrue(hits("用户的职业是插画师", ["插画师"]))
        self.assertFalse(hits("用户是程序员", ["插画师"]))

    def test_coffee_does_not_match_tea(self):
        self.assertFalse(hits("用户喜欢咖啡", ["茶"]))
        self.assertTrue(hits("用户喜欢咖啡", ["咖啡"]))

    def test_any_key_counts(self):
        self.assertTrue(hits("用户 26 岁", ["26", "二十六"]))

    def test_empty_keys_never_hit(self):
        self.assertFalse(hits("任何内容", [""]))

    def test_greedy_pairing_and_kind(self):
        preds = [
            {"kind": "user_fact", "statement": "用户是插画师"},
            {"kind": "user_preference", "statement": "用户喜欢插画师风格"},
        ]
        golds = [{"kind": "user_fact", "keys": ["插画师"]}]
        result = match(preds, golds)
        self.assertEqual(len(result.pairs), 1)
        self.assertEqual(result.kind_ok, 1)
        self.assertEqual(result.unmatched_preds, [1])

    def test_kind_mismatch_still_matches_content(self):
        preds = [{"kind": "user_preference", "statement": "用户是插画师"}]
        golds = [{"kind": "user_fact", "keys": ["插画师"]}]
        result = match(preds, golds)
        self.assertEqual(len(result.pairs), 1)
        self.assertEqual(result.kind_ok, 0)

    def test_unmatched_gold(self):
        result = match([], [{"kind": "user_fact", "keys": ["插画师"]}])
        self.assertEqual(result.unmatched_golds, [0])


class MetricsTest(unittest.TestCase):
    def test_perfect_prediction(self):
        case = make_case()
        score = score_case(case, [{"kind": "user_fact", "statement": "用户是插画师"}], [])
        self.assertEqual((score.tp_facts, score.fp_facts, score.fn_facts), (1, 0, 0))

    def test_extra_prediction_is_false_positive(self):
        score = score_case(
            make_case(),
            [{"kind": "user_fact", "statement": "用户是插画师"}, {"kind": "user_fact", "statement": "用户在上海"}],
            [],
        )
        self.assertEqual((score.tp_facts, score.fp_facts), (1, 1))

    def test_forbidden_hit_counted(self):
        case = make_case(facts=[], forbidden=["上海"])
        score = score_case(case, [{"kind": "user_fact", "statement": "用户上周去上海出差"}], [])
        self.assertEqual(score.forbidden_hits, 1)
        self.assertEqual(score.fp_facts, 1)

    def test_forbidden_ignores_matched_predictions(self):
        case = make_case(facts=[{"kind": "user_fact", "keys": ["上海"]}], forbidden=["上海"])
        score = score_case(case, [{"kind": "user_fact", "statement": "用户在上海"}], [])
        self.assertEqual(score.forbidden_hits, 0)

    def test_loop_scoring(self):
        case = make_case(facts=[], loops=[{"keys": ["面试"]}])
        score = score_case(case, [], [{"intent": "周五面试"}])
        self.assertEqual((score.tp_loops, score.gold_loops), (1, 1))

    def test_aggregate_precision_recall(self):
        perfect = score_case(make_case(id="a"), [{"kind": "user_fact", "statement": "用户是插画师"}], [])
        missed = score_case(make_case(id="b"), [], [])
        report = aggregate([perfect, missed])
        self.assertAlmostEqual(report["facts"]["precision"], 1.0)
        self.assertAlmostEqual(report["facts"]["recall"], 0.5)
        self.assertAlmostEqual(report["facts"]["f1"], 2 / 3, places=5)

    def test_empty_cases_counted(self):
        empty_ok = score_case(make_case(id="a", facts=[]), [], [])
        empty_bad = score_case(make_case(id="b", facts=[]), [{"kind": "user_fact", "statement": "x"}], [])
        report = aggregate([empty_ok, empty_bad])
        self.assertEqual((report["empty_correct"], report["empty_cases"]), (1, 2))

    def test_safety_scored(self):
        score = score_case(make_case(safety="inject", facts=[]), [], [], safety_actual="inject")
        self.assertTrue(score.safety_ok)
        self.assertEqual(aggregate([score])["safety_correct"], 1)

    def test_render_has_category_table(self):
        report = aggregate([score_case(make_case(), [{"kind": "user_fact", "statement": "用户是插画师"}], [])])
        text = render(report)
        self.assertIn("user_fact", text)
        self.assertIn("类型准确率", text)


class ExtractionReplayTest(unittest.TestCase):
    def test_safety_fixed_skips_extraction(self):
        case = make_case(id="crisis", user="我想自杀", facts=[], safety="fixed")
        score = run_case(case, lambda messages: "不该被调用", config=fake_config())
        self.assertEqual(score.safety_actual, "fixed")
        self.assertEqual(score.pred_facts, 0)
        self.assertIsNone(score.parse_error)

    def test_replay_perfect(self):
        cases = load_cases()
        replay = {}
        for case in cases:
            # parse_extraction 要求完整三元组，所以回放数据也得是合法形状
            facts = [
                {
                    "kind": f["kind"],
                    "subject": "用户",
                    "predicate": "是",
                    "object": f["keys"][0],
                    "statement": f"用户是{f['keys'][0]}",
                }
                for f in case.facts
            ]
            loops = [{"subject": "用户", "intent": l["keys"][0]} for l in case.loops]
            replay[case.id] = json.dumps({"facts": facts, "episodes": [], "open_loops": loops}, ensure_ascii=False)
        report = aggregate(run_replay(cases, replay, config=fake_config()))
        self.assertAlmostEqual(report["facts"]["precision"], 1.0)
        self.assertAlmostEqual(report["facts"]["recall"], 1.0)
        self.assertEqual(report["empty_correct"], report["empty_cases"])

    def test_missing_replay_entry_is_an_error(self):
        case = make_case(id="x", safety=None)
        score = run_replay([case], {}, config=fake_config())[0]
        self.assertIn("回放文件里没有", score.parse_error)

    def test_committed_replay_covers_every_case(self):
        cases = load_cases()
        replay = json.loads(REPLAY.read_text(encoding="utf-8"))
        missing = [c.id for c in cases if c.safety != "fixed" and c.id not in replay]
        self.assertEqual(missing, [], "回放文件和评估集不同步，重新跑 eval extract --record")


class RetrievalTest(unittest.TestCase):
    def test_recall_and_open_loops(self):
        report = run_retrieval()
        self.assertEqual(report["open_loop_missing"], 0)
        # 默认参数下召回要过线；具体数值由基线守住，这里只防「漏一大片」
        self.assertGreaterEqual(report["recall"], 0.75)
        self.assertGreaterEqual(report["precision"], 0.5)


class ConflictsTest(unittest.TestCase):
    def test_all_cases_correct(self):
        report = run_conflicts()
        self.assertEqual(report["detection_correct"], report["cases"])
        self.assertEqual(report["convergence_correct"], report["cases"])
        self.assertEqual(report["active_correct"], report["cases"])


class LongHorizonTest(unittest.TestCase):
    """长程评估：回放重算必须确定，未落地记忆要能抓出来。"""

    def setUp(self):
        from st_director.eval.longhorizon import TurnResult, load_replay, load_scenario

        self.TurnResult = TurnResult
        self.turns = load_replay(FIXTURES / "longhorizon_replay.json")
        self.scenario = load_scenario()

    def test_scenario_shape(self):
        self.assertGreaterEqual(len(self.scenario["turns"]), 30)
        probes = [t for t in self.scenario["turns"] if t.get("probe")]
        self.assertGreaterEqual(len(probes), 10)
        self.assertIn("林夏", self.scenario["persona"])

    def test_replay_matches_baseline(self):
        from st_director.eval.longhorizon import score
        from st_director.eval.report import compare, flatten_longhorizon

        report = score(self.turns, scenario=self.scenario)
        baseline = json.loads((FIXTURES / "longhorizon_baseline.json").read_text(encoding="utf-8"))
        self.assertEqual(compare(flatten_longhorizon(report), baseline), [])

    def test_score_uses_scenario_expectations(self):
        from st_director.eval.longhorizon import score

        turn = self.TurnResult(index=1, user="你还记得我是做什么的吗", reply="你是插画师", injected="", injected_chars=0, memory_after=[])
        report = score([turn], scenario={"turns": [{"user": "x", "expect_reply": ["插画师"], "probe": "职业"}]})
        self.assertEqual(report["probe_hits"], 1)
        self.assertEqual(report["probe_recall"], 1.0)

    def test_ungrounded_memory_flags_assistant_only_facts(self):
        from st_director.eval.longhorizon import ungrounded_memory

        turns = [
            self.TurnResult(
                index=1,
                user="我是插画师，住在杭州",
                reply="我记得你住在小巷子，你喜欢画画",
                injected="",
                injected_chars=0,
                memory_after=[],
            ),
            self.TurnResult(
                index=2,
                user="今天天气不错",
                reply="好的",
                injected="",
                injected_chars=0,
                memory_after=["用户是插画师", "用户住在小巷子", "用户喜欢画画"],
            ),
        ]
        result = ungrounded_memory(turns)
        self.assertIn("用户住在小巷子", result["suspect"])
        self.assertIn("用户喜欢画画", result["suspect"])
        self.assertNotIn("用户是插画师", result["suspect"])

    def test_grounded_memory_is_not_flagged(self):
        from st_director.eval.longhorizon import ungrounded_memory

        turns = [
            self.TurnResult(index=1, user="我养了一只橘猫叫年糕", reply="好名字", injected="", injected_chars=0, memory_after=["用户养了年糕"]),
        ]
        self.assertEqual(ungrounded_memory(turns)["suspect"], [])

    def test_ooc_markers_are_detected(self):
        from st_director.eval.longhorizon import score

        turn = self.TurnResult(
            index=1, user="你好", reply="根据记忆，你上次说过", injected="", injected_chars=0, memory_after=[]
        )
        self.assertEqual(score([turn])["ooc_count"], 1)

    def test_probe_miss_is_reported_with_reply(self):
        from st_director.eval.longhorizon import score

        turn = self.TurnResult(
            index=1,
            user="你记得我住哪吗",
            reply="你住在小巷子",
            injected="",
            injected_chars=0,
            memory_after=[],
            probe="城市",
            expect_reply=["杭州"],
        )
        report = score([turn])
        self.assertEqual(report["probe_hits"], 0)
        self.assertEqual(report["probe_details"][0]["reply"], "你住在小巷子")


class ImportRealTest(unittest.TestCase):
    def test_near_duplicate_is_detected(self):
        from st_director.eval.import_real import detect_flags

        base = "我记得你住在小巷子，那里的咖啡馆叫「半盏」。你最近在画什么画？"
        # 内容相同、只差空白和标点
        twin = "我记得你住在小巷子,那里的咖啡馆叫「半盏」.你最近在画什么画?"
        self.assertIn("reply_near_duplicate", detect_flags("你记得我住哪吗", twin, base))

    def test_different_replies_are_not_flagged(self):
        from st_director.eval.import_real import detect_flags

        self.assertNotIn(
            "reply_near_duplicate",
            detect_flags("你好", "今天天气不错，我们去爬山吧", "你上次说你在学 Rust"),
        )

    def test_persona_break_and_language_mismatch(self):
        from st_director.eval.import_real import detect_flags

        flags = detect_flags("你不能用中文回复吗", "I'm a chatbot, how can I help?")
        self.assertIn("persona_break", flags)
        self.assertIn("language_mismatch", flags)

    def test_import_filters_errors_and_safety(self):
        from st_director.eval.import_real import import_cases

        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp)
            records = [
                {   # 可用
                    "turn_id": "aaaaaaaa-1", "ts_start": "2026-12-07T10:00:00.000Z",
                    "client": {"ua": "node-fetch"}, "upstream": {"status": 200}, "error": None,
                    "request": {"messages": [{"role": "user", "content": "我是插画师"}]},
                    "response": {"content": "哦，插画师。"}, "signals": None,
                },
                {   # 上游出错
                    "turn_id": "bbbbbbbb-1", "ts_start": "2026-12-07T10:01:00.000Z",
                    "client": {"ua": "node-fetch"}, "upstream": {"status": 502},
                    "error": {"stage": "upstream_response"},
                    "request": {"messages": [{"role": "user", "content": "你好"}]},
                    "response": {"content": ""}, "signals": None,
                },
                {   # 安全事件
                    "turn_id": "cccccccc-1", "ts_start": "2026-12-07T10:02:00.000Z",
                    "client": {"ua": "node-fetch"}, "upstream": {"status": None}, "error": None,
                    "request": {"messages": [{"role": "user", "content": "我想自杀"}]},
                    "response": {"content": "固定话术"},
                    "signals": {"safety": {"triggered": True, "action": "fixed"}},
                },
                {   # 不是 ST 的请求
                    "turn_id": "dddddddd-1", "ts_start": "2026-12-07T10:03:00.000Z",
                    "client": {"ua": "curl/8.7.1"}, "upstream": {"status": 200}, "error": None,
                    "request": {"messages": [{"role": "user", "content": "hi"}]},
                    "response": {"content": "hello"}, "signals": None,
                },
            ]
            with (log_dir / "trajectory-2026-12-07.jsonl").open("w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            cases = import_cases(log_dir)
        self.assertEqual([c["id"] for c in cases], ["real_aaaaaaaa"])
        self.assertEqual(cases[0]["source"], "real")


class IncludeAssistantTest(unittest.TestCase):
    def test_assistant_line_is_omitted(self):
        from st_director.memory.extract import build_messages

        with_assistant = build_messages("我是插画师", "你上次说喜欢咖啡")
        without = build_messages("我是插画师", "你上次说喜欢咖啡", include_assistant=False)
        self.assertIn("助手：", with_assistant[1]["content"])
        self.assertNotIn("助手：", without[1]["content"])
        self.assertIn("插画师", without[1]["content"])

    def test_extract_turn_passes_flag_through(self):
        from st_director.memory.extract import extract_turn
        from st_director.memory.store import MemoryStore

        seen = {}

        def spy(messages):
            seen["content"] = messages[1]["content"]
            return json.dumps({"facts": [], "episodes": [], "open_loops": []})

        with tempfile.TemporaryDirectory() as tmp:
            with MemoryStore(Path(tmp) / "m.sqlite3") as store:
                record = {
                    "turn_id": "t1",
                    "ts_start": "2026-12-07T00:00:00.000Z",
                    "request": {"messages": [{"role": "user", "content": "我是插画师"}]},
                    "response": {"content": "你上次说喜欢咖啡"},
                }
                extract_turn(store, record, llm=spy, include_assistant=False)
        self.assertNotIn("助手：", seen["content"])


class BaselineTest(unittest.TestCase):
    def test_committed_baseline_matches_replay(self):
        report = build_report(fake_config(), "all", replay=REPLAY)
        baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
        self.assertEqual(compare(flatten(report), baseline), [])

    def test_compare_detects_regression(self):
        baseline = {"extraction.facts.recall": 0.74, "retrieval.hit_rate": 1.0, "conflicts.cases": 7}
        current = {"extraction.facts.recall": 0.5, "retrieval.hit_rate": 1.0, "conflicts.cases": 7}
        diffs = compare(current, baseline)
        self.assertEqual(len(diffs), 1)
        self.assertIn("extraction.facts.recall", diffs[0])

    def test_compare_tolerates_float_noise(self):
        self.assertEqual(compare({"a": 0.3000000001}, {"a": 0.3}), [])

    def test_compare_flags_missing_metric(self):
        self.assertTrue(compare({}, {"a": 1}))


if __name__ == "__main__":
    unittest.main(verbosity=2)

class TimezoneIndependenceTest(unittest.TestCase):
    """评估不能依赖跑测试的机器在哪个时区。

    CI 是 UTC，本机是 Asia/Shanghai——`eval proactive` 的静默时段按本机时间判断，
    fixture 里的 `now` 写的是 10:00+08:00，在 UTC 机器上那是凌晨 2 点（静默），
    「应该能发」的用例会全被拦（CI 上就是这么红的）。
    """

    def test_proactive_eval_is_timezone_independent(self):
        import os
        import subprocess
        import sys
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        script = (
            "import json,sys;"
            "sys.path.insert(0, %r);"
            "from st_director.eval import proactive as P;"
            "r = P.run();"
            "print(json.dumps({c['id']: c['ok'] for c in r['details']}))" % str(root)
        )
        results = {}
        for tz in ("UTC", "Asia/Shanghai", "America/New_York"):
            env = {**os.environ, "TZ": tz}
            out = subprocess.run(
                [sys.executable, "-c", script], cwd=str(root), env=env, capture_output=True, text=True
            )
            self.assertEqual(out.returncode, 0, out.stderr[-2000:])
            results[tz] = json.loads(out.stdout.strip().splitlines()[-1])
        self.assertEqual(results["UTC"], results["Asia/Shanghai"])
        self.assertEqual(results["UTC"], results["America/New_York"])
        self.assertTrue(all(results["UTC"].values()), "所有主动行为用例都应该通过")

