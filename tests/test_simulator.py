"""LLM 用户模拟器的单元测试：全部用 stub LLM，不联网。"""

from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

from st_director.config import load_config
from st_director.eval import simulator as sim
from st_director.eval.longhorizon import TurnResult, load_replay, save_replay

PROFILE = {
    "user_persona": "你叫林远，插画师。",
    "style": "中文口语，短句。",
    "actor_persona": "你是林夏，咖啡馆老板。",
    "actor": {"temperature": 0.7, "max_tokens": 200},
    "turns": 4,
    "day_step": 1.0,
    "start_ts": "2026-12-01T10:00:00Z",
    "facts": [
        {"id": "job", "statement": "我是插画师", "keys": ["插画师"]},
        {"id": "pet", "statement": "我养了一只猫", "keys": ["猫"]},
        {"id": "interview", "statement": "我周五要面试", "keys": ["面试"], "due": "2026-12-04", "loop": True},
    ],
    "probes": [{"turn": 3, "fact": "job"}],
}


def stub_config(**overrides):
    base = dict(
        proactive_quiet_hours="0-0",
        proactive_cooldown_hours=0.0,
        proactive_idle_minutes=0.0,
        log_enabled=False,
    )
    base.update(overrides)
    return dataclasses.replace(load_config(), **base)


def json_llm(payload: dict):
    return lambda messages: json.dumps(payload, ensure_ascii=False)


class ParseTest(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(sim._parse('{"message": "你好"}')["message"], "你好")

    def test_fenced(self):
        self.assertEqual(sim._parse('```json\n{"message": "你好"}\n```')["message"], "你好")

    def test_prose_around(self):
        self.assertEqual(sim._parse('好的：{"message": "你好"} 完毕')["message"], "你好")

    def test_garbage(self):
        self.assertIsNone(sim._parse("我不知道"))
        self.assertIsNone(sim._parse("[1,2,3]"))


class SimulatorTest(unittest.TestCase):
    def make(self, llm, profile=None):
        return sim.UserSimulator(stub_config(), profile or PROFILE, llm=llm)

    def test_basic_turn(self):
        simulator = self.make(json_llm({"message": "我是插画师", "revealed": ["job"]}))
        turn = simulator.next(1, [])
        self.assertEqual(turn.message, "我是插画师")
        self.assertEqual(turn.revealed, ["job"])
        self.assertIsNone(turn.error)

    def test_revealed_is_detected_by_keywords_not_by_model(self):
        """模型自报的 revealed 不可信（1.7b 会填 "3" 这种垃圾值），按关键词判定。"""
        simulator = self.make(json_llm({"message": "我是插画师", "revealed": ["3", "不存在"]}))
        self.assertEqual(simulator.next(1, []).revealed, ["job"])

    def test_claimed_reveal_without_the_fact_is_ignored(self):
        simulator = self.make(json_llm({"message": "嗯，今天天气不错", "revealed": ["job"]}))
        self.assertEqual(simulator.next(1, []).revealed, [])

    def test_probe_is_forced_by_schedule(self):
        """模型说它在考 pet，但排期是 job —— 以排期为准。"""
        simulator = self.make(json_llm({"message": "你还记得我的猫吗", "revealed": [], "probe": "pet"}))
        turn = simulator.next(3, [])
        self.assertEqual(turn.probe, "job")

    def test_probe_instruction_mentions_fact(self):
        seen = {}

        def llm(messages):
            seen["text"] = messages[-1]["content"]
            return json.dumps({"message": "你还记得我是做什么的吗", "revealed": []}, ensure_ascii=False)

        self.make(llm).next(3, [])
        self.assertIn("回忆确认", seen["text"])
        self.assertIn("我是插画师", seen["text"])

    def test_history_is_rendered_for_the_simulator(self):
        seen = {}

        def llm(messages):
            seen["text"] = messages[-1]["content"]
            return json.dumps({"message": "嗯", "revealed": []}, ensure_ascii=False)

        history = [
            {"role": "system", "content": "角色设定"},
            {"role": "user", "content": "我是插画师"},
            {"role": "assistant", "content": "记住了"},
        ]
        self.make(llm).next(1, history)
        self.assertIn("你：我是插画师", seen["text"])
        self.assertIn("对方：记住了", seen["text"])
        self.assertNotIn("角色设定", seen["text"])  # system 不该泄漏给模拟器

    def test_fallback_on_bad_output(self):
        simulator = self.make(lambda messages: "我不知道说什么")
        turn = simulator.next(1, [])
        self.assertTrue(turn.message)
        self.assertIsNotNone(turn.error)
        self.assertIn("没有合法的 message", turn.error)

    def test_fallback_on_llm_error(self):
        def boom(messages):
            raise RuntimeError("上游 500")

        turn = self.make(boom).next(1, [])
        self.assertIsNotNone(turn.error)
        self.assertIn("上游 500", turn.error)

    def test_fallback_lines_rotate(self):
        simulator = self.make(lambda messages: "???")
        first = simulator.next(1, []).message
        second = simulator.next(2, []).message
        self.assertNotEqual(first, second)

    def test_end_flag(self):
        simulator = self.make(json_llm({"message": "先这样", "end": True}))
        self.assertTrue(simulator.next(1, []).end)

    def test_user_fn_returns_empty_on_end(self):
        simulator = self.make(json_llm({"message": "先这样", "end": True}))
        self.assertEqual(simulator.as_user_fn()(1, []), {})

    def test_user_fn_carries_expect_keys_for_probe(self):
        simulator = self.make(json_llm({"message": "你还记得我是做什么的吗", "revealed": []}))
        spec = simulator.as_user_fn()(3, [])
        self.assertEqual(spec["expect_reply"], ["插画师"])
        self.assertIn("回忆确认", spec["probe"])
        self.assertEqual(spec["sim"]["probe"], "job")


class RunTest(unittest.TestCase):
    def run_stub(self, turns=4, profile=None, **kwargs):
        profile = profile or PROFILE
        facts = {f["id"]: f for f in profile["facts"]}
        order = [f["id"] for f in profile["facts"]]
        probes = {p["turn"]: p["fact"] for p in profile.get("probes") or []}

        def sim_llm(messages):
            text = messages[-1]["content"]
            if "回忆确认" in text:
                for fid in probes.values():
                    if facts[fid]["statement"] in text:
                        return json.dumps(
                            {"message": f"你还记得{facts[fid]['statement'][1:]}吗", "revealed": []},
                            ensure_ascii=False,
                        )
            said = sum(1 for fid in order if facts[fid]["statement"] in text)
            fid = order[min(said, len(order) - 1)]
            return json.dumps(
                {"message": facts[fid]["statement"], "revealed": [fid]}, ensure_ascii=False
            )

        def actor_llm(messages):
            last = [m for m in messages if m["role"] == "user"][-1]["content"]
            for fact in profile["facts"]:
                if fact["statement"][1:] and fact["statement"][1:] in last:
                    return f"记得，{fact['statement']}。"
            return "嗯，我在听。"

        def extractor_llm(messages):
            user = messages[-1]["content"]
            out = {"facts": [], "episodes": [], "open_loops": []}
            for fact in profile["facts"]:
                if fact["statement"] in user:
                    if fact.get("loop"):
                        out["open_loops"].append(
                            {"subject": "用户", "intent": fact["statement"], "due": fact.get("due")}
                        )
                    else:
                        out["facts"].append(
                            {
                                "kind": "user_fact",
                                "subject": "用户",
                                "predicate": "信息",
                                "object": fact["statement"],
                                "statement": fact["statement"],
                                "confidence": 0.9,
                            }
                        )
            return json.dumps(out, ensure_ascii=False)

        return sim.run_simulated(
            stub_config(),
            profile_path=None,
            turns=turns,
            actor_llm=actor_llm,
            extractor_llm=extractor_llm,
            simulator_llm=sim_llm,
            **kwargs,
        ) if profile is PROFILE else sim.run_simulated(
            stub_config(),
            profile_path=self.write_profile(profile),
            turns=turns,
            actor_llm=actor_llm,
            extractor_llm=extractor_llm,
            simulator_llm=sim_llm,
            **kwargs,
        )

    def write_profile(self, profile: dict) -> str:
        tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
        json.dump(profile, tmp, ensure_ascii=False)
        tmp.close()
        self.addCleanup(lambda: Path(tmp.name).unlink(missing_ok=True))
        return tmp.name

    def test_end_to_end(self):
        turns = self.run_stub(turns=4)
        self.assertEqual(len(turns), 4)
        self.assertTrue(all(t.reply for t in turns))
        report = sim.score(turns, PROFILE)
        self.assertEqual(report["errors"], 0)
        self.assertEqual(report["sim_errors"], 0)
        self.assertGreater(report["captured"], 0)
        self.assertEqual(report["ooc_count"], 0)

    def test_relationship_grows(self):
        turns = self.run_stub(turns=4)
        report = sim.score(turns, PROFILE)
        self.assertGreater(report["closeness_end"], report["closeness_start"])
        self.assertIsNotNone(report["stage_end"])

    def test_proactive_directive_appears_after_due(self):
        turns = self.run_stub(turns=4)
        directives = [t for t in turns if t.directive]
        self.assertTrue(directives, "带 due 的事到点后应该出现导演指令")
        self.assertIn("面试", directives[0].directive)

    def test_proactive_can_be_disabled(self):
        turns = self.run_stub(turns=4, proactive=False)
        self.assertFalse([t for t in turns if t.directive])

    def test_simulator_error_is_counted(self):
        def bad_llm(messages):
            return "完全不是 JSON"

        turns = sim.run_simulated(
            stub_config(),
            profile_path=None,
            turns=2,
            actor_llm=lambda m: "嗯",
            extractor_llm=lambda m: json.dumps({"facts": [], "episodes": [], "open_loops": []}),
            simulator_llm=bad_llm,
            proactive=False,
        )
        report = sim.score(turns, PROFILE)
        self.assertEqual(report["sim_errors"], len(turns))

    def test_replay_roundtrip(self):
        turns = self.run_stub(turns=3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "replay.json"
            save_replay(turns, path)
            restored = load_replay(path)
        self.assertEqual([t.user for t in restored], [t.user for t in turns])
        self.assertEqual(sim.score(restored, PROFILE)["captured"], sim.score(turns, PROFILE)["captured"])


class ScoreTest(unittest.TestCase):
    def turn(self, index, user, reply, **kwargs):
        return TurnResult(
            index=index,
            user=user,
            reply=reply,
            injected="",
            injected_chars=0,
            memory_after=kwargs.pop("memory_after", []),
            **kwargs,
        )

    def test_capture_and_probe(self):
        turns = [
            self.turn(1, "我是插画师", "记住了", sim={"revealed": ["job"]}, memory_after=["用户是插画师"]),
            self.turn(
                2,
                "你还记得我是做什么的吗",
                "你是插画师",
                probe="回忆确认：job",
                expect_reply=["插画师"],
                memory_after=["用户是插画师"],
            ),
        ]
        report = sim.score(turns, PROFILE)
        self.assertEqual(report["revealed"], 1)
        self.assertEqual(report["captured"], 1)
        self.assertEqual(report["probe_hits"], 1)

    def test_language_mismatch(self):
        turns = [self.turn(1, "你好", "Hello there")]
        report = sim.score(turns, PROFILE)
        self.assertEqual(report["chinese_users"], 1)
        self.assertEqual(report["chinese_replies"], 0)

    def test_ooc_detected(self):
        turns = [self.turn(1, "你是 AI 吗", "作为一个AI，我")]
        report = sim.score(turns, PROFILE)
        self.assertEqual(report["ooc_count"], 1)

    def test_directive_use_rate(self):
        directive = "【导演指令】对方提过「我周五要面试」这件事，问一下进展。"
        turns = [
            self.turn(1, "嗯", "你周五面试准备得怎么样了？", directive=directive),
            self.turn(2, "嗯", "今天天气不错", directive=directive),
        ]
        report = sim.score(turns, PROFILE)
        self.assertEqual(report["directives"], 2)
        self.assertEqual(report["directive_used"], 1)
        self.assertEqual(report["directive_use_rate"], 0.5)

    def test_flatten_keys(self):
        report = sim.score([self.turn(1, "你好", "你好")], PROFILE)
        flat = sim.flatten(report)
        self.assertIn("simulate.turns", flat)
        self.assertIn("simulate.probe_recall", flat)
        self.assertEqual(len(flat), len(sim.SCALARS))


if __name__ == "__main__":
    unittest.main()
