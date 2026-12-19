"""前情提要动作剥离 + consolidate 存量噪声清洗 + 34 例 real_guards 回归单元测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from st_director.context import compress_history, strip_stage_actions
from st_director.eval.real_guards import run_real_guards
from st_director.memory.consolidate import analyze_health, find_noise_entries, run_consolidate
from st_director.memory.store import MemoryStore


class ContextActionStripTest(unittest.TestCase):
    def test_strip_stage_actions_keeps_dialogue_and_falls_back_on_pure_action(self):
        rp = (
            "*鼠宝的小圆耳朵轻轻抖动，黑糖珍珠从腮帮子里滚出来，在空中画出一道小彩虹。*\n\n"
            "\"吱！圣诞节本鼠准备了一棵迷你珍珠圣诞树！\"\n\n"
            "*它的小尾巴摇成了螺旋桨。*"
        )
        stripped = strip_stage_actions(rp)
        self.assertNotIn("黑糖珍珠从腮帮子里滚出来", stripped)
        self.assertNotIn("螺旋桨", stripped)
        self.assertIn("圣诞节本鼠准备了一棵迷你珍珠圣诞树", stripped)

        with_paren = "（轻轻蹭了蹭你的手背）今晚记得早点休息呀！"
        self.assertEqual(strip_stage_actions(with_paren), "今晚记得早点休息呀！")

        pure_action = "*抱住你轻轻拍背*"
        self.assertEqual(strip_stage_actions(pure_action), pure_action)

    def test_compress_history_strips_assistant_stage_actions_and_dedups_spoken_text(self):
        msgs = [
            {"role": "system", "content": "角色卡"},
            {"role": "user", "content": "圣诞节要到了，你有准备圣诞树嘛"},
            {
                "role": "assistant",
                "content": "*鼠宝的小圆耳朵轻轻抖动，黑糖珍珠从腮帮子里滚出来。*\n\"吱！准备了一棵迷你圣诞树！\"",
            },
            {"role": "user", "content": "真可爱"},
            {
                "role": "assistant",
                "content": "*鼠宝的小尾巴摇成了螺旋桨，豆豆眼亮晶晶。*\n\"吱！准备了一棵迷你圣诞树！\"",
            },
            {"role": "user", "content": "明天去逛超市吗"},
            {"role": "assistant", "content": "好呀，一起去买草莓和热可可！"},
            {"role": "user", "content": "现在几点"},
        ]
        compressed, meta = compress_history(
            msgs, max_history_chars=60, keep_recent_turns=1, summary_max_chars=400
        )
        self.assertIsNotNone(meta)
        self.assertGreaterEqual(meta.get("actions_stripped", 0), 2)
        summary = compressed[1]["content"]
        self.assertIn("【前情提要】", summary)
        self.assertIn("迷你圣诞树", summary)
        self.assertNotIn("黑糖珍珠从腮帮子里滚出来", summary)
        # 两条不同动作但台词完全一致的助手回复被去重为 1 条
        self.assertEqual(summary.count("迷你圣诞树"), 1)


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
    unittest.main(verbosity=2)
