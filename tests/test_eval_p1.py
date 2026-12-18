"""P1 评估闭环单元测试：RAG 进阶消融评测与真实护栏负例评测（纯离线，零网络）。"""

from __future__ import annotations

import unittest

from st_director.cli import build_parser
from st_director.eval.rag_advanced import (
    flatten_rag_advanced,
    render_rag_advanced,
    run_rag_advanced,
)
from st_director.eval.real_guards import (
    flatten_real_guards,
    render_real_guards,
    run_real_guards,
)


class RagAdvancedEvalTest(unittest.TestCase):
    def setUp(self):
        self.report = run_rag_advanced()

    def test_ablation_proves_measurable_gains_without_hallucination_leak(self):
        runs = self.report["runs"]
        base = runs["baseline"]
        adapt = runs["+adaptive"]
        ctx = runs["+contextual"]
        graph = runs["+graph"]
        full = runs["+all"]

        # Adaptive RAG：纯寒暄 100% 跳过且未闭合待办零漏注入
        self.assertEqual(base["greeting_skip_rate"], 0.0)
        self.assertEqual(adapt["greeting_skip_rate"], 1.0)
        self.assertEqual(adapt["open_loop_missing"], 0)

        # Contextual Query：显著拉升跨轮指代召回与 F1，且绝不吸入助手幻觉陷阱
        self.assertGreater(ctx["recall"], base["recall"] + 0.30)
        self.assertGreater(ctx["f1"], base["f1"] + 0.30)
        self.assertEqual(ctx["forbid_hits"], 0)

        # 1-Hop Graph：显著拉升多跳实体召回
        self.assertGreater(
            graph["by_category"]["graph_hop"]["recall"],
            base["by_category"]["graph_hop"]["recall"],
        )

        # 全开：所有期待点全命中、零违禁、零待办漏注入
        self.assertEqual(full["recall"], 1.0)
        self.assertEqual(full["forbid_hits"], 0)
        self.assertEqual(full["open_loop_missing"], 0)
        self.assertEqual(full["by_category"]["control"]["recall"], 1.0)

    def test_flatten_and_render_work(self):
        flat = flatten_rag_advanced(self.report)
        self.assertEqual(flat["rag_advanced.all.recall"], 1.0)
        self.assertEqual(flat["rag_advanced.all.forbid_hits"], 0)
        rendered = render_rag_advanced(self.report)
        self.assertIn("RAG 进阶消融评估", rendered)
        self.assertIn("contextual_followup", rendered)


class RealGuardsEvalTest(unittest.TestCase):
    def test_blocks_all_real_negatives_and_keeps_all_real_positives(self):
        report = run_real_guards()
        self.assertEqual(report["negative_block_rate"], 1.0, msg=str(report["misses"]))
        self.assertEqual(report["positive_keep_rate"], 1.0, msg=str(report["misses"]))
        self.assertEqual(report["accuracy"], 1.0)
        self.assertEqual(report["misses"], [])

        flat = flatten_real_guards(report)
        self.assertEqual(flat["real_guards.accuracy"], 1.0)
        self.assertIn("真实护栏负例评估", render_real_guards(report))

    def test_cli_accepts_new_eval_subcommands(self):
        parser = build_parser()
        a1 = parser.parse_args(["eval", "rag_advanced"])
        a2 = parser.parse_args(["eval", "real_guards"])
        self.assertEqual(a1.what, "rag_advanced")
        self.assertEqual(a2.what, "real_guards")


if __name__ == "__main__":
    unittest.main()
