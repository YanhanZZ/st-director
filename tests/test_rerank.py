"""System-1 Reranker 与 DecisionBackend 单元测试（全部离线，不发起真实网络请求）。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from st_director import director, rerank
from st_director.memory.store import MemoryStore


def make_cfg(**overrides):
    base = dict(
        rerank_enabled=True,
        rerank_backend="cohere",
        rerank_base_url="http://127.0.0.1:8000/v1",
        rerank_api_key="test-key",
        rerank_model="bge-reranker-v2-m3",
        rerank_timeout_s=2.0,
        upstream_base_url="http://127.0.0.1:11434/v1",
    )
    base.update(overrides)
    return SimpleNamespace(**base)


class ParseResponseTest(unittest.TestCase):
    def test_parses_cohere_vllm_results(self):
        payload = {
            "results": [
                {"index": 1, "relevance_score": 0.92},
                {"index": 0, "relevance_score": 0.15},
            ]
        }
        scores = rerank.parse_rerank_response(payload, 2)
        self.assertAlmostEqual(scores[1], 0.92)
        self.assertAlmostEqual(scores[0], 0.15)

    def test_parses_tei_list_and_normalizes_logits(self):
        payload = [{"index": 0, "score": 3.0}, {"index": 1, "score": -3.0}]
        scores = rerank.parse_rerank_response(payload, 2)
        self.assertGreater(scores[0], 0.9)
        self.assertLess(scores[1], 0.1)

    def test_parses_plain_scores_list(self):
        scores = rerank.parse_rerank_response({"scores": [0.8, 0.2]}, 2)
        self.assertAlmostEqual(scores[0], 0.8)
        self.assertAlmostEqual(scores[1], 0.2)

    def test_ignores_out_of_range_and_bad_values(self):
        payload = {
            "results": [
                {"index": 99, "relevance_score": 0.9},
                {"index": 0, "relevance_score": "not-a-num"},
                {"index": 1, "relevance_score": 0.7},
            ]
        }
        scores = rerank.parse_rerank_response(payload, 2)
        self.assertEqual(list(scores.keys()), [1])


class RerankBackendTest(unittest.TestCase):
    def setUp(self):
        rerank.clear_cache()

    def test_disabled_returns_empty_without_http(self):
        with mock.patch.object(rerank, "_post_json", side_effect=AssertionError("不应发请求")):
            res = rerank.rerank_documents(make_cfg(rerank_enabled=False), "工作", ["a", "b"])
        self.assertEqual(res.scores, {})
        self.assertEqual(res.backend, "off")

    def test_cohere_backend_payload_and_cache(self):
        calls: list[tuple[str, dict]] = []

        def fake_post(url, payload, **kwargs):
            calls.append((url, payload))
            return {"results": [{"index": 0, "relevance_score": 0.1}, {"index": 1, "relevance_score": 0.95}]}

        cfg = make_cfg(rerank_backend="cohere", rerank_base_url="http://127.0.0.1:8000/v1")
        with mock.patch.object(rerank, "_post_json", side_effect=fake_post):
            first = rerank.rerank_documents(cfg, "工作上出了问题", ["面试很紧张", "和老板吵架了"])
            second = rerank.rerank_documents(cfg, "工作上出了问题", ["面试很紧张", "和老板吵架了"])

        self.assertTrue(first.ok)
        self.assertFalse(first.cached)
        self.assertTrue(second.cached)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], "http://127.0.0.1:8000/v1/rerank")
        self.assertEqual(calls[0][1]["model"], "bge-reranker-v2-m3")
        self.assertGreater(first.scores[1], first.scores[0])

    def test_jev_score_and_choice_primitives(self):
        seen: list[tuple[str, dict]] = []

        def fake_post(url, payload, **kwargs):
            seen.append((url, payload))
            if payload.get("primitive") == "score":
                return {"scores": [0.12, 0.89]}
            return {"choice": "求安慰", "confidence": 0.91, "probabilities": {"求安慰": 0.91, "闲聊": 0.09}}

        cfg = make_cfg(rerank_backend="jev", rerank_base_url="https://api.jev.invalid", rerank_model="jev-1")
        with mock.patch.object(rerank, "_post_json", side_effect=fake_post):
            scored = rerank.rerank_documents(cfg, "工作不顺", ["今天吃了面", "被老板批评"])
            chosen = rerank.decide_choice(
                cfg,
                state={"text": "感觉自己好没用"},
                options=["倾诉", "闲聊", "求安慰"],
                prompt="判断用户意图",
            )

        self.assertTrue(scored.ok)
        self.assertAlmostEqual(scored.scores[1], 0.89)
        self.assertTrue(chosen.ok)
        self.assertEqual(chosen.choice, "求安慰")
        self.assertAlmostEqual(chosen.confidence, 0.91)
        self.assertEqual(seen[0][0], "https://api.jev.invalid/v1/decide")
        self.assertEqual(seen[0][1]["primitive"], "score")
        self.assertEqual(seen[1][1]["primitive"], "choice")

    def test_network_error_degrades_gracefully(self):
        cfg = make_cfg(rerank_backend="cohere")
        with mock.patch.object(rerank, "_post_json", side_effect=TimeoutError("timed out")):
            res = rerank.rerank_documents(cfg, "工作", ["候选1"])
        self.assertFalse(res.ok)
        self.assertEqual(res.scores, {})
        self.assertIn("TimeoutError", res.error or "")

    def test_decide_choice_zero_shot_via_cross_encoder_and_cache(self):
        """非 Jev 后端（cohere/http/ollama）应自动通过 Cross-Encoder 零样本打分实现 Choice，并支持缓存。"""
        calls: list[dict] = []

        def fake_post(url, payload, **kwargs):
            calls.append(payload)
            return {
                "results": [
                    {"index": 0, "relevance_score": 0.18},
                    {"index": 1, "relevance_score": 0.86},
                    {"index": 2, "relevance_score": 0.31},
                ]
            }

        # 即使 rerank_enabled=False，只要调用方传 enabled=True（如意图/审核独立开关），仍可使用后端
        cfg = make_cfg(rerank_enabled=False, rerank_backend="cohere")
        descs = {"倾诉": "讲述经历", "闲聊": "轻松寒暄", "求安慰": "寻求安抚"}
        with mock.patch.object(rerank, "_post_json", side_effect=fake_post):
            first = rerank.decide_choice(
                cfg,
                state={"text": "好晚了，该睡觉了"},
                options=("倾诉", "闲聊", "求安慰"),
                prompt="判断意图",
                option_descriptions=descs,
                enabled=True,
            )
            second = rerank.decide_choice(
                cfg,
                state={"text": "好晚了，该睡觉了"},
                options=("倾诉", "闲聊", "求安慰"),
                prompt="判断意图",
                option_descriptions=descs,
                enabled=True,
            )

        self.assertTrue(first.ok)
        self.assertEqual(first.choice, "闲聊")
        self.assertAlmostEqual(first.confidence, 0.86)
        self.assertAlmostEqual(first.margin, 0.86 - 0.31)
        self.assertEqual(first.backend, "cohere")
        self.assertFalse(first.cached)
        self.assertTrue(second.cached)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["documents"], ["讲述经历", "轻松寒暄", "寻求安抚"])


class DirectorRagIntegrationTest(unittest.TestCase):
    def test_adaptive_rag_skips_embedding_on_greeting_but_keeps_core(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "m.db"
            with MemoryStore(db) as store:
                store.add_facts(
                    "t1",
                    "2026-12-07T08:00:00Z",
                    [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "插画师", "confidence": 0.9}],
                )
                store.add_episodes(
                    "t1",
                    "2026-12-07T08:00:00Z",
                    [{"summary": "用户说今天加班很累", "actors": ["用户"], "valence": -0.6}],
                )
            cfg = SimpleNamespace(
                memory_inject=True,
                memory_db=db,
                memory_core_facts=3,
                memory_top_k=5,
                memory_open_loops=3,
                memory_half_life_days=30.0,
                memory_min_score=0.0,
                memory_weights=(0.5, 0.3, 0.2),
                memory_profile_predicates="职业,城市",
                memory_profile_facts=5,
                memory_inject_max_chars=600,
                memory_adaptive_rag=True,
                intent_enabled=True,
                embedding_enabled=True,
                rerank_enabled=True,
            )
            with mock.patch(
                "st_director.memory.retrieve.vector_scores_for",
                side_effect=AssertionError("纯寒暄不应触发查询向量计算"),
            ):
                result = director.before_request(
                    body={"model": "m", "messages": [{"role": "user", "content": "你好呀"}]},
                    turn_id="t-adapt",
                    config=cfg,
                )
            mem_note = next(n["memory"] for n in result["notes"] if "memory" in n)
            self.assertTrue(mem_note.get("adaptive_skipped"))
            self.assertEqual(len(mem_note["core"]), 1)
            self.assertEqual(mem_note["episodes"], [])

    def test_contextual_query_and_rerank_work_in_before_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "m.db"
            with MemoryStore(db) as store:
                store.add_episodes(
                    "t1",
                    "2026-12-07T08:00:00Z",
                    [
                        {"summary": "用户带橘猫豆豆去宠物医院打疫苗", "actors": ["用户"], "valence": -0.2},
                        {"summary": "用户说今天中午吃了拉面", "actors": ["用户"], "valence": 0.2},
                    ],
                )
            cfg = SimpleNamespace(
                memory_inject=True,
                memory_db=db,
                memory_core_facts=0,
                memory_top_k=1,
                memory_open_loops=0,
                memory_half_life_days=30.0,
                memory_min_score=0.2,
                memory_weights=(0.7, 0.2, 0.1),
                memory_profile_predicates="",
                memory_profile_facts=0,
                memory_inject_max_chars=600,
                memory_contextual_query=True,
                memory_graph_expand=True,
                embedding_enabled=False,
                rerank_enabled=True,
                rerank_weight=0.7,
                rerank_top_n=10,
                rerank_min_score=0.4,
            )
            messages = [
                {"role": "user", "content": "我家豆豆最近状态有点差"},
                {"role": "assistant", "content": "怎么啦？"},
                {"role": "user", "content": "它今天好点了吗"},
            ]

            def fake_rerank(config, query, docs):
                self.assertIn("豆豆", query)
                return {idx: (0.95 if "豆豆" in doc else 0.05) for idx, doc in enumerate(docs)}

            with mock.patch("st_director.rerank.rerank_scores", side_effect=fake_rerank):
                result = director.before_request(
                    body={"model": "m", "messages": messages}, turn_id="t-ctx", config=cfg
                )

            injected = result["body"]["messages"][-1]["content"]
            self.assertIn("豆豆", injected)
            self.assertNotIn("拉面", injected)
            mem_note = next(n["memory"] for n in result["notes"] if "memory" in n)
            self.assertTrue(mem_note.get("reranked"))


if __name__ == "__main__":
    unittest.main()
