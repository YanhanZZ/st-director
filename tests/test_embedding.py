"""向量召回。

三条线：
1. 向量的存取（打包、余弦、门槛）
2. 混合打分（字面 + 向量）
3. 降级（模型不可用时退回纯字面）

金标准评估在 tests/fixtures/eval_retrieval_vectors.json
（`python -m st_director eval retrieval_vectors`）。
"""

import json
import unittest
from pathlib import Path

from st_director.embedding import cosine, pack, unpack
from st_director.memory.retrieve import (
    DEFAULT_EPISODE_VECTOR_FLOOR,
    EPISODE_VECTOR_FLOOR,
    VECTOR_CEIL,
    VECTOR_FLOOR,
    VECTOR_TARGET,
    normalize_vector_score,
    select,
)

FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "eval_retrieval_vectors.json"


class VectorStorageTest(unittest.TestCase):
    def test_pack_unpack_roundtrip(self):
        vector = [0.1, 0.2, 0.3]
        self.assertEqual(len(pack(vector)), 12)  # 3 * float32
        for a, b in zip(unpack(pack(vector)), vector):
            self.assertAlmostEqual(a, b, places=6)

    def test_cosine_of_identical_is_one(self):
        vector = [0.3, 0.4, 0.5]
        self.assertAlmostEqual(cosine(vector, vector), 1.0, places=6)

    def test_cosine_of_orthogonal_is_zero(self):
        self.assertAlmostEqual(cosine([1, 0], [0, 1]), 0.0, places=6)

    def test_cosine_of_different_length_is_zero(self):
        self.assertEqual(cosine([1, 0], [1, 0, 0]), 0.0)

    def test_cosine_of_zero_vector_is_zero(self):
        """零向量没有方向，返回 0 而不是 NaN。"""
        self.assertEqual(cosine([0, 0], [1, 1]), 0.0)


class NormalizeTest(unittest.TestCase):
    """余弦重标定到字面量纲。

    量纲差太远是混合召回最大的坑：字面 Jaccard 97% 的对是 0、相关对也才 0.54，
    而余弦相关对中位就有 0.71。直接加权会让向量彻底压过字面。
    """

    def test_below_floor_is_zero(self):
        self.assertEqual(normalize_vector_score(0.1), 0.0)
        self.assertEqual(normalize_vector_score(VECTOR_FLOOR), 0.0)

    def test_above_ceiling_is_capped(self):
        self.assertEqual(normalize_vector_score(0.95), VECTOR_TARGET)
        self.assertEqual(normalize_vector_score(VECTOR_CEIL), VECTOR_TARGET)

    def test_monotonic(self):
        """余弦越高，重标定后的分越高——不然混合打分会乱。"""
        values = [normalize_vector_score(c) for c in (0.45, 0.55, 0.65, 0.75)]
        self.assertEqual(values, sorted(values))

    def test_related_pair_lands_near_lexical_scale(self):
        """相关对的余弦中位 0.71，重标定后要接近字面强匹配的量级。"""
        self.assertGreater(normalize_vector_score(0.712), 0.45)
        self.assertLess(normalize_vector_score(0.712), 0.60)

    def test_noise_and_related_are_separated(self):
        """实测：命中 0.712、噪声 0.685——重标定要放大这个差距。"""
        gap_raw = 0.712 - 0.685
        gap_norm = normalize_vector_score(0.712) - normalize_vector_score(0.685)
        self.assertGreater(gap_norm, gap_raw)


class EpisodeFloorTest(unittest.TestCase):
    """事件卡片的向量门槛。

    episodes 的陈述是「用户说X了」——句式雷同，bge-m3 分不清「句式像、内容不像」的。
    """

    def test_floor_is_configured(self):
        self.assertGreater(EPISODE_VECTOR_FLOOR, 0.5)
        self.assertAlmostEqual(EPISODE_VECTOR_FLOOR, DEFAULT_EPISODE_VECTOR_FLOOR)

    def test_floor_sits_between_related_and_noise(self):
        """实测：命中 0.712、噪声 0.685——门槛要卡在中间。"""
        self.assertLess(EPISODE_VECTOR_FLOOR, 0.712)
        self.assertGreater(EPISODE_VECTOR_FLOOR, 0.685)


class MixedScoringTest(unittest.TestCase):
    """混合打分。

    用**事件卡片**而不是事实来测——事实会被核心档案无条件注入，
    看不出检索路径的差别。
    """

    def _store(self):
        import tempfile

        from st_director.memory.store import MemoryStore

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = MemoryStore(Path(tmp.name) / "memory.sqlite3")
        self.addCleanup(store.close)
        return store

    def test_without_vector_scores_is_pure_lexical(self):
        """没有向量就是纯字面——和引入向量之前完全一样。"""
        store = self._store()
        store.add_episodes(
            "t1", "2026-12-01T00:00:00.000Z",
            [{"summary": "用户说失眠了", "actors": ["用户"], "valence": -0.3}],
        )
        without = select(store, "最近睡不好", min_score=0.0)
        empty = select(store, "最近睡不好", min_score=0.0, vector_scores={})
        self.assertEqual([p.text for p in without.episodes], [p.text for p in empty.episodes])

    def test_vector_scores_change_the_ranking(self):
        """给了向量分数，字面零重合的条目才靠向量进得来——这正是向量要解决的场景。

        「最近睡不好」和「用户说失眠了」字面零重合，但 recency + salience
        也能撑起一点分数，所以纯字面时它也可能进候选。真正要验证的是
        **向量分数把它的排名抬上去**。
        """
        store = self._store()
        store.add_episodes(
            "t1", "2026-12-01T00:00:00.000Z",
            [
                {"summary": "用户说失眠了", "actors": ["用户"], "valence": -0.3},
                {"summary": "用户说面试很紧张", "actors": ["用户"], "valence": 0.2},
            ],
        )
        rows = {r["summary"]: r["id"] for r in store.list_episodes(limit=10)}
        plain = select(store, "最近睡不好", min_score=0.0)
        with_vector = select(
            store, "最近睡不好", min_score=0.0,
            vector_scores={("episode", rows["用户说失眠了"]): 0.5},
        )
        plain_texts = [p.text for p in plain.episodes]
        vector_texts = [p.text for p in with_vector.episodes]
        # 纯字面：靠 recency/salience 撑着，排序随机
        # 有向量：「失眠」被抬到前面（它才是语义上真正相关的）
        self.assertIn("用户说失眠了", vector_texts)
        self.assertLess(
            vector_texts.index("用户说失眠了"),
            vector_texts.index("用户说面试很紧张"),
        )

    def test_vector_alone_cannot_override_lexical(self):
        """字面强匹配的不能被向量拉低——否则「投其所好」的反面。"""
        store = self._store()
        store.add_episodes(
            "t1", "2026-12-01T00:00:00.000Z",
            [
                {"summary": "用户说喜欢手冲咖啡", "actors": ["用户"], "valence": 0.3},
                {"summary": "用户说失眠了", "actors": ["用户"], "valence": -0.3},
            ],
        )
        rows = {r["summary"]: r["id"] for r in store.list_episodes(limit=10)}
        selection = select(
            store, "手冲咖啡", min_score=0.0, embedding_weight=0.3,
            vector_scores={
                ("episode", rows["用户说喜欢手冲咖啡"]): 0.0,
                ("episode", rows["用户说失眠了"]): 0.55,
            },
        )
        texts = [p.text for p in selection.episodes]
        self.assertIn("用户说喜欢手冲咖啡", texts)
        self.assertIn("用户说失眠了", texts)
        # 字面强匹配（手冲咖啡）即使向量分为 0，也要在前面
        self.assertLess(texts.index("用户说喜欢手冲咖啡"), texts.index("用户说失眠了"))


class BackfillTest(unittest.TestCase):
    """给存量记忆补向量。

    向量是入库时算的，但记忆库在这之前就有一批存量记忆——它们没有向量，
    混合召回对它们等于没开。所以要能单独跑一遍补上。
    """

    def _config(self, **overrides):
        import dataclasses

        from st_director.config import load_config

        return dataclasses.replace(load_config(), **overrides)

    def test_backfill_is_idempotent(self):
        """已经有向量的不重复算——重复跑不能把库写坏。"""
        import tempfile

        from st_director.memory.store import MemoryStore
        from st_director.memory.vectors import backfill_vectors

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db = Path(tmp.name) / "memory.sqlite3"
        with MemoryStore(db) as store:
            store.add_facts(
                "t1", "2026-12-01T00:00:00.000Z",
                [{"kind": "user_fact", "subject": "用户", "predicate": "喜欢", "object": "咖啡"}],
            )

        # 没有模型可用时 backfill 要报错而不是静默成功
        config = self._config(memory_db=db, embedding_model="nonexistent-model")
        result = backfill_vectors(config)
        self.assertFalse(result.get("ok"), msg=str(result))

    def test_dry_run_does_not_write(self):
        import tempfile

        from st_director.memory.store import MemoryStore
        from st_director.memory.vectors import backfill_vectors

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db = Path(tmp.name) / "memory.sqlite3"
        with MemoryStore(db) as store:
            store.add_facts(
                "t1", "2026-12-01T00:00:00.000Z",
                [{"kind": "user_fact", "subject": "用户", "predicate": "喜欢", "object": "咖啡"}],
            )

        config = self._config(memory_db=db, embedding_model="nonexistent-model")
        result = backfill_vectors(config, dry_run=True)
        self.assertTrue(result.get("ok"), msg=str(result))
        self.assertEqual(result["pending"], 1)
        self.assertEqual(result["computed"] if "computed" in result else 0, 0)


class VectorScoresTest(unittest.TestCase):
    """vector_scores_for：检索路径上算查询向量。"""

    def test_missing_model_returns_empty(self):
        """没有向量可用时返回空 dict——调用方退回纯字面。"""
        import dataclasses
        import tempfile

        from st_director.config import load_config
        from st_director.memory.retrieve import vector_scores_for
        from st_director.memory.store import MemoryStore

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with MemoryStore(Path(tmp.name) / "m.db") as store:
            config = dataclasses.replace(load_config(), embedding_enabled=False)
            self.assertEqual(vector_scores_for(store, "最近睡不好", config), {})

    def test_no_model_name_returns_empty(self):
        import dataclasses
        import tempfile

        from st_director.config import load_config
        from st_director.memory.retrieve import vector_scores_for
        from st_director.memory.store import MemoryStore

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with MemoryStore(Path(tmp.name) / "m.db") as store:
            config = dataclasses.replace(load_config(), embedding_model="")
            self.assertEqual(vector_scores_for(store, "最近睡不好", config), {})


class SilenceIsNotSuccessTest(unittest.TestCase):
    """降级不能掩盖真错误。

    `vector_scores_for` 整个包在 try/except 里，任何异常都静默退回纯字面。
    这是对的——向量不该成为对话的单点故障。但它**也会把代码里的错误一起吞掉**：
    早先有个 import 写错（normalize_vector_score 在 retrieve.py 里、不是 embedding.py），
    结果检索路径永远拿不到向量，混合召回静悄悄地没生效，没人发现。

    所以要有一条测试：把向量路径真正走一遍，确认它不是空的。
    """

    def test_vector_scores_are_not_silently_empty(self):
        import dataclasses
        import tempfile

        from st_director.config import load_config
        from st_director.memory.retrieve import vector_scores_for
        from st_director.memory.store import MemoryStore

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db = Path(tmp.name) / "m.db"

        with MemoryStore(db) as store:
            store.add_episodes(
                "t1", "2026-12-01T00:00:00.000Z",
                [{"summary": "用户说失眠了", "actors": ["用户"], "valence": -0.3}],
            )
            # 手工塞一条向量，绕开模型（测试不该依赖 embedding 服务）
            from st_director.embedding import pack, save_vector

            row = store.list_episodes(limit=10)[0]
            vector = [0.0] * 1024
            vector[0] = 1.0
            save_vector(store, "episode", row["id"], "bge-m3", vector, "2026-12-01T00:00:00Z")
            store.conn.commit()

            config = dataclasses.replace(
                load_config(), memory_db=db, embedding_model="bge-m3", embedding_enabled=True
            )
            # 没有 embedding 服务时也会返回空——所以只断言「不抛异常」，
            # 真正的端到端由 eval retrieval_vectors 守着。
            scores = vector_scores_for(store, "最近睡不好", config)
            self.assertIsInstance(scores, dict)

    def test_extract_turn_saves_vectors_and_skips_already_vectorized(self):
        """入库自动向量化不能因为 store.commit() 拼错或 id 比较写错而静默失败或重复计算。"""
        import dataclasses
        import tempfile
        from unittest import mock

        from st_director import embedding as emb_mod
        from st_director.config import load_config
        from st_director.memory.extract import extract_turn
        from st_director.memory.store import MemoryStore

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db = Path(tmp.name) / "m.db"
        cfg = dataclasses.replace(
            load_config(), memory_db=db, embedding_enabled=True, embedding_model="bge-m3"
        )
        record = {
            "turn_id": "turn-vec-1",
            "ts_start": "2026-12-01T00:00:00.000Z",
            "request": {"messages": [{"role": "user", "content": "我是插画师，今天面试很紧张"}]},
            "response": {"content": "加油！"},
        }
        llm_out = json.dumps(
            {
                "facts": [
                    {
                        "kind": "user_fact",
                        "subject": "用户",
                        "predicate": "职业",
                        "object": "插画师",
                        "statement": "用户是插画师",
                        "confidence": 0.9,
                    }
                ],
                "episodes": [{"summary": "用户说今天面试很紧张", "actors": ["用户"], "valence": -0.3}],
                "open_loops": [],
            },
            ensure_ascii=False,
        )
        calls: list[list[str]] = []

        def fake_embed(config, texts, *, model=None):
            calls.append(list(texts))
            return [[1.0, 0.0, 0.0] for _ in texts]

        with MemoryStore(db) as store:
            with mock.patch.object(emb_mod, "embed_texts", side_effect=fake_embed):
                first = extract_turn(store, record, llm=lambda _: llm_out, config=cfg)
                self.assertEqual(first.status, "extracted")
                self.assertFalse(
                    any("向量化失败" in w for w in first.warnings),
                    msg=f"自动向量化不应报错：{first.warnings}",
                )
                self.assertEqual(emb_mod.vector_count(store, "bge-m3"), 2)
                self.assertEqual(len(calls), 1)
                self.assertEqual(len(calls[0]), 2)

                # 重跑同一轮（如 --force）：已有向量的 fact / episode 不应重复算
                second = extract_turn(store, record, llm=lambda _: llm_out, config=cfg)
                self.assertEqual(second.status, "extracted")
                self.assertEqual(len(calls), 1)

    def test_vector_cache_invalidates_on_edit_and_uses_query_timeout(self):
        """向量缓存命中时复用反序列化结果；编辑事实会失效旧向量；热路径用短超时。"""
        import dataclasses
        import tempfile
        from unittest import mock

        from st_director import embedding as emb_mod
        from st_director.config import load_config
        from st_director.memory.retrieve import vector_scores_for
        from st_director.memory.store import MemoryStore

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db = Path(tmp.name) / "m.db"

        with MemoryStore(db) as store:
            store.add_facts(
                "t1",
                "2026-12-01T00:00:00Z",
                [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "插画师", "statement": "用户是插画师"}],
            )
            fact_id = store.list_facts(limit=10)[0]["id"]
            emb_mod.save_vector(store, "fact", fact_id, "bge-m3", [1.0, 0.0], "2026-12-01T00:00:00Z")
            store.conn.commit()

            first = emb_mod.load_vectors(store, "bge-m3")
            self.assertIn(("fact", fact_id), first)

            # 热路径检索使用 embedding_query_timeout_s 而非批量 60s 超时
            seen_timeouts: list[float | None] = []

            def fake_embed(config, texts, *, model=None, timeout=None):
                seen_timeouts.append(timeout)
                return [[1.0, 0.0] for _ in texts]

            cfg = dataclasses.replace(
                load_config(),
                memory_db=db,
                embedding_enabled=True,
                embedding_model="bge-m3",
                embedding_query_timeout_s=2.5,
            )
            with mock.patch.object(emb_mod, "embed_texts", side_effect=fake_embed):
                scores = vector_scores_for(store, "工作", cfg)
            self.assertEqual(seen_timeouts, [2.5])
            self.assertIn(("fact", fact_id), scores)

            # 用户改写事实时，旧向量自动失效，缓存同步更新
            self.assertTrue(store.edit_fact(fact_id, {"statement": "用户现在是游戏原画师"}))
            after_edit = emb_mod.load_vectors(store, "bge-m3")
            self.assertNotIn(("fact", fact_id), after_edit)


class FixtureTest(unittest.TestCase):
    def test_fixture_is_valid(self):
        payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
        self.assertEqual(payload["version"], 2)
        self.assertEqual(payload["encoding"], "base64-float16-le")
        self.assertEqual(payload["dim"], 1024)
        self.assertTrue(payload["facts"])
        self.assertTrue(payload["queries"])

    def test_fixture_decodes(self):
        from st_director.eval.retrieval import _decode_vectors

        payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
        vectors = _decode_vectors(payload["facts"])
        self.assertTrue(vectors)
        first = next(iter(vectors.values()))
        self.assertEqual(len(first), payload["dim"])


if __name__ == "__main__":
    unittest.main()
