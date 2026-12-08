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
