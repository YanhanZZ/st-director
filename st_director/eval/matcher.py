"""预测结果和金标准怎么算「对」。

不用字符串相等（模型会改写措辞），也不用相似度阈值——短中文事实上阈值会误配
（「喜欢咖啡」和「喜欢茶」的二元组 Jaccard 正好 0.5）。做法是：金标准写**区分性关键词**，
预测语句里包含该关键词即算命中；类型单独算准确率。

好处是确定性、可复现、容易人工复核；代价是金标准要人工写得够具体。
"""

from __future__ import annotations

from dataclasses import dataclass, field

_PUNCT = set("，。！？、；：""''（）《》【】…—,.!?;:()[]{}\"' \t\r\n·")


def normalize(text) -> str:
    return "".join(ch for ch in str(text or "") if ch not in _PUNCT).lower()


def hits(pred_text: str, keys: list[str]) -> bool:
    """预测文本里是否包含任一关键词。"""
    haystack = normalize(pred_text)
    return any(normalize(key) in haystack for key in keys if str(key).strip())


@dataclass
class MatchResult:
    pairs: list[tuple[int, int]] = field(default_factory=list)  # (预测下标, 金标准下标)
    kind_ok: int = 0
    unmatched_preds: list[int] = field(default_factory=list)
    unmatched_golds: list[int] = field(default_factory=list)


def match(
    preds: list[dict],
    golds: list[dict],
    *,
    text_key: str = "statement",
    kind_key: str | None = "kind",
) -> MatchResult:
    """每个金标准找第一条命中关键词的预测。**一条预测可以满足多个金标准。**

    为什么不是一对一：真实对话的句子长，抽取器常把几个事实合并成一条
    （「用户在看日语版柯南剧场版，听不懂日语」）。一对一匹配会把这种合并判成漏抽，
    而信息其实都在。召回按金标准算、精度按预测算，所以不会互相抵消。
    """
    result = MatchResult()
    used: set[int] = set()
    for gold_index, gold in enumerate(golds):
        keys = gold.get("keys") or []
        for pred_index, pred in enumerate(preds):
            if hits(str(pred.get(text_key) or ""), keys):
                used.add(pred_index)
                result.pairs.append((pred_index, gold_index))
                if kind_key is None or pred.get(kind_key) == gold.get(kind_key):
                    result.kind_ok += 1
                break
        else:
            result.unmatched_golds.append(gold_index)
    result.unmatched_preds = [i for i in range(len(preds)) if i not in used]
    return result
