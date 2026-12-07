"""评估闭环：固定测试集 + 可复现的指标。

分三块：
- 抽取：事实 / 未闭合事件的准确率、召回率、类型准确率、违禁命中（需要 LLM，可回放）
- 检索：注入的文本里有没有该出现的记忆（确定性，不需要 LLM）
- 冲突：标记是否正确、用户否认或改写后是否正确收敛（确定性）

抽取那一块需要模型，CI 里没有模型也不需要 key，所以支持 **回放**：
把一次真实运行的模型原始输出存成 fixture，评估代码读它重算指标。
这样 CI 能守住「评分逻辑 + 数据集没被改坏」，而质量本身要本地跑真模型才更新。
"""

from .dataset import Case, load_cases, validate
from .matcher import hits, normalize
from .metrics import aggregate, render, score_case

__all__ = ["Case", "aggregate", "hits", "load_cases", "normalize", "render", "score_case", "validate"]
