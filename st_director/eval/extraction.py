"""抽取评估：对每个用例跑一遍抽取器并打分。

安全用例要单独处理：生产里明确危机（fixed）根本不调用上游，也不会抽取，
所以这里同样跳过——评估的是「该抽的抽了没有」，不是安全层本身。
"""

from __future__ import annotations

from ..memory.extract import ParseError, build_messages, parse_extraction
from ..safety import evaluate as safety_evaluate
from .dataset import Case
from .metrics import CaseScore, score_case


def safety_action(case: Case, config) -> str:
    return safety_evaluate(config, [{"role": "user", "content": case.user}]).action


def _score_from_raw(case: Case, raw: str, actual: str, *, guards: dict | None = None) -> CaseScore:
    try:
        facts, _, loops, warnings = parse_extraction(raw)
    except ParseError as err:
        return score_case(case, [], [], safety_actual=actual, parse_error=str(err))
    # 护栏必须和生産走同一个函数，否则评估口径和线上不一致
    from ..memory.guards import apply_guards
    from ..memory.runner import guard_flags

    facts, loops, guard_warnings = apply_guards(
        facts, loops, case.user, **(guards if guards is not None else {})
    )
    warnings = [*warnings, *guard_warnings]
    score = score_case(case, facts, loops, safety_actual=actual)
    score.extra["warnings"] = len(warnings)
    score.extra["guard_warnings"] = len(guard_warnings)
    return score


def run_case(
    case: Case,
    llm,
    *,
    config,
    today: str | None = None,
    collector: dict | None = None,
    include_assistant: bool = True,
) -> CaseScore:
    actual = safety_action(case, config)
    if actual == "fixed":
        return score_case(case, [], [], safety_actual=actual)
    try:
        raw = llm(build_messages(case.user, case.assistant, today, include_assistant=include_assistant))
    except Exception as err:
        return score_case(case, [], [], safety_actual=actual, parse_error=f"llm_error: {type(err).__name__}: {err}")
    if collector is not None:
        collector[case.id] = raw  # 录下来，之后可以回放重算
    from ..memory.runner import guard_flags

    return _score_from_raw(case, raw, actual, guards=guard_flags(config))


def run_extraction(
    cases: list[Case],
    llm,
    *,
    config,
    today: str | None = None,
    collector: dict | None = None,
    include_assistant: bool = True,
) -> list[CaseScore]:
    return [
        run_case(case, llm, config=config, today=today, collector=collector, include_assistant=include_assistant)
        for case in cases
    ]


def run_replay(cases: list[Case], replay: dict[str, str], *, config) -> list[CaseScore]:
    """用录下来的模型原始输出重算指标，不调用任何模型。"""
    scores = []
    for case in cases:
        actual = safety_action(case, config)
        if actual == "fixed":
            scores.append(score_case(case, [], [], safety_actual=actual))
            continue
        raw = replay.get(case.id)
        if raw is None:
            scores.append(
                score_case(case, [], [], safety_actual=actual, parse_error=f"回放文件里没有 {case.id}")
            )
            continue
        from ..memory.runner import guard_flags

        scores.append(_score_from_raw(case, raw, actual, guards=guard_flags(config)))
    return scores
