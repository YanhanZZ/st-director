"""评估命令：跑评估、打基线、比对基线。"""

from __future__ import annotations

import json
from pathlib import Path

from ..config import Config
from ..memory.extract import make_llm
from .conflicts import render_conflicts, run_conflicts
from .dataset import load_cases, validate
from .extraction import run_extraction, run_replay
from .metrics import aggregate, render
from .retrieval import render_retrieval, run_retrieval

TOLERANCE = 1e-6


def flatten(report: dict) -> dict:
    """把三块报告压平成「指标名 -> 数值」，方便存基线和比对。"""
    flat: dict = {}
    extraction = report.get("extraction")
    if extraction:
        for group in ("facts", "loops"):
            for key in ("tp", "pred", "gold", "precision", "recall", "f1"):
                flat[f"extraction.{group}.{key}"] = extraction[group][key]
        for key in (
            "kind_accuracy",
            "forbidden_hits",
            "forbidden_loop_hits",
            "empty_correct",
            "empty_cases",
            "safety_correct",
            "safety_cases",
            "parse_errors",
            "cases",
        ):
            flat[f"extraction.{key}"] = extraction[key]
    retrieval = report.get("retrieval")
    if retrieval:
        for key in (
            "queries",
            "expected_total",
            "expected_hit",
            "recall",
            "precision",
            "f1",
            "retrieval_items",
            "useful_items",
            "noise_items",
            "core_items",
            "open_loop_missing",
            "avg_chars",
        ):
            flat[f"retrieval.{key}"] = retrieval[key]
    conflicts = report.get("conflicts")
    if conflicts:
        for key in ("cases", "detection_correct", "convergence_correct", "active_correct"):
            flat[f"conflicts.{key}"] = conflicts[key]
    return flat


def compare(current: dict, baseline: dict) -> list[str]:
    """返回不一致的指标；空列表表示没退化。"""
    diffs = []
    for key, expected in sorted(baseline.items()):
        actual = current.get(key)
        if isinstance(expected, float) or isinstance(actual, float):
            if expected is None or actual is None:
                if expected is not actual:
                    diffs.append(f"{key}: 基线 {expected} -> 现在 {actual}")
            elif abs(float(actual) - float(expected)) > TOLERANCE:
                diffs.append(f"{key}: 基线 {expected} -> 现在 {actual}")
        elif actual != expected:
            diffs.append(f"{key}: 基线 {expected} -> 现在 {actual}")
    return diffs


def build_report(
    config: Config,
    what: str,
    *,
    dataset=None,
    replay: Path | str | None = None,
    today=None,
    collector: dict | None = None,
) -> dict:
    report: dict = {}
    if what in ("all", "extract"):
        cases = load_cases(dataset)
        problems = validate(cases)
        if problems:
            raise ValueError("评估集有问题：\n  " + "\n  ".join(problems))
        if replay:
            outputs = json.loads(Path(replay).read_text(encoding="utf-8"))
            scores = run_replay(cases, outputs, config=config)
        else:
            scores = run_extraction(cases, make_llm(config), config=config, today=today, collector=collector)
        report["extraction"] = aggregate(scores)
    if what in ("all", "retrieval"):
        report["retrieval"] = run_retrieval()
    if what in ("all", "conflicts"):
        report["conflicts"] = run_conflicts()
    return report


def cmd_eval(config: Config, args) -> int:
    if args.sweep:
        from .sweep import best, render_sweep, sweep

        results = sweep()
        print(render_sweep(results))
        print()
        for floor in (0.0, 0.9):
            pick = best(results, min_recall=floor)
            if pick:
                print(
                    f"召回 ≥ {floor:.1f} 时 F1 最优：weights={pick['weights']} min_score={pick['min_score']} "
                    f"top_k={pick['top_k']} open_loops={pick['open_loops']} core_facts={pick['core_facts']} "
                    f"profile_facts={pick.get('profile_facts')}"
                    f"  -> 召回 {pick['recall']:.2f} 精度 {pick['precision']:.2f} F1 {pick['f1']:.2f} "
                    f"噪声 {pick['noise_items']} 漏注入 {pick['open_loop_missing']}"
                )
        return 0
    try:
        collector: dict = {} if args.record else None
        report = build_report(
            config, args.what, dataset=args.dataset, replay=args.replay, collector=collector
        )
    except ValueError as err:
        print(str(err))
        return 2

    if "extraction" in report:
        print("== 抽取 ==")
        print(render(report["extraction"]))
        print()
    if "retrieval" in report:
        print("== 检索 ==")
        print(render_retrieval(report["retrieval"]))
        print()
    if "conflicts" in report:
        print("== 冲突 ==")
        print(render_conflicts(report["conflicts"]))
        print()

    if args.record and collector is not None:
        path = Path(args.record)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(collector, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"模型原始输出已录制：{path}（{len(collector)} 条）")

    flat = flatten(report)
    if args.json_path:
        path = Path(args.json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
        print(f"完整结果已写入 {path}")

    if args.update_baseline:
        path = Path(args.update_baseline)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(flat, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"基线已更新：{path}")

    if args.check_baseline:
        baseline = json.loads(Path(args.check_baseline).read_text(encoding="utf-8"))
        diffs = compare(flat, baseline)
        if diffs:
            print(f"基线比对失败（{len(diffs)} 项不一致）：")
            for diff in diffs:
                print(f"  {diff}")
            return 1
        print(f"基线比对通过（{len(baseline)} 项指标一致）")
    return 0
