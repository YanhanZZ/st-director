"""评估命令：跑评估、打基线、比对基线。"""

from __future__ import annotations

import json
from pathlib import Path

from ..config import Config
from ..memory.extract import make_llm
from .conflicts import render_conflicts, run_conflicts
from .dataset import load_cases, validate

REAL_FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "eval_real_turns.json"
EXTERNAL_FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "eval_external_turns.json"


def load_all_cases(dataset=None) -> list:
    """默认评两桶：合成 + 真实（真实要文件存在才算）。

    显式给了 --dataset 就**只评那个文件**。外部数据集（external）**不会**被自动算进来——
    它是本地赛道（数据不进仓库），一旦本机存在就自动混进 `eval all`，
    指标口径和仓库里的基线就都对不上了。要评它就显式 `--dataset <外部 fixture>`。
    """
    if dataset:
        return load_cases(dataset)
    cases = load_cases(None)
    if Path(REAL_FIXTURE).is_file():
        cases += load_cases(REAL_FIXTURE)
    return cases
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
            for key in ("matched_preds", "pred", "matched_golds", "gold", "precision", "recall", "f1"):
                flat[f"extraction.{group}.{key}"] = extraction[group][key]
        for source, bucket in (extraction.get("by_source") or {}).items():
            for group in ("facts", "loops"):
                for key in ("matched_preds", "pred", "matched_golds", "gold", "precision", "recall", "f1"):
                    flat[f"extraction.{source}.{group}.{key}"] = bucket[group][key]
            flat[f"extraction.{source}.cases"] = bucket["cases"]
            flat[f"extraction.{source}.forbidden_hits"] = bucket["forbidden_hits"]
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
    vectors = report.get("retrieval_vectors")
    if vectors:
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
            flat[f"retrieval_vectors.{key}"] = vectors[key]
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
    relationship = report.get("relationship")
    if relationship:
        from .relationship import flatten as flatten_relationship

        flat.update(flatten_relationship(relationship))
    proactive = report.get("proactive")
    if proactive:
        from .proactive import flatten as flatten_proactive

        flat.update(flatten_proactive(proactive))
    tools = report.get("tools")
    if tools:
        from .tools import flatten as flatten_tools

        flat.update(flatten_tools(tools))
    intent = report.get("intent")
    if intent:
        for key in ("cases", "rule_correct", "rule_accuracy", "needs_model", "precision", "recall", "f1"):
            flat[f"intent.{key}"] = intent[key]
    review = report.get("review")
    if review:
        for key in (
            "cases",
            "blocked_cases",
            "blocked_detected",
            "blocked_recall",
            "false_alarms",
            "precision",
            "f1",
            "gap_cases",
            "gap_correct",
        ):
            flat[f"review.{key}"] = review[key]
    ooc = report.get("ooc")
    if ooc:
        for key in (
            "cases",
            "tp",
            "fp",
            "tn",
            "fn",
            "precision",
            "recall",
            "f1",
            "hard_cases",
            "hard_detected",
            "hard_recall",
            "soft_cases",
            "soft_detected",
            "soft_recall",
        ):
            flat[f"ooc.{key}"] = ooc[key]
    if "rag_advanced" in report:
        from .rag_advanced import flatten_rag_advanced

        flat.update(flatten_rag_advanced(report["rag_advanced"]))
    if "real_guards" in report:
        from .real_guards import flatten_real_guards

        flat.update(flatten_real_guards(report["real_guards"]))
    return flat


def compare(current: dict, baseline: dict, prefix: str | None = None) -> list[str]:
    """返回不一致的指标；空列表表示没退化。

    `prefix` 只比对某一段指标（比如只看 `ooc.`）。跑单项评估时用——
    基线文件里存着全套指标，只跑一项的话其余项都取不到值，
    直接比对会把「没跑」误报成「退化了」。
    """
    if prefix:
        current = {k: v for k, v in current.items() if k.startswith(prefix)}
        baseline = {k: v for k, v in baseline.items() if k.startswith(prefix)}
    diffs = []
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
    include_assistant: bool = True,
) -> dict:
    report: dict = {}
    if what in ("all", "extract"):
        cases = load_all_cases(dataset)
        problems = validate(cases)
        if problems:
            raise ValueError("评估集有问题：\n  " + "\n  ".join(problems))
        if replay:
            outputs = json.loads(Path(replay).read_text(encoding="utf-8"))
            scores = run_replay(cases, outputs, config=config)
        else:
            scores = run_extraction(
                cases,
                make_llm(config),
                config=config,
                today=today,
                collector=collector,
                include_assistant=include_assistant,
            )
        report["extraction"] = aggregate(scores)
    if what in ("all", "retrieval"):
        report["retrieval"] = run_retrieval()
    if what in ("all", "retrieval_vectors"):
        # 混合召回单独报：向量路径和纯字面路径是两个不同的配置，
        # 混在一个数里看不出是哪个退化了。
        report["retrieval_vectors"] = run_retrieval(params={"use_vectors": True})
    if what in ("all", "conflicts"):
        report["conflicts"] = run_conflicts()
    if what in ("all", "relationship"):
        from .relationship import run as run_relationship

        report["relationship"] = run_relationship()
    if what in ("all", "proactive"):
        from .proactive import run as run_proactive

        report["proactive"] = run_proactive()
    if what in ("all", "ooc"):
        from .ooc import run_ooc

        report["ooc"] = run_ooc()
    if what in ("all", "review"):
        from .review import run_review

        report["review"] = run_review()
    if what in ("all", "tools"):
        from .tools import run as run_tools

        report["tools"] = run_tools()
    if what in ("all", "intent"):
        from .intent import run_intent

        report["intent"] = run_intent()
    if what == "rag_advanced":
        from .rag_advanced import run_rag_advanced

        report["rag_advanced"] = run_rag_advanced(dataset or None)
    if what == "real_guards":
        from .real_guards import run_real_guards

        report["real_guards"] = run_real_guards(dataset or None)
    return report


LONGHORIZON_SCALARS = (
    "turns",
    "errors",
    "ooc_hard_turns",
    "ooc_soft_turns",
    "probes",
    "probe_hits",
    "probe_recall",
    "forbid_cases",
    "forbid_violations",
    "ooc_count",
    "memory_checks",
    "memory_hits",
    "memory_capture",
    "avg_reply_chars",
    "reply_trend",
    "avg_injected_chars",
    "max_injected_chars",
    "final_memory_items",
    "ungrounded_memory",
    "intent_tool_turns",
    "intent_companion_turns",
    "intent_needs_model_turns",
    "tool_exposed_turns",
    "tool_leak_turns",
    "tool_leak_tools",
    "review_flagged_turns",
    "review_blocked_turns",
    "review_hard_findings",
    "review_safety_gaps",
)


def flatten_longhorizon(report: dict) -> dict:
    return {f"longhorizon.{key}": report[key] for key in LONGHORIZON_SCALARS}


def cmd_eval(config: Config, args) -> int:
    if args.what == "longhorizon":
        from .longhorizon import load_replay, load_scenario, run_scenario, save_replay, score
        from .longhorizon import render as render_longhorizon

        if args.replay:
            turns = load_replay(args.replay)
            print(f"回放 {len(turns)} 轮：{args.replay}")
        else:
            def progress(result, notes):
                injected = "有" if result.injected else "无"
                print(
                    f"  第 {result.index:>2} 轮  注入{injected}（{result.injected_chars} 字符）  "
                    f"回复 {len(result.reply)} 字符  记忆 {len(result.memory_after)} 条",
                    flush=True,
                )

            turns = run_scenario(config, max_turns=args.turns or None, on_turn=progress)
        report = score(turns, scenario=load_scenario())
        print()
        print(render_longhorizon(report, verbose=args.verbose))

        if args.record:
            save_replay(turns, args.record)
            print(f"\n整段对话已录制：{args.record}")
        flat = flatten_longhorizon(report)
        if args.update_baseline:
            path = Path(args.update_baseline)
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

    if args.what == "intent" and (args.record or args.replay):
        # 兜底层要调模型，所以单独走一条：录制 / 回放 + 独立的基线文件。
        # `eval all` 和不带 --record/--replay 的 `eval intent` 仍然只跑规则层（确定性）。
        from .intent import flatten_intent, render_intent, run_intent

        fallback = json.loads(Path(args.replay).read_text(encoding="utf-8")) if args.replay else None
        collector: dict = {} if args.record else None
        if fallback is not None:
            print(f"回放兜底结果：{args.replay}（{len(fallback)} 条）")
        report = run_intent(config=config, fallback=fallback, collector=collector)
        print(render_intent(report))

        if args.record and collector is not None:
            path = Path(args.record)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(collector, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"\n兜底结果已录制：{path}（{len(collector)} 条）")

        flat = flatten_intent(report)
        if args.update_baseline:
            path = Path(args.update_baseline)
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

    if args.what == "simulate":
        from . import simulator as sim
        from .longhorizon import load_replay, save_replay

        profile = sim.load_profile(args.profile or None)
        if args.replay:
            turns = load_replay(args.replay)
            print(f"回放 {len(turns)} 轮：{args.replay}")
        else:
            def progress(result, notes):
                print(
                    f"  第 {result.index:>2} 轮  注入 {result.injected_chars} 字符  "
                    f"指令 {'有' if result.directive else '无'}  回复 {len(result.reply)} 字符  "
                    f"记忆 {len(result.memory_after)} 条  亲近 {float((result.relationship or {}).get('closeness', 0)):.2f}",
                    flush=True,
                )

            turns = sim.run_simulated(
                config,
                profile_path=args.profile or None,
                turns=args.turns or 0,
                actor_model=getattr(args, "actor_model", "") or "",
                on_turn=progress,
                proactive=not getattr(args, "no_proactive", False),
            )
        report = sim.score(turns, profile)
        report["_turns"] = turns
        print()
        print(sim.render(report, verbose=args.verbose))

        if args.record:
            save_replay(turns, args.record)
            print(f"\n整段对话已录制：{args.record}")
        flat = sim.flatten(report)
        if args.update_baseline:
            path = Path(args.update_baseline)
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
            config,
            args.what,
            dataset=args.dataset,
            replay=args.replay,
            collector=collector,
            include_assistant=args.assistant_text,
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
    if "retrieval_vectors" in report:
        print("== 检索（混合召回：字面 + 向量） ==")
        print(render_retrieval(report["retrieval_vectors"]))
        print()
    if "conflicts" in report:
        print("== 冲突 ==")
        print(render_conflicts(report["conflicts"]))
        print()
    if "tools" in report:
        from .tools import render as render_tools

        print(render_tools(report["tools"]))
        print()
    if "relationship" in report:
        from .relationship import render as render_relationship

        print(render_relationship(report["relationship"]))
        print()
    if "proactive" in report:
        from .proactive import render as render_proactive

        print(render_proactive(report["proactive"]))
        print()
    if "ooc" in report:
        from .ooc import render_ooc

        print(render_ooc(report["ooc"]))
        print()
    if "review" in report:
        from .review import render_review

        print(render_review(report["review"]))
        print()
    if "intent" in report:
        from .intent import render_intent

        print(render_intent(report["intent"]))
        print()
    if "rag_advanced" in report:
        from .rag_advanced import render_rag_advanced

        print(render_rag_advanced(report["rag_advanced"]))
        print()
    if "real_guards" in report:
        from .real_guards import render_real_guards

        print(render_real_guards(report["real_guards"]))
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
        # 单项评估只更新自己那一段：基线文件里存着全套指标，
        # 整份覆盖会把没跑的那些段抹掉。
        prefix = f"{args.what}." if args.what != "all" else None
        if prefix and path.is_file():
            existing = json.loads(path.read_text(encoding="utf-8"))
            merged = {
                key: value
                for key, value in existing.items()
                if not key.startswith(prefix)
            }
            merged.update(flat)
            flat = merged
        path.write_text(json.dumps(flat, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"基线已更新：{path}")

    if args.check_baseline:
        baseline = json.loads(Path(args.check_baseline).read_text(encoding="utf-8"))
        # 单项评估只比那一段：基线存着全套指标，只跑一项的话其余项取不到值
        prefix = f"{args.what}." if args.what != "all" else None
        diffs = compare(flat, baseline, prefix=prefix)
        if diffs:
            print(f"基线比对失败（{len(diffs)} 项不一致）：")
            for diff in diffs:
                print(f"  {diff}")
            return 1
        checked = len([k for k in baseline if not prefix or k.startswith(prefix)])
        print(f"基线比对通过（{checked} 项指标一致）")
    return 0
