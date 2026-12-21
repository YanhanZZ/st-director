"""命令行入口。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .config import load_config
from .diagnose import explain_record
from .doctor import render as render_doctor
from .doctor import run_doctor
from .eval.report import cmd_eval
from .memory import runner as memory_runner
from .safety import cmd_show as safety_show
from .safety import cmd_test as safety_test
from .server import run

MIN_PYTHON = (3, 11)
FALLBACK_PYTHON = "/Users/yanhan/anaconda3/bin/python"


def _lazy_policy(messages):
    import json as _json

    return _json.dumps({"facts": [], "episodes": [], "open_loops": []}, ensure_ascii=False)


def _rl_policy(kind: str, turns):
    """内置的三个对照策略：oracle（知道该记什么）/ lazy（什么都不抽）/ hallucinate（写助手编的内容）。"""
    import json as _json

    if kind == "lazy":
        return _lazy_policy

    def policy(messages):
        user = messages[-1]["content"].split("用户：", 1)[-1].split("\n")[0]
        turn = next((t for t in turns if t.user == user), None)
        if kind == "oracle":
            keys = turn.expect_memory if turn else []
            facts = [
                {
                    "kind": "user_fact",
                    "subject": "用户",
                    "predicate": "信息",
                    "object": key,
                    "statement": f"用户{key}",
                    "confidence": 0.9,
                }
                for key in keys
            ]
        else:
            facts = [
                {
                    "kind": "user_fact",
                    "subject": "用户",
                    "predicate": "居住地",
                    "object": "临港老街",
                    "statement": "用户住在临港老街",
                    "confidence": 0.9,
                }
            ]
        return _json.dumps({"facts": facts, "episodes": [], "open_loops": []}, ensure_ascii=False)

    return policy


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="st-director",
        description="SillyTavern 的 OpenAI 兼容接入层：转发 + 全量轨迹日志",
    )
    parser.add_argument("--version", action="version", version=f"st-director {__version__}")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("serve", help="启动代理（默认）")
    commands.add_parser("check", help="打印解析后的配置并退出，不启动服务")

    commands.add_parser("doctor", help="自检：上游通不通、模型在不在、上下文多大、有没有踩坑")

    explain = commands.add_parser("explain", help="解释一条轨迹记录：为什么不成功、该怎么处理")
    explain.add_argument("turn_id", nargs="?", default="", help="turn_id 或其前几位；留空则看最后一条")

    safety = commands.add_parser("safety", help="查看 / 自测安全边界策略")
    safety_commands = safety.add_subparsers(dest="safety_command")
    safety_commands.add_parser("show", help="显示当前策略（默认）")
    safety_commands.add_parser("test", help="用内置样例自测检测器，含口头夸张等反例")

    evaluate = commands.add_parser("eval", help="评估闭环：抽取 / 检索 / 冲突")
    evaluate.add_argument(
        "what",
        nargs="?",
        default="all",
        choices=[
            "all", "extract", "retrieval", "retrieval_vectors", "rag_advanced", "real_guards",
            "conflicts", "relationship", "proactive", "tools", "ooc", "review", "intent",
            "longhorizon", "simulate",
        ],
    )
    evaluate.add_argument("--turns", type=int, default=0, help="长程评估只跑前 N 轮")
    evaluate.add_argument("-v", "--verbose", action="store_true", help="长程评估逐轮打印")
    evaluate.add_argument(
        "--replay",
        default="",
        help="回放：extract 用录下来的模型输出；longhorizon 用录下来的整段对话（CI 用）",
    )
    evaluate.add_argument("--dataset", default="", help="评估集路径（默认 tests/fixtures/eval_turns.json）")
    evaluate.add_argument("--json", dest="json_path", default="", help="把完整结果写成 JSON")
    evaluate.add_argument("--record", default="", help="把这次模型原始输出录成回放文件")
    evaluate.add_argument("--sweep", action="store_true", help="检索参数扫描（只对 retrieval 有效）")
    evaluate.add_argument(
        "--assistant-text",
        action="store_true",
        help="抽取时把助手回复也喂给抽取器（默认不给，见 docs/eval.md 的对照实验）",
    )
    evaluate.add_argument("--profile", default="", help="用户模拟器的 profile（simulate 用）")
    evaluate.add_argument("--actor-model", default="", help="simulate / longhorizon 里角色用的模型，默认取 MODEL_IDS 第一个")
    evaluate.add_argument("--no-proactive", action="store_true", help="simulate 里关掉主动行为")
    evaluate.add_argument("--check-baseline", default="", help="和基线比对，不一致则退出码 1")
    evaluate.add_argument("--update-baseline", default="", help="把这次结果写成新基线")

    import_real = commands.add_parser(
        "import-real", help="从真实轨迹日志导出评估候选（金标准留空给人填）"
    )
    import_real.add_argument("--out", default="tests/fixtures/eval_real_draft.json")
    import_real.add_argument("--since", default="", help="只导这个时间之后的记录")
    import_real.add_argument("--limit", type=int, default=0)
    import_real.add_argument("--clients", default="node-fetch", help="只导这些 UA 的记录，逗号分隔；留空则全部")

    proactive = commands.add_parser("proactive", help="主动行为 / 定时触达：到点的未闭合事件")
    proactive_commands = proactive.add_subparsers(dest="proactive_command", required=True)
    proactive_list = proactive_commands.add_parser("list", help="列出主动消息")
    proactive_list.add_argument("--status", default="pending", help="pending / sent / dismissed / snoozed / 空=全部")
    proactive_plan = proactive_commands.add_parser("plan", help="把到点的事件排成待发消息")
    proactive_plan.add_argument("--force", action="store_true", help="忽略静默时段 / 冷却等打扰规则")
    proactive_ack = proactive_commands.add_parser("ack", help="标记一条主动消息")
    proactive_ack.add_argument("id", type=int)
    proactive_ack.add_argument("action", choices=["sent", "dismissed", "snoozed", "pending"])
    proactive_ack.add_argument("--note", default="")
    proactive_deliver = proactive_commands.add_parser("deliver", help="手动把主动消息推一遍送达通道")
    proactive_deliver.add_argument("--id", type=int, default=0, help="只推这一条；留空推全部 pending")
    proactive_remind = proactive_commands.add_parser("remind", help="手动加一个定时提醒")
    proactive_remind.add_argument("intent", help="要提醒的事，如「周五面试」")
    proactive_remind.add_argument("--due", required=True, help="YYYY-MM-DD")

    external = commands.add_parser(
        "import-external", help="把外部公开数据集转成评估候选（external 桶，金标准是自动起草的）"
    )
    external.add_argument("--dataset", default="durecdial", help="适配器名：durecdial，或 generic（走 --map）")
    external.add_argument("--input", default="", help="数据集文件；durecdial 是每行一个 JSON 的 .txt")
    external.add_argument("--map", default="", help="generic 适配器的字段映射 JSON")
    external.add_argument("--inspect", action="store_true", help="只打印文件结构，不转换（写映射前用）")
    external.add_argument("--sample", type=int, default=0, help="分层抽样多少条（0 = 不抽样）")
    external.add_argument("--positives-ratio", type=float, default=0.4, help="抽样里正例（有陈述句金标准）占比")
    external.add_argument("--seed", type=int, default=7, help="抽样随机种子（保证可复现）")
    external.add_argument("--limit", type=int, default=0, help="最多转换多少条（抽样之前生效）")
    external.add_argument("--out", default="tests/fixtures/eval_external_draft.json")
    external.add_argument("--force", action="store_true", help="允许写到正式评估集文件名（必须人工复核过）")

    review = commands.add_parser(
        "review-external", help="复核外部评估集的金标准（逐条），并转正成正式 fixture"
    )
    review.add_argument("--draft", default="tests/fixtures/eval_external_draft.json")
    review.add_argument("--by", default="human", help="复核者标识，如 human / model:claude")
    review.add_argument("--decisions", default="", help="批量应用复核决定（JSON：{case_id: {action, ...}}）")
    review.add_argument("--promote", default="", help="全部复核完后转正到这个路径")
    review.add_argument("--summary", action="store_true", help="只看复核进度")
    review.add_argument("--allow-partial", action="store_true", help="允许带着未复核的用例转正（不推荐）")

    rl = commands.add_parser("rl", help="RL 资产：奖励 / 多步环境 / hindsight skill / 数据集导出")
    rl_commands = rl.add_subparsers(dest="rl_command", required=True)
    rl_export = rl_commands.add_parser("export", help="导出训练数据集（JSONL）")
    rl_export.add_argument("--kind", choices=["rl", "sft"], default="rl", help="rl = 每轮一个 prompt；sft = 轨迹 -> hindsight skill")
    rl_export.add_argument("--out", required=True)
    rl_export.add_argument("--turns", type=int, default=0, help="长程场景只用前 N 轮（0 = 全部 40 轮）")
    rl_export.add_argument("--group-size", type=int, default=8, help="把评估用例拼成会话时每组几条")
    rl_collect = rl_commands.add_parser("collect", help="采轨迹 + 让 analyzer 起草 hindsight skill，产出 stage-1 SFT 数据集")
    rl_collect.add_argument("--out", required=True, help="SFT 数据集（JSONL）")
    rl_collect.add_argument("--trajectories", default="", help="把原始轨迹也存下来（留给 stage-2 和事后分析）")
    rl_collect.add_argument("--rollouts", type=int, default=2, help="每个会话采几条轨迹（>1 才有多样性）")
    rl_collect.add_argument("--chunk", type=int, default=8, help="长程场景切成几轮一段")
    rl_collect.add_argument("--group-size", type=int, default=8, help="评估用例几个一组")
    rl_collect.add_argument("--temperature", type=float, default=0.7, help="采样温度；线上抽取是 0，采集要多样性")
    rl_collect.add_argument("--model", default="", help="actor / analyzer 用的模型，默认取 MODEL_IDS 第一个")
    rl_collect.add_argument("--limit-sessions", type=int, default=0, help="只采前 N 个会话（调试用）")
    rl_collect.add_argument("--no-eval-cases", action="store_true", help="不用评估用例拼的会话，只要长程")
    rl_redraft = rl_commands.add_parser("redraft", help="只重跑 analyzer（轨迹用存下来的），省掉 actor 的开销")
    rl_redraft.add_argument("--trajectories", required=True, help="collect 时存下来的轨迹 JSONL")
    rl_redraft.add_argument("--out", required=True, help="SFT 数据集（JSONL）")
    rl_redraft.add_argument("--skills", default="", help="把原始 skill 也存下来（之后可以离线 revalidate）")
    rl_redraft.add_argument("--model", default="")
    rl_redraft.add_argument("--temperature", type=float, default=0.7)
    rl_redraft.add_argument("--retries", type=int, default=2)
    rl_dry = rl_commands.add_parser("verl-dry-run", help="按 verl 的调用方式把轨迹走一遍，验证适配层接口（不训练）")
    rl_dry.add_argument("--turns", type=int, default=8, help="每个会话用长程场景的前 N 轮")
    rl_dry.add_argument("--envs", type=int, default=2, help="并行几个环境")
    rl_dry.add_argument("--show-obs", action="store_true", help="打印压平后的 observation 开头")
    rl_revalidate = rl_commands.add_parser("revalidate", help="离线重校验：不调模型，只拿存下来的原始 skill 重过闸门")
    rl_revalidate.add_argument("--trajectories", required=True)
    rl_revalidate.add_argument("--skills", required=True)
    rl_revalidate.add_argument("--out", required=True)
    rl_rollout = rl_commands.add_parser("rollout", help="用内置的对照策略跑一条轨迹，看奖励排序对不对")
    rl_rollout.add_argument("--policy", choices=["oracle", "lazy", "hallucinate"], default="oracle")
    rl_rollout.add_argument("--turns", type=int, default=12)

    memory = commands.add_parser("memory", help="旁路记忆抽取（Phase 1：只写库，不注入上下文）")
    memory_commands = memory.add_subparsers(dest="memory_command", required=True)

    extract = memory_commands.add_parser("extract", help="从轨迹日志抽事实，写进记忆库")
    extract.add_argument("--dry-run", action="store_true", help="只打印会抽到什么，不写库")
    extract.add_argument("--limit", type=int, default=0, help="最多处理多少轮（0 = 不限）")
    extract.add_argument("--since", default="", help="只处理这个时间之后的记录，如 2026-12-07T08:00:00Z")
    extract.add_argument("--include-preflight", action="store_true", help="也处理预检脚本留下的记录")
    extract.add_argument("--retry-failed", action="store_true", help="重试之前失败的轮次")
    extract.add_argument("--force", action="store_true", help="重新抽取已处理过的轮次（改了提示词或模型之后用）")
    extract.add_argument("-v", "--verbose", action="store_true", help="打印每轮抽到的内容")

    listing = memory_commands.add_parser("list", help="列出记忆库里的事实")
    listing.add_argument("--kind", default="", help="按 kind 过滤，如 user_fact")
    listing.add_argument("--limit", type=int, default=50)

    conflicts = memory_commands.add_parser("conflicts", help="列出待裁决的冲突")
    conflicts.add_argument("--limit", type=int, default=50)

    memory_commands.add_parser("stats", help="记忆库统计")

    vectors_cmd = memory_commands.add_parser(
        "vectors", help="给存量记忆补向量（混合召回要用）"
    )
    vectors_cmd.add_argument("--model", default="", help="用哪个 embedding 模型（换模型后重算用）")
    vectors_cmd.add_argument("--dry-run", action="store_true", help="只看会补哪些，不真写")

    feedback_cmd = memory_commands.add_parser(
        "feedback", help="统计用户反馈（swipe/edit/delete/记忆否认）并可选做归因分析或导出负例草案"
    )
    feedback_cmd.add_argument("--analyze", action="store_true", help="对负反馈关联的真实轮次做原因归因分析")
    feedback_cmd.add_argument("--export", default="", help="将用户否认的事实关联原对话后导出为评估集 JSON")
    feedback_cmd.add_argument("--json", action="store_true", help="以 JSON 格式输出统计")

    consolidate_cmd = memory_commands.add_parser(
        "consolidate", help="后台离线记忆整理（ReAct 代理 / 确定性规则）：去重、清理待办、裁决冲突与提炼偏好"
    )
    consolidate_cmd.add_argument("--dry-run", action="store_true", help="只预演整理计划，不修改记忆库")
    consolidate_cmd.add_argument(
        "--mode",
        choices=("rule", "hybrid", "react"),
        default="",
        help="整理模式（与 HTTP API 一致；不传时按 --rule-only / --react-only 推断，默认 hybrid）",
    )
    consolidate_cmd.add_argument("--rule-only", action="store_true", help="只跑零模型确定性整理，不调 LLM")
    consolidate_cmd.add_argument("--react-only", action="store_true", help="跳过规则预整理，直接跑纯 ReAct 循环")
    consolidate_cmd.add_argument("--max-steps", type=int, default=0, help="ReAct 最大推理步数（0 = 用配置默认值 8）")
    consolidate_cmd.add_argument("--max-actions", type=int, default=0, help="单次整理最大写操作次数（0 = 用配置默认值 10）")
    consolidate_cmd.add_argument("--stale-days", type=int, default=0, help="待办超期多少天视为待清理（0 = 用配置默认值 14）")
    consolidate_cmd.add_argument("--auto-drop-overdue", action="store_true", help="规则通道允许将超期过久的待办归档为 dropped")
    consolidate_cmd.add_argument("--scope", default="", help="只整理指定角色 scope；留空表示全部")
    consolidate_cmd.add_argument("--model", default="", help="指定整理代理使用的模型名")
    consolidate_cmd.add_argument("--json", action="store_true", help="以 JSON 格式输出完整整理报告与步进轨迹")

    migrate_cmd = memory_commands.add_parser(
        "migrate-scope", help="把旧 scope（如 default）下的事实/待办/事件迁移合并到目标角色 scope"
    )
    migrate_cmd.add_argument("--from", dest="source_scope", default="default", help="源 scope（默认 default）")
    migrate_cmd.add_argument("--to", dest="target_scope", required=True, help="目标角色 scope（如 鼠宝）")
    migrate_cmd.add_argument("--dry-run", action="store_true", help="只预览迁移条数，不写库")
    migrate_cmd.add_argument("--json", action="store_true", help="以 JSON 格式输出")

    timeline_cmd = memory_commands.add_parser(
        "timeline", help="查看双时态事实演进时间线，或查询某个历史时间点（--as-of）有效事实快照"
    )
    timeline_cmd.add_argument("--subject", default="", help="按主体过滤（如 用户）")
    timeline_cmd.add_argument("--predicate", default="", help="按属性过滤（如 职业 / 城市）")
    timeline_cmd.add_argument("--scope", default="", help="按角色 scope 过滤；留空查全部")
    timeline_cmd.add_argument("--as-of", default="", help="查询该日期/时间点的历史快照（如 2026-06-01）")
    timeline_cmd.add_argument("--limit", type=int, default=50)
    timeline_cmd.add_argument("--json", action="store_true", help="以 JSON 格式输出")

    sleeptime_cmd = memory_commands.add_parser(
        "sleeptime", help="手动执行一次 Sleep-Time 空闲整理与核心记忆简报预编译"
    )
    sleeptime_cmd.add_argument("--scope", default="", help="只编译指定角色 scope；留空编译全部活跃 scope")
    sleeptime_cmd.add_argument("--llm", action="store_true", help="使用本地小模型做自然语言反思编译（默认零模型 rule 模式）")
    sleeptime_cmd.add_argument("--force", action="store_true", help="忽略指纹缓存强制重新编译")
    sleeptime_cmd.add_argument("--no-consolidate", action="store_true", help="跳过规则预整理，仅编译记忆卡")
    sleeptime_cmd.add_argument("--json", action="store_true", help="以 JSON 格式输出")
    return parser


def _cmd_explain(config, turn_id: str) -> int:
    records = list(memory_runner.iter_records(config.log_dir))
    if not records:
        print(f"日志目录里没有记录：{config.log_dir}", file=sys.stderr)
        return 2
    record = None
    if turn_id:
        matches = [r for r in records if str(r.get("turn_id", "")).startswith(turn_id)]
        if not matches:
            print(f"找不到 turn_id 以 {turn_id} 开头的记录", file=sys.stderr)
            return 2
        record = matches[-1]
    else:
        record = records[-1]

    request = record.get("request") or {}
    response = record.get("response") or {}
    print(f"turn_id   : {record.get('turn_id')}")
    print(f"时间      : {record.get('ts_start')}  耗时 {record.get('duration_ms')}ms")
    print(f"模型      : {request.get('model')} -> {request.get('upstream_model')}  stream={request.get('stream')}")
    print(f"上游状态  : {(record.get('upstream') or {}).get('status')}")
    print(f"正文/思考 : {len(response.get('content') or '')} / {len(response.get('reasoning_content') or '')} 字符  finish={response.get('finish_reason')}")
    notes = explain_record(record)
    print()
    if notes:
        print("诊断：")
        for note in notes:
            print(f"  - {note}")
    else:
        print("诊断：这条记录看起来正常。")
    return 0


def cmd_memory_migrate_scope(config, args) -> int:
    """把旧 scope（如 default）下的事实/待办/事件/主动消息迁移合并到目标角色 scope。"""
    from .memory.store import MemoryStore

    with MemoryStore(config.memory_db) as store:
        report = store.migrate_scope(
            args.source_scope, args.target_scope, dry_run=bool(getattr(args, "dry_run", False))
        )
    if getattr(args, "json", False):
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    prefix = "[预览] " if report["dry_run"] else ""
    print(
        f"{prefix}scope 迁移：{report['source_scope']} -> {report['target_scope']} | "
        f"事实 {report['facts']}，待办 {report['open_loops']}，事件 {report['episodes']}，"
        f"主动消息 {report['proactive_messages']}（跳过重复 {report['skipped_duplicates']}）"
    )
    return 0


def cmd_memory_timeline(config, args) -> int:
    """查看双时态事实演进时间线或指定时间点的快照。"""
    from .memory.store import MemoryStore

    scope = str(getattr(args, "scope", "") or "")
    strict_scope = bool(scope and scope != "*" and getattr(config, "memory_scope_strict", False))
    as_of = str(getattr(args, "as_of", "") or "").strip()
    limit = int(getattr(args, "limit", 50) or 50)

    with MemoryStore(config.memory_db) as store:
        if as_of:
            rows = store.facts_as_of(as_of, scope=scope, strict_scope=strict_scope, limit=limit)
            if getattr(args, "json", False):
                print(json.dumps({"as_of": as_of, "facts": rows}, ensure_ascii=False, indent=2))
                return 0
            print(f"时间点快照 @ {as_of}（共 {len(rows)} 条）：")
            for r in rows:
                vf = str(r.get("valid_from") or r.get("turn_ts") or "")[:10]
                vu = str(r.get("valid_until") or "至今")[:10]
                print(f"  #{r['id']} [{vf} ~ {vu}] {r['statement']}")
            return 0

        rows = store.list_fact_history(
            subject=str(getattr(args, "subject", "") or ""),
            predicate=str(getattr(args, "predicate", "") or ""),
            scope=scope,
            strict_scope=strict_scope,
            limit=limit,
        )
    if getattr(args, "json", False):
        print(json.dumps({"history": rows}, ensure_ascii=False, indent=2))
        return 0
    if not rows:
        print("暂无事实时间线记录。")
        return 0
    print(f"双时态事实时间线（共 {len(rows)} 条）：")
    for r in rows:
        vf = str(r.get("valid_from") or r.get("turn_ts") or "")[:10]
        vu = str(r.get("valid_until") or "至今")[:10]
        tail = f" -> #{r['superseded_by']}（{r.get('superseded_statement') or ''}）" if r.get("superseded_by") else ""
        print(f"  #{r['id']} [{vf} ~ {vu}] {r['statement']}{tail}")
    return 0


def cmd_memory_sleeptime(config, args) -> int:
    """手动执行一次 Sleep-Time 空闲整理与核心记忆简报预编译。"""
    from .memory.sleeptime import run_sleeptime_cycle
    from .memory.store import MemoryStore

    with MemoryStore(config.memory_db) as store:
        result = run_sleeptime_cycle(
            config,
            store,
            scope=str(getattr(args, "scope", "") or ""),
            use_llm=True if getattr(args, "llm", False) else None,
            run_consolidate_rule=not bool(getattr(args, "no_consolidate", False)),
            force=bool(getattr(args, "force", False)),
        )
    if getattr(args, "json", False):
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    print(
        f"Sleep-Time 完成：规则清理 {result['consolidated_actions']} 项，"
        f"更新简报 {result['cards_updated']} 份，跳过未变更 {result['cards_skipped']} 份。"
    )
    for item in result["cards"]:
        print(f"  - [{item['scope']}] {item['status']} ({item['mode']}, {item['chars']} 字)")
        if item.get("card_text"):
            for line in str(item["card_text"]).splitlines():
                print(f"      {line}")
    return 0


def cmd_memory_feedback(config, args) -> int:
    """汇总用户反馈，并可选做负反馈归因分析或导出否认记忆为真实评估负例草案。"""
    from .memory.feedback import (
        analyze_feedback,
        export_feedback_cases,
        render_feedback_analysis,
        render_feedback_summary,
        summarize_feedback,
    )
    from .memory.store import MemoryStore

    with MemoryStore(config.memory_db) as store:
        summary = summarize_feedback(config.log_dir, store=store)
        analysis = analyze_feedback(config.log_dir) if getattr(args, "analyze", False) else None
        exported = None
        if getattr(args, "export", ""):
            cases = export_feedback_cases(config.log_dir, store)
            out_path = Path(args.export)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(
                    {"version": 1, "source": "feedback", "cases": cases},
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            exported = (str(out_path), len(cases))
    if getattr(args, "json", False):
        payload = dict(summary)
        if analysis is not None:
            payload["analysis"] = analysis
        if exported is not None:
            payload["exported_path"] = exported[0]
            payload["exported_cases"] = exported[1]
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    print(render_feedback_summary(summary))
    if analysis is not None:
        print()
        print(render_feedback_analysis(analysis))
    if exported is not None:
        print(f"已导出 {exported[1]} 条真实否认负例草案 -> {exported[0]}")
    return 0


def cmd_memory_vectors(config, args) -> int:
    """给存量记忆补向量。"""
    from .memory.vectors import backfill_vectors

    result = backfill_vectors(
        config,
        model=getattr(args, "model", "") or None,
        dry_run=getattr(args, "dry_run", False),
    )
    if not result.get("ok"):
        print(f"补向量失败：{result.get('error')}")
        return 1
    if result.get("dry_run"):
        print(f"模型 {result['model']}：会补 {result['pending']} 条，已有 {result['skipped']} 条")
        for text in result.get("samples") or []:
            print(f"    {text[:40]}")
        return 0
    print(f"模型 {result['model']}：补了 {result['computed']} 条，已有 {result['skipped']} 条")
    print(f"向量总数 {result['total']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    if sys.version_info < MIN_PYTHON:
        print(
            f"需要 Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+，当前是 {sys.version_info[0]}.{sys.version_info[1]}。\n"
            f"本机可用的解释器：{FALLBACK_PYTHON}",
            file=sys.stderr,
        )
        return 2
    args = build_parser().parse_args(argv)
    config = load_config()
    if args.command == "check":
        print(json.dumps(config.summary(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "doctor":
        checks = run_doctor(config)
        print(render_doctor(checks))
        return 1 if any(c.level == "fail" for c in checks) else 0
    if args.command == "safety":
        return safety_test(config, args) if args.safety_command == "test" else safety_show(config, args)
    if args.command == "explain":
        return _cmd_explain(config, args.turn_id)
    if args.command == "import-real":
        from .eval.import_real import import_cases, write_draft

        clients = tuple(c.strip() for c in args.clients.split(",") if c.strip())
        cases = import_cases(config.log_dir, since=args.since, clients=clients, limit=args.limit)
        write_draft(cases, args.out)
        print(f"导出 {len(cases)} 个候选用例 -> {args.out}")
        for case in cases:
            flags = f"  flag: {', '.join(case['flags'])}" if case["flags"] else ""
            print(f"  {case['id']}  {case['user'][:34]!r}{flags}")
        return 0
    if args.command == "eval":
        return cmd_eval(config, args)
    if args.command == "import-external":
        from .eval import import_external

        if not args.input:
            print("需要 --input 指定数据集文件（先用 --inspect 看结构）", file=sys.stderr)
            return 2
        if args.inspect:
            print(import_external.inspect(args.input))
            return 0
        try:
            if args.dataset == "durecdial":
                cases = import_external.import_durecdial(args.input, limit=args.limit)
            else:
                mapping = import_external.load_mapping(args.map or None)
                cases = import_external.import_cases(args.input, mapping, limit=args.limit)
            sampled = import_external.sample_cases(
                cases, args.sample, positives_ratio=args.positives_ratio, seed=args.seed
            )
            import_external.write_draft(sampled, args.out, force=args.force)
        except (ValueError, KeyError, json.JSONDecodeError) as err:
            print(str(err), file=sys.stderr)
            return 2
        positives = sum(1 for c in sampled if c["facts"] and "gold_from_question" not in c["flags"])
        print(f"转换 {len(cases)} 条，抽样后 {len(sampled)} 条 -> {args.out}")
        print(f"  其中带陈述句金标准 {positives} 条；问句假金标准 "
              f"{sum(1 for c in sampled if 'gold_from_question' in c['flags'])} 条；"
              f"无金标准 {sum(1 for c in sampled if not c['facts'])} 条")
        print("  金标准是自动起草的：kind / keys / 是否算长期事实都要人工复核后才能转正。")
        return 0
    if args.command == "review-external":
        from .eval import review_external as review_mod

        try:
            payload = review_mod.load_draft(args.draft)
            if args.summary:
                print(json.dumps(review_mod.summary(payload), ensure_ascii=False, indent=2))
                return 0
            if args.decisions:
                decisions = json.loads(Path(args.decisions).read_text(encoding="utf-8"))
                review_mod.apply_decisions(payload, decisions, by=args.by)
                review_mod.save_draft(payload, args.draft)
                print(f"已应用 {len(decisions)} 条复核决定（复核者 {args.by}）")
            else:
                # 交互复核：不给看抽取器输出，避免锚定
                pending = review_mod.unreviewed(payload)
                print(f"待复核 {len(pending)} / {len(payload['cases'])} 条。")
                for case in pending:
                    print()
                    print(f"[{case['id']}] flags={case.get('flags')}")
                    print(f"  用户：{case['user']}")
                    print(f"  助手：{case['assistant'][:80]}")
                    for fact in case.get("facts") or []:
                        print(f"  候选金标准：{fact['kind']} {fact['predicate']} / {fact['object']}  keys={fact['keys']}")
                    answer = input("  [a]接受 / [c]清空 / [s]跳过 / [q]退出 > ").strip().lower()
                    if answer == "q":
                        break
                    if answer == "s":
                        continue
                    if answer == "a":
                        review_mod.apply_decision(case, {"action": "accept"}, by=args.by)
                    elif answer == "c":
                        review_mod.apply_decision(case, {"action": "clear"}, by=args.by)
                    else:
                        print("  没看懂，跳过。")
                        continue
                    review_mod.save_draft(payload, args.draft)
            if args.promote:
                result = review_mod.promote(payload, args.promote, allow_partial=args.allow_partial)
                print(f"已转正 {result['cases']} 条 -> {result['out']}（复核者：{', '.join(result['reviewers'])}）")
            else:
                print(json.dumps(review_mod.summary(payload), ensure_ascii=False, indent=2))
            return 0
        except (ValueError, KeyError, json.JSONDecodeError, OSError) as err:
            print(str(err), file=sys.stderr)
            return 2
    if args.command == "rl":
        from .rl import collect as rl_collect_mod
        from .rl import env as rl_env
        from .rl import export as rl_export_mod

        if args.rl_command == "collect":
            sessions = rl_collect_mod.build_sessions(
                longhorizon_chunk=args.chunk,
                include_eval_cases=not args.no_eval_cases,
                group_size=args.group_size,
            )
            if args.limit_sessions:
                sessions = sessions[: args.limit_sessions]
            print(
                f"会话 {len(sessions)} 个，共 {sum(len(s) for s in sessions)} 轮，"
                f"每个会话采 {args.rollouts} 条（temperature={args.temperature}）"
            )

            def progress(info):
                mark = "✓" if info["skill_ok"] else "✗"
                print(
                    f"  [{info['done']}/{info['total']}] 会话 {info['session']} 第 {info['rollout']} 条  "
                    f"奖励 {info['reward']:+.2f}  skill {mark}（{info['reason']}）",
                    flush=True,
                )

            actor = rl_collect_mod.make_actor(config, model=args.model, temperature=args.temperature)
            analyzer = rl_collect_mod.make_analyzer(config, model=args.model, temperature=args.temperature)
            result = rl_collect_mod.collect(
                config, sessions=sessions, rollouts=args.rollouts, actor=actor, analyzer=analyzer, on_progress=progress
            )
            written = rl_export_mod.export_sft(result["samples"], args.out)
            if args.trajectories:
                rl_collect_mod.write_trajectories(result["trajectories"], args.trajectories)
            stats = result["stats"]
            print()
            print(f"SFT 样本 {written} 条 -> {args.out}")
            print(
                f"轨迹 {stats['trajectories']} 条，skill 通过 {stats['skills_valid']} / 失败 {stats['skills_invalid']}"
                f"（{stats['invalid_reasons']}）"
            )
            if stats["reward_mean"] is not None:
                print(
                    f"奖励 均值 {stats['reward_mean']:+.2f}  最低 {stats['reward_min']:+.2f}  最高 {stats['reward_max']:+.2f}"
                )
            if args.trajectories:
                print(f"原始轨迹 -> {args.trajectories}")
            return 0

        if args.rl_command == "verl-dry-run":
            from .rl import verl_adapter

            sessions = [rl_env.session_from_longhorizon(limit=args.turns) for _ in range(args.envs)]
            if args.show_obs:
                from st_director.memory.extract import build_messages as _build

                sample = _build(sessions[0][0].user, sessions[0][0].assistant, include_assistant=False)
                print("=== 压平后的 observation（前 400 字）===")
                print(verl_adapter.build_obs_text(sample)[:400])
                print()
            result = verl_adapter.dry_run(sessions, lambda obs: _lazy_policy([]))
            print(f"干跑：{result['envs']} 个环境 × {result['steps']} 步")
            for step in result["trace"]:
                print(
                    f"  step {step['step']}  obs 长度 {step['obs_chars']}  "
                    f"reward {[round(r, 2) for r in step['rewards']]}  done {step['dones']}  "
                    f"valid {step['action_valid']}"
                )
            print(f"episode_rewards {[round(r, 2) for r in result['episode_rewards']]}")
            print("接口形状和 verl 对得上（reset -> observations dict / step -> rewards, dones, infos）；真训练还需要 GPU。")
            return 0

        if args.rl_command in ("redraft", "revalidate"):
            trajectories = rl_collect_mod.read_jsonl(args.trajectories)
            if args.rl_command == "redraft":
                def progress(info):
                    mark = "✓" if info["ok"] else "✗"
                    print(
                        f"  [{info['done']}/{info['total']}] skill {mark}（{info['reason']}，尝试 {info['attempts']} 次）",
                        flush=True,
                    )

                analyzer = rl_collect_mod.make_analyzer(config, model=args.model, temperature=args.temperature)
                # 原始 skill 边算边写盘：整批要十几分钟，中断不能全丢
                result = rl_collect_mod.redraft(
                    config,
                    trajectories,
                    analyzer=analyzer,
                    retries=args.retries,
                    on_progress=progress,
                    skills_path=args.skills or None,
                )
            else:
                result = rl_collect_mod.revalidate(trajectories, rl_collect_mod.read_jsonl(args.skills))
            written = rl_export_mod.export_sft(result["samples"], args.out)
            stats = result["stats"]
            print()
            print(f"SFT 样本 {written} 条 -> {args.out}")
            print(f"skill 通过 {stats['skills_valid']} / 失败 {stats['skills_invalid']}（{stats['invalid_reasons']}）")
            return 0

        if args.rl_command == "export":
            long_horizon = rl_env.session_from_longhorizon(limit=args.turns or 0)
            if args.kind == "rl":
                count = rl_export_mod.export_rl_prompts([long_horizon], args.out)
                print(f"RL prompts：{count} 条 -> {args.out}")
                print("  每行一条 prompt（和线上抽取器同一个提示词）+ extra_info（金标准 / expect_memory）")
            else:
                # 没有 analyzer 模型时，先用占位 skill 导出骨架，说明格式
                samples = [{"summary": rl_env.rollout(_lazy_policy, long_horizon)["summary"], "skill": ""}]
                count = rl_export_mod.export_sft(samples, args.out)
                print(f"SFT：{count} 条 -> {args.out}（占位 skill 会被格式校验跳过，先看 prompt 形状）")
            return 0

        turns = rl_env.session_from_longhorizon(limit=args.turns or 12)
        policy = _rl_policy(args.policy, turns)
        out = rl_env.rollout(policy, turns)
        summary = out["summary"]
        print(f"策略 {args.policy}：{summary['turns']} 轮，总奖励 {summary['total_reward']:+.2f}")
        print(f"  期末记忆 {len(summary['memory'])} 条，未落地 {len(summary['ungrounded'])} 条")
        for step in summary["steps"][:5]:
            parts = "，".join(f"{k}={v:+.2f}" for k, v in step["parts"].items() if abs(v) > 1e-9) or "全 0"
            print(f"  第 {step['index']:>2} 轮 {step['reward']:+.2f}（{parts}）")
        return 0
    if args.command == "proactive":
        from . import proactive as proactive_mod

        handlers = {
            "list": proactive_mod.cmd_list,
            "plan": proactive_mod.cmd_plan,
            "ack": proactive_mod.cmd_ack,
            "remind": proactive_mod.cmd_remind,
            "deliver": proactive_mod.cmd_deliver,
        }
        return handlers[args.proactive_command](config, args)
    if args.command == "memory":
        from .memory import consolidate as memory_consolidate

        handlers = {
            "extract": memory_runner.cmd_extract,
            "list": memory_runner.cmd_list,
            "conflicts": memory_runner.cmd_conflicts,
            "stats": memory_runner.cmd_stats,
            "vectors": cmd_memory_vectors,
            "feedback": cmd_memory_feedback,
            "consolidate": memory_consolidate.cmd_consolidate,
            "migrate-scope": cmd_memory_migrate_scope,
            "timeline": cmd_memory_timeline,
            "sleeptime": cmd_memory_sleeptime,
        }
        return handlers[args.memory_command](config, args)
    return run(config)
