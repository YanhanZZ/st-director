"""命令行入口。"""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .config import load_config
from .memory import runner as memory_runner
from .server import run

MIN_PYTHON = (3, 11)
FALLBACK_PYTHON = "/Users/yanhan/anaconda3/bin/python"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="st-director",
        description="SillyTavern 的 OpenAI 兼容接入层：转发 + 全量轨迹日志",
    )
    parser.add_argument("--version", action="version", version=f"st-director {__version__}")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("serve", help="启动代理（默认）")
    commands.add_parser("check", help="打印解析后的配置并退出，不启动服务")

    memory = commands.add_parser("memory", help="旁路记忆抽取（Phase 1：只写库，不注入上下文）")
    memory_commands = memory.add_subparsers(dest="memory_command", required=True)

    extract = memory_commands.add_parser("extract", help="从轨迹日志抽事实，写进记忆库")
    extract.add_argument("--dry-run", action="store_true", help="只打印会抽到什么，不写库")
    extract.add_argument("--limit", type=int, default=0, help="最多处理多少轮（0 = 不限）")
    extract.add_argument("--since", default="", help="只处理这个时间之后的记录，如 2026-12-07T08:00:00Z")
    extract.add_argument("--include-preflight", action="store_true", help="也处理预检脚本留下的记录")
    extract.add_argument("--retry-failed", action="store_true", help="重试之前失败的轮次")
    extract.add_argument("-v", "--verbose", action="store_true", help="打印每轮抽到的内容")

    listing = memory_commands.add_parser("list", help="列出记忆库里的事实")
    listing.add_argument("--kind", default="", help="按 kind 过滤，如 user_fact")
    listing.add_argument("--limit", type=int, default=50)

    conflicts = memory_commands.add_parser("conflicts", help="列出待裁决的冲突")
    conflicts.add_argument("--limit", type=int, default=50)

    memory_commands.add_parser("stats", help="记忆库统计")
    return parser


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
    if args.command == "memory":
        handlers = {
            "extract": memory_runner.cmd_extract,
            "list": memory_runner.cmd_list,
            "conflicts": memory_runner.cmd_conflicts,
            "stats": memory_runner.cmd_stats,
        }
        return handlers[args.memory_command](config, args)
    return run(config)
