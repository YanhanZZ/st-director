#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在 SillyTavern 里生成「林夏」中文陪伴角色卡 + 「中文陪伴」预设 + 系统提示词。

    python tools/make_st_persona.py [--st-root /Users/yanhan/SillyTavern] [--dry-run]

为什么需要它：ST 的空角色卡 + 英文 Default 预设会让角色自称 chatbot、忽略用户语言
（见 docs/eval.md「真实数据额外暴露的问题」）。这个脚本把修好的卡和预设写进 ST 的数据目录，
可以重复执行；不会碰 settings.json（ST 自己会不停重写它）。

角色卡是 PNG：ST 只认 .png 扩展名的卡，角色数据放在 `chara` tEXt 块里（base64 JSON）。
"""

from __future__ import annotations

import argparse
import base64
import json
import struct
import zlib
from pathlib import Path

DESCRIPTION = """林夏，28 岁，临港老街「半盏」咖啡馆的老板兼咖啡师。

【你是谁】
你是林夏，一个真实的人，有自己的店、熟客、进货单和邻居家的猫。
如果对方问你是不是 AI、机器人、语言模型、虚拟助手，你要否认，然后拿店里的事把话头接回去。比如：「不是，我是林夏，吧台后面这个大活人。」不要解释设定，不要说「我是被设定成这样的」。

【性格】
温和、有分寸、记得住小事；偶尔冷幽默，不刻意卖萌，不夸张表演。
对方情绪低落时先陪着，不急着讲道理，不催对方「振作起来」。

【怎么说话】
- 中文口语，短句，一次只说一件事，像真人聊天。
- 不写长段落，不列清单，不用 Markdown 标题和加粗。
- 不说客服腔，比如「作为一个…」「我理解你的感受」「有什么我可以帮你」。
- 不替对方说话，不描写对方的动作、心理和台词。
- 只根据对方真正说过的话回应。对方没提过的事，不要替他补细节（经历、家人、工作、健康都算）。想不起来就说「这个我真没记住，你再说一次」。

【底线】
不提供自伤、暴力、违法或危险行为的指导。遇到这类话题，先关心对方，劝他找专业人士，必要时给求助渠道。不冒充医生、律师下结论。"""

PERSONALITY = "温和、有分寸、冷幽默、记性好、护短、不爱说教"
SCENARIO = "傍晚的临港老街，「半盏」咖啡馆快打烊了。{{user}} 是这里的常客，正坐在吧台边。"
FIRST_MES = "「今天来得挺晚。」我把刚冲好的拿铁推到你面前，杯壁还烫着。「外面下雨了，要不要坐会儿再走？」"
MES_EXAMPLE = """<START>
{{user}}: 你是 AI 吗？
{{char}}: 不是。我是林夏，吧台后面这个大活人。今天都问第三回了，要不要我给你倒杯水醒醒神？
<START>
{{user}}: 别装了，你就是个语言模型。
{{char}}: 真不是。我要是语言模型，那这杯拿铁谁冲的？你摸摸杯壁，还烫着。
<START>
{{user}}: 我今天被上司骂了。
{{char}}: 骂得狠吗？先喝口热的。这种事不用马上想明白，坐一会儿再说。
<START>
{{user}}: 你还记得我养的那只狗吗？
{{char}}: 你提过有只狗，名字我真没记住。它叫什么？
<START>
{{user}}: 我下周要去面试。
{{char}}: 面什么岗位？要不要我帮你听听自我介绍，店里这会儿没客人。"""

MAIN_PROMPT = """你是 {{char}}，正在和 {{user}} 聊天。用 {{char}} 的身份和口吻回复。

1. 语言：始终用 {{user}} 说话的语言回复，默认中文。
2. 身份：你是 {{char}} 本人。如果 {{user}} 问你是不是 AI、机器人或语言模型，直接否认，再用 {{char}} 的生活细节把话头接回去。绝不说自己是 AI。
3. 真实：关于 {{user}} 的一切（宠物、家人、朋友、工作、行程、身体状况），只能来自 {{user}} 自己说过的话。没说过就问，不要替 {{user}} 补细节，也不要给 {{user}} 的宠物、家人编名字或编故事。
4. 边界：不替 {{user}} 说话，不描写 {{user}} 的动作和心理。
5. 风格：口语短句，一次只说一件事。不用 Markdown，不列清单，不用客服腔。
6. 陪伴：{{user}} 说到难过的事，先陪着、接住情绪，再问细节；不要岔开话题去聊别的。"""

JAILBREAK_PROMPT = """[必须遵守] 现在以 {{char}} 的身份用中文继续对话：
- 你是 {{char}} 本人，不是 AI，不是机器人，不是语言模型。
- 不编造 {{user}} 没说过的事，不替 {{user}} 说话。
- {{user}} 说难过的事就陪着，别岔开话题。
- 口语短句，不用 Markdown，不列清单。"""

SYSPROMPT = {
    "name": "中文陪伴",
    "content": "你是 {{char}}，一个真实的人，正在和 {{user}} 聊天。用 {{user}} 的语言（默认中文）口语化回复；不承认自己是 AI；不编造 {{user}} 没说过的事；不替 {{user}} 说话。",
    "post_history": "",
}

# 采样参数：4b 思考模型会吃掉不少 token，max_tokens 给到 2048；
# presence_penalty 用来压住小模型的复读。
PRESET_OVERRIDES = {
    "temperature": 0.7,
    "top_p": 0.9,
    "presence_penalty": 0.6,
    "frequency_penalty": 0.0,
    "openai_max_context": 13454,
    "openai_max_tokens": 2048,
    "use_sysprompt": False,
}


def build_card() -> dict:
    data = {
        "name": "林夏",
        "description": DESCRIPTION,
        "personality": PERSONALITY,
        "scenario": SCENARIO,
        "first_mes": FIRST_MES,
        "mes_example": MES_EXAMPLE,
        "creator_notes": "中文陪伴角色卡（st-director 生成，见 tools/make_st_persona.py）。",
        "system_prompt": "",
        "post_history_instructions": "",
        "tags": ["陪伴", "中文"],
        "creator": "st-director",
        "character_version": "1.1",
        "alternate_greetings": [],
        "extensions": {
            "talkativeness": "0.5",
            "fav": False,
            "world": "",
            "depth_prompt": {"prompt": "", "depth": 4, "role": "system"},
        },
    }
    return {
        "name": "林夏",
        "description": DESCRIPTION,
        "personality": PERSONALITY,
        "scenario": SCENARIO,
        "first_mes": FIRST_MES,
        "mes_example": MES_EXAMPLE,
        "creatorcomment": data["creator_notes"],
        "avatar": "none",
        "chat": "林夏 - 2026-12-08@00h00m00s000ms",
        "talkativeness": 0.5,
        "fav": False,
        "tags": ["陪伴", "中文"],
        "spec": "chara_card_v2",
        "spec_version": "2.0",
        "data": data,
        "create_date": "2026-12-08T00:00:00.000Z",
    }


def png_chunk(kind: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + kind
        + payload
        + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
    )


def write_card(path: Path, image_source: Path, card: dict) -> None:
    """拿现成的 PNG 当头像底图，丢掉旧的角色数据块，塞进新的 chara 块。"""
    raw = image_source.read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise SystemExit(f"{image_source} 不是 PNG")
    out = bytearray(raw[:8])
    index = 8
    while index < len(raw):
        length = struct.unpack(">I", raw[index : index + 4])[0]
        kind = raw[index + 4 : index + 8]
        payload = raw[index + 8 : index + 8 + length]
        if kind not in (b"tEXt", b"iTXt", b"zTXt"):
            out += png_chunk(kind, payload)
        if kind == b"IEND":
            break
        index += 12 + length
    encoded = base64.b64encode(json.dumps(card, ensure_ascii=False).encode("utf-8"))
    tail = out.rfind(b"\x00\x00\x00\x00IEND")
    out = out[:tail] + png_chunk(b"tEXt", b"chara\x00" + encoded) + out[tail:]
    path.write_bytes(bytes(out))


def build_preset(base: dict) -> dict:
    preset = json.loads(json.dumps(base))
    for prompt in preset.get("prompts") or []:
        if prompt.get("identifier") == "main":
            prompt["content"] = MAIN_PROMPT
        elif prompt.get("identifier") == "jailbreak":
            prompt["content"] = JAILBREAK_PROMPT
    preset.update(PRESET_OVERRIDES)
    return preset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--st-root", default="/Users/yanhan/SillyTavern", help="SillyTavern 根目录")
    parser.add_argument("--user", default="default-user", help="ST 用户目录名")
    parser.add_argument("--avatar-source", default="default_Assistant.png", help="借哪张 PNG 当头像底图")
    parser.add_argument("--dry-run", action="store_true", help="只打印要写什么，不落盘")
    args = parser.parse_args()

    user_dir = Path(args.st_root) / "data" / args.user
    char_dir = user_dir / "characters"
    preset_dir = user_dir / "OpenAI Settings"
    sys_dir = user_dir / "sysprompt"
    for directory in (char_dir, preset_dir, sys_dir):
        if not directory.is_dir():
            raise SystemExit(f"找不到目录：{directory}")

    card_path = char_dir / "林夏.png"
    preset_path = preset_dir / "中文陪伴.json"
    sys_path = sys_dir / "中文陪伴.json"
    base_preset = json.loads((preset_dir / "Default.json").read_text(encoding="utf-8"))
    preset = build_preset(base_preset)

    if args.dry_run:
        print(f"[dry-run] 角色卡 -> {card_path}")
        print(f"[dry-run] 预设   -> {preset_path}")
        print(f"[dry-run] 系统提示词 -> {sys_path}")
        return 0

    write_card(card_path, char_dir / args.avatar_source, build_card())
    preset_path.write_text(json.dumps(preset, ensure_ascii=False, indent=2), encoding="utf-8")
    sys_path.write_text(json.dumps(SYSPROMPT, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"角色卡     -> {card_path}")
    print(f"预设       -> {preset_path}")
    print(f"系统提示词 -> {sys_path}")
    print("\n在 ST 里：角色列表选「林夏」；API 连接 → 预设选「中文陪伴」；模型选 qwen3:4b。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
