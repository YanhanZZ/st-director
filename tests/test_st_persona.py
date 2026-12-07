"""tools/make_st_persona.py 的单元测试：不碰真实 ST 目录，用临时 PNG。"""

from __future__ import annotations

import base64
import importlib.util
import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools" / "make_st_persona.py"
spec = importlib.util.spec_from_file_location("make_st_persona", TOOL)
persona = importlib.util.module_from_spec(spec)
spec.loader.exec_module(persona)


def tiny_png() -> bytes:
    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00\xff\xff\xff")
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def read_chara(path: Path) -> dict:
    raw = path.read_bytes()
    index = 8
    while index < len(raw):
        length = struct.unpack(">I", raw[index : index + 4])[0]
        kind = raw[index + 4 : index + 8]
        payload = raw[index + 8 : index + 8 + length]
        if kind == b"tEXt":
            key, _, value = payload.partition(b"\x00")
            if key == b"chara":
                return json.loads(base64.b64decode(value))
        index += 12 + length
    raise AssertionError("PNG 里没有 chara 块")


class CardTest(unittest.TestCase):
    def test_card_is_v2_with_required_fields(self):
        card = persona.build_card()
        self.assertEqual(card["spec"], "chara_card_v2")
        self.assertEqual(card["name"], "林夏")
        for field in ("description", "personality", "scenario", "first_mes", "mes_example"):
            self.assertTrue(card["data"][field], f"{field} 不能是空的——空卡就是人设崩的根因")
        self.assertEqual(card["data"]["name"], card["name"])

    def test_card_denies_being_ai(self):
        text = persona.build_card()["description"]
        self.assertIn("不是 AI", text)
        self.assertIn("不要替他补细节", text)

    def test_write_card_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "src.png"
            source.write_bytes(tiny_png())
            target = Path(tmp) / "林夏.png"
            persona.write_card(target, source, persona.build_card())
            self.assertEqual(read_chara(target)["name"], "林夏")

    def test_write_card_replaces_old_chara_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "src.png"
            stale = dict(persona.build_card(), name="Assistant", description="")
            # 造一张带旧 chara 块的 PNG
            base = tiny_png()
            payload = base64.b64encode(json.dumps(stale, ensure_ascii=False).encode())
            index = base.rfind(b"\x00\x00\x00\x00IEND")
            source.write_bytes(
                base[:index] + persona.png_chunk(b"tEXt", b"chara\x00" + payload) + base[index:]
            )
            target = Path(tmp) / "out.png"
            persona.write_card(target, source, persona.build_card())
            card = read_chara(target)
            self.assertEqual(card["name"], "林夏")
            self.assertTrue(card["description"])


class PresetTest(unittest.TestCase):
    BASE = {
        "temperature": 1,
        "use_sysprompt": "False",
        "prompts": [
            {"identifier": "main", "role": "system", "content": "Write {{char}}'s next reply."},
            {"identifier": "jailbreak", "role": "system", "content": ""},
            {"identifier": "chatHistory", "role": None, "content": None},
        ],
        "prompt_order": [{"character_id": 100000, "order": [{"identifier": "main", "enabled": True}]}],
    }

    def test_prompts_are_chinese_and_state_identity(self):
        preset = persona.build_preset(self.BASE)
        contents = {p["identifier"]: p["content"] for p in preset["prompts"]}
        self.assertIn("默认中文", contents["main"])
        self.assertIn("绝不说自己是 AI", contents["main"])
        self.assertIn("不是 AI", contents["jailbreak"])
        # 没被覆盖的块原样保留
        self.assertIsNone(contents["chatHistory"])

    def test_sampling_overrides(self):
        preset = persona.build_preset(self.BASE)
        self.assertEqual(preset["temperature"], 0.7)
        self.assertEqual(preset["presence_penalty"], 0.6)
        self.assertEqual(preset["openai_max_tokens"], 2048)
        self.assertIs(preset["use_sysprompt"], False)

    def test_base_is_not_mutated(self):
        base = json.loads(json.dumps(self.BASE))
        persona.build_preset(self.BASE)
        self.assertEqual(self.BASE, base)


if __name__ == "__main__":
    unittest.main()
