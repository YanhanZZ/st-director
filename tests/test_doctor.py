"""doctor 单元测试：网络相关的检查用 monkeypatch 替换掉，不联网。"""

from __future__ import annotations

import socket
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from st_director import doctor


def fake_config(**overrides):
    base = dict(
        root=Path("."),
        host="127.0.0.1",
        port=8799,
        upstream_base_url="http://127.0.0.1:11434/v1",
        upstream_api_key="",
        upstream_model="",
        model_map={},
        model_ids=["qwen3:1.7b"],
        log_enabled=True,
        log_dir=Path("logs"),
        memory_db=Path("data/memory.sqlite3"),
        memory_auto=True,
        memory_poll_seconds=20.0,
        memory_max_attempts=3,
        safety_mode="fixed",
        safety_age_group="unknown",
        safety_content_level="standard",
        safety_redact=True,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def models_response(*ids):
    import json

    return 200, json.dumps({"data": [{"id": i} for i in ids]}).encode()


def chat_response(content="", reasoning="", prompt_tokens=100):
    import json

    return {
        "choices": [{"message": {"content": content, "reasoning": reasoning}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": prompt_tokens},
    }, 200, ""


class OfflineChecksTest(unittest.TestCase):
    def test_python_ok(self):
        self.assertEqual(doctor.check_python().level, "ok")

    def test_env_file_missing_warns(self):
        with tempfile.TemporaryDirectory() as tmp:
            check = doctor.check_env_file(fake_config(root=Path(tmp)))
        self.assertEqual(check.level, "warn")

    def test_env_file_present_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / ".env").write_text("X=1", encoding="utf-8")
            check = doctor.check_env_file(fake_config(root=Path(tmp)))
        self.assertEqual(check.level, "ok")

    def test_free_port_is_info(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.assertEqual(doctor.check_port(fake_config(port=port)).level, "info")

    def test_occupied_by_our_proxy(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen(1)
            port = sock.getsockname()[1]
            with patch.object(doctor, "_http_get", return_value=(200, b"{}")):
                check = doctor.check_port(fake_config(port=port))
        self.assertEqual(check.level, "info")
        self.assertIn("已在运行", check.detail)

    def test_occupied_by_something_else_warns(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen(1)
            port = sock.getsockname()[1]
            with patch.object(doctor, "_http_get", side_effect=OSError("refused")):
                check = doctor.check_port(fake_config(port=port))
        self.assertEqual(check.level, "warn")

    def test_paths_writable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            check = doctor.check_paths(fake_config(log_dir=root / "logs", memory_db=root / "data" / "m.sqlite3"))
        self.assertEqual(check.level, "ok")

    def test_paths_unwritable_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "blocker"
            blocker.write_text("x", encoding="utf-8")
            check = doctor.check_paths(fake_config(log_dir=blocker / "logs", memory_db=blocker / "m.sqlite3"))
        self.assertEqual(check.level, "fail")

    def test_memory_auto_off_warns(self):
        self.assertEqual(doctor.check_memory(fake_config(memory_auto=False)).level, "warn")

    def test_logging_disabled_warns(self):
        self.assertEqual(doctor.check_memory(fake_config(log_enabled=False)).level, "warn")

    def test_memory_auto_on_ok(self):
        self.assertEqual(doctor.check_memory(fake_config()).level, "ok")

    def test_safety_default_ok(self):
        self.assertEqual(doctor.check_safety(fake_config()).level, "ok")

    def test_safety_off_warns(self):
        check = doctor.check_safety(fake_config(safety_mode="off"))
        self.assertEqual(check.level, "warn")
        self.assertIn("危机检测已关闭", check.detail)

    def test_safety_adult_without_age_warns(self):
        check = doctor.check_safety(fake_config(safety_content_level="adult"))
        self.assertEqual(check.level, "warn")
        self.assertIn("adult", check.detail)

    def test_safety_minor_forces_strict_note(self):
        check = doctor.check_safety(fake_config(safety_age_group="minor", safety_content_level="adult"))
        self.assertEqual(check.level, "warn")
        self.assertIn("strict", check.detail)


class UpstreamChecksTest(unittest.TestCase):
    def test_upstream_ok(self):
        with patch.object(doctor, "_http_get", return_value=models_response("qwen3:1.7b")):
            check = doctor.check_upstream(fake_config())
        self.assertEqual(check.level, "ok")
        self.assertIn("1 个模型", check.detail)

    def test_upstream_401_fails(self):
        with patch.object(doctor, "_http_get", return_value=(401, b"unauthorized")):
            check = doctor.check_upstream(fake_config())
        self.assertEqual(check.level, "fail")

    def test_upstream_unreachable_fails(self):
        with patch.object(doctor, "_http_get", side_effect=OSError("refused")):
            check = doctor.check_upstream(fake_config())
        self.assertEqual(check.level, "fail")
        self.assertIn("连不上", check.detail)

    def test_model_present(self):
        with patch.object(doctor, "_http_get", return_value=models_response("qwen3:1.7b")):
            self.assertEqual(doctor.check_model(fake_config()).level, "ok")

    def test_model_absent_fails(self):
        with patch.object(doctor, "_http_get", return_value=models_response("llama3:8b")):
            check = doctor.check_model(fake_config())
        self.assertEqual(check.level, "fail")
        self.assertIn("llama3:8b", check.detail)

    def test_model_mapping_applied(self):
        config = fake_config(model_ids=["st-director"], model_map={"st-director": "qwen3:1.7b"})
        with patch.object(doctor, "_http_get", return_value=models_response("qwen3:1.7b")):
            check = doctor.check_model(config)
        self.assertEqual(check.level, "ok")
        self.assertIn("st-director -> qwen3:1.7b", check.detail)

    def test_context_truncated_warns(self):
        with patch.object(doctor, "_chat", return_value=chat_response(prompt_tokens=2050)):
            check = doctor.check_context(fake_config())
        self.assertEqual(check.level, "warn")
        self.assertIn("2050", check.detail)
        self.assertIn("OLLAMA_CONTEXT_LENGTH", check.detail)

    def test_context_large_ok(self):
        with patch.object(doctor, "_chat", return_value=chat_response(prompt_tokens=12000)):
            self.assertEqual(doctor.check_context(fake_config()).level, "ok")

    def test_context_retries_without_reasoning_effort(self):
        calls = []

        def fake_chat(config, body, timeout=90.0):
            calls.append("reasoning_effort" in body)
            if len(calls) == 1:
                return None, 400, "unknown field reasoning_effort"
            return chat_response(prompt_tokens=12000)

        with patch.object(doctor, "_chat", side_effect=fake_chat):
            check = doctor.check_context(fake_config())
        self.assertEqual(check.level, "ok")
        self.assertEqual(calls, [True, False])

    def test_context_probe_failure_warns(self):
        with patch.object(doctor, "_chat", return_value=(None, 500, "boom")):
            self.assertEqual(doctor.check_context(fake_config()).level, "warn")

    def test_thinking_model_warns(self):
        with patch.object(doctor, "_chat", return_value=chat_response(content="", reasoning="思考" * 20)):
            check = doctor.check_thinking(fake_config())
        self.assertEqual(check.level, "warn")
        self.assertIn("Reasoning Effort", check.detail)

    def test_non_thinking_model_ok(self):
        with patch.object(doctor, "_chat", return_value=chat_response(content="我是一个助手")):
            self.assertEqual(doctor.check_thinking(fake_config()).level, "ok")


class RunDoctorTest(unittest.TestCase):
    def test_one_check_crashing_does_not_stop_others(self):
        def boom(config):
            raise RuntimeError("kaboom")

        boom.__name__ = "boom"
        with patch.object(doctor, "ALL_CHECKS", (boom, doctor.check_python)):
            checks = doctor.run_doctor(fake_config())
        self.assertEqual(len(checks), 2)
        self.assertEqual(checks[0].level, "fail")
        self.assertIn("kaboom", checks[0].detail)
        self.assertEqual(checks[1].level, "ok")

    def test_render_counts(self):
        checks = [
            doctor.Check("A", "ok", "fine"),
            doctor.Check("B", "warn", "hmm"),
            doctor.Check("C", "fail", "bad"),
        ]
        text = doctor.render(checks)
        self.assertIn("1 项失败，1 项警告", text)
        self.assertIn("[FAIL]", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
