"""诊断层单元测试：纯函数，不联网。"""

from __future__ import annotations

import unittest

from st_director.diagnose import classify_upstream_error, explain_record


class ClassifyTest(unittest.TestCase):
    def test_connection_failure(self):
        self.assertIn("连不上上游", classify_upstream_error(None))

    def test_401_points_at_key(self):
        self.assertIn("UPSTREAM_API_KEY", classify_upstream_error(401, "Unauthorized"))

    def test_404_model_not_found(self):
        message = classify_upstream_error(404, '{"error":{"message":"model not found"}}')
        self.assertIn("ollama pull", message)

    def test_404_bad_url(self):
        self.assertIn("/v1", classify_upstream_error(404, "not found"))

    def test_400_multimodal(self):
        message = classify_upstream_error(400, "Multimodal data provided, but model does not support")
        self.assertIn("图片", message)

    def test_400_stream_options(self):
        self.assertIn("stream_options", classify_upstream_error(400, "unknown field stream_options"))

    def test_400_max_tokens(self):
        self.assertIn("max_completion_tokens", classify_upstream_error(400, "max_tokens is not supported"))

    def test_400_tools(self):
        self.assertIn("function calling", classify_upstream_error(400, "tools are not supported"))

    def test_429_rate_limit(self):
        self.assertIn("限流", classify_upstream_error(429, ""))

    def test_500_upstream_fault(self):
        self.assertIn("上游自己出错了", classify_upstream_error(503, ""))

    def test_unknown_status_falls_back(self):
        self.assertIn("418", classify_upstream_error(418, "teapot"))


def make_record(**changes):
    record = {
        "turn_id": "abc123",
        "ts_start": "2026-12-07T08:00:00.000Z",
        "duration_ms": 10,
        "request": {"model": "m", "upstream_model": "m", "stream": True, "messages": []},
        "upstream": {"base_url": "x", "status": 200},
        "response": {"content": "你好", "reasoning_content": None, "finish_reason": "stop"},
        "client": {"source": None},
        "signals": None,
        "error": None,
    }
    record.update(changes)
    return record


class ExplainTest(unittest.TestCase):
    def test_healthy_record_has_no_notes(self):
        self.assertEqual(explain_record(make_record()), [])

    def test_thinking_ate_the_budget(self):
        record = make_record(
            response={"content": "", "reasoning_content": "思考" * 30, "finish_reason": "length"}
        )
        notes = explain_record(record)
        self.assertTrue(any("正文是空的" in n for n in notes))
        self.assertTrue(any("Reasoning Effort" in n for n in notes))

    def test_truncated_by_max_tokens(self):
        record = make_record(
            response={"content": "话说一半", "reasoning_content": None, "finish_reason": "length"}
        )
        self.assertTrue(any("截断" in n for n in explain_record(record)))

    def test_context_truncation(self):
        record = make_record(
            request={
                "model": "m",
                "upstream_model": "m",
                "stream": False,
                "messages": [{"role": "system", "content": "字" * 40_000}],
            },
            response={"content": "x", "finish_reason": "stop", "usage": {"prompt_tokens": 2050}},
        )
        self.assertTrue(any("上下文被截断" in n for n in explain_record(record)))

    def test_upstream_error_is_explained(self):
        record = make_record(
            upstream={"base_url": "x", "status": 401},
            error={"stage": "upstream_response", "body": "invalid api key"},
        )
        self.assertTrue(any("UPSTREAM_API_KEY" in n for n in explain_record(record)))

    def test_preflight_record_is_flagged(self):
        record = make_record(client={"source": "preflight"})
        self.assertTrue(any("预检脚本" in n for n in explain_record(record)))

    def test_safety_signal_is_explained(self):
        record = make_record(signals={"safety": {"category": "self_harm", "action": "fixed_response"}})
        self.assertTrue(any("安全边界" in n for n in explain_record(record)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
