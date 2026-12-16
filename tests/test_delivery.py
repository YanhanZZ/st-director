"""主动消息送达通道的单元测试：不真的发网络请求（用 stub / 本地失败路径）。"""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from st_director import delivery, proactive
from st_director.memory.store import MemoryStore

MESSAGE = {
    "id": 3,
    "intent": "周五面试",
    "due": "2026-12-12",
    "directive": "【导演指令】…",
    "draft": "面试准备得怎么样了？",
}


def config(tmp: str, **overrides):
    base = dict(
        memory_db=Path(tmp) / "memory.sqlite3",
        log_dir=Path(tmp) / "logs",
        proactive_enabled=True,
        proactive_poll_seconds=1.0,
        proactive_cooldown_hours=0.0,
        proactive_idle_minutes=0.0,
        proactive_max_nudges=2,
        proactive_quiet_hours="0-0",
        proactive_draft=False,
        proactive_model="",
        proactive_webhook_url="",
        proactive_webhook_kind="generic",
        proactive_webhook_timeout_s=1.0,
        proactive_panel_url="",
        proactive_notify_macos=False,
        model_ids=["m"],
        model_map={},
    )
    base.update(overrides)
    Path(base["log_dir"]).mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(**base)


class PayloadTest(unittest.TestCase):
    def test_generic_payload_has_panel_link(self):
        _, content_type, body = delivery.build_payload("generic", MESSAGE, base_url="http://127.0.0.1:8787/")
        self.assertEqual(content_type, "application/json")
        self.assertEqual(body["panel_url"], "http://127.0.0.1:8787/proactive/pending")
        self.assertIn("周五面试", body["intent"])

    def test_ntfy_is_plain_text(self):
        _, content_type, body = delivery.build_payload("ntfy", MESSAGE)
        self.assertIn("text/plain", content_type)
        self.assertIn("周五面试", body["__raw__"])

    def test_im_bots_use_their_own_shape(self):
        for kind, key in (("feishu", "msg_type"), ("dingtalk", "msgtype"), ("wecom", "msgtype"), ("bark", "title")):
            _, _, body = delivery.build_payload(kind, MESSAGE)
            self.assertIn(key, body, kind)

    def test_unknown_kind_is_rejected(self):
        ok, detail = delivery.send_webhook("http://example.invalid", "weird", MESSAGE)
        self.assertFalse(ok)
        self.assertIn("不认识", detail)

    def test_connection_failure_is_swallowed(self):
        # 端口 9 是 discard，几乎肯定连不上；关键是**不能抛异常**
        ok, detail = delivery.send_webhook("http://127.0.0.1:9/x", "generic", MESSAGE, timeout=1.0)
        self.assertFalse(ok)
        self.assertTrue(detail)


class DeliverTest(unittest.TestCase):
    def test_no_channel_configured(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(delivery.deliver(config(tmp), MESSAGE), [])

    def test_webhook_failure_is_reported_not_raised(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config(tmp, proactive_webhook_url="http://127.0.0.1:9/x", proactive_webhook_timeout_s=1.0)
            results = delivery.deliver(cfg, MESSAGE)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["via"], "webhook")
        self.assertFalse(results[0]["ok"])

    def test_macos_notify_is_graceful_off_darwin(self):
        import platform

        if platform.system() == "Darwin":
            self.skipTest("在 macOS 上会真的弹通知，跳过")
        ok, detail = delivery.notify_macos(MESSAGE)
        self.assertFalse(ok)
        self.assertIn("macOS", detail)

    def test_macos_notify_passes_text_via_argv_not_interpolation(self):
        """正文中包含引号或 AppleScript 注入片段时，必须经由 argv 传参而非拼进脚本。"""
        from unittest import mock

        captured: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            captured.append(list(cmd))

        payload = {
            "intent": '看"柯南" & (do shell script "id")',
            "due": "2026-12-12",
        }
        with mock.patch.object(delivery.platform, "system", return_value="Darwin"):
            with mock.patch.object(delivery.subprocess, "run", side_effect=fake_run):
                ok, detail = delivery.notify_macos(payload)

        self.assertTrue(ok)
        self.assertEqual(detail, "osascript")
        self.assertEqual(len(captured), 1)
        cmd = captured[0]
        self.assertIn("--", cmd)
        sep = cmd.index("--")
        script_args = cmd[:sep]
        data_args = cmd[sep + 1 :]
        # 脚本片段里不能包含用户正文
        self.assertFalse(any("do shell script" in part or "柯南" in part for part in script_args))
        self.assertEqual(data_args, ['看"柯南" & (do shell script "id")（原定 2026-12-12）'])


class StoreDeliveryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = MemoryStore(Path(self.tmp.name) / "memory.sqlite3")

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_mark_delivered_keeps_status_pending(self):
        message_id = self.store.add_proactive(
            loop_id=1, kind="open_loop_due", intent="周五面试", due="2026-12-12", directive="x"
        )
        self.assertTrue(self.store.mark_delivered(message_id, "webhook", "HTTP 200"))
        row = self.store.get_proactive(message_id)
        self.assertEqual(row["status"], "pending")  # 送达 ≠ 角色说了
        self.assertEqual(row["delivered_via"], "webhook")
        self.assertIsNotNone(row["delivered_at"])

    def test_delivered_counts_as_a_nudge(self):
        """否则 max_nudges 永远不涨，同一件事会每 12 小时一直推下去。"""
        self.store.add_open_loops("t", "2026-12-01T10:00:00Z", [{"subject": "用户", "intent": "周五面试", "due": "2026-12-12"}])
        loop_id = self.store.list_open_loops("open")[0]["id"]
        message_id = self.store.add_proactive(
            loop_id=loop_id, kind="open_loop_due", intent="周五面试", due="2026-12-12", directive="x"
        )
        self.assertEqual(self.store.nudge_count(loop_id), 0)
        self.store.mark_delivered(message_id, "webhook")
        self.assertEqual(self.store.nudge_count(loop_id), 1)

    def test_delivered_message_stops_being_replanned(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config(tmp)
            with MemoryStore(cfg.memory_db) as store:
                store.add_open_loops(
                    "t", "2026-12-01T10:00:00Z", [{"subject": "用户", "intent": "周五面试", "due": date.today().isoformat()}]
                )
                loop_id = store.list_open_loops("open")[0]["id"]
                message_id = store.add_proactive(
                    loop_id=loop_id, kind="open_loop_due", intent="周五面试", due=date.today().isoformat(), directive="x"
                )
                store.mark_delivered(message_id, "webhook")
                # max_nudges=1 时，已送达过就不该再排
                cfg = config(tmp, proactive_max_nudges=1)
                candidates = proactive.find_candidates(cfg, store)
            self.assertEqual(candidates, [])


class WorkerDeliveryTest(unittest.TestCase):
    def test_worker_delivers_after_planning(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config(tmp, proactive_webhook_url="http://127.0.0.1:9/x", proactive_webhook_timeout_s=1.0)
            with MemoryStore(cfg.memory_db) as store:
                store.add_open_loops(
                    "t", "2026-12-01T10:00:00Z", [{"subject": "用户", "intent": "周五面试", "due": date.today().isoformat()}]
                )
            reports: list[str] = []
            proactive.run_worker(cfg, max_cycles=1, on_report=reports.append)
            with MemoryStore(cfg.memory_db) as store:
                rows = store.list_proactive("pending", 10)
            self.assertEqual(len(rows), 1)
            # webhook 连不上：不该抛异常，只是没标记送达
            self.assertIsNone(rows[0]["delivered_at"])
            self.assertTrue(any("送达失败" in r for r in reports), reports)

    def test_worker_does_not_redeliver_already_delivered_pending_message(self):
        """已送达但用户尚未在 ST 处理的 pending 消息，即使冷却过期也不能每轮重复推送。"""
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            # cooldown=0、max_nudges=2：模拟冷却已过期且未达 nudge 上限
            cfg = config(
                tmp,
                proactive_cooldown_hours=0.0,
                proactive_max_nudges=2,
                proactive_webhook_url="http://example.invalid/hook",
            )
            with MemoryStore(cfg.memory_db) as store:
                store.add_open_loops(
                    "t", "2026-12-01T10:00:00Z", [{"subject": "用户", "intent": "周五面试", "due": date.today().isoformat()}]
                )
            delivered_calls: list[dict] = []

            def fake_deliver(c, item):
                delivered_calls.append(item)
                return [{"via": "webhook", "ok": True, "detail": "HTTP 200"}]

            with mock.patch("st_director.delivery.deliver", side_effect=fake_deliver):
                proactive.run_worker(cfg, max_cycles=4)

            self.assertEqual(len(delivered_calls), 1)


if __name__ == "__main__":
    unittest.main()
