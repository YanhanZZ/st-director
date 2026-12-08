"""冲突裁决的 HTTP 接口。

自己起一个代理（复用冒烟测试那套假上游的做法），但用**自己的记忆库**——
裁决接口要测的是「HTTP 打进去 → 库里状态对不对」，所以库得由测试自己准备。
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from st_director.memory.store import MemoryStore  # noqa: E402

STATE: dict = {}


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start(script_args: list[str], env: dict) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, *script_args],
        cwd=str(ROOT),
        env={**os.environ, **env},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def wait_ok(url: str, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while True:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        if time.time() > deadline:
            raise RuntimeError(f"等待 {url} 超时")
        time.sleep(0.1)


def setUpModule() -> None:
    mock_port = free_port()
    proxy_port = free_port()
    tmp = tempfile.mkdtemp(prefix="st-director-adj-")
    db = Path(tmp) / "memory.sqlite3"

    # 先把冲突造好：两条同属性异取值的事实
    store = MemoryStore(db)
    store.add_facts(
        "t1",
        "2026-12-01T00:00:00.000Z",
        [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "插画师"}],
    )
    store.add_facts(
        "t2",
        "2026-12-02T00:00:00.000Z",
        [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "程序员"}],
    )
    store.close()

    STATE.update(
        mock_port=mock_port,
        proxy_port=proxy_port,
        db=db,
        tmp=Path(tmp),
        base=f"http://127.0.0.1:{proxy_port}",
    )
    STATE["mock"] = start(
        [str(ROOT / "tests" / "mock_upstream.py")],
        {"PORT": str(mock_port), "REQUIRE_KEY": "mock-key"},
    )
    STATE["proxy"] = start(
        ["-m", "st_director"],
        {
            "HOST": "127.0.0.1",
            "PORT": str(proxy_port),
            "UPSTREAM_BASE_URL": f"http://127.0.0.1:{mock_port}/v1",
            "UPSTREAM_API_KEY": "mock-key",
            "MODEL_IDS": "st-director",
            "MODEL_MAP": "st-director=mock-model-1",
            "UPSTREAM_MODEL": "",
            "LOG_ENABLED": "false",
            "MEMORY_INJECT": "false",
            "MEMORY_AUTO": "false",
            "MEMORY_DB": str(db),
            "DIRECTOR_ENABLED": "false",
            "PROXY_API_KEY": "",
        },
    )
    wait_ok(f"http://127.0.0.1:{mock_port}/health")
    wait_ok(f"{STATE['base']}/health")


def tearDownModule() -> None:
    for name in ("proxy", "mock"):
        proc = STATE.get(name)
        if proc is None:
            continue
        proc.terminate()
        try:
            proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()


def call(path: str, payload=None, method: str = "POST"):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(STATE["base"] + path, data=data, method=method)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=20) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as err:
        with err:
            return err.code, err.read()


def reset_db() -> int:
    """把库重置成「只有一条冲突」的已知状态。

    用例之间共享模块级的库，所以每个用例前都要清干净：上一个用例可能已经
    裁决过、撤回了事实，留下的状态会让这个用例的断言失真。
    """
    store = MemoryStore(STATE["db"])
    for table in ("conflicts", "facts", "episodes", "open_loops"):
        store.conn.execute(f"DELETE FROM {table}")
    store.conn.commit()
    store.add_facts(
        "t1",
        "2026-12-01T00:00:00.000Z",
        [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "插画师"}],
    )
    store.add_facts(
        "t2",
        "2026-12-02T00:00:00.000Z",
        [{"kind": "user_fact", "subject": "用户", "predicate": "职业", "object": "程序员"}],
    )
    conflicts = store.list_conflicts(unresolved_only=True)
    conflict_id = conflicts[0]["id"] if conflicts else 0
    store.close()
    return conflict_id


def active_objects() -> set[str]:
    store = MemoryStore(STATE["db"])
    objects = {f["object"] for f in store.list_facts(limit=100, include_retracted=False)}
    store.close()
    return objects


class AdjudicateApiTest(unittest.TestCase):
    def test_list_conflicts_exposes_both_sides(self):
        reset_db()
        status, raw = call("/memory/conflicts", method="GET")
        self.assertEqual(status, 200)
        conflicts = json.loads(raw)["conflicts"]
        self.assertTrue(conflicts)
        row = conflicts[0]
        for key in ("a_id", "a_statement", "a_ts", "a_newer", "b_id", "b_statement", "b_ts"):
            self.assertIn(key, row)

    def test_resolve_trust_b_retracts_a(self):
        conflict_id = reset_db()
        status, raw = call(f"/memory/conflicts/{conflict_id}/resolve", {"decision": "trust_b"})
        self.assertEqual(status, 200, msg=f"id={conflict_id} body={raw[:300]!r}")
        body = json.loads(raw)
        self.assertTrue(body["ok"])
        self.assertEqual(body["decision"], "trust_b")
        self.assertEqual(active_objects(), {"程序员"})

    def test_resolve_keep_both_keeps_both(self):
        conflict_id = reset_db()
        status, raw = call(f"/memory/conflicts/{conflict_id}/resolve", {"decision": "keep_both"})
        self.assertEqual(status, 200)
        self.assertEqual(active_objects(), {"插画师", "程序员"})

    def test_resolve_drop_both_removes_both(self):
        conflict_id = reset_db()
        status, _ = call(f"/memory/conflicts/{conflict_id}/resolve", {"decision": "drop_both"})
        self.assertEqual(status, 200)
        self.assertEqual(active_objects(), set())

    def test_resolved_conflict_leaves_pending_list(self):
        conflict_id = reset_db()
        call(f"/memory/conflicts/{conflict_id}/resolve", {"decision": "trust_b"})
        status, raw = call("/memory/conflicts", method="GET")
        self.assertEqual(status, 200)
        pending = [c for c in json.loads(raw)["conflicts"] if c["id"] == conflict_id]
        self.assertEqual(pending, [])

    def test_unknown_decision_is_400(self):
        conflict_id = reset_db()
        status, raw = call(f"/memory/conflicts/{conflict_id}/resolve", {"decision": "whatever"})
        self.assertEqual(status, 400)
        self.assertIn("未知的裁决动作", json.loads(raw)["error"]["message"])

    def test_missing_conflict_is_400(self):
        status, raw = call("/memory/conflicts/9999/resolve", {"decision": "trust_a"})
        self.assertEqual(status, 400)
        self.assertIn("不存在", json.loads(raw)["error"]["message"])

    def test_non_numeric_id_is_400(self):
        status, raw = call("/memory/conflicts/abc/resolve", {"decision": "trust_a"})
        self.assertEqual(status, 400)
        self.assertIn("必须是数字", json.loads(raw)["error"]["message"])

    def test_reopen_puts_it_back(self):
        conflict_id = reset_db()
        call(f"/memory/conflicts/{conflict_id}/resolve", {"decision": "trust_b"})
        status, raw = call(f"/memory/conflicts/{conflict_id}/reopen", method="POST")
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(raw)["ok"])
        status, raw = call("/memory/conflicts", method="GET")
        pending = [c for c in json.loads(raw)["conflicts"] if c["id"] == conflict_id]
        self.assertEqual(len(pending), 1)

    def test_reopen_restores_both_facts(self):
        """撤销要把两边的事实都恢复，否则没法重新裁决。"""
        conflict_id = reset_db()
        call(f"/memory/conflicts/{conflict_id}/resolve", {"decision": "trust_b"})
        self.assertEqual(active_objects(), {"程序员"})
        call(f"/memory/conflicts/{conflict_id}/reopen", method="POST")
        self.assertEqual(active_objects(), {"插画师", "程序员"})


if __name__ == "__main__":
    unittest.main()
