"""End-to-end: start the real helper binary, drive it over its socket with the plugin's client.

Uses RECALL_HELPER if set, else helper/target/debug/recall-helper. Set
RECALL_EMBEDDER to a bge-small GGUF to test real semantic search.
"""

import os
import shutil
import tempfile
import time

import pytest

from package.recall_core.client import Client, HelperError, HelperProcess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BINARY = os.environ.get("RECALL_HELPER") or os.path.join(ROOT, "helper", "target", "debug", "recall-helper")
EMBEDDER = os.environ.get("RECALL_EMBEDDER")

pytestmark = pytest.mark.skipif(not os.path.isfile(BINARY), reason="helper binary not built")


@pytest.fixture
def helper():
    # Short path: Unix socket paths are limited to ~104 bytes on macOS.
    home = tempfile.mkdtemp(prefix="rc")
    proc = HelperProcess(BINARY, home, EMBEDDER)
    proc.ensure_running()
    yield proc
    proc.stop()
    time.sleep(0.3)
    shutil.rmtree(home, ignore_errors=True)


def req(c, payload):
    # Generous timeout: the first call may load the embedder and compile Metal shaders.
    return c.request(payload, timeout=120)


def upsert(c, nid, text, path=None, title=None):
    return req(c, {"cmd": "upsert_note", "id": nid, "title": title or nid, "path": path, "text": text})


def wait_embedded(c, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if req(c, {"cmd": "status"})["pending"] == 0:
            return
        time.sleep(0.1)
    raise AssertionError("embedding did not finish")


def test_status_and_second_instance_refused(helper):
    st = req(helper.client, {"cmd": "status"})
    assert st["notes"] == 0 and st["model"]["state"] == "not_started"
    # A second ensure_running must reuse the same helper.
    assert HelperProcess(BINARY, helper.home).ensure_running()


def test_upsert_search_related_delete(helper):
    c = helper.client
    s = upsert(c, "u-1", "Groceries\n\nmilk eggs bread")["stats"]
    assert s == {"added": 2, "removed": 0, "kept": 0}
    upsert(c, "/notes/orders.md", "Order service\n\nWe resubmit failed orders up to 3 times.\n\nTicket INC-4521 tracks it.",
           path="/notes/orders.md", title="orders.md")
    hits = req(c, {"cmd": "search", "query": "INC-4521", "flush": True})["hits"]
    assert hits[0]["note_id"] == "/notes/orders.md"
    assert hits[0]["line"] == 4
    assert "INC-4521" in hits[0]["preview"]

    hits = req(c, {"cmd": "search", "query": "failed orders", "flush": True})["hits"]
    assert hits[0]["note_id"] == "/notes/orders.md"

    wait_embedded(c)
    rel = req(c, {"cmd": "related", "text": "resubmit failed orders", "note_id": "/notes/orders.md"})["hits"]
    assert all(h["note_id"] != "/notes/orders.md" for h in rel)

    assert req(c, {"cmd": "delete_note", "id": "u-1"})["removed"] == 2
    assert req(c, {"cmd": "search", "query": "milk", "flush": True})["hits"] == []


def test_editing_keeps_unchanged_chunks(helper):
    c = helper.client
    upsert(c, "u-2", "alpha\n\nbeta\n\ngamma")
    wait_embedded(c)
    s = upsert(c, "u-2", "alpha\n\nbeta changed\n\ngamma")["stats"]
    assert s == {"added": 1, "removed": 1, "kept": 2}


def test_unsaved_tab_saved_to_file_is_renamed(helper):
    c = helper.client
    upsert(c, "uuid-9", "draft about kafka consumers")
    wait_embedded(c)
    assert req(c, {"cmd": "rename_note", "old_id": "uuid-9", "new_id": "/x/kafka.md",
                      "title": "kafka.md", "path": "/x/kafka.md"})["renamed"]
    assert req(c, {"cmd": "status"})["pending"] == 0
    hits = req(c, {"cmd": "search", "query": "kafka"})["hits"]
    assert [h["note_id"] for h in hits] == ["/x/kafka.md"]


def test_prune_removes_only_closed_unsaved_tabs(helper):
    c = helper.client
    upsert(c, "keep-me", "one")
    upsert(c, "closed", "two")
    upsert(c, "/saved.md", "three", path="/saved.md")
    assert req(c, {"cmd": "prune", "keep": ["keep-me"]})["removed"] == 1
    assert req(c, {"cmd": "status"})["notes"] == 2


def test_ask_without_model_reports_not_ready(helper):
    events = []
    helper.client.stream({"cmd": "ask", "question": "what?"}, events.append)
    assert events[-1]["event"] == "error"
    assert events[-1]["code"] in ("model_not_ready", "unsupported")


def test_bad_request_is_an_error_not_a_crash(helper):
    with pytest.raises(HelperError):
        req(helper.client, {"cmd": "nope"})
    assert helper.client.ping()


def test_shutdown_removes_socket(helper):
    helper.stop()
    deadline = time.time() + 5
    while time.time() < deadline and os.path.exists(helper.client.socket_path):
        time.sleep(0.1)
    assert not os.path.exists(helper.client.socket_path)
    assert not Client(helper.home).ping()


def test_large_note(helper):
    text = "\n\n".join("paragraph {} about topic {}".format(i, i % 7) for i in range(3000))
    t = time.time()
    upsert(helper.client, "big", text)
    assert time.time() - t < 10
    hits = req(helper.client, {"cmd": "search", "query": "paragraph 2999", "flush": False})["hits"]
    assert any(h["note_id"] == "big" for h in hits)
