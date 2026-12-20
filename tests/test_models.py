"""Tests with the real models. Run on macOS CI after the models are fetched.

RECALL_HELPER    release helper built with llama.cpp
RECALL_EMBEDDER  bge-small-en-v1.5-q8_0.gguf
RECALL_ANSWERER  Qwen3.5-2B-Q4_K_M.gguf (optional; enables the Ask tests)
"""

import os
import shutil
import tempfile
import time

import pytest

from package.recall_core.client import HelperProcess

BINARY = os.environ.get("RECALL_HELPER", "")
EMBEDDER = os.environ.get("RECALL_EMBEDDER", "")
ANSWERER = os.environ.get("RECALL_ANSWERER", "")

pytestmark = pytest.mark.skipif(
    not (os.path.isfile(BINARY) and os.path.isfile(EMBEDDER)), reason="real models not available"
)

NOTES = {
    "/notes/orders.md": "Order service notes\n\nWe resubmit failed orders automatically, at most three times, "
    "with exponential backoff between attempts.\n\nTicket INC-4521 tracks the duplicate-order bug.",
    "/notes/garden.md": "Garden\n\nWater the tomatoes every morning. The basil needs more sun.",
    "u-standup": "Standup 12 Dec\n\nPriya is migrating the positions screen to Compose. "
    "Release is planned for Friday.",
    "/notes/kafka.md": "Kafka\n\nConsumers in the same group split the partitions between them. "
    "Lag grows when consumers are slower than producers.",
}


@pytest.fixture(scope="module")
def helper():
    home = tempfile.mkdtemp(prefix="rm")
    if ANSWERER and os.path.isfile(ANSWERER):
        os.makedirs(os.path.join(home, "models"))
        os.symlink(ANSWERER, os.path.join(home, "models", "answerer.gguf"))
    proc = HelperProcess(BINARY, home, EMBEDDER)
    proc.ensure_running(wait=30)
    c = proc.client
    for nid, text in NOTES.items():
        c.request({"cmd": "upsert_note", "id": nid, "title": os.path.basename(nid), "path": nid if nid.startswith("/") else None, "text": text})
    deadline = time.time() + 120
    while c.request({"cmd": "status"})["pending"] and time.time() < deadline:
        time.sleep(0.2)
    yield proc
    proc.stop()
    time.sleep(0.5)
    shutil.rmtree(home, ignore_errors=True)


def search(helper, q):
    return helper.client.request({"cmd": "search", "query": q, "flush": True})["hits"]


def test_status_reports_semantic(helper):
    st = helper.client.request({"cmd": "status"})
    assert st["semantic"] is True
    assert st["pending"] == 0


def test_search_by_meaning(helper):
    # No shared words with "resubmit failed orders".
    hits = search(helper, "order retries")
    assert hits and hits[0]["note_id"] == "/notes/orders.md", hits


def test_search_exact_identifier(helper):
    hits = search(helper, "INC-4521")
    assert hits[0]["note_id"] == "/notes/orders.md"
    assert "INC-4521" in hits[0]["preview"]


def test_search_unsaved_tab(helper):
    hits = search(helper, "who is working on the Compose migration")
    assert hits[0]["note_id"] == "u-standup"


def test_search_speed(helper):
    t = time.time()
    for _ in range(10):
        search(helper, "consumer lag")
    per = (time.time() - t) / 10
    print("search: {:.1f} ms".format(per * 1000))
    assert per < 0.5


def test_related(helper):
    hits = helper.client.request(
        {"cmd": "related", "text": "partition rebalancing between consumers", "note_id": "/notes/orders.md"}
    )["hits"]
    assert hits[0]["note_id"] == "/notes/kafka.md"


def _ask(helper, q):
    events = []
    helper.client.stream({"cmd": "ask", "question": q}, events.append, timeout=600)
    text = "".join(e.get("text", "") for e in events if e["event"] == "token")
    done = [e for e in events if e["event"] == "done"]
    errors = [e for e in events if e["event"] == "error"]
    assert not errors, errors
    return text, done[0]


@pytest.mark.skipif(not (ANSWERER and os.path.isfile(ANSWERER)), reason="answerer not available")
def test_ask_answers_with_citation(helper):
    text, done = _ask(helper, "How many times do we retry failed orders?")
    print("ANSWER:", text)
    assert not done["not_found"]
    assert "three" in text.lower() or "3" in text
    assert "<think>" not in text
    cited = [s for s in done["sources"] if s["cited"]]
    assert any(s["note_id"] == "/notes/orders.md" for s in cited), done["sources"]


@pytest.mark.skipif(not (ANSWERER and os.path.isfile(ANSWERER)), reason="answerer not available")
def test_ask_not_found(helper):
    text, done = _ask(helper, "What is the capital of Peru?")
    print("ANSWER:", text)
    assert done["not_found"] or "not found" in text.lower()
