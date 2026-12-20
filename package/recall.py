"""Recall: search and ask questions across every open tab, offline.

Sublime stays the editor. This plugin sends tab text to recall-helper (a Rust
background process) which indexes, searches and answers.
"""

import os
import queue
import threading
import uuid

import sublime
import sublime_plugin

from .recall_core.client import HelperError, HelperProcess, default_home
from .recall_core import text as rtext

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
SETTINGS_FILE = "Recall.sublime-settings"
STATUS_KEY = "recall"
ANSWER_VIEW_NAME = "Recall Answer"

_helper = None  # type: HelperProcess
_worker = None
_state = {
    "status_text": "",
    "last_query": "",
    "last_question": "",
    "loaded": False,
    "initial_sync": None,  # (done, total) while the first sync runs
}
# view_id -> change counter, for debouncing on_modified
_change_tokens = {}
# view_ids modified since their last successful sync
_dirty = set()
_lock = threading.Lock()


# ---------------------------------------------------------------- settings


def settings():
    return sublime.load_settings(SETTINGS_FILE)


def setting(key, default=None):
    return settings().get(key, default)


def helper_home():
    return os.path.expanduser(setting("home") or default_home())


# ---------------------------------------------------------------- lifecycle


def plugin_loaded():
    global _helper, _worker
    binary = os.path.join(PACKAGE_DIR, "bin", "recall-helper")
    embedder = os.path.join(PACKAGE_DIR, "bin", "models", "bge-small-en-v1.5-q8_0.gguf")
    _helper = HelperProcess(binary, helper_home(), embedder)
    _worker = SyncWorker()
    _worker.start()
    _state["loaded"] = True
    # Give Sublime a moment to restore the session before reading tabs.
    sublime.set_timeout_async(_startup, 1500)


def plugin_unloaded():
    _state["loaded"] = False
    if _worker:
        _worker.stop()
    if _helper:
        threading.Thread(target=_helper.stop, daemon=True).start()
    for window in sublime.windows():
        for view in window.views():
            view.erase_status(STATUS_KEY)


def _startup():
    if not _ensure_helper(show_errors=True):
        return
    _schedule_ping()
    _sync_all_tabs(prune=True)
    _maybe_offer_model_download()
    _schedule_status_poll()


def _ensure_helper(show_errors=False):
    try:
        _helper.ensure_running()
        return True
    except HelperError as e:
        print("Recall:", e)
        if show_errors:
            sublime.set_timeout(lambda: sublime.status_message("Recall: {}".format(e)), 0)
        return False


def _schedule_ping():
    if not _state["loaded"]:
        return

    def tick():
        if not _state["loaded"]:
            return
        if not _helper.client.ping():
            # The helper died or was killed: start it again and resend all tabs.
            if _ensure_helper():
                _sync_all_tabs(prune=False)
        sublime.set_timeout_async(tick, 20000)

    sublime.set_timeout_async(tick, 20000)


def _schedule_status_poll():
    """Refresh the status bar while indexing or downloading."""

    def tick():
        if not _state["loaded"]:
            return
        delay = 10000
        try:
            st = _helper.client.request({"cmd": "status"}, timeout=3)
            parts = []
            init = _state["initial_sync"]
            if init and init[0] < init[1]:
                parts.append("Recall: indexing {}/{}".format(init[0], init[1]))
            elif st.get("pending", 0) > 0:
                parts.append("Recall: indexing ({} left)".format(st["pending"]))
            model_text = rtext.model_status_text(st.get("model"))
            if model_text:
                parts.append(model_text)
            _set_status("  ".join(parts))
            busy = parts or (st.get("model") or {}).get("state") in ("downloading", "verifying")
            delay = 1000 if busy else 10000
        except (HelperError, ValueError):
            pass
        sublime.set_timeout_async(tick, delay)

    sublime.set_timeout_async(tick, 500)


def _set_status(msg):
    if msg == _state["status_text"]:
        return
    _state["status_text"] = msg

    def apply():
        for window in sublime.windows():
            view = window.active_view()
            if view:
                if msg:
                    view.set_status(STATUS_KEY, msg)
                else:
                    view.erase_status(STATUS_KEY)

    sublime.set_timeout(apply, 0)


# ---------------------------------------------------------------- notes


def is_trackable(view):
    if view is None or not view.is_valid():
        return False
    s = view.settings()
    if s.get("is_widget") or s.get("recall_answer"):
        return False
    try:
        if view.element() is not None:  # panels, input boxes, etc.
            return False
    except AttributeError:
        pass
    return view.window() is not None


def note_id(view, create=True):
    """File path for saved tabs, a UUID kept in the tab's settings for unsaved ones."""
    fn = view.file_name()
    if fn:
        return fn
    rid = view.settings().get("recall_id")
    if not rid and create:
        rid = str(uuid.uuid4())
        view.settings().set("recall_id", rid)
    return rid


def note_payload(view):
    """Read a tab on the main thread. Returns None when the tab should not be indexed."""
    if not is_trackable(view):
        return None
    limit = setting("max_note_bytes", 1000000)
    if view.size() > limit:
        return None
    text = view.substr(sublime.Region(0, view.size()))
    if len(text.encode("utf-8")) > limit:
        return None
    return {
        "cmd": "upsert_note",
        "id": note_id(view),
        "title": rtext.note_title(view.name(), view.file_name(), text),
        "path": view.file_name(),
        "text": text,
    }


def _on_main(fn):
    """Run fn on the main thread and wait for its result (call from a worker thread only)."""
    result = {}
    done = threading.Event()

    def run():
        try:
            result["value"] = fn()
        except Exception as e:  # noqa: BLE001 - surface any Sublime API error to the caller
            result["error"] = e
        finally:
            done.set()

    sublime.set_timeout(run, 0)
    done.wait(10)
    if "error" in result:
        raise result["error"]
    return result.get("value")


class SyncWorker(threading.Thread):
    """Sends note updates to the helper in order, off the main thread."""

    def __init__(self):
        super(SyncWorker, self).__init__(name="recall-sync", daemon=True)
        self.q = queue.Queue()
        self._stopped = threading.Event()

    def stop(self):
        self._stopped.set()
        self.q.put(None)

    def submit(self, payload, view_id=None, synced_id=None):
        self.q.put((payload, view_id, synced_id))

    def run(self):
        while not self._stopped.is_set():
            item = self.q.get()
            if item is None:
                break
            payload, view_id, synced_id = item
            try:
                _helper.client.request(payload, timeout=30)
                if view_id is not None:
                    with _lock:
                        _dirty.discard(view_id)
                if synced_id is not None:
                    sublime.set_timeout(lambda v=view_id, s=synced_id: _mark_synced(v, s), 0)
            except (HelperError, ValueError) as e:
                print("Recall: sync failed:", e)


def _mark_synced(view_id, synced_id):
    view = sublime.View(view_id)
    if view.is_valid():
        view.settings().set("recall_synced_id", synced_id)


def queue_sync(view):
    """Read the tab now (main thread) and queue it for the helper."""
    payload = note_payload(view)
    if payload is None:
        return
    old = view.settings().get("recall_synced_id")
    if old and old != payload["id"]:
        # The tab was saved to a file or renamed: move its Note, keeping Vectors.
        _worker.submit(
            {"cmd": "rename_note", "old_id": old, "new_id": payload["id"], "title": payload["title"], "path": payload["path"]}
        )
        if view.file_name():
            view.settings().erase("recall_id")
    _worker.submit(payload, view.id(), payload["id"])


def flush_dirty():
    """From a worker thread: sync every tab changed since its last sync, and wait."""
    with _lock:
        ids = list(_dirty)
    if not ids:
        return

    def read():
        out = []
        for vid in ids:
            view = sublime.View(vid)
            p = note_payload(view)
            if p:
                out.append((vid, p))
        return out

    for vid, payload in _on_main(read) or []:
        try:
            _helper.client.request(payload, timeout=30)
            with _lock:
                _dirty.discard(vid)
        except (HelperError, ValueError) as e:
            print("Recall: flush failed:", e)


def _sync_all_tabs(prune):
    def read_all():
        payloads = []
        for window in sublime.windows():
            for view in window.views():
                p = note_payload(view)
                if p:
                    payloads.append((view.id(), p))
        return payloads

    payloads = _on_main(read_all) or []
    total = len(payloads)
    _state["initial_sync"] = (0, total)
    for i, (vid, p) in enumerate(payloads):
        try:
            _helper.client.request(p, timeout=60)
            sublime.set_timeout(lambda v=vid, s=p["id"]: _mark_synced(v, s), 0)
        except (HelperError, ValueError) as e:
            print("Recall: initial sync failed:", e)
        _state["initial_sync"] = (i + 1, total)
    if prune:
        try:
            _helper.client.request({"cmd": "prune", "keep": [p["id"] for _, p in payloads]}, timeout=30)
        except (HelperError, ValueError) as e:
            print("Recall: prune failed:", e)
    _state["initial_sync"] = None


class RecallEventListener(sublime_plugin.EventListener):
    def on_new(self, view):
        if _state["loaded"] and is_trackable(view):
            note_id(view)

    def on_load(self, view):
        if _state["loaded"]:
            queue_sync(view)

    def on_modified_async(self, view):
        if not _state["loaded"] or not is_trackable(view):
            return
        vid = view.id()
        with _lock:
            _dirty.add(vid)
            token = _change_tokens.get(vid, 0) + 1
            _change_tokens[vid] = token
        delay = int(setting("sync_delay_ms", 2000))

        def fire():
            with _lock:
                if _change_tokens.get(vid) != token:
                    return
            v = sublime.View(vid)
            if v.is_valid():
                sublime.set_timeout(lambda: queue_sync(v), 0)

        sublime.set_timeout_async(fire, delay)

    def on_post_save(self, view):
        if _state["loaded"]:
            queue_sync(view)

    def on_pre_close(self, view):
        if not _state["loaded"] or not is_trackable(view):
            return
        if view.file_name():
            return  # saved files stay searchable after closing
        rid = view.settings().get("recall_id")
        if rid:
            # Delayed so a quitting Sublime (whose tabs come back via hot exit) never deletes them.
            sublime.set_timeout_async(lambda: _worker.submit({"cmd": "delete_note", "id": rid}), 3000)

    def on_close(self, view):
        with _lock:
            _dirty.discard(view.id())
            _change_tokens.pop(view.id(), None)

    def on_activated(self, view):
        if _state["status_text"]:
            view.set_status(STATUS_KEY, _state["status_text"])

    def on_text_command(self, view, command_name, args):
        if not view.settings().get("recall_answer"):
            return None
        if command_name == "drag_select" and args and args.get("by") == "words":
            sublime.set_timeout(lambda: view.run_command("recall_open_source"), 10)
        return None


# ---------------------------------------------------------------- navigation


def find_view(nid):
    for window in sublime.windows():
        for view in window.views():
            if view.file_name() == nid or view.settings().get("recall_id") == nid:
                return view
    return None


def goto_hit(window, hit):
    line = int(hit.get("line", 0))
    view = find_view(hit.get("note_id"))
    if view is not None:
        target_window = view.window() or window
        target_window.focus_view(view)
        pt = view.text_point(line, 0)
        view.sel().clear()
        view.sel().add(sublime.Region(pt))
        view.show_at_center(pt)
        return
    path = hit.get("path")
    if path and os.path.exists(path):
        window.open_file("{}:{}:1".format(path, line + 1), sublime.ENCODED_POSITION)
    else:
        sublime.status_message("Recall: that tab is closed")


def _error(msg):
    sublime.set_timeout(lambda: sublime.status_message("Recall: {}".format(msg)), 0)


# ---------------------------------------------------------------- commands


class RecallSearchCommand(sublime_plugin.WindowCommand):
    def run(self, query=None):
        if query:
            self._search(query)
            return
        self.window.show_input_panel("Recall search:", _state["last_query"], self._search, None, None)

    def _search(self, query):
        query = query.strip()
        if not query:
            return
        _state["last_query"] = query
        window = self.window

        def work():
            if not _ensure_helper(show_errors=True):
                return
            try:
                flush_dirty()
                res = _helper.client.request({"cmd": "search", "query": query, "k": 10, "flush": True}, timeout=30)
            except (HelperError, ValueError) as e:
                _error(e)
                return
            hits = res.get("hits", [])
            sublime.set_timeout(lambda: self._show(window, query, hits), 0)

        sublime.set_timeout_async(work, 0)

    def _show(self, window, query, hits):
        if not hits:
            sublime.status_message("Recall: nothing found for '{}'".format(query))
            return
        items = [
            sublime.QuickPanelItem(
                h.get("title") or "untitled",
                details=_escape(h.get("preview") or ""),
                annotation="line {}".format(int(h.get("line", 0)) + 1),
            )
            for h in hits
        ]

        def on_select(i):
            if i >= 0:
                goto_hit(window, hits[i])

        window.show_quick_panel(items, on_select)


def _escape(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class RecallRelatedCommand(sublime_plugin.TextCommand):
    def run(self, edit):
        view = self.view
        sel = view.sel()
        if not sel:
            return
        row = view.rowcol(sel[0].begin())[0]
        if not sel[0].empty():
            text = view.substr(sel[0])
        else:
            lines = view.substr(sublime.Region(0, view.size())).split("\n")
            bounds = rtext.paragraph_bounds(lines, row)
            if bounds is None:
                sublime.status_message("Recall: put the cursor on a paragraph")
                return
            text = "\n".join(lines[bounds[0] : bounds[1] + 1])
        nid = note_id(view)
        window = view.window()

        def work():
            if not _ensure_helper(show_errors=True):
                return
            try:
                flush_dirty()
                res = _helper.client.request({"cmd": "related", "text": text, "note_id": nid, "k": 5}, timeout=30)
            except (HelperError, ValueError) as e:
                _error(e)
                return
            hits = res.get("hits", [])
            sublime.set_timeout(lambda: self._show(view, window, hits), 0)

        sublime.set_timeout_async(work, 0)

    def _show(self, view, window, hits):
        def on_navigate(href):
            view.hide_popup()
            try:
                goto_hit(window, hits[int(href)])
            except (ValueError, IndexError):
                pass

        view.show_popup(
            rtext.related_popup_html(hits),
            flags=sublime.HIDE_ON_MOUSE_MOVE_AWAY,
            location=view.sel()[0].begin(),
            max_width=640,
            max_height=480,
            on_navigate=on_navigate,
        )


class RecallAskCommand(sublime_plugin.WindowCommand):
    def run(self, question=None):
        window = self.window

        def check():
            if not _ensure_helper(show_errors=True):
                return
            try:
                st = _helper.client.request({"cmd": "status"}, timeout=5)
            except (HelperError, ValueError) as e:
                _error(e)
                return
            if not st.get("ask_supported", True):
                _error("this build has no Ask Mode")
                return
            model = st.get("model") or {}
            if model.get("state") != "ready":
                sublime.set_timeout(lambda: _model_not_ready(model), 0)
                return
            if question:
                sublime.set_timeout(lambda: self._ask(window, question), 0)
            else:
                sublime.set_timeout(
                    lambda: window.show_input_panel(
                        "Ask your tabs:", _state["last_question"], lambda q: self._ask(window, q), None, None
                    ),
                    0,
                )

        sublime.set_timeout_async(check, 0)

    def _ask(self, window, question):
        question = question.strip()
        if not question:
            return
        _state["last_question"] = question
        view = _answer_view(window)
        view.run_command("recall_set_text", {"text": "Q: {}\n\n".format(question)})
        view.settings().set("recall_sources", [])
        window.focus_view(view)
        stop = {"stop": False}

        def append(t):
            sublime.set_timeout(lambda: view.run_command("recall_append", {"text": t}) if view.is_valid() else None, 0)

        def on_event(ev):
            if not view.is_valid():
                return False
            kind = ev.get("event")
            if kind == "searching":
                sublime.set_timeout(lambda: sublime.status_message("Recall: searching your tabs…"), 0)
            elif kind == "loading":
                sublime.set_timeout(lambda: sublime.status_message("Recall: loading model…"), 0)
            elif kind == "token":
                append(ev.get("text", ""))
            elif kind == "done":
                sources = ev.get("sources", [])
                sublime.set_timeout(lambda: view.settings().set("recall_sources", sources), 0)
                append(rtext.sources_text(sources))
            elif kind == "error":
                append("\n[error] {}\n".format(ev.get("message")))
            return not stop["stop"]

        def work():
            try:
                flush_dirty()
                _helper.client.stream({"cmd": "ask", "question": question}, on_event, timeout=600)
            except (HelperError, ValueError) as e:
                append("\n[error] {}\n".format(e))

        sublime.set_timeout_async(work, 0)


def _answer_view(window):
    for view in window.views():
        if view.settings().get("recall_answer"):
            return view
    view = window.new_file()
    view.set_name(ANSWER_VIEW_NAME)
    view.set_scratch(True)
    view.settings().set("recall_answer", True)
    view.settings().set("word_wrap", True)
    view.settings().set("line_numbers", False)
    view.settings().set("gutter", False)
    view.assign_syntax("Packages/Markdown/Markdown.sublime-syntax")
    view.set_read_only(True)
    return view


def _model_not_ready(model):
    state = model.get("state")
    if state in ("not_started", "failed", None):
        msg = "Ask Mode needs the AI model (about 1.3 GB, downloaded once).\n\nDownload it now?"
        if model.get("error"):
            msg = "The last model download failed:\n{}\n\nTry again?".format(model["error"])
        if sublime.ok_cancel_dialog(msg, "Download"):
            sublime.active_window().run_command("recall_download_model")
    elif state == "paused":
        if sublime.ok_cancel_dialog(
            "The model download is paused at {}%.\n\nResume it?".format(model.get("percent", 0)), "Resume"
        ):
            sublime.active_window().run_command("recall_download_model")
    else:
        sublime.status_message("Recall: model not ready: {}%".format(model.get("percent", 0)))


class RecallSetTextCommand(sublime_plugin.TextCommand):
    def run(self, edit, text=""):
        self.view.set_read_only(False)
        self.view.replace(edit, sublime.Region(0, self.view.size()), text)
        self.view.set_read_only(True)


class RecallAppendCommand(sublime_plugin.TextCommand):
    def run(self, edit, text=""):
        if not text:
            return
        self.view.set_read_only(False)
        self.view.insert(edit, self.view.size(), text)
        self.view.set_read_only(True)
        self.view.show(self.view.size())


class RecallOpenSourceCommand(sublime_plugin.TextCommand):
    """Open the source under the cursor in the Answer View."""

    def run(self, edit):
        view = self.view
        if not view.sel():
            return
        line = view.substr(view.line(view.sel()[0].begin()))
        n = rtext.source_number(line)
        if n is None:
            return
        for s in view.settings().get("recall_sources") or []:
            if s.get("n") == n:
                goto_hit(view.window(), s)
                return

    def is_enabled(self):
        return bool(self.view.settings().get("recall_answer"))


class RecallDownloadModelCommand(sublime_plugin.WindowCommand):
    def run(self):
        def work():
            if not _ensure_helper(show_errors=True):
                return
            try:
                _helper.client.request({"cmd": "start_model_download"}, timeout=5)
                _error("downloading the AI model in the background")
            except (HelperError, ValueError) as e:
                _error(e)

        sublime.set_timeout_async(work, 0)


class RecallPauseDownloadCommand(sublime_plugin.WindowCommand):
    def run(self):
        def work():
            try:
                _helper.client.request({"cmd": "pause_model_download"}, timeout=5)
                _error("model download paused")
            except (HelperError, ValueError) as e:
                _error(e)

        sublime.set_timeout_async(work, 0)


class RecallDeleteModelCommand(sublime_plugin.WindowCommand):
    def run(self):
        if not sublime.ok_cancel_dialog("Delete the downloaded AI model? Ask Mode will need it again.", "Delete"):
            return

        def work():
            try:
                _helper.client.request({"cmd": "delete_model"}, timeout=15)
                _error("model deleted")
            except (HelperError, ValueError) as e:
                _error(e)

        sublime.set_timeout_async(work, 0)


class RecallStatusCommand(sublime_plugin.WindowCommand):
    def run(self):
        def work():
            if not _ensure_helper(show_errors=True):
                return
            try:
                st = _helper.client.request({"cmd": "status"}, timeout=5)
            except (HelperError, ValueError) as e:
                _error(e)
                return
            m = st.get("model") or {}
            lines = [
                "Recall {}".format(st.get("version", "")),
                "",
                "Notes indexed: {}".format(st.get("notes")),
                "Chunks: {} ({} waiting to embed)".format(st.get("chunks"), st.get("pending")),
                "Search: {}".format("meaning + keywords" if st.get("semantic") else "keywords only (embedder missing)"),
                "Embedder loaded: {}".format("yes" if st.get("embedder_loaded") else "no"),
                "Ask Mode model: {} ({}%){}".format(
                    m.get("state"), m.get("percent", 0), " – " + m["error"] if m.get("error") else ""
                ),
                "Answerer loaded: {}".format("yes" if st.get("answerer_loaded") else "no"),
                "",
                "Data folder: {}".format(helper_home()),
            ]
            sublime.set_timeout(lambda: sublime.message_dialog("\n".join(lines)), 0)

        sublime.set_timeout_async(work, 0)


class RecallReindexCommand(sublime_plugin.WindowCommand):
    def run(self):
        def work():
            if _ensure_helper(show_errors=True):
                _sync_all_tabs(prune=True)
                _error("re-indexed all open tabs")

        sublime.set_timeout_async(work, 0)


class RecallOpenLogCommand(sublime_plugin.WindowCommand):
    def run(self):
        path = os.path.join(helper_home(), "helper.log")
        if os.path.exists(path):
            self.window.open_file(path)
        else:
            sublime.status_message("Recall: no log yet")


# ---------------------------------------------------------------- first run


def _maybe_offer_model_download():
    if setting("model_prompt_shown", False) or not setting("offer_model_download", True):
        return
    try:
        st = _helper.client.request({"cmd": "model_status"}, timeout=5)
    except (HelperError, ValueError):
        return
    if (st.get("model") or {}).get("state") != "not_started":
        return

    def ask():
        s = settings()
        s.set("model_prompt_shown", True)
        sublime.save_settings(SETTINGS_FILE)
        if sublime.ok_cancel_dialog(
            "Recall can answer questions from your tabs with a local AI model.\n\n"
            "Download the model now (about 1.3 GB, once)? It downloads in the background "
            "and everything stays on this Mac.\n\nSearch works without it.",
            "Download",
        ):
            sublime.active_window().run_command("recall_download_model")

    sublime.set_timeout(ask, 2000)
