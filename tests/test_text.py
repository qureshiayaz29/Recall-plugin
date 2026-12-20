from package.recall_core import text as t


def test_title_prefers_name_then_file_then_first_line():
    assert t.note_title("Named", "/a/b.md", "x") == "Named"
    assert t.note_title("", "/a/b.md", "x") == "b.md"
    assert t.note_title("", None, "\n\n  hello world \nmore") == "hello world"
    assert t.note_title("", None, "   \n") == "untitled"
    assert t.note_title("", None, "x" * 100).endswith("…")


def test_paragraph_bounds():
    lines = ["a", "b", "", "c", "d", "e", "", ""]
    assert t.paragraph_bounds(lines, 0) == (0, 1)
    assert t.paragraph_bounds(lines, 4) == (3, 5)
    assert t.paragraph_bounds(lines, 2) is None
    assert t.paragraph_bounds(lines, 99) is None


def test_model_status_text():
    assert t.model_status_text({"state": "ready"}) == ""
    assert t.model_status_text({"state": "downloading", "percent": 42}) == "Recall: model 42%"
    assert "MB/s" in t.model_status_text({"state": "downloading", "percent": 1, "bytes_per_sec": 5 * 1024 * 1024})
    assert "low battery" in t.model_status_text({"state": "paused", "percent": 3, "paused_reason": "battery"})


def test_sources_round_trip():
    block = t.sources_text([{"n": 1, "title": "a.md", "line": 4, "cited": True}, {"n": 2, "title": "b", "line": 0}])
    lines = [l for l in block.splitlines() if l.startswith("[")]
    assert lines[0] == "[1] a.md, line 5"
    assert t.source_number(lines[0]) == 1
    assert t.source_number(lines[1]) == 2
    assert t.source_number("Sources") is None
    assert t.source_number("[x] nope") is None


def test_related_popup_escapes():
    html = t.related_popup_html([{"title": "<b>", "line": 0, "preview": "a & b"}])
    assert "&lt;b&gt;" in html and "a &amp; b" in html and "href='0'" in html
    assert "No related" in t.related_popup_html([])
