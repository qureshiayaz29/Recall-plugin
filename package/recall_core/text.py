"""Text helpers shared by the plugin. No Sublime imports."""

import html
import os

TITLE_MAX = 60


def note_title(name, file_name, text):
    """Title for a tab: its name, else its file name, else its first non-empty line."""
    if name:
        return name
    if file_name:
        return os.path.basename(file_name)
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line[:TITLE_MAX] + ("…" if len(line) > TITLE_MAX else "")
    return "untitled"


def paragraph_bounds(lines, row):
    """(first, last) row of the paragraph containing `row`, split on blank lines.

    Returns None when `row` itself is blank.
    """
    if row < 0 or row >= len(lines) or not lines[row].strip():
        return None
    first = row
    while first > 0 and lines[first - 1].strip():
        first -= 1
    last = row
    while last < len(lines) - 1 and lines[last + 1].strip():
        last += 1
    return first, last


def format_bytes(n):
    n = float(n or 0)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return "{:.0f} {}".format(n, unit) if unit in ("B", "KB") else "{:.1f} {}".format(n, unit)
        n /= 1024.0
    return "{:.1f} GB".format(n)


def model_status_text(model):
    """Short status-bar text for the model download, or '' when there is nothing to say."""
    if not model:
        return ""
    state = model.get("state")
    pct = model.get("percent", 0)
    if state == "downloading":
        rate = model.get("bytes_per_sec") or 0
        if rate:
            return "Recall: model {}% ({}/s)".format(pct, format_bytes(rate))
        return "Recall: model {}%".format(pct)
    if state == "verifying":
        return "Recall: verifying model"
    if state == "paused":
        why = " (low battery)" if model.get("paused_reason") == "battery" else ""
        return "Recall: model paused at {}%{}".format(pct, why)
    if state == "failed":
        return "Recall: model download failed"
    return ""


def related_popup_html(hits):
    """Popup body for Related results. Each link's href is its index."""
    if not hits:
        return "<body id='recall-related'><p><i>No related notes found.</i></p></body>"
    rows = []
    for i, h in enumerate(hits):
        rows.append(
            "<div class='hit'><a href='{i}'>{title}</a> <span class='line'>line {line}</span>"
            "<div class='preview'>{preview}</div></div>".format(
                i=i,
                title=html.escape(h.get("title") or "untitled"),
                line=int(h.get("line", 0)) + 1,
                preview=html.escape(h.get("preview") or ""),
            )
        )
    style = (
        "<style>body{margin:6px} .hit{margin-bottom:8px} "
        ".line{color:color(var(--foreground) alpha(0.5))} "
        ".preview{color:color(var(--foreground) alpha(0.8))}</style>"
    )
    return "<body id='recall-related'>{}<b>Related</b><br><br>{}</body>".format(style, "".join(rows))


def sources_text(sources):
    """The block appended under an answer. One line per source: `[n] title, line N`."""
    if not sources:
        return ""
    lines = ["", "", "Sources (double-click or press Enter to open)"]
    for s in sources:
        mark = "" if s.get("cited") else "  (not cited)"
        lines.append("[{}] {}, line {}{}".format(s["n"], s.get("title") or "untitled", int(s.get("line", 0)) + 1, mark))
    return "\n".join(lines) + "\n"


def source_number(line_text):
    """The n of a `[n] …` sources line, or None."""
    line_text = line_text.strip()
    if not line_text.startswith("["):
        return None
    end = line_text.find("]")
    if end <= 1:
        return None
    try:
        return int(line_text[1:end])
    except ValueError:
        return None
