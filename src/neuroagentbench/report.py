"""Results as one HTML page that works offline."""

import json
from base64 import b64encode
from importlib.resources import files

from .tasks import TASKS


def render(runs: list[dict], note: str = "") -> str:
    if not runs:
        raise ValueError("no results to report")
    static = files(__package__) / "static"
    used = {case["task"] for run in runs for case in run["cases"]}
    fields = ("id", "title", "question", "unit", "tolerance", "trap", "remedy", "source", "hard")
    data = {
        "tasks": [{f: getattr(t, f) for f in fields} for t in TASKS if t.id in used],
        "runs": runs,
        "note": note,
    }
    page = (static / "report.html").read_text(encoding="utf-8")
    page = page.replace("__FONT__", b64encode((static / "InstrumentSans.woff2").read_bytes()).decode())
    return page.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c"))
