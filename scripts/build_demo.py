"""Build the demo site: the dashboard as one page, with the saved results in demo/."""

import shutil
import sys
from pathlib import Path

from querytuner.dashboard import page, saved_runs
from querytuner.models import CATALOG

REPOSITORY = "https://github.com/junaid-io/query-tuner"
SITE = "https://junaid-io.github.io/query-tuner/"
SUMMARY = (
    "Demo of querytuner, an AI agent that finds faster versions of slow ClickHouse queries "
    "and benchmarks every fix."
)
HEAD = f"""<title>querytuner demo</title>
<meta name="description" content="{SUMMARY}">
<link rel="canonical" href="{SITE}">
<meta property="og:type" content="website">
<meta property="og:title" content="querytuner demo">
<meta property="og:description" content="{SUMMARY}">
<meta property="og:url" content="{SITE}">
<meta property="og:image" content="{SITE}social-preview.png">
<meta name="twitter:card" content="summary_large_image">"""


def build(out: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    data = {
        "title": "demo.events",
        "runs": saved_runs(root / "demo"),
        "labels": {model.id: model.label for model in CATALOG.values()},
        "demo": REPOSITORY,
    }
    if not data["runs"]:
        raise SystemExit("no results in demo/")
    out.mkdir(parents=True, exist_ok=True)
    html = page(data).replace("<title>querytuner</title>", HEAD, 1)
    (out / "index.html").write_text(html, encoding="utf-8")
    shutil.copy(root / "docs" / "social-preview.png", out)


if __name__ == "__main__":
    build(Path(sys.argv[1] if len(sys.argv) > 1 else "site"))
