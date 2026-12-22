"""Independently replay the pinned upstream builder without remote-code execution."""

import ast, hashlib, json, urllib.request
from evaluation.live_dates import REPO, REVISION, path, SHARDS, included, DATA
from types import SimpleNamespace
from pathlib import Path

src = DATA / "code_generation_lite.py"
if not src.exists():
    urllib.request.urlretrieve(
        f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/code_generation_lite.py",
        src,
    )
digest = hashlib.sha256(src.read_bytes()).hexdigest()
if digest != "973e37989fed0f069c8246776e918d0d96600d64a3730cd6242dd76bccf2f7bb":
    raise ValueError("Dataset script has changed")
tree = ast.parse(src.read_text())
allowed = next(
    ast.literal_eval(n.value)
    for n in tree.body
    if isinstance(n, ast.Assign) and n.targets[0].id == "ALLOWED_FILES"
)
config = SimpleNamespace(version_tag="release_v6")
assert allowed[config.version_tag] == list(SHARDS)
expected = json.loads(Path("logs/live-dates.json").read_text())
selected = []
total = 0
for name in allowed[config.version_tag]:
    with path(name).open() as f:
        for line in f:
            r = json.loads(line)
            total += 1
            if r["contest_date"][:10] >= "2025-01-01":
                selected.append((r["question_id"], r["difficulty"], r["contest_date"]))
assert total == expected["loaded"]
assert selected == [
    (r["id"], r["difficulty"], r["contest_date"]) for r in expected["selected"]
]
print(
    "Upstream configuration and independent ISO calendar comparison agree",
    config.version_tag,
    total,
    len(selected),
    digest,
)
