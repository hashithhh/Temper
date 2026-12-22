"""Pinned equivalent of the upstream JSONL builder, including all six release files."""

from pathlib import Path
from datetime import date, datetime
from collections import Counter
import hashlib, json, re

DATA = Path("../data")
REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
REPO = "livecodebench/code_generation_lite"
CUTOFF = date(2025, 1, 1)
SHARDS = json.loads(Path("logs/lcb-shards.json").read_text())


def included(s):
    return datetime.fromisoformat(s).date() >= CUTOFF


def path(name):
    return DATA / ("l.jsonl" if name == "test6.jsonl" else name)


def load_release(version_tag="release_v6"):
    if version_tag != "release_v6" or list(SHARDS) != ["test.jsonl"] + [
        f"test{i}.jsonl" for i in range(2, 7)
    ]:
        raise ValueError("Require full release_v6")
    for name, h in SHARDS.items():
        with path(name).open("rb") as f:
            digest = hashlib.sha256()
            for line in f:
                digest.update(line)
                yield name, json.loads(line)
            if digest.hexdigest() != h:
                raise ValueError("Checksum " + name)


def prepare(dest):
    dest.mkdir(exist_ok=True, parents=True)
    total = Counter()
    kept = Counter()
    selected = []
    seen = set()
    tmp = dest / "selected.tmp"
    with tmp.open("w") as w:
        for name, r in load_release(version_tag="release_v6"):
            total[name] += 1
            key = r["platform"], r["question_id"]
            if key in seen:
                raise ValueError(key)
            seen.add(key)
            if not included(r["contest_date"]):
                continue
            kept[name] += 1
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", r["question_id"]):
                raise ValueError(key)
            selected.append(
                dict(
                    id=r["question_id"],
                    platform=r["platform"],
                    difficulty=r["difficulty"],
                    contest_date=r["contest_date"],
                    shard=name,
                )
            )
            print(json.dumps(r), file=w)
    by = Counter(r["difficulty"] for r in selected)
    report = dict(
        dataset=REPO,
        revision=REVISION,
        version_tag="release_v6",
        inclusive_cutoff=str(CUTOFF),
        release_source="https://qwenlm.github.io/blog/qwen2.5-coder-family/",
        loaded=sum(total.values()),
        retained=len(selected),
        difficulty=by,
        platform=Counter(r["platform"] for r in selected),
        shards={k: dict(total=v, retained=kept[k]) for k, v in total.items()},
    )
    print(json.dumps(report, sort_keys=True), flush=True)
    if (
        len(seen) != 1055
        or len(selected) != 182
        or len({r["id"] for r in selected}) != len(selected)
    ):
        raise ValueError("Check pinned dataset cardinality")
    tmp.replace(dest / "selected.jsonl")
    (dest / "manifest.json").write_text(
        json.dumps(dict(**report, selected=selected), indent=2)
    )
    return report


def audit(dest):
    from prepare import eligible, gram

    rows, _ = eligible()
    train = [(r["task_id"], r["name"], gram(r["text"])) for r in rows]
    matches = []
    with (dest / "selected.jsonl").open() as f:
        for task in map(json.loads, f):
            g = gram(task["question_content"])
            fn = json.loads(task["metadata"]).get("func_name")
            for i, n, h in train:
                if n == fn or len(g & h) / max(1, len(g | h)) >= 0.5:
                    matches.append((i, task["question_id"]))
    report = dict(
        training=len(train),
        evaluation=len(json.loads((dest / "manifest.json").read_text())["selected"]),
        threshold=0.5,
        function_or_trigram_matches=matches,
    )
    (dest / "overlap.json").write_text(json.dumps(report, indent=2))
    if matches:
        raise ValueError(matches)


if __name__ == "__main__":
    import filecmp, sys, shutil, tempfile

    dest = DATA / "v6"
    if sys.argv[1:] == ["--check"]:
        # Rebuild away from the shared cache, including the full selected rows.
        with tempfile.TemporaryDirectory() as tmp:
            rebuilt = Path(tmp)
            prepare(rebuilt)
            audit(rebuilt)
            for name in ("manifest.json", "overlap.json", "selected.jsonl"):
                if not filecmp.cmp(rebuilt / name, dest / name, shallow=False):
                    raise ValueError(f"Stale cached selection: {name}")
        sys.exit(0)
    prepare(dest)
    audit(dest)
    if len(sys.argv) > 1:
        out = Path(sys.argv[1])
        out.mkdir(parents=True, exist_ok=True)
        for f in ["manifest.json", "overlap.json"]:
            shutil.copyfile(dest / f, out / f)
