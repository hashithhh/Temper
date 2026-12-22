from pathlib import Path
import hashlib, urllib.request, shutil, time, http.client

files = {
    "train.parquet": (
        "https://huggingface.co/datasets/google-research-datasets/mbpp/resolve/4bb6404fdc6cacfda99d4ac4205087b89d32030c/full/train-00000-of-00001.parquet",
        "09d125ca31edacb7800be8c67c45abff618faf0214ff551291817d06bdb914ae",
    ),
    "h.gz": (
        "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz",
        "272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101",
    ),
    "m.gz": (
        "https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz",
        "af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63",
    ),
    "l.jsonl": (
        "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test6.jsonl",
        "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5",
    ),
    "py.wasm": (
        "https://github.com/vmware-labs/webassembly-language-runtimes/releases/download/python/3.12.0%2B20231211-040d5a6/python-3.12.0.wasm",
        "e5dc5a398b07b54ea8fdb503bf68fb583d533f10ec3f930963e02b9505f7a763",
    ),
}
from evaluation.live_dates import SHARDS, REVISION, REPO

for shard, checksum in SHARDS.items():
    name = "l.jsonl" if shard == "test6.jsonl" else shard
    files[name] = (
        f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{shard}",
        checksum,
    )

def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(p, url, expected, attempts=8):
    """Resume partial downloads. Only publish verified files."""
    p.parent.mkdir(exist_ok=True, parents=True)
    if p.exists():
        if checksum(p) != expected:
            raise RuntimeError("Checksum failed " + p.name)
        return
    tmp = p.with_suffix(".partial")
    for attempt in range(attempts):
        offset = tmp.stat().st_size if tmp.exists() else 0
        if offset and checksum(tmp) == expected:
            tmp.replace(p)
            return
        req = urllib.request.Request(url)
        if offset:
            req.add_header("Range", f"bytes={offset}-")
        try:
            with urllib.request.urlopen(req, timeout=120) as rd:
                if rd.status == 206:
                    if not rd.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise ValueError("Unexpected range for " + p.name)
                elif rd.status == 200:
                    offset = 0
                else:
                    raise RuntimeError("Unexpected response for " + p.name)
                with tmp.open("ab" if offset else "wb") as wr:
                    shutil.copyfileobj(rd, wr, 1024 * 256)
                length = rd.headers.get("Content-Length")
                if length and tmp.stat().st_size != offset + int(length):
                    raise OSError("Incomplete transfer")
        except (OSError, http.client.HTTPException) as exc:
            if attempt + 1 == attempts:
                raise
            print("Retry", p.name, attempt + 1, type(exc).__name__, flush=True)
            time.sleep(min(60, 2**attempt))
            continue
        if checksum(tmp) != expected:
            raise RuntimeError("Checksum failed " + p.name)
        tmp.replace(p)
        return
    raise RuntimeError("Download unavailable " + p.name)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Only verify local files, offline")
    args = parser.parse_args()
    for name, (url, h) in files.items():
        path = Path("../data") / name
        if args.check:
            if checksum(path) != h:
                raise ValueError("Checksum failed " + name)
        else:
            fetch(path, url, h)
        print(name, h, flush=True)
