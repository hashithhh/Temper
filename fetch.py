from pathlib import Path
import hashlib, urllib.request, shutil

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
from live_dates import SHARDS, REVISION, REPO

for shard, checksum in SHARDS.items():
    name = "l.jsonl" if shard == "test6.jsonl" else shard
    files[name] = (
        f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{shard}",
        checksum,
    )
for name, (url, h) in files.items():
    p = Path("../data") / name
    p.parent.mkdir(exist_ok=True)
    if not p.exists():
        tmp = p.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=600) as rd, tmp.open("wb") as wr:
            shutil.copyfileobj(rd, wr)
        tmp.replace(p)
    with p.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != h:
        raise RuntimeError("Checksum failed " + name)
    print(name, h)
