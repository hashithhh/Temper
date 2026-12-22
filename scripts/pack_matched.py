"""Bundle whitelisted comparison outputs without checkpoint or optimizer files."""
from pathlib import Path
import hashlib
import json
import sys
import zipfile
import tempfile

from analysis.matched_report import ARMS, SEEDS, describe, plot, write


def bundle(root, dest):
    report = describe(root)
    files = [root / p for p in ("comparison.json", "manifest.json", "environment.txt", "revisions.txt")]
    for arm in ARMS:
        for seed in SEEDS:
            folder = root / f"{arm}-{seed}"
            done = json.loads((folder/"done.json").read_text())
            records = {p for pattern in ("plan.json","metrics.jsonl","eval-*.json","live/*.json")
                       for p in folder.glob(pattern)}
            if len(list(folder.glob("eval-*.json"))) != 24 or len(list(folder.glob("live/*.json"))) != 185:
                raise ValueError("incomplete run")
            if {str(p.relative_to(folder)) for p in records} != set(done["hashes"]):
                raise ValueError("unexpected record set")
            files.extend(sorted(records))
            files.extend((folder/"done.json",folder/"replayed.json"))
            if arm != "base":
                files.extend((folder/"summary.json",folder/"learning.png"))
    dest.mkdir(parents=True,exist_ok=True)
    pending = dest/"comparison.partial"
    with zipfile.ZipFile(pending,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for path in files:
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError(path)
            name = str(path.relative_to(root))
            info = zipfile.ZipInfo(name)
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, path.read_bytes())
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(pending) as z:
        if z.testzip() is not None or len(set(z.namelist())) != len(files):
            raise ValueError("bad archive")
        z.extractall(tmp)
        if describe(Path(tmp)) != report:
            raise ValueError("round trip")
    archive = dest/"comparison.zip"
    pending.replace(archive)
    (dest/"comparison.sha256").write_text(hashlib.sha256(archive.read_bytes()).hexdigest()+"  comparison.zip\n")
    write(dest/"analysis.json", report)
    plot(report,dest/"comparison.png")
    print(len(files), "verified files", archive.stat().st_size, "bytes")


if __name__ == "__main__":
    bundle(*map(Path, sys.argv[1:]))
