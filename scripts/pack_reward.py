"""Package only measured audit records, with review labels joined after assessment."""
import json
import hashlib
from pathlib import Path
import sys
import zipfile
from tempfile import TemporaryDirectory
from analysis.replay_reward import load, require, verify_summary
import reward_audit as ra


def write(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def publish(root, dest):
    report = verify_summary(root)
    labels = load(root/"review.json")
    sheet, key = load(root/"suspects.json"),load(root/"suspects-key.json")
    status = ra.review(sheet,key,labels)
    require(status["complete"] and set(labels)==set(key)==set(load(root/"reasons.json")), "review incomplete")
    dest.mkdir(parents=True,exist_ok=True)
    write(dest/"review-status.json",status)
    write(dest/"reconciliation.json",report)
    for filename in ("gaps.json","gaps.png","review.json","reasons.json"):
        (dest/filename).write_bytes((root/filename).read_bytes())
    files = [root/n for n in ("gaps.json","suspects.json","suspects-key.json",
                               "review.json","reasons.json")]
    for arm in ra.AUDIT:
        folder = root/(arm+"-17")
        result = load(folder/"done.json")
        records = {str(p.relative_to(folder)):p for pattern in (
            "eval-*.json","plan.json","metrics.jsonl","live/*.json") for p in folder.glob(pattern)}
        require(len(records)==211 and set(result["hashes"])==set(records), arm)
        for name,p in records.items():
            require(hashlib.sha256(p.read_bytes()).hexdigest()==result["hashes"][name], name)
        files.extend(sorted(records.values()))
        files.extend(folder/name for name in ("done.json","audit-replay.json","summary.json"))
    archive = dest/"audit.zip"
    with zipfile.ZipFile(archive,"x") as z:
        for path in files:
            require(path.resolve().is_relative_to(root.resolve()) and not path.is_symlink(), path)
            item=zipfile.ZipInfo(str(path.relative_to(root)))
            z.writestr(item,path.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    with TemporaryDirectory() as d, zipfile.ZipFile(archive) as z:
        require(z.testzip() is None and len(z.namelist())==len(files),"CRC")
        z.extractall(d)
        require(verify_summary(Path(d))==report, "summary after extraction")
    (dest/"audit.sha256").write_text(hashlib.sha256(archive.read_bytes()).hexdigest()+"  audit.zip\n")
    print("Verified", len(files), "audit records")


if __name__ == "__main__":
    publish(*map(Path,sys.argv[1:]))
