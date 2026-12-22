"""Validate a native GPU answer ZIP, then score on a Linux CPU without local model loading."""

import json, sys, zipfile, secrets, subprocess, shutil
from pathlib import Path
from gate import REV, ids


def transfer(archive, out):
    manifest = json.loads(Path("logs/live-dates.json").read_text())
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate archive entry")

        def get(k):
            p = "answers/" + k
            if z.getinfo(p).file_size > 2**20:
                raise ValueError(p)
            return json.loads(z.read(p))

        info = get("system.json")
        if info["revision"] != REV or info["precision"] != "fp16":
            raise ValueError("unexpected model")
        plan = get("live/plan.json")
        if plan != dict(identity=REV + "-fp16", limit=512, batch=2, greedy=True):
            raise ValueError("generation configuration")
        files = {"system.json": info, "live/base/plan.json": plan}
        for r in manifest["selected"]:
            k = r["id"]
            record = get("live/" + k + ".json")
            if (
                record["id"] != k
                or record["code"] != record["raw"].split("```")[0].strip()
                or type(record["tokens"]) is not int
                or not 0 <= record["tokens"] <= 512
            ):
                raise ValueError(k)
            files["live/base/" + k + ".json"] = record
        for k in ids():
            p = "calibration/prefill/" + k.replace("/", "-") + ".json"
            r = get(p)
            if (
                (r["id"], r["revision"], r["device"], r["template"])
                != (k, REV, "cuda", "prefill")
                or not isinstance(r["raw"], str)
                or type(r["truncated"]) is not bool
            ):
                raise ValueError(k)
            files[p] = r
    if out.exists():
        raise FileExistsError("Use a new output directory")
    for p, r in files.items():
        q = out / p
        q.parent.mkdir(exist_ok=True, parents=True)
        q.write_text(json.dumps(r, allow_nan=False))


def main(archive, out):
    transfer(archive, out)
    with (out / "run.log").open("w") as log:

        def run(*args):
            subprocess.run(
                [sys.executable, "-u", *args],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

        try:
            for name in ["dedup.json", "split.json", "oracles.jsonl"]:
                (out / "audit").mkdir(exist_ok=True)
                shutil.copyfile(Path("logs") / name, out / "audit" / name)
            for name in ["manifest.json", "overlap.json"]:
                shutil.copyfile(Path("../data/v6") / name, out / "live" / name)
            run("src/live_eval.py", out / "live/base")
            run("-m", "evaluation.calibrate", out / "calibration", secrets.token_hex(16), "--offline")
        finally:
            shutil.make_archive(
                str(out.parent / "Temper-results"), "zip", out.parent, out.name
            )


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]) / "Temper-results")
