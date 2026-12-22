"""Qwen2.5-Coder technical report p.21. Compare in tenths of a percentage point."""

from pathlib import Path
import json, gzip, hashlib

REV = "ea3f2471cf1b1f0db85067f1ef93848e38e88c25"
TARGET = {"HumanEval": (164, 573), "Mbpp": (378, 437)}


def summarize(rows, ids):
    if len(rows) != len(ids) or {r["id"] for r in rows} != ids:
        raise ValueError("Incomplete or duplicate suite")
    if any(type(r["status"]) is not int for r in rows):
        raise ValueError("Invalid verdict type")
    result = {}
    for name, (n, target) in TARGET.items():
        subset = [r for r in rows if r["id"].startswith(name + "/")]
        if len(subset) != n:
            raise ValueError(name)
        correct = sum(r["status"] == 0 for r in subset)
        result[name] = dict(
            correct=correct,
            total=n,
            published=target / 10,
            percent=100 * correct / n,
            passed=1000 * correct >= (target - 50) * n,
        )
    return dict(scores=result, passed=all(x["passed"] for x in result.values()))


def ids():
    return {
        json.loads(line)["task_id"]
        for k in "hm"
        for line in gzip.open("../data/" + k + ".gz")
    }


def evidence(template, rows, refs, read_raw):
    """Bind local scores to their inputs. A checksum is not proof of execution."""
    if template not in ("prefill", "chat"):
        raise ValueError("Invalid template")
    if set(refs) != {r["id"] for r in rows} or any(
        type(v) is not int or (v != 0 and (k, v) != ("HumanEval/32", 1))
        for k, v in refs.items()
    ):
        raise ValueError("Missing or failed reference")
    digest = hashlib.sha256()
    for obj in [refs, rows]:
        digest.update(json.dumps(obj, sort_keys=True, allow_nan=False).encode())
    for row in rows:
        k = row["id"]
        raw = read_raw(k.replace("/", "-") + ".json")
        if (
            (raw["id"], raw["device"], raw["template"], raw["revision"])
            != (k, "cuda", template, REV)
            or not isinstance(raw["raw"], str)
            or type(row["truncated"]) is not bool
            or raw["truncated"] is not row["truncated"]
            or not isinstance(row["source"], str)
            or not isinstance(row["missing_imports"], list)
            or row["status"] in (81, 82, 83, 85)
            or (row["status"] == 0 and not (row["source"].strip() and raw["raw"].strip()))
        ):
            raise ValueError("Invalid calibration evidence for " + k)
        digest.update(json.dumps(raw, sort_keys=True, allow_nan=False).encode())
    return digest.hexdigest()


def require(root, nonce):
    report = json.loads((root / "gate.json").read_text())
    if not nonce or report["nonce"] != nonce or report["revision"] != REV:
        raise RuntimeError("Stale calibration")
    template = report["template"]
    if template not in ("prefill", "chat"):
        raise ValueError("Invalid template")
    dest = root / template
    rows = json.loads((dest / "scores.json").read_text())
    result = summarize(rows, ids())
    if not result["passed"] or report["passed"] is not True:
        raise RuntimeError("Calibration failed")
    if report.get("scores") != result["scores"] or report != json.loads(
        (dest / "diagnostics.json").read_text()
    ):
        raise ValueError("Inconsistent diagnostics")
    digest = evidence(
        template, rows, json.loads((root / "references.json").read_text()),
        lambda name: json.loads((dest / name).read_text()),
    )
    if digest != report.get("evidence_sha256"):
        raise ValueError("Calibration evidence changed")


def tokenizer_source(model, revision=REV):
    """Avoid Transformers 4.57.3's remote Mistral tag lookup in offline mode."""
    import os

    if os.getenv("HF_HUB_OFFLINE") == "1" and not Path(model).is_dir():
        from huggingface_hub import snapshot_download

        return snapshot_download(model, revision=revision, local_files_only=True)
    return model
