"""Map recorded plan keys to source bytes without importing any training code."""
import hashlib
from pathlib import Path

# The nine matched runs predate the reward-audit changes to stages.py.
LEGACY = {name: Path("src") / name for name in (
    "reward.py", "learn.py", "temper.py", "recovery.py", "lcb_generate.py",
    "live_eval.py", "score.py", "wasm_runner.py",
)}
LEGACY["partition.py"] = Path("partition.py")
LEGACY["stages.py"] = Path("study/matched/stages.py.txt")
CURRENT = [Path("training/stages.py") if k == "stages.py" else p for k, p in LEGACY.items()]


def verify_sources(sources):
    paths = LEGACY if "stages.py" in sources else {str(p): p for p in CURRENT}
    if sources.keys() != paths.keys():
        raise ValueError("Unexpected matched source manifest")
    for key, path in paths.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != sources[key]:
            raise ValueError(f"Source hash mismatch for {path}")
