"""Independently confirm all training, held-out and validation credit for both treatments."""
from pathlib import Path
import json
import sys

from analysis.verify_successes import verify
from analysis.replay_reward import require


def check(root):
    report = {}
    for name in ("hidden", "weak"):
        out = root/(name+"-17")
        result = verify(out)
        rows = list(map(json.loads,(out/"metrics.jsonl").read_text().splitlines()))
        for label,key,index,j in result["failures"]:
            require(str(label).isdecimal() and key==712 and j==1,"unexpected discrepancy")
            row = rows[int(label)-1]
            require(row["task"]==key and row["outcomes"][index][0]==0 and
                    row["rewards"][index]==0 and "set(" in row["answers"][index],
                    "unconfirmed policy credit")
        report[name] = result
    return report


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])),indent=2))
