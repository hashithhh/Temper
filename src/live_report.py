from collections import Counter


def aggregate(rows, manifest):
    wanted = {x["id"]: x["difficulty"] for x in manifest["selected"]}
    if len(rows) != len(wanted) or {x["id"]: x["difficulty"] for x in rows} != wanted:
        raise ValueError("missing or duplicate answers")
    report = {}
    for difficulty in ["all", "easy", "medium", "hard"]:
        group = [
            x for x in rows if difficulty == "all" or x["difficulty"] == difficulty
        ]
        counts = Counter(x["verdict"] for x in group)
        report[difficulty] = dict(
            n=len(group),
            solved=counts["pass"],
            pass_at_1=counts["pass"] / len(group),
            verdicts=counts,
        )
    return report
