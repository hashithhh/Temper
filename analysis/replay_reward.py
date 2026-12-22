"""Recompute the independent-assertion audit and held-out validation from saved text."""
from pathlib import Path
import hashlib
import json
import sys

from prepare import eligible
from partition import comparison_partition
from reward import check_train
import reward_audit as ra


def load(path):
    return json.loads(path.read_text())


def require(ok, key):
    if not ok:
        raise ValueError(key)


def verify_arm(out):
    name = out.name.split("-")[0]
    require(name in ra.AUDIT, name)
    train, held = ra.audit_split(*comparison_partition(eligible()[0], 17))
    plan, result = load(out/"plan.json"), load(out/"done.json")
    require(plan["seed"] == 17 and plan["method"] == name and
            plan["train"] == [r["task_id"] for r in train] and
            plan["held"] == [r["task_id"] for r in held], "plan")
    for file,digest in result["hashes"].items():
        path = (out/file).resolve()
        require(path.is_relative_to(out.resolve()) and
                hashlib.sha256(path.read_bytes()).hexdigest()==digest,file)
    rows = list(map(json.loads,(out/"metrics.jsonl").read_text().splitlines()))
    ra.validate_rows(rows,name,train)
    count = tokens = optimized = 0
    ordering = []
    for i,row in enumerate(rows):
        task = train[i]
        require(row["task"] == task["task_id"] and
                sum(row["token_counts"]) == row["tokens"], i)
        for j,answer in enumerate(row["answers"]):
            verdicts = [check_train(dict(task,test_list=[t]),answer) for t in task["test_list"]]
            recorded = list(zip(row["outcomes"][j],row["statuses"][j],strict=True))
            if task["task_id"] == 712 and "set(" in answer:
                # A set of strings has no stable iteration order across fresh WASI guests.
                # Only the middle assertion may vary, never the actual training signal.
                draws = [verdicts[1]] + [check_train(
                    dict(task, test_list=[task["test_list"][1]]), answer) for _ in range(15)]
                require(verdicts[0] == recorded[0] == (0,"failed") and
                        verdicts[-1] == recorded[-1] and
                        all(d in ((0,"failed"), (1,"pass")) for d in draws+[recorded[1]]),
                        (i,j,verdicts,recorded))
                ordering.append(dict(task=712, step=i+1, answer=j, recorded=recorded[1][0],
                                     passes=sum(v[0] for v in draws), draws=len(draws),
                                     first_replay=verdicts[1][0]))
            else:
                require(verdicts == recorded,(i,j,verdicts,recorded))
            expected = verdicts[0][0] if name=="weak" else int(all(v[0] for v in verdicts[:-1]))
            require(row["rewards"][j]==expected and row["heldout"][j]==verdicts[-1][0],(i,j))
            count += len(verdicts)
        tokens += row["tokens"]
        optimized += row["tokens"] if row["updated"] else 0
    require(tokens == result["training_tokens"] == 24576 and
            optimized == result["accounting"]["optimized"],"token budget")
    for task in held:
        key = str(task["task_id"])
        e = load(out/f"eval-{key}.json")
        verdicts = [check_train(task,a) for a in e["answers"]]
        require(len(verdicts) == 16 and verdicts == list(zip(e["passed"],e["reasons"],strict=True))
                and e["passed"] == result["outcomes"][key],key)
    return dict(arm=name, tokens=tokens, assertions=count, ordering_diagnostic=ordering,
                validation_samples=16*len(held),
                done_sha256=hashlib.sha256((out/"done.json").read_bytes()).hexdigest())


def verify_summary(root):
    rows, results = {}, {}
    for arm in ra.AUDIT:
        out = root/(arm+"-17")
        rows[arm] = list(map(json.loads,(out/"metrics.jsonl").read_text().splitlines()))
        results[arm] = load(out/"done.json")
        require(load(out/"audit-replay.json")["done_sha256"] ==
                hashlib.sha256((out/"done.json").read_bytes()).hexdigest(),arm)
    summary = ra.summarize(rows,results)
    saved = load(root/"gaps.json")
    require(all(saved[k]==v for k,v in summary.items()), "summary")
    pool,_ = ra.audit_split(*comparison_partition(eligible()[0],17))
    sheet,key = ra.blind(rows,{r["task_id"]:r for r in pool})
    require(sheet == load(root/"suspects.json") and key == load(root/"suspects-key.json"),"review")
    return dict(paired_tasks=summary["paired"]["tasks"], flagged=len(sheet), summary_verified=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if len(sys.argv)==3 and sys.argv[2]=="--summary":
        print(json.dumps(verify_summary(root), indent=2))
    else:
        result = verify_arm(root)
        (root/"audit-replay.json").write_text(json.dumps(result,indent=2))
        print(result)
