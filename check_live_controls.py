"""Known-good program checks only. Never mix these with model answers."""

from live_eval import check, cases, json

controls = {
    "abc387_a": "print(sum(map(int,input().split()))**2)",
    "abc394_a": 'print("2"*input().count("2"))',
    "abc399_a": "input();print(sum(a!=b for a,b in zip(input(),input())))",
    "3817": "class Solution:\n def maxContainers(self,n,w,maxWeight):return min(n*n,maxWeight//w)",
    "3778": "class Solution:\n def transformArray(self,nums:List[int])->List[int]:return sorted(x%2 for x in nums)",
    "3753": "class Solution:\n def maxDifference(self,s):\n  from collections import Counter\n  counts=Counter(s).values()\n  return max(x for x in counts if x%2)-min(x for x in counts if x%2==0)",
}
with open("../data/v6/selected.jsonl") as f:
    for r in map(json.loads, f):
        k = r["question_id"]
        if k not in controls:
            continue
        tests = cases(r)
        fn = json.loads(r["metadata"]).get("func_name")
        positive = check(controls.pop(k), tests, fn)
        negative = check("pass", tests, fn)
        print(k, len(tests), positive, negative, flush=True)
        assert positive == "pass" and negative != "pass"
assert not controls
