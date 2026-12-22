"""Pre-grade completed frozen-arm answers while GPU sampling continues."""
import time
from pathlib import Path
from training import comparison_v2 as v

root = Path('logs/v2/study')
tasks = v.pool()
from evaluation.calibrate import extract
from evaluation.judge import run, suite
refs = {r['task_id']: r for r in suite() if r['task_id'] in tasks}
v.require(len(refs) == len(tasks) and run() == 0, 'isolated EvalPlus grader unavailable')

for seed in v.SEEDS:
    out = root / f'base-{seed}'
    while len(list(out.glob('answers-*.json'))) < len(tasks):
        time.sleep(2)
    for i, key in enumerate(tasks):
        raw_path = out / f'answers-{i}.json'
        score_path = out / f'score-{i}.json'
        raw = v.read(raw_path)
        v.require(raw['id'] == key and len(raw['answers']) == v.ATTEMPTS, str(raw_path))
        if score_path.exists():
            continue
        verdict = 1
        for _ in range(10):
            verdict = run(refs[key])
            if verdict == 0:
                break
        v.require(verdict == 0, f'reference failed {key} after ten attempts')
        statuses = []
        row = refs[key]
        for answer in raw['answers']:
            src, _ = extract(answer, row['entry_point'], 'chat')
            status = run(row, src) if src else 2
            v.require(status not in (81, 82, 83, 85), f'grader failed {key} {status}')
            statuses.append(status)
        v.save(score_path, dict(source=v.digest(raw_path), statuses=statuses))
    print(f'Pre-graded frozen seed {seed}', flush=True)
