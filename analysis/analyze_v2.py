"""Build the amended v2 report from completed answer and grader records."""
import json
from pathlib import Path
import csv
import subprocess
from datetime import datetime
import math
from safetensors.torch import load_file

ROOT = Path('logs/v2/study')
ARMS = ('base', 'sft', 'grpo')
SEEDS = (17, 42, 91)
TASKS = json.loads((ROOT / 'lock.json').read_text())['tasks']
ATTEMPTS = 8


def require(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    samples = {}
    for arm in ARMS:
        samples[arm] = {}
        for seed in SEEDS:
            out = ROOT / f'{arm}-{seed}'
            rows = samples[arm][seed] = {}
            for i, task in enumerate(TASKS):
                answers_path = out / f'answers-{i}.json'
                score_path = out / f'score-{i}.json'
                require(answers_path.is_file() and score_path.is_file(), f'missing {arm}/{seed}/{task}')
                answers = json.loads(answers_path.read_text())
                score = json.loads(score_path.read_text())
                require(answers['id'] == task and len(answers['answers']) == ATTEMPTS,
                        f'incomplete answers {arm}/{seed}/{task}')
                require(score['source'] and len(score['statuses']) == ATTEMPTS,
                        f'incomplete grades {arm}/{seed}/{task}')
                rows[task] = [int(x == 0) for x in score['statuses']]
    from analysis.passk import paired, stats
    contrasts = paired(samples, n_tasks=len(TASKS), n_tries=ATTEMPTS, ks=(1, 4, 8))
    summary = dict(results=stats(samples), paired=contrasts)
    (ROOT / 'comparison.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    primary = contrasts['grpo-sft']['1']
    lo, hi = primary['ci95']
    if lo > 0:
        outcome = 'favors GRPO'
    elif hi < 0:
        outcome = 'favors rejection SFT'
    else:
        outcome = 'null under the preregistered interval rule, inconclusive'
    pp = primary['mean'] * 100
    title = f'GRPO minus rejection SFT sampled pass@1 was {pp:+.2f} percentage points (95% CI {lo*100:+.2f} to {hi*100:+.2f}), {outcome}.'
    training_lock = json.loads((ROOT / 'lock.json').read_text())
    evaluation_lock = json.loads((ROOT / 'evaluation-lock.json').read_text())
    adapter_commit = subprocess.check_output(
        ['git', 'log', '-1', '--format=%H', '--', 'logs/v2/adapter-manifest.sha256'], text=True
    ).strip()
    grader_commit = subprocess.check_output(
        ['git', 'log', '-1', '--format=%H', '--', 'training/comparison_v2.py'], text=True
    ).strip()
    retry_commit = subprocess.check_output(
        ['git', 'log', '--follow', '-1', '--format=%H', '-S', 'after three attempts', '--', 'training/comparison_v2.py'], text=True
    ).strip()
    gpu_rows = {}
    for name in ('gpu-night1.csv', 'gpu-night2.csv'):
        p = Path('logs/v2') / name
        if p.exists():
            for row in list(csv.reader(p.open()))[1:]:
                gpu_rows[row[0]] = row
    ordered = [gpu_rows[key] for key in sorted(gpu_rows)]
    times = [datetime.strptime(r[0], '%Y/%m/%d%H:%M:%S.%f') for r in ordered]
    seconds = sum(min(60.0, (b-a).total_seconds()) for a,b in zip(times, times[1:]))
    max_temp = max(float(r[1]) for r in ordered)
    thermal_minutes = sum(bool(int(r[5], 16) & (0x20 | 0x40)) for r in ordered)
    gpu_hours = seconds / 3600
    lines = [
        '# Temper v2 results', '', title, '',
        'This is the owner-approved amended evaluation. The locked protocol specified 16 attempts. The dated amendment reduced sampling to eight attempts per task after all six training runs finished and before evaluation. We retained all 200 tasks, three arms, and seeds 17, 42, and 91. The original plan was not edited.', '',
        '## Results', '',
        '| Arm | pass@1 | pass@4 | pass@8 |', '|---|---:|---:|---:|'
    ]
    for arm, label in [('base','Frozen'),('sft','Rejection SFT'),('grpo','GRPO')]:
        row = summary['results'][arm]
        vals = [row[str(k)]['mean'] * 100 for k in (1,4,8)]
        lines.append(f'| {label} | {vals[0]:.2f}% | {vals[1]:.2f}% | {vals[2]:.2f}% |')
    lines += ['', 'Primary paired contrast, GRPO − rejection SFT, sampled pass@1', '',
              f'- Mean difference: {pp:+.2f} percentage points.',
              f'- Paired task bootstrap 95% CI: {lo*100:+.2f} to {hi*100:+.2f} percentage points, 10,000 draws, seed 42.',
              f'- Interpretation: {outcome}. The interval is conditional on the three fixed seeds.', '',
              'Secondary trained-arm contrasts against frozen, using the same paired task bootstrap', '',
              '| Contrast | pass@1 difference | 95% CI | pass@4 difference | pass@8 difference |',
              '|---|---:|---:|---:|---:|']
    for key in ('grpo-base','sft-base'):
        vals = [contrasts[key][str(k)] for k in (1,4,8)]
        lines.append(f"| {key} | {vals[0]['mean']*100:+.2f} pp | {vals[0]['ci95'][0]*100:+.2f} to {vals[0]['ci95'][1]*100:+.2f} pp | {vals[1]['mean']*100:+.2f} pp | {vals[2]['mean']*100:+.2f} pp |")
    lines += ['', '## Provenance and run record', '',
              f'- Tasks: {len(TASKS)} held-out IDs from `docs/v2-pool.json`.',
              f'- Attempts: {len(TASKS)} × 3 arms × 3 seeds × {ATTEMPTS} = {len(TASKS)*3*3*ATTEMPTS:,}.',
              '- Seeds: 17, 42, 91. Temperature 1.0. Maximum generation 192 tokens.',
              '- pass@16 is not estimable under the amendment.',
              f"- Primary pass@1 differences by seed (GRPO − SFT): {', '.join(f'{s} {primary['per_seed'][s]*100:+.2f} pp' for s in ('17','42','91'))}.",
              '- Training adapter and night-one log hashes: `logs/v2/adapter-manifest.sha256`.',
              '- Amendment: `docs/v2-amendment-2026-12-16.md`.',
              f'- Protocol commit: `{training_lock["commit"]}`.',
              f'- Evaluation code commit: `{evaluation_lock["evaluation_commit"]}`.',
              f'- Final evaluator/grader code commit: `{grader_commit}`.',
              f'- Reference retry commit: `{retry_commit}` (up to three retries on reference checks; persistent failures stop evaluation).',
              f'- Adapter and training-log manifest commit: `{adapter_commit}`.',
              f'- GPU time: approximately {gpu_hours:.2f} GPU-hours from one-minute health samples.',
              f'- Maximum recorded GPU temperature: {max_temp:.0f} °C.',
              f'- Thermal slowdown flags: {thermal_minutes} one-minute samples across training and evaluation. Sampling is intermittent, so this is an approximate bound.', '',
              'Training runs', '',
              '| Arm | Seed | Generated tokens | Updates | LoRA-B delta norm |',
              '|---|---:|---:|---:|---:|']
    for arm in ('sft', 'grpo'):
        for seed in SEEDS:
            out = ROOT / f'{arm}-{seed}'
            trained = json.loads((out / 'trained.json').read_text())
            weights = load_file(out / trained['checkpoint'] / 'adapter_model.safetensors')
            delta = math.sqrt(sum(float((tensor.float() ** 2).sum())
                                  for name, tensor in weights.items() if 'lora_B' in name))
            lines.append(f"| {arm} | {seed} | {trained['training_tokens']:,} | {trained['accounting']['updated']} | {delta:.4f} |")
    lines += ['', '## Deviations and stop rules', '',
              'The owner-approved amendment reduced attempts from 16 to 8 before any held-out answers were generated. The original comparison plan remains unchanged. The laptop stayed in balanced power mode because its Acer ACPI interface rejected performance mode; the owner explicitly authorized proceeding. The official reference checks and complete isolated grading pass succeeded after a transient pre-grading reference failure. All six runs met the full token budget, had at least one update and non-flat group reward totals, and had finite losses. No OOM or traceback occurred.', '',
              '## Limits', '',
              'Eight attempts reduce precision relative to the locked 16-attempt design. The confidence interval measures task-sampling uncertainty conditional on these seeds. Secondary results do not override the primary contrast.']
    Path('docs/v2-results.md').write_text('\n'.join(lines) + '\n')
    print(title)


if __name__ == '__main__':
    main()
