from pathlib import Path
import json
from audit import breakdown
import sys

root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")


def summary(name):
    return json.loads((root / name / "summary.json").read_text())


lines = [
    "# Temper results",
    "",
    "Single pilot with eight training tasks and four distinct held-out tasks. Each evaluated model generated 64 answers. The sample is too small to rank methods reliably.",
    "",
    "| Model | pass@1 | pass@2 | pass@4 | pass@8 | pass@16 |",
    "|---|---:|---:|---:|---:|---:|",
]
rows = []
for name, key in [
    ("Base", "base"),
    ("Rejection SFT", "sft_eval"),
    ("GRPO", "grpo_eval"),
]:
    s = summary(key)
    lines.append(
        "| "
        + name
        + " | "
        + " | ".join(f"{s['pass_at'][str(k)]:.4%}" for k in (1, 2, 4, 8, 16))
        + " |"
    )
    r = list(map(json.loads, (root / key / "rollouts.jsonl").read_text().splitlines()))
    rows.append("| " + name + " | " + " | ".join(map(str, breakdown(r))) + " |")
lines += [
    "",
    "| Model | Rejected or unsupported | Incorrect | Failed extended checks | Passed both |",
    "|---|---:|---:|---:|---:|",
    *rows,
    "",
    "Each solution passing six initial checks was evaluated on a further 994 pairs. Unsupported Python can be mathematically correct.",
    "",
    "## Training",
    "",
]
for label, key in [
    ("GRPO", "grpo"),
    ("Rejection SFT", "sft"),
    ("Visible-example GRPO", "exposed"),
]:
    s = summary(key)
    lines.append(
        f"- {label} made {s['updates']} updates from {s['groups']} groups, generating {s['tokens']} tokens in {s['seconds']:.1f} seconds of wall time."
    )
s = summary("exposed")
lines += [
    "",
    f"Of {s['visible_pass']} training samples that passed the visible example, {s['visible_only']} failed a hidden check. This tests the weakness of a single-example reward. It cannot establish deliberate gaming.",
    "",
    "## Résumé entry",
    "",
    "**Temper | LLM post-training and reinforcement learning**",
    "",
    "Implemented a PyTorch GRPO loss and fine-tuned Qwen2.5-Coder-0.5B-Instruct with 540,672 trainable LoRA parameters. Checked loss and gradient agreement against TRL on a fixed batch. Compared GRPO, rejection-sampling SFT and the base model across 192 generated answers on four held-out Python tasks, measuring pass@1 through pass@16.",
]
(root.parent / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
