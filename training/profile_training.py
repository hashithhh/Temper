"""Measure cold and warm successful steps independently of trained comparison arms."""
from contextlib import contextmanager
from pathlib import Path
from statistics import median
import gc
import json
import sys
from unittest.mock import patch

import torch

from training import stages


@contextmanager
def spans():
    """CUDA stream elapsed times include launch gaps. They are not kernel totals."""
    events = []

    def wrap(name, fn):
        def measured(*args, **kwargs):
            left, right = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            left.record()
            result = fn(*args, **kwargs)
            right.record()
            events.append((name() if callable(name) else name, left, right))
            return result
        return measured

    def phase():
        return "policy" if phase.calls % 2 == 0 else "reference"

    def forward(*args, **kwargs):
        phase.calls += 1
        return original(*args, **kwargs)

    phase.calls = 0
    original = stages.forward
    with (patch.object(stages, "forward", wrap(phase, forward)),
          patch.object(torch.Tensor, "backward", wrap("backward", torch.Tensor.backward)),
          patch.object(torch.optim.AdamW, "step", wrap("optimizer", torch.optim.AdamW.step))):
        yield events


def component_times(events):
    values = {}
    for name, start, end in events:
        values[name] = values.get(name, 0) + start.elapsed_time(end) / 1000
    return values


def summarize(rows):
    mixed = [r for r in rows if r["updated"]]
    if len(mixed) < 2:
        raise ValueError("Need cold and warm successful updates")
    data = [stages.timing(r) for r in mixed]
    keys = ("rollout_s", "verification_s", "update_s")
    return {
        "groups": len(rows), "successful": len(mixed),
        "warm_successes": len(mixed)-1,
        "cold_without_profiler": data[0],
        "warm_medians": {k: median(d[k] for d in data[1:]) for k in data[0]},
        "warm_total_latency_median_s": median(sum(d[k] for k in keys) for d in data[1:]),
        "warm_reserved_max": max(r["peak_reserved_bytes"] for r in mixed[1:]),
        "warm_cuda_median_s": {k: median(r["cuda_s"][k] for r in mixed[1:])
                               for k in ("reference","policy","backward","optimizer")},
        "dominant_warm_stage": max(keys, key=lambda k: median(d[k] for d in data[1:])),
    }


def draw(rows, dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    selected = [r for r in rows if r["updated"]]
    steps = range(len(selected))
    fig, (times, memory) = plt.subplots(1, 2, figsize=(10,4), layout="constrained")
    bottom = [0.0] * len(selected)
    for k, label, c in [("rollout_s","Generation","#135d75"),
                        ("score_s","Verification","#50a596"), ("update_s","Update","#c76c28")]:
        y = [r[k] for r in selected]
        times.bar(steps,y,bottom=bottom,label=label,color=c)
        bottom = [a+b for a,b in zip(bottom,y)]
    for k, label, c in [("peak_vram_bytes","Allocated","#135d75"),
                        ("peak_reserved_bytes","Reserved","#c76c28")]:
        memory.plot(steps,[r[k]/2**30 for r in selected],"o-",label=label,color=c)
    for ax, unit in [(times,"Wall time (s)"),(memory,"Peak memory (GiB)")]:
        ax.set(xticks=list(steps),xticklabels=["First"]+[f"Warm {i}" for i in list(steps)[1:]],
               ylabel=unit, ylim=(0,None))
        ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,1.2),ncols=3,fontsize=8)
    fig.savefig(dest,dpi=150)
    plt.close(fig)


def main(archive, out):
    digest = stages.calibration(archive)
    out.mkdir(parents=True, exist_ok=True)
    stages.profile_step(out, digest)
    cold = stages.load(out/"raw.json")
    gc.collect()
    torch.cuda.empty_cache()
    seed = stages.SEEDS[0]
    train, _ = stages.split(seed)
    torch.manual_seed(seed)
    tok, model = stages.setup(False)
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=0)
    scaler = torch.amp.GradScaler("cuda",init_scale=256)
    rows = []
    for i,r in enumerate(train[:32]):
        torch.manual_seed(seed+i)
        with spans() as events:
            row = stages.step(model,tok,opt,scaler,r,"grpo",4*stages.CAP,i)
        row["cuda_s"] = component_times(events)
        if row["overflow"]:
            raise ArithmeticError("Overflow in warm run")
        if row["updated"] and not any(x["updated"] for x in rows):
            for key in ("task","answers","rewards","token_counts","grad"):
                if cold[key] != row[key]:
                    raise ValueError("Cold replay differs at "+key)
        rows.append(row)
        stages.write(out/"measurements.json",rows)
        if sum(x["updated"] for x in rows) == 4:
            break
    summary = summarize(rows)
    summary["cold_profiled"] = stages.load(out/"timing.json")
    summary["cold_replay_exact"] = True
    summary["trace_sha256"] = stages.fingerprint(out/"step.json")
    summary["device"] = torch.cuda.get_device_name()
    summary["torch"] = str(torch.__version__)
    draw(rows, out/"profile.png")
    stages.write(out/"profile.json",summary)
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
