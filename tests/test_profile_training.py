from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import torch
from training import profile_training as pt


class Event:
    def __init__(self, enable_timing=True):
        self.enable_timing = enable_timing

    def record(self):
        pass

    def elapsed_time(self, other):
        return 3.0


class Profile(TestCase):
    def test_measure(self):
        x = torch.tensor(1., requires_grad=True)
        opt = torch.optim.AdamW([x])
        old = torch.Tensor.backward
        with patch.object(torch.cuda, "Event", Event), patch.object(pt.stages, "forward", lambda: x):
            with pt.spans() as events:
                a = pt.stages.forward()
                b = pt.stages.forward()
                (a+b).backward()
                opt.step()
        self.assertIs(old, torch.Tensor.backward)
        self.assertEqual([name for name, _, _ in events],
                         ["reference","policy","backward","optimizer"])
        times = pt.component_times(events)
        self.assertAlmostEqual(times["backward"], 0.003)
        row = dict(updated=True, cuda_s=times, peak_reserved_bytes=512, peak_vram_bytes=256,
                   rollout_s=3, update_s=1, score_s=0.5, tokens=12)
        with self.assertRaises(ValueError):
            pt.summarize([row])
        rows = [row, dict(row, updated=False), dict(row,rollout_s=5)]
        result = pt.summarize(rows)
        self.assertEqual(result["warm_total_latency_median_s"],6.5)
        self.assertEqual(result["dominant_warm_stage"],"rollout_s")
        with TemporaryDirectory() as d:
            out = Path(d)/"sample.png"
            pt.draw(rows,out)
            self.assertTrue(out.stat().st_size)
