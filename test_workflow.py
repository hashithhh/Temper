import unittest, sys, random, os, tempfile, json
from pathlib import Path
import gate


class Workflow(unittest.TestCase):
    def test_bounds(self):
        ids = gate.ids()

        def fixture(h, m):
            counts = {"HumanEval": h, "Mbpp": m}
            rows = []
            for k in sorted(ids):
                name = k.split("/")[0]
                counts[name] -= 1
                rows.append(dict(id=k, status=int(counts[name] < 0)))
            return rows

        for h, m, b in [(86, 147, True), (85, 147, False), (86, 146, False)]:
            self.assertEqual(gate.summarize(fixture(h, m), ids)["passed"], b)
        with self.assertRaises(ValueError):
            gate.summarize(fixture(86, 147)[:-1], ids)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                gate.require(Path(tmp), "abc")

    def test_recovery(self):
        import torch, recovery
        from peft import get_peft_model, LoraConfig
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from learn import diagnose

        model = get_peft_model(
            Qwen2ForCausalLM(
                Qwen2Config(
                    hidden_size=16,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    intermediate_size=32,
                    vocab_size=24,
                )
            ),
            LoraConfig(r=2, target_modules=["q_proj"]),
        )
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
        scaler = torch.amp.GradScaler("cpu", init_scale=32)
        scaler.scale(model(torch.tensor([[1, 2, 3]])).logits.mean()).backward()
        scaler.step(opt)
        scaler.update()
        rows = [
            dict(
                step=i + 1,
                rewards=[0, 1],
                updated=True,
                tokens=2,
                entropy=1,
                kl=0,
                length=1,
                truncated=0,
                overflow=False,
            )
            for i in range(4)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            recovery.save(out, model, opt, scaler, rows, diagnose(rows), {}, False)
            rng = torch.rand(3)
            rnd = random.random()
            expected = [p.clone() for p in model.parameters() if p.requires_grad]
            moments = [s["exp_avg"].clone() for s in opt.state.values()]
            for p in model.parameters():
                if p.requires_grad:
                    p.data.zero_()
            opt.state.clear()
            scaler = torch.amp.GradScaler("cpu", init_scale=8)
            (out / ".pending-8").mkdir()
            (out / "metrics.jsonl").write_text("partial")
            self.assertEqual(recovery.restore(out, model, opt, scaler, {}, False), rows)
            self.assertEqual(scaler.get_scale(), 32)
            self.assertEqual(random.random(), rnd)
            self.assertTrue(torch.equal(torch.rand(3), rng))
            self.assertTrue((out / "learning.png").stat().st_size > 0)
            self.assertEqual(len((out / "metrics.jsonl").read_text().splitlines()), 4)
            for p, q in zip(
                expected,
                [p for p in model.parameters() if p.requires_grad],
                strict=True,
            ):
                self.assertTrue(torch.equal(p, q))
            for p, q in zip(moments, opt.state.values(), strict=True):
                self.assertTrue(torch.equal(p, q["exp_avg"]))
            with self.assertRaises(ValueError):
                recovery.restore(out, model, opt, scaler, {"bad": 1}, False)

    def test_bound_evidence(self):
        # Synthetic records in an ephemeral directory, never model scores.
        keys = sorted(gate.ids())
        rows = [dict(id=k, status=0, source="fixture", truncated=False,
                     missing_imports=[]) for k in keys]
        refs = dict.fromkeys(keys, 0)
        refs["HumanEval/32"] = 1
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "prefill"
            dest.mkdir()
            for k in keys:
                raw = dict(id=k, device="cuda", template="prefill", revision=gate.REV,
                           truncated=False, raw="fixture")
                p = dest / (k.replace("/", "-") + ".json")
                p.write_text(json.dumps(raw))
            def read(name):
                return json.loads((dest / name).read_text())
            report = dict(gate.summarize(rows, set(keys)), template="prefill",
                          nonce="fixture", revision=gate.REV,
                          evidence_sha256=gate.evidence("prefill", rows, refs, read))
            (dest / "scores.json").write_text(json.dumps(rows))
            (root / "references.json").write_text(json.dumps(refs))
            (root / "gate.json").write_text(json.dumps(report))
            with self.assertRaises(FileNotFoundError):
                gate.require(root, "fixture")
            (dest / "diagnostics.json").write_text(json.dumps(report))
            gate.require(root, "fixture")
            raw["raw"] = "changed"
            p.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, "evidence changed"):
                gate.require(root, "fixture")
            refs[keys[0]] = 1
            with self.assertRaisesRegex(ValueError, "reference"):
                gate.evidence("prefill", rows, refs, read)
            rows[0]["status"] = False
            with self.assertRaises(ValueError):
                gate.summarize(rows, set(keys))

    def test_pilot_partition(self):
        from partition import partition

        ids = json.loads(Path("logs/split.json").read_text())["ids"]
        rows = [{"task_id": i} for i in ids]
        expected = ids.copy()
        random.Random(12345).shuffle(expected)
        self.assertTrue({636, 857}.issubset(expected[:24]))
        self.assertFalse({679, 651}.intersection(expected[:24]))
        for seed in (17, 42, 91):
            train, held = partition(rows, seed)
            order = expected[24:]
            random.Random(seed).shuffle(order)
            self.assertEqual([r["task_id"] for r in held], expected[:24])
            self.assertEqual([r["task_id"] for r in train], order)
            self.assertFalse(set(order).intersection(expected[:24]))
        with self.assertRaises(ValueError):
            partition(rows[:-1] + rows[:1], 42)
