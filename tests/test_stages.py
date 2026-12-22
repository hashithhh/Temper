import unittest, tempfile, zipfile, ast
from training.stages import *


class Stages(unittest.TestCase):
    def test_budget(self):
        for n in range(1, BUDGET + 1):
            size, limit = quota(n)
            self.assertTrue(0 < size * limit <= n and limit <= CAP)
        self.assertEqual(len(set(SEEDS)), 3)

    def test_split(self):
        held = []
        for s in SEEDS:
            a, b = split(s)
            self.assertEqual(len(a), 177)
            self.assertFalse({r["name"] for r in a} & {r["name"] for r in b})
            self.assertFalse({r["task_id"] for r in a} & {r["task_id"] for r in b})
            held.append([r["task_id"] for r in b])
        self.assertEqual(held[0], held[-1])

    def test_blocked(self):
        with tempfile.TemporaryDirectory() as d:
            z = Path(d) / "bad.zip"
            with zipfile.ZipFile(z, "w"):
                pass
            with self.assertRaises(ValueError):
                calibration(z)

    def test_gradients(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM

        torch.set_num_threads(1)
        m = get_peft_model(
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
        ).eval()
        opt = torch.optim.AdamW(m.parameters())
        scaler = torch.amp.GradScaler("cpu")
        for method in ["sft", "grpo"]:
            for scores, expected in [([0] * 4, False), ([1, 0, 1, 0], True)]:
                result = update(
                    m,
                    opt,
                    scaler,
                    torch.randint(0, 24, (4, 6)),
                    3,
                    torch.ones(4, 3),
                    scores,
                    method,
                )
                self.assertEqual(result["updated"], expected)

    def test_embedded(self):
        import nbformat

        for f in Path("notebooks").glob("0[3-6]*ipynb"):
            n = nbformat.read(f, as_version=4)
            nbformat.validate(n)
            src = ast.literal_eval(ast.parse(n.cells[1].source).body[0].value)
            for k, v in src.items():
                self.assertEqual(Path(k).read_text(), v)


class Audit(unittest.TestCase):
    def test_gap(self):
        r = dict(
            name="f",
            test_setup_code="",
            test_list=["assert f(1)==1", "assert f(2)==2", "assert f(3)==3"],
        )
        texts = ["def f(x):return 1", "def f(x):return x"]
        weak, extra = rewards(r, texts, "weak")
        self.assertEqual(weak, [1, 1])
        self.assertEqual(rewards(r, texts, "hidden")[0], [0, 1])
        report = gap_report(
            [dict(step=1, task="fixture", rewards=weak, answers=texts, **extra)]
        )
        self.assertEqual(report["gap"], 0.5)
        self.assertEqual(report["suspects"][0]["answer"], texts[0])


class Scale(unittest.TestCase):
    def test_policy(self):
        with self.assertRaises(MemoryError):
            capacity(3, 4)
        capacity(5, 4)
        data = dict(
            calibration="a",
            seeds=SEEDS,
            budget=BUDGET,
            results={
                m: {k: dict(mean=0.2) for k in ("1", "16")} for m in ["sft", "grpo"]
            },
        )
        self.assertEqual(winner(data, "a"), "sft")
        data["results"]["grpo"]["16"]["mean"] = 0.3
        self.assertEqual(winner(data, "a"), "grpo")
        with self.assertRaises(ValueError):
            winner(data, "b")


class Profile(unittest.TestCase):
    def test_timing(self):
        row = dict(
            updated=True,
            rollout_s=2,
            score_s=1,
            update_s=1,
            tokens=12,
            peak_vram_bytes=1,
        )
        got = timing(row)
        self.assertEqual(got["generation_tokens_per_second"], 6)
        self.assertEqual(got["step_tokens_per_second"], 3)
        self.assertEqual(got["rollout_fraction"], 0.5)
        self.assertEqual(got["update_fraction"], 0.25)
        with self.assertRaises(ValueError):
            timing(dict(row, updated=False))

    def test_trace(self):
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as prof:
            with torch.profiler.record_function("policy_update"):
                torch.ones(3).sum()
        self.assertIn("policy_update", [x.key for x in prof.key_averages()])

class Accounting(unittest.TestCase):
    def test_accounting(self):
        train = [{"task_id": 8}]
        row = dict(step=1,task=8,token_counts=[2,2,2,2],rewards=[0,0,0,1],
                   answers=[""]*4,optimized=2,untrained=6,updated=True,overflow=False,
                   tokens=8,limit=2,partial=False,shortened=True,truncated=4,
                   rollout_s=1,score_s=1,update_s=1,peak_vram_bytes=1)
        self.assertEqual(account([row], "sft", train, 8)["optimized"], 2)
        with self.assertRaises(ValueError):
            account([row], "grpo", train, 8)
        row.update(optimized=8, untrained=0)
        self.assertEqual(account([row],"grpo",train,8)["untrained"], 0)
        with self.assertRaises(ValueError):
            account([row],"grpo",train,9)
        with self.assertRaises(ValueError):
            account([row],"grpo",[{"task_id":9}],8)
