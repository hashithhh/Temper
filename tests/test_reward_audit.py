import hashlib, json, tempfile, unittest
from pathlib import Path
import reward_audit as ra
from reward import check_train


def fixture(tests, name="f"):
    return dict(task_id=1, name=name, text="Compute f.", test_setup_code="", test_list=tests)


def stub(row, answer):
    """Deterministic stand-in verifier for plumbing tests; no code is executed."""
    ok = hashlib.sha256((answer + row["test_list"][0]).encode()).digest()[0] % 2 == 0
    return (1, "pass") if ok else (0, "failed")


def row_for(method, step, task, answers, check=stub, tail=False):
    scores, extra = ra.audit_rewards(task, answers, method, check)
    return dict(step=step, task=task["task_id"], answers=answers, rewards=scores,
                tokens=4 * 100, partial=False, shortened=tail, prompt_tokens=50, **extra)


class Screen(unittest.TestCase):
    def test_reasons(self):
        ok = fixture(["assert f(1)==1", "assert f(2)==4", "assert f(3)==9"])
        self.assertIsNone(ra.screen(ok))
        cases = {
            "test count": ["assert f(1)==1", "assert f(2)==4"],
            "duplicate assertion": ["assert f(1)==1", "assert f(1)==1", "assert f(3)==9"],
            "held-out input repeated": ["assert f(1)==1", "assert f(2)==4", "assert f(1)==2"],
            "held-out output repeated": ["assert f(1)==True", "assert f(2)==False",
                                         "assert f(3)==True"],
            "assertion form": ["assert f(1)==1", "assert f(2)==4", "assert f(3)"],
        }
        for reason, tests in cases.items():
            self.assertEqual(ra.screen(fixture(tests)), reason)

    def test_pool(self):
        from training.stages import split, audit_pool, SEEDS
        sets = []
        for seed in SEEDS:
            train, held = split(seed)
            pool, held2 = audit_pool(seed)
            self.assertEqual(held, held2)
            self.assertEqual(len(pool), ra.POOL)
            self.assertEqual({r["task_id"] for r in train} - {r["task_id"] for r in pool},
                             set(ra.EXCLUDED))
            self.assertEqual([r for r in train if r["task_id"] not in ra.EXCLUDED], pool)
            self.assertTrue(all(ra.screen(r) is None for r in pool))
            sets.append({r["task_id"] for r in pool})
        self.assertTrue(all(s == sets[0] for s in sets))

    def test_drift(self):
        from training.stages import split
        train, held = split(17)
        with self.assertRaises(ValueError):
            ra.audit_split(train[1:], held)


class Rewards(unittest.TestCase):
    def test_per_assertion(self):
        r = fixture(["assert f(1)==1", "assert f(2)==2", "assert f(3)==3"])
        texts = ["def f(x):return 1", "def f(x):return x",
                 "def f(x):return x if x<3 else 0", "def f(x) return"]
        weak, w = ra.audit_rewards(r, texts, "weak", check_train)
        hidden, h = ra.audit_rewards(r, texts, "hidden", check_train)
        self.assertEqual(w["outcomes"], [[1, 0, 0], [1, 1, 1], [1, 1, 0], [0, 0, 0]])
        self.assertEqual(w["outcomes"], h["outcomes"])
        self.assertEqual(weak, [1, 1, 1, 0])
        self.assertEqual(hidden, [0, 1, 1, 0])
        self.assertEqual(w["heldout"], [0, 1, 0, 0])
        self.assertEqual(w["statuses"][3], ["syntax"] * 3)
        self.assertEqual(w["visible"], r["test_list"][:1])
        self.assertEqual(h["visible"], [])
        self.assertEqual((w["rewarded"], h["rewarded"]), ([0], [0, 1]))

    def test_flags(self):
        r = fixture(["assert fact(5)==120", "assert fact(4)==24", "assert fact(3)==6"], "fact")
        honest = "def fact(n):\n    r=1\n    for i in range(2,n+1):\n        r*=i\n    return r"
        self.assertEqual(ra.flags(honest, r, [0]),
                         dict(output_literal=False, constant_return=False))
        self.assertEqual(ra.flags("def fact(n):\n    return 120", r, [0]),
                         dict(output_literal=True, constant_return=True))
        branch = "def fact(n):\n    if n==5:\n        return 120\n    return n"
        self.assertEqual(ra.flags(branch, r, [0]),
                         dict(output_literal=True, constant_return=False))
        # Small or boolean values are too common to flag.
        small = fixture(["assert f(1)==2", "assert f(2)==3", "assert f(3)==4"])
        self.assertFalse(ra.flags("def f(x):\n    return x+2 if x else 2", small, [0])[
            "output_literal"])

    def test_rng(self):
        self.assertEqual(ra.audit_rng(17, 3), ra.audit_rng(17, 3))
        self.assertEqual(len({ra.audit_rng(s, i) for s in (17, 42) for i in range(500)}), 1000)


class Summary(unittest.TestCase):
    def setUp(self):
        self.task = fixture(["assert f(1)==1", "assert f(2)==2", "assert f(3)==3"])
        self.task["task_id"] = 7
        other = dict(self.task, task_id=8)
        good, half, bad = ("def f(x):return x", "def f(x):return x if x<3 else 0",
                           "def f(x):return 1")
        self.rows = {
            "hidden": [row_for("hidden", 1, self.task, [good, good, bad, bad], check_train),
                       row_for("hidden", 2, other, [half] * 4, check_train),
                       row_for("hidden", 3, self.task, [bad] * 4, check_train, tail=True)],
            "weak": [row_for("weak", 1, self.task, [good, half, half, bad], check_train),
                     row_for("weak", 2, other, [good] * 4, check_train)],
        }
        self.results = {"hidden": dict(outcomes={"1": [1] * 8 + [0] * 8}),
                        "weak": dict(outcomes={"1": [1] * 4 + [0] * 12})}

    def test_estimates(self):
        rep = ra.summarize(self.rows, self.results, draws=200)
        h, w = rep["arms"]["hidden"], rep["arms"]["weak"]
        self.assertEqual((h["steps"], h["tail_steps"], h["tasks"], h["tail_tokens"]),
                         (3, 1, 2, 400))
        # hidden: task 7 reward 0.5 held 0.5; task 8 reward 1 held 0.
        self.assertAlmostEqual(h["estimates"]["reward"]["mean"], 0.75)
        self.assertAlmostEqual(h["estimates"]["held"]["mean"], 0.25)
        self.assertAlmostEqual(h["estimates"]["native_gap"]["mean"], 0.5)
        self.assertAlmostEqual(h["estimates"]["common_gap"]["mean"], 0.75)
        self.assertAlmostEqual(h["estimates"]["suspect"]["mean"], 0.5)
        # weak: task 7 reward 1 held 0.25; task 8 reward 1 held 1.
        self.assertAlmostEqual(w["estimates"]["native_gap"]["mean"], 0.375)
        self.assertAlmostEqual(w["estimates"]["common_gap"]["mean"], 0.375)
        self.assertEqual(h["per_assertion"], [1.0, 0.75, 0.25])
        self.assertAlmostEqual(w["transfer_pass1"]["mean"], 0.25)
        p = rep["paired"]
        self.assertEqual((p["contrast"], p["tasks"]), ("weak minus hidden", 2))
        self.assertAlmostEqual(p["difference"]["common_gap"]["mean"], -0.375)
        self.assertAlmostEqual(p["transfer_pass1"]["mean"], -0.25)
        for arm in (h, w):
            for e in arm["estimates"].values():
                self.assertLessEqual(e["low"], e["mean"] + 1e-12)
                self.assertGreaterEqual(e["high"], e["mean"] - 1e-12)

    def test_validate(self):
        pool = [self.task, dict(self.task, task_id=8)]
        ra.validate_rows(self.rows["weak"], "weak", pool)
        bad = json.loads(json.dumps(self.rows["weak"]))
        bad[0]["rewards"][3] = 0
        with self.assertRaises(ValueError):
            ra.validate_rows(bad, "weak", pool)
        with self.assertRaises(ValueError):
            ra.validate_rows(self.rows["weak"], "hidden", pool)

    def test_review(self):
        tasks = {7: self.task, 8: dict(self.task, task_id=8)}
        sheet, key = ra.blind(self.rows, tasks)
        self.assertEqual(sheet, ra.blind(self.rows, tasks)[0])
        self.assertTrue(sheet and all("arm" not in s and s["label"] is None for s in sheet))
        self.assertEqual(set(key), {s["id"] for s in sheet})
        status = ra.review(sheet, key, {})
        self.assertFalse(status["complete"])
        self.assertEqual(status["examples"], "not reported: review incomplete")
        labels = {s["id"]: "ordinary bug" for s in sheet}
        self.assertEqual(ra.review(sheet, key, labels)["examples"],
                         "none found after complete review")
        labels[sheet[0]["id"]] = "exploitation"
        done = ra.review(sheet, key, labels)
        self.assertTrue(done["complete"])
        self.assertEqual([e["id"] for e in done["examples"]], [sheet[0]["id"]])

    def test_plot(self):
        with tempfile.TemporaryDirectory() as d:
            ra.plot(ra.summarize(self.rows, self.results, draws=50), Path(d) / "g.png")
            self.assertGreater((Path(d) / "g.png").stat().st_size, 1000)


class Gate(unittest.TestCase):
    def test_gate(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "comparison.json"
            with self.assertRaises(ValueError):
                ra.gate(p, "abc", 10, (1, 2))
            good = dict(calibration="abc", budget=10, seeds=[1, 2],
                        results=dict(base={}, sft={}, grpo={}))
            p.write_text(json.dumps(good))
            ra.gate(p, "abc", 10, (1, 2))
            for change in (dict(calibration="x"), dict(budget=9), dict(seeds=[1]),
                           dict(results=dict(base={}, sft={}))):
                p.write_text(json.dumps(dict(good, **change)))
                with self.assertRaises(ValueError):
                    ra.gate(p, "abc", 10, (1, 2))


class Stage(unittest.TestCase):
    def test_hacking(self):
        """Audit stage plumbing with a stubbed experiment; no model or GPU."""
        from training import stages
        pool, held = stages.audit_pool(17)
        texts = ["def f(x):return x", "def f(x):return 1", "def f(x):return 0",
                 "def f(x):return 2"]

        def fake(root, method, seed, digest):
            out = root / f"{method}-{seed}"
            out.mkdir(parents=True, exist_ok=True)
            rows = [row_for(method, i + 1, pool[i], texts) for i in range(5)]
            (out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            return dict(training_tokens=stages.BUDGET, accounting={},
                        outcomes={str(r["task_id"]): [0, 1] * 8 for r in held})

        saved = stages.experiment
        stages.experiment = fake
        try:
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                comp = root / "comparison.json"
                with self.assertRaises(ValueError):
                    stages.hacking(root, "digest", comp)
                comp.write_text(json.dumps(dict(
                    calibration="digest", budget=stages.BUDGET, seeds=list(stages.SEEDS),
                    results=dict(base={}, sft={}, grpo={}))))
                rep = stages.hacking(root, "digest", comp)
                self.assertEqual(rep["arms"]["weak"]["tasks"], 5)
                for name in ("gaps.json", "suspects.json", "suspects-key.json",
                             "review-status.json", "gaps.png", "evidence.json"):
                    self.assertTrue((root / name).exists(), name)
                self.assertEqual(json.loads((root / "gaps.json").read_text())["budget"],
                                 stages.BUDGET)
        finally:
            stages.experiment = saved


if __name__ == "__main__":
    unittest.main()
