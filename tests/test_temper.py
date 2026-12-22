"""Local, deterministic checks. No model files or GPU required."""

import unittest
from collections import defaultdict
from types import SimpleNamespace

import torch
from trl import GRPOTrainer

from tasks import EVAL, TRAIN, grade, prompt
from temper import advantages, grpo_loss, pass_at


class Checks(unittest.TestCase):
    def test_oracles(self):
        formulas = [
            "(a+b-1)//b",
            "abs(a*a-b*b)",
            "(a+b)//b*b",
            "abs(a-b)",
            "2*max(a,b)-min(a,b)",
            "(a+b)//2",
            "((a+b-1)//b)*b",
            "(a-b)**2",
            "a*a+b*b",
            "b-a%b",
            "3*min(a,b)+max(a,b)",
            "a//b+a%b",
        ]
        for t, formula in zip(TRAIN + EVAL, formulas, strict=True):
            self.assertTrue(all(grade("def f(a, b): return " + formula, t)), t)

    def test_restrictions(self):
        for code in [
            "import math",
            "def g(a,b): return abs(a-b)",
            'def f(a,b): return open("file")',
            "def f(a,b): return 2**99999",
            "def f(a,b): return 1//0",
            "while True: pass",
        ]:
            self.assertFalse(any(grade(code, TRAIN[3])))

    def test_visible_only(self):
        self.assertNotIn("Example:", prompt(TRAIN[0])[1]["content"])
        self.assertIn("Example:", prompt(TRAIN[0], True)[1]["content"])
        row = grade("def f(a,b): return 1", TRAIN[0])
        self.assertTrue(row[0])
        self.assertFalse(all(row))

    def test_pass_at(self):
        self.assertEqual(pass_at(4, 1, 1), 0.25)
        self.assertEqual(pass_at(4, 1, 4), 1)
        self.assertEqual(pass_at(4, 0, 4), 0)

    def test_constant(self):
        self.assertTrue(torch.equal(advantages(torch.ones(4)), torch.zeros(4)))

    def test_reference_loss_and_gradient(self):
        self.compare(0.0)

    def test_kl_and_clipping(self):
        self.compare(0.15)

    def test_group_scaling(self):
        import inspect, textwrap
        from importlib.metadata import version

        self.assertEqual(version("trl"), "0.24.0")
        src = inspect.getsource(GRPOTrainer._generate_and_score_completions)
        segment = src[
            src.index("        mean_grouped_rewards = rewards.view") : src.index(
                "        # Slice to keep only the local part"
            )
        ]
        r = torch.tensor(
            [[0.0, 1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0]]
        )
        ctx = dict(
            self=SimpleNamespace(num_generations=4, scale_rewards="group"),
            rewards=r.flatten(),
            torch=torch,
        )
        exec(textwrap.dedent(segment), ctx)
        torch.testing.assert_close(advantages(r), ctx["advantages"].view_as(r))

    def compare(self, beta):
        # Inject synthetic token log probabilities into TRL's actual loss.
        # The harness stubs out generation, metrics transport and forward pass only.
        x = torch.tensor(
            [
                [-1.0, -2.0, -1.0],
                [-2.0, -2.0, -1.0],
                [-3.0, -1.0, -1.0],
                [-1.0, -1.0, -2.0],
            ],
            requires_grad=True,
        )
        old = x.detach() + torch.tensor(
            [[-0.5, 0.1, 0.1], [0.6, -0.1, 0.0], [0.0, 0.3, -0.1], [0.1, -0.1, 0.3]]
        )
        mask = torch.tensor([[1, 1, 0], [1, 1, 1], [1, 0, 0], [1, 1, 1]])
        adv = advantages(torch.tensor([1.0, 0.0, 0.0, 1.0]))
        stub = SimpleNamespace(
            model=SimpleNamespace(training=True),
            _get_per_token_logps_and_entropies=lambda *a, **kw: (
                x,
                torch.zeros_like(x),
            ),
            top_entropy_quantile=1.0,
            beta=beta,
            importance_sampling_level="token",
            epsilon_low=0.2,
            epsilon_high=0.2,
            args=SimpleNamespace(delta=None),
            use_vllm=False,
            loss_type="grpo",
            current_gradient_accumulation_steps=1,
            accelerator=SimpleNamespace(gather=lambda t: t),
            _metrics={"train": defaultdict(list)},
        )
        data = dict(
            prompt_ids=mask[:, :1],
            prompt_mask=mask[:, :1],
            completion_ids=mask,
            completion_mask=mask,
            old_per_token_logps=old,
            advantages=adv,
        )
        ref = old + 0.12
        data["ref_per_token_logps"] = ref
        target = GRPOTrainer._compute_loss(stub, stub.model, data)
        result = grpo_loss(x, old, adv, mask, ref=ref, beta=beta)
        torch.testing.assert_close(result, target, atol=1e-7, rtol=1e-6)
        (dx,) = torch.autograd.grad(result, x)
        (expected,) = torch.autograd.grad(target, x)
        torch.testing.assert_close(dx, expected, atol=1e-7, rtol=1e-6)
        self.assertTrue(dx.abs().sum() > 0)
        self.assertEqual(float(dx[0, 2]), 0)
        if beta == 0:
            self.assertEqual(float(dx[0, 0]), 0)
            self.assertEqual(float(dx[1, 0]), 0)


class Direction(unittest.TestCase):
    def test_fresh_policy(self):
        # A descent step increases the preferred answer's log probability.
        cur = torch.tensor([[-1., -2.], [-1., -2.]], requires_grad=True)
        mask = torch.tensor([[1., 0.], [1., 1.]])
        adv = advantages(torch.tensor([1., 0.]))
        loss = grpo_loss(cur, cur.detach(), adv, mask, ref=cur.detach(), beta=.04)
        (grad,) = torch.autograd.grad(loss, cur)
        self.assertLess(float(grad[0, 0]), 0)
        self.assertEqual(float(grad[0, 1]), 0)
        self.assertTrue((grad[1] > 0).all())


if __name__ == "__main__":
    unittest.main()
