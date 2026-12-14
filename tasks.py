"""Small original tasks. Each row supplies the spec, input pairs and expected outputs."""

import ast
import operator
import re

PAIRS = [(2, 3), (5, 2), (0, 4), (3, 3), (17, 5), (10, 1)]
TRAIN = [
    ("Return the ceiling of a divided by b as an integer.", [1, 3, 0, 1, 4, 10]),
    (
        "Return the absolute difference of the squares of a and b.",
        [5, 21, 16, 0, 264, 99],
    ),
    (
        "Return the sum of a and b rounded down to the nearest multiple of b.",
        [3, 6, 4, 6, 20, 11],
    ),
    ("Return the nonnegative difference between a and b.", [1, 3, 4, 0, 12, 9]),
    ("Return twice the larger number minus the smaller number.", [4, 8, 8, 3, 29, 19]),
    ("Return the integer part of the average of a and b.", [2, 3, 2, 3, 11, 5]),
    (
        "Return the smallest multiple of b greater than or equal to a.",
        [3, 6, 0, 3, 20, 10],
    ),
    ("Return the square of the difference between a and b.", [1, 9, 16, 0, 144, 81]),
]
EVAL = [
    ("Return the sum of the squares of a and b.", [13, 29, 16, 18, 314, 101]),
    (
        "Return the distance from a to the next strictly larger multiple of b.",
        [1, 1, 4, 3, 3, 1],
    ),
    (
        "Return three times the smaller number plus the larger number.",
        [9, 11, 4, 12, 32, 13],
    ),
    (
        "Return the quotient plus the remainder of integer division of a by b.",
        [2, 3, 0, 1, 5, 10],
    ),
]
# Adapted from Coding-RL's fenced completion handling (see LICENSE).
FENCE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def prompt(spec, expose=False):
    text, targets = spec
    user = (
        text + " Inputs are integers with a >= 0 and b > 0. "
        "Define def f(a, b): with only one return statement. Use only a, b, "
        "integer constants, +, -, *, //, %, **2, abs, min, max. No imports."
    )
    if expose:
        user += f" Example: f(2, 3) == {targets[0]}."
    return [
        {
            "role": "system",
            "content": "Write only the requested Python function. No explanation.",
        },
        {"role": "user", "content": user},
    ]


def value(n, env):
    if isinstance(n, ast.Constant) and type(n.value) is int:
        v = n.value
    elif isinstance(n, ast.Name):
        v = env[n.id]
    elif isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
        v = value(n.operand, env) * (-1 if isinstance(n.op, ast.USub) else 1)
    elif isinstance(n, ast.BinOp) and type(n.op) in OPS:
        x, y = value(n.left, env), value(n.right, env)
        if isinstance(n.op, ast.Pow) and y != 2:
            raise ValueError
        v = OPS[type(n.op)](x, y)
    elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
        fn = {"abs": abs, "min": min, "max": max}[n.func.id]
        v = fn(*(value(x, env) for x in n.args))
    else:
        raise ValueError
    if abs(v) > 10**9:
        raise ValueError
    return v


def parse_return(text):
    """Interpret a bounded arithmetic AST. Never import, compile or run a completion."""
    if len(text) > 1500:
        return None
    try:
        m = FENCE.search(text)
        tree = ast.parse((m.group(1) if m else text).strip())
        (fn,) = tree.body
        if (
            not isinstance(fn, ast.FunctionDef)
            or fn.name != "f"
            or fn.decorator_list
            or fn.returns
            or ast.unparse(fn.args) != "a, b"
            or len(list(ast.walk(fn))) > 80
        ):
            raise ValueError
        (ret,) = fn.body
        if not isinstance(ret, ast.Return):
            raise ValueError
        return ret.value
    except (
        ValueError,
        TypeError,
        KeyError,
        RecursionError,
        ArithmeticError,
        SyntaxError,
    ):
        return None


def check(text, pairs, targets):
    node = parse_return(text)
    if node is None:
        return None
    try:
        return [
            value(node, dict(a=a, b=b)) == target
            for (a, b), target in zip(pairs, targets, strict=True)
        ]
    except (ValueError, TypeError, KeyError, RecursionError, ArithmeticError):
        return None


def grade(text, task):
    return check(text, PAIRS, task[1]) or [False] * len(PAIRS)
