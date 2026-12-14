"""Post-hoc checks on new numeric inputs. No changes to training rewards."""

from tasks import check, PAIRS, EVAL

GRID = [(a, b) for a in range(50) for b in range(1, 21) if (a, b) not in PAIRS]


def oracle(a, b):
    return (a * a + b * b, b - a % b, 3 * min(a, b) + max(a, b), a // b + a % b)


def breakdown(rows):
    fail, wrong, drift, passed = 0, 0, 0, 0
    for idx, r in enumerate(rows):
        assert [oracle(a, b)[idx] for a, b in PAIRS] == EVAL[idx][1]
        expected = [oracle(a, b)[idx] for a, b in GRID]
        for sol in r["solutions"]:
            c = check(sol, PAIRS, EVAL[idx][1])
            if c is None:
                fail += 1
            elif not all(c):
                wrong += 1
            elif not all(check(sol, GRID, expected) or [False]):
                drift += 1
            else:
                passed += 1
    return fail, wrong, drift, passed
