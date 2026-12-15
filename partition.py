"""Fixed internal MBPP validation set shared by the pilot and comparison."""
import random


def partition(rows, seed):
    pool = list(rows)
    if len(pool) != 207 or len({r["task_id"] for r in pool}) != 207:
        raise ValueError("Expected 207 unique screened MBPP tasks")
    random.Random(12345).shuffle(pool)
    train, held = pool[24:], pool[:24]
    random.Random(seed).shuffle(train)
    return train, held


def comparison_partition(rows, seed):
    """Preserve the original pilot ordering, then screen against internal validation."""
    from prepare import gram
    import ast

    train, held = partition(rows, seed)
    def assertions(row):
        return {ast.dump(ast.parse(t)) for t in row["test_list"]}

    excluded = set()
    for r in train:
        a = gram(r["text"])
        for h in held:
            b = gram(h["text"])
            if (r["name"] == h["name"] or len(a & b) >= 0.5 * len(a | b)
                    or assertions(r) & assertions(h)):
                excluded.add(r["task_id"])
                break
    if excluded != {713, 840, 864, 880, 892, 965}:
        raise ValueError("Internal overlap audit drift")
    return [r for r in train if r["task_id"] not in excluded], held
