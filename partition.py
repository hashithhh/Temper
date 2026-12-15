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
