"""Run only in a separate single-threaded Python interpreter, never in the training process."""

import os, sys, signal, time, mmap, io, contextlib, json, hashlib, pickletools, zlib, base64
from pathlib import Path
from decimal import Decimal, InvalidOperation
from collections import Counter

# Preload stdlib before the guest loses filesystem access.
import itertools, heapq, bisect, math, re, typing, collections, random, cmath, functools, operator, string, statistics, fractions, decimal, datetime, calendar, queue, copy, unicodedata, struct, codecs, array, enum, dataclasses
from sandbox_lock import lock


def cases(r):
    public = json.loads(r["public_test_cases"])
    private = r["private_test_cases"]
    try:
        hidden = json.loads(private)
    except json.JSONDecodeError:
        # Read the serialized JSON string as data. Never unpickle executable objects.
        buf = zlib.decompress(base64.b64decode(private))
        strings = []
        for op, v, _ in pickletools.genops(buf):
            if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8"):
                strings.append(v)
            elif op.name not in ("PROTO", "FRAME", "MEMOIZE", "STOP"):
                raise ValueError(op.name)
        if len(strings) != 1:
            raise ValueError("private case encoding")
        hidden = json.loads(strings[0])
    tests = public + hidden
    if (
        not public
        or not hidden
        or any(
            t["testtype"] != ("functional" if r["starter_code"] else "stdin")
            for t in tests
        )
    ):
        raise ValueError(r["question_id"])
    return tests


def matches(a, b):
    left, right = a.strip().split("\n"), b.strip().split("\n")
    if len(left) != len(right):
        return False
    for l, r in zip(left, right):
        if l.strip() == r.strip():
            continue
        try:
            if list(map(Decimal, l.split())) != list(map(Decimal, r.split())):
                return False
        except (InvalidOperation, ValueError):
            return False
    return True


class Capture(io.StringIO):
    def write(self, s):
        if self.tell() + len(s) > 16 * 1024**2:
            raise MemoryError()
        return super().write(s)


def execute(code, tests, fn):
    compiled = compile(code, "<answer>", "exec")
    if fn:
        scope = {
            "__name__": "__main__",
            **{k: getattr(typing, k) for k in typing.__all__},
        }
        with contextlib.redirect_stdout(Capture()):
            exec(compiled, scope)
            method = getattr(scope["Solution"](), fn)
            for t in tests:
                result = method(*(json.loads(x) for x in t["input"].splitlines()))
                if isinstance(result, tuple):
                    result = list(result)
                if result != json.loads(t["output"]):
                    return False
    else:
        for t in tests:
            sys.stdin = io.TextIOWrapper(
                io.BytesIO((t["input"].rstrip() + "\n").encode())
            )
            with contextlib.redirect_stdout(Capture()) as buf:
                try:
                    exec(compiled, {"__name__": "__main__"})
                except SystemExit:
                    pass
            if not matches(buf.getvalue(), t["output"]):
                return False
    return True


def check(code, tests, fn):
    with mmap.mmap(-1, 1) as result:
        pid = os.fork()
        if pid == 0:
            try:
                lock(False)
                result[0] = 2
                try:
                    ok = execute(code, tests, fn)
                    result[0] = 1 if ok else 3
                except SyntaxError:
                    result[0] = 4
                except ImportError:
                    result[0] = 5
                except MemoryError:
                    result[0] = 6
                except BaseException:
                    result[0] = 7
                os._exit(0)
            except BaseException:
                os._exit(81)
        until = time.monotonic() + 20
        while True:
            got, status = os.waitpid(pid, os.WNOHANG)
            if got:
                break
            if time.monotonic() > until:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
                return "timeout"
            time.sleep(0.004)
        rc = os.waitstatus_to_exitcode(status)
        if result[0] == 0:
            raise RuntimeError("Sandbox failed to initialize")
        if rc in (-signal.SIGXCPU, -signal.SIGKILL):
            return "timeout"
        if rc:
            return "runtime"
        return {
            1: "pass",
            2: "exit",
            3: "wrong",
            4: "syntax",
            5: "import",
            6: "memory",
            7: "runtime",
        }[result[0]]


from live_report import aggregate


def score(dest):
    manifest = json.loads(Path("../data/v6/manifest.json").read_text())
    rows = []
    with open("../data/v6/selected.jsonl") as f:
        for r in map(json.loads, f):
            key = r["question_id"]
            obj = json.loads((dest / (key + ".json")).read_text())
            if obj["id"] != key or obj["code"] != obj["raw"].split("```")[0].strip():
                raise ValueError(key)
            tests = cases(r)
            fn = (
                json.loads(r["metadata"]).get("func_name")
                if r["starter_code"]
                else None
            )
            if bool(fn) != bool(r["starter_code"]):
                raise ValueError(key)
            verdict = check(obj["code"], tests, fn)
            rows.append(
                dict(
                    id=key,
                    difficulty=r["difficulty"],
                    date=r["contest_date"],
                    tests=len(tests),
                    verdict=verdict,
                )
            )
    report = aggregate(rows, manifest)
    (dest / "scores.json").write_text(json.dumps(rows, indent=2))
    (dest / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    score(Path(sys.argv[1]))
