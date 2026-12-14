"""Linux-only, single-threaded EvalPlus worker. No generated code in the parent."""

import os

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"
import ctypes as C, errno, resource, signal, time, contextlib, copy, sys, socket, json, gzip, ast, hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import types

# The unused EvalPerf data loader pulls in threaded Arrow. Keep the fork parent single threaded.
if "datasets" not in sys.modules:
    sys.modules["datasets"] = types.SimpleNamespace(load_dataset=None)
from evalplus.data.mbpp import mbpp_deserialize_inputs
from evalplus.sanitize import sanitize
import evalplus.eval as ep
from evalplus.eval._special_oracle import MBPP_OUTPUT_NOT_NONE_TASKS
import itertools, heapq, bisect, math, re, typing, collections, random, cmath, functools, operator, string, statistics, fractions, decimal, datetime, calendar, queue, copy, unicodedata, base64, struct, codecs, encodings.rot_13, encodings.ascii, encodings.utf_8, encodings.unicode_escape

np.allclose([1.0], [1.0])
HEAVY = {
    "HumanEval/15",
    "HumanEval/130",
    "HumanEval/139",
    "Mbpp/255",
    "Mbpp/271",
    "Mbpp/392",
    "Mbpp/599",
    "Mbpp/603",
}
lib = C.CDLL("libseccomp.so.2")
lib.seccomp_init.restype = C.c_void_p


def lock(heavy):
    resource.setrlimit(resource.RLIMIT_CPU, (180, 181) if heavy else (8, 9))
    resource.setrlimit(resource.RLIMIT_AS, (4096 << 20, 4096 << 20))
    os.environ.clear()
    os.closerange(0, 1048576)
    ctx = C.c_void_p(lib.seccomp_init(0x50000 | errno.EPERM))
    if not ctx:
        os._exit(81)
    for call in "exit exit_group brk mmap munmap mremap mprotect madvise futex clock_gettime clock_getres gettimeofday time getpid gettid getrandom rt_sigaction rt_sigreturn rt_sigprocmask sigaltstack setitimer getitimer sched_yield restart_syscall".split():
        num = lib.seccomp_syscall_resolve_name(call.encode())
        if num >= 0 and lib.seccomp_rule_add(ctx, 0x7FFF0000, num, 0) != 0:
            os._exit(81)
    if lib.seccomp_load(ctx) != 0:
        os._exit(81)
    for op in (lambda: os.open("/etc/hostname", os.O_RDONLY), lambda: socket.socket()):
        try:
            op()
        except PermissionError:
            continue
        os._exit(81)


def suite():
    for f in ("h", "m"):
        with gzip.open("../data/" + f + ".gz") as stream:
            for r in map(json.loads, stream):
                if f == "m":
                    for t in ("base_input", "plus_input"):
                        r[t] = mbpp_deserialize_inputs(r["task_id"], r[t])
                yield r


def worker(r, src):
    lock(bool(r and r["task_id"] in HEAVY))
    if r is None:
        os._exit(0)
    key = r["entry_point"]
    inputs = list(r["base_input"]) + list(r["plus_input"])
    code = r["prompt"] + r["canonical_solution"]
    ns = {}
    exec(code, ns)
    exp = [ns[key](*args) for args in copy.deepcopy(inputs)]
    if key in MBPP_OUTPUT_NOT_NONE_TASKS:
        exp = [x is not None for x in exp]
    if src is None:
        src = code
    # Preserve EvalPlus oracle and signal timeout. Kernel limits replace tempdir and Python guard.
    ep.create_tempdir = contextlib.nullcontext
    ep.reliability_guard = lambda **kw: None
    ep.query_maximum_memory_bytes = lambda: 4096 << 20
    status = SimpleNamespace(value=-1)
    progress = SimpleNamespace(value=0)
    details = [False] * len(inputs)
    ep.unsafe_execute(
        "mbpp" if r["task_id"].startswith("Mbpp") else "humaneval",
        key,
        src,
        inputs,
        exp,
        [30.0 if r["task_id"] in HEAVY else 10.0] * len(inputs),
        r["atol"],
        True,
        status,
        details,
        progress,
    )
    os._exit(76 if status.value == ep._SUCCESS and all(details) else 1)


def run(r=None, src=None):
    pid = os.fork()
    if pid == 0:
        try:
            worker(r, src)
        except MemoryError:
            os._exit(84)
        except ImportError:
            os._exit(85)
        except BaseException:
            os._exit(82)
        os._exit(83)
    start = time.monotonic()
    while True:
        got, status = os.waitpid(pid, os.WNOHANG)
        if got:
            result = os.waitstatus_to_exitcode(status)
            if r is None:
                return result
            return 0 if result == 76 else (1 if result == 0 else result)
        if time.monotonic() - start > (300 if r and r["task_id"] in HEAVY else 20):
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            return -9
        time.sleep(0.005)


if __name__ == "__main__":
    code = run()
    print("sandbox", code, flush=True)
    if code:
        raise RuntimeError("Sandbox unavailable. Refusing execution.")
    for r in suite():
        print(r["task_id"], run(r), flush=True)
