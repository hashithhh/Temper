"""Shared Linux syscall and resource restrictions for isolated workers."""

import ctypes as C, errno, resource, os, socket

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
