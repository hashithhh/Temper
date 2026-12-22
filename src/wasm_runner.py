"""CPython WASI, no preopened directories, inherited environment or sockets."""

import atexit, time

atexit.register(time.sleep, 0.4)
import wasmtime as w
import os

os.environ.setdefault("RAYON_NUM_THREADS", "2")
cfg = w.Config()
cfg.consume_fuel = True
cfg.epoch_interruption = True
cfg.cranelift_opt_level = "none"
engine = w.Engine(cfg)
module = w.Module.from_file(engine, "../data/py.wasm")
link = w.Linker(engine)
link.define_wasi()


def execute(source):
    out, err = bytearray(), bytearray()

    def sink(dest, data):
        if len(dest) < 2000000:
            dest.extend(data[: 2000000 - len(dest)])
        return len(data)

    wasi = w.WasiConfig()
    wasi.argv = ["python", "-I", "-S", "-c", source]
    wasi.stdout_custom = lambda d: sink(out, d)
    wasi.stderr_custom = lambda d: sink(err, d)
    with w.Store(engine) as store:
        store.set_limits(memory_size=128 * 1024 * 1024)
        store.set_fuel(1_500_000_000)
        import threading

        store.set_epoch_deadline(1)
        timer = threading.Timer(10, engine.increment_epoch)
        timer.start()
        store.set_wasi(wasi)
        try:
            inst = link.instantiate(store, module)
            inst.exports(store)["_start"](store)
        except w.ExitTrap as exc:
            if exc.code:
                raise ValueError(err.decode(errors="replace")[-300:])
        except w.Trap as exc:
            raise ValueError(str(exc)[-200:])
        finally:
            timer.cancel()
    return out.decode()


if __name__ == "__main__":
    print(execute("import math, json,typing;print(math.sqrt(16))"))
