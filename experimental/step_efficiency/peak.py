#!/usr/bin/env python3
"""The card's own rates, for `efficiency.py` to hold the rows to: `Dgemm` at
four cubes, a device to device copy, and a pinned copy each way, by ctypes
over the vendor's BLAS and runtime. Run it under the card's lock, in the
session of the step's run:

    with_gpu_card cuda python3 peak.py cuda out.json

A rate is the best of REPS synced repeats after one unmeasured call. Standard
library only.
"""

from __future__ import annotations

import ctypes as C
import json
import os
import sys
import time
from pathlib import Path

# The tree's own setting (docs/gpu_layer.md, "The runtime"), read when the
# library loads: without it hipBLAS picks other kernels than the step runs.
os.environ["ROCBLAS_USE_HIPBLASLT"] = "0"
REPS = 3
CUBES = (512, 1024, 2048, 4096)
COPY = 1 << 30
LIBS = {
    "cuda": ("libcudart.so", "libcublas.so", "cuda", "cublasDgemm_v2", (0, 1)),
    "hip": ("libamdhip64.so", "libhipblas.so", "hip", "hipblasDgemm", (111, 112)),
}


def main(card: str, out: str) -> None:
    runtime, blas, prefix, dgemm, (no, trans) = LIBS[card]
    rt, bl = C.CDLL(runtime), C.CDLL(blas)

    def ok(status: int) -> None:
        if status:
            sys.exit(f"a {card} call failed: {status}")

    def call(name: str, *args) -> None:
        ok(getattr(rt, prefix + name)(*args))

    def device(size: int) -> C.c_void_p:
        p = C.c_void_p()
        call("Malloc", C.byref(p), C.c_size_t(size))
        return p

    def best(work) -> float:
        work()
        call("DeviceSynchronize")
        took = []
        for _ in range(REPS):
            t = time.perf_counter()
            work()
            call("DeviceSynchronize")
            took.append(time.perf_counter() - t)
        return min(took)

    handle = C.c_void_p()
    create = "cublasCreate_v2" if card == "cuda" else "hipblasCreate"
    ok(getattr(bl, create)(C.byref(handle)))
    top = 8 * CUBES[-1] ** 2
    a, b, c = device(top), device(top), device(top)
    for p in (a, b, c):
        call("Memset", p, 0, C.c_size_t(top))
    one, zero = C.c_double(1.0), C.c_double(0.0)
    got = {"card": card, "dgemm_gflops": {}}
    for op, name in ((no, "NN"), (trans, "TN")):
        for n in CUBES:

            def work(n=n, op=op) -> None:
                args = (n, n, n, C.byref(one), a, n, b, n, C.byref(zero), c, n)
                ok(getattr(bl, dgemm)(handle, op, no, *args))

            got["dgemm_gflops"][f"{name} {n}"] = 2 * n**3 / best(work) * 1e-9
    for p in (a, b, c):
        call("Free", p)
    a, b, host = device(COPY), device(COPY), C.c_void_p()
    pinned = "MallocHost" if card == "cuda" else "HostMalloc"
    flags = () if card == "cuda" else (0,)
    call(pinned, C.byref(host), C.c_size_t(COPY), *flags)
    C.memset(host, 0, COPY)
    # The runtime's kinds: 1 up, 2 down, 3 on the device. A device copy's
    # rate counts the bytes read and written both.
    for name, to, src, kind, sides in (
        ("up_gbs", a, host, 1, 1),
        ("down_gbs", host, a, 2, 1),
        ("device_gbs", b, a, 3, 2),
    ):

        def copy(to=to, src=src, kind=kind) -> None:
            call("MemcpyAsync", to, src, C.c_size_t(COPY), kind, None)

        got[name] = sides * COPY / best(copy) * 1e-9
    Path(out).write_text(json.dumps(got, indent=1) + "\n")
    print(json.dumps(got))


if __name__ == "__main__":
    main(*sys.argv[1:])
