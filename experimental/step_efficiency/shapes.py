#!/usr/bin/env python3
"""A batched gemm at the step's own shapes against the one gemm it is, in one
process, by ctypes over the vendor's BLAS. Run it under the card's lock:

    with_gpu_card cuda python3 shapes.py cuda out.json m,n,k,batch[,how] ...

`how` says what the batch shares. `cols` (the default): A, so the batch is
one gemm of `n · batch` columns, its B and C contiguous. `colsT`: the same
with op(B) = Bᵀ, the members' B `n` rows apart in one array. `left`: B, with every
A_i symmetric, so C_iᵀ = Bᵀ A_i is one gemm of `m · batch` columns, its C
transposed a batch member. `syrk` and `syr2k` (m = n, batch 1) time that call
against the one or two whole gemms it is half of, at the same flops, the
gemm's own twice them. Seeded operands; `delta` is the largest difference
of the two C over the largest element. Standard library only.
"""

from __future__ import annotations

import array
import ctypes as C
import json
import random
import sys
import time
from pathlib import Path

from peak import LIBS

REPS = 5
WARM_S = 0.3


def main(card: str, out: str, *shapes: str) -> None:
    runtime, blas, prefix, dgemm, (no, trans) = LIBS[card]
    rt, bl = C.CDLL(runtime), C.CDLL(blas)

    def ok(status: int) -> None:
        if status:
            sys.exit(f"a {card} call failed: {status}")

    def call(name: str, *args) -> None:
        ok(getattr(rt, prefix + name)(*args))

    handle = C.c_void_p()
    ok(
        getattr(bl, "cublasCreate_v2" if card == "cuda" else "hipblasCreate")(
            C.byref(handle)
        )
    )
    batched = getattr(
        bl,
        "cublasDgemmStridedBatched" if card == "cuda" else "hipblasDgemmStridedBatched",
    )
    single = getattr(bl, dgemm)
    one, zero = C.c_double(1.0), C.c_double(0.0)
    rng = random.Random(7114)
    # A prime length, so a repeat of the block never lines up with a column.
    block = array.array("d", (rng.uniform(-1, 1) for _ in range(100_003)))

    def device(count: int, square: int = 0) -> C.c_void_p:
        """`count` seeded doubles; with `square`, squares of it, symmetric."""
        if square:
            n = square
            host = array.array("d", bytes(8 * n * n))
            for j in range(n):
                for i in range(j + 1):
                    host[i + n * j] = host[j + n * i] = block[(i + n * j) % 100_003]
            host = host * (count // (n * n))
        else:
            host = (block * (count // len(block) + 1))[:count]
        p = C.c_void_p()
        call("Malloc", C.byref(p), C.c_size_t(8 * count))
        call("Memcpy", p, C.c_void_p(host.buffer_info()[0]), C.c_size_t(8 * count), 1)
        return p

    def fetch(p: C.c_void_p, count: int) -> array.array:
        host = array.array("d", bytes(8 * count))
        call("Memcpy", C.c_void_p(host.buffer_info()[0]), p, C.c_size_t(8 * count), 2)
        return host

    def best(work) -> float:
        """The best synced call over at least WARM_S after WARM_S unmeasured:
        an idle card's clocks take that long to come up."""
        took = []
        began = time.perf_counter()
        while len(took) < REPS or time.perf_counter() - began < 2 * WARM_S:
            t = time.perf_counter()
            work()
            call("DeviceSynchronize")
            if t - began >= WARM_S or not took:
                took.append(time.perf_counter() - t)
        return min(took)

    def rank_k(n: int, k: int, how: str) -> dict:
        """C = Aᵀ A, or Aᵀ B + Bᵀ A, its lower triangle, `k` the long side."""
        a, b = device(n * k), device(n * k)
        c1, c2 = device(n * n), device(n * n)
        lower, lib = (0, "cublasD") if card == "cuda" else (122, "hipblasD")
        rank = getattr(bl, lib + how + ("_v2" if card == "cuda" else ""))
        second = () if how == "syrk" else (b, k)
        head = (handle, lower, trans, n, k, C.byref(one), a, k)
        ranked = best(lambda: ok(rank(*head, *second, C.byref(zero), c1, n)))
        pairs = [(a, a, zero)] if how == "syrk" else [(a, b, zero), (b, a, one)]

        def gemms() -> None:
            for x, y, beta in pairs:
                args = (trans, no, n, n, k, C.byref(one), x, k, y, k)
                ok(single(handle, *args, C.byref(beta), c2, n))

        whole = best(gemms)
        x, y = fetch(c1, n * n), fetch(c2, n * n)
        lower_at = [i + n * j for j in range(n) for i in range(j, n)]
        flops = len(pairs) * n * n * k
        for p in (a, b, c1, c2):
            call("Free", p)
        return {
            "shape": [n, n, k, 1],
            "how": how,
            "batched_gflops": flops / ranked * 1e-9,
            "fused_gflops": flops / whole * 1e-9,
            "delta": max(abs(x[p] - y[p]) for p in lower_at)
            / max(abs(x[p]) for p in lower_at),
        }

    def shared(m: int, n: int, k: int, batch: int, how: str) -> dict:
        """A batch sharing `how`'s factor, called and as one gemm."""
        flops = 2 * m * n * k * batch
        c1, c2 = device(m * n * batch), device(m * n * batch)
        if how == "cols":
            a, b = device(m * k), device(k * n * batch)
            strides = (C.c_longlong(0), C.c_longlong(k * n))
            fused = (no, no, m, n * batch, k, C.byref(one), a, m, b, k)
            ld = m
        elif how == "colsT":
            a, b = device(m * k), device(k * n * batch)
            strides = (C.c_longlong(0), C.c_longlong(n))
            fused = (no, trans, m, n * batch, k, C.byref(one), a, m, b, n * batch)
            ld = m
        else:
            a, b = device(m * k * batch, square=m), device(k * n)
            strides = (C.c_longlong(m * k), C.c_longlong(0))
            fused = (trans, no, n, m * batch, k, C.byref(one), b, k, a, m)
            ld = n
        op, ldb = (trans, n * batch) if how == "colsT" else (no, k)
        args = (no, op, m, n, k, C.byref(one), a, m, strides[0], b, ldb, strides[1])
        into = (C.byref(zero), c1, m, C.c_longlong(m * n), batch)
        many = best(lambda: ok(batched(handle, *args, *into)))
        whole = best(lambda: ok(single(handle, *fused, C.byref(zero), c2, ld)))
        x, y = fetch(c1, m * n * batch), fetch(c2, m * n * batch)
        # A sample of C, every element of its first and last batch member.
        delta = top = 0.0
        for at in {0, batch - 1}:
            for j in range(n):
                for i in range(m):
                    p = at * m * n + i + m * j
                    q = p if how != "left" else at * m * n + j + n * i
                    delta, top = max(delta, abs(x[p] - y[q])), max(top, abs(x[p]))
        for p in (a, b, c1, c2):
            call("Free", p)
        return {
            "shape": [m, n, k, batch],
            "how": how,
            "batched_gflops": flops / many * 1e-9,
            "fused_gflops": flops / whole * 1e-9,
            "delta": delta / top,
        }

    rows = []
    for text in shapes:
        f = text.split(",")
        m, n, k, batch = map(int, f[:4])
        how = f[4] if len(f) > 4 else "cols"
        rows.append(
            rank_k(m, k, how) if how[:3] == "syr" else shared(m, n, k, batch, how)
        )
        print(json.dumps(rows[-1]), flush=True)
    Path(out).write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
