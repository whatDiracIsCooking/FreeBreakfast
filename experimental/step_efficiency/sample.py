#!/usr/bin/env python3
"""One run of the binary with the meter on and the card sampled beside it,
by a separate process; `efficiency.py run` calls it with the card's lock held.

    sample.py <card> <mode> <out dir> <binary> <config>

`mode` is `plain` (the run alone), `meter` (FB_METER and the sampler) or
`trace` (both, under `nsys` or `rocprofv3`). Standard library only.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

EVERY_MS = 50
FIELDS = "timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm"
NSYS = (
    "nsys profile --trace=cuda --sample=none --cpuctxsw=none "
    "--cuda-event-trace=false --force-overwrite=true"
).split()
ROCPROF = "rocprofv3 --kernel-trace --memory-copy-trace --output-format csv".split()


def hip_sampler(out: Path, done: threading.Event) -> None:
    """The amdgpu driver's own busy gauge, which `rocm-smi --showuse`
    prints: a `rocm-smi` process takes longer than the 10 Hz asked."""
    cards = Path("/sys/class/drm").glob("card*/device/mem_info_vram_total")
    card = max(cards, key=lambda p: int(p.read_text())).parent
    with out.open("w") as f:
        while not done.wait(EVERY_MS / 1000):
            busy = (card / "gpu_busy_percent").read_text().strip()
            memory = int((card / "mem_info_vram_used").read_text()) >> 20
            f.write(f"{time.time():.4f}, {busy}, 0, {memory}, 0, 0\n")


def main(card: str, mode: str, into: str, binary: str, config: str) -> int:
    out = Path(into)
    env, command = dict(os.environ), [binary, config]
    done, smi, thread = threading.Event(), None, None
    if mode != "plain":
        env["FB_METER"] = str(out / "meter.tsv")
        if card == "cuda":
            smi = subprocess.Popen(
                [
                    "nvidia-smi",
                    f"--query-gpu={FIELDS}",
                    f"-lms={EVERY_MS}",
                    "--format=csv,noheader,nounits",
                ],
                stdout=(out / "smi.csv").open("w"),
            )
        else:
            thread = threading.Thread(target=hip_sampler, args=(out / "smi.csv", done))
            thread.start()
    if mode == "trace" and card == "cuda":
        command = [*NSYS, "-o", str(out / "trace"), *command]
    elif mode == "trace":
        command = [*ROCPROF, "-d", str(out / "prof"), "--", *command]
    load, t = os.getloadavg()[0], time.time()
    try:
        with (out / "run.log").open("w") as log:
            code = subprocess.call(command, env=env, stdout=log, stderr=log)
    finally:
        done.set()
        if smi:
            smi.terminate()
        if thread:
            thread.join()
    meta = {"card": card, "mode": mode, "binary": binary, "seconds": time.time() - t}
    # rocprofv3 stamps its kernels in the boot clock.
    meta["boot_to_epoch_ns"] = time.time_ns() - time.clock_gettime_ns(
        time.CLOCK_BOOTTIME
    )
    meta |= {"exit": code, "load_start": load, "load_end": os.getloadavg()[0]}
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return code


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
