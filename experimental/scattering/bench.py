"""The README's measurements: butanone in aug-cc-pVDZ, and ammonia.

    uv run --group tools python experimental/scattering/bench.py WORKDIR

Writes the inputs with driver.py, then runs scattering.py in a child process
on one thread for each range and reports its wall time and peak RSS (the child's own,
from getrusage), the s vectors evaluated and the Lebedev degree at each
magnitude. Each range runs twice: from the degree the geometry sets, and with
--min-degree 11, the loop that carries the degree from one s to the next.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def _methyl(c, nb, d=1.09):
    """Three tetrahedral H on carbon c, bonded to nb, staggered."""
    u = (c - nb) / np.linalg.norm(c - nb)
    e1 = np.cross(u, [0.0, 0.0, 1.0])
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(u, [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    out = []
    for phi in np.deg2rad([90.0, 210.0, 330.0]):
        v = u / 3 + np.sqrt(8) / 3 * (np.cos(phi) * e1 + np.sin(phi) * e2)
        out.append(c + d * v)
    return out


def _methylene(c, a, b, d=1.09):
    """Two H on carbon c bonded to a and b."""
    ua = (a - c) / np.linalg.norm(a - c)
    ub = (b - c) / np.linalg.norm(b - c)
    bis = -(ua + ub) / np.linalg.norm(ua + ub)
    n = np.cross(ua, ub) / np.linalg.norm(np.cross(ua, ub))
    th = np.deg2rad(54.75)
    return [c + d * (np.cos(th) * bis + sg * np.sin(th) * n) for sg in (1, -1)]


def butanone() -> str:
    """2-butanone, CH3-CO-CH2-CH3, heavy atoms planar, idealised bond lengths."""
    c2 = np.array([0.0, 0.0, 0.0])
    o = np.array([0.0, 1.21, 0.0])
    c1 = np.array([-1.308, -0.755, 0.0])
    c3 = np.array([1.308, -0.755, 0.0])
    c4 = c3 + 1.53 * np.array([np.cos(np.deg2rad(30)), np.sin(np.deg2rad(30)), 0.0])
    atoms = [("C", c1), ("C", c2), ("O", o), ("C", c3), ("C", c4)]
    atoms += [("H", h) for h in _methyl(c1, c2)]
    atoms += [("H", h) for h in _methylene(c3, c2, c4)]
    atoms += [("H", h) for h in _methyl(c4, c3)]
    return "; ".join(f"{s} {x:.6f} {y:.6f} {z:.6f}" for s, (x, y, z) in atoms)


AMMONIA = (
    "N 0 0 0.1162; H 0 0.9377 -0.2711; H 0.8121 -0.4689 -0.2711; "
    "H -0.8121 -0.4689 -0.2711"
)


def child(cmd: list[str], threads: int | None = None) -> tuple[float, str]:
    """Run cmd, on the given number of threads; its wall time (s) and stdout."""
    env = dict(os.environ)
    if threads is not None:
        env.update(dict.fromkeys(THREAD_VARS, str(threads)))
    t0 = time.perf_counter()
    res = subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)
    return time.perf_counter() - t0, res.stdout


def peak_rss(out: str) -> float:
    """The child's own peak RSS (MiB), as scattering.py's last line prints it."""
    return float(re.search(r"peak RSS (\d+) MiB", out).group(1))


def main() -> int:
    work = Path(sys.argv[1]).resolve()
    py = sys.executable
    jobs = [
        ("butanone", butanone(), "aug-cc-pvdz", 8, 10, 3),
        ("ammonia", AMMONIA, "aug-cc-pvtz", 7, 8, 1),
    ]
    for name, atoms, basis, ncas, nelecas, nroots in jobs:
        d = work / name
        if not (d / "input.json").exists():
            wall, out = child(
                [py, str(HERE / "driver.py"), "--atoms", atoms, "--basis", basis,
                 "--ncas", str(ncas), "--nelecas", str(nelecas),
                 "--nroots", str(nroots), "--out", str(d)]
            )  # fmt: skip
            print(f"{name} driver: {wall:.1f} s\n{out}", flush=True)
    runs = [
        ("butanone", "0.3", "3", "50"),
        ("butanone", "0.3", "10", "50"),
        ("ammonia", "0.3", "10", "50"),
    ]
    for name, lo, hi, n in runs:
        change = {}
        for start, extra in (("rule", []), ("loop", ["--min-degree", "11"])):
            stem = work / f"{name}_{hi}_{start}"
            wall, out = child(
                [py, str(HERE / "scattering.py"), str(work / name / "input.json"),
                 "--s-min", lo, "--s-max", hi, "--n-s", n, "-o", str(stem), *extra],
                threads=1,
            )  # fmt: skip
            data = np.load(str(stem) + ".npz")
            deg, s = data["lebedev_degree"], data["s_inv_angstrom"]
            change[start] = np.array(
                [data[k] for k in data.files if re.fullmatch(r"state\d+_dI_over_I", k)]
            )
            print(
                f"{name} s = {lo}-{hi} 1/A at {n}, {start}: wall {wall:.1f} s, "
                f"peak RSS {peak_rss(out):.0f} MiB\n  {out.splitlines()[-1]}\n"
                "  s -> degree: "
                + ", ".join(f"{a:.2f}:{b}" for a, b in zip(s, deg, strict=True)),
                flush=True,
            )
        diff = np.abs(change["rule"] - change["loop"]).max()
        print(f"  dI/I, rule against loop: {diff:.1e} at most", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
