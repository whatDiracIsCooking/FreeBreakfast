#!/usr/bin/env python3
"""Write the references the DF-RHF cubic force constants' device test
reads (`steps/tests/device/cubic_device.rs`, #2807): Richardson central
differences of this tree's own analytic DF-RHF Hessian, the
`free-breakfast` binary's `[scf]` with `[hessian]` at displaced
geometries (`docs/cubic.md`, "The decisions", "The bars").

Two cases, each unscreened (`[eri] schwarz_threshold = 0`, so no shell
pair enters or leaves between displacements), at `[scf]
commutator_tolerance` 1e-10 and the CPHF's `[scf.response] tolerance` 1e-10,
the cubic's default (`docs/cubic.md`, "The CPHF's residual"):

- `h2o`: the skew water (`df_reference.WATER_SKEW`) in cc-pVDZ /
  cc-pVDZ-JKFIT, the full tensor: every coordinate x displaced by ± h
  and ± 2h, 36 Hessians, `E[x, y, z] = R_x[y, z]`, the differenced index
  first and unsymmetrized, so `steps/tests/data/cubic_reference_h2o.npy`
  is `(3 n_atom)³` and symmetric in its last two indices by construction
  (each Hessian is symmetrized before it is differenced).
- `h2co`: the skew formaldehyde (`rhf_hessian_reference.FORMALDEHYDE_SKEW`)
  in cc-pVTZ / cc-pVTZ-JKFIT, f orbital shells and g aux shells on carbon
  and oxygen, by direction: `Σ_x E[x, y, z] v_x` for three seeded random
  unit directions v of all the atoms at once, 12 Hessians, so
  `steps/tests/data/cubic_reference_h2co.npy` is `3 × (3 n_atom)²`.

Along a displacement s, `D(s) = (H(+s) − H(−s)) / 2s` and the reference
is `R(h) = (4 D(h) − D(2h)) / 3`, whose truncation is the h⁴ term.

**The bound** each case's json states, an element's error, which the
device test's bar is twice of:

- *Truncation*: `D(s) = E + a s² + b s⁴ + …`, so `R(h) = E − 4 b h⁴` and
  `R(2h) = E − 64 b h⁴`, and `R(h)`'s truncation is `|R(h) − R(2h)| / 15`:
  the h⁴ term's scale measured, not assumed, at ± 4h along every
  coordinate (water) or direction (formaldehyde), 18 and 6 Hessians more.
  Its largest element is the term (the measurement's own rounding, under
  `0.15 ε / h`, rides along).
- *Rounding*: `R(h)` is `(8 (H₊ₕ − H₋ₕ) − (H₊₂ₕ − H₋₂ₕ)) / 12h`, so a
  Hessian error `ε` reaches it as at most `18 ε / 12h = 1.5 ε / h`. `ε` is
  the Hessian's own error at these tolerances, not machine rounding: the
  CPHF's is second order, `4 τ² / λ_min` (`docs/hessian.md`, "The
  bars"), 4e-19 at τ = 1e-10, but the SCF's commutator g enters at first
  order, as do the fit's solves and the solid harmonics' conditioning.
  It is measured: the centre's Hessian against one at tolerances thirty
  times tighter (the SCF's commutator stalls near 1.3e-12 on the
  formaldehyde, its energy's rounding, so a hundred is out of reach),
  whose difference is the centre's error to first order in g, then
  scaled by the largest g of every run the difference reads over the
  centre's own g (first order in g, so linear), and never under the
  difference itself.
- *Cross-check of ε*: the Hessian at a step of 1e-6 bohr along the first
  coordinate or direction, less the centre's and that step times the
  reference's slope: what is left is two Hessians' errors and a second
  order term under 1e-11, asserted under `2 ε`.

**The step**, h = 5e-3 bohr, balances the two: the rounding falls as
1 / h and the truncation rises as h⁴, and at 5e-3 each is a few 1e-9 on
water, of elements up to 1.9; at the 1e-3 of the Hessian's difference
the rounding alone would be five times that.

**Checked before writing**, the one check of the difference that needs
no analytic cubic: water's asymmetry between a Hessian index and the
differenced one, `max |E[x, y, z] − E[y, x, z]|`, under twice the bound
(each element within it of a symmetric tensor), and its sum over the
atoms on the differenced index, `max |Σ_A E[3A + k, y, z]|`, under
`n_atom` times the bound (translating the molecule moves no Hessian).
`steps/tests/host/cubic_reference_guard.rs` holds both again on the committed
files.

**The guard.** `inputs.hash` is FNV-1a (64-bit) over this script's bytes,
then each case's orbital and aux basis files and its `xyz` and `config`
text, in that order, cases by name; the guard test recomputes it and
fails when any no longer hashes to the file's value. Each case also
stores the centre's Hessian, `hessian`, which the device test's own
Hessian, at the stored `xyz` and `config` with `[cubic]`,
is held to first, within `epsilon`: a change to the chain the reference
has not seen.

Run on a card holding its lock, the binary built release against that
backend's library, here CUDA's; the HIP build's is `hip`'s preset, the
cargo build under `FB_RUST_BUILD_DIR=build-hip` with `--target-dir
target/hip`, and this script's `--binary target/hip/release/free-breakfast`.
The provenance's command names the backend whose runtime named the run's
card, and the binary when it is not the default:

    cmake --preset cuda && cmake --build --preset cuda
    cargo build --release --locked -p fb-steps --bin free-breakfast
    bash -c '. devtools/lib.sh && with_gpu_card cuda \\
        uv run --frozen --group tools python tools/emit/rhf_cubic_reference.py'

writes `steps/tests/data/cubic_reference.json`,
`cubic_reference_h2o.npy` and `cubic_reference_h2co.npy`. Hartree and
bohr throughout; x = 3 A + k.
"""

from __future__ import annotations

import os

# Before numpy loads its BLAS: one thread, the sums in one order.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import numpy  # noqa: E402
from df_reference import WATER_SKEW  # noqa: E402
from rhf_hessian_reference import FORMALDEHYDE_SKEW  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "steps" / "tests" / "data"
STEM = "cubic_reference"
COMMAND = (
    "bash -c '. devtools/lib.sh && with_gpu_card {backend} uv run --frozen "
    "--group tools python tools/emit/rhf_cubic_reference.py{binary}'"
)
# Angstrom per bohr, CODATA 2018: the inverse of fb_core::constants'
# BOHR_PER_ANGSTROM, which the xyz reader multiplies by.
ANGSTROM_PER_BOHR = 0.529177210903

# The run's tolerances: the SCF's commutator and the CPHF's residual on each
# column, and the tighter pair the centre's error is measured against.
SCF_TOLERANCE = 1e-10
CPHF_TOLERANCE = 1e-10
TIGHT = 30.0
# The CPHF's sweeps a batch may take; 3e-12 at the solver's linear rate
# may take more than the default 100.
CPHF_SWEEPS = 400
# The step of the cross-check of the Hessian's error, bohr.
TINY = 1e-6

CASES = {
    "h2co": {
        "atoms": FORMALDEHYDE_SKEW,
        "basis": ("cc-pvtz", "data/basis/cc-pVTZ.json"),
        "aux_basis": ("cc-pvtz-jkfit", "data/aux_basis/cc-pVTZ-JKFIT.json"),
        "h": 5e-3,
        "directions": (0x2796_0001, 0x2796_0002, 0x2796_0003),
    },
    "h2o": {
        "atoms": WATER_SKEW,
        "basis": ("cc-pvdz", "data/basis/cc-pVDZ.json"),
        "aux_basis": ("cc-pvdz-jkfit", "data/aux_basis/cc-pVDZ-JKFIT.json"),
        "h": 5e-3,
    },
}


def fnv1a64(chunks: list[bytes]) -> str:
    """FNV-1a, 64-bit, over the concatenated `chunks`, as 16 hex digits:
    the guard test's `fnv1a64`."""
    value = 0xCBF29CE484222325
    for chunk in chunks:
        for byte in chunk:
            value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def xyz_text(atoms: list[tuple[str, tuple[float, ...]]]) -> str:
    """The xyz document of `atoms` (bohr), in Angstrom, every digit kept."""
    lines = [str(len(atoms)), "rhf_cubic_reference.py"]
    for symbol, position in atoms:
        lines.append(
            " ".join([symbol, *(repr(c * ANGSTROM_PER_BOHR) for c in position)])
        )
    return "\n".join(lines) + "\n"


def config_text(case: dict, scale: float = 1.0) -> str:
    """The run's config less its request table, the tolerances divided by
    `scale`: the device test appends `[cubic]`, this script `[hessian]`."""
    return (
        'output = "fbf_output"\n\n'
        '[molecule]\nxyz = "molecule.xyz"\n\n'
        f'[basis]\nname = "{case["basis"][0]}"\n\n'
        f'[eri]\naux_basis = "{case["aux_basis"][0]}"\nschwarz_threshold = 0.0\n\n'
        f"[scf]\ncommutator_tolerance = {SCF_TOLERANCE / scale!r}\n"
        f"energy_tolerance = {1e-10 / scale!r}\nmax_iterations = 200\n\n"
        f"[scf.response]\ntolerance = {CPHF_TOLERANCE / scale!r}\n"
        f"max_iterations = {CPHF_SWEEPS}\n"
    )


class Runner:
    """Runs the binary's Hessian, keeping the largest residuals it saw."""

    def __init__(self, binary: pathlib.Path, scratch: pathlib.Path) -> None:
        self.binary = binary
        self.scratch = scratch
        self.count = 0
        self.seconds = 0.0
        self.scf = 0.0
        self.cphf = 0.0
        self.card: str | None = None

    def hessian(
        self, case: dict, atoms: list, scale: float = 1.0
    ) -> tuple[numpy.ndarray, float]:
        """The symmetrized Hessian at `atoms` and its SCF's commutator; the
        residuals of a run at the production tolerances join the maxima."""
        run = self.scratch / f"run{self.count}"
        run.mkdir()
        (run / "molecule.xyz").write_text(xyz_text(atoms))
        config = run / "run.toml"
        config.write_text(config_text(case, scale) + "\n[hessian]\n")
        start = time.monotonic()
        done = subprocess.run(
            [str(self.binary), str(config)], capture_output=True, text=True
        )
        if done.returncode != 0:
            raise SystemExit(
                f"{config}: exit {done.returncode}\n{done.stdout}\n{done.stderr}"
            )
        self.seconds += time.monotonic() - start
        self.count += 1
        out = run / "fbf_output"
        # The runtime's name of the card the run used.
        self.card = json.loads((out / "timing.json").read_text())["cards"][0]
        h = numpy.load(out / "hessian.npy")
        scf = json.loads((out / "scf.json").read_text())
        cphf = json.loads((out / "hessian.json").read_text())["cphf"]["residual"]
        if not scf["converged"]:
            raise SystemExit(f"{config}: the SCF did not converge")
        if scale == 1.0:
            self.scf = max(self.scf, scf["residual"])
            self.cphf = max(self.cphf, cphf)
        for path in sorted(run.rglob("*"), reverse=True):
            path.rmdir() if path.is_dir() else path.unlink()
        run.rmdir()
        return 0.5 * (h + h.T), scf["residual"]


def moved(atoms: list, step: numpy.ndarray) -> list:
    """`atoms` with every coordinate moved by `step` (bohr, `3 n_atom`)."""
    return [
        (symbol, tuple(float(c) for c in numpy.add(position, step[3 * a : 3 * a + 3])))
        for a, (symbol, position) in enumerate(atoms)
    ]


def slope(runner: Runner, case: dict, v: numpy.ndarray, s: float) -> numpy.ndarray:
    """`D(s)` along `v`: `(H(+s v) − H(−s v)) / 2s`."""
    plus, _ = runner.hessian(case, moved(case["atoms"], s * v))
    minus, _ = runner.hessian(case, moved(case["atoms"], -s * v))
    return (plus - minus) / (2.0 * s)


def directions(case: dict, n: int) -> list[numpy.ndarray]:
    """The displacements: each coordinate, or the case's seeded unit ones."""
    if "directions" not in case:
        return list(numpy.eye(n))
    out = []
    for seed in case["directions"]:
        v = numpy.random.default_rng(seed).standard_normal(n)
        out.append(v / numpy.linalg.norm(v))
    return out


def reference(runner: Runner, name: str, case: dict) -> tuple[dict, numpy.ndarray]:
    """One case's json entry and its tensor."""
    atoms = case["atoms"]
    n = 3 * len(atoms)
    h = case["h"]
    centre, g_centre = runner.hessian(case, atoms)
    tight, _ = runner.hessian(case, atoms, TIGHT)
    vs = directions(case, n)
    rs, truncation = [], 0.0
    for v in vs:
        d1, d2, d4 = (slope(runner, case, v, s) for s in (h, 2 * h, 4 * h))
        r1 = (4.0 * d1 - d2) / 3.0
        r2 = (4.0 * d2 - d4) / 3.0
        truncation = max(truncation, float(numpy.abs(r1 - r2).max()) / 15.0)
        rs.append(r1)
    tensor = numpy.array(rs)
    # The centre's error to first order in its commutator, scaled to the
    # largest commutator of the runs the difference reads.
    measured = float(numpy.abs(centre - tight).max())
    epsilon = measured * max(1.0, runner.scf / g_centre)
    rounding = 1.5 * epsilon / h
    bound = truncation + rounding
    step, _ = runner.hessian(case, moved(atoms, TINY * vs[0]))
    noise = float(numpy.abs(step - centre - TINY * rs[0]).max())
    assert noise <= 2.0 * epsilon, f"{name}: noise {noise:.3e} over 2 ε {epsilon:.3e}"
    entry = {
        "atoms": [[s, list(p)] for s, p in atoms],
        "basis": case["basis"][0],
        "aux_basis": case["aux_basis"][0],
        "xyz": xyz_text(atoms),
        "config": config_text(case),
        "h": h,
        "hessian": centre.tolist(),
        "max_abs": float(numpy.abs(tensor).max()),
        "truncation": truncation,
        "epsilon": epsilon,
        "epsilon_measured": measured,
        "epsilon_cross_check": noise,
        "scf_residual_centre": g_centre,
        "rounding": rounding,
        "bound": bound,
    }
    if "directions" in case:
        entry["seeds"] = list(case["directions"])
        entry["directions"] = [v.tolist() for v in vs]
    else:
        n_atom = len(atoms)
        asymmetry = float(numpy.abs(tensor - tensor.transpose(1, 0, 2)).max())
        sums = tensor.reshape(n_atom, 3, n, n).sum(axis=0)
        sum_rule = float(numpy.abs(sums).max())
        assert asymmetry <= 2.0 * bound, f"{name}: asymmetry {asymmetry:.3e}"
        assert sum_rule <= n_atom * bound, f"{name}: sum rule {sum_rule:.3e}"
        entry["asymmetry"] = asymmetry
        entry["asymmetry_bound"] = 2.0 * bound
        entry["sum_rule"] = sum_rule
        entry["sum_rule_bound"] = n_atom * bound
    return entry, tensor


def inputs_hash(cases: dict) -> tuple[list[str], str]:
    """The files the hash reads and the hash, the guard test's order."""
    files = [str(pathlib.Path(__file__).resolve().relative_to(ROOT))]
    chunks = [(ROOT / files[0]).read_bytes()]
    for name in sorted(cases):
        for path in (CASES[name]["basis"][1], CASES[name]["aux_basis"][1]):
            files.append(path)
            chunks.append((ROOT / path).read_bytes())
        chunks.append(cases[name]["xyz"].encode())
        chunks.append(cases[name]["config"].encode())
    return files, fnv1a64(chunks)


def backend(card: str) -> str:
    """The `with_gpu_card` backend that ran on `card`, the runtime's name of
    it (the run's `timing.json` `cards[0]`): CUDA's runtime names an NVIDIA
    card, and the tree's HIP build (ROCm) an AMD one (#4363)."""
    for vendor, name in (("NVIDIA", "cuda"), ("AMD", "hip")):
        if vendor in card:
            return name
    raise SystemExit(f"no backend of the tree runs on {card!r}")


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--binary", type=pathlib.Path, default=ROOT / "target/release/free-breakfast"
    )
    parser.add_argument(
        "--time",
        action="store_true",
        help="time one Hessian of each case and write nothing",
    )
    args = parser.parse_args()
    out: dict = {"cases": {}}
    card = None
    with tempfile.TemporaryDirectory(prefix="rhf_cubic_") as scratch:
        for name in sorted(CASES):
            runner = Runner(args.binary, pathlib.Path(scratch))
            if args.time:
                runner.hessian(CASES[name], CASES[name]["atoms"])
                print(f"{name}: one Hessian {runner.seconds:.1f} s", flush=True)
                continue
            entry, tensor = reference(runner, name, CASES[name])
            entry["hessians"] = runner.count
            entry["seconds"] = round(runner.seconds, 1)
            entry["scf_residual"] = runner.scf
            entry["cphf_residual"] = runner.cphf
            card = runner.card
            out["cases"][name] = entry
            numpy.save(DATA / f"{STEM}_{name}.npy", tensor)
            print(
                f"{name}: {runner.count} Hessians, {runner.seconds:.0f} s, "
                f"bound {entry['bound']:.3e} (truncation {entry['truncation']:.3e}, "
                f"rounding {entry['rounding']:.3e}), max |E| {entry['max_abs']:.3f}",
                flush=True,
            )
    if args.time:
        return
    files, digest = inputs_hash(out["cases"])
    out["inputs"] = {"files": files, "hash": digest}
    out["provenance"] = {
        "command": COMMAND.format(
            backend=backend(card),
            binary=""
            if args.binary == parser.get_default("binary")
            else f" --binary {args.binary.resolve().relative_to(ROOT)}",
        ),
        "card": card,
        "revision": git("rev-parse", "--short=12", "HEAD"),
    }
    (DATA / f"{STEM}.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
