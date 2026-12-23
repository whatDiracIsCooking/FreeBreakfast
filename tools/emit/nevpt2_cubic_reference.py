#!/usr/bin/env python3
"""Write the NEVPT2 cubic's one-root end-to-end references
(`docs/nevpt2_cubic.md`, "The bars": the total, each case, against
these), Richardson central differences of this tree's own analytic
NEVPT2 Hessian, the `free-breakfast` binary's `[hessian]` beside
`[nevpt2]` at displaced geometries, the CASSCF reconverged from the SCF's
orbitals at every one, as `casscf_cubic_reference.py` does for the
CASSCF's.

The point is the harness's (#5208's decision (i)): the skew water
`h2o_skew_ccpvdz` (WATER_SKEW, bohr, `adjoint_xy_device.rs`'s
`SKEW_WATER`; C1, so no SC perturber is empty by symmetry and no Schur
lift opens along v), cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,4) over the RHF
orbitals [2, 3, 5, 6], every electron correlated, unscreened (`[eri]
schwarz_threshold = 0`, so no shell pair enters or leaves between
displacements), one root. Two cases, `sc` and `pc`, the contraction;
PC at `[hessian] pc_floor`'s default.

Each is directional: `Σ_z E[x, y, z] v_z` along one seeded unit
direction v of all the atoms at once (DIRECTION_SEED, the same for both
cases and recorded in the json for the total's test), a `3 n_atom`
square, symmetric by construction (each Hessian is symmetrized before it
is differenced).

Along v, `D(s) = (H(+s v) − H(−s v)) / 2s` at s = h, 2h and 4h (h of
the contraction, STEPS), and the reference is `R(h) = (4 D(h) − D(2h)) /
3`, whose truncation is the h⁴ term.

**The ratio check.** `D(s) = E + a s² + b s⁴ + …`, so
`(D(4h) − D(2h)) / (D(2h) − D(h))` is 4 while the h² term rules. The
case's ratio is that of the two differences' largest elements, and it
must lie within RATIO_WINDOW, 4 within a fifth, or the case is not smooth
and nothing is written.

**The bound** each case's json states, an element's error:

- *Truncation*: `|R(h) − R(2h)| / 15`, its largest element.
- *Rounding*: a Hessian error `ε` reaches `R(h)` as at most `1.5 ε / h`.
  `ε` is the Hessian's error at the run's tolerances, first order in the
  CASSCF's ‖g‖ and the NEVPT2 Lagrangian's Z-vector residual
  (`docs/nevpt2_cubic.md`, "The residuals"), measured: the centre's
  Hessian against one at tolerances TIGHT times tighter, scaled by the
  largest residual sum (‖g‖ plus the Z-vector's residual) of the runs
  the difference reads over the centre's own, and never under the
  measured difference itself.
- *Cross-check of ε*: the Hessians at ± TINY bohr along v, their
  difference less 2 TINY times the reference: two Hessians' errors and a
  third-order term under 1e-11, asserted under `2 ε`. Central, since SC's
  fourth derivative along v puts a one-sided step's second-order term at
  5e-9, past 2 ε.

**Each displaced solve is the centre's**: `[casscf] conv_tol_grad` met,
and under PC every class's smallest kept metric eigenvalue within a
factor KEPT_DRIFT of the centre's (a class with none, 0, stays so), so
no mode crosses the floor inside the ladder; under SC the ladder within
MIX_REACH of the centre's mixing step. The largest drift of E_CASSCF and
E_corr from the centre's is recorded.

**The guard.** `inputs.hash` is FNV-1a (64-bit) over this script's bytes,
then each case's orbital and aux basis files and its `xyz` and `config`
text, in that order, cases by name; `mcscf/gpu/tests/host/
nevpt2_cubic_reference_guard.rs` recomputes it. Each case also stores
the centre's Hessian, `hessian`, and its energies.

Run on a card holding its lock, the binary built release against that
backend's library, here CUDA's:

    cmake --preset cuda && cmake --build --preset cuda
    FB_RUST_BUILD_DIR=$PWD/build-cuda cargo build --release --locked \\
        --target-dir target/cuda -p fb-steps --bin free-breakfast
    bash -c '. devtools/lib.sh && with_gpu_card cuda \\
        uv run --frozen --group tools python tools/emit/nevpt2_cubic_reference.py \\
        --binary target/cuda/release/free-breakfast'

writes `mcscf/gpu/tests/data/nevpt2_cubic/directional.json`, and per
case `directional_<case>.npy`, R(h), and `directional_<case>_differences.
npy`, D(h), D(2h) and D(4h) on its first axis. `--time` times one
Hessian of each case and writes nothing. Hartree and bohr throughout.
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
from casscf_cubic_reference import RATIO_WINDOW, moved  # noqa: E402
from rhf_cubic_reference import ANGSTROM_PER_BOHR, backend, fnv1a64, git  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data" / "nevpt2_cubic"
STEM = "directional"
COMMAND = (
    "bash -c '. devtools/lib.sh && with_gpu_card {backend} uv run --frozen "
    "--group tools python tools/emit/nevpt2_cubic_reference.py{binary}'"
)

# Bohr: `adjoint_xy_device.rs`'s SKEW_WATER, `steps/tests/data/runs/
# h2o_skew_ccpvdz.xyz` in Angstrom.
WATER_SKEW = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (1.43, 0.21, -1.07)),
    ("H", (-1.38, 0.35, -1.12)),
]
BASIS = ("cc-pvdz", "data/basis/cc-pVDZ.json")
AUX_BASIS = ("cc-pvdz-jkfit", "data/aux_basis/cc-pVDZ-JKFIT.json")
ACTIVE = [2, 3, 5, 6]
# The run's tolerances: the SCF's commutator, the CASSCF's |g| and every
# Z-vector's and CP column's residual, and how much tighter the centre's
# error is measured against.
SCF_TOLERANCE = 1e-10
GRADIENT_TOLERANCE = 1e-10
RESPONSE_TOLERANCE = 1e-10
TIGHT = 30.0
# The step h of each contraction (bohr; the points are ± h, ± 2h, ± 4h)
# and the cross-check's. SC's ladder stays within a thirtieth of the
# centre's mixing step (MIX_REACH): its virtual pair 3.0e-3 Eh apart turns
# within t_mix = 1.36e-2 bohr, past which SC's surface is another branch's
# (`docs/nevpt2_hessian.md`, "Where there is no Hessian"), and SC's ratio
# is 1.9, 3.2 and 3.75 at 4h = 1.5, 0.24 and 0.12 t_mix, its truncation
# 1.4e-4 of a largest element 26.5 at the last. PC, invariant to inactive
# rotations, has none.
STEPS = {"pc": 5e-3, "sc": 1e-4}
MIX_REACH = 1 / 30
TINY = 1e-6
DIRECTION_SEED = 0x5202_0001
# Under PC, how far a class's smallest kept eigenvalue may move along the
# ladder, as a factor either way.
KEPT_DRIFT = 2.0

CASES = {"pc": "pc", "sc": "sc"}


def xyz_text(atoms: list[tuple[str, tuple[float, ...]]]) -> str:
    """The xyz document of `atoms` (bohr), in Angstrom, every digit kept."""
    lines = [str(len(atoms)), "nevpt2_cubic_reference.py"]
    for symbol, position in atoms:
        lines.append(
            " ".join([symbol, *(repr(c * ANGSTROM_PER_BOHR) for c in position)])
        )
    return "\n".join(lines) + "\n"


def config_text(contraction: str, scale: float = 1.0) -> str:
    """The run's config less its request table, the tolerances divided by
    `scale`: the total's test appends `[cubic]`, this script `[hessian]`."""
    return (
        'output = "fbf_output"\n\n'
        '[molecule]\nxyz = "molecule.xyz"\n\n'
        f'[basis]\nname = "{BASIS[0]}"\n\n'
        f'[eri]\naux_basis = "{AUX_BASIS[0]}"\nschwarz_threshold = 0.0\n\n'
        f"[scf]\ncommutator_tolerance = {SCF_TOLERANCE / scale!r}\n"
        f"energy_tolerance = {1e-12 / scale!r}\nmax_iterations = 200\n\n"
        f"[casscf]\nncas = 4\nnelecas = 4\nactive = {ACTIVE!r}\n"
        f"conv_tol = {1e-12 / scale!r}\n"
        f"conv_tol_grad = {GRADIENT_TOLERANCE / scale!r}\n"
        f"response_tolerance = {RESPONSE_TOLERANCE / scale!r}\n\n"
        f'[nevpt2]\ncontraction = "{contraction}"\n'
    )


class Runner:
    """Runs the binary's NEVPT2 Hessian, keeping the largest residuals it
    saw at the production tolerances."""

    def __init__(self, binary: pathlib.Path, scratch: pathlib.Path) -> None:
        self.binary = binary
        self.scratch = scratch
        self.count = 0
        self.seconds = 0.0
        self.gradient = 0.0
        self.response = 0.0
        self.residual = 0.0
        self.card: str | None = None

    def hessian(
        self, contraction: str, atoms: list, scale: float = 1.0
    ) -> tuple[numpy.ndarray, dict, float]:
        """The symmetrized Hessian at `atoms`, its `hessian.json` and the
        residual sum; a run at the production tolerances joins the maxima."""
        run = self.scratch / f"run{self.count}"
        run.mkdir()
        (run / "molecule.xyz").write_text(xyz_text(atoms))
        config = run / "run.toml"
        config.write_text(config_text(contraction, scale) + "\n[hessian]\n")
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
        gradient = json.loads((out / "casscf.json").read_text())["gradient_norm"]
        record = json.loads((out / "hessian.json").read_text())
        record["gradient_norm"] = gradient
        if gradient > GRADIENT_TOLERANCE / scale:
            raise SystemExit(f"{config}: |g| {gradient:.3e} over its tolerance")
        response = record["residual"]
        residual = gradient + response
        if scale == 1.0:
            self.gradient = max(self.gradient, gradient)
            self.response = max(self.response, response)
            self.residual = max(self.residual, residual)
        for path in sorted(run.rglob("*"), reverse=True):
            path.rmdir() if path.is_dir() else path.unlink()
        run.rmdir()
        return 0.5 * (h + h.T), record, residual


def direction(n: int) -> numpy.ndarray:
    """The seeded unit displacement of every case."""
    v = numpy.random.default_rng(DIRECTION_SEED).standard_normal(n)
    return v / numpy.linalg.norm(v)


def reference(runner: Runner, contraction: str) -> tuple[dict, numpy.ndarray]:
    """One case's json entry and its three differences."""
    atoms = WATER_SKEW
    n = 3 * len(atoms)
    v = direction(n)
    h = STEPS[contraction]
    centre, record, r_centre = runner.hessian(contraction, atoms)
    if contraction == "sc":
        t_mix = record["mix_step"]
        assert t_mix is None or 4 * h <= MIX_REACH * t_mix, f"sc: t_mix {t_mix}"
    energies = numpy.array([record["e_casscf"], record["e_corr"]])
    tight, _, _ = runner.hessian(contraction, atoms, TIGHT)
    drift = 0.0

    def displaced(s: float) -> numpy.ndarray:
        nonlocal drift
        hess, r, _ = runner.hessian(contraction, moved(atoms, s * v))
        e = numpy.array([r["e_casscf"], r["e_corr"]])
        drift = max(drift, float(numpy.abs(e - energies).max()))
        if contraction == "pc":
            # A class with no kept mode reports 0, and stays empty.
            kept, at = numpy.array(r["kept"]), numpy.array(record["kept"])
            ratio = numpy.where(at > 0, kept / numpy.where(at > 0, at, 1), 1)
            assert numpy.all((kept > 0) == (at > 0)), f"{contraction}: kept {kept}"
            assert numpy.all((1 / KEPT_DRIFT < ratio) & (ratio < KEPT_DRIFT)), (
                f"{contraction}: kept {kept} against {at} at {s}"
            )
        return hess

    d = numpy.array(
        [(displaced(s) - displaced(-s)) / (2.0 * s) for s in (h, 2 * h, 4 * h)]
    )
    r1 = (4.0 * d[0] - d[1]) / 3.0
    r2 = (4.0 * d[1] - d[2]) / 3.0
    ratio = float(numpy.abs(d[2] - d[1]).max() / numpy.abs(d[1] - d[0]).max())
    assert RATIO_WINDOW[0] < ratio < RATIO_WINDOW[1], f"{contraction}: ratio {ratio}"
    truncation = float(numpy.abs(r1 - r2).max()) / 15.0
    # The centre's error to first order in its residuals, scaled to the
    # largest of the runs the difference reads.
    measured = float(numpy.abs(centre - tight).max())
    epsilon = measured * max(1.0, runner.residual / r_centre)
    rounding = 1.5 * epsilon / h
    plus, _, _ = runner.hessian(contraction, moved(atoms, TINY * v))
    minus, _, _ = runner.hessian(contraction, moved(atoms, -TINY * v))
    noise = float(numpy.abs(plus - minus - 2.0 * TINY * r1).max())
    assert noise <= 2.0 * epsilon, f"{contraction}: noise {noise:.3e}, ε {epsilon:.3e}"
    entry = {
        "atoms": [[s, list(p)] for s, p in atoms],
        "basis": BASIS[0],
        "aux_basis": AUX_BASIS[0],
        "contraction": contraction,
        "xyz": xyz_text(atoms),
        "config": config_text(contraction),
        "h": h,
        "seed": DIRECTION_SEED,
        "direction": v.tolist(),
        "e_casscf": record["e_casscf"],
        "e_corr": record["e_corr"],
        "energy_drift": drift,
        "min_inactive_gap": record["min_inactive_gap"],
        "max_zc": record["max_zc"],
        "hessian": centre.tolist(),
        "max_abs": float(numpy.abs(r1).max()),
        "ratio": ratio,
        "ratio_window": list(RATIO_WINDOW),
        "truncation": truncation,
        "epsilon": epsilon,
        "epsilon_measured": measured,
        "epsilon_cross_check": noise,
        "residual_centre": r_centre,
        "rounding": rounding,
        "bound": truncation + rounding,
    }
    if contraction == "pc":
        for key in ("pc_floor", "kept", "lift_step"):
            entry[key] = record[key]
    else:
        entry["mix_step"] = record["mix_step"]
    return entry, d


def inputs_hash(cases: dict) -> tuple[list[str], str]:
    """The files the hash reads and the hash, the guard test's order."""
    files = [str(pathlib.Path(__file__).resolve().relative_to(ROOT))]
    chunks = [(ROOT / files[0]).read_bytes()]
    for name in sorted(cases):
        for path in (BASIS[1], AUX_BASIS[1]):
            files.append(path)
            chunks.append((ROOT / path).read_bytes())
        chunks.append(cases[name]["xyz"].encode())
        chunks.append(cases[name]["config"].encode())
    return files, fnv1a64(chunks)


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
    arrays = {}
    total = 0.0
    with tempfile.TemporaryDirectory(prefix="nevpt2_cubic_") as scratch:
        for name in sorted(CASES):
            runner = Runner(args.binary, pathlib.Path(scratch))
            if args.time:
                runner.hessian(CASES[name], WATER_SKEW)
                print(f"{name}: one Hessian {runner.seconds:.1f} s", flush=True)
                continue
            entry, d = reference(runner, CASES[name])
            entry["hessians"] = runner.count
            entry["seconds"] = round(runner.seconds, 1)
            entry["gradient_norm"] = runner.gradient
            entry["response_residual"] = runner.response
            card = runner.card
            total += runner.seconds
            out["cases"][name] = entry
            arrays[name] = d
            print(
                f"{name}: {runner.count} Hessians, {runner.seconds:.0f} s, "
                f"ratio {entry['ratio']:.3f}, bound {entry['bound']:.3e} "
                f"(truncation {entry['truncation']:.3e}, rounding "
                f"{entry['rounding']:.3e}), max |R| {entry['max_abs']:.3f}",
                flush=True,
            )
    if args.time:
        return
    DATA.mkdir(exist_ok=True)
    for name, d in arrays.items():
        numpy.save(DATA / f"{STEM}_{name}.npy", (4.0 * d[0] - d[1]) / 3.0)
        numpy.save(DATA / f"{STEM}_{name}_differences.npy", d)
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
        "seconds": round(total, 1),
    }
    (DATA / f"{STEM}.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
