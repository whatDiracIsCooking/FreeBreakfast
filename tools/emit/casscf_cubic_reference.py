#!/usr/bin/env python3
"""Write the CASSCF cubic's end-to-end references
(`docs/casscf_cubic.md`, "The bars": the total, each case, against
these), Richardson central differences of this tree's own analytic
DF-CASSCF Hessian, the `fbf` binary's `[casscf]` with
`[hessian]` at displaced geometries, the CASSCF reconverged from the
SCF's orbitals at every one.

Three cases of the skew formaldehyde (`casscf_nac_reference.
FORMALDEHYDE_SKEW`, C1, so no element vanishes by symmetry), over
cc-pVDZ-JKFIT, CAS(4,3) frontier, unscreened (`[eri] schwarz_threshold =
0`, so no shell pair enters or leaves between displacements):

- `ss`: state-specific, root 0, cc-pVDZ;
- `sa_unequal`: SA-2 at weights [0.7, 0.3], root 1, cc-pVDZ;
- `dw`: dynamic weights at beta = 3, root 1, 6-31G: the weights' terms
  are the roots' densities' and energies', whatever the basis, and the
  d shells' third derivatives are the other cases'.

Each is directional: `Σ_z E[x, y, z] v_z` along one seeded unit
direction v of all the atoms at once (DIRECTION_SEED, the same for every
case), a `3 n_atom` square, symmetric by construction (each Hessian is
symmetrized before it is differenced).

Along v, `D(s) = (H(+s v) − H(−s v)) / 2s` at s = h, 2h and 4h, and the
reference is `R(h) = (4 D(h) − D(2h)) / 3`, whose truncation is the h⁴
term.

**The ratio check.** `D(s) = E + a s² + b s⁴ + …`, so
`(D(4h) − D(2h)) / (D(2h) − D(h))` is 4 while the h² term rules. The
case's ratio is that of the two differences' largest elements, and it
must lie within RATIO_WINDOW, 4 within a fifth (the window
`dw_qd_nevpt2_hessian_reference.py` holds its 16 to), or the case is not
smooth and nothing is written.

**The bound** each case's json states, an element's error, which the
total's test's bar is twice of plus its own solves' S:

- *Truncation*: `R(h) = E − 4 b h⁴` and `R(2h) = E − 64 b h⁴`, so
  `R(h)`'s truncation is `|R(h) − R(2h)| / 15`, its largest element.
- *Rounding*: `R(h)` is `(8 (H₊ₕ − H₋ₕ) − (H₊₂ₕ − H₋₂ₕ)) / 12h`, so a
  Hessian error `ε` reaches it as at most `1.5 ε / h`. `ε` is the
  Hessian's error at the run's tolerances, first order in the CASSCF's
  ‖g‖ and the CP columns' and Z-vector's residuals
  (`docs/casscf_cubic.md`, "The residuals"). It is measured: the centre's
  Hessian against one at tolerances TIGHT times tighter, scaled by the
  largest residual sum (‖g‖ plus the largest solve's residual) of the
  runs the difference reads over the centre's own (first order, so
  linear), and never under the measured difference itself.
- *Cross-check of ε*: the Hessian at a step of TINY bohr along v, less
  the centre's and that step times the reference: two Hessians' errors
  and a second-order term under 1e-11, asserted under `2 ε`.

**Each displaced solve is the centre's**: its roots' energies within a
quarter of the centre's gap of the centre's, `[casscf] conv_tol_grad`
met, or nothing is written.

**The guard.** `inputs.hash` is FNV-1a (64-bit) over this script's bytes,
then each case's orbital and aux basis files and its `xyz` and `config`
text, in that order, cases by name; `mcscf/gpu/tests/host/
casscf_cubic_reference_guard.rs` recomputes it. Each case also stores
the centre's Hessian, `hessian`, which the total's test's own Hessian at
the stored `xyz` and `config` is held to first, within `epsilon`.

Run on a card holding its lock, the binary built release against that
backend's library, here CUDA's (the HIP build's: `hip`'s preset,
`FB_RUST_BUILD_DIR=build-hip`, `--target-dir target/hip` and this
script's `--binary target/hip/release/fbf`):

    cmake --preset cuda && cmake --build --preset cuda
    cargo build --release --locked -p fb-steps --bin fbf
    bash -c '. devtools/lib.sh && with_gpu_card cuda \\
        uv run --frozen --group tools python tools/emit/casscf_cubic_reference.py'

writes `mcscf/gpu/tests/data/casscf_cubic_directional.json`, and per
case `casscf_cubic_directional_<case>.npy`, R(h), and
`casscf_cubic_directional_<case>_differences.npy`, D(h), D(2h) and D(4h)
on its first axis. Hartree and bohr throughout; x = 3 A + k.

`--case dw` runs that case alone and keeps the committed file's others,
each with the card and revision that ran it: refused unless the committed
hash is that of HEAD's inputs, the basis files are HEAD's, and this script
writes each kept case's inputs as committed. A change to the difference
itself is no input it can see: such a change writes every case.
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
from collections.abc import Callable  # noqa: E402

import numpy  # noqa: E402
from casscf_nac_reference import FORMALDEHYDE_SKEW  # noqa: E402
from rhf_cubic_reference import ANGSTROM_PER_BOHR, backend, fnv1a64, git  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
STEM = "casscf_cubic_directional"
COMMAND = (
    "bash -c '. devtools/lib.sh && with_gpu_card {backend} uv run --frozen "
    "--group tools python tools/emit/casscf_cubic_reference.py{binary}'"
)

# A case's orbital basis is its `basis`, a key of BASES, or BASIS.
BASIS = "cc-pvdz"
BASES = {
    "cc-pvdz": "data/basis/cc-pVDZ.json",
    "6-31g": "data/basis/6-31g.json",
}
AUX_BASIS = ("cc-pvdz-jkfit", "data/aux_basis/cc-pVDZ-JKFIT.json")
# The run's tolerances: the SCF's commutator, the CASSCF's |g| and every
# Z-vector's and CP column's residual, and how much tighter the centre's
# error is measured against.
SCF_TOLERANCE = 1e-10
GRADIENT_TOLERANCE = 1e-10
RESPONSE_TOLERANCE = 1e-10
TIGHT = 30.0
# The step h (bohr; the points are ± h, ± 2h, ± 4h) and the cross-check's.
STEP = 5e-3
TINY = 1e-6
DIRECTION_SEED = 0x4729_0001
RATIO_WINDOW = (0.8 * 4.0, 1.2 * 4.0)

CASES = {
    "dw": {"nroots": 2, "beta": 3.0, "root": 1, "basis": "6-31g"},
    "sa_unequal": {"nroots": 2, "weights": [0.7, 0.3], "root": 1},
    "ss": {"nroots": 1, "root": 0},
}


def xyz_text(atoms: list[tuple[str, tuple[float, ...]]]) -> str:
    """The xyz document of `atoms` (bohr), in Angstrom, every digit kept."""
    lines = [str(len(atoms)), "casscf_cubic_reference.py"]
    for symbol, position in atoms:
        lines.append(
            " ".join([symbol, *(repr(c * ANGSTROM_PER_BOHR) for c in position)])
        )
    return "\n".join(lines) + "\n"


def config_text(case: dict, scale: float = 1.0) -> str:
    """The run's config less its request table, the tolerances divided by
    `scale`: the total's test appends `[cubic]`, this script `[hessian]`."""
    weights = ""
    if "weights" in case:
        weights = f"weights = {case['weights']!r}\n"
    if "beta" in case:
        weights = f"dynamic_weights_beta = {case['beta']!r}\n"
    return (
        'output = "fbf_output"\n\n'
        '[molecule]\nxyz = "molecule.xyz"\n\n'
        f'[basis]\nname = "{case.get("basis", BASIS)}"\n\n'
        f'[eri]\naux_basis = "{AUX_BASIS[0]}"\nschwarz_threshold = 0.0\n\n'
        f"[scf]\ncommutator_tolerance = {SCF_TOLERANCE / scale!r}\n"
        f"energy_tolerance = {1e-12 / scale!r}\nmax_iterations = 200\n\n"
        f"[casscf]\nncas = 3\nnelecas = 4\nnroots = {case['nroots']}\n{weights}"
        f"conv_tol = {1e-12 / scale!r}\n"
        f"conv_tol_grad = {GRADIENT_TOLERANCE / scale!r}\n"
        f"response_tolerance = {RESPONSE_TOLERANCE / scale!r}\n"
    )


class Runner:
    """Runs the binary's Hessian, keeping the largest residuals it saw."""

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
        self, case: dict, atoms: list, scale: float = 1.0
    ) -> tuple[numpy.ndarray, numpy.ndarray, float]:
        """The symmetrized Hessian at `atoms`, the roots' energies and the
        residual sum; a run at the production tolerances joins the maxima."""
        run = self.scratch / f"run{self.count}"
        run.mkdir()
        (run / "molecule.xyz").write_text(xyz_text(atoms))
        config = run / "run.toml"
        config.write_text(
            config_text(case, scale) + f"\n[hessian]\nroot = {case['root']}\n"
        )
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
        casscf = json.loads((out / "casscf.json").read_text())
        record = json.loads((out / "hessian.json").read_text())
        gradient = casscf["gradient_norm"]
        if gradient > GRADIENT_TOLERANCE / scale:
            raise SystemExit(f"{config}: |g| {gradient:.3e} over its tolerance")
        response = max(record["cp"]["residual"], record.get("z", {}).get("residual", 0))
        residual = gradient + response
        if scale == 1.0:
            self.gradient = max(self.gradient, gradient)
            self.response = max(self.response, response)
            self.residual = max(self.residual, residual)
        for path in sorted(run.rglob("*"), reverse=True):
            path.rmdir() if path.is_dir() else path.unlink()
        run.rmdir()
        return 0.5 * (h + h.T), numpy.array(casscf["energies"]), residual


def moved(atoms: list, step: numpy.ndarray) -> list:
    """`atoms` with every coordinate moved by `step` (bohr, `3 n_atom`)."""
    return [
        (symbol, tuple(float(c) for c in numpy.add(position, step[3 * a : 3 * a + 3])))
        for a, (symbol, position) in enumerate(atoms)
    ]


def direction(n: int) -> numpy.ndarray:
    """The seeded unit displacement of every case."""
    v = numpy.random.default_rng(DIRECTION_SEED).standard_normal(n)
    return v / numpy.linalg.norm(v)


def reference(runner: Runner, name: str, case: dict) -> tuple[dict, numpy.ndarray]:
    """One case's json entry and its three differences."""
    atoms = FORMALDEHYDE_SKEW
    n = 3 * len(atoms)
    v = direction(n)
    h = STEP
    centre, energies, r_centre = runner.hessian(case, atoms)
    gap = float(numpy.diff(energies).min()) if len(energies) > 1 else numpy.inf
    tight, _, _ = runner.hessian(case, atoms, TIGHT)
    drift = 0.0

    def displaced(s: float) -> numpy.ndarray:
        nonlocal drift
        hess, e, _ = runner.hessian(case, moved(atoms, s * v))
        drift = max(drift, float(numpy.abs(e - energies).max()))
        assert drift < 0.25 * gap, f"{name}: a root moved {drift:.3e} at {s}"
        return hess

    d = numpy.array(
        [(displaced(s) - displaced(-s)) / (2.0 * s) for s in (h, 2 * h, 4 * h)]
    )
    r1 = (4.0 * d[0] - d[1]) / 3.0
    r2 = (4.0 * d[1] - d[2]) / 3.0
    ratio = float(numpy.abs(d[2] - d[1]).max() / numpy.abs(d[1] - d[0]).max())
    assert RATIO_WINDOW[0] < ratio < RATIO_WINDOW[1], f"{name}: ratio {ratio:.3f}"
    truncation = float(numpy.abs(r1 - r2).max()) / 15.0
    # The centre's error to first order in its residuals, scaled to the
    # largest of the runs the difference reads.
    measured = float(numpy.abs(centre - tight).max())
    epsilon = measured * max(1.0, runner.residual / r_centre)
    rounding = 1.5 * epsilon / h
    bound = truncation + rounding
    step, _, _ = runner.hessian(case, moved(atoms, TINY * v))
    noise = float(numpy.abs(step - centre - TINY * r1).max())
    assert noise <= 2.0 * epsilon, f"{name}: noise {noise:.3e} over 2 ε {epsilon:.3e}"
    entry = {
        "atoms": [[s, list(p)] for s, p in atoms],
        "basis": case.get("basis", BASIS),
        "aux_basis": AUX_BASIS[0],
        "root": case["root"],
        "xyz": xyz_text(atoms),
        "config": config_text(case),
        "h": h,
        "seed": DIRECTION_SEED,
        "direction": v.tolist(),
        "energies": energies.tolist(),
        "energy_drift": drift,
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
        "bound": bound,
    }
    return entry, d


def working(path: str) -> bytes:
    """The checkout's file at `path`."""
    return (ROOT / path).read_bytes()


def at_head(path: str) -> bytes:
    """HEAD's file at `path`."""
    return subprocess.run(
        ["git", "show", f"HEAD:{path}"], cwd=ROOT, check=True, capture_output=True
    ).stdout


def inputs_hash(
    cases: dict, read: Callable[[str], bytes] = working
) -> tuple[list[str], str]:
    """The files the hash reads and the hash, the guard test's order."""
    files = [str(pathlib.Path(__file__).resolve().relative_to(ROOT))]
    chunks = [read(files[0])]
    for name in sorted(cases):
        for path in (BASES[cases[name]["basis"]], AUX_BASIS[1]):
            files.append(path)
            chunks.append(read(path))
        chunks.append(cases[name]["xyz"].encode())
        chunks.append(cases[name]["config"].encode())
    return files, fnv1a64(chunks)


def committed(names: list[str]) -> dict:
    """The committed file's entries of `names`, their inputs unmoved (the
    module doc, `--case`)."""
    old = json.loads((DATA / f"{STEM}.json").read_text())
    files, digest = inputs_hash(old["cases"], at_head)
    if digest != old["inputs"]["hash"]:
        raise SystemExit("the committed hash is not HEAD's inputs': write every case")
    moved_files = [path for path in files[1:] if working(path) != at_head(path)]
    if moved_files:
        raise SystemExit(f"{moved_files} differ from HEAD's: write every case")
    kept = {}
    for name in names:
        case, entry = CASES[name], old["cases"][name]
        now = {
            "basis": case.get("basis", BASIS),
            "aux_basis": AUX_BASIS[0],
            "root": case["root"],
            "xyz": xyz_text(FORMALDEHYDE_SKEW),
            "config": config_text(case),
            "h": STEP,
            "seed": DIRECTION_SEED,
            "ratio_window": list(RATIO_WINDOW),
        }
        differ = [key for key, value in now.items() if entry[key] != value]
        # Its norm's last bit is the BLAS's.
        v = direction(3 * len(FORMALDEHYDE_SKEW))
        if numpy.abs(v - entry["direction"]).max() > 1e-15:
            differ.append("direction")
        if differ:
            raise SystemExit(f"{name}: {differ} differ from the committed: write it")
        ran = {key: old["provenance"][key] for key in ("card", "revision")}
        kept[name] = {"provenance": ran, **entry}
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--binary", type=pathlib.Path, default=ROOT / "target/release/fbf"
    )
    parser.add_argument(
        "--time",
        action="store_true",
        help="time one Hessian of each case and write nothing",
    )
    parser.add_argument(
        "--case",
        action="append",
        choices=sorted(CASES),
        help="run these cases and keep the committed others",
    )
    args = parser.parse_args()
    names = sorted(set(args.case or CASES))
    revision = git("rev-parse", "--short=12", "HEAD")
    rest = sorted(set(CASES) - set(names))
    out: dict = {"cases": committed(rest) if rest else {}}
    card = None
    arrays = {}
    with tempfile.TemporaryDirectory(prefix="casscf_cubic_") as scratch:
        for name in names:
            runner = Runner(args.binary, pathlib.Path(scratch))
            if args.time:
                runner.hessian(CASES[name], FORMALDEHYDE_SKEW)
                print(f"{name}: one Hessian {runner.seconds:.1f} s", flush=True)
                continue
            entry, d = reference(runner, name, CASES[name])
            entry["hessians"] = runner.count
            entry["seconds"] = round(runner.seconds, 1)
            entry["gradient_norm"] = runner.gradient
            entry["response_residual"] = runner.response
            card = runner.card
            entry["provenance"] = {"card": card, "revision": revision}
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
        "revision": revision,
        "seconds": round(sum(c["seconds"] for c in out["cases"].values()), 1),
    }
    (DATA / f"{STEM}.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
