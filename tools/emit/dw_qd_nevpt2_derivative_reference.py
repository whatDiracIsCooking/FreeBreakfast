#!/usr/bin/env python3
"""Write mcscf/gpu/tests/data/dw_qd_nevpt2/dw_qd_nevpt2.json: the
dynamically weighted QD-NEVPT2 gradient's and coupling's references
(docs/nevpt2_gradient.md; #3310), differences of this tree's own energy.

**The runs.** The `free-breakfast` binary, `[casscf] dynamic_weights_beta`
under `[nevpt2] quasi_degenerate = true`, at R0 and at R0 + k h d, k = -4,
-2, -1, 1, 2, 4: the skew H2CO SA-3 of `qd_nevpt2.json`'s
`h2co_skew_ccpvdz_sa3_dw` (its `atoms_bohr`), CAS(4,3), cc-pVDZ over
cc-pVDZ-JKFIT, unscreened (`[eri] schwarz_threshold = 0`, so no shell pair
enters or leaves between points), the CASSCF converged to ||g|| < 1e-10
(`CONV_TOL_GRAD`), at beta = 3 and 10 Eh^-1. Each point runs the chain
once with SC, then once more with PC over the first run's SCF and CASSCF
(`[scf] load` and `[casscf] load`): SC and PC share the CASSCF. A
displaced run starts from its own SCF, the frontier orbitals active, as
R0's does; the matching guard below catches a different space.

**The direction** d is a seeded random unit displacement of all the atoms
(`SEED`) with the rigid motions projected out (the three translations and
the three rotations about the centroid), so it moves no energy by
translation or rotation alone.

**Matching and signs.** At each point the CASSCF roots are matched to
R0's by the CI overlaps S_IJ = <I(R0)|J(R)> (`casscf_nac_reference`'s
`ci_overlap`, over the mixed AO overlap, the binary's orbitals and CI put
in PySCF's AO order): the tool refuses a point where |S_II| < `MATCH`
(a root swapped), and phases each root J by the sign of S_JJ. H_eff is
carried into those phases (D H_eff D), its eigenvectors with it, and each
eigenvector K is signed and matched to R0's by R_K(R0) . R_K(R), refused
under `MATCH` (an H_eff state swapped). PC's dropped counts of each root's
classes must equal R0's at every point (a rank change).

**What is differenced**, along s = k h, by the five-point central
difference at h (k = -2, -1, 1, 2), beside it the three-point one at h and
the five-point one at 2h (k = -4, -2, 2, 4):

- `gradient`: each QD state's energy E_K, so d . grad E_K; beside it
  R_K^T (d . grad H_eff) R_K, the Hellmann-Feynman form of the same
  number, checked within `ERROR_BAR`.
- `heff_coupling`: d . h_PQ = R_P^T (d . grad H_eff) R_Q at R0's R, for
  P < Q, the coupling's numerator (H_eff is symmetric, so h_PQ = h_QP), as
  `cpp-final:tools/qd_nevpt2_gradient`'s `--coupling` takes it.
- `overlap_coupling`: d . (d^NEV + d^CAS)_PQ, the difference of the
  zeroth-order states' overlaps M_PQ(s) = R_P(R0)^T S(s) R_Q(s), for every
  ordered pair P != Q: R_P^T (d S) R_Q is d^CAS and R_P^T d R_Q is d^NEV.
  Checked antisymmetric within `ERROR_BAR`.

d^PT2 has no difference oracle at dynamic weights without a brute-force
first-order wave function, and this case's full determinant space (16
electrons in 38 orbitals) admits none: no d^PT2 is written.

**Error estimates.** Each value's estimate is |five-point at h -
five-point at 2h|, sixteen times the h^4 truncation it bounds, plus
NOISE / h, the energies', H_eff's and overlaps' 1e-10 over the step, as
`cpp-final:tools/qd_nevpt2_gradient`'s `richardson` takes it; the tool
refuses to write one over `ERROR_BAR` (hartree/bohr, bohr^-1): a larger
one means a displaced run did not converge. The three-point value is
recorded beside it, not used in it: SC's overlap coupling of states 0 and
1 at beta = 10 has a third derivative near 80 bohr^-3 (SC's H_eff_01, ~3e-5
Eh, curves over 1e-3 bohr), so |five - three| is 3.5e-6 at h = 5e-4 and
cannot fall under 1e-6 at any step before NOISE / h rises over it, though
its five-point values at 5e-4 and 1e-3 agree to 2.5e-6, 1.6e-7 of
truncation. The step is 2.5e-4 bohr, not 5e-3: that coupling's
five-point values at 5e-4 and 1e-3 already part by 2.5e-6, so at 5e-3 and
1e-2 the estimate would be far past its bar. At 2.5e-4 the truncation
term is a few 1e-7 at most and the noise floor 4e-7. The runs take
seconds, so the stencil is never cut.

**At R0** the weights and SC's and PC's QD energies are checked against
`qd_nevpt2.json`'s `h2co_skew_ccpvdz_sa3_dw` (beta = 3) within `GOLDEN`;
beta = 10 has no golden.

Run on one CUDA card holding its locks, the binary built release:

    cmake --preset cuda && cmake --build --preset cuda
    cargo build --release --locked -p fb-steps --bin free-breakfast
    OMP_NUM_THREADS=6 uv run --frozen --group tools python \\
        tools/emit/dw_qd_nevpt2_derivative_reference.py

`--time` times one displaced point (SC and PC) and writes nothing;
`--runs DIR` keeps each run's output there and reuses one already there,
so the set can be run a beta at a time (`--beta`) and assembled after.
Re-run it to regenerate; the file is never hand-edited.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile
import time

import numpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import casscf_nac_reference as nac  # noqa: E402
from casscf_gradient_reference import BASES, molecule  # noqa: E402
from casscf_reference import molecule_reference, tree_rows  # noqa: E402
from scf_reference import pyscf_basis  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
OUT = DATA / "dw_qd_nevpt2"
STEM = "dw_qd_nevpt2"
GOLDEN_CASE = "h2co_skew_ccpvdz_sa3_dw"
COMMAND = (
    "OMP_NUM_THREADS=6 uv run --frozen --group tools python "
    "tools/emit/dw_qd_nevpt2_derivative_reference.py"
)
# Angstrom per bohr, CODATA 2018: the inverse of fb_core::constants'
# BOHR_PER_ANGSTROM, which the xyz reader multiplies by.
ANGSTROM_PER_BOHR = 0.529177210903

BETAS = (3.0, 10.0)
NCAS, NELECAS, NROOTS = 3, 4, 3
BASIS, AUX_BASIS = "cc-pvdz", "cc-pvdz-jkfit"
# The CASSCF's ||g|| and |dE| at convergence.
CONV_TOL_GRAD = 1e-10
CONV_TOL = 1e-12
# The direction's seed, the step (bohr) and the stencil's points.
SEED = 3310
STEP = 2.5e-4
POINTS = (-4, -2, -1, 1, 2, 4)
# The energies', H_eff's and overlaps' error, and the most a recorded
# estimate may be.
NOISE = 1e-10
ERROR_BAR = 1e-6
# The least |overlap| of a matched root or QD state with its own at R0.
MATCH = 0.99
# R0's weights and QD energies against qd_nevpt2.json's.
GOLDEN = 1e-7
# The tree's orbitals and CI at R0 against themselves: C^T S C and the CI
# overlaps are the identity.
SELF = 1e-8


def rigid_free_direction(atoms: list) -> numpy.ndarray:
    """The seeded random unit displacement, n_atom x 3, translations and
    rotations about the centroid projected out."""
    coords = numpy.array([r for _, r in atoms], dtype=float)
    n = coords.size
    d = numpy.random.default_rng(SEED).standard_normal(n)
    centred = coords - coords.mean(axis=0)
    rigid = []
    for axis in numpy.eye(3):
        rigid.append(numpy.tile(axis, len(atoms)))
        rigid.append(numpy.cross(axis, centred).ravel())
    q, _ = numpy.linalg.qr(numpy.array(rigid).T)
    d -= q @ (q.T @ d)
    return (d / numpy.linalg.norm(d)).reshape(-1, 3)


def xyz_text(atoms: list) -> str:
    """The xyz document of `atoms` (bohr), in Angstrom, every digit kept."""
    lines = [str(len(atoms)), "dw_qd_nevpt2_derivative_reference.py"]
    for symbol, position in atoms:
        lines.append(
            " ".join([symbol, *(repr(c * ANGSTROM_PER_BOHR) for c in position)])
        )
    return "\n".join(lines) + "\n"


def config_text(beta: float, contraction: str) -> str:
    """A point's config: SC runs the chain, PC loads SC's SCF and CASSCF
    from `../sc/fbf_output`."""
    pc = contraction == "pc"
    load = "load = true\n" if pc else ""
    head = 'input = "../sc/fbf_output"\n' if pc else ""
    return (
        f'{head}output = "fbf_output"\n\n'
        '[molecule]\nxyz = "molecule.xyz"\n\n'
        f'[basis]\nname = "{BASIS}"\n\n'
        f'[eri]\naux_basis = "{AUX_BASIS}"\nschwarz_threshold = 0.0\n\n'
        f"[scf]\n{load}commutator_tolerance = 1e-10\nenergy_tolerance = 1e-12\n\n"
        f"[casscf]\n{load}ncas = {NCAS}\nnelecas = {NELECAS}\nnroots = {NROOTS}\n"
        f"dynamic_weights_beta = {beta!r}\nconv_tol = {CONV_TOL!r}\n"
        f"conv_tol_grad = {CONV_TOL_GRAD!r}\nmax_cycle = 200\n\n"
        f'[nevpt2]\nquasi_degenerate = true\ncontraction = "{contraction}"\n'
    )


def moved(atoms: list, step: numpy.ndarray) -> list:
    """`atoms` moved by `step` (bohr, n_atom x 3)."""
    return [
        (symbol, tuple(float(c) for c in numpy.add(position, step[a])))
        for a, (symbol, position) in enumerate(atoms)
    ]


class Runner:
    """Runs the binary at a point, SC then PC, keeping each run's output
    under `runs` and reusing one already there."""

    def __init__(self, binary: pathlib.Path, runs: pathlib.Path) -> None:
        self.binary = binary
        self.runs = runs
        self.count = 0
        self.seconds = 0.0

    def run(self, where: pathlib.Path, atoms: list, beta: float, contraction: str):
        out = where / contraction / "fbf_output"
        if (out / "nevpt2.json").is_file():
            return out
        (where / contraction).mkdir(parents=True, exist_ok=True)
        if out.exists():
            subprocess.run(["rm", "-rf", str(out)], check=True)
        (where / contraction / "molecule.xyz").write_text(xyz_text(atoms))
        config = where / contraction / "run.toml"
        config.write_text(config_text(beta, contraction))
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
        return out

    def point(self, beta: float, k: int, atoms: list) -> dict:
        """The point's CASSCF and both contractions' QD results."""
        where = self.runs / f"h{STEP:g}" / f"beta{beta:g}" / f"k{k:+d}"
        sc = self.run(where, atoms, beta, "sc")
        pc = self.run(where, atoms, beta, "pc")
        cas = json.loads((sc / "casscf.json").read_text())
        point = {
            "atoms": atoms,
            "casscf": cas,
            "mo": numpy.load(sc / "casscf_orbitals.npy"),
            "ci": numpy.load(sc / "casscf_ci.npy"),
        }
        for name, out in (("sc", sc), ("pc", pc)):
            record = json.loads((out / "nevpt2.json").read_text())
            qd = record["quasi_degenerate"]
            point[name] = {
                "heff": numpy.array(qd["effective_hamiltonian"]),
                "energies": numpy.array(qd["energies"]),
                # Row K is state K's components over the roots.
                "vectors": numpy.array(qd["vectors"]).T,
                "dropped": [
                    [c.get("dropped") for c in root["classes"]]
                    for root in record["roots"]
                ],
            }
        pc_cas = json.loads((pc / "casscf.json").read_text())
        assert pc_cas["energies"] == cas["energies"], "PC's CASSCF is not SC's"
        return point


def tree_basis(atoms: list, mol) -> tuple[numpy.ndarray, numpy.ndarray]:
    """For each of the tree's AOs its PySCF row and its contraction norm:
    a tree AO is its PySCF one times the norm (`nac.tree_orbitals`)."""
    symbols = {symbol for symbol, _ in atoms}
    shells = pyscf_basis(BASES[BASIS], symbols)
    order = tree_rows(mol, atoms, shells)
    contraction_norms = molecule_reference().contraction_norms
    norms = numpy.array(
        [d for symbol, _ in atoms for d in contraction_norms(shells[symbol])]
    )
    return order, norms


def pyscf_orbitals(c: numpy.ndarray, order, norms) -> numpy.ndarray:
    """The tree's orbitals `c` in PySCF's AO order and normalization."""
    out = numpy.empty_like(c)
    out[order, :] = c * norms[:, None]
    return out


def ci_matrices(ci: numpy.ndarray) -> list:
    """`casscf_ci.npy`'s columns as (alpha string, beta string) matrices."""
    n = round(ci.shape[0] ** 0.5)
    assert n * n == ci.shape[0] and ci.shape[1] == NROOTS
    return [ci[:, r].reshape(n, n) for r in range(NROOTS)]


def overlaps(p0: dict, p: dict, ncore: int) -> numpy.ndarray:
    """<I(R0)|J(R)> over every root pair."""
    mols = [molecule({"atoms": q["atoms"], "basis": BASIS}) for q in (p0, p)]
    order, norms = tree_basis(p0["atoms"], mols[0])
    mo0, mo = (pyscf_orbitals(q["mo"], order, norms) for q in (p0, p))
    ci0, ci = ci_matrices(p0["ci"]), ci_matrices(p["ci"])
    half = (NELECAS // 2, NELECAS // 2)
    return nac.ci_overlap(mols[0], mo0, ci0, mols[1], mo, ci, ncore, NCAS, half)


def stencil(series: dict) -> tuple:
    """The five-point central difference of `series` (keyed by k) at h,
    the three-point one at h, the five-point one at 2h, and the error
    estimate."""
    five = (series[-2] - 8 * series[-1] + 8 * series[1] - series[2]) / (12 * STEP)
    three = (series[1] - series[-1]) / (2 * STEP)
    coarse = (series[-4] - 8 * series[-2] + 8 * series[2] - series[4]) / (24 * STEP)
    return five, three, coarse, numpy.abs(five - coarse) + NOISE / STEP


def record(five, three, coarse, estimate, **keys) -> dict:
    return {
        **keys,
        "directional": float(five),
        "three_point": float(three),
        "five_point_2h": float(coarse),
        "error_estimate": float(estimate),
    }


def matched(p0: dict, p: dict, ncore: int, name: str) -> dict:
    """The point's overlaps, H_eff and QD vectors in R0's phases, a swap
    refused."""
    s = overlaps(p0, p, ncore)
    diagonal = numpy.diag(s)
    assert numpy.abs(diagonal).min() > MATCH, f"{name}: a root swapped: {diagonal}"
    sign = numpy.sign(diagonal)
    out = {"s": s * sign[None, :], "match": float(numpy.abs(diagonal).min())}
    for c in ("sc", "pc"):
        heff = sign[:, None] * p[c]["heff"] * sign[None, :]
        vectors = sign[:, None] * p[c]["vectors"]
        dots = numpy.einsum("ik,ik->k", p0[c]["vectors"], vectors)
        assert numpy.abs(dots).min() > MATCH, f"{name} {c}: an H_eff state swapped"
        vectors = vectors * numpy.sign(dots)[None, :]
        assert p[c]["dropped"] == p0[c]["dropped"], f"{name} {c}: PC's cut moved"
        out[c] = {
            "heff": heff,
            "energies": p[c]["energies"],
            "vectors": vectors,
            "match": float(numpy.abs(dots).min()),
        }
    return out


def beta_case(runner: Runner, atoms: list, d: numpy.ndarray, beta: float) -> dict:
    """One beta's entry."""
    name = f"beta {beta:g}"
    p0 = runner.point(beta, 0, atoms)
    cas = p0["casscf"]
    ncore = cas["n_core"]
    # The tree's orbitals and CI against themselves.
    self_overlap = overlaps(p0, p0, ncore)
    self_miss = float(numpy.abs(self_overlap - numpy.eye(NROOTS)).max())
    assert self_miss < SELF, f"{name}: <I(R0)|J(R0)> off the identity by {self_miss}"
    points = {k: runner.point(beta, k, moved(atoms, k * STEP * d)) for k in POINTS}
    match = {k: matched(p0, p, ncore, f"{name} k {k}") for k, p in points.items()}
    entry = {
        "beta": beta,
        "configs": {c: config_text(beta, c) for c in ("sc", "pc")},
        "casscf_energies": cas["energies"],
        "weights": cas["weights"],
        "gradient_norm": cas["gradient_norm"],
        "ncore": ncore,
        "displaced": [
            {
                "k": k,
                "casscf_energies": points[k]["casscf"]["energies"],
                "weights": points[k]["casscf"]["weights"],
                "gradient_norm": points[k]["casscf"]["gradient_norm"],
                "root_match": match[k]["match"],
                "state_match": {c: match[k][c]["match"] for c in ("sc", "pc")},
            }
            for k in POINTS
        ],
        "checks": {"self_overlap": self_miss},
    }
    worst = 0.0
    for c in ("sc", "pc"):
        r0 = p0[c]["vectors"]
        energies = {k: match[k][c]["energies"] for k in POINTS}
        heff = {k: match[k][c]["heff"] for k in POINTS}
        # In R0's QD basis: R^T H_eff R and R0^T S R.
        projected = {k: r0.T @ heff[k] @ r0 for k in POINTS}
        zeroth = {k: r0.T @ match[k]["s"] @ match[k][c]["vectors"] for k in POINTS}
        e5, e3, e10, ee = stencil(energies)
        h5, h3, h10, he = stencil(projected)
        m5, m3, m10, me = stencil(zeroth)
        hf = float(numpy.abs(e5 - numpy.diag(h5)).max())
        antisymmetry = float(numpy.abs(m5 + m5.T).max())
        assert hf < ERROR_BAR, f"{name} {c}: Hellmann-Feynman miss {hf}"
        assert antisymmetry < ERROR_BAR, f"{name} {c}: antisymmetry {antisymmetry}"
        n = NROOTS
        gradient = [
            record(
                e5[k], e3[k], e10[k], ee[k], state=k, hellmann_feynman=float(h5[k, k])
            )
            for k in range(n)
        ]
        heff_coupling = [
            record(h5[p, q], h3[p, q], h10[p, q], he[p, q], bra=p, ket=q)
            for p in range(n)
            for q in range(p + 1, n)
        ]
        overlap_coupling = [
            record(m5[p, q], m3[p, q], m10[p, q], me[p, q], bra=p, ket=q)
            for p in range(n)
            for q in range(n)
            if p != q
        ]
        for r in gradient + heff_coupling + overlap_coupling:
            worst = max(worst, r["error_estimate"])
        entry[c] = {
            "heff": p0[c]["heff"].tolist(),
            "energies": p0[c]["energies"].tolist(),
            "vectors": r0.T.tolist(),
            "dropped": p0[c]["dropped"] if c == "pc" else None,
            "gradient": gradient,
            "heff_coupling": heff_coupling,
            "overlap_coupling": overlap_coupling,
        }
        entry["checks"][f"{c}_hellmann_feynman"] = hf
        entry["checks"][f"{c}_antisymmetry"] = antisymmetry
    entry["checks"]["error_estimate"] = worst
    assert worst < ERROR_BAR, f"{name}: an error estimate {worst} over {ERROR_BAR}"
    return entry


def golden_checks(golden: dict, entry: dict) -> dict:
    """R0's weights and QD energies against qd_nevpt2.json's case."""
    found = {
        "weights": max(
            abs(a - b) for a, b in zip(entry["weights"], golden["weights"], strict=True)
        )
    }
    for c in ("sc", "pc"):
        found[f"{c}_energies"] = max(
            abs(a - b)
            for a, b in zip(entry[c]["energies"], golden[c]["eigenvalues"], strict=True)
        )
    for key, miss in found.items():
        assert miss < GOLDEN, f"R0's {key} {miss} off qd_nevpt2.json's"
    return found


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--binary", type=pathlib.Path, default=ROOT / "target/release/free-breakfast"
    )
    parser.add_argument("--runs", type=pathlib.Path, help="keep and reuse the runs")
    parser.add_argument("--beta", type=float, help="run one beta's points alone")
    parser.add_argument(
        "--time", action="store_true", help="time one point and write nothing"
    )
    parser.add_argument("--out", type=pathlib.Path, default=OUT)
    args = parser.parse_args()
    goldens = json.loads((DATA / "qd_nevpt2" / "qd_nevpt2.json").read_text())
    (golden,) = [c for c in goldens["cases"] if c["name"] == GOLDEN_CASE]
    assert golden["dynamic_weights_beta"] == BETAS[0]
    atoms = [(symbol, tuple(r)) for symbol, r in golden["atoms_bohr"]]
    d = rigid_free_direction(atoms)
    with tempfile.TemporaryDirectory(prefix="dw_qd_nevpt2_") as scratch:
        runner = Runner(args.binary, args.runs or pathlib.Path(scratch))
        if args.time:
            runner.point(BETAS[0], 1, moved(atoms, STEP * d))
            whole = 2 * len(BETAS) * (len(POINTS) + 1)
            print(
                f"one point (SC and PC): {runner.seconds:.1f} s over {runner.count} "
                f"runs; the set's {whole} runs about "
                f"{runner.seconds * whole / max(runner.count, 1) / 60:.1f} min"
            )
            return
        betas = [args.beta] if args.beta is not None else BETAS
        cases = [beta_case(runner, atoms, d, beta) for beta in betas]
        print(f"{runner.count} runs, {runner.seconds:.0f} s", flush=True)
        if args.beta is not None:
            return
    cases[0]["checks"]["golden"] = golden_checks(golden, cases[0])
    card = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", "0"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    out = {
        "molecule": GOLDEN_CASE,
        "atoms": [[s, list(r)] for s, r in atoms],
        "basis": BASIS,
        "aux_basis": AUX_BASIS,
        "ncas": NCAS,
        "nelecas": NELECAS,
        "nroots": NROOTS,
        "seed": SEED,
        "direction": d.tolist(),
        "step": STEP,
        "points": list(POINTS),
        "noise": NOISE,
        "error_bar": ERROR_BAR,
        "brute_force_pt2": None,
        "cases": cases,
        "provenance": {
            "command": COMMAND,
            "card": card,
            "revision": git("rev-parse", "--short=12", "HEAD"),
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{STEM}.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
