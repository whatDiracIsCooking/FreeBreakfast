#!/usr/bin/env python3
"""The finite-difference goldens of the DLPNO-CCSD gradient (#6198).

Writes `data/gradient/<name>.json`, for h2o, h2o_dimer and butane of
`../../mp2/reference/data/molecules.json`: the nuclear gradient of the
canonical frozen-core DF-CCSD correlation energy over cc-pVDZ-JKFIT, every
Cartesian coordinate by the four-point central difference at 5e-3 bohr, and
the four energies of each. `data/README.md` has the layout.

PySCF has no DF-CCSD gradient, so the reference is a difference of the
energy, as the MP2 gradient's is. The stencil, the displacements and the
staged DF-RHF are `../../mp2_gradient/reference/gradients.py`'s, imported;
the CCSD is what `../../ccsd/reference/ccsd.py` runs, with its in-core
ladder: PySCF's `cc.CCSD` on the density-fitted SCF, the Fock matrix
`diag(ε)`. It stops tighter than there, since the difference divides an
energy's error by the step.

Each SCF starts from the reference geometry's density, each CCSD from its own
MP2 amplitudes. Starting that from the reference's amplitudes saves a few
iterations and costs accuracy: what is left of the error is then odd in the
displacement, and the stencil keeps it (`notes/goldens.md`).

An independent look at h2o: `steps/tests/data/ccsd_gradient_dense.py`'s
analytic DF-CCSD gradient at the same geometry less PySCF's DF-RHF one, kept
beside the difference as `analytic`.

The energies are independent, one process each of a pool of `--workers`,
one BLAS thread a worker. The run prints an estimate from the first energy
and keeps every finished coordinate in `data/gradient/<name>.partial.json`:
a stopped run started again goes on from there, and the file goes when the
golden is written. From the worktree root, all three or the named ones:

    OMP_NUM_THREADS=1 uv run --group tools --python 3.13 python \\
        experimental/dlpno/ccsd_gradient/reference/gradients.py \\
        [--workers 2] [--check] [name ...]
"""

from __future__ import annotations

import argparse
import importlib.util
import multiprocessing
import pathlib
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
DLPNO = HERE.parents[1]


def _load(name: str, path: pathlib.Path):
    """The module at `path` as `name`: the MP2 script is a `gradients` too."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# First: it sets the thread counts before numpy loads, and finds `common`.
mp2_gradients = _load(
    "mp2_gradients", DLPNO / "mp2_gradient" / "reference" / "gradients.py"
)
ccsd = _load("dlpno_ccsd_reference", DLPNO / "ccsd" / "reference" / "ccsd.py")

import common  # noqa: E402
import numpy as np  # noqa: E402

DATA = HERE / "data"
DENSE = common.ROOT / "steps" / "tests" / "data" / "ccsd_gradient_dense.py"
GRADIENTS = mp2_gradients.GRADIENTS
STEP, OFFSETS = mp2_gradients.STEP, mp2_gradients.OFFSETS
ANALYTIC = "h2o"  # the molecule the dense script is run on

CONV_TOL = 1e-11  # the CCSD energy's change, hartree
CONV_TOL_NORMT = 1e-9  # the amplitudes' change, as a norm
SETTINGS = {
    "step": STEP,
    "scf_conv_tol": mp2_gradients.CONV_TOL,
    "scf_conv_tol_grad": mp2_gradients.CONV_TOL_GRAD,
    "conv_tol": CONV_TOL,
    "conv_tol_normt": CONV_TOL_NORMT,
}

SUM_RULE_BAR = 1e-8  # Eh/bohr: the energies' 1e-11 over the step
ANALYTIC_BAR = 1e-7  # Eh/bohr: the stencil's truncation
REFERENCE_BAR = 1e-8  # Eh, against `../ccsd`'s energy at its looser SCF
MP2_BAR = 1e-9  # Eh: two DF-MP2 programs over one SCF
CHECK_TOL = 1e-8


def scaled_diis(cycles: int):
    """PySCF's DIIS with its error matrix scaled by the largest diagonal
    element, which leaves the coefficients the same. PySCF drops every
    direction of the unscaled matrix under 1e-14, so once the amplitudes'
    change is below 1e-7 it extrapolates nothing, and the last digits come
    by plain iteration."""
    from pyscf import lib

    class Scaled(lib.diis.DIIS):
        def extrapolate(self, nd=None):
            block = self._H[1:, 1:]
            kept = block.copy()
            block /= kept.diagonal().max()
            out = super().extrapolate(nd)
            block[:] = kept
            return out

    diis = Scaled(incore=True)
    diis.space = cycles
    return diis


def solve(entry: dict, dm0=None, fitted: bool = False) -> dict:
    """The frozen-core DF-CCSD of `entry`, its SCF started from the density
    `dm0`: both correlation energies, the dimensions and the CCSD's cycles.
    With `fitted`, every integral class is held to `ccsd.py`'s own fit."""
    from pyscf import cc
    from pyscf.cc import dfccsd

    tree, aux, mf, e_mp2 = mp2_gradients.solve(entry, dm0)
    n_frozen = mp2_gradients.frozen_count(entry)
    c, eps = mf.mo_coeff, np.asarray(mf.mo_energy)
    mycc = cc.CCSD(mf, frozen=n_frozen)
    assert isinstance(mycc, dfccsd.RCCSD), type(mycc)
    mycc.conv_tol, mycc.conv_tol_normt = CONV_TOL, CONV_TOL_NORMT
    mycc.max_cycle, mycc.diis = 100, scaled_diis(8)
    eris = mycc.ao2mo(c)
    eris.fock = np.diag(eps[n_frozen:])
    eris.mo_energy = eps[n_frozen:].copy()
    nocc = tree.mol.nelectron // 2 - n_frozen
    if fitted:
        b = ccsd.fitted(tree, aux, c[:, n_frozen:])
        assert ccsd.fitted_everywhere(eris, b, nocc) < ccsd.FITTED_TOL
    eris._contract_vvvv_t2 = ccsd.in_core_ladder(eris)
    fitted_mp2 = float(mycc.init_amps(eris)[0])
    assert abs(fitted_mp2 - e_mp2) < MP2_BAR, (fitted_mp2, e_mp2)
    e_corr = float(mycc.kernel(eris=eris)[0])
    assert mycc.converged
    return {
        "e_corr": e_corr,
        "e_mp2": e_mp2,
        "n_valence": nocc,
        "n_virtual": eps.size - n_frozen - nocc,
        "naux": aux.nao,
        "cycles": mycc.cycles,
    }


def reference_energy(name: str) -> dict:
    """`solve` of `name` at its own geometry."""
    density = mp2_gradients.reference_density(name)
    return solve(common.molecule(name), density, fitted=True)


def coordinate_energy(task: tuple[str, int, int]) -> tuple[dict, float]:
    """`solve` of `name` with `coordinate` moved by `offset` steps, and the
    seconds it took."""
    name, coordinate, offset = task
    density = mp2_gradients.reference_density(name)
    start = time.perf_counter()
    entry = common.molecule(name)
    displacement = np.zeros(3 * len(entry["atoms"]))
    displacement[coordinate] = offset * STEP
    got = solve(mp2_gradients.moved(entry, displacement), density)
    return got, time.perf_counter() - start


def analytic_gradient(name: str) -> dict:
    """The dense script's analytic DF-CCSD gradient of `name` less PySCF's
    DF-RHF one, `3N` numbers, and the correlation energy it is of."""
    dense = _load("ccsd_gradient_dense", DENSE)
    entry = common.molecule(name)
    mf = dense.converge([(s, tuple(r)) for s, r in entry["atoms"]])
    system = dense.System(mf, mp2_gradients.frozen_count(entry))
    cc, _ = dense.amplitudes(system)
    l1, l2, _ = dense.solve_lambda(system, cc.t1, cc.t2)
    q = dense.equations(system, cc.t1, cc.t2, l1, l2)
    relaxed = dense.response(system, q["d"], q["g3"])
    _, total, _ = dense.gradient_terms(system, relaxed)
    scf = mf.nuc_grad_method()
    assert scf.auxbasis_response  # the metric's and the fit's derivatives
    return {
        "e_corr": float(cc.e_corr),
        "gradient": (total - scf.kernel()).ravel().tolist(),
    }


def coordinate_energies(pool, name: str, workers: int, partial: pathlib.Path):
    """The energies `[coordinate, offset]` of `name`, the finished
    coordinates read from `partial` and each new one added to it."""
    n = 3 * len(common.molecule(name)["atoms"])
    done: dict[str, list[float]] = {}
    if partial.exists():
        kept = common.load_json(partial.name, partial.parent)
        assert kept["settings"] == SETTINGS, f"{partial}: another run's settings"
        done = kept["energies"]
        print(f"{name}: {len(done)} of {n} coordinates from {partial.name}")
    left = [x for x in range(n) if str(x) not in done]
    tasks = [(name, x, offset) for x in left for offset in OFFSETS]
    mp2 = common.load_json(f"gradient/{name}.json", mp2_gradients.DATA)["e_corr_df_mp2"]
    row: list[float] = []
    for k, (task, got) in enumerate(
        zip(tasks, pool.imap(coordinate_energy, tasks, 1), strict=True)
    ):
        _, x, offset = task
        point, seconds = got
        # The same points as the MP2 gradient's golden.
        assert abs(point["e_mp2"] - mp2[x][OFFSETS.index(offset)]) < MP2_BAR, task
        if k == 0:
            minutes = seconds * len(tasks) / workers / 60
            print(
                f"{name}: one energy {seconds:.1f} s, {point['cycles']} cycles; "
                f"{len(tasks)} on {workers} workers, about {minutes:.1f} min",
                flush=True,
            )
        row.append(point["e_corr"])
        if len(row) == len(OFFSETS):
            done[str(x)], row = row, []
            kept = {"settings": SETTINGS, "energies": done}
            common.write_json(partial.name, kept, partial.parent)
            print(f"{name}: coordinate {x}, {len(done)} of {n}", flush=True)
    return np.array([done[str(x)] for x in range(n)])


def write_gradient(pool, name: str, data: pathlib.Path, workers: int) -> None:
    start = time.perf_counter()
    ref = pool.apply(reference_energy, (name,))
    golden = common.load_json(f"{name}/golden.json", ccsd.DATA)
    for key in ("n_valence", "n_virtual", "naux"):
        assert ref[key] == golden[key], (name, key)
    apart = abs(ref["e_corr"] - golden["e_corr_df_ccsd"])
    assert apart < REFERENCE_BAR, (name, apart)
    partial = data / "gradient" / f"{name}.partial.json"
    energies = coordinate_energies(pool, name, workers, partial)
    gradient = energies @ np.array(mp2_gradients.WEIGHTS) / STEP
    total = np.abs(gradient.reshape(-1, 3).sum(axis=0)).max()
    out = {
        "name": name,
        **SETTINGS,
        "n_valence": ref["n_valence"],
        "n_virtual": ref["n_virtual"],
        "naux": ref["naux"],
        "e_corr_reference": ref["e_corr"],
        "e_corr_df_ccsd": energies.tolist(),
        "gradient": gradient.tolist(),
    }
    line = (
        f"{name:10s} {gradient.size:2d} coordinates  max |g| "
        f"{np.abs(gradient).max():.6f}  reference {apart:.1e}  sum rule {total:.1e}"
    )
    if name == ANALYTIC:
        analytic = pool.apply(analytic_gradient, (name,))
        out["analytic"] = analytic["gradient"]
        error = np.abs(np.array(analytic["gradient"]) - gradient).max()
        line += f"  analytic {error:.1e}"
        assert abs(analytic["e_corr"] - ref["e_corr"]) < REFERENCE_BAR, analytic
        assert error < ANALYTIC_BAR, (name, error)
    print(f"{line}  ({time.perf_counter() - start:.1f} s)", flush=True)
    assert total < SUM_RULE_BAR, (name, total)
    common.write_json(f"gradient/{name}.json", out, data)
    partial.unlink()


def write_all(names: list[str], data: pathlib.Path, workers: int) -> None:
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for name in names:
            write_gradient(pool, name, data, workers)


def check(names: list[str], workers: int) -> int:
    """Regenerate `names` into a temporary directory and compare them with
    the committed files at `CHECK_TOL` absolute."""
    failures: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        fresh = pathlib.Path(tmp)
        write_all(names, fresh, workers)
        for name in names:
            got, want = (
                common.load_json(f"gradient/{name}.json", root)
                for root in (fresh, DATA)
            )
            if set(got) != set(want):
                failures.append(f"{name}: keys {set(got) ^ set(want)}")
                continue
            for key, committed in want.items():
                if isinstance(committed, str | int) or key in SETTINGS:
                    if got[key] != committed:
                        failures.append(f"{name}: {key} {got[key]!r} != {committed!r}")
                    continue
                a, b = np.array(got[key]), np.array(committed)
                error = float(np.abs(a - b).max()) if a.shape == b.shape else np.inf
                print(f"  {name:10s} {key:16s} {error:.2e}")
                if not error < CHECK_TOL:
                    failures.append(f"{name}: {key}: max |Δ| {error:.2e}")
    for failure in failures:
        print(f"FAIL {failure}")
    print(f"--check: {len(names)} molecules, {len(failures)} failures")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="regenerate into a temporary directory and compare with data/",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="processes, each on OMP_NUM_THREADS threads (default: 2, on 1)",
    )
    parser.add_argument("names", nargs="*", help=f"of {', '.join(GRADIENTS)}")
    args = parser.parse_args()
    names = args.names or list(GRADIENTS)
    if unknown := set(names) - set(GRADIENTS):
        parser.error(f"not one of {', '.join(GRADIENTS)}: {', '.join(unknown)}")
    start = time.perf_counter()
    status = 0
    if args.check:
        status = check(names, args.workers)
    else:
        write_all(names, DATA, args.workers)
    print(f"gradients.py: {time.perf_counter() - start:.1f} s")
    return status


if __name__ == "__main__":
    sys.exit(main())
