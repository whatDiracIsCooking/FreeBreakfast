#!/usr/bin/env python3
"""Canonical frozen-core DF-CCSDT goldens for DLPNO-CCSDT (#6234).

For each molecule of `NAMES`, over the orbitals and energies of its SCF
golden (read, never rewritten), writes under `data/`:

- `<name>/golden.json`: the canonical frozen-core DF-CCSDT, DF-CCSD and
  DF-(T) correlation energies over cc-pVDZ-JKFIT, the dimensions, the
  solver's tolerances, the shapes of the arrays beside it, and the run's
  seconds, threads and peak memory;
- `<name>/t1.npy`, `t2.npy`, `t3.npy`, for `h2o`: the converged amplitudes
  `t1[i, a]`, `t2[i, j, a, b]` and `t3[ijk, a, b, c]`, ijk over i <= j <= k
  with k fastest, in the golden's canonical orbitals, Fortran order.

The SCF goldens are `../mp2/reference/data/molecules/<name>/`, and for
propane, which `../mp2` does not have, `data/molecules/propane/`, in the
same layout: `--molecule` writes it, with its geometry (`data/molecules.json`),
by `../mp2/reference/molecules.py`'s own functions.

The triples program is PySCF's `cc.rccsdt.RCCSDT`. Its integrals are not
PySCF's: `(pq|rs) = B B` from `../ccsd/reference/ccsd.py`'s own
`B = L⁻¹ (P|pq)` in every class, and the Fock matrix is `diag(ε)` of the
committed energies, so the golden is the CCSDT energy of the C, ε and
three-index integrals the Rust side reads. E(CCSD) is PySCF's `dfccsd` over
the same integrals, which `ccsd.fitted_everywhere` checks class by class,
and must equal `../ccsd`'s golden where it has one; E((T)) is `ccsd_t` at its
amplitudes.

The solver starts from the CCSD amplitudes and T3 = 0. With `--checkpoint
DIR` it saves the amplitudes to `DIR/<name>/` after every iteration, and a
rerun with the same directory goes on from there.

The particle-particle ladder of T3 alone is contracted here rather than by
PySCF (`ladder_by_gemm`, for speed), and checked against it on seeded
amplitudes.

From the worktree root, all of them or the named ones:

    OMP_NUM_THREADS=2 uv run --group tools --python 3.13 python \\
        experimental/dlpno/ccsdt/reference/ccsdt.py [--check] [name ...]
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import resource
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"
for _crate in ("mp2", "ccsd"):
    sys.path.insert(0, str(HERE.parents[1] / _crate / "reference"))

import ccsd  # noqa: E402  (its reference generator)
import common  # noqa: E402  (mp2's, which sets the thread counts first)
import molecules  # noqa: E402  (mp2's reference generator)
import numpy as np  # noqa: E402

NAMES = ["h2o", "h2o_dimer", "h2o_dimer_60", "propane"]
OWN = {"propane": molecules.alkane(3)}  # not among mp2's; atoms in angstrom
CHECK_NAMES = ["h2o", "h2o_dimer"]  # --check's own list: the quick ones
WITH_AMPLITUDES = {"h2o"}

CONV_TOL = 1e-10  # the energy's change
CONV_TOL_NORMT = 1e-8  # the amplitudes' change, as a norm
CONV_TOL_NORMT_STORED = 1e-10  # the same, where the amplitudes are stored
# --check's bars, and that of E(CCSD) against ../ccsd's golden.
CHECK_TOL = 1e-7
CHECK_TOL_ENERGY = 1e-9
RUN_DEPENDENT = ("seconds", "threads", "peak_memory_gb")
LADDER_TOL = 1e-10  # rounding of a sum of v² terms of O(1)


def ladder_by_gemm(rccsdt) -> None:
    """Contract T3's three ladder terms in `rccsdt` as matrix products of
    the one `W[ab, de]`, permuting T3 instead. PySCF's own einsum permutes
    the `v⁴` W for two of the three, once for each ijk, which is most of
    the time at butane's size. Checked against it here."""
    theirs = rccsdt._einsum
    # script: (T3's axes as [de, rest], the result's axes back to abc)
    terms = {
        "abde,dec->abc": ((0, 1, 2), (0, 1, 2)),
        "acde,dbe->abc": ((0, 2, 1), (0, 2, 1)),
        "bcde,ade->abc": ((1, 2, 0), (2, 0, 1)),
    }

    def einsum(backend, script, *tensors, out=None, alpha=1.0, beta=0.0):
        if script not in terms:
            return theirs(backend, script, *tensors, out=out, alpha=alpha, beta=beta)
        w, t = tensors
        assert out is not None and alpha == 1.0 and beta == 1.0, script
        assert w.flags["C_CONTIGUOUS"], script
        v = t.shape[0]
        into, back = terms[script]
        product = w.reshape(v * v, v * v) @ t.transpose(into).reshape(v * v, v)
        out += product.reshape(v, v, v).transpose(back)
        return out

    rng = np.random.default_rng(6234)
    w, t = rng.random((5, 5, 5, 5)), rng.random((5, 5, 5))
    for script in terms:
        got, want = np.zeros((5, 5, 5)), np.zeros((5, 5, 5))
        einsum("numpy", script, w, t, out=got, beta=1.0)
        theirs("numpy", script, w, t, out=want, beta=1.0)
        assert np.abs(got - want).max() < LADDER_TOL, script
    rccsdt._einsum = einsum


def scaled_diis(mycc):
    """PySCF's DIIS with the error overlaps scaled to O(1) before they are
    solved, which does not change the exact solution. PySCF drops their
    eigenvalues below an absolute 1e-14, so from a step norm of 1e-7 on it
    drops all of them, and the iteration wanders at a few 1e-8 where this
    one goes on converging."""
    from pyscf import lib

    class Diis(lib.diis.DIIS):
        def extrapolate(self, nd=None):
            nd = self.get_num_vec() if nd is None else nd
            stored = self._H
            self._H = stored.copy()
            self._H[1:, 1:] /= stored.diagonal()[1 : nd + 1].min()
            try:
                return super().extrapolate(nd)
            finally:
                self._H = stored

    # The vectors are on disk unless they are small: propane's eight pairs
    # are 9 GB.
    diis = Diis(mycc, incore=mycc.vector_size() < 2e7)
    diis.space = mycc.diis_space
    return diis


def write_own_molecules(data: pathlib.Path) -> None:
    """`molecules.json` and `molecules/<name>/` of `OWN`, as mp2's
    `molecules.py` writes its own."""
    table = molecules.table()  # for the bases' names and the units
    table["order"] = list(OWN)
    table["molecules"] = {
        name: {
            "atoms": [
                [s, [float(x) for x in np.asarray(r) / common.ANGSTROM_PER_BOHR]]
                for s, r in atoms
            ],
            "charge": 0,
            "multiplicity": 1,
        }
        for name, atoms in OWN.items()
    }
    common.write_json("molecules.json", table, data)
    for name in OWN:
        print(molecules.generate(name, data), flush=True)


class Checkpoint:
    """The amplitudes after each iteration, in `<folder>/<name>/`; nothing
    is written without a folder."""

    def __init__(self, folder: pathlib.Path | None, name: str):
        self.folder = folder / name if folder else None

    def load(self) -> tuple[list[np.ndarray] | None, float]:
        """The saved amplitudes and the seconds spent on them."""
        if self.folder is None or not (self.folder / "state.json").exists():
            return None, 0.0
        state = json.loads((self.folder / "state.json").read_text())
        folder = self.folder / state["slot"]
        tamps = [np.load(folder / f"t{n}.npy") for n in (1, 2, 3)]
        return tamps, state["seconds"]

    def save(self, tamps, iteration: int, seconds: float) -> None:
        """Into the slot the last one did not use, so that a run killed
        while it writes leaves the last one whole."""
        if self.folder is None:
            return
        state = self.folder / "state.json"
        used = json.loads(state.read_text())["slot"] if state.exists() else "b"
        folder = self.folder / ("a" if used == "b" else "b")
        folder.mkdir(parents=True, exist_ok=True)
        for n, t in enumerate(tamps, 1):
            np.save(folder / f"t{n}.npy", t)
        fresh = self.folder / "state.json.new"
        fresh.write_text(
            json.dumps(
                {"slot": folder.name, "iteration": iteration, "seconds": seconds}
            )
        )
        fresh.replace(state)


def ccsd_and_t(mf, eps, n_frozen: int, b: np.ndarray):
    """E(CCSD), E((T)) and the CCSD amplitudes, as `ccsd.generate` solves
    for them, every class of PySCF's integrals checked against `b`."""
    from pyscf import cc

    mycc = cc.CCSD(mf, frozen=n_frozen)
    mycc.conv_tol, mycc.conv_tol_normt = ccsd.CONV_TOL, ccsd.CONV_TOL_NORMT
    mycc.max_cycle, mycc.diis_space = 100, 8
    eris = mycc.ao2mo(mf.mo_coeff)
    difference = ccsd.fitted_everywhere(eris, b, mycc.nocc)
    assert difference < ccsd.FITTED_TOL, difference
    eris.fock = np.diag(eps[n_frozen:])
    eris.mo_energy = eps[n_frozen:].copy()
    eris._contract_vvvv_t2 = ccsd.in_core_ladder(eris)
    e_ccsd, t1, t2 = mycc.kernel(eris=eris)
    assert mycc.converged
    return float(e_ccsd), float(mycc.ccsd_t(t1, t2, eris)), t1, t2


def generate(name: str, data: pathlib.Path, checkpoint=None, verbose=0) -> str:
    from pyscf import scf
    from pyscf.cc import rccsdt

    start = time.perf_counter()
    source = DATA if name in OWN else common.DATA
    tree, aux = common.mole(name, source), common.aux_mole(name, source)
    ref = common.golden(name, source)
    n_frozen, n_occ = ref["n_frozen"], ref["n_occupied"]
    c = tree.coefficients_from_tree(ref["c"])
    eps = ref["mo_energy"]
    nmo, nocc = eps.size, n_occ - n_frozen
    nvir = nmo - n_occ

    mf = scf.RHF(tree.mol).density_fit(auxbasis=aux.basis)
    mf.mo_coeff, mf.mo_energy = c, eps
    mf.mo_occ = np.where(np.arange(nmo) < n_occ, 2.0, 0.0)
    mf.e_tot, mf.converged = ref["e_rhf"], True

    b = ccsd.fitted(tree, aux, c[:, n_frozen:])
    e_ccsd, e_t, *singles_doubles = ccsd_and_t(mf, eps, n_frozen, b)
    if name not in OWN:
        want = common.load_json(f"{name}/golden.json", ccsd.DATA)["e_corr_df_ccsd"]
        assert abs(e_ccsd - want) < CHECK_TOL_ENERGY, (name, e_ccsd, want)

    # ⟨pq|rs⟩ = (pr|qs), the order PySCF's triples programs read.
    eris = rccsdt._PhysicistsERIs(tree.mol)
    n = nmo - n_frozen
    b = b.reshape(-1, n * n)
    eris.pppp = np.ascontiguousarray((b.T @ b).reshape(n, n, n, n).swapaxes(1, 2))
    del b
    eris.mo_coeff, eris.nocc = c[:, n_frozen:], nocc
    eris.fock, eris.mo_energy = np.diag(eps[n_frozen:]), eps[n_frozen:].copy()

    mycc = rccsdt.RCCSDT(mf, frozen=n_frozen)
    assert mycc.nocc == nocc and mycc.nmo == n, name
    mycc.verbose = verbose
    tol_normt = CONV_TOL_NORMT_STORED if name in WITH_AMPLITUDES else CONV_TOL_NORMT
    mycc.conv_tol, mycc.conv_tol_normt = CONV_TOL, tol_normt
    mycc.max_cycle, mycc.diis_space = 100, 8
    mycc.set_einsum_backend("pyscf")
    # Smaller than the defaults, for the memory. T3 stays in the DIIS: without
    # it the dimer's T3 still moved by 15 % less each iteration, long after
    # the energy had settled.
    mycc.blksize, mycc.blksize_oovv, mycc.blksize_oooo = 4, 2, 2
    mycc.diis = scaled_diis(mycc)

    saved = Checkpoint(checkpoint, name)
    tamps, before = saved.load()
    if tamps is None:
        tamps = singles_doubles  # the kernel adds T3 = 0

    def after_iteration(env):
        now, step = env["tamps"], float(np.linalg.norm(env["res_norm"]))
        seconds = before + time.perf_counter() - start
        print(
            f"  {name} iteration {env['istep'] + 1:2d}"
            f"  E {float(mycc.energy(now, eris)):.12f}  |Δt| {step:.1e}"
            f"  {seconds:.0f} s",
            flush=True,
        )
        saved.save(now, env["istep"] + 1, seconds)

    mycc.callback = after_iteration
    e_ccsdt, (t1, t2, t3) = mycc.kernel(tamps=tamps, eris=eris)
    assert mycc.converged, name

    shapes = {}
    if name in WITH_AMPLITUDES:
        for key, t in (("t1", t1), ("t2", t2), ("t3", t3)):
            common.save(f"{name}/{key}", t, data)
            shapes[key] = list(t.shape)
    seconds = before + time.perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    common.write_json(
        f"{name}/golden.json",
        {
            "name": name,
            "n_valence": nocc,
            "n_virtual": nvir,
            "naux": aux.nao,
            "e_corr_df_ccsdt": float(e_ccsdt),
            "e_corr_df_ccsd": e_ccsd,
            "e_corr_df_t": e_t,
            "conv_tol": CONV_TOL,
            "conv_tol_normt": tol_normt,
            "shapes": shapes,
            "seconds": round(seconds),
            "threads": int(os.environ["OMP_NUM_THREADS"]),
            "peak_memory_gb": round(peak, 1),
        },
        data,
    )
    return (
        f"{name:13s} occ {nocc:2d} vir {nvir:3d} naux {aux.nao:4d}"
        f"  E(CCSDT) {e_ccsdt:.10f}  E(CCSD) {e_ccsd:.10f}  E((T)) {e_t:.10f}"
        f"  {mycc.cycles} iterations  ({seconds:.1f} s, {peak:.1f} GB)"
    )


def write_all(names: list[str], data: pathlib.Path, **options) -> None:
    for name in names:
        print(generate(name, data, **options), flush=True)


def check(names: list[str], **options) -> int:
    """Regenerate `names` into a temporary directory and compare with the
    committed files."""
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        fresh = pathlib.Path(tmp)
        write_all(names, fresh, **options)
        for name in names:
            got = common.load_json(f"{name}/golden.json", fresh)
            want = common.load_json(f"{name}/golden.json", DATA)
            for key in RUN_DEPENDENT:
                got.pop(key), want.pop(key)
            for key in ("e_corr_df_ccsdt", "e_corr_df_ccsd", "e_corr_df_t"):
                error = abs(got.pop(key) - (e := want.pop(key)))
                print(f"  {name} {key}: |Δ| {error:.1e}")
                if error > CHECK_TOL_ENERGY:
                    failures.append(f"{name}: {key}, committed {e!r}")
            if got != want:
                failures.append(f"{name}: header {got} != {want}")
            for key in want["shapes"]:
                a, b = (np.load(d / name / f"{key}.npy") for d in (fresh, DATA))
                error = float(np.abs(a - b).max()) if a.shape == b.shape else np.inf
                print(f"  {name} {key}: max |Δ| {error:.1e}")
                if error > CHECK_TOL:
                    failures.append(f"{name}/{key}.npy: max |Δ| {error:.2e}")
    for failure in failures:
        print(f"FAIL {failure}")
    print(f"--check: {len(names)} molecules, {len(failures)} failures")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="regenerate into a temporary directory and compare with data/"
        f" (default names: {', '.join(CHECK_NAMES)})",
    )
    parser.add_argument(
        "--checkpoint",
        type=pathlib.Path,
        metavar="DIR",
        help="save the amplitudes here every iteration, and go on from them",
    )
    parser.add_argument(
        "--molecule",
        action="store_true",
        help=f"write the geometry and SCF golden of {', '.join(OWN)}, and stop",
    )
    parser.add_argument("--verbose", type=int, default=0, help="PySCF's level")
    parser.add_argument("names", nargs="*", help="molecules (default: every one)")
    args = parser.parse_args()
    if args.molecule:
        write_own_molecules(DATA)
        return 0

    from pyscf.cc import rccsdt

    ladder_by_gemm(rccsdt)
    options = {"checkpoint": args.checkpoint, "verbose": args.verbose}
    if args.check:
        return check(args.names or CHECK_NAMES, **options)
    write_all(args.names or NAMES, DATA, **options)
    return 0


if __name__ == "__main__":
    sys.exit(main())
