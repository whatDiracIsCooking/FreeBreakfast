#!/usr/bin/env python3
"""Canonical frozen-core DF-CCSD goldens for DLPNO-CCSD (#5731).

For each molecule of `../mp2/reference/data/molecules.json`, over the
golden orbitals and energies `../mp2/reference/data/molecules/<name>/`
holds (read, never rewritten), writes under `data/`:

- `<name>/golden.json`: the canonical frozen-core DF-CCSD correlation
  energy over cc-pVDZ-JKFIT, the DF-MP2 energy the same integrals give,
  the dimensions, the residual the solver stopped at, and the shapes of
  the arrays beside it;
- `<name>/t1.npy`, `t2.npy`, for `h2o` and `h2o_dimer`: the converged
  amplitudes `t1[i, a]` and `t2[i, j, a, b]` in the golden's canonical
  orbitals (the spin-adapted closed-shell ones, `t2[i, j, a, b]` =
  `t2[j, i, b, a]`), Fortran order.

The program is PySCF's `cc.CCSD` on a density-fitted SCF object, which is
`pyscf.cc.dfccsd.RCCSD`. The orbitals are the committed ones, not a fresh
SCF's, and the Fock matrix is `diag(ε)` of the committed energies: the Rust
side reads exactly those, so the golden is the CCSD energy of the same C, ε
and three-index integrals (PySCF would otherwise rebuild F from C, whose
off-diagonal blocks are the SCF's own convergence error).

Every integral class fitted with the SCF's set: `fitted_everywhere` rebuilds
each stored class, `oooo`, `ovoo`, `ovov`, `oovv` and `ovvo`, from this
file's own `B = L⁻¹ (P|pq)` over cc-pVDZ-JKFIT and compares, and `vvvv` and
`ovvv` through the `vvL` the ladder contracts; one class from exact
four-center integrals would differ by 1e-5 or more.

From the worktree root, all six or the named ones:

    OMP_NUM_THREADS=2 uv run --group tools --python 3.13 python \\
        experimental/dlpno/ccsd/reference/ccsd.py [--check] [name ...]
The ladder alone is contracted here rather than by PySCF (`in_core_ladder`,
for speed), and checked against PySCF's on seeded amplitudes through butane.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"
sys.path.insert(0, str(HERE.parents[1] / "mp2" / "reference"))

import common  # noqa: E402  (mp2's, which sets the thread counts first)
import numpy as np  # noqa: E402

CONV_TOL = 1e-10  # the energy's change
CONV_TOL_NORMT = 1e-8  # the amplitudes' change, as a norm
# --check's bar on energies and amplitudes. The solver is deterministic up
# to threading, so a rerun lands within the amplitudes' stopping tolerance.
CHECK_TOL = 1e-7
CHECK_TOL_ENERGY = 1e-9
FITTED_TOL = 1e-9  # rounding of sums of O(1) terms
LADDER_CHECK_MAX = 100  # virtuals; PySCF's own ladder is minutes past it
WITH_AMPLITUDES = {"h2o", "h2o_dimer"}


def fitted(tree, aux, c_pyscf: np.ndarray) -> np.ndarray:
    """`B[P, p, q] = L⁻¹ (P|pq)` over the correlated orbitals `c_pyscf`
    (AO rows in PySCF's order), with the whole fitting set."""
    import scipy.linalg
    from pyscf import df

    nao, nmo = c_pyscf.shape
    ints = df.incore.aux_e2(tree.mol, aux.mol, intor="int3c2e", aosym="s1")
    ints = np.asarray(ints).reshape(nao, nao, aux.nao)
    half = np.tensordot(c_pyscf, ints, axes=(0, 0))
    full = np.tensordot(half, c_pyscf, axes=(1, 0)).transpose(1, 0, 2)
    lower = np.linalg.cholesky(aux.mol.intor("int2c2e"))
    b = scipy.linalg.solve_triangular(lower, full.reshape(-1, nmo * nmo), lower=True)
    return b.reshape(-1, nmo, nmo)


def fitted_everywhere(eris, b: np.ndarray, nocc: int) -> float:
    """The largest difference between a class of PySCF's integrals and the
    same class built from `b`."""
    from pyscf import lib

    o, v = slice(0, nocc), slice(nocc, None)
    classes = {
        "oooo": (o, o, o, o),
        "ovoo": (o, v, o, o),
        "ovov": (o, v, o, v),
        "oovv": (o, o, v, v),
        "ovvo": (o, v, v, o),
    }
    worst = 0.0
    for name, (p, q, r, s) in classes.items():
        want = np.einsum("Ppq,Prs->pqrs", b[:, p, q], b[:, r, s], optimize=True)
        worst = max(worst, float(np.abs(np.asarray(getattr(eris, name)) - want).max()))
    # vvL and ovvv are packed over a >= b. The auxiliary index of vvL is
    # PySCF's own orthogonalization, so its Gram matrix over a sample of
    # pairs is what compares.
    packed = lib.pack_tril(b[:, v, v])
    sample = np.linspace(0, packed.shape[1] - 1, 200).astype(int)
    vvl = np.asarray(eris.vvL)
    vvl = vvl if vvl.shape[0] == packed.shape[1] else vvl.T
    gram = vvl[sample] @ vvl[sample].T
    want = packed[:, sample].T @ packed[:, sample]
    worst = max(worst, float(np.abs(gram - want).max()))
    ovvv = np.asarray(eris.ovvv[:])
    ovvv = ovvv.reshape(-1, packed.shape[1])[:, sample]
    want = b[:, o, v].reshape(b.shape[0], -1).T @ packed[:, sample]
    return max(worst, float(np.abs(ovvv - want).max()))


def in_core_ladder(eris):
    """`Σ_cd t[x, c, d] (ac|bd)` from `(ac|bd)` held packed in memory,
    for PySCF's `eris._contract_vvvv_t2`. PySCF's own (`dfccsd`) rebuilds
    `(ac|bd)` every iteration from slivers of `vvL` read back from HDF5: 185
    of butane's 190 s. The same `vvL`, the same contraction; octane's packed
    block is 1.7 GB."""
    from pyscf import lib

    vvl = np.asarray(eris.vvL[:])
    packed = vvl @ vvl.T
    del vvl

    def contract(mycc, t2, direct=False, out=None, verbose=None):
        nvir = t2.shape[-1]
        tau = t2.reshape(-1, nvir * nvir)
        ht2 = np.ndarray((tau.shape[0], nvir, nvir), buffer=out)
        c = np.arange(nvir)
        for a in range(nvir):
            high, low = np.maximum(a, c), np.minimum(a, c)
            row = lib.unpack_tril(packed[high * (high + 1) // 2 + low])  # c, b, d
            ht2[:, a] = tau @ row.transpose(0, 2, 1).reshape(nvir * nvir, nvir)
        return ht2.reshape(t2.shape)

    return contract


def generate(name: str, data: pathlib.Path) -> str:
    from pyscf import cc, scf
    from pyscf.cc import dfccsd

    start = time.perf_counter()
    tree, aux = common.mole(name), common.aux_mole(name)
    ref = common.golden(name)
    n_frozen, n_occ = ref["n_frozen"], ref["n_occupied"]
    c = tree.coefficients_from_tree(ref["c"])
    eps = ref["mo_energy"]
    nmo = eps.size

    mf = scf.RHF(tree.mol).density_fit(auxbasis=aux.basis)
    mf.mo_coeff, mf.mo_energy = c, eps
    mf.mo_occ = np.where(np.arange(nmo) < n_occ, 2.0, 0.0)
    mf.e_tot, mf.converged = ref["e_rhf"], True

    mycc = cc.CCSD(mf, frozen=n_frozen)
    assert isinstance(mycc, dfccsd.RCCSD), type(mycc)
    mycc.conv_tol, mycc.conv_tol_normt = CONV_TOL, CONV_TOL_NORMT
    mycc.max_cycle, mycc.diis_space = 100, 8
    eris = mycc.ao2mo(c)
    assert mycc.with_df.auxmol.nao == aux.nao, name
    nocc = n_occ - n_frozen
    difference = fitted_everywhere(eris, fitted(tree, aux, c[:, n_frozen:]), nocc)
    assert difference < FITTED_TOL, (name, difference)
    eris.fock = np.diag(eps[n_frozen:])
    eris.mo_energy = eps[n_frozen:].copy()

    ladder = in_core_ladder(eris)
    if nmo - n_occ <= LADDER_CHECK_MAX:
        tau = np.random.default_rng(5731).random((3, nmo - n_occ, nmo - n_occ))
        error = np.abs(ladder(mycc, tau) - eris._contract_vvvv_t2(mycc, tau)).max()
        assert error < FITTED_TOL, (name, error)
    eris._contract_vvvv_t2 = ladder

    e_corr, t1, t2 = mycc.kernel(eris=eris)
    assert mycc.converged, name
    e_mp2 = float(mycc.init_amps(eris)[0])
    assert abs(e_mp2 - ref["e_corr_df_mp2"]) < 1e-9, (name, e_mp2)

    # The residual at the returned amplitudes: the update's step times the
    # denominators.
    n1, n2 = mycc.update_amps(t1, t2, eris)
    eo, ev = eps[n_frozen:n_occ], eps[n_occ:]
    d1 = eo[:, None] - ev
    d2 = d1[:, None, :, None] + d1[None, :, None, :]
    residual = max(
        float(np.abs((n1 - t1) * d1).max()), float(np.abs((n2 - t2) * d2).max())
    )

    shapes = {}
    if name in WITH_AMPLITUDES:
        common.save(f"{name}/t1", t1, data)
        common.save(f"{name}/t2", t2, data)
        shapes = {"t1": list(t1.shape), "t2": list(t2.shape)}
    common.write_json(
        f"{name}/golden.json",
        {
            "name": name,
            "n_valence": nocc,
            "n_virtual": nmo - n_occ,
            "naux": aux.nao,
            "e_corr_df_ccsd": float(e_corr),
            "e_corr_df_mp2": e_mp2,
            "conv_tol": CONV_TOL,
            "conv_tol_normt": CONV_TOL_NORMT,
            "shapes": shapes,
        },
        data,
    )
    return (
        f"{name:13s} occ {nocc:2d} vir {nmo - n_occ:3d} naux {aux.nao:4d}"
        f"  E(CCSD) {e_corr:.10f}  |t1| {np.linalg.norm(t1):.4f}"
        f"  residual {residual:.1e}  fitted to {difference:.1e}"
        f"  ({time.perf_counter() - start:.1f} s)"
    )


def write_all(names: list[str], data: pathlib.Path) -> None:
    for name in names:
        print(generate(name, data), flush=True)


def check(names: list[str]) -> int:
    """Regenerate `names` into a temporary directory and compare with the
    committed files."""
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        fresh = pathlib.Path(tmp)
        write_all(names, fresh)
        for name in names:
            got = common.load_json(f"{name}/golden.json", fresh)
            want = common.load_json(f"{name}/golden.json", DATA)
            for key in ("e_corr_df_ccsd", "e_corr_df_mp2"):
                if abs(got.pop(key) - (e := want.pop(key))) > CHECK_TOL_ENERGY:
                    failures.append(f"{name}: {key}, committed {e!r}")
            if got != want:
                failures.append(f"{name}: header {got} != {want}")
            for key in want["shapes"]:
                a, b = (np.load(d / name / f"{key}.npy") for d in (fresh, DATA))
                error = float(np.abs(a - b).max()) if a.shape == b.shape else np.inf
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
        help="regenerate into a temporary directory and compare with data/",
    )
    parser.add_argument("names", nargs="*", help="molecules (default: every one)")
    args = parser.parse_args()
    names = args.names or common.molecule_names()
    if args.check:
        return check(names)
    write_all(names, DATA)
    return 0


if __name__ == "__main__":
    sys.exit(main())
