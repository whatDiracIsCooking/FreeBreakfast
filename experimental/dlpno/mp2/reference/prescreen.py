#!/usr/bin/env python3
"""The pair prescreening's golden (#5532): the water dimers' LMOs and their
intermolecular semicanonical pair energies.

For `h2o_dimer_30` and `h2o_dimer_60`, from the committed SCF golden
(`molecules/<name>/`), writes under `data/prescreen/<name>/` (or, with
`--check`, under a temporary directory it then compares with `data/`):

- `lmo.npy`: PySCF's Foster–Boys LMOs of the valence occupied orbitals,
  `nao × n_valence`, rows in the tree's AO order and normalization, each
  column's largest element positive;
- `pair_energy.npy`: `n_valence × n_valence`, symmetric: entry (i, j) for
  i and j on different monomers is the pair's semicanonical MP2 energy in
  the **full** canonical virtual space, over dense DF integrals
  (cc-pVDZ-JKFIT), counting both orderings of the pair (paper I's Eq. 14
  summed over i < j): with `K_ab = (ia|jb)` and `T_ab = −K_ab / (ε_a + ε_b
  − F_ii − F_jj)`, `ε_ij = 2 Σ_ab K_ab (2 T_ab − T_ba)`. Every other entry
  (an intramolecular pair or a diagonal one) is zero;
- `golden.json`: the header: `n_valence`, each LMO's `monomer` (0 for the
  atoms 0–2, 1 for 3–5, by its centroid), its `centroid` `⟨i|r|i⟩` (bohr,
  the origin at zero), its `fock` diagonal `F_ii`, the intermolecular sum
  `e_intermolecular` and the arrays' `shapes`.

The DF integrals are `molecules.py`'s (`int3c2e` over the same fitting
set, the metric's Cholesky factor); the LMO Fock matrix is
`Uᵀ diag(ε_val) U` with `U = C_valᵀ S L`. The Boys localization starts from
PySCF's default guess and stops at `BOYS_CONV_TOL`. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools --python 3.13 python \\
        experimental/dlpno/mp2/reference/prescreen.py [--check]
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import tempfile
import time

import common
import numpy as np

NAMES = ("h2o_dimer_30", "h2o_dimer_60")
BOYS_CONV_TOL = 1e-12
# --check's bar, absolute: the LMOs and the centroids and Fock to 1e-8
# (a rerun is deterministic), the pair energies (1e-8 Eh and smaller) to
# 1e-14.
CHECK_TOL = {"lmo": 1e-8, "pair_energy": 1e-14}
CHECK_TOL_JSON = 1e-8


def fix_signs(c: np.ndarray) -> np.ndarray:
    """Each column of `c` with its largest-magnitude element positive."""
    pivots = np.argmax(np.abs(c), axis=0)
    return c * np.sign(c[pivots, np.arange(c.shape[1])])


def generate(name: str, data: pathlib.Path) -> str:
    from pyscf import df, lo

    start = time.perf_counter()
    tree = common.mole(name)
    aux = common.aux_mole(name)
    gold = common.golden(name)
    n_frozen, n_occ = gold["n_frozen"], gold["n_occupied"]
    eps = gold["mo_energy"]
    c = tree.coefficients_from_tree(gold["c"])
    s = tree.mol.intor("int1e_ovlp")
    c_val = c[:, n_frozen:n_occ]

    boys = lo.Boys(tree.mol, c_val)
    boys.conv_tol = BOYS_CONV_TOL
    boys.verbose = 0
    lmo = boys.kernel()
    lmo = tree.coefficients_from_tree(fix_signs(tree.coefficients_to_tree(lmo)))

    u = c_val.T @ s @ lmo
    fock = np.diag(u.T @ np.diag(eps[n_frozen:n_occ]) @ u).copy()
    r = tree.mol.intor("int1e_r")
    centroids = np.einsum("mi,xmn,ni->ix", lmo, r, lmo)
    atoms = common.molecule(name)["atoms"]
    split = 0.5 * (np.asarray(atoms[0][1]) + np.asarray(atoms[3][1]))
    axis = np.asarray(atoms[3][1]) - np.asarray(atoms[0][1])
    monomer = [int((x - split) @ axis > 0.0) for x in centroids]
    assert monomer.count(0) == monomer.count(1), (name, monomer)

    nao = tree.nao
    ints = df.incore.aux_e2(tree.mol, aux.mol, intor="int3c2e", aosym="s1")
    ints = np.asarray(ints).reshape(nao, nao, aux.nao)
    lower = np.linalg.cholesky(aux.mol.intor("int2c2e"))
    cv = c[:, n_occ:]
    ov = np.einsum("mi,mnP,na->iaP", lmo, ints, cv, optimize=True)
    no, nv, naux = ov.shape
    b = np.linalg.solve(lower, ov.reshape(-1, naux).T).T.reshape(no, nv, naux)
    ev = eps[n_occ:]
    pair = np.zeros((no, no))
    for i in range(no):
        for j in range(i + 1, no):
            if monomer[i] == monomer[j]:
                continue
            k = b[i] @ b[j].T
            t = -k / (ev[:, None] + ev[None, :] - fock[i] - fock[j])
            pair[i, j] = pair[j, i] = 2.0 * float(np.sum(k * (2.0 * t - t.T)))
    total = float(np.sum(np.triu(pair)))

    folder = f"prescreen/{name}"
    common.save(f"{folder}/lmo", tree.coefficients_to_tree(lmo), data)
    common.save(f"{folder}/pair_energy", pair, data)
    common.write_json(
        f"{folder}/golden.json",
        {
            "name": name,
            "n_valence": no,
            "monomer": monomer,
            "centroid": [[float(v) for v in x] for x in centroids],
            "fock": [float(v) for v in fock],
            "e_intermolecular": total,
            "boys_conv_tol": BOYS_CONV_TOL,
            "shapes": {"lmo": [nao, no], "pair_energy": [no, no]},
        },
        data,
    )
    return (
        f"{name:13s} LMOs {no}  intermolecular pairs"
        f" {sum(monomer[i] != monomer[j] for i in range(no) for j in range(i))}"
        f"  sum {total:.6e}  ({time.perf_counter() - start:.1f} s)"
    )


def write_all(data: pathlib.Path) -> None:
    for name in NAMES:
        print(generate(name, data), flush=True)


def _compare(got, want, where: str, failures: list) -> None:
    if isinstance(want, dict):
        if set(got) != set(want):
            failures.append(f"{where}: keys {sorted(got)} != {sorted(want)}")
            return
        for key in want:
            _compare(got[key], want[key], f"{where}.{key}", failures)
    elif isinstance(want, list):
        if len(got) != len(want):
            failures.append(f"{where}: length {len(got)} != {len(want)}")
            return
        for k, (g, w) in enumerate(zip(got, want, strict=True)):
            _compare(g, w, f"{where}[{k}]", failures)
    elif isinstance(want, float):
        tol = 1e-14 if where.endswith("e_intermolecular") else CHECK_TOL_JSON
        if abs(got - want) > tol:
            failures.append(f"{where}: {got!r} != {want!r}")
    elif got != want:
        failures.append(f"{where}: {got!r} != {want!r}")


def check() -> int:
    """Regenerate into a temporary directory and compare every file with
    the committed one."""
    failures: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        fresh = pathlib.Path(tmp)
        write_all(fresh)
        files, committed = (
            sorted(p.relative_to(root) for p in (root / "prescreen").rglob("*"))
            for root in (fresh, common.DATA)
        )
        if files != committed:
            failures.append(f"file lists differ: {set(files) ^ set(committed)}")
        for rel in files:
            if rel.suffix == ".npy":
                got, want = np.load(fresh / rel), np.load(common.DATA / rel)
                if got.shape != want.shape:
                    failures.append(f"{rel}: shape {got.shape} != {want.shape}")
                    continue
                error = float(np.max(np.abs(got - want)))
                print(f"--check: {rel} max |Δ| {error:.2e}")
                if error > CHECK_TOL[rel.stem]:
                    failures.append(f"{rel}: max |Δ| {error:.2e}")
            elif rel.suffix == ".json":
                _compare(
                    common.load_json(str(rel), fresh),
                    common.load_json(str(rel)),
                    str(rel),
                    failures,
                )
    for failure in failures:
        print(f"FAIL {failure}")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="regenerate into a temporary directory and compare with data/",
    )
    args = parser.parse_args()
    start = time.perf_counter()
    status = check() if args.check else (write_all(common.DATA) or 0)
    print(f"prescreen.py: {time.perf_counter() - start:.1f} s")
    return status


if __name__ == "__main__":
    sys.exit(main())
