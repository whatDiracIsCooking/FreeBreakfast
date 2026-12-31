"""The committed acCD sets, `data/aux_basis/*-acCD-*.json`, which
`tools/stamps`' `fbf-accd` writes, checked against PySCF: what
the generator promises of its output, read back through PySCF's integrals
over this tree's own documents (`tools/atomic_cd`'s ``eri_quartet`` and
``df_check``).

PySCF lives in the opt-in ``tools`` dependency group, not ``dev``, so this
whole module skips (with a reason) wherever that group is not installed --
the push gate among them. Run it with the group::

    uv run --group tools pytest -rs tests/pytest/test_atomic_cd.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# before ANY third-party import: numpy is in the `tools` group too, not `dev`
pytest.importorskip("pyscf", reason="needs the `tools` dependency group")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from pyscf import df  # noqa: E402

from tools.atomic_cd import df_check, eri_quartet  # noqa: E402

_ORIGIN = (0.0, 0.0, 0.0)

# Each committed set's file stem, its orbital set's, and the spherical
# function count it puts on carbon (data/aux_basis/README.md).
SETS = [
    ("cc-pVDZ-acCD-4-4", "cc-pVDZ", 64),
    ("cc-pVDZ-acCD-6-6", "cc-pVDZ", 79),
    ("cc-pVTZ-acCD-6-6", "cc-pVTZ", 199),
    ("cc-pCVDZ-acCD-6-6", "cc-pCVDZ", 105),
    ("cc-pCVTZ-acCD-6-6", "cc-pCVTZ", 309),
    ("aug-cc-pVDZ-acCD-6-6", "aug-cc-pVDZ", 145),
    ("aug-cc-pVTZ-acCD-6-6", "aug-cc-pVTZ", 324),
    ("def2-SVP-acCD-6-6", "def2-SVP", 78),
    ("def2-TZVP-acCD-6-6", "def2-TZVP", 221),
    ("6-31gstarstar-acCD-6-6", "6-31gstarstar", 82),
    ("6-311plusplusgstarstar-acCD-6-6", "6-311plusplusgstarstar", 124),
    ("def2-SVPD-acCD-6-6", "def2-SVPD", 125),
    ("d-aug-cc-pVDZ-acCD-6-6", "d-aug-cc-pVDZ", 195),
]


def _document(directory: str, stem: str) -> dict:
    return json.loads((ROOT / "data" / directory / f"{stem}.json").read_text())


def _auxmol(aux: list):
    """A one-atom fitting molecule of the PySCF shell list `aux` at the origin
    (the orbital basis is a placeholder: only the fitting side is read)."""
    return df.make_auxmol(eri_quartet.build_mol([("H", _ORIGIN)], "sto-3g"), aux)


@pytest.mark.parametrize("stem,orbital,on_carbon", SETS)
def test_each_set_covers_its_orbital_set_and_stops_at_l8(stem, orbital, on_carbon):
    """Every element of the orbital document and no other, no shell past
    l = 8 (the energy kernels' aux ceiling, `fb_stamps::accd::MAX_L`), carbon's
    count the README's, and the settings recorded."""
    document = _document("aux_basis", stem)
    assert sorted(document["elements"], key=int) == sorted(
        _document("basis", orbital)["elements"], key=int
    )
    assert "fbf-accd" in document["revision_description"]
    tau = f"1e-{stem[-1]}"  # the name's `<first>-<second>`, equal in every set
    assert (
        f"threshold {tau}, contraction threshold {tau}"
        in (document["revision_description"])
    )
    for element in document["elements"].values():
        for shell in element["electron_shells"]:
            assert shell["angular_momentum"][0] <= 8
    carbon = eri_quartet.basis_from_bse(document, "C")
    assert df_check.aux_function_count("C", carbon) == on_carbon


@pytest.mark.parametrize("stem", [stem for stem, _o, _c in SETS])
def test_each_l_is_coulomb_orthogonal(stem):
    """The functions of one l are Coulomb-orthogonal, as the SVD contraction
    makes them (columns X w with X^T V X = 1 and orthonormal w), on H, C, O
    and Fe (where the set has it: the core-valence sets stop at Ca), each
    measured in PySCF's int2c2e after its normalization. Bar
    2e-8 on the unit-diagonal overlaps: each function lies within 1e-8 of the
    exact one in the Coulomb norm (`fb_stamps::accd`'s reference bar, from
    the contraction's conditioning), so a pair's overlap within twice that;
    measured at most 6e-10."""
    document = _document("aux_basis", stem)
    for element, z in (("H", 1), ("C", 6), ("O", 8), ("Fe", 26)):
        if str(z) not in document["elements"]:
            continue
        auxmol = _auxmol(eri_quartet.basis_from_bse(document, element))
        metric = auxmol.intor("int2c2e")
        firsts: dict[int, list[int]] = {}
        for b in range(auxmol.nbas):
            ell = auxmol.bas_angular(b)
            for c in range(auxmol.bas_nctr(b)):
                firsts.setdefault(ell, []).append(auxmol.ao_loc[b] + c * (2 * ell + 1))
        for ell, first in firsts.items():
            block = metric[np.ix_(first, first)]
            d = 1.0 / np.sqrt(np.diag(block))
            overlap = d[:, None] * block * d[None, :]
            deviation = np.abs(overlap - np.eye(len(first))).max()
            assert deviation < 2e-8, f"{stem} {element} l={ell}: {deviation:.1e}"


def test_the_contraction_problem_is_one_block_per_l():
    """W = J^T J over the atom's own orbital products couples only equal
    (l, m), and every m of one l carries the same block: what lets the
    contraction solve one component per l. Carbon in cc-pVDZ over its
    committed set; the property is of the one-centre integrals, so any
    one-centre aux set shows it."""
    orbital = eri_quartet.basis_from_bse(_document("basis", "cc-pVDZ"), "C")
    aux = eri_quartet.basis_from_bse(_document("aux_basis", "cc-pVDZ-acCD-6-6"), "C")
    mol = eri_quartet.build_mol([("C", _ORIGIN)], orbital)
    auxmol = df.make_auxmol(mol, aux)
    three = df.incore.aux_e2(mol, auxmol, "int3c2e", aosym="s1")
    w, u = np.linalg.eigh(auxmol.intor("int2c2e"))
    j = three.reshape(-1, auxmol.nao) @ ((u / np.sqrt(w)) @ u.T)
    gram = j.T @ j
    ell = np.concatenate(
        [
            [auxmol.bas_angular(b)] * (2 * auxmol.bas_angular(b) + 1)
            for b in range(auxmol.nbas)
            for _c in range(auxmol.bas_nctr(b))
        ]
    )
    m = np.concatenate(
        [
            np.arange(2 * auxmol.bas_angular(b) + 1)
            for b in range(auxmol.nbas)
            for _c in range(auxmol.bas_nctr(b))
        ]
    )
    same = (ell[:, None] == ell[None, :]) & (m[:, None] == m[None, :])
    scale = np.abs(gram).max()
    assert np.abs(gram[~same]).max() < 1e-10 * scale
    for value in set(ell):
        blocks = [
            gram[np.ix_((ell == value) & (m == k), (ell == value) & (m == k))]
            for k in range(2 * value + 1)
        ]
        assert max(np.abs(b - blocks[0]).max() for b in blocks) < 1e-10 * scale


def test_cc_pvdz_set_fits_co_and_ch4():
    """DF-RHF over cc-pVDZ / cc-pVDZ-acCD-6-6, this tree's documents both,
    within 1e-4 Eh of conventional RHF on CO and CH4: the one-centre fit's
    floor, the bar the Python tool's default set was held to (measured
    2.0e-5 on CO, data/aux_basis/README.md)."""
    orbital = _document("basis", "cc-pVDZ")
    aux = _document("aux_basis", "cc-pVDZ-acCD-6-6")
    for atoms in df_check.MOLECULES.values():
        symbols = {symbol for symbol, _xyz in atoms}
        basis = {s: eri_quartet.basis_from_bse(orbital, s) for s in symbols}
        auxbasis = {s: eri_quartet.basis_from_bse(aux, s) for s in symbols}
        _e, delta = df_check.rhf_energy_error(atoms, basis, auxbasis)
        assert abs(delta) < 1e-4, delta
