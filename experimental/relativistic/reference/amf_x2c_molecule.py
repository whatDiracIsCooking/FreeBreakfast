#!/usr/bin/env python3
"""The molecule's two-electron picture-change correction (#5654).

`Δ`, each atom's `ΔG` of #5651 (`notes/amf_x2c.md`) on its diagonal block
and zero between atoms, added to the one-electron X2C core Hamiltonian as
a fixed one-electron term. The atom blocks are #5651's committed ones
(`data/amf_x2c/<atom>_delta_g.npy`: O, S, Br in contracted cc-pVDZ, I in
contracted x2c-SVPall) where they exist, and otherwise built here by
`amf_x2c.delta_g` (H in both sets, Br in x2c-SVPall) at the same model
density: the baked SAD stamp in cc-pVDZ, PySCF's spherically averaged
atomic RHF (`amf_x2c.atomic_density`, rounded to 1e-10) in x2c-SVPall,
I's the one #5651 committed.

Writes under `data/amf_x2c_molecule/`, in the tree's AO order and
normalization, for water, H2S, HBr (contracted cc-pVDZ) and HBr, HI
(contracted x2c-SVPall):

- `<case>_delta.npy`: the molecule's `Δ`, the assembly the Rust side's
  `amf_x2c::correction` is held to;
- `<case>_guess_density.npy` (x2c-SVPall only, which carries no baked
  stamp): the atoms' densities on the diagonal, the guess `Δ` was built
  at, for `amf_x2c::correction_at`;
- `<case>_x2c_density.npy`: the spin-summed density of PySCF's RHF over
  the one-electron spin-free X2C `h` (`sfx2c1e`, `approx` `1e`);
- `summary.json`: per case the RHF energies over the nonrelativistic
  `T + V` (the one-electron relativistic shift's scale), `h` and `h + Δ` (`Δ`
  carried to PySCF by `from_tree`), their difference, `⟨D, Δ⟩` at the
  X2C density and the ratio, and the energy-consistent shift (`E[h + Δ]
  − ½⟨D, Δ⟩` at the corrected density, minus `E[h]`: `Δ` as a fixed
  one-electron term counts the picture-change energy `½⟨D, Δ⟩` twice);
  the atoms' largest `|J[D] − ½K[D]|` (the bar's scale); for HBr and HI
  the bond length's response to `Δ` by a three-point fit (not gated);
  and, as outside sizes only, for HBr in uncontracted cc-pVDZ: the
  X2C RHF over `h` and `h + Δ`, plain and consistent (`Δ` built over the
  uncontracted atoms at their own spherically averaged densities), and
  PySCF's four-component Dirac–Coulomb DHF beside them where it is run
  (it is not, `DIRAC` says why).

Energies are rounded to 1e-9 hartree, well inside the SCFs' convergence,
so a rerun rewrites every file byte for byte. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/amf_x2c_molecule.py
"""

from __future__ import annotations

import sys
import time

import amf_x2c
import common
import numpy as np

CASES = (
    ("water", "cc-pVDZ"),
    ("h2s", "cc-pVDZ"),
    ("hbr", "cc-pVDZ"),
    ("hbr", "x2c-SVPall"),
    ("hi", "x2c-SVPall"),
)
# The bond-length fits: (molecule, set); the step in bohr.
BONDS = (("hbr", "cc-pVDZ"), ("hbr", "x2c-SVPall"), ("hi", "x2c-SVPall"))
STEP = 0.02
# The four-component comparison, uncontracted: (molecule, set, run DHF).
# Neither DHF is run (`notes/amf_x2c.md`, "Not gated"): HBr's in
# uncontracted cc-pVDZ does not converge and wanders near −2110 to −2115
# hartree, some 490 above the spin-free X2C RHF in the same set, from the
# `minao` guess (50 cycles), the `atom` guess (100) and with a 0.5 level
# shift (68 cycles in 400 s), though Br⁻'s converges (#5651); HI's in
# uncontracted x2c-SVPall had not converged after 612 s on two threads
# (timed first, as #5654 asks; I⁻'s in the same set converges to no
# Dirac–Hartree–Fock energy of iodine). HBr's X2C sizes are kept; HI's
# are not, since PySCF's spherically averaged atomic RHF in uncontracted
# x2c-SVPall (the uncontracted `Δ`'s density) does not converge.
DIRAC = (("hbr", "cc-pVDZ", False),)
# #5651's committed atom blocks: (symbol, set) -> its case stem.
COMMITTED = {
    ("O", "cc-pVDZ"): "o_contracted",
    ("S", "cc-pVDZ"): "s_contracted",
    ("Br", "cc-pVDZ"): "br_contracted",
    ("I", "x2c-SVPall"): "i_x2c-svpall_contracted",
}


def atom_of(tree: common.TreeMole, ia: int) -> tuple[common.TreeMole, slice]:
    """Atom `ia` of `tree` alone, as a `TreeMole` over its own AOs, and the
    slice of its tree AOs in the molecule (the tree orders AOs atom by
    atom, and so does PySCF)."""
    from pyscf import gto

    mol = tree.mol
    symbol = mol.atom_symbol(ia)
    p0, p1 = mol.offset_nr_by_atom()[ia, 2:]
    mine = np.flatnonzero((tree.order >= p0) & (tree.order < p1))
    span = slice(int(mine[0]), int(mine[-1]) + 1)
    assert mine.size == p1 - p0 and mine.size == span.stop - span.start
    z = int(mol.atom_charge(ia))
    atom = gto.M(
        atom=[(symbol, (0.0, 0.0, 0.0))],
        unit="Bohr",
        basis={symbol: mol._basis[symbol]},
        cart=False,
        spin=z % 2,
        verbose=0,
    )
    view = common.TreeMole(
        name=symbol.lower(),
        contraction=tree.contraction,
        mol=atom,
        order=tree.order[span] - p0,
        norms=tree.norms[span],
        basis=tree.basis,
    )
    return view, span


def atom_block(view: common.TreeMole, c: float) -> tuple[np.ndarray, np.ndarray, float]:
    """The atom's `ΔG` and its density, both in the tree's order and
    normalization, and the largest element of its `J[D] − ½K[D]` (the
    bar's scale): #5651's committed block where there is one."""
    symbol = view.mol.atom_symbol(0)
    z = int(view.mol.atom_charge(0))
    stem = COMMITTED.get((symbol, view.basis))
    if view.basis == "cc-pVDZ":
        d_tree = np.load(common.ROOT / "data" / "sad" / view.basis / f"{z:03d}.npy")
    elif stem is not None:
        d_tree = np.load(common.DATA / "amf_x2c" / f"{stem}_density.npy")
    else:
        d_tree = amf_x2c.density_to_tree(view, amf_x2c.atomic_density(view))
    if stem is not None:
        dg = np.load(common.DATA / "amf_x2c" / f"{stem}_delta_g.npy")
        two = np.load(common.DATA / "amf_x2c" / f"{stem}_two_component.npy")
        return dg, d_tree, float(np.abs(two).max())
    d_pyscf = amf_x2c.density_from_tree(view, d_tree)
    dg, two = amf_x2c.delta_g(view.mol, d_pyscf, c)
    return view.to_tree(dg), d_tree, float(np.abs(view.to_tree(two)).max())


def assemble(tree: common.TreeMole, c: float) -> tuple[np.ndarray, np.ndarray, float]:
    """The molecule's `Δ` and guess density, tree order: one block per
    element, placed on each of its atoms; and the atoms' largest
    `|J[D] − ½K[D]|`."""
    n = tree.nao
    delta, guess = np.zeros((n, n)), np.zeros((n, n))
    blocks = {}
    for ia in range(tree.mol.natm):
        view, span = atom_of(tree, ia)
        symbol = view.mol.atom_symbol(0)
        if symbol not in blocks:
            blocks[symbol] = atom_block(view, c)
        delta[span, span], guess[span, span], _ = blocks[symbol]
    return delta, guess, max(b[2] for b in blocks.values())


def rhf(mol, hcore: np.ndarray, dm0=None):
    from pyscf import scf

    mf = scf.RHF(mol)
    mf.conv_tol = 1e-11
    mf.get_hcore = lambda *_: hcore
    mf.kernel(dm0=dm0)
    assert mf.converged
    return mf


def consistent(mf, delta: np.ndarray) -> float:
    """The energy-consistent total over `h + Δ`: `E[h + Δ] − ½⟨D, Δ⟩` at
    the SCF's own density. `Δ` as a one-electron term is the right Fock
    term (the derivative of `½⟨D, ΔG[D]⟩`) but counts that energy twice."""
    return float(mf.e_tot) - 0.5 * float(np.sum(mf.make_rdm1() * delta))


def x2c_hcore(mol) -> np.ndarray:
    from pyscf import scf

    return scf.RHF(mol).sfx2c1e().get_hcore()


def bond(tree: common.TreeMole, delta_pyscf: np.ndarray) -> dict:
    """The H–X bond's three-point fit over `h` and `h + Δ`. `Δ` is one-centre,
    so the same matrix at every bond length along the axis."""
    mol = tree.mol
    coords = mol.atom_coords()  # bohr
    heavy, hydrogen = (0, 1) if mol.atom_symbol(1) == "H" else (1, 0)
    axis = coords[hydrogen] - coords[heavy]
    r0 = float(np.linalg.norm(axis))
    axis = axis / r0
    energies = {"x2c": [], "x2c_plus_delta": [], "x2c_plus_delta_consistent": []}
    for k in (-1, 0, 1):
        moved = coords.copy()
        moved[hydrogen] = coords[heavy] + (r0 + k * STEP) * axis
        m = mol.set_geom_(moved, unit="Bohr", inplace=False)
        h = x2c_hcore(m)
        energies["x2c"].append(float(rhf(m, h).e_tot))
        corrected = rhf(m, h + delta_pyscf)
        energies["x2c_plus_delta"].append(float(corrected.e_tot))
        energies["x2c_plus_delta_consistent"].append(consistent(corrected, delta_pyscf))
    out = {"r0": round(r0, 9), "step": STEP}
    for label, (em, e0, ep) in energies.items():
        curvature = (ep - 2 * e0 + em) / STEP**2
        r_min = r0 - (ep - em) / (2 * STEP) / curvature
        out[f"r_min_{label}"] = round(r_min, 6)
    for label in ("x2c_plus_delta", "x2c_plus_delta_consistent"):
        shift = out[f"r_min_{label}"] - out["r_min_x2c"]
        out[f"r_min_{label}_minus_x2c"] = round(shift, 6)
    return out


def dirac(name: str, basis: str, c: float, run_dhf: bool) -> dict:
    """The outside sizes in the uncontracted set: X2C RHF over `h`,
    `h + Δ`, and PySCF's DHF."""
    from pyscf import scf

    tree = common.mole(name, "uncontracted", basis=basis)
    mol = tree.mol
    out = {"nao": int(mol.nao)}
    start = time.perf_counter()
    n = mol.nao
    delta = np.zeros((n, n))
    blocks = {}
    for ia in range(mol.natm):
        view, _ = atom_of(tree, ia)
        symbol = view.mol.atom_symbol(0)
        if symbol not in blocks:
            d = amf_x2c.atomic_density(view)
            blocks[symbol] = amf_x2c.delta_g(view.mol, d, c)[0]
        p0, p1 = mol.offset_nr_by_atom()[ia, 2:]
        delta[p0:p1, p0:p1] = blocks[symbol]
    h = x2c_hcore(mol)
    plain = rhf(mol, h)
    corrected = rhf(mol, h + delta, dm0=plain.make_rdm1())
    out["x2c_rhf"] = round(float(plain.e_tot), 9)
    out["x2c_rhf_plus_delta"] = round(float(corrected.e_tot), 9)
    out["x2c_rhf_plus_delta_consistent"] = round(consistent(corrected, delta), 9)
    print(f"{name} uncontracted X2C: {time.perf_counter() - start:.1f} s", flush=True)
    if run_dhf:
        start = time.perf_counter()
        dhf = scf.DHF(mol)
        dhf.conv_tol = 1e-9
        dhf.kernel()
        assert dhf.converged
        out["dhf"] = round(float(dhf.e_tot), 9)
        out["dhf_minus_x2c_rhf"] = round(out["dhf"] - out["x2c_rhf"], 9)
        for label in ("x2c_rhf_plus_delta", "x2c_rhf_plus_delta_consistent"):
            out[f"dhf_minus_{label}"] = round(out["dhf"] - out[label], 9)
        print(f"{name} DHF: {time.perf_counter() - start:.1f} s", flush=True)
    return out


def main() -> int:
    from pyscf.lib import param

    c = common.light_speed()
    assert float(param.LIGHT_SPEED) == c
    begin = time.perf_counter()
    summary = {}
    deltas = {}
    for name, basis in CASES:
        start = time.perf_counter()
        tree = common.mole(name, "contracted", basis=basis)
        delta, guess, scale = assemble(tree, c)
        assert np.abs(delta - delta.T).max() <= 1e-12 * np.abs(delta).max()
        common.save(f"amf_x2c_molecule/{tree.case}_delta", delta)
        if basis != "cc-pVDZ":
            common.save(f"amf_x2c_molecule/{tree.case}_guess_density", guess)
        delta_pyscf = tree.from_tree(delta)
        deltas[(name, basis)] = (tree, delta_pyscf)
        h = x2c_hcore(tree.mol)
        plain = rhf(tree.mol, h)
        corrected = rhf(tree.mol, h + delta_pyscf, dm0=plain.make_rdm1())
        nonrelativistic = rhf(
            tree.mol,
            tree.mol.intor_symmetric("int1e_kin")
            + tree.mol.intor_symmetric("int1e_nuc"),
        )
        d = plain.make_rdm1()
        d_tree = amf_x2c.density_to_tree(tree, d)
        common.save(f"amf_x2c_molecule/{tree.case}_x2c_density", d_tree)
        shift = float(corrected.e_tot) - float(plain.e_tot)
        first = float(np.sum(d_tree * delta))
        summary[tree.case] = {
            "nao": tree.nao,
            "largest_delta": float(f"{np.abs(delta).max():.6e}"),
            "largest_two_component": float(f"{scale:.6e}"),
            "rhf_energy_nonrelativistic": round(float(nonrelativistic.e_tot), 9),
            "rhf_energy_x2c": round(float(plain.e_tot), 9),
            "rhf_energy_x2c_plus_delta": round(float(corrected.e_tot), 9),
            "shift": round(shift, 9),
            "first_order": round(first, 9),
            "first_order_over_shift": round(first / shift, 6),
            "consistent_shift": round(
                consistent(corrected, delta_pyscf) - float(plain.e_tot), 9
            ),
        }
        seconds = time.perf_counter() - start
        print(f"{tree.case}: {summary[tree.case]}, {seconds:.1f} s", flush=True)
    for name, basis in BONDS:
        start = time.perf_counter()
        tree, delta_pyscf = deltas[(name, basis)]
        summary[tree.case]["bond"] = bond(tree, delta_pyscf)
        seconds = time.perf_counter() - start
        print(f"{tree.case} bond: {summary[tree.case]['bond']}, {seconds:.1f} s")
    for name, basis, run_dhf in DIRAC:
        key = common.case(name, "uncontracted", basis)
        summary[key] = dirac(name, basis, c, run_dhf)
        print(f"{key}: {summary[key]}", flush=True)
    common.write_json("amf_x2c_molecule/summary.json", summary)
    print(f"total {time.perf_counter() - begin:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
