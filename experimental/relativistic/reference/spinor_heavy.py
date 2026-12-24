#!/usr/bin/env python3
"""The heavy atoms' splittings and the hydrides with and without spin-orbit
coupling in the SCF (#6178), PySCF's GHF over its X2C core Hamiltonians.

**The atoms.** Br, I and Tl, `ATOMS`' sets: a GHF averaged over the p shell
(a fraction of an electron in each of its six spinors) over the spin-free X2C
core Hamiltonian, and one over the two-component one, bare and screened. The
levels are of one configuration, p^5 or p^1, in the averaged orbitals, by the
one-hole or one-electron formula: `E(p^6) - e_i` or `E(p^0) + e_i`, `e_i` the
eigenvalues in the p shell of the filled or the empty set's Fock matrix under
the two-component `h`. `first_order` takes the spin-free run's orbitals,
`scf` the two-component run's.

**The screening** is the X2C-AMFI block (`x2c_amfi.atom_blocks`) at the
density of the atom's own spin-free run, the same recipe in every set.

**The hydrides.** HBr, HI, TlH and AuH in contracted x2c-SVPall-2c on the z
axis at four distances `STEP` apart (`CENTRES`): the closed-shell GHF
over the spin-free `h` and over the two-component one, the molecule's
(`x2c1e`) and the atom-by-atom one (`spinor_dlu.dlu_hcore`), each bare and
screened.

Every J and K is fitted (`common.aux_basis`), but for the `exact` rows, over
PySCF's four-centre integrals. Writes, under `data/spinor_heavy/`:

- `atoms.json`: per case and operator the two levels, J = 1/2 first (hartree),
  and the splitting (cm^-1) of `first_order` and `scf`;
- `hydrides.json`: per molecule the distances (bohr) and per Hamiltonian the
  four energies, the occupied spinor energies at the third distance, one per
  Kramers pair (hartree), and `r_e` (bohr) and `k` (hartree/bohr^2), the
  minimum of the cubic through the energies and its second derivative there:
  a parabola through three gives one point's `k` to curves whose minima
  differ, and the bond's anharmonicity between them is as large as what is
  asked for.

Rounded to 1e-9 hartree and 1e-3 cm^-1. From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/spinor_heavy.py
"""

from __future__ import annotations

import sys
import time

import common
import numpy as np
import spinor_dlu
import x2c_amfi
from ghf import ScaledDiis
from pyscf import df, gto, lib, scf

HARTREE_TO_CM = 219474.6313702
SET = "x2c-SVPall-2c"
# The atom, its set, its contraction, and whether over the exact integrals too.
ATOMS = (
    ("br", "cc-pVDZ", "uncontracted", True),
    ("br", SET, "contracted", False),
    ("br", SET, "uncontracted", False),
    ("i", "x2c-SVPall", "uncontracted", True),
    ("i", SET, "contracted", False),
    ("i", SET, "uncontracted", False),
    ("tl", SET, "contracted", False),
    ("tl", SET, "uncontracted", False),
)
# Of each element: the filled spinors below the open shell, the shell's
# spinors and its electrons. Au is 5d^10 6s^1.
SHELLS = {
    "H": (0, 2, 1),
    "Br": (30, 6, 5),
    "I": (48, 6, 5),
    "Au": (78, 2, 1),
    "Tl": (80, 6, 1),
}
# The third distance, near the minimum over the spin-free `h`, bohr.
CENTRES = {"hbr": 2.66, "hi": 3.03, "tlh": 3.57, "auh": 2.96}
STEP = 0.05
# `fb_host_scf::rhf::EIGENVALUE_FLOOR`.
OVERLAP_FLOOR = 1e-10
RESIDUAL_BAR = 1e-7


def orthogonalizer(mol) -> np.ndarray:
    """The canonical orthogonalizer above `OVERLAP_FLOOR`, for both spins:
    PySCF's functions are normalized, as the crate's SCF scales its own."""
    values, u = np.linalg.eigh(mol.intor_symmetric("int1e_ovlp"))
    keep = values > OVERLAP_FLOOR
    return np.kron(np.eye(2), u[:, keep] / np.sqrt(values[keep]))


def shell_occupations(symbol: str, energies: np.ndarray) -> np.ndarray:
    core, shell, electrons = SHELLS[symbol]
    occ = np.zeros(energies.size)
    order = np.argsort(energies)
    occ[order[:core]] = 1.0
    occ[order[core : core + shell]] = electrons / shell
    return occ


def ghf(mol, h, with_df, occupations, guess):
    """The converged GHF over the core Hamiltonian `h`, J and K fitted by
    `with_df` or, without one, exact: `(mf, density, energies, orbitals,
    energy)`, the orbitals those of the last density's Fock matrix."""
    # Not `scf.GHF(mol)`, which gives a one-electron H no SCF at all.
    mf = scf.ghf.GHF(mol).x2c1e()
    if with_df is not None:
        mf = mf.density_fit(with_df=with_df)
    x = orthogonalizer(mol)
    dropped = len(x) - x.shape[1]
    last = {}

    def eig(f, _s, *_args, **_kwargs):
        # Zero orbitals pad the dropped directions, at a huge energy.
        e, last["u"] = np.linalg.eigh(x.T @ f @ x)
        c = np.hstack([x @ last["u"], np.zeros((len(x), dropped))])
        return np.append(e, np.full(dropped, 1e9)), c

    mf.eig = eig
    mf.get_hcore = lambda *_: h
    mf.get_occ = lambda e=None, c=None: occupations(e)
    mf.conv_tol = 1e-10
    mf.conv_tol_grad = 1e-7
    mf.max_cycle = 100
    mf.diis = ScaledDiis(mf)
    mf.diis.Corth = x
    mf.kernel(guess)
    density = mf.make_rdm1()
    # Of the last density in the orthonormal basis, not read back through S,
    # which is good to its condition number.
    p = last["u"] * mf.mo_occ[: x.shape[1]] @ last["u"].conj().T
    fock = mf.get_fock(dm=density)
    f = x.T @ fock @ x
    fp = 0.5 * (f + f.conj().T) @ p
    residual = np.abs(fp - fp.conj().T).max()
    energies, c = eig(fock, None)
    assert residual < RESIDUAL_BAR, (mol.atom, residual)
    return mf, density, energies, c, float(mf.energy_tot(dm=density))


def fitting(mol, auxbasis):
    with_df = df.DF(mol, auxbasis=auxbasis)
    with_df.build()
    return with_df


def initial_guess(mol) -> np.ndarray:
    d = scf.hf.init_guess_by_minao(mol) / 2
    return np.kron(np.eye(2), d).astype(complex)


def spin_free_core(mol) -> np.ndarray:
    return np.kron(np.eye(2), scf.RHF(mol).sfx2c1e().get_hcore()).astype(complex)


def spin_free_atom(mol, with_df, symbol: str):
    """The averaged GHF of the atom `mol` over the spin-free X2C `h`."""
    return ghf(
        mol,
        spin_free_core(mol),
        with_df,
        lambda e: shell_occupations(symbol, e),
        initial_guess(mol),
    )


def screening_block(tree, atom: int, density: np.ndarray) -> np.ndarray:
    """The X2C-AMFI block, tree order, of `tree`'s atom `atom` at the
    two-component `density` over that atom's own PySCF functions."""
    n = len(density) // 2
    density = (density[:n, :n] + density[n:, n:]).real
    _, _, start, stop = tree.mol.aoslice_by_atom()[atom]
    at = np.flatnonzero((tree.order >= start) & (tree.order < stop))
    local = tree.order[at] - start
    d = density[np.ix_(local, local)] / np.outer(tree.norms[at], tree.norms[at])
    return x2c_amfi.atom_blocks(tree, atom, [d])[0]


def spin_orbit(tree, blocks) -> np.ndarray:
    """`(i/2) sum_k sigma_k (x) h2e^k` over PySCF's functions, `h2e` the
    atoms' tree `blocks` on the diagonal."""
    n = tree.nao
    h2e = np.zeros((3, n, n))
    start = 0
    for block in blocks:
        stop = start + block.shape[1]
        h2e[:, start:stop, start:stop] = block
        start = stop
    assert start == n
    h2e = tree.from_tree(h2e)
    return 0.5j * sum(
        np.kron(s, h) for s, h in zip(lib.PauliMatrices, h2e, strict=True)
    )


def levels(mf, h, c, symbol: str) -> dict:
    """The two levels of the p shell of the orbitals `c` under `h`."""
    core, shell, electrons = SHELLS[symbol]
    hole = electrons == shell - 1
    assert hole or electrons == 1
    p = c[:, core : core + shell]
    filled = c[:, : core + shell] if hole else c[:, :core]
    density = filled @ filled.conj().T
    j, k = mf.get_jk(mf.mol, density, hermi=1)
    fock = h + j - k
    closed = 0.5 * np.einsum("ij,ji", density, h + fock).real
    e = np.linalg.eigvalsh(p.conj().T @ fock @ p)
    half, three_halves = e[:2], e[2:]
    assert max(np.ptp(half), np.ptp(three_halves)) < 1e-7, (symbol, e)
    sign = -1.0 if hole else 1.0
    out = [closed + sign * x.mean() for x in (half, three_halves)]
    return {
        "levels": [round(float(x), 9) for x in out],
        "splitting_cm": round(float(abs(out[1] - out[0]) * HARTREE_TO_CM), 3),
    }


def atoms(blocks: dict) -> None:
    out = {}
    for name, basis, contraction, exact in ATOMS:
        tree = common.mole(name, contraction, basis)
        mol = tree.mol
        symbol = mol.atom_pure_symbol(0)
        bare = scf.GHF(mol).x2c1e().get_hcore()
        integrals = {"fitted": fitting(mol, common.aux_basis(name, basis))}
        if exact:
            integrals["exact"] = None
        out[tree.case] = {}
        for label, with_df in integrals.items():
            start = time.perf_counter()
            mf, guess, _, c, _ = spin_free_atom(mol, with_df, symbol)
            block = screening_block(tree, 0, guess)
            if contraction == "contracted":
                blocks[symbol] = block
            row = {}
            screened = bare + spin_orbit(tree, [block])
            for operator, h in (("bare", bare), ("screened", screened)):
                relaxed = ghf(
                    mol,
                    h,
                    with_df,
                    lambda e, symbol=symbol: shell_occupations(symbol, e),
                    guess,
                )[3]
                row[operator] = {
                    "first_order": levels(mf, h, c, symbol),
                    "scf": levels(mf, h, relaxed, symbol),
                }
            out[tree.case][label] = row
            text = ", ".join(
                f"{operator} {what} {x['splitting_cm']:.2f}"
                for operator, r in row.items()
                for what, x in r.items()
            )
            seconds = time.perf_counter() - start
            print(f"{tree.case} {label}: {text}, {seconds:.0f} s", flush=True)
    common.write_json("spinor_heavy/atoms.json", out)


def element_block(tree, atom: int) -> np.ndarray:
    """`screening_block` of an atom of a hydride, from its own SCF."""
    symbol = tree.mol.atom_pure_symbol(atom)
    one = gto.M(
        atom=[[symbol, (0.0, 0.0, 0.0)]],
        basis={symbol: tree.mol._basis[symbol]},
        spin=1,
        verbose=0,
    )
    auxbasis = {symbol: common.aux_basis(tree.name, SET)[symbol]}
    density = spin_free_atom(one, fitting(one, auxbasis), symbol)[1]
    return screening_block(tree, atom, density)


def minimum(distances: np.ndarray, energies: list[float]) -> tuple[float, float]:
    """The minimum of the cubic through four energies and its curvature."""
    cubic = np.polynomial.Polynomial.fit(distances, energies, 3)
    curvature = cubic.deriv(2)
    r = next(x for x in cubic.deriv().roots().real if curvature(x) > 0)
    return round(float(r), 6), round(float(curvature(r)), 6)


def hydride(tree, centre: float, so: np.ndarray) -> dict:
    distances = [round(centre + k * STEP, 6) for k in (-2, -1, 0, 1)]
    out: dict = {"distances": distances}
    electrons = tree.mol.nelectron
    density = None
    for at, distance in enumerate(distances):
        geometry = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, distance]])
        mol = tree.mol.set_geom_(geometry, unit="Bohr", inplace=False)
        with_df = fitting(mol, common.aux_basis(tree.name, SET))
        if density is None:
            density = initial_guess(mol)
        molecular = scf.GHF(mol).x2c1e().get_hcore()
        atomic = spinor_dlu.dlu_hcore(mol)
        for label, h in (
            ("spin_free", spin_free_core(mol)),
            ("molecular_bare", molecular),
            ("molecular_screened", molecular + so),
            ("atomic_bare", atomic),
            ("atomic_screened", atomic + so),
        ):
            _, density, e, _, energy = ghf(
                mol,
                h,
                with_df,
                lambda e: 1.0 * (np.argsort(np.argsort(e)) < electrons),
                density,
            )
            row = out.setdefault(label, {"energies": []})
            row["energies"].append(round(energy, 9))
            if at == 2:
                row["spinor_energies"] = [round(float(x), 9) for x in e[:electrons:2]]
    for label, row in out.items():
        if label != "distances":
            row["r_e"], row["k"] = minimum(np.array(distances), row["energies"])
    return out


def hydrides(blocks: dict) -> None:
    out = {}
    for name, centre in CENTRES.items():
        start = time.perf_counter()
        tree = common.mole(name, basis=SET)
        symbols = [tree.mol.atom_pure_symbol(atom) for atom in range(2)]
        for atom, symbol in enumerate(symbols):
            if symbol not in blocks:
                blocks[symbol] = element_block(tree, atom)
        so = spin_orbit(tree, [blocks[symbol] for symbol in symbols])
        out[name] = hydride(tree, centre, so)
        for label, row in out[name].items():
            if label == "distances":
                continue
            print(
                f"{name} {label}: r_e {row['r_e']:.5f} bohr, k {row['k']:.5f}, "
                f"E {row['energies'][2]:.8f}, top {row['spinor_energies'][-6:]}"
            )
        print(f"{name}: {time.perf_counter() - start:.0f} s", flush=True)
    common.write_json("spinor_heavy/hydrides.json", out)


def main() -> int:
    from pyscf.lib import param

    assert float(param.LIGHT_SPEED) == common.light_speed()
    start = time.perf_counter()
    blocks: dict = {}
    atoms(blocks)
    hydrides(blocks)
    print(f"{time.perf_counter() - start:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
