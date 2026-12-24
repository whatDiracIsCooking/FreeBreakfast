"""Transition dipoles between a ground state and core-excited roots over
one set of orbitals, and the K-edge as sticks (#5780).

    <I|mu|J> = sum_pq mu_pq <I|E_pq|J> + <I|J> (core + nuclear)

mu is the electrons' -r and the nuclei's +Z R, about the centre of nuclear
charge unless `origin` is given. <I|E_pq|J> is `rdm.trans_rdms`' dm1 at
the reach its table gives, (0, 0) for a dipole whatever the two spaces.
The overlap is not zero between a ground state and a HEXS root: each is an
eigenvector of its own projected H, the HEXS space inside the ground one.
So the core and the nuclei count at that weight, and the dipole of a
neutral molecule does not move with the origin.

**One set of orbitals** means the same active orbitals, element by
element, and the same core space: each state's core block is canonical
over its own Fock, a rotation the core's determinant does not see, so the
core is compared by its density. Two states that differ in either are
refused by name: their dipole needs biorthogonal orbitals (RASSI), which
is not built here.

`spectrum(ground, roots)` gives per root the excitation energy, the
dipole's components and f = (2/3) dE |mu|^2. Run from the repository root:

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools python -m hexs.dipoles

writes `results/dipoles/<case>.json`, the ground partner to its HEXS roots
at the partner's orbitals, both molecules.
"""

from __future__ import annotations

import json

import numpy
from pyscf.data.nist import HARTREE2EV

from hexs import rdm, states

RESULTS = states.HERE / "results" / "dipoles"
# Active orbitals or a core density further apart than this are other
# orbitals: the same array gives 0, and a core rotation rounds below it.
SAME = 1e-10


def molecule_of(state: dict):
    """The state's PySCF molecule, and no SCF run for it."""
    name = states.CASES[state["name"]][0]
    if name not in _MOLECULES:
        _MOLECULES[name] = states.case_of(name).mol
    return _MOLECULES[name]


_MOLECULES: dict = {}


def charge_centre(mol) -> numpy.ndarray:
    z = mol.atom_charges()
    return z @ mol.atom_coords() / z.sum()


def integrals(mol, origin) -> numpy.ndarray:
    """The AO integrals of r - origin, (3, n_ao, n_ao)."""
    with mol.with_common_orig(origin):
        return mol.intor_symmetric("int1e_r", comp=3)


def check_shared(bra: dict, ket: dict) -> None:
    """Refuse two states that are not over one set of orbitals."""
    names = f"{bra['name']} and {ket['name']}"
    nc, na = ket["ncore"], ket["nact"]
    if bra["mo"].shape != ket["mo"].shape or (bra["ncore"], bra["nact"]) != (nc, na):
        raise ValueError(f"{names} have different orbital spaces")
    act = slice(nc, nc + na)
    cores = [s["mo"][:, :nc] @ s["mo"][:, :nc].T for s in (bra, ket)]
    miss = max(
        numpy.abs(bra["mo"][:, act] - ket["mo"][:, act]).max(),
        numpy.abs(cores[0] - cores[1]).max(),
    )
    if miss > SAME:
        raise ValueError(
            f"{names} are over different orbitals (they differ by {miss:.1e}): "
            "their dipole needs biorthogonal orbitals, RASSI"
        )


def overlap(bra: dict, ket: dict, i: int = 0, j: int = 0) -> float:
    """<I|J>, over one set of orbitals."""
    return float(numpy.vdot(bra["cis"][i], ket["cis"][j]))


def transition(bra: dict, ket: dict, i: int = 0, j: int = 0, origin=None):
    """<I|mu|J>, I root `i` of `bra` and J root `j` of `ket`, its three
    components in atomic units."""
    check_shared(bra, ket)
    mol = molecule_of(ket)
    origin = charge_centre(mol) if origin is None else numpy.asarray(origin)
    nc, na = ket["ncore"], ket["nact"]
    r = integrals(mol, origin)
    core, active = ket["mo"][:, :nc], ket["mo"][:, nc : nc + na]
    left, right = rdm.Space.of(bra), rdm.Space.of(ket)
    dm1 = right.trans_rdms(bra["cis_ras"][i], ket["cis_ras"][j], (0, 0), bra=left)
    fixed = mol.atom_charges() @ (mol.atom_coords() - origin)
    fixed -= 2 * numpy.einsum("xmn,mi,ni->x", r, core, core, optimize=True)
    mu = numpy.einsum("xmn,mp,nq,pq->x", r, active, active, dm1["dm1"], optimize=True)
    return overlap(bra, ket, i, j) * fixed - mu


def spectrum(ground: dict, roots: dict) -> list[dict]:
    """The sticks from `ground`'s first root to every root of `roots`."""
    out = []
    for j, energy in enumerate(roots["energies"]):
        mu = transition(ground, roots, 0, j)
        de = energy - ground["energies"][0]
        out.append(
            {
                "overlap": overlap(ground, roots, 0, j),
                "excitation": de,
                "excitation_ev": de * HARTREE2EV,
                "mu": mu.tolist(),
                "mu_norm": float(numpy.linalg.norm(mu)),
                "oscillator_strength": float(2 / 3 * de * mu @ mu),
            }
        )
    return out


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name in states.MOLECULES:
        ground, roots = states.load(f"{name}_ground"), states.load(name)
        out = {
            "ground": ground["name"],
            "roots": roots["name"],
            "origin": charge_centre(molecule_of(roots)).tolist(),
            "ground_dipole": transition(ground, ground).tolist(),
            "sticks": spectrum(ground, roots),
        }
        (RESULTS / f"{name}.json").write_text(json.dumps(out, indent=2) + "\n")
        print(f"{name}: ground dipole {out['ground_dipole']}")
        for k, s in enumerate(out["sticks"]):
            print(
                f"  root {k}: {s['excitation_ev']:.3f} eV, |mu| {s['mu_norm']:.6f}, "
                f"f {s['oscillator_strength']:.6f}, mu {numpy.round(s['mu'], 6)}, "
                f"overlap {s['overlap']:.1e}"
            )


if __name__ == "__main__":
    main()
