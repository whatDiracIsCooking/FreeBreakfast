"""The probe point of fb-steps' population tests: PySCF's DF-ROHF of
high-spin [FeCl6]3- (6A1g, t2g3 eg2) in cc-pVDZ over cc-pVDZ-acCD-6-6, at
the geometry of `runs/fecl6_ccpvdz_accd.xyz`, in `fecl6_rohf.json`, with
the IAO populations over MINAO and Fe's d block per spin.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=6 uv run --frozen --group tools python \\
        steps/tests/data/fecl6_rohf_reference.py

Both sets, and MINAO, are the BSE JSON documents the binary compiles in,
read through `molecule.py` beside this script; the XYZ's Angstrom are
converted to bohr there at CODATA 2018, the tree's reader's. As
`df_rohf_reference.py`: `mol.symmetry = False`, `conv_tol_grad` 1e-9,
internally stable by PySCF's `stability`; but `conv_tol` 1e-10, the
fixture's energy tolerance, for its reason: at 4020 Eh PySCF's energy
moves by about 1e-11 between builds at one density.

**Where it starts.** PySCF alone, from the superposition of atomic
densities, reaches this state's energy (`energy_from_sad`, held within
1e-8 Eh of `energy`) but never `conv_tol_grad`: its iterations stall near
|g| = 1e-7, DIIS, level-shifted DIIS and the second-order solver
alike, while its own
gradient at the fixture's orbitals is 7e-11. So the reference point is
PySCF converged, to its own `conv_tol_grad`, from the fixture's
`orbitals.npy` (PySCF's normalization: the tree's coefficients times each
function's contraction norm, `molecule.py`), and the run from SAD is the
check that it is the state PySCF finds by itself.

What it writes, beside the energy, the nuclear repulsion, the occupations
and the orbital energies (the eigenvalues of PySCF's default Roothaan
effective Fock, hartree, class by class, each class ascending, as the tree
publishes them):

- `gap`, Delta: the smallest of the three ROHF gaps across the occupation
  classes (singly occupied less doubly occupied, virtual less singly
  occupied, virtual less doubly occupied, each the lowest of the upper
  class less the highest of the lower), hartree.
- Over the IAOs of all `n_alpha` occupied columns (`lo.iao.iao` over
  MINAO, Loewdin-orthonormalized, as `ibo_reference.py` builds them), with
  `C_IAO = IAO^T S C`: per atom the alpha population, the sum of
  `C_IAO[r, i]^2` over the atom's rows r and `i < n_alpha`, the beta one
  over `i < n_beta`, the charges `Z - alpha - beta` and the spin
  populations `alpha - beta`. `C_IAO` is invariant under the AO
  normalization, so PySCF's renormalized contractions need no conversion.
- Fe's d block per spin: the eigenvalues, ascending, of
  `C_IAO[d, :n] C_IAO[d, :n]^T`, d the five rows of Fe's MINAO d shell,
  invariant under the functions' order and sign within the shell.

**The bars, first order.** The residuals of the two SCFs, PySCF's
`conv_tol_grad` and the tree's commutator, sum to `r = 1.1e-9`. The orbital
Hessian's smallest diagonal is `4 Delta` per rotation, so a rotation is off
by at most `r / (4 Delta)`, and a density element, two rotations' worth, by
`r / (2 Delta)`: `r / Delta` keeps a factor of 2 to spare. A population is
a trace over the atom's rows, so `population_bar = m r / Delta`, m the
largest atom's MINAO function count (Fe's 15); an eigenvalue of the 5 x 5
d block moves by at most its perturbation's norm (Weyl), at most 5 times
its largest element's, so `eigenvalue_bar = 5 r / Delta`; each floored at
1e-12. The script refuses, writing nothing, when Delta < 0.02 hartree,
where those bars pass 1e-6 and 2.5e-7 and stop being informative.

A sanity check before anything is written: each of the five singly
occupied orbitals carries IAO weight above 0.8 on Fe's d rows
(`somo_d_weights`), so the state is the 6A1g d5, not a ligand-hole state,
whose hole would carry almost none. Not 0.9: the eg pair is
sigma-antibonding with the Cl 3p, and its covalency holds it near 0.87,
the t2g triple near 0.97.
"""

from __future__ import annotations

import datetime
import importlib.util
import json
import platform
from pathlib import Path

import numpy as np
import pyscf
from pyscf import gto, lib, lo, scf

HERE = Path(__file__).resolve().parent
MOLECULE = HERE / "molecule.py"
XYZ = HERE / "runs" / "fecl6_ccpvdz_accd.xyz"
RUN = HERE / "runs" / "fecl6_ccpvdz_accd"
OUT = HERE / "fecl6_rohf.json"
COMMAND = (
    "OMP_NUM_THREADS=6 uv run --frozen --group tools python "
    "steps/tests/data/fecl6_rohf_reference.py"
)
NAME = "fecl6_ccpvdz_accd"
BASIS, AUX_BASIS = "cc-pvdz", "cc-pvdz-accd-6-6"
CHARGE, SPIN = -3, 5
# PySCF's conv_tol_grad plus the fixture's commutator_tolerance.
RESIDUAL = 1e-9 + 1e-10
# The gap under which the bars stop being informative, hartree.
MIN_GAP = 0.02
FLOOR = 1e-12
# PySCF's own run from SAD against the reference point: its |g| near 1e-7
# through a Hessian of order 1 leaves the energy at second order, 1e-14,
# so 1e-8 Eh says the same state with room for the stall's wander.
SAD_AGREEMENT = 1e-8
# The singly occupied orbitals' least IAO weight on Fe's d rows: the eg
# pair's covalency holds it near 0.87, a ligand hole's would be near 0.
D_WEIGHT = 0.8


def module(name: str, path: Path):
    """The script at `path`, as a module."""
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main() -> None:
    ref = module("molecule_reference", MOLECULE)
    atoms = ref.read_xyz(XYZ)
    symbols = sorted({s for s, _ in atoms})
    orb_doc = ref.bse_document(BASIS, "basis")
    aux_doc = ref.bse_document(AUX_BASIS, "aux_basis")
    minao_doc = ref.bse_document("minao", "basis")
    mol = gto.M(
        atom=atoms,
        basis={s: ref.basis_from_bse(orb_doc, s) for s in symbols},
        unit="Bohr",
        charge=CHARGE,
        spin=SPIN,
        cart=False,
        symmetry=False,
        verbose=4,
    )
    mf = scf.ROHF(mol).density_fit(
        auxbasis={s: ref.basis_from_bse(aux_doc, s) for s in symbols}
    )
    # PySCF alone, from the superposition of atomic densities (the tree's
    # guess; its default MINAO projection lands in a state 0.74 Eh higher):
    # 60 DIIS cycles, then level-shifted DIIS. It reaches this state's
    # energy but not conv_tol_grad: its iterations stall near |g| = 1e-7
    # (DIIS, level-shifted DIIS and the second-order solver alike), so it
    # is the cross-check of the energy and the state, not the reference.
    # conv_tol 1e-10, not 1e-12: at |E| = 4020 Eh PySCF's energy moves by
    # about 1e-11 between builds at one density, the fixture's reason for
    # its energy_tolerance. conv_tol_grad, the residual the bars rest on,
    # is the other scripts' 1e-9.
    mf.conv_tol = 1e-10
    mf.conv_tol_grad = 1e-9
    mf.max_cycle = 60
    mf.init_guess = "atom"
    mf.kernel()
    mf.level_shift = 0.3
    mf.max_cycle = 100
    mf.kernel(dm0=mf.make_rdm1())
    from_sad = float(mf.e_tot)
    # The reference point: PySCF converged to its own conv_tol_grad from
    # the fixture's orbitals, in PySCF's normalization (the tree's
    # coefficients times each function's contraction norm D).
    _, _, d_orb, _ = ref.named(XYZ, BASIS, AUX_BASIS)
    seed = np.load(RUN / "orbitals.npy") * d_orb[:, None]
    seed_occ = np.zeros(mol.nao)
    seed_occ[: mol.nelec[1]] = 2.0
    seed_occ[mol.nelec[1] : mol.nelec[0]] = 1.0
    mf.level_shift = 0.0
    mf.max_cycle = 50
    mf.kernel(dm0=mf.make_rdm1(seed, seed_occ))
    if not mf.converged:
        raise SystemExit(f"{NAME}: not converged, nothing written")
    _, _, stable, _ = mf.stability(return_status=True)
    if not stable:
        raise SystemExit(f"{NAME}: not internally stable, nothing written")
    n_alpha, n_beta = mol.nelec
    occ = mf.mo_occ
    classes = [np.flatnonzero(occ == k) for k in (2, 1, 0)]
    if [c.size for c in classes[:2]] != [n_beta, n_alpha - n_beta]:
        raise SystemExit(f"{NAME}: occupations {occ}")
    eps = np.asarray(mf.mo_energy)
    by_class = [np.sort(eps[c]) for c in classes]
    doubly, singly, virtual = by_class
    gap = float(
        min(
            singly[0] - doubly[-1],
            virtual[0] - singly[-1],
            virtual[0] - doubly[-1],
        )
    )
    print(f"{NAME}: E {mf.e_tot:.12f}, from SAD {from_sad:.12f}, gap {gap:.6f} Eh")
    if abs(from_sad - mf.e_tot) > SAD_AGREEMENT:
        raise SystemExit(f"{NAME}: PySCF from SAD ends at {from_sad}, nothing written")
    if gap < MIN_GAP:
        raise SystemExit(f"{NAME}: gap {gap:e} < {MIN_GAP}, nothing written")

    # The occupied columns, doubly then singly occupied, each ascending.
    order = [i for c in classes[:2] for i in c[np.argsort(eps[c])]]
    c_occ = mf.mo_coeff[:, order]
    s = mol.intor_symmetric("int1e_ovlp")
    minao = {sym: ref.basis_from_bse(minao_doc, sym) for sym in symbols}
    iaos = lo.orth.vec_lowdin(lo.iao.iao(mol, c_occ, minao=minao), s)
    c_iao = iaos.T @ s @ c_occ
    pmol = lo.iao.reference_mol(mol, minao)
    slices = [(p0, p1) for _, _, p0, p1 in pmol.offset_nr_by_atom()]
    sq = c_iao**2
    alpha = np.array([sq[p0:p1, :n_alpha].sum() for p0, p1 in slices])
    beta = np.array([sq[p0:p1, :n_beta].sum() for p0, p1 in slices])
    z = mol.atom_charges().astype(float)
    m = max(p1 - p0 for p0, p1 in slices)

    # Fe's MINAO d shell: atom 0, the one shell of l = 2.
    ao_loc = pmol.ao_loc_nr()
    d_shells = [
        b
        for b in range(pmol.nbas)
        if pmol.bas_atom(b) == 0 and pmol.bas_angular(b) == 2
    ]
    if len(d_shells) != 1 or atoms[0][0] != "Fe":
        raise SystemExit(f"{NAME}: Fe's MINAO d shells {d_shells}")
    d = np.arange(ao_loc[d_shells[0]], ao_loc[d_shells[0] + 1])
    weights = sq[d][:, n_beta:n_alpha].sum(axis=0)
    print(f"{NAME}: singly occupied d weights {weights}")
    if not (weights > D_WEIGHT).all():
        raise SystemExit(f"{NAME}: not the d5 state: d weights {weights}")
    d_block = {
        spin: [float(v) for v in np.linalg.eigvalsh(c_iao[d, :n] @ c_iao[d, :n].T)]
        for spin, n in (("alpha", n_alpha), ("beta", n_beta))
    }
    print(f"{NAME}: d block {d_block}")

    out = {
        "description": (
            "PySCF DF-ROHF (spherical, conv_tol 1e-10, conv_tol_grad 1e-9, "
            "internally stable) of high-spin [FeCl6]3- over this tree's "
            "data/basis and data/aux_basis files, at runs/fecl6_ccpvdz_accd.xyz: "
            "total energy, nuclear repulsion, orbital energies (the Roothaan "
            "effective Fock's, class by class, each ascending), the smallest ROHF "
            "gap, the IAO (MINAO, Loewdin) populations per atom and spin, charges "
            "and spin populations, and Fe's d block's eigenvalues per spin, "
            "ascending; hartree, the bars by the generator's docstring"
        ),
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": np.__version__,
            "threads": lib.num_threads(),
            "date": datetime.date.today().isoformat(),
            "host": platform.node(),
            "command": COMMAND,
            "converger": "diis from runs/fecl6_ccpvdz_accd/orbitals.npy",
        },
        "name": NAME,
        "basis": BASIS,
        "aux_basis": AUX_BASIS,
        "charge": CHARGE,
        "multiplicity": SPIN + 1,
        "nao": int(mol.nao),
        "naux": int(mf.with_df.auxmol.nao),
        "n_alpha": int(n_alpha),
        "n_beta": int(n_beta),
        "energy": float(mf.e_tot),
        "energy_from_sad": from_sad,
        "nuclear_repulsion": float(mol.energy_nuc()),
        "mo_energies": [float(e) for c in by_class for e in c],
        "gap": gap,
        "residual": RESIDUAL,
        "population_bar": max(m * RESIDUAL / gap, FLOOR),
        "eigenvalue_bar": max(5 * RESIDUAL / gap, FLOOR),
        "alpha_populations": [float(v) for v in alpha],
        "beta_populations": [float(v) for v in beta],
        "charges": [float(v) for v in z - alpha - beta],
        "spin_populations": [float(v) for v in alpha - beta],
        "somo_d_weights": [float(v) for v in weights],
        "fe_d_block": d_block,
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
