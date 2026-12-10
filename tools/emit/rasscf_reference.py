#!/usr/bin/env python3
"""The DF RASCI references and the RASSCF start point:
`mcscf/gpu/tests/data/rasscf_df.json` (docs/rasscf.md, "The references"
and "The bars").

PySCF has no RAS, so the restriction is `tools/emit/rasci_reference.py`'s
masked `fci.direct_spin1` (`RasFCI`), handed to PySCF's `mcscf` as its
`fcisolver`; its guard, no root whose residual ||(P H~ P - E) c|| is above
1e-10, is carried. Each case is a molecule of `examples/` in this tree's
own orbital and aux basis documents (data/basis/, data/aux_basis/, read
through `steps/tests/data/molecule.py` as `tools/emit/casci_reference.py`
reads them), the orbitals written as `tools/emit/casscf_reference.py`
writes them:

- **The SCF** is PySCF's density-fitted RHF, or ROHF at a multiplicity
  above 1, over the case's aux set (`conv_tol` 1e-14, `conv_tol_grad`
  1e-10): the SCF the `[rasci]` step runs, since a CI energy is first order
  in its orbitals. The active orbitals are its frontier n_cas above the
  (N - n_elecas) / 2 lowest, in the order RAS1, RAS2, RAS3.
- **RASCI**: `mcscf.CASCI(...).density_fit(...)` over the SCF's orbitals,
  `RasFCI` its `fcisolver`, the lowest `nroots` of spin S, `nroots` the
  case's weights. **Its own check**: with limits no determinant violates,
  the same route returns PySCF's DF `mcscf.CASCI` over `fci.direct_spin1`
  (`fix_spin_`) at 1e-10 hartree, two diagonalizations' tolerance.
- **The start point** of a RASSCF at those orbitals and the RASCI's CI,
  over docs/rasscf.md's pairs ("The pairs": for q in one of the spaces
  core, RAS1, RAS2, RAS3, every p of a later space, so the inter-subspace
  active pairs RAS1-RAS2, RAS1-RAS3 and RAS2-RAS3 are among them and no
  pair within a subspace is), `uniq_var_indices` patched to them:
  g_pq = 2 (F_pq - F_qp) from the generalized Fock (its core columns
  2 (F^I + F^A), its active ones F^I gamma + (pu|vw) Gamma, its virtual
  ones zero, every two-electron quantity over the fit), apart from
  `mc1step.gen_g_hop`; and H, the orbital Hessian at fixed CI, dense,
  twice `h_op`'s, one product per unit vector. `gen_g_hop`'s own `h_diag`
  is not H's diagonal over the active-active pairs (PySCF leaves those
  terms commented out), so the doubled `h_diag` written is H's diagonal.

**The checks**, every one in the same run, each refusing to write:

- g two ways: the Fock-built g against twice `gen_g_hop`'s, over every
  pair, at 1e-10 relative to ||g||, the same sums in another order;
- g against the central difference of the energy at fixed RDMs, every
  pair, and H's columns along every active-active pair and two others
  against the central difference of g, at h = 1e-4, to 1e-6 hartree (the
  truncation h^2 |d^3 E| / 6 is a few 1e-8 at |d^3 E| of 10 hartree, the
  rounding 1e-12 / h). g at x is the gradient at the rotated orbitals
  C exp(kappa(x)); the derivative of E(C exp(kappa(x))) along x_i is its
  product with dexp: kappa_i - [kappa(x), kappa_i] / 2, to the first order
  the difference keeps.

**The fixture.** Per case the spec (`ras`, `max_holes`, `max_electrons`,
`nelec`, `ncore`, `weights`, the SCF), its `scf_energy`, and:

- `c`, the SCF's orbitals, `nao x nmo` in the tree's AO order and
  normalization (`casscf_reference.tree_rows` and the contraction norms);
- `e_core`, `h` (h_eff, n_cas x n_cas) and `eri` ((tu|vw), n_cas^4), the
  fitted active-space integrals over those orbitals;
- `rasci`: per root its `energy`, `ci` (the vector in the block order of
  `rasci_reference.RasSpace`, #3467), `rdm1` and `rdm2` (`make_rdm12`'s,
  spin-summed, Gamma[p, q, r, s] = <p+ r+ s q>);
- `start`: `rdm1` and `rdm2`, the weighted ones, `energy` = E_core +
  h.gamma + 1/2 (tu|vw).Gamma, the weighted energy; `pairs`,
  `[p, q, gradient, hessian_diagonal]` each in the tree's order (q outer,
  p ascending), g_pq in the tree's convention (twice `gen_g_hop`'s) and
  H's diagonal, signed at `c`; `gradient_norm`, `g_hessian_g` and
  `hessian_g_norm`.

A case has no `minimum` block: the RASSCF minima and their guard are
#3541's, which adds one per case beside `start` on cases chosen for it
(water's [2, 2, 2] at two holes and two electrons is a saddle of the
CI-relaxed energy, not a minimum). Arrays are `{"shape", "values"}`,
row-major. Hartree; MO indices absolute.

    OMP_NUM_THREADS=12 uv run --frozen --group tools python \\
        tools/emit/rasscf_reference.py

from the repo root writes mcscf/gpu/tests/data/rasscf_df.json. Re-run it to
regenerate; the file is never hand-edited. A rerun agrees to threaded
rounding, not byte for byte.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib

import numpy
import pyscf
from casscf_reference import tree_rows
from pyscf import ao2mo, fci, mcscf, scf
from pyscf.fci import direct_spin1
from pyscf.mcscf import mc1step
from rasci_reference import RasFCI

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "mcscf" / "gpu" / "tests" / "data" / "rasscf_df.json"
COMMAND = (
    "OMP_NUM_THREADS=12 uv run --frozen --group tools python "
    "tools/emit/rasscf_reference.py"
)
AUX_BASIS = "cc-pvdz-jkfit"
SCF_CONV_TOL = 1e-14
SCF_CONV_TOL_GRAD = 1e-10
# The RASCI's own check against PySCF's CASCI: two diagonalizations.
ROOTS = 1e-10
# The Fock-built g against gen_g_hop's, relative to ||g||.
TWO_WAYS = 1e-10
# The central differences: step and bar (hartree).
STEP = 1e-4
DIFFERENCE = 1e-6
# H's columns checked beside every active-active pair's.
OTHER_COLUMNS = 2
# E_core + h.gamma + 1/2 (tu|vw).Gamma against a root's energy.
RDM_ENERGY = 1e-10

# Water 6-31G, CAS(6,6) over the frontier orbitals, ras [2, 2, 2] at two
# holes and two electrons: one singlet; two singlets at [0.5, 0.5]; the
# cation's doublet over DF-ROHF.
CASES = [
    {
        "name": "h2o_631g_ras222",
        "xyz": "water.xyz",
        "charge": 0,
        "multiplicity": 1,
        "nelecas": 6,
        "weights": [1.0],
    },
    {
        "name": "h2o_631g_ras222_sa2",
        "xyz": "water.xyz",
        "charge": 0,
        "multiplicity": 1,
        "nelecas": 6,
        "weights": [0.5, 0.5],
    },
    {
        "name": "h2o_cation_631g_ras222",
        "xyz": "water_cation.xyz",
        "charge": 1,
        "multiplicity": 2,
        "nelecas": 5,
        "weights": [1.0],
    },
]
SPACE = {
    "basis": "6-31g",
    "ncas": 6,
    "ras": [2, 2, 2],
    "max_holes": 2,
    "max_electrons": 2,
}


def molecule_module():
    """`steps/tests/data/molecule.py`, as a module."""
    spec = importlib.util.spec_from_file_location(
        "molecule_reference", ROOT / "steps" / "tests" / "data" / "molecule.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def array(a) -> dict:
    a = numpy.asarray(a)
    return {"shape": list(a.shape), "values": [float(x) for x in a.reshape(-1)]}


def pair_mask(nmo: int, ncore: int, ras: list[int]):
    """docs/rasscf.md's pairs as a mask[p, q], p > q: for q in a space,
    every p of the later spaces."""
    n1, n2, n3 = ras
    bounds = [0, ncore, ncore + n1, ncore + n1 + n2, ncore + n1 + n2 + n3]
    mask = numpy.zeros((nmo, nmo), dtype=bool)
    for start, end in zip(bounds, bounds[1:], strict=False):
        mask[end:, start:end] = True
    return mask


def tree_order(mask) -> list[tuple[int, int]]:
    """The pairs (p, q) in the tree's order: q outer, p ascending."""
    return [(int(p), int(q)) for q, p in numpy.argwhere(mask.T)]


class Case:
    """One case: its molecule, its DF SCF and the active space over it."""

    def __init__(self, spec: dict, molecule):
        self.spec = {**spec, **SPACE}
        path = ROOT / "examples" / spec["xyz"]
        mol, aux, norms, _ = molecule.named(path, SPACE["basis"], AUX_BASIS)
        mol.charge = spec["charge"]
        mol.spin = spec["multiplicity"] - 1
        mol.build()
        self.mol, self.aux, self.norms = mol, aux, norms
        self.atoms = molecule.read_xyz(path)
        doc = molecule.bse_document(SPACE["basis"], "basis")
        self.basis = {
            s: molecule.basis_from_bse(doc, s) for s in {s for s, _ in self.atoms}
        }
        two_s = spec["multiplicity"] - 1
        ncas = SPACE["ncas"]
        nelecas = spec["nelecas"]
        self.ncas = ncas
        self.ncore = (mol.nelectron - nelecas) // 2
        self.nelec = ((nelecas + two_s) // 2, (nelecas - two_s) // 2)
        self.weights = list(spec["weights"])

        mf = scf.RHF(mol) if mol.spin == 0 else scf.ROHF(mol)
        mf = mf.density_fit(auxbasis=aux._basis)
        mf.conv_tol = SCF_CONV_TOL
        mf.conv_tol_grad = SCF_CONV_TOL_GRAD
        mf.max_cycle = 200
        mf.verbose = 0
        mf.kernel()
        assert mf.converged, spec["name"]
        assert mf.with_df.auxmol.nao == aux.nao, spec["name"]
        self.mf = mf
        self.mask = pair_mask(mf.mo_coeff.shape[1], self.ncore, SPACE["ras"])

    def solver(self, restricted: bool = True) -> RasFCI:
        ras = SPACE["ras"]
        if restricted:
            limits = SPACE["max_holes"], SPACE["max_electrons"]
        else:
            # The limits no determinant violates.
            limits = 2 * ras[0], 2 * ras[2]
        solver = RasFCI(ras, *limits)
        solver.nroots = len(self.weights)
        return solver

    def casci(self, fcisolver):
        mc = mcscf.CASCI(self.mf, self.ncas, self.nelec).density_fit(
            auxbasis=self.aux._basis
        )
        mc.fcisolver = fcisolver
        mc.verbose = 0
        mc.kernel(self.mf.mo_coeff)
        return [float(e) for e in numpy.atleast_1d(mc.e_tot)], mc

    def casscf(self):
        """The DF CASSCF over the masked solver and the RAS pairs, for
        `gen_g_hop`, `ao2mo` and the packing."""
        mc = mcscf.CASSCF(self.mf, self.ncas, self.nelec).density_fit(
            auxbasis=self.aux._basis
        )
        mc.fcisolver = self.solver()
        mc.verbose = 0
        mask = self.mask
        mc.uniq_var_indices = lambda nmo, ncore, ncas, frozen: mask
        return mc


def own_check(case: Case) -> float:
    """The RASCI route at limits no determinant violates against PySCF's
    DF CASCI over `fci.direct_spin1`."""
    got, _ = case.casci(case.solver(restricted=False))
    solver = fci.direct_spin1.FCI()
    solver.conv_tol = 1e-14
    solver.nroots = len(case.weights)
    two_s = case.nelec[0] - case.nelec[1]
    solver = fci.addons.fix_spin_(solver, ss=two_s * (two_s + 2) / 4)
    want, _ = case.casci(solver)
    off = float(numpy.abs(numpy.subtract(got, want)).max())
    assert off < ROOTS, f"{case.spec['name']}: own RASCI check off by {off}"
    return off


def active_integrals(case: Case, mc, mo):
    h1, e_core = mc.get_h1eff(mo)
    eri = ao2mo.restore(1, mc.get_h2eff(mo), case.ncas)
    return float(e_core), h1, eri


def fock_gradient_matrix(case: Case, mc, mo, rdm1, rdm2):
    """2 (F - F^T) over every (p, q), F the generalized Fock from the
    fitted integrals."""
    ncore, ncas = case.ncore, case.ncas
    nocc = ncore + ncas
    nmo = mo.shape[1]
    core, act = mo[:, :ncore], mo[:, ncore:nocc]
    dms = numpy.array([2 * core @ core.T, act @ rdm1 @ act.T])
    vj, vk = mc.with_df.get_jk(dms, hermi=1)
    hcore = case.mf.get_hcore()
    fi = mo.T @ (hcore + vj[0] - 0.5 * vk[0]) @ mo
    fa = mo.T @ (vj[1] - 0.5 * vk[1]) @ mo
    paaa = mc.with_df.ao2mo((mo, act, act, act), compact=False).reshape(
        nmo, ncas, ncas, ncas
    )
    f = numpy.zeros((nmo, nmo))
    f[:, :ncore] = 2 * (fi + fa)[:, :ncore]
    f[:, ncore:nocc] = fi[:, ncore:nocc] @ rdm1.T + numpy.einsum(
        "puvw,tuvw->pt", paaa, rdm2
    )
    return 2 * (f - f.T)


def rotated(mc, mo, x):
    return mo @ mc1step.expmat(mc.unpack_uniq_var(x))


def check_differences(case: Case, mc, mo, rdm1, rdm2, g, hessian) -> float:
    """g against the central difference of the energy at fixed RDMs, every
    pair; H's columns along every active-active pair and OTHER_COLUMNS
    others against the central difference of the derivative along x."""
    name = case.spec["name"]
    size = g.size

    def energy(x):
        e_core, h1, eri = active_integrals(case, mc, rotated(mc, mo, x))
        return (
            e_core
            + numpy.einsum("tu,tu", h1, rdm1)
            + 0.5 * numpy.einsum("tuvw,tuvw", eri, rdm2)
        )

    worst = 0.0
    for i in range(size):
        x = numpy.zeros(size)
        x[i] = STEP
        slope = (energy(x) - energy(-x)) / (2 * STEP)
        worst = max(worst, abs(slope - g[i]))
    assert worst < DIFFERENCE, f"{name}: g off its difference by {worst}"

    units = [mc.unpack_uniq_var(e) for e in numpy.eye(size)]

    def derivative(x):
        """dE(C exp(kappa(x)))/dx, the gradient at the rotated orbitals
        through dexp."""
        full = fock_gradient_matrix(case, mc, rotated(mc, mo, x), rdm1, rdm2)
        kappa = mc.unpack_uniq_var(x)
        # <G, A> over p > q is half the elementwise sum of two antisymmetric
        # matrices.
        return numpy.array(
            [0.5 * numpy.sum(full * (k - 0.5 * (kappa @ k - k @ kappa))) for k in units]
        )

    pairs = tree_order(case.mask)
    index = numpy.full(case.mask.shape, -1)
    index[case.mask] = numpy.arange(size)
    ncore, n1, n2 = case.ncore, *SPACE["ras"][:2]
    nocc = ncore + case.ncas
    active = [int(index[p, q]) for p, q in pairs if ncore <= q < nocc and p < nocc]
    assert len(active) == n1 * n2 + n1 * SPACE["ras"][2] + n2 * SPACE["ras"][2]
    others = [k for k in range(size) if k not in active][:: size // OTHER_COLUMNS]
    worst = 0.0
    for j in active + others[:OTHER_COLUMNS]:
        x = numpy.zeros(size)
        x[j] = STEP
        column = (derivative(x) - derivative(-x)) / (2 * STEP)
        worst = max(worst, numpy.abs(column - hessian[:, j]).max())
    assert worst < DIFFERENCE, f"{name}: H off its difference by {worst}"
    return worst


def reference(spec: dict, molecule) -> dict:
    case = Case(spec, molecule)
    name = spec["name"]
    mf, mo = case.mf, case.mf.mo_coeff
    rows = tree_rows(case.mol, case.atoms, case.basis)
    own = own_check(case)

    energies, casci = case.casci(case.solver())
    vectors = casci.ci if len(case.weights) > 1 else [casci.ci]
    space = case.solver().space(case.ncas, case.nelec)
    e_core, h1, eri = active_integrals(case, casci, mo)
    roots = []
    rdm1 = numpy.zeros((case.ncas,) * 2)
    rdm2 = numpy.zeros((case.ncas,) * 4)
    for w, e, c in zip(case.weights, energies, vectors, strict=True):
        d1, d2 = direct_spin1.make_rdm12(c, case.ncas, case.nelec)
        check = (
            e_core
            + numpy.einsum("tu,tu", h1, d1)
            + 0.5 * numpy.einsum("tuvw,tuvw", eri, d2)
        )
        assert abs(check - e) < RDM_ENERGY, f"{name}: a root's RDM energy {check}"
        rdm1 += w * d1
        rdm2 += w * d2
        roots.append(
            {
                "energy": e,
                "ci": array(numpy.asarray(c).reshape(-1)[space.elements]),
                "rdm1": array(d1),
                "rdm2": array(d2),
            }
        )
    weighted = float(numpy.dot(case.weights, energies))

    mc = case.casscf()
    half_g, _, h_op, _ = mc1step.gen_g_hop(mc, mo, 1, rdm1, rdm2, mc.ao2mo(mo))
    g = mc.pack_uniq_var(fock_gradient_matrix(case, mc, mo, rdm1, rdm2))
    two_ways = numpy.linalg.norm(g - 2 * half_g) / numpy.linalg.norm(g)
    assert two_ways < TWO_WAYS, f"{name}: g two ways off by {two_ways}"
    hessian = 2 * numpy.column_stack([h_op(e) for e in numpy.eye(g.size)])
    asym = numpy.abs(hessian - hessian.T).max()
    assert asym < 1e-10 * numpy.abs(hessian).max(), f"{name}: H not symmetric"
    differences = check_differences(case, mc, mo, rdm1, rdm2, g, hessian)

    index = numpy.full(case.mask.shape, -1)
    index[case.mask] = numpy.arange(g.size)
    h_diag = numpy.diag(hessian)
    pairs = [
        [p, q, float(g[index[p, q]]), float(h_diag[index[p, q]])]
        for p, q in tree_order(case.mask)
    ]
    hg = hessian @ g
    print(
        f"{name}: SCF {mf.e_tot:.10f}, RASCI {energies}, own check {own:.1e}, "
        f"g two ways {two_ways:.1e}, differences {differences:.1e}, "
        f"||g|| {numpy.linalg.norm(g):.3e}"
    )
    return {
        **case.spec,
        "aux_basis": AUX_BASIS,
        "scf": "rhf" if case.mol.spin == 0 else "rohf",
        "scf_energy": float(mf.e_tot),
        "nelec": list(case.nelec),
        "ncore": case.ncore,
        "nao": case.mol.nao,
        "nmo": mo.shape[1],
        "c": array(mo[rows, :] / case.norms[:, None]),
        "e_core": e_core,
        "h": array(h1),
        "eri": array(eri),
        "rasci": {"roots": roots},
        "start": {
            "rdm1": array(rdm1),
            "rdm2": array(rdm2),
            "energy": weighted,
            "pairs": pairs,
            "gradient_norm": float(numpy.linalg.norm(g)),
            "g_hessian_g": float(g @ hg),
            "hessian_g_norm": float(numpy.linalg.norm(hg)),
        },
        "checks": {
            "own_rasci": own,
            "g_two_ways": float(two_ways),
            "differences": float(differences),
        },
    }


def main() -> None:
    molecule = molecule_module()
    document = {
        "description": (
            "DF RASCI over tools/emit/rasci_reference.py's masked "
            "fci.direct_spin1 at the DF SCF's orbitals, and the RASSCF start "
            "point there over docs/rasscf.md's pairs, every two-electron "
            "quantity over the case's aux set; no minimum (#3541 adds one per "
            "case). The keys as tools/emit/rasscf_reference.py's docstring "
            "describes. Hartree"
        ),
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": numpy.__version__,
            "command": COMMAND,
        },
        "bars": {
            "own_rasci": ROOTS,
            "g_two_ways": TWO_WAYS,
            "differences": DIFFERENCE,
            "step": STEP,
        },
        "cases": [reference(spec, molecule) for spec in CASES],
    }
    OUT.write_text(json.dumps(document, separators=(",", ":")) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
