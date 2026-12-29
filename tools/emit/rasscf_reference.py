#!/usr/bin/env python3
"""The DF RASCI references, the RASSCF start point and the guarded RASSCF
minima: `mcscf/gpu/tests/data/rasscf_df.json` (docs/rasscf.md, "The references"
and "The bars").

PySCF has no RAS, so the restriction is `tools/emit/rasci_reference.py`'s
masked `fci.direct_spin1` (`RasFCI`), handed to PySCF's `mcscf` as its
`fcisolver`; its guard, no root whose residual ||(P H~ P - E) c|| is above
1e-10, is carried. Each case is a molecule of `examples/`, or one given
inline as an XYZ file's rows (`atoms`, Angstrom), in this tree's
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

**The minima** (#3541), on the cases marked for one (`CASES`' comment
says why ammonia and why not water):

- **The route**: DF `mcscf.CASSCF` over `RasFCI` and the RAS pairs from
  the SCF's orbitals (`mc1step`, at most ROUTE_CYCLES macro iterations),
  then Newton steps x = -H~^-1 g on the CI-relaxed Hessian H~ while its
  least eigenvalue is above the guard's bar, to ||g|| under 1e-10: no step
  over a soft or negative mode. g is the Fock-built gradient with the CI
  re-solved densely at C exp(kappa(x)); H~ its central difference at
  h = 1e-4, one column per pair, through dexp as above.
- **The guard** refuses to write, naming the case and each failing
  quantity (`Refused`): ||g|| over every pair above 1e-8; the symmetrized
  H~'s least eigenvalue at or below 1e-3 Eh; H~'s largest |H_pq - H_qp|
  above 1e-5 (docs/rasscf.md, "The bars", derives both); RASSCF - CASSCF
  at or below 1e-5 hartree, PySCF's DF-CASSCF over the same active
  orbitals from the same start (the limits do not bind); the CI's next
  root within 1e-2 hartree.
- **The uniqueness check** (#4557) refuses, naming the case and the
  spread, a minimum a converged perturbed start does not reach: the route
  from the SCF's orbitals rotated by t along a seeded unit direction over
  every pair (PERTURBED_STARTS: seeds 1 and 2 at t = 0.05, 3 and 4 at
  0.1); a start converges when its end passes the guard above. Every
  converged end must lie within 1e-7 hartree of the minimum, two decades
  over the 1e-9 the route converges its energy to and three under the
  2.9e-4 that set #3541's `nh3_631g_ras121`'s minima apart, and at least
  three of the four starts must converge. An unconverged end is no
  competing minimum: it is printed and counted out, never counted as
  agreement.
- **The own check**: the same route with limits no determinant violates
  and the CASSCF's pairs alone returns that DF-CASSCF energy at 1e-9.
- `--check-guard` runs the planted cases instead of generating: #3469's
  water [2, 2, 2] state-specific case at PySCF's DF-CASSCF natural
  orbitals, a saddle, which the guard must refuse naming the least
  eigenvalue; and #3541's `nh3_631g_ras121` and `nh3_631g_ras121_sa2`
  over AMMONIA, which the uniqueness check must refuse naming the
  spread.

A minimum case's `minimum` block holds `c` (its orbitals, as `c`),
`e_core`, `h` and `eri` there, `roots` (as `rasci`'s), the weighted
`rdm1`, `rdm2` and `energy`, the `pairs`, `gradient_norm`, `g_hessian_g`
and `hessian_g_norm` at fixed CI (as `start`'s), the guard's
`relaxed_least_eigenvalue` and `relaxed_asymmetry`, `casscf_energy`,
`ci_gap` and its `checks` (among them `unique`: the uniqueness check's
`spread` among the converged starts and their count, `converged`).
#3469's water [2, 2, 2] cases carry none.
Arrays are `{"shape", "values"}`, row-major. Hartree; MO indices
absolute.

    OMP_NUM_THREADS=12 uv run --frozen --group tools python \\
        tools/emit/rasscf_reference.py

from the repo root writes mcscf/gpu/tests/data/rasscf_df.json. Re-run it to
regenerate; the file is never hand-edited. A rerun agrees to threaded
rounding, not byte for byte.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import itertools
import json
import pathlib
import tempfile
import time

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
# The two-ways check is relative to max(||g||, this): at a minimum, where
# ||g|| is near zero, it is absolute, 1e-12, over the sums' rounding
# (eps |F| n_terms, a few 1e-14: 1.7e-12 relative at ||g|| 2e-2 at a
# start). Every start's ||g|| is above it, so their bar is unchanged.
TWO_WAYS_FLOOR = 1e-2

# The minimum's guard (docs/rasscf.md, "The bars"). ||g|| over every pair,
# the bar 1e-8 per-root energies need.
MINIMUM_GRAD = 1e-8
# The symmetrized relaxed Hessian's least eigenvalue must be above this
# (Eh). An element's error is the truncation h^2 |d^3 E| / 6 <~ 2e-8 plus
# the rounding eps_g / h <~ 1e-6 (eps_g <~ 1e-10, the CI dense and its gap
# above CI_GAP), so <~ 1e-6; Weyl bounds the eigenvalue's error by
# ||E||_F <= n_pairs 1e-6 <~ 1e-4 at ANALYSED_PAIRS; the bar is a decade
# over it.
LEAST_EIGENVALUE = 1e-3
ANALYSED_PAIRS = 100
# The unsymmetrized matrix's largest |H_pq - H_qp|: ten times the
# per-element bound, past which the analysis does not hold.
ASYMMETRY = 1e-5
# The CI's gap above the weighted roots, which the rounding bound assumes.
CI_GAP = 1e-2
# The limits bind: RASSCF - CASSCF over the same active orbitals.
BINDS = 1e-5
# The own check: unrestricted and no active-active pair, PySCF's own
# DF-CASSCF energy (two convergences at conv_tol 1e-10).
OWN_CASSCF = 1e-9
# The route: mc1step's tolerances and cycles, then Newton on the relaxed
# Hessian to POLISH_GRAD, a decade under the guard's, in POLISH_STEPS.
ROUTE_CONV_TOL = 1e-10
ROUTE_CONV_TOL_GRAD = 1e-6
ROUTE_CYCLES = 200
POLISH_GRAD = 1e-10
POLISH_STEPS = 4
# The uniqueness check: the route from the SCF's orbitals rotated by t
# along a seeded unit direction over every pair, (seed, t) each, must
# reach the minimum within UNIQUE hartree: two decades over the 1e-9 the
# route converges its energy to, three under the 2.9e-4 spread that
# refused #3541's state-specific ammonia (#4557).
# A start converges when its end passes the guard; an unconverged end is
# no competing minimum, so it is counted out, and at least
# UNIQUE_CONVERGED of the starts must converge.
PERTURBED_STARTS = [(1, 0.05), (2, 0.05), (3, 0.1), (4, 0.1)]
UNIQUE = 1e-7
UNIQUE_CONVERGED = 3

# Ammonia distorted to no symmetry (C1), Angstrom, one N-H bond stretched
# to 1.22: #3541's molecule, the doublet's minimum and --check-guard's
# planted singlets. Water's C2v start sits on a symmetric saddle of every
# tighter split screened, so which broken-symmetry minimum a loop reaches
# from it is set by rounding; a near-C3v ammonia still offers three nearly
# equivalent bonds to the RAS3 electron. One bond set apart still left the
# singlets minima a route picks between, converged perturbed starts
# reaching others 2.9e-4 and 3.3e-3 hartree away (#4557).
AMMONIA = [
    ["N", 0.0, 0.0, 0.12],
    ["H", 0.0, 1.15, -0.30],
    ["H", 0.85, -0.47, -0.27],
    ["H", -0.80, -0.50, -0.29],
]
# AMMONIA with two N-H bonds stretched, to 1.50 and 1.80 along their own
# directions: the singlets' molecule (#4557). The RAS1 and RAS3 orbitals become
# a stretched bond's pair, and every perturbed start reaches one minimum.
STRETCHED_AMMONIA = [
    ["N", 0.0, 0.0, 0.12],
    ["H", 0.0, 1.409, -0.3946],
    ["H", 1.4618, -0.8083, -0.5507],
    ["H", -0.80, -0.50, -0.29],
]
# The minima's spaces: one hole in RAS1 and one electron in RAS3, a
# CAS(2, 2) or the SOMO in RAS2.
MINIMUM_SPACE = {"basis": "6-31g", "max_holes": 1, "max_electrons": 1, "minimum": True}

# #3469's: water 6-31G, CAS(6,6) over the frontier orbitals, ras [2, 2, 2]
# at two holes and two electrons: one singlet; two singlets at [0.5, 0.5];
# the cation's doublet over DF-ROHF. No minimum (a saddle). The same three
# kinds over ammonia, each with its minimum: the singlet and the two at
# [0.5, 0.5] over STRETCHED_AMMONIA (#4557) and ras [1, 2, 1], four
# electrons in four frontier orbitals; the cation's doublet over AMMONIA
# (#3541) and ras [1, 1, 2], three in four (over [1, 2, 1] three electrons
# leave the relaxed Hessian an exact zero mode, which the guard refuses);
# and #3541's two-root average over AMMONIA, its start alone.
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
    {
        "name": "nh3_str2_631g_ras121",
        "atoms": STRETCHED_AMMONIA,
        "charge": 0,
        "multiplicity": 1,
        "nelecas": 4,
        "weights": [1.0],
        "ncas": 4,
        "ras": [1, 2, 1],
        **MINIMUM_SPACE,
    },
    {
        "name": "nh3_str2_631g_ras121_sa2",
        "atoms": STRETCHED_AMMONIA,
        "charge": 0,
        "multiplicity": 1,
        "nelecas": 4,
        "weights": [0.5, 0.5],
        "ncas": 4,
        "ras": [1, 2, 1],
        **MINIMUM_SPACE,
    },
    {
        # #3541's two-root average over AMMONIA, kept for its RASCI and
        # start point (#4556's response at the SCF's orbitals, a triplet
        # below root 1); its minimum the uniqueness check refuses.
        "name": "nh3_631g_ras121_sa2",
        "atoms": AMMONIA,
        "charge": 0,
        "multiplicity": 1,
        "nelecas": 4,
        "weights": [0.5, 0.5],
        "ncas": 4,
        "ras": [1, 2, 1],
        **MINIMUM_SPACE,
        "minimum": False,
    },
    {
        "name": "nh3_cation_631g_ras112",
        "atoms": AMMONIA,
        "charge": 1,
        "multiplicity": 2,
        "nelecas": 3,
        "weights": [1.0],
        "ncas": 4,
        "ras": [1, 1, 2],
        **MINIMUM_SPACE,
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
    for start, end in itertools.pairwise(bounds):
        mask[end:, start:end] = True
    return mask


def tree_order(mask) -> list[tuple[int, int]]:
    """The pairs (p, q) in the tree's order: q outer, p ascending."""
    return [(int(p), int(q)) for q, p in numpy.argwhere(mask.T)]


class Case:
    """One case: its molecule, its DF SCF and the active space over it."""

    def __init__(self, spec: dict, molecule):
        self.spec = {**SPACE, **spec}
        space = self.spec
        with tempfile.TemporaryDirectory() as scratch:
            if "atoms" in spec:
                # An inline geometry, read as an XYZ file is.
                path = pathlib.Path(scratch) / "molecule.xyz"
                rows = [f"{s} {x!r} {y!r} {z!r}" for s, x, y, z in spec["atoms"]]
                path.write_text(f"{len(rows)}\n{spec['name']}\n" + "\n".join(rows))
            else:
                path = ROOT / "examples" / spec["xyz"]
            mol, aux, norms, _ = molecule.named(path, space["basis"], AUX_BASIS)
            self.atoms = molecule.read_xyz(path)
        mol.charge = spec["charge"]
        mol.spin = spec["multiplicity"] - 1
        mol.build()
        self.mol, self.aux, self.norms = mol, aux, norms
        doc = molecule.bse_document(space["basis"], "basis")
        self.basis = {
            s: molecule.basis_from_bse(doc, s) for s in {s for s, _ in self.atoms}
        }
        two_s = spec["multiplicity"] - 1
        ncas = space["ncas"]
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
        self.mask = pair_mask(mf.mo_coeff.shape[1], self.ncore, space["ras"])
        # The own check's copy unrestricts the solver and drops the
        # active-active pairs (`unrestricted`).
        self.restricted = True

    def unrestricted(self) -> Case:
        """This case with limits no determinant violates and the CASSCF's
        pairs alone, no active-active one."""
        own = copy.copy(self)
        own.restricted = False
        own.mask = pair_mask(self.mask.shape[0], self.ncore, [self.ncas, 0, 0])
        return own

    def solver(self, restricted: bool | None = None) -> RasFCI:
        ras = self.spec["ras"]
        if restricted is None:
            restricted = self.restricted
        if restricted:
            limits = self.spec["max_holes"], self.spec["max_electrons"]
        else:
            # The limits no determinant violates.
            limits = 2 * ras[0], 2 * ras[2]
        solver = RasFCI(ras, *limits)
        solver.nroots = len(self.weights)
        return solver

    def casci(self, fcisolver, mo=None):
        mc = mcscf.CASCI(self.mf, self.ncas, self.nelec).density_fit(
            auxbasis=self.aux._basis
        )
        mc.fcisolver = fcisolver
        mc.verbose = 0
        mc.kernel(self.mf.mo_coeff if mo is None else mo)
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
    ncore, (n1, n2, n3) = case.ncore, case.spec["ras"]
    nocc = ncore + case.ncas
    active = [int(index[p, q]) for p, q in pairs if ncore <= q < nocc and p < nocc]
    assert len(active) == n1 * n2 + n1 * n3 + n2 * n3
    others = [k for k in range(size) if k not in active][:: size // OTHER_COLUMNS]
    worst = 0.0
    for j in active + others[:OTHER_COLUMNS]:
        x = numpy.zeros(size)
        x[j] = STEP
        column = (derivative(x) - derivative(-x)) / (2 * STEP)
        worst = max(worst, numpy.abs(column - hessian[:, j]).max())
    assert worst < DIFFERENCE, f"{name}: H off its difference by {worst}"
    return worst


def roots_at(case: Case, mo, nroots: int | None = None):
    """The masked solver's lowest roots at the orbitals `mo`, re-solved
    densely: energies and vectors."""
    solver = case.solver()
    if nroots is not None:
        solver.nroots = nroots
    energies, casci = case.casci(solver, mo)
    vectors = casci.ci if solver.nroots > 1 else [casci.ci]
    return energies, vectors


def relaxed_rdms(case: Case, mo):
    """The weighted energy and spin-summed RDMs of the roots re-solved at
    `mo`."""
    energies, vectors = roots_at(case, mo)
    rdm1 = numpy.zeros((case.ncas,) * 2)
    rdm2 = numpy.zeros((case.ncas,) * 4)
    for w, c in zip(case.weights, vectors, strict=True):
        d1, d2 = direct_spin1.make_rdm12(c, case.ncas, case.nelec)
        rdm1 += w * d1
        rdm2 += w * d2
    return float(numpy.dot(case.weights, energies)), rdm1, rdm2


def relaxed_gradient(case: Case, mc, mo, x=None):
    """dE/dx of the CI-relaxed weighted energy E(C exp(kappa(x))) at x (zero
    when omitted): the Fock-built g at the rotated orbitals, the CI
    re-solved there, through dexp, pack(G + [kappa, G] / 2) to the order a
    central difference keeps."""
    if x is None:
        x = numpy.zeros(int(case.mask.sum()))
    at = rotated(mc, mo, x)
    _, rdm1, rdm2 = relaxed_rdms(case, at)
    full = fock_gradient_matrix(case, mc, at, rdm1, rdm2)
    kappa = mc.unpack_uniq_var(x)
    return mc.pack_uniq_var(full + 0.5 * (kappa @ full - full @ kappa))


def relaxed_hessian(case: Case, mc, mo):
    """The CI-relaxed Hessian, unsymmetrized: column j the central
    difference of the relaxed gradient along unit x_j at h = STEP."""
    size = int(case.mask.sum())
    columns = []
    for j in range(size):
        x = numpy.zeros(size)
        x[j] = STEP
        plus = relaxed_gradient(case, mc, mo, x)
        minus = relaxed_gradient(case, mc, mo, -x)
        columns.append((plus - minus) / (2 * STEP))
    return numpy.column_stack(columns)


class Refused(AssertionError):
    """The guard's refusal to write a minimum, naming the case and every
    failing quantity."""


def guard(name: str, g, relaxed) -> dict:
    """‖g‖, the least eigenvalue of the symmetrized relaxed Hessian and its
    largest asymmetry against their bars; a Refused naming each that fails."""
    size = g.size
    least_bar = LEAST_EIGENVALUE
    if size > ANALYSED_PAIRS:
        # Weyl's bound n_pairs * 1e-6 grows with the pairs; the bar keeps
        # its decade over it.
        least_bar = LEAST_EIGENVALUE * size / ANALYSED_PAIRS
        print(f"{name}: {size} pairs, the least-eigenvalue bar scaled to {least_bar}")
    norm = float(numpy.linalg.norm(g))
    asymmetry = float(numpy.abs(relaxed - relaxed.T).max())
    least = float(numpy.linalg.eigvalsh(0.5 * (relaxed + relaxed.T))[0])
    failures = []
    if norm > MINIMUM_GRAD:
        failures.append(f"||g|| {norm:.3e} above {MINIMUM_GRAD:.0e}")
    if least <= least_bar:
        failures.append(
            f"the relaxed Hessian's least eigenvalue {least:.3e} Eh at or below "
            f"{least_bar:.0e}"
        )
    if asymmetry > ASYMMETRY:
        failures.append(
            f"the relaxed Hessian's asymmetry {asymmetry:.3e} above {ASYMMETRY:.0e}"
        )
    if failures:
        raise Refused(f"{name}: no minimum written: " + "; ".join(failures))
    return {"gradient_norm": norm, "least_eigenvalue": least, "asymmetry": asymmetry}


def route(case: Case, start=None):
    """PySCF's DF `mc1step` over the case's pairs and solver from the SCF's
    orbitals (or `start`), then Newton steps on the relaxed Hessian while
    it is positive definite: no step over a soft or negative mode, which
    the guard then refuses. The orbitals, and g and the relaxed Hessian
    there."""
    drive = case.casscf()
    if len(case.weights) > 1:
        drive = drive.state_average_(case.weights)
    drive.conv_tol = ROUTE_CONV_TOL
    drive.conv_tol_grad = ROUTE_CONV_TOL_GRAD
    drive.max_cycle_macro = ROUTE_CYCLES
    drive.kernel(case.mf.mo_coeff if start is None else start)
    mo = drive.mo_coeff
    mc = case.casscf()
    for step in range(POLISH_STEPS + 1):
        g = relaxed_gradient(case, mc, mo)
        relaxed = relaxed_hessian(case, mc, mo)
        symmetric = 0.5 * (relaxed + relaxed.T)
        if numpy.linalg.norm(g) < POLISH_GRAD or step == POLISH_STEPS:
            break
        if numpy.linalg.eigvalsh(symmetric)[0] <= LEAST_EIGENVALUE:
            break
        mo = rotated(mc, mo, -numpy.linalg.solve(symmetric, g))
    return mo, g, relaxed, step


def perturbed_start(case: Case, seed: int, t: float):
    """The SCF's orbitals rotated by t along the seeded unit direction over
    every pair."""
    mc = case.casscf()
    u = numpy.random.default_rng(seed).uniform(-1.0, 1.0, int(case.mask.sum()))
    return rotated(mc, case.mf.mo_coeff, t * u / numpy.linalg.norm(u))


def uniqueness(case: Case, energy: float) -> dict:
    """The route from each of PERTURBED_STARTS. A start converges when its
    end passes the guard (`guard`: ||g||, the least eigenvalue, the
    asymmetry); every one that does must reach `energy` within UNIQUE
    hartree, and at least UNIQUE_CONVERGED must. An unconverged end is no
    competing minimum: it is printed and counted out, never counted as
    agreement. A Refused naming the case and the spread among the
    converged ends, or their count, otherwise."""
    name = case.spec["name"]
    energies = [energy]
    for seed, t in PERTURBED_STARTS:
        mo, g, relaxed, _ = route(case, perturbed_start(case, seed, t))
        reached, _, _ = relaxed_rdms(case, mo)
        try:
            guard(f"{name} seed {seed}", g, relaxed)
            converged = True
        except Refused as refused:
            converged = False
            print(f"{name}: seed {seed} t {t}: unconverged: {refused}", flush=True)
        verdict = "converged" if converged else "counted out"
        print(
            f"{name}: seed {seed} t {t}: E {reached:.10f}, ||g|| "
            f"{numpy.linalg.norm(g):.1e}, {verdict}",
            flush=True,
        )
        if converged:
            energies.append(reached)
    count = len(energies) - 1
    spread = float(max(energies) - min(energies))
    failures = []
    if spread > UNIQUE:
        failures.append(
            f"the converged perturbed starts' spread {spread:.3e} above "
            f"{UNIQUE:.0e} (energies " + ", ".join(f"{e:.9f}" for e in energies) + ")"
        )
    if count < UNIQUE_CONVERGED:
        failures.append(
            f"{count} of {len(PERTURBED_STARTS)} perturbed starts converged, "
            f"under {UNIQUE_CONVERGED}"
        )
    if failures:
        raise Refused(f"{name}: no minimum written: " + "; ".join(failures))
    return {"spread": spread, "converged": count}


def casscf_energy(case: Case) -> float:
    """PySCF's own DF-CASSCF over the case's active orbitals from the SCF's,
    `fci.direct_spin1` at the sector's spin, the case's weights."""
    mc = mcscf.CASSCF(case.mf, case.ncas, case.nelec).density_fit(
        auxbasis=case.aux._basis
    )
    solver = fci.direct_spin1.FCI()
    solver.conv_tol = 1e-14
    two_s = case.nelec[0] - case.nelec[1]
    mc.fcisolver = fci.addons.fix_spin_(solver, ss=two_s * (two_s + 2) / 4)
    if len(case.weights) > 1:
        mc = mc.state_average_(case.weights)
    mc.conv_tol = ROUTE_CONV_TOL
    mc.verbose = 0
    mc.kernel(case.mf.mo_coeff)
    assert mc.converged, f"{case.spec['name']}: PySCF's DF-CASSCF did not converge"
    return float(mc.e_tot)


def orbital_point(case: Case, mo, rdm1, rdm2) -> tuple[dict, dict]:
    """g from the generalized Fock against `gen_g_hop`'s, H at fixed CI
    dense, both against central differences, at the orbitals `mo` and the
    weighted RDMs: the pairs block and the checks."""
    name = case.spec["name"]
    mc = case.casscf()
    half_g, _, h_op, _ = mc1step.gen_g_hop(mc, mo, 1, rdm1, rdm2, mc.ao2mo(mo))
    g = mc.pack_uniq_var(fock_gradient_matrix(case, mc, mo, rdm1, rdm2))
    two_ways = numpy.linalg.norm(g - 2 * half_g) / max(
        numpy.linalg.norm(g), TWO_WAYS_FLOOR
    )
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
    block = {
        "pairs": pairs,
        "gradient_norm": float(numpy.linalg.norm(g)),
        "g_hessian_g": float(g @ hg),
        "hessian_g_norm": float(numpy.linalg.norm(hg)),
    }
    return block, {"g_two_ways": float(two_ways), "differences": float(differences)}


def weighted_roots(case: Case, mo, energies, vectors, e_core, h1, eri):
    """Each root's block and the weighted RDMs and energy; each energy
    E_core + h.gamma + 1/2 (tu|vw).Gamma at RDM_ENERGY."""
    name = case.spec["name"]
    space = case.solver().space(case.ncas, case.nelec)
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
    return roots, rdm1, rdm2, float(numpy.dot(case.weights, energies))


def minimum(case: Case, rows) -> dict:
    """The RASSCF minimum by `route`, its guard, the own check, the limits'
    bind and the CI's gap, and its block."""
    name = case.spec["name"]
    began = time.monotonic()
    mo, relaxed_g, relaxed, steps = route(case)
    quantities = guard(name, relaxed_g, relaxed)
    seconds = time.monotonic() - began
    unique = uniqueness(case, relaxed_rdms(case, mo)[0])

    casscf = casscf_energy(case)
    own = case.unrestricted()
    own_mo, _, _, _ = route(own)
    own_energy, _, _ = relaxed_rdms(own, own_mo)
    own_off = abs(own_energy - casscf)
    assert own_off < OWN_CASSCF, f"{name}: own DF-CASSCF check off by {own_off}"

    energies, vectors = roots_at(case, mo)
    mc = case.casscf()
    e_core, h1, eri = active_integrals(case, mc, mo)
    roots, rdm1, rdm2, weighted = weighted_roots(
        case, mo, energies, vectors, e_core, h1, eri
    )
    binds = weighted - casscf
    if binds <= BINDS:
        raise Refused(
            f"{name}: no minimum written: RASSCF - CASSCF {binds:.3e} at or "
            f"below {BINDS:.0e}, the limits do not bind"
        )
    above, _ = roots_at(case, mo, len(case.weights) + 1)
    ci_gap = above[-1] - above[-2]
    if ci_gap <= CI_GAP:
        raise Refused(f"{name}: no minimum written: the CI's gap {ci_gap:.3e}")
    point, checks = orbital_point(case, mo, rdm1, rdm2)
    assert numpy.abs(point["gradient_norm"] - quantities["gradient_norm"]) < (
        MINIMUM_GRAD
    ), f"{name}: g at fixed CI is not the relaxed g"
    print(
        f"{name}: minimum E {weighted:.10f} after {steps} Newton step(s), "
        f"||g|| {quantities['gradient_norm']:.3e}, relaxed Hessian least "
        f"eigenvalue {quantities['least_eigenvalue']:.4e} Eh, asymmetry "
        f"{quantities['asymmetry']:.2e}, RASSCF - CASSCF {binds:.4e} "
        f"(CASSCF {casscf:.10f}), CI gap {ci_gap:.3e}, own DF-CASSCF check "
        f"{own_off:.1e}, {unique['converged']} perturbed starts converged, "
        f"their spread {unique['spread']:.1e}, "
        f"{relaxed_g.size} pairs, {seconds:.0f} s",
        flush=True,
    )
    return {
        "c": array(mo[rows, :] / case.norms[:, None]),
        "e_core": e_core,
        "h": array(h1),
        "eri": array(eri),
        "roots": roots,
        "rdm1": array(rdm1),
        "rdm2": array(rdm2),
        "energy": weighted,
        **point,
        "relaxed_least_eigenvalue": quantities["least_eigenvalue"],
        "relaxed_asymmetry": quantities["asymmetry"],
        "casscf_energy": casscf,
        "ci_gap": float(ci_gap),
        "checks": {
            **checks,
            "own_casscf": float(own_off),
            "unique": unique,
        },
    }


def reference(spec: dict, molecule) -> dict:
    case = Case(spec, molecule)
    name = spec["name"]
    mf, mo = case.mf, case.mf.mo_coeff
    rows = tree_rows(case.mol, case.atoms, case.basis)
    own = own_check(case)

    energies, casci = case.casci(case.solver())
    vectors = casci.ci if len(case.weights) > 1 else [casci.ci]
    e_core, h1, eri = active_integrals(case, casci, mo)
    roots, rdm1, rdm2, weighted = weighted_roots(
        case, mo, energies, vectors, e_core, h1, eri
    )
    start, checks = orbital_point(case, mo, rdm1, rdm2)
    print(
        f"{name}: SCF {mf.e_tot:.10f}, RASCI {energies}, own check {own:.1e}, "
        f"g two ways {checks['g_two_ways']:.1e}, differences "
        f"{checks['differences']:.1e}, ||g|| {start['gradient_norm']:.3e}",
        flush=True,
    )
    out = {
        **{k: v for k, v in case.spec.items() if k != "minimum"},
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
            **start,
        },
        "checks": {"own_rasci": own, **checks},
    }
    if spec.get("minimum"):
        out["minimum"] = minimum(case, rows)
    return out


def check_guard(molecule) -> None:
    """The planted cases: #3469's water [2, 2, 2] state-specific case at
    PySCF's DF-CASSCF natural orbitals (descending occupation, so RAS1,
    RAS2 and RAS3 in turn), a saddle of the relaxed energy, which the guard
    must refuse naming the least eigenvalue; and #3541's singlets
    `nh3_631g_ras121` and `nh3_631g_ras121_sa2` over AMMONIA,
    minima the route reaches that converged perturbed starts do not, which
    the uniqueness check must refuse naming the spread."""
    check_saddle(molecule)
    for name in ["nh3_631g_ras121", "nh3_631g_ras121_sa2"]:
        check_route_dependent(molecule, name)


def check_route_dependent(molecule, name: str) -> None:
    """#3541's singlet `name` (this tree's `nh3_str2_` case of the same
    weights over AMMONIA) through the route, the guard and the
    uniqueness check, which must refuse it naming the spread."""
    spec = next(s for s in CASES if s["name"] == name.replace("nh3_", "nh3_str2_"))
    case = Case({**spec, "name": name, "atoms": AMMONIA}, molecule)
    began = time.monotonic()
    mo, g, relaxed, _ = route(case)
    guard(name, g, relaxed)
    try:
        uniqueness(case, relaxed_rdms(case, mo)[0])
    except Refused as refused:
        print(f"refused: {refused} ({time.monotonic() - began:.0f} s)", flush=True)
        assert "spread" in str(refused), "refused, but not for the spread"
        return
    raise AssertionError(f"the uniqueness check wrote {name}, route-dependent")


def check_saddle(molecule) -> None:
    """The water saddle, which the guard must refuse naming the least
    eigenvalue."""
    case = Case(CASES[0], molecule)
    cas = mcscf.CASSCF(case.mf, case.ncas, case.nelec).density_fit(
        auxbasis=case.aux._basis
    )
    cas.fcisolver.conv_tol = 1e-14
    cas.conv_tol = ROUTE_CONV_TOL
    cas.natorb = True
    cas.verbose = 0
    cas.kernel(case.mf.mo_coeff)
    assert cas.converged
    mo = cas.mo_coeff
    mc = case.casscf()
    began = time.monotonic()
    g = relaxed_gradient(case, mc, mo)
    relaxed = relaxed_hessian(case, mc, mo)
    energy, _, _ = relaxed_rdms(case, mo)
    print(
        f"{case.spec['name']} at the DF-CASSCF natural orbitals: E {energy:.6f}, "
        f"one relaxed Hessian over {g.size} pairs in "
        f"{time.monotonic() - began:.0f} s"
    )
    try:
        guard(case.spec["name"], g, relaxed)
    except Refused as refused:
        print(f"refused: {refused}")
        assert "least eigenvalue" in str(refused), "refused, but not for the mode"
        return
    raise AssertionError("the guard wrote the saddle as a minimum")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--check-guard",
        action="store_true",
        help="run the planted cases through the guard instead of generating",
    )
    args = parser.parse_args()
    molecule = molecule_module()
    if args.check_guard:
        check_guard(molecule)
        return
    began = time.monotonic()
    document = {
        "description": (
            "DF RASCI over tools/emit/rasci_reference.py's masked "
            "fci.direct_spin1 at the DF SCF's orbitals, the RASSCF start "
            "point there over docs/rasscf.md's pairs, and on the cases "
            "chosen for one the guarded RASSCF minimum, every two-electron "
            "quantity over the case's aux set. The keys as "
            "tools/emit/rasscf_reference.py's docstring describes. Hartree"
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
            "minimum_gradient": MINIMUM_GRAD,
            "least_eigenvalue": LEAST_EIGENVALUE,
            "asymmetry": ASYMMETRY,
            "own_casscf": OWN_CASSCF,
            "binds": BINDS,
            "unique": UNIQUE,
            "unique_converged": UNIQUE_CONVERGED,
        },
        "cases": [reference(spec, molecule) for spec in CASES],
    }
    OUT.write_text(json.dumps(document, separators=(",", ":")) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)} in {time.monotonic() - began:.0f} s")


if __name__ == "__main__":
    main()
