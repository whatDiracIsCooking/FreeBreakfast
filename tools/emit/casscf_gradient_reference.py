#!/usr/bin/env python3
"""Write mcscf/gpu/tests/data/casscf_gradient.json: PySCF's DF-CASSCF
nuclear gradients, the references the fixed-weight gradient and Z-vector
tests read (docs/casscf_gradient.md, "The bars").

Carried from `cpp-final:tools/emit/casscf_gradient_reference.py`, its
cases, checks and keys unchanged, with the helpers it imported from the
retired `casscf_reference.py` and `casci_reference.py` written here.

For each case the density-fitted CASSCF (converged by mc1step at conv_tol
1e-12, gated against mc2step, polished by Newton steps to |g| < 1e-10) is
differentiated by PySCF: `df.grad.casscf` for a single state,
`df.grad.sacasscf` for a state average, at **every** root. Every gradient
is n_atom x 3, G[A][k] = dE/dR_Ak in hartree/bohr, atoms in the order
written.

**One fitting set throughout.** PySCF's DF gradients build their
generalized Fock with `mc._scf.get_jk`, so the CASSCF is built over
`scf.RHF(mol).density_fit(auxbasis=...)` (carrying the exact RHF's
orbitals, which are only the start) and shares its `with_df`: every
two-electron quantity, energy and derivative alike, is over this tree's
data/aux_basis file. Both sets are read from the tree's own BSE JSON
(`scf_reference.pyscf_basis`), the documents the binary compiles in.
Where `casscf_df.json` (beside the output) carries the same case, the
energies are checked against it.

**The orbitals the multipliers are written in.** After the polish, the
core and virtual orbitals are the eigenvectors of the state-averaged Fock
in their space and the active ones the state-averaged natural orbitals,
each sorted (`mc.canonicalize(..., sort=True, cas_natorb=True)`), the CI
re-solved densely over them. Every sign is PySCF's; no AO-basis array is
written, so the contraction-norm convention (the tree's function is
PySCF's times its contraction's norm, `steps/tests/data/molecule.py`)
touches nothing here: the energies, gradients, CI vectors and MO-basis
multipliers are the same in both normalizations.

**The split.** Each gradient is written whole and in five parts,
kinetic, potential (nuclear attraction), overlap (-W at S'), two-electron
(J, K, the active 2-RDM term and the auxiliary-basis response) and
nuclear repulsion: PySCF's own gradient code run once per part with every
other family of derivative integrals zeroed. A state-averaged root's are
over its whole Lagrangian, which is also written split as `responses`.

**State-averaged multipliers.** For root I PySCF solves A z = -b (b root
I's `gen_g_hop` gradient, orbital then CI; A the state-averaged Hessian
projected off the state-averaged space) at conv_rtol 1e-12. Written: z_o
over `pairs` (PySCF's `uniq_var_indices` row-major, p > q, kappa_pq = z_pq)
and z_c, one alpha x beta matrix per root of the average, in PySCF's
`cistring` order, with |A z + b|. PySCF refuses unequal weights in SA
gradients, so the SA case is equally weighted; the unequal-weight
fixture is `casscf_stretched_reference.py`'s.

    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        tools/emit/casscf_gradient_reference.py

Re-run it to regenerate; the file is never hand-edited. About three
minutes; a rerun agrees to threaded rounding, not byte for byte.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import pathlib
import sys

import numpy
import pyscf
from pyscf import ao2mo, df, fci, gto, lib, mcscf, scf
from pyscf.df.grad import casscf as dfcasscf_grad
from pyscf.df.grad import rhf as dfrhf_grad
from pyscf.df.grad import sacasscf as dfsacasscf_grad
from pyscf.mcscf import mc1step

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from scf_reference import WATER, pyscf_basis  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
OUT = DATA / "casscf_gradient.json"
OUT_DF = DATA / "casscf_df.json"

COMMAND = (
    "OMP_NUM_THREADS=8 uv run --frozen --group tools python "
    "tools/emit/casscf_gradient_reference.py"
)

BASES = {"cc-pvdz": "cc-pVDZ.json", "6-31g": "6-31g.json"}
AUX = ("cc-pVDZ-JKFIT", "../aux_basis/cc-pVDZ-JKFIT.json")

# df_reference.py's skew water (not imported: it pins BLAS to one thread).
# Bohr.
WATER_SKEW = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (1.43, 0.21, -1.07)),
    ("H", (-1.38, 0.35, -1.12)),
]
# Formaldehyde in the yz plane, C=O along z. Bohr.
FORMALDEHYDE = [
    ("C", (0.0, 0.0, 0.0)),
    ("O", (0.0, 0.0, 2.273)),
    ("H", (0.0, 1.770, -1.095)),
    ("H", (0.0, -1.770, -1.095)),
]

# Methylene off its symmetry, casscf_df.json's ch2_ccpvdz_rohf. Bohr.
METHYLENE = [
    ("C", (0.13, -0.21, 0.17)),
    ("H", (-1.4343, 1.0313, 0.5717)),
    ("H", (0.9901, -0.8926, -1.5457)),
]

# casscf_df.json's cases of the same molecule, start, active space and set
# ("from" names it), plus water off its symmetry, so no component vanishes.
# A case with "spin" (2S) starts from the ROHF, its active space the
# frontier above the core over it, as the steps' `[casscf]` picks it.
CASES = [
    {
        "name": "h2o_ccpvdz",
        "from": "h2o_ccpvdz",
        "atoms": WATER,
        "basis": "cc-pvdz",
        "cas": (4, 4),
        "active": [2, 3, 5, 6],
    },
    {
        "name": "h2o_skew_ccpvdz",
        "atoms": WATER_SKEW,
        "basis": "cc-pvdz",
        "cas": (4, 4),
        "active": [2, 3, 5, 6],
    },
    {
        "name": "h2co_ccpvdz_sa2",
        "from": "h2co_ccpvdz_sa2",
        "atoms": FORMALDEHYDE,
        "basis": "cc-pvdz",
        "cas": (4, 3),
        "weights": [0.5, 0.5],
    },
    {
        "name": "ch2_ccpvdz_rohf",
        "from": "ch2_ccpvdz_rohf",
        "atoms": METHYLENE,
        "basis": "cc-pvdz",
        "cas": (6, 6),
        "spin": 2,
        "active": [1, 2, 3, 4, 5, 6],
    },
]

PARTS = ("kinetic", "potential", "overlap", "two_electron", "nuclear_repulsion")

# The CASSCF (cpp-final:tools/emit/casscf_reference.py's): its tolerances,
# the restarts of a stalled optimizer, the polish's |g|, steps and least
# curvature, the spin filter, the root gap and the agreements.
CONV_TOL = 1e-12
CONV_TOL_GRAD = 1e-7
RESTARTS = 2
POLISH_GRAD = 1e-10
POLISH_STEPS = 50
POLISH_CURVATURE = 1e-3
SPIN_S2 = 1e-6
ROOT_GAP = 1e-6
CONVERGED_AGREEMENT = 1e-9
ROOT_AGREEMENT = 1e-6
# The Lagrange solve's tolerances (PySCF's defaults: rtol 1e-7, atol 1e-12).
LAGRANGE_RTOL = 1e-12
LAGRANGE_ATOL = 1e-14
# Two orbital energies, or natural occupations, closer than this make the
# canonical orbitals ill-defined.
CANONICAL_GAP = 1e-5
# The checks: PySCF's total re-run, the parts' sum, translational
# invariance, mc1step's and mc2step's minima.
RERUN_TOL = 1e-12
PARTS_TOL = 1e-10
TRANSLATION_TOL = 1e-8
STABILITY_TOL = 1e-9
# Finite differences of the energy along random unit displacements: the
# five-point stencil's step (bohr), the directions, and the tolerance.
FD_STEP = 5e-3
FD_DIRECTIONS = 2
FD_TOL = 1e-7


def rows(gradient: numpy.ndarray) -> list[list[float]]:
    return [[float(x) for x in row] for row in gradient]


def matrix(m: numpy.ndarray) -> list[list[float]]:
    return [[float(x) for x in row] for row in numpy.atleast_2d(m)]


def molecule(case: dict) -> gto.Mole:
    symbols = {symbol for symbol, _ in case["atoms"]}
    return gto.M(
        atom=[[symbol, coord] for symbol, coord in case["atoms"]],
        unit="Bohr",
        basis=pyscf_basis(BASES[case["basis"]], symbols),
        spin=case.get("spin", 0),
        cart=False,
        verbose=0,
    )


def aux_basis(case: dict, mol: gto.Mole) -> tuple[dict, dict]:
    """The fitting set as PySCF shells, and its provenance."""
    name, file = AUX
    symbols = {symbol for symbol, _ in case["atoms"]}
    path = (ROOT / "data" / "basis" / file).resolve()
    shells = pyscf_basis(file, symbols)
    provenance = {
        "name": name,
        "file": str(path.relative_to(ROOT)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "naux": int(df.addons.make_auxmol(mol, shells).nao),
    }
    return shells, provenance


def casscf(mf, ncas, nelecas, weights, auxbasis=None):
    """PySCF's CASSCF at this tool's tolerances, density-fitted over
    `auxbasis` when one is given."""
    mc = mcscf.CASSCF(mf, ncas, nelecas)
    if auxbasis is not None:
        mc = mc.density_fit(auxbasis=auxbasis)
    mc.conv_tol = CONV_TOL
    mc.conv_tol_grad = CONV_TOL_GRAD
    mc.max_cycle_macro = 50
    # At PySCF's defaults the CI and the augmented-Hessian steps are too
    # loose for conv_tol_grad 1e-7: mc1step stalls with |g| near 3e-7.
    mc.fcisolver.conv_tol = 1e-14
    mc.fcisolver.conv_tol_residual = 1e-9
    mc.ah_start_tol = 1e-10
    mc.ah_conv_tol = 1e-14
    mc.verbose = 0
    if len(weights) > 1:
        two_s = mc.nelecas[0] - mc.nelecas[1]
        mc.fix_spin_(ss=two_s * (two_s + 2) / 4)
        mc = mc.state_average_(weights)
    return mc


def optimize(mc, step, mo: numpy.ndarray) -> None:
    """mc1step or mc2step from mo, restarted where it stalls just above
    conv_tol_grad (a restart resets its step guess and finishes)."""
    step(mo)
    for _ in range(RESTARTS):
        if mc.converged:
            return
        step(mc.mo_coeff, mc.ci)


def dense_hamiltonian(h2e: numpy.ndarray, n: int, nelec) -> numpy.ndarray:
    """The sector's H, one contract_2e per unit vector."""
    na = fci.cistring.num_strings(n, nelec[0])
    nb = fci.cistring.num_strings(n, nelec[1])
    h = numpy.empty((na * nb, na * nb))
    for j, e in enumerate(numpy.eye(na * nb)):
        h[:, j] = fci.direct_spin1.contract_2e(h2e, e, n, nelec).ravel()
    return h


def spin_roots(mc, mo: numpy.ndarray, count: int):
    """The lowest `count` roots of the sector's lowest spin over mo, by a
    dense diagonalisation; their energies, CI vectors and the next one's
    energy (None when there is none)."""
    ncas, nelec = mc.ncas, mc.nelecas
    two_s = nelec[0] - nelec[1]
    h1, e_core = mc.get_h1eff(mo)
    eri = ao2mo.restore(1, mc.get_h2eff(mo), ncas)
    h2e = fci.direct_spin1.absorb_h1e(h1, eri, ncas, nelec, 0.5)
    na = fci.cistring.num_strings(ncas, nelec[0])
    values, vectors = numpy.linalg.eigh(dense_hamiltonian(h2e, ncas, nelec))
    energies, kept = [], []
    for value, vector in zip(values, vectors.T, strict=True):
        vector = vector.reshape(na, -1)
        s2, _ = fci.spin_op.spin_square0(vector, ncas, nelec)
        if abs(s2 - two_s * (two_s + 2) / 4) < SPIN_S2:
            energies.append(float(value + e_core))
            kept.append(vector)
    assert len(energies) >= count, "too few roots of the spin in the sector"
    following = energies[count] if len(energies) > count else None
    return energies[:count], kept[:count], following


def derivatives(mc, mo: numpy.ndarray, weights: list[float]):
    """The roots over mo, their weighted RDMs, and g and H over those
    (gen_g_hop's doubled), refusing a last root degenerate with the next."""
    energies, vectors, following = spin_roots(mc, mo, len(weights))
    if following is not None:
        assert following - energies[-1] > ROOT_GAP, "the last root is degenerate"
    ncas, nelec = mc.ncas, mc.nelecas
    dm1 = numpy.zeros((ncas, ncas))
    dm2 = numpy.zeros((ncas,) * 4)
    for vector, weight in zip(vectors, weights, strict=True):
        d1, d2 = fci.direct_spin1.make_rdm12(vector, ncas, nelec)
        dm1 += weight * d1
        dm2 += weight * d2
    mc.mo_coeff = mo
    half_g, _, h_op, _ = mc1step.gen_g_hop(mc, mo, 1, dm1, dm2, mc.ao2mo(mo))
    g = 2 * half_g
    hessian = 2 * numpy.column_stack([h_op(e) for e in numpy.eye(g.size)])
    return energies, dm1, dm2, g, hessian


def check_aux(name: str, mc, mol: gto.Mole, auxbasis: dict) -> None:
    """Refuse a fit over any set but exactly `auxbasis`'s shells."""
    expected = df.addons.make_auxmol(mol, auxbasis)
    used = mc.with_df.auxmol
    assert used is not None, f"{name}: the CASSCF was not density-fitted"
    assert used.nao == expected.nao, f"{name}: aux size {used.nao}"
    assert numpy.array_equal(used._bas, expected._bas), f"{name}: aux shells"
    assert numpy.array_equal(used._env, expected._env), f"{name}: aux exponents"


def fitted_scf(mol: gto.Mole, auxbasis: dict, mo: numpy.ndarray):
    """An unrun DF-RHF over `auxbasis`, carrying `mo` and its occupations
    (an open shell's singly occupied too): the CASSCF's _scf, so PySCF's
    gradient builds its J and K over the same fit as the energy. The RHF
    class even for an open shell, whose ROHF would take PySCF's gradient
    through its ROHF classes, which `only` does not mask: the CASSCF's
    gradient reads no more of its _scf than the fit, h and S."""
    mf = scf.hf.RHF(mol).density_fit(auxbasis=auxbasis)
    mf.mo_coeff = mo
    mf.mo_occ = numpy.zeros(mo.shape[1])
    doubly = (mol.nelectron - mol.spin) // 2
    mf.mo_occ[:doubly] = 2
    mf.mo_occ[doubly : doubly + mol.spin] = 1
    return mf


def build(case: dict, mol: gto.Mole, auxbasis: dict, mo: numpy.ndarray):
    nelecas, ncas = case["cas"]
    weights = case.get("weights", [1.0])
    mc = casscf(fitted_scf(mol, auxbasis, mo), ncas, nelecas, weights, auxbasis)
    assert mc.with_df is mc._scf.with_df, "the CASSCF and its _scf fit apart"
    return mc


def polish(name: str, mc, mo: numpy.ndarray, weights: list[float]) -> numpy.ndarray:
    """Newton steps over the exact orbital Hessian, the CI re-solved
    densely, to |g| < POLISH_GRAD."""
    for _ in range(POLISH_STEPS):
        _, _, _, g, hessian = derivatives(mc, mo, weights)
        if numpy.linalg.norm(g) < POLISH_GRAD:
            break
        mo = mo @ mc1step.expmat(mc.unpack_uniq_var(-numpy.linalg.solve(hessian, g)))
    else:
        raise AssertionError(f"{name}: the polish did not reach |g| {POLISH_GRAD}")
    curvature = numpy.linalg.eigvalsh(hessian)[0]
    assert curvature > POLISH_CURVATURE, f"{name}: H's least eigenvalue {curvature}"
    return mo


def canonical(name: str, mc, mo: numpy.ndarray, weights: list[float]) -> dict:
    """The polished minimum in canonical orbitals, its CI re-solved densely."""
    _, vectors, _ = spin_roots(mc, mo, len(weights))
    ci = vectors if len(weights) > 1 else vectors[0]
    _, dm1, _, _, _ = derivatives(mc, mo, weights)
    mo, _, mo_energy = mc.canonicalize(
        mo, ci, mc.ao2mo(mo), sort=True, cas_natorb=True, casdm1=dm1, verbose=0
    )
    energies, vectors, _ = spin_roots(mc, mo, len(weights))
    _, dm1, _, g, _ = derivatives(mc, mo, weights)
    assert numpy.linalg.norm(g) < 10 * POLISH_GRAD, f"{name}: |g| {g}"
    ncore, nocc = mc.ncore, mc.ncore + mc.ncas
    occupations = numpy.diag(dm1)
    assert numpy.abs(dm1 - numpy.diag(occupations)).max() < 1e-10, name
    for values in (mo_energy[:ncore], mo_energy[nocc:], occupations):
        if len(values) > 1:
            gap = numpy.abs(numpy.diff(values)).min()
            assert gap > CANONICAL_GAP, f"{name}: a near-degenerate pair, {gap}"
    return {
        "mo": mo,
        "ci": vectors,
        "energies": energies,
        "core_energies": mo_energy[:ncore],
        "virtual_energies": mo_energy[nocc:],
        "natural_occupations": occupations,
    }


def minimum(case: dict, mol: gto.Mole, auxbasis: dict, start: numpy.ndarray):
    """The minimum from mc1step and from mc2step, each polished and
    canonicalized; the two must agree."""
    name = case["name"]
    weights = case.get("weights", [1.0])
    found = []
    for kind in ("mc1step", "mc2step"):
        mc = build(case, mol, auxbasis, start)
        optimize(mc, getattr(mc, "kernel" if kind == "mc1step" else "mc2step"), start)
        assert mc.converged, f"{name}: {kind} did not converge"
        state = canonical(name, mc, polish(name, mc, mc.mo_coeff, weights), weights)
        weighted = float(numpy.dot(weights, state["energies"]))
        assert abs(weighted - mc.e_tot) < CONVERGED_AGREEMENT, f"{name}: {kind}"
        found.append((mc, state))
    (_, a), (_, b) = found
    assert numpy.abs(numpy.subtract(a["energies"], b["energies"])).max() < (
        CONVERGED_AGREEMENT
    ), f"{name}: mc1step and mc2step reach different minima"
    return found


@contextlib.contextmanager
def only(part: str | None):
    """PySCF's DF-CASSCF gradient code with every family of derivative
    integrals but `part`'s zeroed (all of them kept when part is None)."""
    if part is None:
        yield
        return
    hcore_generator = dfrhf_grad.Gradients.hcore_generator

    def hcore(self, mol=None):
        mol = self.mol if mol is None else mol
        full = hcore_generator(self, mol)
        ipkin = mol.intor("int1e_ipkin", comp=3)
        slices = mol.aoslice_by_atom()

        def kinetic(atom):
            _, _, p0, p1 = slices[atom]
            out = numpy.zeros_like(ipkin)
            out[:, p0:p1] = -ipkin[:, p0:p1]
            return out + out.transpose(0, 2, 1)

        if part == "kinetic":
            return kinetic
        if part == "potential":
            return lambda atom: full(atom) - kinetic(atom)
        return lambda atom: numpy.zeros_like(ipkin)

    def zeroed(function, keep: bool):
        def wrapped(*args, **kwargs):
            out = function(*args, **kwargs)
            if keep:
                return out
            if isinstance(out, (tuple, list)):
                for x in out:
                    if isinstance(x, numpy.ndarray):
                        x[...] = 0
                        if getattr(x, "aux", None) is not None:
                            x.aux[...] = 0
                return out
            return numpy.zeros_like(out)

        return wrapped

    two = part == "two_electron"
    with contextlib.ExitStack() as stack:
        enter = stack.enter_context
        enter(lib.temporary_env(dfrhf_grad.Gradients, hcore_generator=hcore))
        for cls in (dfrhf_grad.Gradients, dfcasscf_grad.Gradients):
            ovlp = zeroed(cls.get_ovlp, part == "overlap")
            jk = zeroed(cls.get_jk, two)
            enter(lib.temporary_env(cls, get_ovlp=ovlp, get_jk=jk))
        nuc = zeroed(dfcasscf_grad.Gradients.grad_nuc, part == "nuclear_repulsion")
        enter(lib.temporary_env(dfcasscf_grad.Gradients, grad_nuc=nuc))
        for module in (dfcasscf_grad, dfsacasscf_grad):
            enter(
                lib.temporary_env(
                    module,
                    grad_elec_dferi=zeroed(module.grad_elec_dferi, two),
                    grad_elec_auxresponse_dferi=zeroed(
                        module.grad_elec_auxresponse_dferi, two
                    ),
                )
            )
        yield


def split(name: str, run) -> tuple[numpy.ndarray, dict]:
    """run() under each part's mask, checked to sum to the unmasked total."""
    total = run()
    parts = {}
    for part in PARTS:
        with only(part):
            parts[part] = run()
    residual = numpy.abs(sum(parts.values()) - total).max()
    assert residual < PARTS_TOL, f"{name}: the parts miss the total by {residual}"
    return total, parts


def translation(gradient: numpy.ndarray) -> float:
    return float(numpy.abs(gradient.sum(axis=0)).max())


def state_specific(name: str, mc, state: dict) -> dict:
    mc.mo_coeff, mc.ci = state["mo"], state["ci"][0]
    mc.e_tot = state["energies"][0]
    grad = mc.nuc_grad_method()
    assert isinstance(grad, dfcasscf_grad.Gradients), type(grad)
    assert grad.auxbasis_response
    grad.verbose = 0

    def run():
        return grad.kernel(mo_coeff=state["mo"], ci=state["ci"][0])

    total, parts = split(name, run)
    fresh = mc.nuc_grad_method()
    fresh.verbose = 0
    rerun = numpy.abs(fresh.kernel() - total).max()
    assert rerun < RERUN_TOL, f"{name}: PySCF's own total differs by {rerun}"
    return {
        "roots": [{"root": 0, "total": total, "parts": parts}],
        "checks": {"rerun": float(rerun)},
    }


def state_averaged(name: str, mc, state: dict) -> dict:
    mc.mo_coeff, mc.ci = state["mo"], list(state["ci"])
    mc.fcisolver.e_states = list(state["energies"])
    nmo = state["mo"].shape[1]
    mask = mc.uniq_var_indices(nmo, mc.ncore, mc.ncas, mc.frozen)
    pairs = numpy.argwhere(mask)
    assert all(p > q for p, q in pairs)
    roots, rerun_worst = [], 0.0
    for root in range(len(state["energies"])):
        grad = mc.nuc_grad_method()
        assert isinstance(grad, dfsacasscf_grad.Gradients), type(grad)
        assert grad.auxbasis_response
        grad.verbose = 0
        grad.conv_rtol, grad.conv_atol = LAGRANGE_RTOL, LAGRANGE_ATOL
        solve = grad.solve_lagrange
        solved = []

        def cached(*args, solve=solve, solved=solved, **kwargs):
            if not solved:
                solved.append(solve(*args, **kwargs))
            return solved[0]

        grad.solve_lagrange = cached
        captured = {}
        functions = {
            "Lci_dot_dgci_dx": ("ci", dfsacasscf_grad.Lci_dot_dgci_dx),
            "Lorb_dot_dgorb_dx": ("orbital", dfsacasscf_grad.Lorb_dot_dgorb_dx),
        }

        def capture(key, function, captured=captured):
            def wrapped(*args, **kwargs):
                captured[key] = function(*args, **kwargs)
                return captured[key]

            return wrapped

        ham = grad.get_ham_response

        def hamiltonian(*args, ham=ham, captured=captured, **kwargs):
            captured["hamiltonian"] = ham(*args, **kwargs)
            return captured["hamiltonian"]

        grad.get_ham_response = hamiltonian
        with lib.temporary_env(
            dfsacasscf_grad,
            **{n: capture(k, f) for n, (k, f) in functions.items()},
        ):
            total = grad.kernel(state=root)
            responses = dict(captured)
            _, parts = split(name, lambda grad=grad, root=root: grad.kernel(state=root))
        converged, lvec, bvec, aop, _ = solved[0]
        assert converged, f"{name}: root {root}'s Lagrange solve did not converge"
        residual = float(numpy.linalg.norm(aop(lvec) + bvec))
        z_orbital, z_ci = grad.unpack_uniq_var(lvec)
        assert numpy.allclose(z_orbital[tuple(pairs.T)], lvec[: grad.ngorb], 0, 0)
        overlap = max(abs(float(numpy.vdot(z, c))) for z in z_ci for c in state["ci"])
        response = numpy.abs(sum(responses.values()) - total).max()
        assert response < PARTS_TOL, f"{name}: responses miss by {response}"

        fresh = mc.nuc_grad_method()
        fresh.verbose = 0
        fresh.conv_rtol, fresh.conv_atol = LAGRANGE_RTOL, LAGRANGE_ATOL
        rerun = numpy.abs(fresh.kernel(state=root) - total).max()
        assert rerun < 1e3 * RERUN_TOL, f"{name}: PySCF's own total by {rerun}"
        rerun_worst = max(rerun_worst, float(rerun))
        roots.append(
            {
                "root": root,
                "total": total,
                "parts": parts,
                "responses": responses,
                "z": {
                    "orbital": [float(x) for x in lvec[: grad.ngorb]],
                    "ci": [matrix(z) for z in z_ci],
                    "residual": residual,
                    "ci_overlap": overlap,
                },
            }
        )
    return {
        "roots": roots,
        "pairs": [[int(p), int(q)] for p, q in pairs],
        "checks": {"rerun": rerun_worst},
    }


def energy_at(case: dict, coords: numpy.ndarray, reference) -> list[float]:
    """Each root's fitted CASSCF energy at coords, from the reference
    minimum's orbitals carried over (Lowdin) and polished."""
    name = case["name"]
    weights = case.get("weights", [1.0])
    moved = dict(
        case,
        atoms=[(s, tuple(r)) for (s, _), r in zip(case["atoms"], coords, strict=True)],
    )
    mol = molecule(moved)
    auxbasis, _ = aux_basis(moved, mol)
    overlap = reference.T @ mol.intor("int1e_ovlp") @ reference
    values, vectors = numpy.linalg.eigh(overlap)
    mo = reference @ vectors @ numpy.diag(values**-0.5) @ vectors.T
    mc = build(moved, mol, auxbasis, mo)
    optimize(mc, mc.kernel, mo)
    assert mc.converged, f"{name}: a displaced mc1step did not converge"
    energies, *_ = derivatives(mc, polish(name, mc, mc.mo_coeff, weights), weights)
    return energies


def finite_difference(case: dict, state: dict, totals: list) -> float:
    """The worst miss of each root's gradient along FD_DIRECTIONS random unit
    displacements against a five-point difference of its energy."""
    coords = numpy.array([r for _, r in case["atoms"]], dtype=float)
    rng = numpy.random.default_rng(540)
    worst = 0.0
    for _ in range(FD_DIRECTIONS):
        direction = rng.standard_normal(coords.shape)
        direction /= numpy.linalg.norm(direction)
        e = {
            k: numpy.array(
                energy_at(case, coords + k * FD_STEP * direction, state["mo"])
            )
            for k in (-2, -1, 1, 2)
        }
        slope = (e[-2] - 8 * e[-1] + 8 * e[1] - e[2]) / (12 * FD_STEP)
        for total, fd in zip(totals, slope, strict=True):
            miss = abs(float(numpy.sum(total * direction)) - fd)
            assert miss < FD_TOL, f"{case['name']}: off a finite difference by {miss}"
            worst = max(worst, miss)
    return worst


def check_recorded(case: dict, state: dict) -> None:
    """The case's energies against casscf_df.json's, where it is carried."""
    if "from" not in case or not OUT_DF.exists():
        return
    weights = case.get("weights", [1.0])
    (recorded,) = [
        c for c in json.loads(OUT_DF.read_text())["cases"] if c["name"] == case["from"]
    ]
    miss = numpy.abs(
        numpy.subtract(recorded["casscf"]["energies"], state["energies"])
    ).max()
    assert miss < ROOT_AGREEMENT, f"{case['name']}: off casscf_df.json by {miss}"
    weighted = numpy.dot(weights, state["energies"])
    assert abs(recorded["casscf"]["energy"] - weighted) < CONVERGED_AGREEMENT, (
        f"{case['name']}: off casscf_df.json's weighted energy"
    )


def case_reference(case: dict) -> dict:
    name = case["name"]
    weights = case.get("weights", [1.0])
    nelecas, ncas = case["cas"]
    mol = molecule(case)
    auxbasis, aux_provenance = aux_basis(case, mol)
    mf = (scf.RHF if mol.spin == 0 else scf.ROHF)(mol)
    mf.conv_tol = 1e-14
    mf.conv_tol_grad = 1e-11
    mf.max_cycle = 200
    mf.verbose = 0
    mf.kernel()
    assert mf.converged, f"{name}: RHF did not converge"
    start = mf.mo_coeff
    if "active" in case:
        start = casscf(mf, ncas, nelecas, [1.0]).sort_mo(case["active"], base=0)

    (mc, state), (other_mc, other) = minimum(case, mol, auxbasis, start)
    check_aux(name, mc, mol, auxbasis)
    check_recorded(case, state)

    differentiate = state_specific if len(weights) == 1 else state_averaged
    out = differentiate(name, mc, state)
    again = differentiate(name, other_mc, other)
    stability = max(
        numpy.abs(a["total"] - b["total"]).max()
        for a, b in zip(out["roots"], again["roots"], strict=True)
    )
    assert stability < STABILITY_TOL, f"{name}: mc1step and mc2step by {stability}"
    worst_translation = max(translation(root["total"]) for root in out["roots"])
    assert worst_translation < TRANSLATION_TOL, f"{name}: {worst_translation}"
    worst_parts = max(
        numpy.abs(sum(root["parts"].values()) - root["total"]).max()
        for root in out["roots"]
    )
    fd = finite_difference(case, state, [root["total"] for root in out["roots"]])

    for root in out["roots"]:
        root["energy"] = float(state["energies"][root["root"]])
        root["total"] = rows(root["total"])
        root["parts"] = {key: rows(value) for key, value in root["parts"].items()}
        if "responses" in root:
            root["responses"] = {
                key: rows(value) for key, value in root["responses"].items()
            }
    record = {
        "name": name,
        "from": case.get("from"),
        "basis": case["basis"],
        "aux_basis": aux_provenance,
        "charge": 0,
        "multiplicity": int(mol.spin) + 1,
        "atoms": [
            {"symbol": symbol, "z": gto.charge(symbol), "coord": list(coord)}
            for symbol, coord in case["atoms"]
        ],
        "electrons": int(mol.nelectron),
        "nao": int(mol.nao),
        "nmo": int(state["mo"].shape[1]),
        "ncore": int(mc.ncore),
        "ncas": ncas,
        "nelecas": nelecas,
        "active": case.get("active"),
        "weights": weights,
        "energies": [float(e) for e in state["energies"]],
        "energy": float(numpy.dot(weights, state["energies"])),
        "orbitals": {
            "core_energies": [float(e) for e in state["core_energies"]],
            "virtual_energies": [float(e) for e in state["virtual_energies"]],
            "natural_occupations": [float(n) for n in state["natural_occupations"]],
        },
        "ci": [matrix(c) for c in state["ci"]],
    }
    if "pairs" in out:
        record["pairs"] = out["pairs"]
    record["roots"] = out["roots"]
    record["checks"] = {
        "rerun": out["checks"]["rerun"],
        "parts_residual": float(worst_parts),
        "translation": worst_translation,
        "mc1step_mc2step": float(stability),
        "finite_difference": fd,
    }
    print(name, json.dumps(record["checks"]), flush=True)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, default=OUT, help="the file")
    parser.add_argument("--case", action="append", help="only these cases")
    args = parser.parse_args()
    cases = [case for case in CASES if not args.case or case["name"] in args.case]
    doc = {
        "description": "PySCF analytic nuclear gradients of the "
        "density-fitted CASSCF (df.grad.casscf; df.grad.sacasscf at every "
        "root), over this tree's data/basis and data/aux_basis files, each "
        "case's CASSCF and its _scf sharing one fit. Each root's total and "
        "its parts (kinetic, potential, overlap, two_electron, "
        "nuclear_repulsion); for a state average, its responses "
        "(hamiltonian, orbital, ci) and multipliers z (orbital over 'pairs', "
        "ci per root of the average over 'ci'). Hartree, bohr; G[A][k] = "
        "dE/dR_Ak",
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": numpy.__version__,
            "command": COMMAND,
        },
        "cases": [case_reference(case) for case in cases],
    }
    if args.case and args.out == OUT:
        raise SystemExit("a subset of the cases: pass --out, not the reference")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
