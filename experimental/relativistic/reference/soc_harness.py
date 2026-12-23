#!/usr/bin/env python3
"""The spin-orbit derivative harness: one converged point and its responses (#5643).

The physical point the stationarity-dependent pieces of the spin-orbit
track (#5649's tangent, #5653's adjoint) are checked against, and nothing
else. For formaldehyde and thioformaldehyde in contracted cc-pVDZ,
CASCI(4,3) in the RHF orbitals, with `spin_states`' states and conventions
(`notes/spin_states.md`; its Fock-space helpers are imported, not copied):

- **The point**: every MO (`C`, the tree's AO basis), the orbital
  energies, the four CI vectors and the state energies, RHF `conv_tol`
  1e-14 (`conv_tol_grad` 1e-11).
- **Directions**: three seeded unit displacement directions over all
  atoms' Cartesians (bohr), translations and rotations projected out.
- **Responses** along each direction: the orbital response `U^t`,
  `dC/dt = C U^t` (the occupied-virtual block from PySCF's CPHF; inside
  the core and inside the external virtuals, to which the CASCI is
  invariant, `−½ Cᵀ S^t C`; every other element the canonical one, from
  the Fock and overlap derivatives, its diagonal `−½ (Cᵀ S^t C)_ii`), and
  each CI vector's
  response `dc_I/dt` in the fixed determinant basis, from the CASCI linear
  response (the active Hamiltonian's derivative applied to `c_I`, `c_I`
  projected out, the resolvent by dense diagonalization).
- **Finite-difference totals** along each direction (central, steps 2e-3
  and 1e-3 bohr, one Richardson level, the whole pipeline re-converged at
  each geometry): `d s_IJ/dt` of the pairs (S₀, T₁) and (S₁, T₂) and
  `dE/dt` of each eigenvalue of `H_spin-free + H^SO` over the eight
  sublevels, under the one-electron Breit-Pauli operator (`pnucxp`) and
  AMFI (`amfi`: `pnucxp` at the displaced geometry plus the reference
  point's one-centre atomic blocks, which do not move).

`notes/soc_harness.md` documents every file, the conventions (each MO's
and CI vector's sign at a displaced geometry by maximum overlap with the
reference point's) and the bars.

From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/soc_harness.py [--check]

Without `--check` it runs the checks and writes `data/soc_harness/`; with
it, it writes nothing, runs the checks, holds every committed file to the
recomputation and exits nonzero on any failure.

With `--adjoint` (#5653) it computes only the reference point and the
transposed solves: it reads `soc_adjoint`'s right-hand sides from
`data/soc_adjoint/<m>_rhs.json` (written by `tests/soc_adjoint.rs`), solves
the CI and CPHF Z-vector equations, contracts the two-electron derivative,
and writes the multipliers to `data/soc_adjoint/` (`notes/soc_adjoint.md`).
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time

import amfi
import common
import numpy as np
import spin_states

OUT = "soc_harness"
CASES = spin_states.CASES
NCAS = spin_states.NCAS
KINDS = spin_states.STATES["carbonyl"]
SEED = 5643
NDIRECTIONS = 3
STEPS = (2e-3, 1e-3)  # bohr: the Richardson pair (2h, h)
# A check-only step (4h): R(4h, 2h) − R(2h, h) is 15 times the Richardson
# total's own O(h⁴) error. Nothing written uses it.
CHECK_STEP = 4e-3
# s_IJ's pairs, spectroscopic names (S₀, T₁) and (S₁, T₂), by label.
PAIRS = (("singlet0", "triplet0"), ("singlet1", "triplet1"))
OPERATORS = ("pnucxp", "amfi")
CONV_TOL = 1e-14
CONV_TOL_GRAD = 1e-11
CPHF_TOL = 1e-11
CPHF_REFINE = 5
MAX_CYCLE = 200  # PySCF's 50 stops at |g| ~1.3e-11 here

BAR_RESPONSE = 1e-6  # differenced C(t), c_I(t) vs C U^t, dc_I/dt, of the largest
# Relative: the Richardson total vs its unextrapolated 1e-3 value. The
# difference is D_h's own truncation h² f‴/6, physical, so it is measured
# and not gated (`notes/soc_harness.md`); the total's error is gated instead.
BAR_RICHARDSON = 1e-6
BAR_TOTAL = 1e-8  # the total's error, |R(4h,2h) − R(2h,h)| / 15, of the largest
ZERO_FLOOR = 1e-8  # an array whose largest element is under this vanishes
BAR_ORTHO = 1e-9  # U + Uᵀ + Cᵀ S^t C
BAR_CI_ORTHO = 1e-12  # <c_I, dc_I/dt>
BAR_FOCK = 1e-10  # the fixed-density Fock derivative vs PySCF's make_h1
BAR_CPHF = 1e-9  # the vo block: the canonical formula vs the CPHF solution
BAR_POINT = 1e-9  # the point vs spin_states' committed files
BAR_AMFI = 1e-12  # the atomic blocks vs data/amfi/, relative
BAR_STALE = 1e-9  # committed files vs recomputation, of the largest
OVERLAP_FLOOR = 0.9  # |<ref|t>| below this is a swap, not a sign


class Checks(spin_states.Checks):
    """`spin_states`' bar table, and rows measured against a bar that is
    reported but not gated."""

    def __init__(self):
        super().__init__()
        self.measured = {}

    def measure(self, what: str, error: float, bar: float) -> None:
        self.measured[what] = (max(self.measured.get(what, (0.0, bar))[0], error), bar)

    def report(self) -> None:
        super().report()
        for what, (error, bar) in sorted(self.measured.items()):
            verdict = "within" if error <= bar else "MISSED, not gated"
            print(f"  {what:44s} {error:.2e}  (bar {bar:.0e}: {verdict})")


def response_error(fd: np.ndarray, analytic: np.ndarray) -> float:
    """The largest difference, relative to the analytic array's largest
    element; for a vanishing array (by symmetry), absolute and scaled to the
    bar, so that `BAR_RESPONSE` holds it at `ZERO_FLOOR`."""
    largest = float(np.abs(analytic).max())
    error = float(np.abs(fd - analytic).max())
    if largest < ZERO_FLOOR:
        return error / ZERO_FLOOR * BAR_RESPONSE
    return error / largest


# ---------------------------------------------------------------------------
# One point: RHF, CASCI(4,3), the states, H^SO, s_IJ and the levels.


def blocks_of(nmo: int, ncore: int) -> tuple[np.ndarray, ...]:
    """The MO index blocks: the core, the active orbitals, the external
    virtuals. The CASCI is invariant to a rotation inside the core or inside
    the external block, so those two are followed by maximum overlap
    (`U^t = −½ Cᵀ S^t C` inside them), the active ones canonically."""
    return (
        np.arange(ncore),
        np.arange(ncore, ncore + NCAS),
        np.arange(ncore + NCAS, nmo),
    )


def displaced(tree, coords: np.ndarray):
    """`tree` with its atoms at `coords` (bohr): the same tree order and
    norms, PySCF's molecule moved."""
    mol = tree.mol.set_geom_(coords, unit="Bohr", inplace=False)
    return dataclasses.replace(tree, mol=mol)


def sector_matrix(h1: np.ndarray, eri: np.ndarray, nelec) -> np.ndarray:
    """The dense active Hamiltonian of sector `nelec` (no core energy), by
    `contract_2e` on every unit vector, as `spin_states.lowest` builds it.
    Linear in (`h1`, `eri`), so it also builds the derivative."""
    from pyscf.fci import cistring, direct_spin1

    shape = (
        cistring.num_strings(NCAS, nelec[0]),
        cistring.num_strings(NCAS, nelec[1]),
    )
    dim = shape[0] * shape[1]
    h2 = direct_spin1.absorb_h1e(h1, eri, NCAS, nelec, 0.5)
    out = np.zeros((dim, dim))
    for k in range(dim):
        unit = np.zeros(dim)
        unit[k] = 1.0
        out[:, k] = direct_spin1.contract_2e(
            h2, unit.reshape(shape), NCAS, nelec
        ).ravel()
    return 0.5 * (out + out.T)


def point(tree, blocks: np.ndarray, ref: dict | None = None) -> dict:
    """The whole pipeline at `tree`'s geometry. At the reference point
    (`ref` None) each MO's sign is `spin_states.fix_phase`'s, as
    `spin_states` fixes its active orbitals; elsewhere each MO's and each CI
    vector's sign is the one of maximum overlap with `ref`'s."""
    from pyscf import fci, lib, mcscf, scf

    mol = tree.mol
    with lib.with_omp_threads(1):
        mf = scf.RHF(mol).run(
            conv_tol=CONV_TOL, conv_tol_grad=CONV_TOL_GRAD, max_cycle=MAX_CYCLE
        )
    assert mf.converged
    c = mf.mo_coeff.copy()
    s_ao = mol.intor("int1e_ovlp")
    if ref is None:
        for k in range(c.shape[1]):
            c[:, k] = spin_states.fix_phase(c[:, k])
    nocc = mol.nelectron // 2
    ncore = nocc - 2
    if ref is not None:
        # The core and the external virtuals: the re-converged space's
        # orthonormal basis of maximum overlap with the reference's (Löwdin:
        # `ref_Xᵀ S V W` symmetric positive); the active orbitals: each
        # canonical one, signed by its overlap with the reference's.
        for block in blocks_of(c.shape[1], ncore):
            if block.size == NCAS:
                overlap = np.einsum(
                    "pk,pq,qk->k", ref["c"][:, block], s_ao, c[:, block]
                )
                assert np.abs(overlap).min() > OVERLAP_FLOOR, np.abs(overlap).min()
                c[:, block] = c[:, block] * np.sign(overlap)
                continue
            m = c[:, block].T @ s_ao @ ref["c"][:, block]
            left, sigma, right = np.linalg.svd(m)
            assert sigma.min() > OVERLAP_FLOOR, sigma.min()
            c[:, block] = c[:, block] @ (left @ right)
    mc = mcscf.CASCI(mf, NCAS, 4)
    assert mc.ncore == ncore
    with lib.with_omp_threads(1):
        h1, ecore = mc.get_h1eff(c)
        eri = mc.get_h2eff(c)
    solver = fci.direct_spin1.FCI()
    states = []
    for prefix, s, nelec, groups in KINDS:
        roots = spin_states.lowest(solver, h1, eri, nelec, s * (s + 1), sum(groups))
        for i, (e, ci) in enumerate(roots):
            label = f"{prefix}{i}"
            if ref is not None:
                ci = ci * np.sign(np.sum(ci * ref["ci"][label]))
            states.append((label, s, nelec, e + ecore, ci))
    fock = spin_states.Fock(NCAS)
    sublevels = spin_states.sublevel_vectors(fock, states)
    vectors = [v for _, _, _, v in sublevels]
    gammas = [[fock.gamma(a, b) for b in vectors] for a in vectors]
    c_tree = spin_states.coefficients_to_tree(tree, c)
    act = c_tree[:, ncore : ncore + NCAS]
    labels = [st[0] for st in states]
    out = {
        "mf": mf,
        "c": c,
        "c_tree": c_tree,
        "ncore": ncore,
        "nocc": nocc,
        "h1": h1,
        "eri": eri,
        "ecore": float(ecore),
        "states": states,
        "sublevels": sublevels,
        "ci": {st[0]: st[4] for st in states},
        "energies": np.array([st[3] for st in states]),
        "soc": {},
        "soc_all": {},
        "levels": {},
    }
    one = spin_states.operator_pnucxp(tree)
    for op in OPERATORS:
        h_ao = one if op == "pnucxp" else tuple(np.array(one) + blocks)
        h_act = tuple(act.T @ hk @ act for hk in h_ao)
        hso = spin_states.hso_matrix(gammas, h_act)
        soc = spin_states.soc_norms(hso, sublevels, states)
        out["soc_all"][op] = soc
        out["soc"][op] = np.array(
            [soc[labels.index(a), labels.index(b)] for a, b in PAIRS]
        )
        h = spin_states.so_matrix(fock, vectors, h1, eri, ecore, h_act, gammas=gammas)
        out["levels"][op] = spin_states.so_levels(h, ecore)
    return out


# ---------------------------------------------------------------------------
# The directions and the AO derivatives along one.


def directions(coords: np.ndarray) -> np.ndarray:
    """`NDIRECTIONS` seeded unit vectors over the 3 natm Cartesians (row
    3 A + x), each with the translations and rigid rotations projected
    out: `(3 natm, NDIRECTIONS)`."""
    natm = coords.shape[0]
    rigid = []
    for x in range(3):
        t = np.zeros((natm, 3))
        t[:, x] = 1.0
        rigid.append(t.ravel())
    centre = coords - coords.mean(axis=0)
    for x in range(3):
        axis = np.zeros(3)
        axis[x] = 1.0
        rigid.append(np.cross(axis, centre).ravel())
    q, _ = np.linalg.qr(np.array(rigid).T)
    rng = np.random.default_rng(SEED)
    out = []
    for _ in range(NDIRECTIONS):
        d = rng.standard_normal(3 * natm)
        d -= q @ (q.T @ d)
        out.append(d / np.linalg.norm(d))
    return np.array(out).T


class AoDerivatives:
    """The AO-basis derivatives along a direction (PySCF's basis): the
    integrals' nuclear derivatives, contracted with `d`, bohr⁻¹."""

    def __init__(self, mf):
        mol = mf.mol
        self.mol = mol
        self.grad = mf.nuc_grad_method()
        self.hcore = self.grad.hcore_generator(mol)
        self.ipovlp = mol.intor("int1e_ipovlp")
        self.ip1 = mol.intor("int2e_ip1")
        self.eri = mol.intor("int2e")
        self.atom_of = np.zeros(mol.nao, dtype=int)
        for atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
            self.atom_of[p0:p1] = atom

    def _weights(self, d: np.ndarray) -> np.ndarray:
        """`w[x, μ] = d[3 A(μ) + x]`: the motion of each AO's centre."""
        return d.reshape(-1, 3)[self.atom_of].T

    def overlap(self, d) -> np.ndarray:
        w = self._weights(d)
        half = -np.einsum("xm,xmn->mn", w, self.ipovlp)
        return half + half.T

    def hcore_t(self, d) -> np.ndarray:
        dd = d.reshape(-1, 3)
        return sum(np.einsum("x,xmn->mn", dd[a], self.hcore(a)) for a in range(len(dd)))

    def eri_t(self, d) -> np.ndarray:
        """`(μν|λσ)^t`, all four centres moving."""
        w = self._weights(d)
        t = -np.einsum("xm,xmnls->mnls", w, self.ip1)
        return (
            t
            + t.transpose(1, 0, 2, 3)
            + t.transpose(2, 3, 0, 1)
            + t.transpose(2, 3, 1, 0)
        )


def coulomb_exchange(eri: np.ndarray, dm: np.ndarray) -> np.ndarray:
    """`J[dm] − ½ K[dm]` over the full AO tensor `eri` (chemists')."""
    j = np.einsum("mnls,ls->mn", eri, dm)
    k = np.einsum("mlsn,ls->mn", eri, dm)
    return j - 0.5 * k


def responses(tree, ref: dict, ao: AoDerivatives, d: np.ndarray, checks) -> dict:
    """`U^t` and every `dc_I/dt` at the reference point along `d`."""
    from pyscf import lib
    from pyscf.hessian import rhf as rhf_hess
    from pyscf.scf import cphf

    mf, c = ref["mf"], ref["c"]
    nmo = c.shape[1]
    nocc, ncore = ref["nocc"], ref["ncore"]
    e = mf.mo_energy
    occ = mf.mo_occ
    cocc = c[:, :nocc]
    dm = 2 * cocc @ cocc.T
    s_t = ao.overlap(d)
    h_t = ao.hcore_t(d)
    eri_t = ao.eri_t(d)
    fock_t = h_t + coulomb_exchange(eri_t, dm)  # fixed density
    with lib.with_omp_threads(1):
        h1ao = rhf_hess.make_h1(mf.Hessian(), c, occ)
    pyscf_fock_t = sum(
        np.einsum("x,xmn->mn", da, h1ao[a]) for a, da in enumerate(d.reshape(-1, 3))
    )
    checks.bar(
        "Fock derivative vs make_h1, of the largest",
        np.abs(fock_t - pyscf_fock_t).max() / np.abs(pyscf_fock_t).max(),
        BAR_FOCK,
    )

    vresp = mf.gen_response(c, occ, hermi=1)

    def density_t(mo1):
        """D^t of the occupied columns' response `mo1` (nmo × nocc)."""
        half = np.einsum("pi,xij,qj->xpq", c, mo1.reshape(-1, nmo, nocc), 2 * cocc)
        return half + half.transpose(0, 2, 1)

    def fvind(mo1):
        with lib.with_omp_threads(1):
            v = vresp(density_t(mo1))
        return np.einsum("pi,xpq,qj->xij", c, v, cocc)

    s_mo = c.T @ s_t @ c
    f_mo = c.T @ fock_t @ c
    mo1, _ = cphf.solve(
        fvind,
        e,
        occ,
        f_mo[:, :nocc][None],
        s_mo[:, :nocc][None],
        tol=CPHF_TOL,
        max_cycle=200,
    )
    mo1 = mo1[0]
    gap = e[None, :] - e[:, None]  # ε_j − ε_i
    np.fill_diagonal(gap, 1.0)

    def canonical(mo1):
        """Every off-diagonal U_ij = (F^t_ij − ε_j S^t_ij) / (ε_j − ε_i), F^t
        the whole Fock derivative at the occupied response `mo1`."""
        with lib.with_omp_threads(1):
            f_total = c.T @ (fock_t + vresp(density_t(mo1)[0])) @ c
        u = (f_total - s_mo * e[None, :]) / gap
        np.fill_diagonal(u, -0.5 * np.diag(s_mo))
        return u

    # PySCF's Krylov solver stops when a new direction's squared norm falls
    # under its absolute linear-dependence floor (1e-12, whatever `tol`),
    # which left a residual of ~1e-6 here. So the solution is refined: each
    # round solves the same equations for the residual, scaled to unit norm.
    e_ai = 1.0 / (e[nocc:, None] - e[None, :nocc])

    def vind_vo(x):
        full = np.zeros((nmo, nocc))
        full[nocc:] = x.reshape(nmo - nocc, nocc)
        return (fvind(full[None])[0][nocc:] * e_ai).ravel()

    for _ in range(CPHF_REFINE):
        residual = canonical(mo1)[nocc:, :nocc] - mo1[nocc:]
        if np.abs(residual).max() <= CPHF_TOL * np.abs(mo1[nocc:]).max():
            break
        norm = np.linalg.norm(residual)
        step = lib.krylov(vind_vo, residual.ravel() / norm, tol=CPHF_TOL)
        mo1[nocc:] += norm * step.reshape(residual.shape)
    u = canonical(mo1)
    checks.bar(
        "vo block: canonical formula vs CPHF, of the largest",
        np.abs(u[nocc:, :nocc] - mo1[nocc:]).max() / np.abs(mo1[nocc:]).max(),
        BAR_CPHF,
    )
    u[nocc:, :nocc] = mo1[nocc:]
    for block in blocks_of(nmo, ncore):
        if block.size != NCAS:
            u[np.ix_(block, block)] = -0.5 * s_mo[np.ix_(block, block)]
    checks.bar("U + Uᵀ + Cᵀ S^t C", np.abs(u + u.T + s_mo).max(), BAR_ORTHO)

    # The active Hamiltonian's derivative: h1eff = Caᵀ F_c Ca,
    # F_c = h + G[D_c], and (pq|rs) over Ca, with C^t = C U.
    c_t = c @ u
    ca, ca_t = c[:, ncore : ncore + NCAS], c_t[:, ncore : ncore + NCAS]
    cc, cc_t = c[:, :ncore], c_t[:, :ncore]
    dc = 2 * cc @ cc.T
    dc_t = 2 * (cc_t @ cc.T + cc @ cc_t.T)
    fc = mf.get_hcore() + coulomb_exchange(ao.eri, dc)
    fc_t = h_t + coulomb_exchange(eri_t, dc) + coulomb_exchange(ao.eri, dc_t)
    h1_t = ca_t.T @ fc @ ca + ca.T @ fc @ ca_t + ca.T @ fc_t @ ca
    mo4 = [ca] * 4

    def transform(eri, cs):
        return np.einsum("mnls,mp,nq,lr,st->pqrt", eri, *cs, optimize=True)

    eri_act_t = transform(eri_t, mo4)
    for slot in range(4):
        cs = list(mo4)
        cs[slot] = ca_t
        eri_act_t = eri_act_t + transform(ao.eri, cs)

    dci = {}
    for _, s, nelec, _ in KINDS:
        ham = sector_matrix(ref["h1"], ref["eri"], nelec)
        ham_t = sector_matrix(h1_t, eri_act_t, nelec)
        w, v = np.linalg.eigh(ham)
        for label, s_, _, _, ci in ref["states"]:
            if s_ != s:
                continue
            x = ci.ravel()
            k = int(np.argmax(np.abs(v.T @ x)))
            assert abs(abs(v[:, k] @ x) - 1) < 1e-10
            others = [j for j in range(len(w)) if j != k]
            assert np.abs(w[others] - w[k]).min() > 1e-3
            r = ham_t @ x
            vo = v[:, others]
            y = -vo @ ((vo.T @ r) / (w[others] - w[k]))
            dci[label] = y.reshape(ci.shape)
            checks.bar("<c_I, dc_I/dt>", abs(x @ y), BAR_CI_ORTHO)
    return {
        "u": u,
        "c_t": spin_states.coefficients_to_tree(tree, c_t),
        "dci": dci,
        "h1_t": h1_t,
        "eri_act_t": eri_act_t,
    }


# ---------------------------------------------------------------------------
# The finite differences.


def richardson(values: dict, scale: int = 1) -> tuple:
    """From `values[t]` at t = ±h, ±2h (`STEPS`, times `scale`): the
    Richardson derivative `(4 D_h − D_2h) / 3` and the unextrapolated
    `D_h`, `D_h = (f(h) − f(−h)) / 2h`."""
    big, small = (scale * step for step in STEPS)
    d_big = (values[big] - values[-big]) / (2 * big)
    d_small = (values[small] - values[-small]) / (2 * small)
    return (4 * d_small - d_big) / 3, d_small


def build(name: str, checks) -> tuple[dict, dict]:
    """Every array (path: value) and the JSON of molecule `name`."""
    t0 = time.perf_counter()
    tree = common.mole(name, "contracted")
    blocks = amfi.atomic_blocks(tree)
    for atom in range(tree.mol.natm):
        symbol = tree.mol.atom_pure_symbol(atom).lower()
        if symbol not in amfi.ATOMS:
            continue
        committed = np.load(common.DATA / "amfi" / f"{symbol}_atomic_h2e.npy")
        aos = np.nonzero(amfi_atom_of(tree) == atom)[0]
        block = blocks[:, aos][:, :, aos].transpose(1, 2, 0)
        checks.bar(
            "AMFI blocks vs data/amfi/, relative",
            np.abs(block - committed).max() / np.abs(committed).max(),
            BAR_AMFI,
        )
    ref = point(tree, blocks)
    t_point = time.perf_counter() - t0
    print(f"{name}: nao {tree.nao}, the reference point {t_point:.2f} s", flush=True)

    # The point vs spin_states' committed files.
    stem = f"{spin_states.OUT}/{name}"
    act = ref["c_tree"][:, ref["ncore"] : ref["ncore"] + NCAS]
    pairs = [(act, f"{stem}_mo_active")]
    pairs += [(ci, f"{stem}_ci_{label}") for label, ci in ref["ci"].items()]
    pairs += [(ref["soc_all"][op], f"{stem}_{op}_soc") for op in OPERATORS]
    pairs += [(ref["levels"]["pnucxp"], f"{stem}_pnucxp_so_levels")]
    for value, path in pairs:
        committed = np.load(common.DATA / f"{path}.npy")
        checks.bar(
            "the point vs spin_states' files, of the largest",
            np.abs(value - committed).max() / np.abs(committed).max(),
            BAR_POINT,
        )

    coords = tree.mol.atom_coords()
    dirs = directions(coords)
    t1 = time.perf_counter()
    ao = AoDerivatives(ref["mf"])
    arrays = {
        f"{OUT}/{name}_mo_coeff": ref["c_tree"],
        f"{OUT}/{name}_mo_energy": ref["mf"].mo_energy,
        f"{OUT}/{name}_energies": ref["energies"],
        f"{OUT}/{name}_directions": dirs,
    }
    for label, ci in ref["ci"].items():
        arrays[f"{OUT}/{name}_ci_{label}"] = ci
    for op in OPERATORS:
        arrays[f"{OUT}/{name}_{op}_soc"] = ref["soc"][op]
        arrays[f"{OUT}/{name}_{op}_levels"] = ref["levels"][op]
    t_resp, t_fd = 0.0, 0.0
    for k in range(NDIRECTIONS):
        d = dirs[:, k]
        t2 = time.perf_counter()
        resp = responses(tree, ref, ao, d, checks)
        t_resp += time.perf_counter() - t2
        t2 = time.perf_counter()
        at = {}
        for h in (CHECK_STEP, *STEPS):
            for t in (h, -h):
                moved = displaced(tree, coords + t * d.reshape(-1, 3))
                at[t] = point(moved, blocks, ref)
        t_fd += time.perf_counter() - t2
        pre = f"{OUT}/{name}_d{k}"
        arrays[f"{pre}_u"] = resp["u"]
        fd_c, _ = richardson({t: p["c_tree"] for t, p in at.items()})
        checks.bar(
            "differenced C(t) vs C U^t, of the largest",
            response_error(fd_c, resp["c_t"]),
            BAR_RESPONSE,
        )
        for label, y in resp["dci"].items():
            arrays[f"{pre}_dci_{label}"] = y
            fd_ci, _ = richardson({t: p["ci"][label] for t, p in at.items()})
            checks.bar(
                "differenced c_I(t) vs dc_I/dt, of the largest",
                response_error(fd_ci, y),
                BAR_RESPONSE,
            )
        for op in OPERATORS:
            for what, key in (("dsoc", "soc"), ("dlevels", "levels")):
                values = {t: p[key][op] for t, p in at.items()}
                total, plain = richardson(values)
                arrays[f"{pre}_{op}_{what}"] = total
                checks.measure(
                    f"Richardson vs D_h, relative: {what}",
                    float(np.max(np.abs(total - plain) / np.abs(total))),
                    BAR_RICHARDSON,
                )
                checks.measure(
                    f"Richardson vs D_h, absolute: {what}",
                    float(np.abs(total - plain).max()),
                    BAR_TOTAL,
                )
                coarse, _ = richardson(values, scale=2)
                checks.bar(
                    f"total's error, of the largest: {what}",
                    float(np.abs(coarse - total).max() / 15 / np.abs(total).max()),
                    BAR_TOTAL,
                )
    print(
        f"{name}: responses {t_resp:.2f} s, 18 displaced points {t_fd:.2f} s,"
        f" total {time.perf_counter() - t0:.2f} s (AO derivative integrals"
        f" {time.perf_counter() - t1 - t_resp - t_fd:.2f} s)",
        flush=True,
    )
    meta = {
        "molecule": name,
        "basis": common.BASIS_NAME,
        "contraction": "contracted",
        "method": "CASCI(4,3) in RHF orbitals",
        "nao": tree.nao,
        "nmo": int(ref["c"].shape[1]),
        "nocc": ref["nocc"],
        "ncore": ref["ncore"],
        "ncas": NCAS,
        "active": spin_states.ACTIVE["carbonyl"],
        "e_rhf": float(ref["mf"].e_tot),
        "e_core": ref["ecore"],
        "states": [
            {
                "label": label,
                "S": s,
                "nelec": list(nelec),
                "energy": float(energy),
                "shape": list(ci.shape),
            }
            for label, s, nelec, energy, ci in ref["states"]
        ],
        "sublevels": [
            {"state": label, "S": s, "M": m} for label, s, m, _ in ref["sublevels"]
        ],
        "pairs": [list(p) for p in PAIRS],
        "operators": list(OPERATORS),
        "directions": NDIRECTIONS,
        "seed": SEED,
        "steps": list(STEPS),
        "check_step": CHECK_STEP,
        "conv_tol": CONV_TOL,
        "conv_tol_grad": CONV_TOL_GRAD,
        "cphf_tol": CPHF_TOL,
    }
    return arrays, meta


# ---------------------------------------------------------------------------
# The adjoint (#5653): the transposed solves applied to `soc_adjoint`'s
# right-hand sides. The Rust side owns the right-hand sides, the explicit
# terms and the contraction of the multipliers with S, T and V; this part
# solves, and contracts the two-electron derivative.

ADJOINT_OUT = "soc_adjoint"
BAR_SOLVE = 1e-10  # each transposed solve's residual, of its right-hand side
BAR_DOT = 1e-9  # the adjoint vs the forward responses along a direction
BAR_RDM = 1e-12  # <z|H|c> vs its transition RDMs' contraction, relative
BAR_STATE = 1e-6  # measured: dE_I here vs PySCF's CASCI gradient, of the largest


def symmetric(m: np.ndarray) -> np.ndarray:
    return 0.5 * (m + m.T)


def eightfold(g: np.ndarray) -> np.ndarray:
    """The part of a 4-index array with the real (pq|rs) symmetries."""
    g = 0.5 * (g + g.transpose(1, 0, 2, 3))
    g = 0.5 * (g + g.transpose(0, 1, 3, 2))
    return 0.5 * (g + g.transpose(2, 3, 0, 1))


def pair_density(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """`Γ` with `Σ eri ⊙ Γ = ⟨a, J[b] − ½ K[b]⟩` (`coulomb_exchange`)."""
    return np.einsum("mn,ls->mnls", a, b) - 0.5 * np.einsum("ad,bc->abcd", a, b)


def transform(eri: np.ndarray, cs) -> np.ndarray:
    return np.einsum("mnls,mp,nq,lr,st->pqrt", eri, *cs, optimize=True)


def packed(m: np.ndarray) -> np.ndarray:
    """The lower triangle, row by row: `linalg::unpack_lower`'s layout."""
    return m[np.tril_indices(m.shape[0])]


class Adjoint:
    """What every right-hand side's solve shares at the reference point.

    The scalar's dependence on the responses is `½ ⟨g, U⟩ + Σ_I ⟨r_I,
    dc_I/dt⟩ + Σ_I w_I dE_I/dt` (`notes/soc_adjoint.md`). The CI part is
    `−Σ_I ⟨z_I, H^t c_I⟩` with `z_I` the CI Z-vector, `(H − E_I) z_I = r_I`
    off `c_I`; `w_I dE_I/dt = w_I (⟨c_I, H^t c_I⟩ + e_core^t)`. Both are
    contracted through transition RDMs with `H^t`'s orbital and integral
    derivatives, which gives the orbital source; the orbital part `⟨X, U⟩`
    is then reduced by `responses`' blocks to the vo block, whose CPHF is
    solved transposed (the matrix is symmetric) once."""

    def __init__(self, tree, ref: dict, ao: AoDerivatives, checks):
        from pyscf.fci import direct_spin1

        self.ref, self.ao, self.fci = ref, ao, direct_spin1
        mf, c = ref["mf"], ref["c"]
        self.c = c
        self.nmo = nmo = c.shape[1]
        self.nocc, self.ncore = nocc, ncore = ref["nocc"], ref["ncore"]
        self.e = mf.mo_energy
        self.act = np.arange(ncore, ncore + NCAS)
        self.ca, self.cc = c[:, ncore : ncore + NCAS], c[:, :ncore]
        self.co, self.cv = c[:, :nocc], c[:, nocc:]
        self.dc = 2 * self.cc @ self.cc.T
        self.d_rhf = 2 * self.co @ self.co.T
        self.fc = mf.get_hcore() + self.g(self.dc)
        self.s_ao = tree.mol.intor("int1e_ovlp")
        self.eri_xaaa = transform(ao.eri, [c, self.ca, self.ca, self.ca])
        self.grad_nuc = mf.nuc_grad_method().grad_nuc()
        # The CPHF matrix over the vo block, row (a, i):
        # δ (ε_a − ε_i) + 4 (ai|bj) − (ab|ij) − (aj|bi).
        vovo = transform(ao.eri, [self.cv, self.co, self.cv, self.co])
        vvoo = transform(ao.eri, [self.cv, self.cv, self.co, self.co])
        nv = nmo - nocc
        a = 4 * vovo - vvoo.transpose(0, 2, 1, 3) - vovo.transpose(0, 3, 2, 1)
        self.cphf = a.reshape(nv * nocc, nv * nocc)
        gap = (self.e[nocc:, None] - self.e[None, :nocc]).ravel()
        self.cphf[np.diag_indices_from(self.cphf)] += gap
        # It is the forward solve's map: Δ m + Cvᵀ G[D(m)] Co.
        m = np.random.default_rng(SEED).standard_normal((nv, nocc))
        dm = 2 * self.cv @ m @ self.co.T
        want = gap.reshape(nv, nocc) * m + self.cv.T @ self.g(dm + dm.T) @ self.co
        got = (self.cphf @ m.ravel()).reshape(nv, nocc)
        checks.bar(
            "adjoint: dense CPHF matrix vs its map, relative",
            np.abs(got - want).max() / np.abs(want).max(),
            BAR_RDM,
        )
        self.sectors = {}
        rng = np.random.default_rng(SEED + 1)
        h1 = symmetric(rng.standard_normal((NCAS, NCAS)))
        eri = eightfold(rng.standard_normal((NCAS,) * 4))
        for _, _, nelec, _ in KINDS:
            ham = sector_matrix(ref["h1"], ref["eri"], nelec)
            self.sectors[nelec] = (ham, *np.linalg.eigh(ham))
            # The transition RDMs' convention: <z|H|c> = Σ h γ + ½ Σ (pq|rs) Γ.
            probe = sector_matrix(h1, eri, nelec)
            x, y = rng.standard_normal((2, probe.shape[0]))
            shape = next(ci.shape for _, _, n, _, ci in ref["states"] if n == nelec)
            d1, d2 = self.transition(x.reshape(shape), y.reshape(shape), nelec)
            want = x @ probe @ y
            got = np.sum(h1 * d1) + 0.5 * np.sum(eri * d2)
            checks.bar(
                "adjoint: <z|H|c> vs transition RDMs, relative",
                abs(got - want) / abs(want),
                BAR_RDM,
            )

    def g(self, dm: np.ndarray) -> np.ndarray:
        return coulomb_exchange(self.ao.eri, dm)

    def transition(self, bra, ket, nelec):
        """The bra-ket symmetrized transition RDMs of `bra` and `ket`."""
        a1, a2 = self.fci.trans_rdm12(bra, ket, NCAS, nelec)
        b1, b2 = self.fci.trans_rdm12(ket, bra, NCAS, nelec)
        return 0.5 * (a1 + b1), 0.5 * (a2 + b2)

    def masks(self):
        """`responses`' blocks of `U`: the invariant ones and the diagonal
        (`−½ Cᵀ S^t C`), the vo block (the CPHF solution), the rest
        (canonical)."""
        n, nocc, ncore = self.nmo, self.nocc, self.ncore
        fixed = np.eye(n, dtype=bool)
        fixed[:ncore, :ncore] = True
        fixed[ncore + NCAS :, ncore + NCAS :] = True
        vo = np.zeros((n, n), dtype=bool)
        vo[nocc:, :nocc] = True
        return fixed, vo, ~(fixed | vo)

    def solve(self, orbital: np.ndarray, ci_rhs: dict, weights: dict, checks) -> dict:
        """The multipliers of one right-hand side: `orbital` is `g`'s active
        columns (nmo × ncas), `ci_rhs` each state's `r_I`, `weights` its
        `w_I`."""
        n, nocc, ncore, act = self.nmo, self.nocc, self.ncore, self.act
        c, ca, cc, co, cv, e = self.c, self.ca, self.cc, self.co, self.cv, self.e
        g = np.zeros((n, n))
        g[:, act] = orbital
        g[act, :] = -orbital.T
        assert np.abs(orbital[act] + orbital[act].T).max() <= 1e-14 * max(
            np.abs(orbital).max(), 1e-300
        )
        x = 0.5 * g
        gamma = np.zeros((NCAS, NCAS))
        big_gamma = np.zeros((NCAS,) * 4)
        wsum = 0.0
        for label, _, nelec, _, ci in self.ref["states"]:
            r = ci_rhs[label].ravel()
            ham, values, vectors = self.sectors[nelec]
            v = ci.ravel()
            k = int(np.argmax(np.abs(vectors.T @ v)))
            if np.any(r):
                others = [j for j in range(len(values)) if j != k]
                vo = vectors[:, others]
                z = vo @ ((vo.T @ r) / (values[others] - values[k]))
                residual = (ham - values[k] * np.eye(len(v))) @ z - (r - v * (v @ r))
                checks.bar(
                    "adjoint: CI Z-vector residual, relative",
                    np.linalg.norm(residual) / np.linalg.norm(r),
                    BAR_SOLVE,
                )
                d1, d2 = self.transition(z.reshape(ci.shape), ci, nelec)
                gamma -= d1
                big_gamma -= d2
            w = weights[label]
            if w:
                d1, d2 = self.fci.make_rdm12(ci, NCAS, nelec)
                gamma += w * d1
                big_gamma += w * d2
                wsum += w
        gamma = symmetric(gamma)
        big_gamma = eightfold(big_gamma)
        p_gamma = ca @ gamma @ ca.T
        # The CI part's orbital source, through C^t = C U: h1eff's two ca_t,
        # the core density's response, and the four ca_t of (pq|rs).
        x[:, act] += 2 * c.T @ self.fc @ ca @ gamma
        x[:, act] += 2 * np.einsum("xqrs,pqrs->xp", self.eri_xaaa, big_gamma)
        x[:, :ncore] += 4 * c.T @ (self.g(p_gamma) + wsum * self.fc) @ cc
        fixed, vo, canonical = self.masks()
        denominator = e[None, :] - e[:, None]
        np.fill_diagonal(denominator, 1.0)
        q = np.where(canonical, x / denominator, 0.0)
        m_q = symmetric(c @ q @ c.T)
        y = x[nocc:, :nocc] + 4 * cv.T @ self.g(m_q) @ co
        z = np.linalg.solve(self.cphf, y.ravel())
        checks.bar(
            "adjoint: CPHF Z-vector residual, relative",
            np.linalg.norm(self.cphf @ z - y.ravel()) / np.linalg.norm(y),
            BAR_SOLVE,
        )
        z = z.reshape(y.shape)
        r_f = m_q - symmetric(cv @ z @ co.T)
        w_mo = np.zeros((n, n))
        w_mo[fixed] = -0.5 * x[fixed]
        w_mo[canonical] = -(q * e[None, :])[canonical]
        w_mo[nocc:, :nocc] += z * e[None, :nocc]
        w_mo[:nocc, :nocc] += -2 * co.T @ self.g(r_f) @ co
        r_h = r_f + p_gamma + wsum * self.dc
        gamma_ao = (
            pair_density(r_f, self.d_rhf)
            + pair_density(p_gamma, self.dc)
            + 0.5 * wsum * pair_density(self.dc, self.dc)
            + 0.5 * transform(big_gamma, [ca.T] * 4)
        )
        cs = self.s_ao @ c
        return {
            "x": x,
            "r_h": r_h,
            "w_mo": symmetric(w_mo),
            "density": cs.T @ r_h @ cs,
            "generator": self.two_electron(gamma_ao) + wsum * self.grad_nuc.ravel(),
            "z": z,
        }

    def two_electron(self, gamma_ao: np.ndarray) -> np.ndarray:
        """`Σ (μν|λσ)^{A x} Γ_μνλσ`, `3 natm`, the four centres moving."""
        g = (
            gamma_ao
            + gamma_ao.transpose(1, 0, 2, 3)
            + gamma_ao.transpose(2, 3, 0, 1)
            + gamma_ao.transpose(3, 2, 0, 1)
        )
        per_ao = -np.einsum("xmnls,mnls->xm", self.ao.ip1, g)
        natm = self.ref["mf"].mol.natm
        out = np.zeros((natm, 3))
        for atom in range(natm):
            out[atom] = per_ao[:, self.ao.atom_of == atom].sum(axis=1)
        return out.ravel()

    def one_electron(self, r_h: np.ndarray, w_mo: np.ndarray) -> np.ndarray:
        """`Σ R_h ⊙ ∂h + Σ W ⊙ ∂S` over PySCF's integrals, `3 natm`: the
        Rust side's contraction, for the checks here."""
        mol = self.ref["mf"].mol
        w_ao = self.c @ w_mo @ self.c.T
        out = np.zeros((mol.natm, 3))
        for atom in range(mol.natm):
            out[atom] = np.einsum("xmn,mn->x", self.ao.hcore(atom), r_h)
            aos = self.ao.atom_of == atom
            out[atom] -= 2 * np.einsum("xmn,mn->x", self.ao.ipovlp[:, aos], w_ao[aos])
        return out.ravel()

    def forward(self, rhs: dict, resp: dict, d: np.ndarray) -> float:
        """The scalar's response part along `d` from `responses`' `U` and
        `dc_I/dt`: `½ ⟨g, U⟩ + Σ ⟨r_I, dc_I⟩ + Σ w_I dE_I/dt`."""
        u = resp["u"]
        n, act, ncore = self.nmo, self.act, self.ncore
        g = np.zeros((n, n))
        g[:, act] = rhs["orbital"]
        g[act, :] = -rhs["orbital"].T
        total = 0.5 * np.sum(g * u)
        wsum = 0.0
        for label, _, nelec, _, ci in self.ref["states"]:
            total += np.sum(rhs["ci"][label] * resp["dci"][label])
            w = rhs["weights"][label]
            if w:
                ham_t = sector_matrix(resp["h1_t"], resp["eri_act_t"], nelec)
                total += w * (ci.ravel() @ ham_t @ ci.ravel())
                wsum += w
        if wsum:
            cc_t = self.c @ u[:, :ncore]
            dc_t = 2 * (cc_t @ self.cc.T + self.cc @ cc_t.T)
            e_core_t = (
                self.grad_nuc.ravel() @ d
                + np.sum(self.dc * self.ao.hcore_t(d))
                + 0.5 * np.sum(self.dc * coulomb_exchange(self.ao.eri_t(d), self.dc))
                + np.sum(dc_t * self.fc)
            )
            total += wsum * e_core_t
        return float(total)

    def along(self, solved: dict, d: np.ndarray) -> float:
        """The multipliers' contraction along `d`."""
        s_mo = self.c.T @ self.ao.overlap(d) @ self.c
        return float(
            np.sum(solved["r_h"] * self.ao.hcore_t(d))
            + np.sum(solved["w_mo"] * s_mo)
            + solved["generator"] @ d
        )


def state_gradient(ref: dict, label: str) -> np.ndarray:
    """PySCF's CASCI gradient of one state, `3 natm`."""
    from pyscf import fci, lib, mcscf

    _, _, nelec, _, ci = next(st for st in ref["states"] if st[0] == label)
    mc = mcscf.CASCI(ref["mf"], NCAS, nelec)
    mc.fcisolver = fci.direct_spin1.FCI()
    mc.mo_coeff = ref["c"]
    mc.ci = ci
    with lib.with_omp_threads(1):
        out = mc.nuc_grad_method().kernel(mo_coeff=ref["c"], ci=ci)
    return np.asarray(out).ravel()


def adjoint_build(name: str, checks) -> tuple[dict, dict]:
    """Every array of `data/soc_adjoint/` for molecule `name`, from the
    committed right-hand sides `soc_adjoint/<name>_rhs.json`."""
    t0 = time.perf_counter()
    tree = common.mole(name, "contracted")
    blocks = amfi.atomic_blocks(tree)
    ref = point(tree, blocks)
    committed = np.load(common.DATA / f"{OUT}/{name}_mo_coeff.npy")
    checks.bar(
        "adjoint: the point vs the harness's C, of the largest",
        np.abs(ref["c_tree"] - committed).max() / np.abs(committed).max(),
        BAR_POINT,
    )
    ao = AoDerivatives(ref["mf"])
    adj = Adjoint(tree, ref, ao, checks)
    meta = common.load_json(f"{ADJOINT_OUT}/{name}_rhs.json")
    labels = meta["states"]
    assert labels == [st[0] for st in ref["states"]]
    assert meta["nmo"] == adj.nmo and meta["ncore"] == adj.ncore
    shapes = {st[0]: st[4].shape for st in ref["states"]}
    t1 = time.perf_counter()
    rhs_list, solved = [], {}
    for target in meta["targets"]:
        rhs = {
            "orbital": np.array(target["orbital"]).reshape((adj.nmo, NCAS), order="F"),
            "ci": {
                label: np.array(r).reshape(shapes[label], order="F")
                for label, r in zip(labels, target["ci"], strict=True)
            },
            "weights": dict(zip(labels, target["weights"], strict=True)),
        }
        rhs_list.append((target["name"], rhs))
        solved[target["name"]] = adj.solve(
            rhs["orbital"], rhs["ci"], rhs["weights"], checks
        )
    t_solve = time.perf_counter() - t1

    # The dot-product check: along each of the harness's directions, the
    # multipliers' contraction against the forward responses' (`responses`).
    dirs = directions(tree.mol.atom_coords())
    t1 = time.perf_counter()
    rows = {}
    for k in range(NDIRECTIONS):
        d = dirs[:, k]
        resp = responses(tree, ref, ao, d, Checks())
        for tname, rhs in rhs_list:
            rows.setdefault(tname, []).append(
                (adj.along(solved[tname], d), adj.forward(rhs, resp, d))
            )
    for pairs in rows.values():
        got, want = np.array(pairs).T
        checks.bar(
            "adjoint vs forward responses, of the largest",
            float(np.abs(got - want).max() / np.abs(want).max()),
            BAR_DOT,
        )
    t_dot = time.perf_counter() - t1

    # dE_I through the same solve (w_I = 1) against PySCF's CASCI gradient.
    t1 = time.perf_counter()
    zero = {label: np.zeros(shapes[label]) for label in labels}
    for label in labels:
        weights = {other: float(other == label) for other in labels}
        mine = adj.solve(np.zeros((adj.nmo, NCAS)), zero, weights, Checks())
        mine = adj.one_electron(mine["r_h"], mine["w_mo"]) + mine["generator"]
        pyscf_grad = state_gradient(ref, label)
        checks.measure(
            "adjoint: dE_I vs PySCF's CASCI gradient",
            float(np.abs(mine - pyscf_grad).max() / np.abs(pyscf_grad).max()),
            BAR_STATE,
        )
    t_state = time.perf_counter() - t1

    arrays = {}
    for tname, out in solved.items():
        pre = f"{ADJOINT_OUT}/{name}_{tname}"
        arrays[f"{pre}_density"] = packed(symmetric(out["density"]))
        arrays[f"{pre}_overlap"] = packed(out["w_mo"])
        arrays[f"{pre}_generator"] = out["generator"]
        arrays[f"{pre}_z"] = out["z"]
    print(
        f"{name}: {len(solved)} solves {t_solve:.2f} s, the dot-product check"
        f" {t_dot:.2f} s, the state gradients {t_state:.2f} s, total"
        f" {time.perf_counter() - t0:.2f} s",
        flush=True,
    )
    return arrays, {}


def amfi_atom_of(tree) -> np.ndarray:
    """Each tree AO's atom."""
    atom_of = np.zeros(tree.mol.nao, dtype=int)
    for atom, (_, _, p0, p1) in enumerate(tree.mol.aoslice_by_atom()):
        atom_of[p0:p1] = atom
    return atom_of[tree.order]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="write nothing; assert the bars and that the committed files are current",
    )
    parser.add_argument(
        "--adjoint",
        action="store_true",
        help="only the transposed solves of soc_adjoint's right-hand sides (#5653)",
    )
    args = parser.parse_args()
    start = time.perf_counter()
    checks = Checks()
    arrays, metas = {}, {}
    for name in CASES:
        if args.adjoint:
            a, _ = adjoint_build(name, checks)
            arrays.update(a)
            continue
        a, m = build(name, checks)
        arrays.update(a)
        metas[f"{OUT}/{name}.json"] = m
    if args.check:
        for path, value in arrays.items():
            file = common.DATA / f"{path}.npy"
            if not file.exists():
                checks.failures.append(f"missing: {path}.npy")
                continue
            committed = np.load(file)
            if committed.shape != np.shape(value):
                checks.failures.append(f"misshapen: {path}.npy")
                continue
            scale = max(float(np.abs(value).max()), ZERO_FLOOR)
            checks.bar(
                "committed files vs recomputation, of the largest",
                float(np.abs(committed - value).max()) / scale,
                BAR_STALE,
            )
        for path, value in metas.items():
            file = common.DATA / path
            if not file.exists() or not spin_states.json_close(
                common.load_json(path), value
            ):
                checks.failures.append(f"stale: {path}")
    else:
        for path, value in arrays.items():
            common.save(path, value)
        for path, value in metas.items():
            common.write_json(path, value)
        print(f"wrote {len(arrays)} arrays and {len(metas)} JSON files")
    checks.report()
    print(f"total: {time.perf_counter() - start:.2f} s")
    if checks.failures:
        for failure in checks.failures:
            print(f"FAIL {failure}", file=sys.stderr)
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
