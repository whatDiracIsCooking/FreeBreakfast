"""Orientation-averaged electron scattering from a multireference density.

First Born approximation, closure over final electronic states, in units of
the Rutherford cross section (the s^-4 factor is never applied: it cancels in
dI/I). s is in bohr^-1 everywhere in this module except the command line,
which takes inverse angstrom.

    I_el(s)   = < |N - F|^2 >
    I_inel(s) = < N_e + P - |F|^2 >
    I_tot(s)  = I_el + I_inel

with M_pq(s) = <p|exp(i s.r)|q>, F = sum gamma_pq M_pq, N = sum_A Z_A
exp(i s.R_A) and P = sum Gamma_pqrs M_pq M_rs^*, Gamma_pqrs =
<a+_p a+_r a_s a_q> (PySCF's make_rdm12 order). The average is over the
directions of s, by Lebedev quadrature; <|N|^2> is analytic.

Run as a script for the command line (``--help``); README.md says more.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pyscf import gto
from pyscf.data.elements import ELEMENTS
from pyscf.data.nist import BOHR
from pyscf.dft import gen_grid
from pyscf.gto import ft_ao

# Lebedev degrees PySCF carries, ascending (3 .. 131).
LEBEDEV_DEGREES = sorted(d for d in gen_grid.LEBEDEV_ORDER if d > 0)


# ---------------------------------------------------------------------------
# Integrals and quadrature
# ---------------------------------------------------------------------------


def ao_pair_ft(mol: gto.Mole, svecs: np.ndarray) -> np.ndarray:
    """M_uv(s) = int phi_u(r) phi_v(r) exp(+i s.r) dr, shape (ns, nao, nao).

    PySCF's ft_aopair integrates exp(-i k.r) (its docstring, and checked
    against a grid in the tests), so it is called at k = -s.
    """
    svecs = np.asarray(svecs, dtype=float).reshape(-1, 3)
    return ft_ao.ft_aopair(mol, -svecs)


def lebedev_half(degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Half of a Lebedev grid of the given degree, weights doubled.

    Every quantity averaged here is even in s (M(-s) = M(s)^* for real
    orbitals, so |F|^2, Re(N^* F) and P are), and Lebedev grids are
    centrosymmetric, so one point of each +-pair suffices. Weights sum to 1.
    """
    grid = gen_grid.MakeAngularGrid(gen_grid.LEBEDEV_ORDER[degree])
    x, w = grid[:, :3], grid[:, 3]
    eps = 1e-12
    keep = (x[:, 2] > eps) | (
        (np.abs(x[:, 2]) <= eps)
        & ((x[:, 1] > eps) | ((np.abs(x[:, 1]) <= eps) & (x[:, 0] > eps)))
    )
    if 2 * keep.sum() != len(w):
        raise RuntimeError(f"Lebedev grid of degree {degree} is not centrosymmetric")
    return x[keep], 2.0 * w[keep]


# The Lebedev degree a magnitude starts at is RULE_SLOPE s D + rule_intercept(tol),
# D the molecule's diameter: a fit, scored by degree_rule.py (README.md, "How").
RULE_SLOPE = 0.82


def rule_intercept(tol: float) -> float:
    """17.5 at tol = 1e-6, and 2.5 more for each decade tighter."""
    return 2.5 * (1.0 - np.log10(tol))


def diameter(mol: gto.Mole) -> float:
    """The largest distance between two nuclei, bohr."""
    r = mol.atom_coords()
    return float(np.linalg.norm(r[:, None, :] - r[None, :, :], axis=-1).max())


def start_level(mol: gto.Mole, s: float, tol: float) -> int:
    """The index in LEBEDEV_DEGREES of the grid the rule starts at.

    Never the last one, so that there is a finer grid to compare it with.
    """
    degree = RULE_SLOPE * s * diameter(mol) + rule_intercept(tol)
    level = int(np.searchsorted(LEBEDEV_DEGREES, degree))
    return min(level, len(LEBEDEV_DEGREES) - 2)


def j0(x: np.ndarray) -> np.ndarray:
    """Spherical Bessel j0(x) = sin(x)/x."""
    return np.sinc(np.asarray(x) / np.pi)


# ---------------------------------------------------------------------------
# Targets: a geometry, its orbitals and its states' densities
# ---------------------------------------------------------------------------


@dataclass
class Target:
    """One geometry and the states to scatter from.

    c_occ holds the core then the active MO columns (nao, ncore + nact);
    gammas (nstate, nact, nact) and Gammas (nstate, nact, nact, nact, nact) are
    each state's spin-summed active-space density matrices, already rotated.
    """

    mol: gto.Mole
    c_occ: np.ndarray
    ncore: int
    gammas: np.ndarray
    Gammas: np.ndarray
    labels: list[str] = field(default_factory=list)

    @property
    def nact(self) -> int:
        return self.c_occ.shape[1] - self.ncore

    @property
    def nstate(self) -> int:
        return self.gammas.shape[0]

    @property
    def nelectron(self) -> float:
        return 2.0 * self.ncore + float(np.trace(self.gammas[0]))


def rotate_densities(
    dm1: np.ndarray, dm2: np.ndarray, u: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """gamma^I = sum_JK U_JI U_KI gamma^JK, and the same for Gamma.

    dm1 is (nref, nref, n, n) and dm2 (nref, nref, n, n, n, n) with
    dm[J, K] = <J| ... |K>; u is (nref, nstate).
    """
    g1 = np.einsum("JI,KI,JKtu->Itu", u, u, dm1)
    g2 = np.einsum("JI,KI,JKtuvw->Ituvw", u, u, dm2)
    return g1, g2


def full_rdms(
    ncore: int, gamma: np.ndarray, Gamma: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The spin-summed one- and two-particle density matrices over core+active.

    Only for checks on small systems: the scattering itself never forms them.
    """
    nact = gamma.shape[0]
    n = ncore + nact
    c, a = slice(0, ncore), slice(ncore, n)
    g1 = np.zeros((n, n))
    g1[c, c] = 2.0 * np.eye(ncore)
    g1[a, a] = gamma
    g2 = np.zeros((n, n, n, n))
    g2[a, a, a, a] = Gamma
    # A determinant of doubly occupied core orbitals: core-core and
    # core-active blocks of <p+ r+ s q> from Wick's theorem, spin summed.
    eye = np.eye(ncore)
    g2[c, c, c, c] = 4.0 * np.einsum("pq,rs->pqrs", eye, eye) - 2.0 * np.einsum(
        "ps,rq->pqrs", eye, eye
    )
    g2[c, c, a, a] = 2.0 * np.einsum("pq,rs->pqrs", eye, gamma)
    g2[a, a, c, c] = 2.0 * np.einsum("pq,rs->pqrs", gamma, eye)
    g2[c, a, a, c] = -np.einsum("ps,rq->pqrs", eye, gamma)
    g2[a, c, c, a] = -np.einsum("ps,rq->pqrs", gamma, eye)
    return g1, g2


# ---------------------------------------------------------------------------
# The per-vector terms
# ---------------------------------------------------------------------------


def form_and_pair(
    m: np.ndarray, ncore: int, gammas: np.ndarray, Gammas: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """F(s) and P(s) for every state at every vector, each (nstate, ns).

    m is the occupied block of M in the MO basis, (ns, nocc, nocc), core first.

        F = 2 sum_c M_cc + sum_tu gamma_tu M_tu
        P = |F_c|^2 - 2 sum_cc' |M_cc'|^2
          + 2 Re(F_c F_a^*) - 2 sum_c sum_tu gamma_tu Re(M_ct M_cu^*)
          + sum_tuvw Gamma_tuvw M_tu M_vw^*
    """
    ns = m.shape[0]
    nst, nact = gammas.shape[0], gammas.shape[1]
    nc = ncore
    mcc = m[:, :nc, :nc]
    mct = m[:, :nc, nc:]
    mtu = m[:, nc:, nc:].reshape(ns, nact * nact)

    fc = 2.0 * np.einsum("gcc->g", mcc)
    pcc = np.abs(fc) ** 2 - 2.0 * np.einsum("gcd,gcd->g", mcc, mcc.conj()).real

    g1 = gammas.reshape(nst, nact * nact)
    g2 = Gammas.reshape(nst, nact * nact, nact * nact)
    fa = g1 @ mtu.T  # (nst, ns)
    q = np.einsum("gct,gcu->gtu", mct, mct.conj()).reshape(ns, nact * nact)
    xca = 2.0 * (g1 @ q.T).real
    paa = np.einsum("sxy,gx,gy->sg", g2, mtu, mtu.conj(), optimize=True).real

    f = fc[None, :] + fa
    p = pcc[None, :] + 2.0 * (fc[None, :] * fa.conj()).real - xca + paa
    return f, p


def nuclear_amplitude(mol: gto.Mole, svecs: np.ndarray) -> np.ndarray:
    """N(s) = sum_A Z_A exp(i s.R_A), shape (ns,)."""
    return np.exp(1j * svecs @ mol.atom_coords().T) @ mol.atom_charges()


def nuclear_average(mol: gto.Mole, s: float) -> float:
    """<|N|^2> = sum_AB Z_A Z_B j0(s R_AB), analytically."""
    z = mol.atom_charges().astype(float)
    r = mol.atom_coords()
    d = np.linalg.norm(r[:, None, :] - r[None, :, :], axis=-1)
    return float(z @ j0(s * d) @ z)


def mo_block(target: Target, svecs: np.ndarray) -> np.ndarray:
    """The occupied block of M in the MO basis, (ns, nocc, nocc)."""
    mao = ao_pair_ft(target.mol, svecs)
    return target.c_occ.T @ mao @ target.c_occ


def averages(
    target: Target, s: float, degree: int, max_memory_mb: float = 2000.0
) -> dict[str, np.ndarray]:
    """Orientation averages at one magnitude on one Lebedev grid.

    Returns per-state arrays (nstate,): ``NF`` = <Re N^* F>, ``FF`` = <|F|^2>,
    ``P`` = <P>, ``F`` = <Re F>.
    """
    dirs, weights = lebedev_half(degree)
    svecs = s * dirs
    nao = target.mol.nao
    # The AO block and its half-transformed copy dominate: three of them.
    chunk = max(1, int(max_memory_mb * 1e6 / (3 * 16 * nao * nao)))
    out = {k: np.zeros(target.nstate) for k in ("NF", "FF", "P", "F")}
    for i0 in range(0, len(weights), chunk):
        sv, w = svecs[i0 : i0 + chunk], weights[i0 : i0 + chunk]
        m = mo_block(target, sv)
        f, p = form_and_pair(m, target.ncore, target.gammas, target.Gammas)
        nuc = nuclear_amplitude(target.mol, sv)
        out["NF"] += (nuc.conj()[None, :] * f).real @ w
        out["FF"] += (np.abs(f) ** 2) @ w
        out["P"] += p @ w
        out["F"] += f.real @ w
    return out


def signals_at(
    target: Target, s: float, degree: int, max_memory_mb: float = 2000.0
) -> dict[str, np.ndarray]:
    """Elastic, inelastic and total signal per state at one s and one grid."""
    a = averages(target, s, degree, max_memory_mb)
    nn = nuclear_average(target.mol, s)
    el = nn - 2.0 * a["NF"] + a["FF"]
    inel = target.nelectron + a["P"] - a["FF"]
    return {"el": el, "inel": inel, "tot": el + inel, "F": a["F"]}


@dataclass
class Signal:
    """Signals on a grid of s (bohr^-1); arrays are (nstate, ns)."""

    s: np.ndarray
    el: np.ndarray
    inel: np.ndarray
    tot: np.ndarray
    degree: np.ndarray  # Lebedev degree used at each s; 0 above the cutoff
    ab_initio: np.ndarray  # bool per s
    vectors: np.ndarray  # s vectors evaluated at each s, over every grid tried
    raised: np.ndarray  # bool per s: the first pair of grids disagreed


def scatter(
    target: Target,
    s_grid: np.ndarray,
    tol: float = 1e-6,
    min_degree: int | None = None,
    max_memory_mb: float = 2000.0,
    ab_initio_max_s: float | None = None,
    iam_fallback: dict[str, np.ndarray] | None = None,
    log=None,
) -> Signal:
    """The signal on an ascending grid of s, on Lebedev grids that grow with s.

    At each s two neighbouring grids are compared; when every state's elastic
    and inelastic signal agree to tol * I_tot the finer value is taken, and
    otherwise the degree is raised until a pair agrees. Each s starts at
    start_level's degree, from the geometry alone. With min_degree the first s
    starts there instead, and each later one from the degree before it. Above
    ab_initio_max_s (bohr^-1) the independent-atom signal iam_fallback
    stands in, and the point is flagged.
    """
    s_grid = np.asarray(s_grid, dtype=float)
    ns, nst = len(s_grid), target.nstate
    el, inel = np.zeros((nst, ns)), np.zeros((nst, ns))
    degree = np.zeros(ns, dtype=int)
    ab = np.ones(ns, dtype=bool)
    vectors = np.zeros(ns, dtype=int)
    raised = np.zeros(ns, dtype=bool)
    level = 0 if min_degree is None else LEBEDEV_DEGREES.index(min_degree)

    def grid_signals(i, level):
        degree = LEBEDEV_DEGREES[level]
        vectors[i] += gen_grid.LEBEDEV_ORDER[degree] // 2
        return signals_at(target, s_grid[i], degree, max_memory_mb)

    for i, s in enumerate(s_grid):
        if ab_initio_max_s is not None and s > ab_initio_max_s:
            ab[i] = False
            if iam_fallback is None:
                el[:, i] = inel[:, i] = np.nan
            else:
                el[:, i] = iam_fallback["el"][i]
                inel[:, i] = iam_fallback["inel"][i]
            continue
        if min_degree is None:
            level = start_level(target.mol, s, tol)
        coarse = grid_signals(i, level)
        while True:
            if level + 1 >= len(LEBEDEV_DEGREES):
                fine = coarse
                print(
                    f"warning: s = {s:.4f} bohr^-1 not converged at the "
                    f"largest Lebedev degree {LEBEDEV_DEGREES[level]}",
                    file=sys.stderr,
                )
                break
            fine = grid_signals(i, level + 1)
            scale = tol * np.abs(fine["tot"]).max()
            diff = max(
                np.abs(fine["el"] - coarse["el"]).max(),
                np.abs(fine["inel"] - coarse["inel"]).max(),
            )
            if diff <= scale:
                break
            level += 1
            raised[i] = True
            coarse = fine
        el[:, i], inel[:, i] = fine["el"], fine["inel"]
        degree[i] = LEBEDEV_DEGREES[min(level + 1, len(LEBEDEV_DEGREES) - 1)]
        if log is not None:
            log(f"  s = {s / BOHR:7.4f} 1/A  Lebedev degree {degree[i]}")
    return Signal(s_grid, el, inel, el + inel, degree, ab, vectors, raised)


# ---------------------------------------------------------------------------
# Independent-atom model
# ---------------------------------------------------------------------------


# 2S of each element's ground term (Hund's rules), H to Kr.
GROUND_SPIN = dict(
    zip(
        range(1, 37),
        [
            1,
            0,
            1,
            0,
            1,
            2,
            3,
            2,
            1,
            0,
            1,
            0,
            1,
            2,
            3,
            2,
            1,
            0,
            1,
            0,
            1,
            2,
            3,
            6,
            5,
            4,
            3,
            2,
            1,
            0,
            1,
            2,
            3,
            2,
            1,
            0,
        ],
        strict=True,
    )
)


def spherical_average(atom: gto.Mole, d: np.ndarray) -> np.ndarray:
    """The rotational average of a one-centre density matrix.

    In real spherical harmonics each shell's 2l+1 components carry an
    irreducible representation of SO(3), so by Schur's orthogonality the
    average keeps only blocks between functions of the same l, and replaces
    each by its trace over m on the diagonal: D_bar[(a l m), (b l m')] =
    delta_mm' / (2l+1) sum_m D[(a l m), (b l m)].
    """
    if atom.cart:
        raise ValueError("spherical_average needs a spherical basis")
    starts = []  # (l, first AO) of every contracted function
    for ib in range(atom.nbas):
        ang, nctr = atom.bas_angular(ib), atom.bas_nctr(ib)
        a0 = atom.ao_loc_nr()[ib]
        starts += [(ang, a0 + k * (2 * ang + 1)) for k in range(nctr)]
    out = np.zeros_like(d)
    for la, a in starts:
        for lb, b in starts:
            if la != lb:
                continue
            n = 2 * la + 1
            tr = np.trace(d[a : a + n, b : b + n]) / n
            out[a : a + n, b : b + n] = tr * np.eye(n)
    return out


def atomic_densities(
    mol: gto.Mole,
) -> dict[str, tuple[gto.Mole, np.ndarray, np.ndarray, np.ndarray]]:
    """Each element's free-atom UHF density in mol's basis.

    The atom is the UHF of its ground term's 2S (GROUND_SPIN), not PySCF's
    spherically averaged atom_hf, whose fractional-occupation orbitals are
    too diffuse for a form factor (carbon's <r^2> 11% too large). Returns
    symbol -> (atom, D_alpha, D_beta, D_bar), D_bar the rotational average
    of D_alpha + D_beta.
    """
    from pyscf import scf

    out = {}
    for ia in range(mol.natm):
        symb = mol.atom_pure_symbol(ia)
        if symb in out:
            continue
        z = gto.charge(symb)
        atom = gto.M(
            atom=[[symb, (0.0, 0.0, 0.0)]],
            basis={symb: mol._basis[mol.atom_symbol(ia)]},
            spin=GROUND_SPIN[z],
            cart=mol.cart,
            verbose=0,
        )
        mf = scf.UHF(atom).run(conv_tol=1e-10)
        if not mf.converged:
            mf = mf.newton().run(mf.mo_coeff, mf.mo_occ)
        da, db = mf.make_rdm1()
        out[symb] = (atom, da, db, spherical_average(atom, da + db))
    return out


def atomic_factors(
    mol: gto.Mole, s_grid: np.ndarray, degree: int = 17
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each element's X-ray form factor F_A(s) and inelastic factor S_A(s).

    F_A = <Tr(D_bar M)>, the rotationally averaged density's, and S_A = N_A -
    <sum_sigma Tr(D_s M D_s M^+)>, the UHF determinant's own (Waller-Hartree),
    averaged over directions; through the same integrals as the molecule.
    """
    dirs, weights = lebedev_half(degree)
    out = {}
    for symb, (atom, da, db, dbar) in atomic_densities(mol).items():
        ne = float(atom.nelectron)
        f = np.zeros(len(s_grid))
        x = np.zeros(len(s_grid))
        for i, s in enumerate(s_grid):
            m = ao_pair_ft(atom, s * dirs)
            f[i] = np.einsum("uv,gvu->g", dbar, m).real @ weights
            xs = sum(
                np.einsum("uv,gvw,wx,gux->g", ds, m, ds, m.conj(), optimize=True).real
                for ds in (da, db)
            )
            x[i] = xs @ weights
        out[symb] = (f, ne - x)
    return out


def iam(mol: gto.Mole, s_grid: np.ndarray) -> dict[str, np.ndarray]:
    """I_IAM = sum_AB f_A f_B j0(s R_AB) + sum_A S_A, f_A = F_A - Z_A."""
    s_grid = np.asarray(s_grid, dtype=float)
    fac = atomic_factors(mol, s_grid)
    symbs = [mol.atom_pure_symbol(i) for i in range(mol.natm)]
    z = mol.atom_charges().astype(float)
    f = np.array([fac[sy][0] for sy in symbs]) - z[:, None]  # (natm, ns)
    r = mol.atom_coords()
    d = np.linalg.norm(r[:, None, :] - r[None, :, :], axis=-1)
    el = np.einsum("as,bs,abs->s", f, f, j0(d[:, :, None] * s_grid[None, None, :]))
    inel = np.sum([fac[sy][1] for sy in symbs], axis=0)
    return {"el": el, "inel": inel, "tot": el + inel}


# X-ray form factors of International Tables for Crystallography Vol. C,
# Table 6.1.1.4 (Cromer-Mann fits to relativistic HF), f(q) = sum a_i
# exp(-b_i q^2) + c with q = sin(theta)/lambda = s / (4 pi), s in 1/A.
CROMER_MANN = {
    "He": ((0.8734, 0.6309, 0.3112, 0.178), (9.1037, 3.3568, 22.9276, 0.9821), 0.0064),
    "C": ((2.31, 1.02, 1.5886, 0.865), (20.8439, 10.2075, 0.5687, 51.6512), 0.2156),
    "O": ((3.0485, 2.2868, 1.5463, 0.867), (13.2771, 5.7011, 0.3239, 32.9089), 0.2508),
}


def cromer_mann(symbol: str, s_inv_angstrom: np.ndarray) -> np.ndarray:
    """The tabulated X-ray form factor at s in 1/A (s = 4 pi sin(theta/2)/lambda)."""
    a, b, c = CROMER_MANN[symbol]
    q2 = (np.asarray(s_inv_angstrom) / (4 * np.pi)) ** 2
    return sum(ai * np.exp(-bi * q2) for ai, bi in zip(a, b, strict=True)) + c


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def bse_basis(path: Path, symbols: set[str]) -> dict:
    """A BSE JSON basis file as PySCF's basis dict, for the given elements."""
    doc = json.loads(Path(path).read_text())
    basis = {}
    for zstr, el in doc["elements"].items():
        symb = ELEMENTS[int(zstr)]
        if symb not in symbols:
            continue
        shells = []
        for sh in el["electron_shells"]:
            if sh["function_type"] == "gto_cartesian":
                raise ValueError(f"{path}: Cartesian shell for {symb}; use 5D sets")
            exps = [float(e) for e in sh["exponents"]]
            coefs = [[float(c) for c in row] for row in sh["coefficients"]]
            ams = sh["angular_momentum"]
            if len(ams) == 1:
                rows = [[e] + [row[i] for row in coefs] for i, e in enumerate(exps)]
                shells.append([ams[0], *rows])
            else:  # an sp shell: one coefficient row per l
                for k, ang in enumerate(ams):
                    rows = [[e, coefs[k][i]] for i, e in enumerate(exps)]
                    shells.append([ang, *rows])
        basis[symb] = shells
    missing = symbols - set(basis)
    if missing:
        raise ValueError(f"{path} carries no {sorted(missing)}")
    return basis


def build_mol(cfg: dict, base: Path) -> gto.Mole:
    """The molecule an input file describes."""
    atoms = [[a[0], tuple(a[1])] for a in cfg["atoms"]]
    basis = cfg["basis"]
    path = base / basis
    if basis.endswith(".json") and path.is_file():
        basis = bse_basis(path, {gto.mole._std_symbol(a[0]) for a in atoms})
    return gto.M(
        atom=atoms,
        unit=cfg.get("unit", "angstrom"),
        basis=basis,
        charge=cfg.get("charge", 0),
        spin=cfg.get("spin", 0),
        verbose=0,
    )


def load_target(path: str | Path) -> Target:
    """A Target from an input JSON and the .npy files it names."""
    path = Path(path)
    cfg = json.loads(path.read_text())
    base = path.parent
    mol = build_mol(cfg, base)
    ncore, nact = cfg["ncore"], cfg["nact"]
    c = np.load(base / cfg["mo_coeff"])
    dm1 = np.load(base / cfg["dm1"])
    dm2 = np.load(base / cfg["dm2"])
    u = np.load(base / cfg["rotation"]) if cfg.get("rotation") else np.eye(len(dm1))
    g1, g2 = rotate_densities(dm1, dm2, u)
    labels = cfg.get("labels") or [f"state{i}" for i in range(g1.shape[0])]
    return Target(mol, c[:, : ncore + nact].copy(), ncore, g1, g2, labels)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Orientation-averaged electron scattering, elastic and "
        "inelastic, from a multireference density, with dI/I and the "
        "independent-atom model beside it."
    )
    ap.add_argument("input", help="input JSON (driver.py writes one)")
    ap.add_argument("--s-min", type=float, default=0.3, help="1/A (default 0.3)")
    ap.add_argument("--s-max", type=float, default=10.0, help="1/A (default 10)")
    ap.add_argument("--n-s", type=int, default=50, help="magnitudes (default 50)")
    ap.add_argument(
        "--ab-initio-max-s",
        type=float,
        default=None,
        help="1/A; above it the independent-atom signal stands in for the "
        "ab initio one, and the row is flagged (default: no cutoff)",
    )
    ap.add_argument("--ref", default=None, help="reference input (default: input)")
    ap.add_argument("--ref-state", type=int, default=0, help="reference state index")
    ap.add_argument(
        "--fraction",
        type=float,
        default=0.01,
        help="excitation fraction for the scaled dI/I (default 0.01)",
    )
    ap.add_argument("--tol", type=float, default=1e-6, help="quadrature tolerance")
    ap.add_argument(
        "--min-degree",
        type=int,
        default=None,
        choices=LEBEDEV_DEGREES,
        metavar="DEGREE",
        help="Lebedev degree the first magnitude starts at, each later one "
        "starting from the degree before it (default: every magnitude starts "
        "at the degree the geometry sets)",
    )
    ap.add_argument("--max-memory", type=float, default=2000.0, help="MB per chunk")
    ap.add_argument("-o", "--out", default="scattering", help="output stem")
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args(argv)

    log = None if args.quiet else (lambda msg: print(msg, flush=True))
    t0 = time.perf_counter()
    s_ang = np.linspace(args.s_min, args.s_max, args.n_s)
    s = s_ang * BOHR
    cut = None if args.ab_initio_max_s is None else args.ab_initio_max_s * BOHR

    def run(path):
        tgt = load_target(path)
        model = iam(tgt.mol, s)
        if log:
            log(
                f"{path}: {tgt.mol.nao} AOs, {tgt.ncore} core, {tgt.nact} active, "
                f"{tgt.nstate} states"
            )
        sig = scatter(
            tgt, s, args.tol, args.min_degree, args.max_memory, cut, model, log
        )
        return tgt, sig, model

    tgt, sig, model = run(args.input)
    if args.ref is None or Path(args.ref).resolve() == Path(args.input).resolve():
        ref_sig, ref_model = sig, model
    else:
        _, ref_sig, ref_model = run(args.ref)
    ref = ref_sig.tot[args.ref_state]
    d_ab = (sig.tot - ref[None, :]) / ref[None, :]
    d_iam = (model["tot"] - ref_model["tot"]) / ref_model["tot"]

    cols = {
        "s_inv_angstrom": s_ang,
        "ab_initio": sig.ab_initio.astype(int),
        "lebedev_degree": sig.degree,
        "iam_el": model["el"],
        "iam_inel": model["inel"],
        "iam_tot": model["tot"],
        "dI_over_I_iam": d_iam,
        "dI_over_I_iam_scaled": args.fraction * d_iam,
    }
    for k, lab in enumerate(tgt.labels):
        cols[f"{lab}_el"] = sig.el[k]
        cols[f"{lab}_inel"] = sig.inel[k]
        cols[f"{lab}_tot"] = sig.tot[k]
        cols[f"{lab}_dI_over_I"] = d_ab[k]
        cols[f"{lab}_dI_over_I_scaled"] = args.fraction * d_ab[k]
    np.savez(args.out + ".npz", fraction=args.fraction, **cols)
    names = list(cols)
    table = np.column_stack([np.asarray(cols[n], dtype=float) for n in names])
    header = (
        f"Rutherford units; reference {args.ref or args.input} state "
        f"{args.ref_state}; fraction {args.fraction}\n" + ",".join(names)
    )
    np.savetxt(args.out + ".csv", table, delimiter=",", header=header, fmt="%.10g")
    wall = time.perf_counter() - t0
    print(
        f"wrote {args.out}.npz and {args.out}.csv; wall {wall:.1f} s, "
        f"peak RSS {_peak_rss_mib():.0f} MiB; Lebedev degrees "
        f"{sig.degree.min()}-{sig.degree.max()}, {sig.vectors.sum()} s vectors, "
        f"degree raised at {sig.raised.sum()} of {args.n_s} magnitudes"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
