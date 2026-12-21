"""The EOM-CCSD oscillator strengths' generated references, which PySCF's
EOM-CCSD does not give, written to eom_ccsd_transition.json (#3482).
Generated once and committed; `tests/pytest/test_eom_ccsd_transition_reference.py`
guards it. Its reader is `fb-steps`' `eom_transition` chain case (#3491).

The route is the definition, with nothing of `docs/eom_ccsd.md`'s
equations in it: the similarity-transformed Hamiltonian as a dense matrix
over determinants. Per case:

- the DF-RHF (`conv_tol` 1e-12 Eh, `conv_tol_grad` 1e-10) over this tree's
  orbital and fitting sets (`tools/emit/scf_reference.py`'s
  `pyscf_basis`), and `ccsd_reference.py`'s `RCCSD` over **the same fit**
  (`ccsd`, `fitted_eris`), converged to an energy change under 1e-11 Eh
  and an amplitude update's norm under 1e-10;
- the Ms = 0 determinant space of every orbital (PySCF's `fci` strings),
  the spin-summed `E_pq = Σ_σ a†_pσ a_qσ` as dense matrices from the
  strings' link tables, `H = Σ h_pq E_pq + ½ Σ (pq|rs) (E_pq E_rs −
  δ_qr E_ps) + E_nuc` over the fitted (pq|rs), held to PySCF's own
  `contract_2e` of the same integrals (`HAMILTONIAN_BAR`);
- `T = Σ t_i^a E_ai + ½ Σ t_ij^ab E_ai E_bj` over the active orbitals,
  `H̄ = e^{−T} H e^{T}` and `μ̄_x = e^{−T} μ_x e^{T}` (`e^{T}` the series,
  T nilpotent), `μ_x = −Σ d^x_pq E_pq` the electrons' dipole at the
  coordinate origin (`int1e_r` in the SCF's orbitals; the nuclei's is a
  constant, which no transition moment sees);
- both projected on P, the reference, singles and doubles, every frozen
  core doubly occupied, then on P's singlets (the null space of S², with
  which H̄ and μ̄ commute: T is spin-free);
- that block's right and left eigenvectors (`scipy.linalg.eig`): the
  ground state's right vector is the reference itself, which the
  amplitudes' residual `‖P H̄ |0⟩ − E_cc |0⟩‖` holds (`RESIDUAL_BAR`), its
  eigenvalue `E_cc` the SCF's plus the CCSD's within `GROUND_BAR`; its left
  vector `⟨0|(1+Λ)` at a unit reference component; each excited root's
  `L_k` scaled to `L_k·R_k = 1`; `M_0k = ⟨0|(1+Λ) μ̄ R_k⟩`,
  `M_k0 = ⟨L_k μ̄|0⟩`, `f = (2/3) ω Σ_x M_0k M_k0`.

The cases (the bars are the issue's acceptance):

- `h2o_sto3g_fc`: `scf_reference.py`'s `WATER` (bohr) in STO-3G over
  cc-pVDZ-JKFIT, the tree's STO-3G runs' fitting set, its 1s core frozen;
  441 determinants, 93 of them in P, 45 singlets. Its ω are held to PySCF's
  `EOMEESinglet` on the same integrals (Davidson at 1e-10) within 1e-8 Eh.
- `h2_ccpvdz`: H2 at 1.4 bohr along z in cc-pVDZ over cc-pVDZ-JKFIT, where
  EOM-CCSD is FCI: P is the whole space. Its ω and f are held to the FCI
  (`fci.direct_spin0`, `conv_tol` 1e-14) on the same h and fitted
  integrals, the strengths from `trans_rdm1`, within 1e-9 Eh and 1e-8:
  both are exact diagonalisations of one matrix, and the bound is the
  amplitudes' 1e-11 through the eigenvectors. 100 determinants, 55
  singlets.

A degenerate group's f is split among its roots as a basis of the group
chooses, which rounding does: its sum is compared, and is to be read. Each
group's left vectors are made biorthogonal to its right ones first, so the
sum is the trace over the group. Neither case's lowest four roots hold a
group of more than one, and no group straddles the fourth root (asserted).

Per case the file carries the inputs (`atoms` in bohr, `basis`,
`aux_basis`, `charge`, `frozen`, the counts), the `config` the chain case
sets (`[ccsd]`, `[eom]`, `[ccsd_lambda]`), the SCF and CCSD energies, and
per root `omega` (Eh), `m0k`, `mk0` (atomic units, x y z), `strength`;
`groups`, the roots' runs whose ω agree within `DEGENERATE` Eh, each with
its summed `strength`; `found`, each check's deviation, under `bars`. The
dipoles' origin is the coordinate origin. Beside the cases, `inputs` holds
the SHA-256 of each file read, which the guard recomputes.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=6 uv run --frozen --group tools python \\
        cc/gpu/tests/data/eom_ccsd_transition_reference.py [--case NAME]

some 7 s; `--case` runs one case and writes nothing. Every check is
asserted before anything is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tools" / "emit"))
# `ccsd_reference.py`, beside this script.
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pyscf  # noqa: E402
import scipy.linalg  # noqa: E402
from ccsd_reference import ENERGY_TOL, ccsd, fitted_eris  # noqa: E402
from pyscf import fci, gto, scf  # noqa: E402
from pyscf.cc import eom_rccsd  # noqa: E402
from pyscf.fci import cistring  # noqa: E402
from scf_reference import WATER, pyscf_basis  # noqa: E402

OUT = HERE / "eom_ccsd_transition.json"

# The orbital set's file, the fitting set's name and file (from
# `data/basis/`).
BASES = {
    "sto-3g": ("sto-3g.json", "cc-pvdz-jkfit", "../aux_basis/cc-pVDZ-JKFIT.json"),
    "cc-pvdz": ("cc-pVDZ.json", "cc-pvdz-jkfit", "../aux_basis/cc-pVDZ-JKFIT.json"),
}
H2 = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.4))]

ROOTS = 4
# `[ccsd] amplitude_tolerance`, and the amplitudes' stop here.
AMPLITUDE_TOL = 1e-10
# The chain case's `[eom] tolerance` and `[ccsd_lambda] tolerance` (#3491).
EOM_TOLERANCE = 1e-9
LAMBDA_TOLERANCE = 1e-10
# PySCF's Davidson stop, the change of each ω between iterations, Eh.
DAVIDSON_TOL = 1e-10
# Roots whose ω agree within this, Eh, are one degenerate group.
DEGENERATE = 1e-6

# The bars.
# The two Hamiltonians are one sum of (n_orb²)² products in another order.
HAMILTONIAN_BAR = 1e-10
# The amplitudes' update under 1e-10 leaves a residual of the same order
# over the denominators (≥ 0.5 Eh here).
RESIDUAL_BAR = 1e-8
# ⟨0|H̄|0⟩ against PySCF's E_scf + E_corr: one energy, two sums.
GROUND_BAR = 1e-10
OMEGA_PYSCF_BAR = 1e-8  # Eh, against PySCF's Davidson at 1e-10
OMEGA_FCI_BAR = 1e-9  # Eh: both exact; the amplitudes' 1e-11 through ω
STRENGTH_FCI_BAR = 1e-8  # the same through the eigenvectors
# `L_k·R_l − δ_kl` over the roots: the eigenvectors' rounding.
BIORTHOGONAL_BAR = 1e-10
# An eigenvalue's imaginary part, relative: the singlet block's roots are
# real.
IMAGINARY_BAR = 1e-10

CASES = [
    {
        "name": "h2o_sto3g_fc",
        "atoms": WATER,
        "basis": "sto-3g",
        "charge": 0,
        "frozen": 1,
        "frozen_core": True,
        "check": "pyscf",
    },
    {
        "name": "h2_ccpvdz",
        "atoms": H2,
        "basis": "cc-pvdz",
        "charge": 0,
        "frozen": 0,
        "frozen_core": False,
        "check": "fci",
    },
]


def inputs() -> dict:
    """The SHA-256 of every file the cases read, by its path from the
    checkout root."""
    paths = set()
    for case in CASES:
        orbital_file, _, aux_file = BASES[case["basis"]]
        for name in (orbital_file, aux_file):
            paths.add((ROOT / "data" / "basis" / name).resolve())
    return {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(paths)
    }


def rhf(case: dict):
    """The case's DF-RHF over the tree's sets."""
    orbital_file, _, aux_file = BASES[case["basis"]]
    symbols = {symbol for symbol, _ in case["atoms"]}
    mol = gto.M(
        atom=case["atoms"],
        unit="Bohr",
        basis=pyscf_basis(orbital_file, symbols),
        charge=case["charge"],
        cart=False,
        verbose=0,
    )
    mf = scf.RHF(mol).density_fit(auxbasis=pyscf_basis(aux_file, symbols))
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged, case["name"]
    return mf


# ---------------------------------------------------------------------------
# The determinant space


class Space:
    """The Ms = 0 determinants of `n` orbitals and `m` electrons a spin,
    index `ia * nb + ib` as PySCF's `fci` lays a vector out."""

    def __init__(self, n: int, m: int):
        self.n, self.m = n, m
        self.strings = cistring.gen_strings4orblist(range(n), m)
        self.ns = self.strings.size
        self.dim = self.ns * self.ns
        link = cistring.gen_linkstr_index(range(n), m)
        # One spin's a†_p a_q, `ns × ns`.
        one = np.zeros((n, n, self.ns, self.ns))
        for s0, row in enumerate(link):
            for p, q, s1, sign in row:
                one[p, q, s1, s0] += sign
        eye = np.eye(self.ns)
        self.e = np.array(
            [
                [np.kron(one[p, q], eye) + np.kron(eye, one[p, q]) for q in range(n)]
                for p in range(n)
            ]
        )
        self.reference = int(cistring.str2addr(n, m, (1 << m) - 1)) * (self.ns + 1)

    def holes(self, nf: int) -> tuple[np.ndarray, np.ndarray]:
        """Per determinant, its excitation level (the electrons outside the
        reference's occupied orbitals, both spins) and whether the lowest
        `nf` orbitals are doubly occupied."""
        occupied = (1 << self.m) - 1
        core = (1 << nf) - 1
        level = np.array([bin(int(s) & ~occupied).count("1") for s in self.strings])
        full = np.array([(int(s) & core) == core for s in self.strings])
        return (level[:, None] + level[None, :]).ravel(), (
            full[:, None] & full[None, :]
        ).ravel()

    def one_body(self, h: np.ndarray) -> np.ndarray:
        return np.einsum("pq,pqxy->xy", h, self.e, optimize=True)

    def hamiltonian(self, h: np.ndarray, eri: np.ndarray, e_nuc: float):
        """`Σ h_pq E_pq + ½ Σ (pq|rs) (E_pq E_rs − δ_qr E_ps) + E_nuc`."""
        n = self.n
        e = self.e.reshape(n * n, self.dim, self.dim)
        w = eri.reshape(n * n, n * n)
        x = np.einsum("PR,Pxy->Rxy", w, e, optimize=True)
        two = 0.5 * np.einsum("Rxy,Ryz->xz", x, e, optimize=True)
        k = np.einsum("pqqs->ps", eri)
        return self.one_body(h - 0.5 * k) + two + e_nuc * np.eye(self.dim)


def exponential(t: np.ndarray, sign: float) -> np.ndarray:
    """`e^{sign T}` by its series, T nilpotent."""
    out = np.eye(t.shape[0])
    term = np.eye(t.shape[0])
    for k in range(1, t.shape[0] + 1):
        term = sign * term @ t / k
        if not np.any(term):
            return out
        out = out + term
    raise AssertionError("T is not nilpotent")


def cluster(sp: Space, t1, t2, nf: int, nocc: int) -> np.ndarray:
    """`T = Σ t_i^a E_ai + ½ Σ t_ij^ab E_ai E_bj` over the active orbitals."""
    o, v = t1.shape
    occ = np.arange(nf, nocc)
    vir = np.arange(nocc, nocc + v)
    e_vo = sp.e[np.ix_(vir, occ)].transpose(1, 0, 2, 3)  # (i, a, x, y)
    t = np.einsum("ia,iaxy->xy", t1, e_vo, optimize=True)
    flat = e_vo.reshape(o * v, sp.dim, sp.dim)
    w = t2.transpose(0, 2, 1, 3).reshape(o * v, o * v)  # (ia), (jb)
    right = np.einsum("PR,Rxy->Pxy", w, flat, optimize=True)
    return t + 0.5 * np.einsum("Pxy,Pyz->xz", flat, right, optimize=True)


def spin_squared(sp: Space) -> np.ndarray:
    """S² over the space, column by column (PySCF's `contract_ss`)."""
    out = np.empty((sp.dim, sp.dim))
    for col in range(sp.dim):
        x = np.zeros(sp.dim)
        x[col] = 1.0
        out[:, col] = fci.spin_op.contract_ss(
            x.reshape(sp.ns, sp.ns), sp.n, (sp.m, sp.m)
        ).ravel()
    return out


# ---------------------------------------------------------------------------
# The case


def dipoles(mf) -> list:
    """The electrons' dipole matrices in the SCF's orbitals at the
    coordinate origin, `−r`."""
    r = mf.mol.intor("int1e_r")
    c = mf.mo_coeff
    return [-(c.T @ r[x] @ c) for x in range(3)]


def groups(values: list) -> list:
    """Runs of consecutive ω within `DEGENERATE`: degenerate roots."""
    out = [[0]]
    for k in range(1, len(values)):
        if values[k] - values[k - 1] < DEGENERATE:
            out[-1].append(k)
        else:
            out.append([k])
    return out


def pyscf_eom(mycc, eris) -> list:
    """PySCF's `EOMEESinglet` over the fitted integrals, the lowest roots."""
    mycc.ao2mo = lambda *_, **__: eris
    solver = eom_rccsd.EOMEESinglet(mycc)
    solver.conv_tol = DAVIDSON_TOL
    solver.max_cycle = 200
    solver.verbose = 0
    omega, _ = solver.kernel(nroots=ROOTS, eris=eris)
    assert all(solver.converged), "PySCF's EOM-EE did not converge"
    return sorted(float(w) for w in omega)


def fci_singlets(h, eri, n: int, count: int) -> list:
    """The two-electron FCI's lowest `count` singlet excitations: ω and
    `(2/3) ω Σ_x ⟨0|μ_x|k⟩²`, with `dipole` applied by the caller."""
    solver = fci.direct_spin0.FCI()
    solver.conv_tol = 1e-14
    solver.nroots = count + 1
    e, ci = solver.kernel(h, eri, n, (1, 1))
    return [
        (float(e[k] - e[0]), fci.direct_spin0.trans_rdm1(ci[0], ci[k], n, (1, 1)))
        for k in range(1, count + 1)
    ]


def reference(case: dict) -> dict:
    name, nf = case["name"], case["frozen"]
    mf = rhf(case)
    mycc, convergence = ccsd(mf, nf, ENERGY_TOL, AMPLITUDE_TOL)
    eris = fitted_eris(mycc)
    c = mf.mo_coeff
    n = c.shape[1]
    nocc = mf.mol.nelectron // 2
    # The fitted (pq|rs) over every orbital, and h = Cᵀ h_core C.
    b = np.concatenate(
        [
            np.einsum("Lpq,pi,qj->Lij", pyscf.lib.unpack_tril(x), c, c, optimize=True)
            for x in mf.with_df.loop()
        ]
    )
    eri = np.einsum("Qpq,Qrs->pqrs", b, b, optimize=True)
    h = c.T @ mf.get_hcore() @ c
    e_nuc = float(mf.energy_nuc())
    found = {}

    sp = Space(n, nocc)
    ham = sp.hamiltonian(h, eri, e_nuc)
    theirs = np.empty_like(ham)
    h2e = fci.direct_spin1.absorb_h1e(h, eri, n, (nocc, nocc), 0.5)
    for col in range(sp.dim):
        x = np.zeros(sp.dim)
        x[col] = 1.0
        theirs[:, col] = fci.direct_spin1.contract_2e(
            h2e, x.reshape(sp.ns, sp.ns), n, (nocc, nocc)
        ).ravel()
    found["hamiltonian"] = float(np.max(np.abs(ham - theirs - e_nuc * np.eye(sp.dim))))

    t = cluster(sp, mycc.t1, mycc.t2, nf, nocc)
    up, down = exponential(t, 1.0), exponential(t, -1.0)
    hbar = down @ ham @ up
    mus = [down @ sp.one_body(d) @ up for d in dipoles(mf)]

    level, core = sp.holes(nf)
    keep = np.flatnonzero((level <= 2) & core)
    ref = int(np.flatnonzero(keep == sp.reference)[0])
    p_hbar = hbar[np.ix_(keep, keep)]
    p_mus = [m[np.ix_(keep, keep)] for m in mus]
    e_cc = float(mf.e_tot + mycc.e_corr)
    column = p_hbar[:, ref].copy()
    found["ground"] = float(abs(column[ref] - e_cc))
    column[ref] = 0.0
    found["residual"] = float(np.linalg.norm(column))

    s2 = spin_squared(sp)[np.ix_(keep, keep)]
    values, vectors = np.linalg.eigh(s2)
    u = vectors[:, values < 0.5]
    assert np.all((values < 1e-8) | (values > 1.5)), "S² is not integral"
    block = u.T @ p_hbar @ u
    w, vl, vr = scipy.linalg.eig(block, left=True, right=True)
    assert np.all(np.abs(w.imag) <= IMAGINARY_BAR * np.abs(w.real)), name
    w = w.real
    order = np.argsort(w)
    g = order[0]
    assert abs(w[g] - e_cc) < 1e-8, (name, w[g], e_cc)
    # The ground state's left vector ⟨0|(1+Λ), its reference component 1.
    left0 = u @ vl[:, g].real
    left0 = left0 / left0[ref]
    zero = np.zeros(keep.size)
    zero[ref] = 1.0

    excited = order[1 : ROOTS + 1]
    omegas = [float(w[k] - w[g]) for k in excited]
    rights = u @ vr[:, excited].real
    lefts = u @ vl[:, excited].real
    # Each degenerate group's left vectors made biorthogonal to its right
    # ones, `Lᵀ R = 1` over the group: LAPACK's are only within an eigenvalue.
    for grp in groups(omegas):
        overlap = lefts[:, grp].T @ rights[:, grp]
        lefts[:, grp] = lefts[:, grp] @ np.linalg.inv(overlap).T
    found["biorthogonal"] = float(np.max(np.abs(lefts.T @ rights - np.eye(ROOTS))))
    roots = []
    for k, omega in enumerate(omegas):
        m0k = [float(left0 @ m @ rights[:, k]) for m in p_mus]
        mk0 = [float(lefts[:, k] @ m @ zero) for m in p_mus]
        f = 2.0 / 3.0 * omega * sum(a * b for a, b in zip(m0k, mk0, strict=True))
        roots.append({"omega": omega, "m0k": m0k, "mk0": mk0, "strength": f})
    omegas = [r["omega"] for r in roots]
    # A degenerate group the root count cuts in two has no defined sum.
    assert w[order[ROOTS + 1]] - w[order[ROOTS]] >= DEGENERATE, name
    bunches = [
        {"roots": grp, "strength": float(sum(roots[k]["strength"] for k in grp))}
        for grp in groups(omegas)
    ]
    bars = {
        "hamiltonian": HAMILTONIAN_BAR,
        "residual": RESIDUAL_BAR,
        "ground": GROUND_BAR,
        "biorthogonal": BIORTHOGONAL_BAR,
    }
    record = {"dimension": int(sp.dim), "p_dimension": int(keep.size)}
    record["singlet_dimension"] = int(u.shape[1])

    if case["check"] == "pyscf":
        theirs_omega = pyscf_eom(mycc, eris)
        found["omega_against_pyscf"] = float(
            max(abs(a - b) for a, b in zip(omegas, theirs_omega, strict=True))
        )
        record["pyscf_omega"] = theirs_omega
        bars["omega_against_pyscf"] = OMEGA_PYSCF_BAR
    else:
        assert keep.size == sp.dim, "two electrons: P is the whole space"
        exact = fci_singlets(h, eri, n, ROOTS + 1)
        fw = [x for x, _ in exact]
        mu = dipoles(mf)
        fs = [
            2.0 / 3.0 * x * sum(float(np.sum(dm * m)) ** 2 for m in mu)
            for x, dm in exact
        ]
        assert fw[ROOTS] - fw[ROOTS - 1] >= DEGENERATE, name
        found["omega_against_fci"] = float(
            max(abs(a - b) for a, b in zip(omegas, fw, strict=False))
        )
        found["strength_against_fci"] = float(
            max(abs(bn["strength"] - sum(fs[k] for k in bn["roots"])) for bn in bunches)
        )
        record["fci"] = {"omega": fw[:ROOTS], "strength": fs[:ROOTS]}
        bars["omega_against_fci"] = OMEGA_FCI_BAR
        bars["strength_against_fci"] = STRENGTH_FCI_BAR
    for key, bar in bars.items():
        assert found[key] < bar, (name, key, found[key], bar)

    _, aux_name, _ = BASES[case["basis"]]
    return {
        "name": name,
        "atoms": [{"symbol": s, "coord": list(x)} for s, x in case["atoms"]],
        "basis": case["basis"],
        "aux_basis": aux_name,
        "charge": case["charge"],
        "frozen": nf,
        "nao": int(mf.mol.nao),
        "naux": int(mf.with_df.get_naoaux()),
        "nocc": int(mycc.nocc),
        "nvir": int(mycc.nmo - mycc.nocc),
        "config": {
            "ccsd": {
                "frozen_core": case["frozen_core"],
                "amplitude_tolerance": AMPLITUDE_TOL,
            },
            "eom": {"roots": ROOTS, "tolerance": EOM_TOLERANCE, "properties": True},
            "ccsd_lambda": {"tolerance": LAMBDA_TOLERANCE},
        },
        "scf_energy": float(mf.e_tot),
        "e_corr": float(mycc.e_corr),
        "e_total": e_cc,
        "ccsd_convergence": convergence,
        **record,
        "roots": roots,
        "groups": bunches,
        "found": found,
        "bars": bars,
    }


def timed(case: dict) -> dict:
    """`reference(case)`, its lines printed with its wall time."""
    start = time.perf_counter()
    c = reference(case)
    seconds = time.perf_counter() - start
    print(
        f"{c['name']:13} E_scf {c['scf_energy']:.12f}  E_ccsd {c['e_corr']:.12f}"
        f"  P {c['p_dimension']} singlets {c['singlet_dimension']}  {seconds:.1f} s",
        flush=True,
    )
    for r in c["roots"]:
        print(f"{'':13} omega {r['omega']:.10f}  f {r['strength']:.10f}")
    print(f"{'':13} found {c['found']}", flush=True)
    return c


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", help="run this case alone, writing nothing")
    args = parser.parse_args()
    if args.case:
        timed(next(c for c in CASES if c["name"] == args.case))
        return
    cases = [timed(case) for case in CASES]
    OUT.write_text(
        json.dumps(
            {
                "pyscf": pyscf.__version__,
                "generator": "cc/gpu/tests/data/eom_ccsd_transition_reference.py",
                "roots": ROOTS,
                "degenerate": DEGENERATE,
                "dipole_origin": [0.0, 0.0, 0.0],
                "davidson_tolerance": DAVIDSON_TOL,
                "inputs": inputs(),
                "cases": cases,
            },
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
