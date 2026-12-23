#!/usr/bin/env python3
"""Spin-resolved reference states, their densities and H^SO, by brute force (#5450).

The reference the spin-orbit track (`spin_rdm`, `soc`, `so2e`, `amfi`,
`x2c_soc`) is checked against. Nothing here shares an algorithm with the
Rust it checks: every density and every matrix element is an explicit
operator applied to an explicit vector in the full spin-orbital Fock space
of the active orbitals (Jordan-Wigner, numpy), never a string-excitation
list or a Clebsch-Gordan coefficient. `notes/spin_states.md` documents
every file and every convention; the short of it:

- **The states**: formaldehyde and thioformaldehyde, cc-pVDZ as the tree
  carries it, CASCI(4,3) in the RHF orbitals, active π, n, π* in that
  order. The two lowest singlets at M_S = 0, nelec (2, 2), and the two
  lowest triplets at M_S = S = 1, nelec (3, 1), from `pyscf.fci`, in
  PySCF's string order (`cistring.make_strings`, bit p = active orbital p),
  each CI vector `c[ia, ib]` saved column major.
- **The determinant**: `(Iα, Iβ)` is `A†(Iα) B†(Iβ) |0>`, every α creator
  left of every β creator, each string's creators with the highest orbital
  leftmost: PySCF's (`cistring.cre_sign`, and `fci.addons.des_b`'s sign
  for the α creators a β operator passes).
- **The sublevels**: `|S, M-1> = S₋|S, M> / ‖S₋|S, M>‖`, from the high-spin
  vector down, so every lowering coefficient is positive (Condon-Shortley).
- **H^SO = i Σ_k Σ_pq h^k_pq T^k_pq**, `T^k_pq = Σ_στ (s_k)_στ a†_pσ a_qτ`,
  `s = σ/2`, `h^k` real antisymmetric over the active orbitals, so i h^k is
  Hermitian. No prefactor: α²/2 (= 1/2c²), effective charges or any other
  scale is the caller's.

The operator slot is `OPERATORS`: each entry maps a name to a function of
the case's `TreeMole` returning `(h^x, h^y, h^z)`, three real
antisymmetric AO matrices in the tree's order and normalization; every
registered operator is run over every case and written under its name.
`random` (seeded) is #5450's; #5457 adds `pnucxp`, the one-electron
Breit-Pauli operator `(α²/2) int1e_pnucxp` with the bare charges; #5459
adds `amfi`, `pnucxp` plus each atom's mean-field block (`amfi.py`).

From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/spin_states.py [--check]

Without `--check` it writes `data/spin_states/` and runs the checks; with
it, it writes nothing, runs the checks, compares the committed files with
the recomputation, and exits nonzero on any failure. A rerun writes the
same bytes.
"""

from __future__ import annotations

import argparse
import sys
import time

import common
import numpy as np

OUT = "spin_states"
CASES = ("formaldehyde", "thioformaldehyde")
NCAS = 3
SINGLET_NELEC = (2, 2)
TRIPLET_NELEC = (3, 1)
NSTATES = 2  # of each spin

# The seeds: one per use, fixed, so a rerun writes the same bytes.
SEED_OPERATOR = 5450
SEED_ROTATION = 5451
SEED_RANDOM_PAIR = 5454

# The random CAS(6,6) pair #5454 checks against: two vectors in each sector.
RANDOM_NCAS = 6
RANDOM_LOW = (3, 3)
RANDOM_HIGH = (4, 2)

# The Pauli matrices over (α, β), halved: the spin of one electron.
SPIN = (
    0.5 * np.array([[0, 1], [1, 0]], dtype=complex),
    0.5 * np.array([[0, -1j], [1j, 0]], dtype=complex),
    0.5 * np.array([[1, 0], [0, -1]], dtype=complex),
)

BAR_SPIN = 1e-12
BAR_HERMITIAN = 1e-13
BAR_SINGLET = 1e-13
BAR_ROTATION = 1e-12
BAR_RDM = 1e-12
BAR_STALE = 1e-9


# ---------------------------------------------------------------------------
# The Fock space: 2n modes, a basis state an integer, bit k mode k occupied.
# Mode n + p is α orbital p and mode p is β orbital p, so every α mode lies
# above every β one; |b> = a†_{k_max} ... a†_{k_min} |0>, the highest mode
# leftmost, which is PySCF's determinant (module docstring).


class Fock:
    """The Fock space of `n` spatial orbitals, and its one-body algebra."""

    def __init__(self, n: int):
        self.n = n
        self.modes = 2 * n
        self.dim = 1 << self.modes
        index = np.arange(self.dim)
        self._des = []
        for k in range(self.modes):
            src = index[(index >> k) & 1 == 1]
            above = src >> (k + 1)
            parity = np.zeros_like(above)
            for bit in range(self.modes):
                parity ^= (above >> bit) & 1
            self._des.append((src, src ^ (1 << k), 1.0 - 2.0 * parity))

    def mode(self, p: int, spin: int) -> int:
        """The mode of orbital `p` with spin 0 (α) or 1 (β)."""
        return p + self.n if spin == 0 else p

    def des(self, k: int, v: np.ndarray) -> np.ndarray:
        """a_k v."""
        src, dst, sign = self._des[k]
        out = np.zeros_like(v)
        out[dst] = sign * v[src]
        return out

    def cre(self, k: int, v: np.ndarray) -> np.ndarray:
        """a†_k v: the adjoint of `des`, the same table read backwards."""
        src, dst, sign = self._des[k]
        out = np.zeros_like(v)
        out[src] = sign * v[dst]
        return out

    def excite(self, k: int, j: int, v: np.ndarray) -> np.ndarray:
        """a†_k a_j v."""
        return self.cre(k, self.des(j, v))

    def gamma(self, bra: np.ndarray, ket: np.ndarray) -> np.ndarray:
        """The spin-orbital transition density Γ[a, b] = <bra| a†_a a_b |ket>,
        a = σ n + p (the α block first), by applying every pair."""
        n = self.n
        out = np.zeros((2 * n, 2 * n))
        for sa in range(2):
            for p in range(n):
                for sb in range(2):
                    for q in range(n):
                        w = self.excite(self.mode(p, sa), self.mode(q, sb), ket)
                        out[sa * n + p, sb * n + q] = bra @ w
        return out

    def lower(self, v: np.ndarray) -> np.ndarray:
        """S₋ v = Σ_p a†_pβ a_pα v."""
        return sum(
            self.excite(self.mode(p, 1), self.mode(p, 0), v) for p in range(self.n)
        )

    def raise_(self, v: np.ndarray) -> np.ndarray:
        """S₊ v = Σ_p a†_pα a_pβ v."""
        return sum(
            self.excite(self.mode(p, 0), self.mode(p, 1), v) for p in range(self.n)
        )

    def sz(self, v: np.ndarray) -> np.ndarray:
        """S_z v = ½ Σ_p (n_pα − n_pβ) v."""
        out = np.zeros_like(v)
        for p in range(self.n):
            out += 0.5 * self.excite(self.mode(p, 0), self.mode(p, 0), v)
            out -= 0.5 * self.excite(self.mode(p, 1), self.mode(p, 1), v)
        return out

    def s2(self, v: np.ndarray) -> np.ndarray:
        """S² v = (S₋ S₊ + S_z² + S_z) v."""
        z = self.sz(v)
        return self.lower(self.raise_(v)) + self.sz(z) + z

    def embed(self, ci: np.ndarray, nelec: tuple[int, int]) -> np.ndarray:
        """PySCF's CI vector `ci[ia, ib]` in sector `nelec` as a Fock vector."""
        from pyscf.fci import cistring

        alpha = cistring.make_strings(range(self.n), nelec[0])
        beta = cistring.make_strings(range(self.n), nelec[1])
        out = np.zeros(self.dim)
        index = (alpha[:, None] << self.n) | beta[None, :]
        out[index.ravel()] = np.asarray(ci).reshape(alpha.size, beta.size).ravel()
        return out


def spin_densities(fock: Fock, bra: np.ndarray, ket: np.ndarray) -> dict:
    """The spin blocks of Γ: `alpha`, `beta`, `summed` (α + β), `difference`
    (α − β), each D[p, q] = <bra| a†_pσ a_qσ |ket>, and `flip`,
    <bra| a†_pα a_qβ |ket>."""
    n = fock.n
    g = fock.gamma(bra, ket)
    a, b = g[:n, :n], g[n:, n:]
    return {
        "alpha": a,
        "beta": b,
        "summed": a + b,
        "difference": a - b,
        "flip": g[:n, n:],
        "gamma": g,
    }


def hso_coefficients(h: tuple[np.ndarray, ...], n: int) -> np.ndarray:
    """G[a, b] with H^SO = Σ_ab G_ab a†_a a_b, a = σ n + p:
    G[(p σ), (q τ)] = i Σ_k h^k_pq (s_k)_στ."""
    g = np.zeros((2 * n, 2 * n), dtype=complex)
    for hk, sk in zip(h, SPIN, strict=True):
        g += 1j * np.kron(sk, hk)
    return g


# ---------------------------------------------------------------------------
# The operators: the slot later issues fill. Each returns (h^x, h^y, h^z),
# real antisymmetric, in the tree's AO order and normalization.


def operator_random(tree) -> tuple[np.ndarray, ...]:
    """A seeded random antisymmetric triple, entries of order one."""
    rng = np.random.default_rng([SEED_OPERATOR, CASES.index(tree.name)])
    out = []
    for _ in range(3):
        a = rng.standard_normal((tree.nao, tree.nao))
        out.append(a - a.T)
    return tuple(out)


def operator_pnucxp(tree) -> tuple[np.ndarray, ...]:
    """The one-electron Breit-Pauli operator with the bare nuclear charges
    (#5457): `h^k = (α²/2) (pV×p)_k`, α = 1/c, PySCF's `int1e_pnucxp`
    (real antisymmetric, `G_yz − G_zy` and cyclic, `notes/pvp.md`).

    `H_SO = (α²/2) Σ_A Z_A (r_A × p)/r_A³ · s = (α²/2) ((∇V) × p) · s`, and
    `(∇V) × p = i pV×p`, so `H_SO = i Σ_k h^k T^k` with this h^k: the slot's
    form, in hartree."""
    scale = 0.5 / common.light_speed() ** 2
    pnucxp = tree.to_tree(tree.mol.intor("int1e_pnucxp"))
    return tuple(scale * hk for hk in pnucxp)


def operator_amfi(tree) -> tuple[np.ndarray, ...]:
    """The atomic mean-field operator (#5459): `pnucxp` plus, on each atom's
    diagonal block, `(α²/2) [J − 3/2 (K1 + K2)]` of the one-centre
    `int2e_p1vxp1` at the element's baked SAD stamp (`amfi.py`,
    `notes/amfi.md`)."""
    import amfi

    return amfi.operator(tree)


OPERATORS = {
    "random": operator_random,
    "pnucxp": operator_pnucxp,
    "amfi": operator_amfi,
}


# ---------------------------------------------------------------------------
# The states.


def fix_phase(v: np.ndarray) -> np.ndarray:
    """`v` with its largest-magnitude element (the first, on a tie within
    1e-8) positive."""
    flat = np.asarray(v).ravel(order="F")
    big = np.abs(flat)
    k = int(np.argmax(big >= big.max() - 1e-8))
    return v if flat[k] > 0 else -v


def active_orbitals(tree, mf) -> tuple[np.ndarray, int]:
    """The RHF orbitals HOMO-1 (π), HOMO (n) and LUMO (π*), in PySCF's AO
    basis, each sign fixed, and the core count; asserts the π character."""
    mol = tree.mol
    nocc = mol.nelectron // 2
    xyz = mol.atom_coords()
    normal = np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0])
    normal /= np.linalg.norm(normal)
    labels = mol.ao_labels(fmt=False)
    px = [k for k, lab in enumerate(labels) if lab[2].endswith("p") and lab[3] == "x"]
    columns = []
    for i, want in zip(range(nocc - 2, nocc + 1), (1.0, 0.0, 1.0), strict=True):
        c = mf.mo_coeff[:, i]
        out_of_plane = sum((c[k : k + 3] @ normal) ** 2 for k in px)
        weight = sum(c[k : k + 3] @ c[k : k + 3] for k in px)
        assert abs(out_of_plane / weight - want) < 1e-6, (tree.name, i, want)
        columns.append(fix_phase(c))
    return np.array(columns).T, nocc - 2


def coefficients_to_tree(tree, c: np.ndarray) -> np.ndarray:
    """MO coefficients (AO rows) from PySCF's basis to the tree's: a tree
    function is d times PySCF's, so a coefficient is divided by d."""
    return np.take(c, tree.order, axis=0) / tree.norms[:, None]


def lowest(solver, h1, eri, nelec, want_s2, count):
    """The `count` lowest roots of spin `want_s2` (S(S+1)) in sector
    `nelec`, with their energies (active part).

    The sector's Hamiltonian is `pyscf.fci.direct_spin1.contract_2e` applied
    to every unit vector, diagonalized densely: the vectors are then
    eigenvectors to rounding, not to a Davidson tolerance, which a 1e-13 bar
    on the singlet-singlet coupling needs (and a singlet is then made exactly
    α <-> β symmetric). PySCF's own solver is held to the same energies."""
    from pyscf.fci import cistring, direct_spin1, spin_op

    shape = (
        cistring.num_strings(NCAS, nelec[0]),
        cistring.num_strings(NCAS, nelec[1]),
    )
    dim = shape[0] * shape[1]
    h2 = direct_spin1.absorb_h1e(h1, eri, NCAS, nelec, 0.5)
    ham = np.zeros((dim, dim))
    for k in range(dim):
        unit = np.zeros(dim)
        unit[k] = 1.0
        ham[:, k] = direct_spin1.contract_2e(
            h2, unit.reshape(shape), NCAS, nelec
        ).ravel()
    assert np.abs(ham - ham.T).max() < 1e-12
    e, vecs = np.linalg.eigh(0.5 * (ham + ham.T))
    davidson, _ = solver.kernel(h1, eri, NCAS, nelec, nroots=dim, tol=1e-12)
    assert np.abs(np.sort(davidson) - e).max() < 1e-9, (nelec, davidson, e)
    out = []
    for energy, vec in zip(e, vecs.T, strict=True):
        ci = vec.reshape(shape)
        s2, _ = spin_op.spin_square0(ci, NCAS, nelec)
        if abs(s2 - want_s2) < 1e-6:
            if want_s2 == 0.0 and nelec[0] == nelec[1]:
                # A singlet at M_S = 0 is symmetric under α <-> β, c = cᵀ, and
                # the M_S = 0 triplets antisymmetric: eigh leaves ~1e-14 of
                # them, which the singlet-singlet bar (linear in it) sees and
                # ⟨S²⟩ (quadratic) does not. Projected out.
                assert np.abs(ci - ci.T).max() < 1e-10
                ci = 0.5 * (ci + ci.T)
                ci /= np.linalg.norm(ci)
            out.append((float(energy), fix_phase(ci)))
    assert len(out) >= count, (nelec, want_s2, len(out))
    return out[:count]


def build_case(name: str) -> dict:
    """Everything of one case: orbitals, CI vectors, sublevels, densities,
    and H^SO under every operator."""
    from pyscf import fci, mcscf, scf
    from pyscf.fci import addons, direct_spin1

    tree = common.mole(name)
    mf = scf.RHF(tree.mol).run(conv_tol=1e-14, conv_tol_grad=1e-11)
    act, ncore = active_orbitals(tree, mf)
    mo = mf.mo_coeff.copy()
    mo[:, ncore : ncore + NCAS] = act
    mc = mcscf.CASCI(mf, NCAS, sum(SINGLET_NELEC))
    h1, ecore = mc.get_h1eff(mo)
    eri = mc.get_h2eff(mo)
    solver = fci.direct_spin1.FCI()
    singlets = lowest(solver, h1, eri, SINGLET_NELEC, 0.0, NSTATES)
    triplets = lowest(solver, h1, eri, TRIPLET_NELEC, 2.0, NSTATES)

    fock = Fock(NCAS)
    states = []  # (label, S, nelec, energy, ci)
    for i, (e, ci) in enumerate(singlets):
        states.append((f"singlet{i}", 0, SINGLET_NELEC, e + ecore, ci))
    for i, (e, ci) in enumerate(triplets):
        states.append((f"triplet{i}", 1, TRIPLET_NELEC, e + ecore, ci))

    # Every sublevel, from the high-spin vector down by S₋.
    sublevels = []  # (label, S, M, vector)
    for label, s, nelec, _, ci in states:
        v = fock.embed(ci, nelec)
        for k in range(2 * s + 1):
            if k:
                v = fock.lower(v)
                v = v / np.linalg.norm(v)
            sublevels.append((label, s, s - k, v))

    c_tree = coefficients_to_tree(tree, act)
    s_tree = tree.to_tree(tree.mol.intor("int1e_ovlp"))
    case = {
        "name": name,
        "tree": tree,
        "fock": fock,
        "states": states,
        "sublevels": sublevels,
        "mo_active": c_tree,
        "s_tree": s_tree,
        "ecore": float(ecore),
        "e_rhf": float(mf.e_tot),
        "ncore": ncore,
        "nao": tree.nao,
    }

    # The densities, at high spin.
    high = {label: v for label, s, m, v in sublevels if m == s}
    case["summed"], case["difference"], case["flip"] = {}, {}, {}
    case["pyscf_rdm1"], case["pyscf_flip"] = {}, {}
    for bra, sb, nb, _, cb in states:
        for ket, sk, nk, _, ck in states:
            if sb == sk:
                d = spin_densities(fock, high[bra], high[ket])
                case["summed"][(bra, ket)] = d["summed"]
                if sb > 0:
                    case["difference"][(bra, ket)] = d["difference"]
                case["pyscf_rdm1"][(bra, ket)] = direct_spin1.trans_rdm1(
                    cb, ck, NCAS, nb
                ).T
            elif sb == sk + 1:
                d = spin_densities(fock, high[bra], high[ket])
                case["flip"][(bra, ket)] = d["flip"]
                ref = np.zeros((NCAS, NCAS))
                for q in range(NCAS):
                    mid = addons.des_b(ck, NCAS, nk, q)
                    mid_nelec = (nk[0], nk[1] - 1)
                    for p in range(NCAS):
                        ref[p, q] = np.sum(cb * addons.cre_a(mid, NCAS, mid_nelec, p))
                case["pyscf_flip"][(bra, ket)] = ref

    # Γ over every sublevel pair, for H^SO.
    nsub = len(sublevels)
    gammas = [
        [fock.gamma(sublevels[a][3], sublevels[b][3]) for b in range(nsub)]
        for a in range(nsub)
    ]
    case["gammas"] = gammas
    case["operators"] = {}
    for op, make in OPERATORS.items():
        h_ao = make(tree)
        h_act = tuple(c_tree.T @ hk @ c_tree for hk in h_ao)
        hso = hso_matrix(gammas, h_act)
        case["operators"][op] = {
            "h_ao": h_ao,
            "h_active": h_act,
            "hso": hso,
            "soc": soc_norms(hso, sublevels, states),
        }
    return case


def hso_matrix(gammas, h_act) -> np.ndarray:
    """<a| H^SO |b> = Σ G_cd <a| a†_c a_d |b> over every sublevel pair."""
    g = hso_coefficients(h_act, NCAS)
    nsub = len(gammas)
    out = np.zeros((nsub, nsub), dtype=complex)
    for a in range(nsub):
        for b in range(nsub):
            out[a, b] = np.sum(g * gammas[a][b])
    return out


def soc_norms(hso, sublevels, states) -> np.ndarray:
    """SOC_IJ = sqrt(Σ_{M, M'} |<I M| H^SO |J M'>|²), over the states."""
    labels = [s[0] for s in states]
    owner = np.array([labels.index(sub[0]) for sub in sublevels])
    out = np.zeros((len(states), len(states)))
    for i in range(len(states)):
        for j in range(len(states)):
            block = hso[np.ix_(owner == i, owner == j)]
            out[i, j] = np.sqrt(np.sum(np.abs(block) ** 2))
    return out


def random_rotation(rng) -> np.ndarray:
    """A random proper rotation of R³ (QR of a Gaussian, signs fixed)."""
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def build_random_pair() -> dict:
    """Two seeded random normalized vectors in each of CAS(6,6)'s sectors
    (3, 3) (`x0`, `x1`) and (4, 2) (`y0`, `y1`), and their densities:
    spin-flip <y0| a†_pα a_qβ |x0>, and summed and difference <x0|..|x1>,
    <y0|..|y1>."""
    from pyscf.fci import cistring

    rng = np.random.default_rng(SEED_RANDOM_PAIR)
    fock = Fock(RANDOM_NCAS)
    out = {"vectors": {}, "fock": {}}
    for prefix, nelec in (("x", RANDOM_LOW), ("y", RANDOM_HIGH)):
        na = cistring.num_strings(RANDOM_NCAS, nelec[0])
        nb = cistring.num_strings(RANDOM_NCAS, nelec[1])
        for i in range(2):
            c = rng.standard_normal((na, nb))
            c /= np.linalg.norm(c)
            out["vectors"][f"{prefix}{i}"] = (nelec, c)
            out["fock"][f"{prefix}{i}"] = fock.embed(c, nelec)
    f = out["fock"]
    out["densities"] = {
        "flip_y0_x0": spin_densities(fock, f["y0"], f["x0"])["flip"],
    }
    for prefix in "xy":
        d = spin_densities(fock, f[f"{prefix}0"], f[f"{prefix}1"])
        out["densities"][f"summed_{prefix}0_{prefix}1"] = d["summed"]
        out["densities"][f"difference_{prefix}0_{prefix}1"] = d["difference"]
    return out


# ---------------------------------------------------------------------------
# The checks.


class Checks:
    def __init__(self):
        self.failures = []
        self.worst = {}

    def bar(self, what: str, error: float, bar: float) -> None:
        self.worst[what] = (max(self.worst.get(what, (0.0, bar))[0], error), bar)
        if not error <= bar:
            self.failures.append(f"{what}: {error:.3e} > {bar:.0e}")

    def report(self) -> None:
        for what, (error, bar) in sorted(self.worst.items()):
            print(f"  {what:44s} {error:.2e}  (bar {bar:.0e})")


def check_case(case: dict, checks: Checks) -> None:
    fock = case["fock"]
    for _, s, m, v in case["sublevels"]:
        checks.bar("norm", abs(v @ v - 1.0), BAR_SPIN)
        checks.bar("<S^2> = S(S+1)", abs(v @ fock.s2(v) - s * (s + 1)), BAR_SPIN)
        checks.bar("<S_z> = M_S", abs(v @ fock.sz(v) - m), BAR_SPIN)
    for key, d in case["summed"].items():
        checks.bar(
            "summed vs trans_rdm1", np.abs(d - case["pyscf_rdm1"][key]).max(), BAR_RDM
        )
    for key, d in case["flip"].items():
        checks.bar(
            "flip vs addons cre_a des_b",
            np.abs(d - case["pyscf_flip"][key]).max(),
            BAR_RDM,
        )
    c, s = case["mo_active"], case["s_tree"]
    checks.bar(
        "active orbitals orthonormal (tree)",
        np.abs(c.T @ s @ c - np.eye(NCAS)).max(),
        BAR_RDM,
    )

    subs = case["sublevels"]
    singlet = np.array([sub[1] == 0 for sub in subs])
    rng = np.random.default_rng([SEED_ROTATION, CASES.index(case["name"])])
    for op, data in case["operators"].items():
        hso = data["hso"]
        checks.bar(
            f"[{op}] H^SO Hermitian", np.abs(hso - hso.conj().T).max(), BAR_HERMITIAN
        )
        checks.bar(
            f"[{op}] H^SO singlet-singlet zero",
            np.abs(hso[np.ix_(singlet, singlet)]).max(),
            BAR_SINGLET,
        )
        for hk in data["h_active"]:
            checks.bar(
                f"[{op}] h^k antisymmetric", np.abs(hk + hk.T).max(), BAR_HERMITIAN
            )
        r = random_rotation(rng)
        rotated = tuple(
            sum(r[k, j] * data["h_active"][j] for j in range(3)) for k in range(3)
        )
        soc = soc_norms(hso_matrix(case["gammas"], rotated), subs, case["states"])
        checks.bar(
            f"[{op}] SOC_IJ rotation invariant",
            np.abs(soc - data["soc"]).max(),
            BAR_ROTATION,
        )


def check_random_pair(pair: dict, checks: Checks) -> None:
    """The random vectors' own consistency: normalized, in their sectors."""
    for key, v in pair["fock"].items():
        checks.bar("random pair normalized", abs(v @ v - 1.0), BAR_SPIN)
        nelec = pair["vectors"][key][0]
        m = 0.5 * (nelec[0] - nelec[1])
        fock = Fock(RANDOM_NCAS)
        checks.bar("random pair <S_z> = M_S", abs(v @ fock.sz(v) - m), BAR_SPIN)


# ---------------------------------------------------------------------------
# The files.


def pair_name(key: tuple[str, str]) -> str:
    return f"{key[0]}_{key[1]}"


def case_files(case: dict) -> tuple[dict, dict]:
    """Every array of a case, by its path under `data/` without `.npy`, and
    the case's JSON."""
    from pyscf.fci import cistring

    name = case["name"]
    base = f"{OUT}/{name}"
    arrays = {f"{base}_mo_active": case["mo_active"]}
    for label, _, _, _, ci in case["states"]:
        arrays[f"{base}_ci_{label}"] = ci
    for kind in ("summed", "difference", "flip"):
        for key, d in case[kind].items():
            arrays[f"{base}_{kind}_{pair_name(key)}"] = d
    for op, data in case["operators"].items():
        for axis, hk in zip("xyz", data["h_ao"], strict=True):
            arrays[f"{base}_{op}_h{axis}_ao"] = hk
        for axis, hk in zip("xyz", data["h_active"], strict=True):
            arrays[f"{base}_{op}_h{axis}_active"] = hk
        arrays[f"{base}_{op}_hso_re"] = data["hso"].real
        arrays[f"{base}_{op}_hso_im"] = data["hso"].imag
        arrays[f"{base}_{op}_soc"] = data["soc"]
    meta = {
        "case": name,
        "basis": f"{common.BASIS_NAME} contracted",
        "method": "CASCI(4,3) in RHF orbitals",
        "nao": case["nao"],
        "ncas": NCAS,
        "ncore": case["ncore"],
        "active": ["pi", "n", "pi*"],
        "e_rhf": case["e_rhf"],
        "e_core": case["ecore"],
        "states": [
            {
                "label": label,
                "S": s,
                "nelec": list(nelec),
                "energy": energy,
                "shape": list(ci.shape),
            }
            for label, s, nelec, energy, ci in case["states"]
        ],
        "sublevels": [
            {"state": label, "S": s, "M": m} for label, s, m, _ in case["sublevels"]
        ],
        "strings": {
            str(k): [int(x) for x in cistring.make_strings(range(NCAS), k)]
            for k in sorted({n for st in case["states"] for n in st[2]})
        },
        "pairs": {
            kind: [list(key) for key in case[kind]]
            for kind in ("summed", "difference", "flip")
        },
        "operators": sorted(case["operators"]),
    }
    return arrays, meta


def random_files(pair: dict) -> tuple[dict, dict]:
    from pyscf.fci import cistring

    base = f"{OUT}/cas66"
    arrays = {f"{base}_ci_{k}": c for k, (_, c) in pair["vectors"].items()}
    arrays.update({f"{base}_{k}": d for k, d in pair["densities"].items()})
    meta = {
        "ncas": RANDOM_NCAS,
        "seed": SEED_RANDOM_PAIR,
        "vectors": {
            k: {"nelec": list(nelec), "shape": list(c.shape)}
            for k, (nelec, c) in pair["vectors"].items()
        },
        "densities": sorted(pair["densities"]),
        "strings": {
            str(k): [int(x) for x in cistring.make_strings(range(RANDOM_NCAS), k)]
            for k in sorted({*RANDOM_LOW, *RANDOM_HIGH})
        },
    }
    return arrays, meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="write nothing; assert the bars and that the committed files are current",
    )
    args = parser.parse_args()
    start = time.perf_counter()
    checks = Checks()
    arrays, metas = {}, {}
    for name in CASES:
        t0 = time.perf_counter()
        case = build_case(name)
        check_case(case, checks)
        a, m = case_files(case)
        arrays.update(a)
        metas[f"{OUT}/{name}.json"] = m
        print(f"{name}: {time.perf_counter() - t0:.2f} s")
    t0 = time.perf_counter()
    pair = build_random_pair()
    check_random_pair(pair, checks)
    a, m = random_files(pair)
    arrays.update(a)
    metas[f"{OUT}/cas66.json"] = m
    print(f"cas66 random pair: {time.perf_counter() - t0:.2f} s")

    if args.check:
        for path, value in arrays.items():
            file = common.DATA / f"{path}.npy"
            if not file.exists():
                checks.failures.append(f"missing: {file}")
                continue
            stale = np.abs(np.load(file) - value).max()
            checks.bar("committed files current", stale, BAR_STALE)
        for path, value in metas.items():
            committed = common.load_json(path)
            if set(committed) != set(value) or committed["strings"] != value["strings"]:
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
