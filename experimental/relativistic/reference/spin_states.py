#!/usr/bin/env python3
"""Spin-resolved reference states, their densities, H^SO and levels (#5450, #5639).

The reference the spin-orbit track (`spin_rdm`, `soc`, `so2e`, `amfi`,
`x2c_soc`) is checked against. Nothing here shares an algorithm with the
Rust it checks: every density and every matrix element is an explicit
operator applied to an explicit vector in the full spin-orbital Fock space
of the active orbitals (Jordan-Wigner, numpy), never a string-excitation
list or a Clebsch-Gordan coefficient. `notes/spin_states.md` documents
every file and every convention; the short of it:

- **The states** (`SPECS`), from `pyscf.fci`, in PySCF's string order
  (`cistring.make_strings`, bit p = active orbital p), each CI vector
  `c[ia, ib]` saved column major:
  - formaldehyde and thioformaldehyde (#5450), cc-pVDZ as the tree carries
    it, CASCI(4,3) in the RHF orbitals, active π, n, π* in that order: the
    two lowest singlets at M_S = 0, nelec (2, 2), and the two lowest
    triplets at M_S = S = 1, nelec (3, 1);
  - the atoms Br and I (#5639), CASCI(5,3) over the valence p shell in
    spherically averaged orbitals (`atom_hf.AtomSphAverageRHF`), active
    p_x, p_y, p_z: the three ²P states at M_S = ½, nelec (3, 2), the hole
    in p_x, p_y, p_z in that order;
  - HBr and HI (#5639), CASCI(4,3) in the RHF orbitals, active π_x, π_y,
    σ* in a fixed frame about the bond: the ground singlet and the two
    components of ¹Π at M_S = 0, and the two of ³Π at M_S = 1, each pair
    the hole in π_x first.
  Br and HBr in cc-pVDZ and x2c-SVPall, I and HI in x2c-SVPall, each
  contracted and uncontracted.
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

#5639 adds the sublevel matrix `H = H_spin-free + H^SO` over every M_S of
every state (`so_matrix`, importable: `H_spin-free` from the active
Hamiltonian applied in the Fock space, so no Wigner-Eckart anywhere) and
its eigenvalues, for every case under the one-electron operators
`random` and `pnucxp` (`SO_OPERATORS`).

From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/spin_states.py [--check]

Without `--check` it runs the checks and writes `data/spin_states/`,
leaving every committed file that the recomputation matches to `BAR_STALE`
as it is, so a rerun changes no bytes; with it, it writes nothing, runs
the checks, compares the committed files with the recomputation, and exits
nonzero on any failure.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass

import common
import numpy as np

OUT = "spin_states"
# Milestone 103's cases (#5450), by name: their files are `<name>_*`.
CASES = ("formaldehyde", "thioformaldehyde")
NCAS = 3
SINGLET_NELEC = (2, 2)
TRIPLET_NELEC = (3, 1)
DOUBLET_NELEC = (3, 2)
NSTATES = 2  # of each spin, in CASES


@dataclass(frozen=True)
class Spec:
    """One case: a molecule of `molecules.json` in a set and contraction,
    and its kind (`carbonyl`, `atom` or `hydride`), which fixes the
    orbitals and the states."""

    name: str
    basis: str
    contraction: str
    kind: str

    @property
    def stem(self) -> str:
        """The files' stem: the bare name for milestone 103's cases (their
        files predate the set axis), `common.case` otherwise."""
        if self.kind == "carbonyl":
            return self.name
        return common.case(self.name, self.contraction, self.basis)


def _specs() -> tuple[Spec, ...]:
    out = [Spec(name, "cc-pVDZ", "contracted", "carbonyl") for name in CASES]
    for name, kind, bases in (
        ("br", "atom", ("cc-pVDZ", "x2c-SVPall")),
        ("hbr", "hydride", ("cc-pVDZ", "x2c-SVPall")),
        ("i", "atom", ("x2c-SVPall",)),
        ("hi", "hydride", ("x2c-SVPall",)),
    ):
        for basis in bases:
            for contraction in common.CONTRACTIONS:
                out.append(Spec(name, basis, contraction, kind))
    return tuple(out)


# Every case, in a fixed order: a case's index seeds its random operator and
# rotation, so milestone 103's two keep 0 and 1.
SPECS = _specs()
STEMS = tuple(spec.stem for spec in SPECS)

# The states of each kind: (label prefix, S, nelec, the degenerate groups'
# sizes in energy order). A group of more than one is resolved by `split`.
STATES = {
    "carbonyl": (
        ("singlet", 0, SINGLET_NELEC, (1, 1)),
        ("triplet", 1, TRIPLET_NELEC, (1, 1)),
    ),
    "atom": (("doublet", 0.5, DOUBLET_NELEC, (3,)),),
    "hydride": (
        ("singlet", 0, SINGLET_NELEC, (1, 2)),
        ("triplet", 1, TRIPLET_NELEC, (2,)),
    ),
}
ACTIVE = {
    "carbonyl": ["pi", "n", "pi*"],
    "atom": ["p_x", "p_y", "p_z"],
    "hydride": ["pi_x", "pi_y", "sigma*"],
}
# The occupation weights `split` diagonalizes in a degenerate group: the
# hole in active orbital 0 has the largest Σ_p w_p n_p, so comes first.
SPLIT_WEIGHTS = (1.0, 2.0, 4.0)
DEGENERATE = 1e-6  # hartree: roots closer than this are one group
# The atoms' SCF polish (`atom_orbitals`): Roothaan steps, and the largest
# density change the last may make.
ATOM_POLISH = 30
ATOM_POLISH_BAR = 1e-9

# The one-electron operators the sublevel matrix is built for (#5639).
SO_OPERATORS = ("random", "pnucxp")
METHODS = {
    "carbonyl": "CASCI(4,3) in RHF orbitals",
    "atom": "CASCI(5,3) in spherically averaged RHF orbitals",
    "hydride": "CASCI(4,3) in RHF orbitals",
}
HARTREE_TO_CM = 219474.6313632  # for the printed ²P numbers only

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
BAR_ENERGY = 1e-10  # <I|H|I> in the Fock space vs PySCF's CASCI root
BAR_KRAMERS = 1e-10  # of the largest splitting
BAR_LEVELS_ROTATION = 1e-10
BAR_ZETA = 1e-8  # relative: the atoms' ²P splitting vs 3ζ/2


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

    def hamiltonian(self, h1: np.ndarray, eri: np.ndarray, v: np.ndarray):
        """H v, H = Σ_pq h_pq Σ_σ a†_pσ a_qσ
        + ½ Σ_pqrs (pq|rs) Σ_στ a†_pσ a†_rτ a_sτ a_qσ: the spin-free active
        Hamiltonian (`h1`, `eri` the full 4-index array, chemists' order),
        every term an explicit operator product."""
        n = self.n
        out = np.zeros(v.shape, dtype=np.result_type(v, h1))
        for s in range(2):
            for p in range(n):
                for q in range(n):
                    if h1[p, q] != 0.0:
                        out += h1[p, q] * self.excite(
                            self.mode(p, s), self.mode(q, s), v
                        )
        for s in range(2):
            for t in range(2):
                for q in range(n):
                    vq = self.des(self.mode(q, s), v)
                    for r_ in range(n):
                        for p in range(n):
                            for r in range(n):
                                g = 0.5 * eri[p, q, r, r_]
                                if g == 0.0:
                                    continue
                                w = self.des(self.mode(r_, t), vq)
                                w = self.cre(self.mode(r, t), w)
                                out += g * self.cre(self.mode(p, s), w)
        return out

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


def stem_of(tree) -> str:
    """The stem of `tree`'s case (`Spec.stem`)."""
    if tree.name in CASES:
        return tree.name
    return tree.case


def operator_random(tree) -> tuple[np.ndarray, ...]:
    """A seeded random antisymmetric triple, entries of order one, seeded by
    the case's index in `SPECS`."""
    rng = np.random.default_rng([SEED_OPERATOR, STEMS.index(stem_of(tree))])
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


def lowest(solver, h1, eri, nelec, want_s2, count, groups=None):
    """The `count` lowest roots of spin `want_s2` (S(S+1)) in sector
    `nelec`, with their energies (active part).

    The sector's Hamiltonian is `pyscf.fci.direct_spin1.contract_2e` applied
    to every unit vector, diagonalized densely: the vectors are then
    eigenvectors to rounding, not to a Davidson tolerance, which a 1e-13 bar
    on the singlet-singlet coupling needs (and a singlet is then made exactly
    α <-> β symmetric). PySCF's own solver is held to the same energies.
    With `groups`, the roots are cut into degenerate groups of those sizes
    and each resolved by `split`."""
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
    if groups is None:
        return out[:count]
    return split(out, ham, shape, nelec, groups)


def occupation_weights(shape, nelec) -> np.ndarray:
    """`W[ia, ib] = Σ_p w_p (n_pα + n_pβ)` of each determinant, w =
    `SPLIT_WEIGHTS`: the diagonal operator `split` resolves a degenerate
    group by."""
    from pyscf.fci import cistring

    w = np.array(SPLIT_WEIGHTS)

    def weigh(count: int) -> np.ndarray:
        strings = cistring.make_strings(range(NCAS), count)
        return np.array([sum(w[p] for p in range(NCAS) if s >> p & 1) for s in strings])

    out = weigh(nelec[0])[:, None] + weigh(nelec[1])[None, :]
    assert out.shape == shape
    return out


def split(roots, ham, shape, nelec, groups) -> list:
    """`roots` (energy order) cut into degenerate groups of the sizes
    `groups`, each group of more than one made the eigenvectors of the
    occupation weights `W` inside it, largest first: the hole in active
    orbital 0 first (p_x, π_x). The energy of a resolved vector is its
    Rayleigh quotient. Asserts the degeneracy pattern and that each
    resolved vector has an integer W (one configuration's occupations), so
    the components are the symmetry's."""
    weights = occupation_weights(shape, nelec).ravel()
    out, k = [], 0
    for size in groups:
        group = roots[k : k + size]
        energies = [e for e, _ in group]
        assert len(group) == size and max(energies) - min(energies) < DEGENERATE, (
            nelec,
            groups,
            energies,
        )
        if k + size < len(roots):
            assert roots[k + size][0] - max(energies) > DEGENERATE, (nelec, groups)
        k += size
        if size == 1:
            out.append(group[0])
            continue
        v = np.array([ci.ravel() for _, ci in group]).T
        m = v.T @ (weights[:, None] * v)
        values, u = np.linalg.eigh(0.5 * (m + m.T))
        assert np.all(np.abs(values - np.round(values)) < 1e-8), values
        assert np.all(np.diff(values) > 0.5), values
        for col in (v @ u[:, ::-1]).T:
            out.append((float(col @ ham @ col), fix_phase(col.reshape(shape))))
    return out


def p_starts(mol) -> list[int]:
    """The first AO of every p shell of `mol` (PySCF's p order x, y, z)."""
    return [int(mol.ao_loc[b]) for b in range(mol.nbas) if mol.bas_angular(b) == 1]


def p_share(mol, c: np.ndarray, direction: np.ndarray) -> float:
    """The share of `c`'s p coefficients along `direction`,
    Σ_shells (c_shell · d)² / Σ_shells |c_shell|²."""
    starts = p_starts(mol)
    along = sum((c[k : k + 3] @ direction) ** 2 for k in starts)
    return along / sum(c[k : k + 3] @ c[k : k + 3] for k in starts)


def hydride_orbitals(tree, mf) -> tuple[np.ndarray, int]:
    """HX's active orbitals π_x, π_y (HOMO−1, HOMO, degenerate) and σ*
    (LUMO), in PySCF's AO basis, each sign fixed, and the core count.

    The frame: `u` the bond (X to H), `e1 = u × ẑ` normalized, `e2 = u × e1`.
    The RHF's degenerate π pair is rotated so that π_x's p coefficients lie
    along e1 and π_y's along e2 (the 2 × 2 form of the pair's e1 share,
    diagonalized), which makes the pair rerun-stable. Asserts the
    character: each p share along (u, e1, e2) is (0, 1, 0), (0, 0, 1) and
    (1, 0, 0)."""
    mol = tree.mol
    nocc = mol.nelectron // 2
    xyz = mol.atom_coords()
    u = xyz[1] - xyz[0]
    u /= np.linalg.norm(u)
    e1 = np.cross(u, [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    assert abs(mf.mo_energy[nocc - 1] - mf.mo_energy[nocc - 2]) < 1e-8
    pair = mf.mo_coeff[:, nocc - 2 : nocc]
    starts = p_starts(mol)
    along = np.array([[pair[k : k + 3, i] @ e1 for i in range(2)] for k in starts])
    _, rot = np.linalg.eigh(along.T @ along)
    pi = pair @ rot[:, ::-1]
    columns = [pi[:, 0], pi[:, 1], mf.mo_coeff[:, nocc]]
    for c, want in zip(columns, ((0, 1, 0), (0, 0, 1), (1, 0, 0)), strict=True):
        for d, share in zip((u, e1, e2), want, strict=True):
            assert abs(p_share(mol, c, d) - share) < 1e-6, (tree.case, want)
    return np.array([fix_phase(c) for c in columns]).T, nocc - 2


def atom_orbitals(tree) -> tuple[np.ndarray, int, np.ndarray, float]:
    """The atom's valence p shell from PySCF's spherically averaged atomic
    SCF (`atom_hf.AtomSphAverageRHF`: fractional occupation, one radial
    function for the three m), in PySCF's AO basis, as p_x, p_y, p_z, each
    sign fixed; the core count; the whole orbital set, core then active
    then the rest; and the SCF energy. Asserts the character: the open
    level is three degenerate orbitals at occupation 5/3, each a pure m."""
    from pyscf.scf import atom_hf

    mol = tree.mol
    mf = atom_hf.AtomSphAverageRHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    assert mf.converged
    # Its convergence test is the energy's alone (the averaged SCF has no
    # orbital gradient), which leaves the density ~1e-8 from the fixed point
    # (Br, uncontracted x2c-SVPall): plain Roothaan steps from there take it
    # to the Fock build's noise, so a rerun's orbitals agree to ~1e-10.
    s = mol.intor_symmetric("int1e_ovlp")
    hcore = mf.get_hcore()
    dm = mf.make_rdm1()
    for _ in range(ATOM_POLISH):
        fock = mf.get_fock(hcore, s, mf.get_veff(mol, dm), dm)
        energy, coeff = mf.eig(fock, s)
        occ = mf.get_occ(energy, coeff)
        new = mf.make_rdm1(coeff, occ)
        change = np.abs(new - dm).max()
        dm = new
    assert change < ATOM_POLISH_BAR, (tree.case, change)
    mf.mo_energy, mf.mo_coeff, mf.mo_occ = energy, coeff, occ
    mf.e_tot = mf.energy_tot(dm)
    open_ = np.where((occ > 0) & (occ < 2))[0]
    assert len(open_) == 3 and np.allclose(occ[open_], 5 / 3, atol=1e-12), occ
    assert np.ptp(mf.mo_energy[open_]) < 1e-10
    starts = p_starts(mol)
    columns = [None] * 3
    for k in open_:
        c = mf.mo_coeff[:, k]
        share = np.array([sum(c[s + m] ** 2 for s in starts) for m in range(3)]) / (
            c @ c
        )
        m = int(np.argmax(share))
        assert abs(share[m] - 1) < 1e-12 and columns[m] is None, (tree.case, share)
        columns[m] = fix_phase(c)
    core = np.where(occ == 2)[0]
    rest = np.where(occ == 0)[0]
    act = np.array(columns).T
    mo = np.hstack([mf.mo_coeff[:, core], act, mf.mo_coeff[:, rest]])
    return act, len(core), mo, float(mf.e_tot)


def build_case(stem: str) -> dict:
    """Everything of one case (`Spec.stem`; a milestone 103 case by its
    name): orbitals, CI vectors, sublevels, densities, H^SO under every
    operator, and for `SO_OPERATORS` the sublevel matrix and its levels."""
    from pyscf import fci, lib, mcscf, scf
    from pyscf.fci import addons, direct_spin1

    spec = SPECS[STEMS.index(stem)]
    kind = spec.kind
    tree = common.mole(spec.name, spec.contraction, basis=spec.basis)
    if kind == "atom":
        with lib.with_omp_threads(1):
            act, ncore, mo, e_scf = atom_orbitals(tree)
        mf = scf.ROHF(tree.mol)
    else:
        # One OpenMP thread: PySCF's two-thread J/K reductions move the
        # orbitals of an uncontracted heavy-atom set by ~1e-10 from run to
        # run (the Fock build's rounding at its ~1e7 hartree tight-primitive
        # elements), which the random operator carries to ~1e-9 in its
        # active matrices; one thread is bitwise repeatable (and faster).
        with lib.with_omp_threads(1):
            mf = scf.RHF(tree.mol).run(conv_tol=1e-14, conv_tol_grad=1e-11)
        orbitals = active_orbitals if kind == "carbonyl" else hydride_orbitals
        act, ncore = orbitals(tree, mf)
        mo = mf.mo_coeff.copy()
        mo[:, ncore : ncore + NCAS] = act
        e_scf = float(mf.e_tot)
    kinds = STATES[kind]
    mc = mcscf.CASCI(mf, NCAS, sum(kinds[0][2]))
    assert mc.ncore == ncore, (stem, mc.ncore, ncore)
    h1, ecore = mc.get_h1eff(mo)
    eri = mc.get_h2eff(mo)
    solver = fci.direct_spin1.FCI()

    fock = Fock(NCAS)
    states = []  # (label, S, nelec, energy, ci)
    e_active = {}  # label: the root's active part
    for prefix, s, nelec, groups in kinds:
        roots = lowest(
            solver,
            h1,
            eri,
            nelec,
            s * (s + 1),
            sum(groups),
            None if kind == "carbonyl" else groups,
        )
        for i, (e, ci) in enumerate(roots):
            states.append((f"{prefix}{i}", s, nelec, e + ecore, ci))
            e_active[f"{prefix}{i}"] = e

    sublevels = sublevel_vectors(fock, states)

    c_tree = coefficients_to_tree(tree, act)
    s_tree = tree.to_tree(tree.mol.intor("int1e_ovlp"))
    case = {
        "name": spec.name,
        "spec": spec,
        "index": STEMS.index(stem),
        "tree": tree,
        "fock": fock,
        "states": states,
        "sublevels": sublevels,
        "mo_active": c_tree,
        "s_tree": s_tree,
        "ecore": float(ecore),
        "e_rhf": e_scf,
        "ncore": ncore,
        "nao": tree.nao,
        "h1": h1,
        "eri": eri,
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
    vectors = [v for _, _, _, v in sublevels]
    case["h_sf_active"] = spin_free_matrix(fock, vectors, h1, eri, 0.0)
    case["e_active"] = e_active
    case["operators"] = {}
    for op, make in OPERATORS.items():
        if kind != "carbonyl" and op not in SO_OPERATORS:
            continue
        h_ao = make(tree)
        h_act = tuple(c_tree.T @ hk @ c_tree for hk in h_ao)
        hso = hso_matrix(gammas, h_act)
        data = {
            "h_ao": h_ao,
            "h_active": h_act,
            "hso": hso,
            "soc": soc_norms(hso, sublevels, states),
        }
        if op in SO_OPERATORS:
            data["so_matrix"] = so_matrix(
                fock, vectors, h1, eri, ecore, h_act, gammas=gammas
            )
            data["so_levels"] = so_levels(data["so_matrix"], ecore)
        case["operators"][op] = data
    return case


def sublevel_vectors(fock: Fock, states) -> list:
    """Every sublevel of `states` (`(label, S, nelec, energy, ci)`, each CI
    vector at M_S = S) as `(label, S, M, Fock vector)`, from the high-spin
    vector down by `|S, M−1> = S₋|S, M> / ‖S₋|S, M>‖`, M = S, …, −S."""
    out = []
    for label, s, nelec, _, ci in states:
        v = fock.embed(ci, nelec)
        for k in range(int(round(2 * s)) + 1):
            if k:
                v = fock.lower(v)
                v = v / np.linalg.norm(v)
            out.append((label, s, s - k, v))
    return out


def spin_free_matrix(fock: Fock, vectors, h1, eri, ecore: float) -> np.ndarray:
    """`<a| H_spin-free |b> + ecore δ_ab` over the Fock vectors `vectors`:
    the active Hamiltonian (`h1`, `eri` as `mcscf.CASCI`'s `get_h1eff` and
    `get_h2eff` return them) applied by `Fock.hamiltonian`."""
    from pyscf import ao2mo

    eri4 = ao2mo.restore(1, np.asarray(eri), fock.n)
    applied = [fock.hamiltonian(h1, eri4, v) for v in vectors]
    out = np.array([[a @ hb for hb in applied] for a in vectors])
    return out + ecore * np.eye(len(vectors))


def so_matrix(fock: Fock, vectors, h1, eri, ecore, h_active, gammas=None):
    """The sublevel matrix `H = H_spin-free + H^SO` (complex) over the Fock
    vectors `vectors`, every M_S of every state (`sublevel_vectors`):

    - `H_spin-free[a, b] = <a| H |b> + ecore δ_ab` (`spin_free_matrix`), the
      active Hamiltonian `h1`, `eri` applied in the Fock space;
    - `H^SO[a, b] = <a| i Σ_k Σ_pq h^k_pq T^k_pq |b>` (`hso_matrix`), with
      `h_active = (h^x, h^y, h^z)` real antisymmetric over the active
      orbitals and no prefactor (the module docstring).

    Every element is an operator applied to a vector: no Wigner-Eckart.
    `gammas`, the transition densities `fock.gamma(a, b)`, is computed when
    not given."""
    if gammas is None:
        gammas = [[fock.gamma(a, b) for b in vectors] for a in vectors]
    return spin_free_matrix(fock, vectors, h1, eri, ecore) + hso_matrix(
        gammas, h_active
    )


def so_levels(h: np.ndarray, ecore: float) -> np.ndarray:
    """The eigenvalues of the sublevel matrix `h`, ascending: `h − ecore`
    diagonalized (the smaller norm, so the smaller rounding), then `ecore`
    added back."""
    return np.linalg.eigvalsh(h - ecore * np.eye(len(h))) + ecore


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
    rng = np.random.default_rng([SEED_ROTATION, case["index"]])
    high = {label: k for k, (label, s, m, _) in enumerate(subs) if m == s}
    for label, *_ in case["states"]:
        k = high[label]
        checks.bar(
            "<I|H|I> (Fock space) vs the CASCI root, active part",
            abs(case["h_sf_active"][k, k] - case["e_active"][label]),
            BAR_ENERGY,
        )
    odd = sum(case["states"][0][2]) % 2 == 1
    for op, data in case["operators"].items():
        hso = data["hso"]
        checks.bar(
            f"[{op}] H^SO Hermitian", np.abs(hso - hso.conj().T).max(), BAR_HERMITIAN
        )
        if singlet.any():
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
        if "so_matrix" in data:
            check_levels(case, op, data, rotated, odd, checks)


def check_levels(case, op, data, rotated, odd, checks: Checks) -> None:
    """The sublevel matrix's checks (#5639): Hermitian; its levels under the
    rotated triple `rotated`; Kramers pairs for an odd electron count; and
    for an atom under `pnucxp`, the ²P pattern 4 + 2 split by 3ζ/2."""
    h = data["so_matrix"]
    checks.bar(f"[{op}] H Hermitian", np.abs(h - h.conj().T).max(), BAR_HERMITIAN)
    # The levels' active part, H − ecore built without ecore: the totals'
    # last bit (~1e-12 at 7000 hartree) would hide what these bars measure.
    h_sf = case["h_sf_active"]
    levels = np.linalg.eigvalsh(h_sf + data["hso"])
    spread = levels[-1] - levels[0]
    checks.bar(
        "so_levels - e_core vs eigvalsh(active H)",
        np.abs(data["so_levels"] - case["ecore"] - levels).max(),
        BAR_STALE,
    )
    turned = np.linalg.eigvalsh(h_sf + hso_matrix(case["gammas"], rotated))
    checks.bar(
        f"[{op}] levels rotation invariant",
        np.abs(turned - levels).max(),
        BAR_LEVELS_ROTATION,
    )
    if odd:
        checks.bar(
            f"[{op}] Kramers pairs (of the largest splitting)",
            np.abs(levels[1::2] - levels[0::2]).max() / spread,
            BAR_KRAMERS,
        )
    if case["spec"].kind == "atom" and op == "pnucxp":
        zeta = np.sqrt(sum(np.sum(hk**2) for hk in data["h_active"]) / 6)
        low, up = levels[:4], levels[4:]
        assert len(up) == 2
        checks.bar(
            "[pnucxp] atoms: 2P 4 + 2 degeneracy (of 3 zeta / 2)",
            max(np.ptp(low), np.ptp(up)) / (1.5 * zeta),
            BAR_ZETA,
        )
        checks.bar(
            "[pnucxp] atoms: 2P splitting vs 3 zeta / 2 (relative)",
            abs((up.mean() - low.mean()) / (1.5 * zeta) - 1),
            BAR_ZETA,
        )
        case["zeta"] = zeta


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

    spec = case["spec"]
    base = f"{OUT}/{spec.stem}"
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
        if "so_matrix" in data:
            arrays[f"{base}_{op}_so_matrix_re"] = data["so_matrix"].real
            arrays[f"{base}_{op}_so_matrix_im"] = data["so_matrix"].imag
            arrays[f"{base}_{op}_so_levels"] = data["so_levels"]
    meta = {
        "case": spec.stem,
        "basis": f"{spec.basis} {spec.contraction}",
        "method": METHODS[spec.kind],
        "nao": case["nao"],
        "ncas": NCAS,
        "ncore": case["ncore"],
        "active": ACTIVE[spec.kind],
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
    if spec.kind != "carbonyl":
        # #5639's keys; milestone 103's JSON stays as it was.
        meta["molecule"] = spec.name
        meta["scf"] = "AtomSphAverageRHF" if spec.kind == "atom" else "RHF"
        for entry, (_, s, _, _, _) in zip(meta["states"], case["states"], strict=True):
            entry["multiplicity"] = int(round(2 * s)) + 1
        meta["so_operators"] = [op for op in SO_OPERATORS if op in case["operators"]]
    return arrays, meta


def json_close(a, b) -> bool:
    """Whether two parsed JSON values agree: the same structure, every
    number to `BAR_STALE`."""
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and set(a) == set(b)
            and all(json_close(a[k], b[k]) for k in a)
        )
    if isinstance(a, list):
        return (
            isinstance(b, list)
            and len(a) == len(b)
            and all(json_close(x, y) for x, y in zip(a, b, strict=True))
        )
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, int | float) and isinstance(b, int | float):
        return abs(a - b) <= BAR_STALE
    return a == b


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


def staleness(path: str, value: np.ndarray) -> float | None:
    """The largest difference of the committed `data/<path>.npy` from
    `value`, or None if it is missing or of another shape."""
    file = common.DATA / f"{path}.npy"
    if not file.exists():
        return None
    committed = np.load(file)
    if committed.shape != np.shape(value):
        return None
    return float(np.abs(committed - value).max()) if committed.size else 0.0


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
    for stem in STEMS:
        t0 = time.perf_counter()
        case = build_case(stem)
        check_case(case, checks)
        a, m = case_files(case)
        arrays.update(a)
        metas[f"{OUT}/{stem}.json"] = m
        print(
            f"{stem}: nao {case['nao']}, {time.perf_counter() - t0:.2f} s", flush=True
        )
        if "zeta" in case:
            levels = case["operators"]["pnucxp"]["so_levels"]
            print(
                f"  [pnucxp] 2P: 3 zeta / 2 = {1.5 * case['zeta'] * HARTREE_TO_CM:.2f}"
                f" cm-1, levels - lowest (cm-1): "
                + " ".join(f"{(e - levels[0]) * HARTREE_TO_CM:.2f}" for e in levels)
            )
    t0 = time.perf_counter()
    pair = build_random_pair()
    check_random_pair(pair, checks)
    a, m = random_files(pair)
    arrays.update(a)
    metas[f"{OUT}/cas66.json"] = m
    print(f"cas66 random pair: {time.perf_counter() - t0:.2f} s")

    if args.check:
        for path, value in arrays.items():
            stale = staleness(path, value)
            if stale is None:
                checks.failures.append(f"missing or misshapen: {path}.npy")
                continue
            checks.bar("committed files current", stale, BAR_STALE)
        for path, value in metas.items():
            file = common.DATA / path
            if not file.exists() or not json_close(common.load_json(path), value):
                checks.failures.append(f"stale: {path}")
    else:
        # A committed file the recomputation matches is kept as it is, so a
        # rerun changes no bytes (a recomputation moves at ~1e-12: the SCF's
        # convergence and two-thread reductions).
        npy, json = 0, 0
        for path, value in arrays.items():
            stale = staleness(path, value)
            if stale is None or stale > BAR_STALE:
                common.save(path, value)
                npy += 1
        for path, value in metas.items():
            file = common.DATA / path
            if not file.exists() or not json_close(common.load_json(path), value):
                common.write_json(path, value)
                json += 1
        print(
            f"wrote {npy} of {len(arrays)} arrays and {json} of {len(metas)}"
            " JSON files (the rest current, kept)"
        )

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
