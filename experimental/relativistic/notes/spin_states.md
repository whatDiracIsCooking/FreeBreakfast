# spin_states — the spin-resolved reference states, by brute force (#5450)

`reference/spin_states.py` writes the reference the spin-orbit track
(`spin_rdm`, `soc`, `so2e`, `amfi`, `x2c_soc`) is checked against. It has
no Rust side of its own. Nothing in it shares an algorithm with the Rust it
checks: every density and every matrix element comes from applying an
explicit operator to an explicit vector in the full Fock space of the
active spin orbitals (Jordan–Wigner, numpy). No string-excitation list, no
Clebsch–Gordan coefficient.

From the worktree root, on two threads:

```bash
OMP_NUM_THREADS=2 uv run --group tools experimental/relativistic/reference/spin_states.py          # write, then check
OMP_NUM_THREADS=2 uv run --group tools experimental/relativistic/reference/spin_states.py --check  # check only
```

`--check` writes nothing. It recomputes everything, asserts the bars below,
holds every committed array to the recomputation (1e-9), and exits 1 on any
failure. A planted 1e-6 change to one committed file fails it.

## The cases

Formaldehyde and thioformaldehyde from `data/molecules.json`, in cc-pVDZ as
the tree carries it (`common.mole(name, "contracted")`).

- **Orbitals**: CASCI(4,3) in the RHF orbitals (`conv_tol` 1e-14,
  `conv_tol_grad` 1e-11). It is not state-averaged CASSCF: one set of
  orbitals is shared by both spins either way, and CASCI has no state-average
  weights to choose. The active orbitals are HOMO−1, HOMO and LUMO, which are
  π, n and π* **in that order** (active index 0, 1, 2). The generator
  asserts their character: the out-of-plane share of each orbital's p
  coefficients is 1, 0 and 1. Each orbital's sign is fixed so that its
  largest coefficient is positive. Core: 6 orbitals in formaldehyde (38 AOs),
  10 in thioformaldehyde (42 AOs).
- **States**: the two lowest singlets at M_S = 0, nelec (2, 2), are
  `singlet0` (the closed-shell ground state) and `singlet1`. The two lowest
  triplets at high spin, M_S = S = 1, nelec (3, 1), are `triplet0` and
  `triplet1`. They are found by dense diagonalization of the sector's
  Hamiltonian: `pyscf.fci.direct_spin1.contract_2e` is applied to every unit
  vector, the states are picked by `spin_square0`, and PySCF's Davidson
  energies must agree to 1e-9. Dense diagonalization makes the vectors exact
  to rounding. A Davidson vector leaves 1e-14 of the M_S = 0 triplets in a
  singlet. ⟨S²⟩ cannot see that (the error is quadratic), but the
  singlet–singlet bar can (it is linear), so each singlet is also made
  exactly symmetric, c = cᵀ. Each CI vector's sign is fixed so that its
  largest element is positive. The energies (total, hartree) are in
  `<case>.json`.

## The conventions

**String order**: PySCF's. `cistring.make_strings(range(n), k)` lists the
k-electron strings as integers, where bit p set means active orbital p is
occupied, in ascending order. `<case>.json`'s `strings` lists them for each
electron count. A CI vector is `c[ia, ib]`, with α string `ia` and β string
`ib`, of shape `(n_α strings, n_β strings)`.

**Determinant sign**: the determinant `(Iα, Iβ)` is
`a†_{α,i_K} ⋯ a†_{α,i_1} a†_{β,j_L} ⋯ a†_{β,j_1} |0⟩` with
`i_1 < … < i_K` and `j_1 < … < j_L`. Every α creator stands left of every β
creator, and within a string the highest orbital is leftmost. This is
PySCF's convention. Within a string it is `cistring.cre_sign`: a†_p
passes the occupied orbitals above p. Between the spins it is
`fci.addons.des_b`/`cre_b`, where a β operator passes all n_α α creators,
giving the factor (−1)^{n_α}. In the Fock space, mode `n + p` is α orbital p
and mode `p` is β orbital p, and an operator on mode k carries
(−1)^{occupied modes above k}. Checks tie the two together. Each spin-summed
density matches `trans_rdm1`. Each spin-flip density matches PySCF's own
`addons.cre_a(addons.des_b(ket, q), p)` exactly, so `spin_rdm` (#5454) can
take its sign from PySCF's rules.

**Sublevels**: `|S, M−1⟩ = S₋|S, M⟩ / ‖S₋|S, M⟩‖`, with
`S₋ = Σ_p a†_pβ a_pα`, starting from the high-spin vector. Every lowering
coefficient is therefore positive (Condon–Shortley). In matrix order the
sublevels are `singlet0, singlet1, triplet0 (M = 1, 0, −1), triplet1
(M = 1, 0, −1)`: 8 in all, listed in `<case>.json`'s `sublevels`.

**Densities**: `D[p, q] = ⟨bra| a†_p a_q |ket⟩`, with p and q active
indices, bra on the left. This is the **transpose** of PySCF's
`trans_rdm1(bra, ket)`, whose element `[p, q]` is ⟨q† p⟩. All densities are
taken between high-spin vectors:

- `summed` is `E^α_pq + E^β_pq` and `difference` is `E^α_pq − E^β_pq`,
  with bra and ket the same S at M = S. `summed` is given for every
  same-spin pair; `difference` only where S > 0 (the triplet pairs).
- `flip` is `⟨I,S,S| a†_pα a_qβ |J,S−1,S−1⟩`: bra a triplet at M = 1 and
  ket a singlet at M = 0, which are the only pairs it is defined for here.

**H^SO**:

    H^SO = i Σ_{k=x,y,z} Σ_pq h^k_pq T^k_pq,   T^k_pq = Σ_στ (s_k)_στ a†_pσ a_qτ,

with `s_k = σ_k / 2` (the Pauli matrices over (α, β), so s_y has entries
−i/2 and +i/2). Each `h^k` is **real antisymmetric** over the active
orbitals, `h^k = Cᵀ h^k_AO C`, so `i h^k` is Hermitian and so is H^SO.
**No prefactor is applied**: α²/2 = 1/(2c²), effective nuclear charges, or
any other scale belongs to the caller. A caller that holds the physical
operator in some other form (Hermitian imaginary, or with the i inside the
integral) writes it as `i h` with h real antisymmetric before it reaches
this slot. The matrix is
`H[a, b] = ⟨a| H^SO |b⟩` over the 8 sublevels, computed as
`Σ_cd G_cd ⟨a| a†_c a_d |b⟩` with `G[(pσ),(qτ)] = i Σ_k h^k_pq (s_k)_στ`
and every Γ found by operator application. `SOC_IJ = √(Σ_{M,M'}
|H[IM, JM']|²)` is computed for every state pair, `I, J` in state order
`singlet0, singlet1, triplet0, triplet1`.

## The operator slot

`OPERATORS` in the generator maps a name to a function of the case's
`TreeMole` that returns `(h^x, h^y, h^z)`: real antisymmetric **AO**
matrices in the tree's AO order and normalization. Every registered
operator runs over every case and writes `<case>_<op>_*`. #5450
registered `random`, seeded per case (entries N(0, 1), then `A − Aᵀ`).
#5457 adds `pnucxp`, the one-electron Breit–Pauli operator with the bare
nuclear charges:

```python
def operator_pnucxp(tree):
    scale = 0.5 / common.light_speed() ** 2  # α²/2
    return tuple(scale * hk for hk in tree.to_tree(tree.mol.intor("int1e_pnucxp")))

OPERATORS = {"random": operator_random, "pnucxp": operator_pnucxp}
```

The factor: `H_SO = (α²/2) Σ_A Z_A (r_A × p)/r_A³ · s = (α²/2) ((∇V) × p)
· s`, and `(∇V) × p = i pV×p` (`notes/pvp.md`), with `int1e_pnucxp` the
real antisymmetric matrix of `pV×p`. So `h^k = (α²/2) int1e_pnucxp[k]`
fills the slot's `i Σ h^k T^k` with no further sign, and its `hso` and
`soc` are in hartree. It writes `<case>_pnucxp_*`; the same checks
(Hermitian, singlet–singlet zero, rotational invariance) run on it. The
committed files the `random` operator wrote at #5450 were kept byte for
byte: only the new `pnucxp` files and the `operators` list of
`<case>.json` were added (a rerun reproduces the rest to about 1e-12,
not bitwise, as below). #5459 and #5460 use the same slot.

#5459 adds `amfi`, the atomic mean-field operator: `pnucxp` plus, on each
atom's diagonal block, `(α²/2) [J − 3/2 (K1 + K2)]` of the one-centre
`int2e_p1vxp1` at the element's baked SAD stamp (`reference/amfi.py`'s
`operator`, `notes/amfi.md`). It writes `<case>_amfi_*` and adds `amfi`
to `<case>.json`'s `operators`; every other committed file was kept byte
for byte. Its checks: Hermitian 5.2e-19, singlet–singlet zero 6.8e-21,
rotation invariance 1.1e-19, `h^k` antisymmetric 8.7e-19; the run took
2.7 s and `--check` (2.6 s) held every committed file to 6.2e-13.

## The files

Under `reference/data/spin_states/`. Every `.npy` is float64 written
column-major (`common.save`), which is the layout `fb_io::npy::read_npy`
returns: element `[i, j]` of an `(r, c)` array is `data[i + r j]`. Complex
arrays are stored as separate `_re` and `_im` files. `<case>` is
`formaldehyde` or `thioformaldehyde`.

| File | Shape | What |
|------|-------|------|
| `<case>.json` | | method, `nao`, `ncas`, `ncore`, the active labels, RHF and core energies, `states` (label, S, nelec, energy, CI shape), `sublevels` (state, S, M; matrix order), `strings` for each electron count, `pairs` for each density kind, `operators` |
| `<case>_mo_active` | nao × 3 | the active orbitals π, n, π* in the **tree's** AO order and normalization (a PySCF coefficient divided by the contraction norm d); `Cᵀ S_tree C = 1` to 1.3e-14 |
| `<case>_ci_<state>` | (3, 3) singlets, (1, 3) triplets | `c[ia, ib]`, PySCF string order |
| `<case>_summed_<bra>_<ket>` | 3 × 3 | spin-summed `D`, every same-spin ordered pair |
| `<case>_difference_<bra>_<ket>` | 3 × 3 | spin-difference `D`, every triplet ordered pair |
| `<case>_flip_<triplet>_<singlet>` | 3 × 3 | spin-flip `⟨T,1,1| a†_pα a_qβ |S,0,0⟩`, every triplet–singlet pair |
| `<case>_<op>_h{x,y,z}_ao` | nao × nao | the operator, tree AO basis |
| `<case>_<op>_h{x,y,z}_active` | 3 × 3 | `Cᵀ h C` with C = `mo_active` |
| `<case>_<op>_hso_{re,im}` | 8 × 8 | H^SO over the sublevels |
| `<case>_<op>_soc` | 4 × 4 | SOC_IJ over the states |
| `cas66.json` | | the seed, each vector's nelec and shape, the strings for 2, 3 and 4 electrons in 6 orbitals |
| `cas66_ci_{x0,x1}` | 20 × 20 | seeded random normalized vectors, sector (3, 3) |
| `cas66_ci_{y0,y1}` | 15 × 15 | seeded random normalized vectors, sector (4, 2) |
| `cas66_flip_y0_x0` | 6 × 6 | `⟨y0| a†_pα a_qβ |x0⟩` |
| `cas66_{summed,difference}_x0_x1`, `_y0_y1` | 6 × 6 | the same-sector densities |

The random CAS(6,6) vectors are not spin eigenstates. They are there for
#5454's check: with no symmetry in them, no symmetry can hide a phase error.
They span a 4096-dimensional Fock space and take 0.02 s.

## The checks and the run (2 threads, the cloud container)

| Check | Bar | Largest |
|-------|-----|---------|
| ⟨S²⟩ = S(S+1), every sublevel | 1e-12 | 4.4e-16 |
| ⟨S_z⟩ = M_S, every sublevel | 1e-12 | 2.2e-16 |
| H^SO Hermitian | 1e-13 | 1.0e-15 |
| H^SO singlet–singlet zero | 1e-13 | 2.8e-17 |
| SOC_IJ under a seeded random rotation of (h^x, h^y, h^z) | 1e-12 | 4.4e-16 |
| summed density vs `trans_rdm1`ᵀ, every same-spin pair | 1e-12 | 2.2e-16 |
| spin-flip vs `addons.cre_a`/`des_b` | 1e-12 | 0 |
| active orbitals orthonormal in the tree's basis | 1e-12 | 1.3e-14 |
| committed files vs recomputation (`--check` only) | 1e-9 | 1.1e-12 |

The rows above are `random`'s (#5450's run). With `pnucxp` added (#5457,
the same container), its own checks are far under the same bars, the
operator being of order 1e-4 hartree: Hermitian 4.8e-19, singlet–singlet
zero 1.4e-20, rotation invariance 2.2e-19, `h^k` antisymmetric 8.3e-19;
`--check` held every committed file, the kept #5450 ones included, to
6.7e-13. The whole run took 2.6 s.

One whole run takes 2 to 5 s (the bar is 5 minutes): about 1 s per case,
mostly the RHF, and 0.02 s for the CAS(6,6) pair. Reruns agree to about
1e-12 rather than byte for byte, because the RHF orbitals are converged to
a gradient of 1e-11 and two-thread reductions are not bitwise
deterministic.

With the random operator, SOC(singlet1, triplet0) is 0.05 to 0.06 in both
molecules while every other singlet–triplet norm is O(1). This is El-Sayed's
rule, seen with a random operator: the two states
are n→π* singlet and triplet, which share one spatial configuration.
