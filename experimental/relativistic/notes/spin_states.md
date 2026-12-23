# spin_states — the spin-resolved reference states, by brute force (#5450, #5639)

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
holds every committed array to the recomputation (1e-9) and every committed
JSON to it (the same keys and lists, every number to 1e-9), and exits 1 on
any failure. A planted 1e-6 change to one committed file fails it (at
#5639: `hi_x2c-svpall_uncontracted_pnucxp_so_levels`, "1.000e-06 > 1e-09",
exit 1).

Without `--check` it runs the checks and writes, but leaves every committed
file the recomputation matches to 1e-9 as it is (#5639). So a rerun changes
no bytes, and milestone 103's files stay byte for byte what #5450, #5457
and #5459 committed (a recomputation of them moves at ~1e-12).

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

### The atoms and the hydrides (#5639)

Ten more cases, `SPECS` in the generator, each a `<case>` stem
`common.case` names (`br_contracted`, `hbr_x2c-svpall_uncontracted`, …):
Br and HBr in cc-pVDZ and in x2c-SVPall, I and HI in x2c-SVPall, each
contracted and uncontracted. x2c-SVPall's Br is read from
`data/basis/x2c-SVPall.json` like its H and I, although `molecules.json`'s
`sets` lists only HBr, HI and I for it. Every Hamiltonian here is the
nonrelativistic one; the set only changes the functions.

- **Atoms**: CASCI(5,3) over the valence p shell (Br 4p, I 5p), nelec
  (3, 2), in the orbitals of PySCF's spherically averaged atomic SCF
  (`atom_hf.AtomSphAverageRHF`, 5/3 electrons in each p orbital, one radial
  function for the three m), so the three p orbitals are exactly
  degenerate and each a pure m. Its convergence test is the energy's alone
  (the averaged SCF has no orbital gradient), and at `conv_tol` 1e-12 it
  left the density 3.7e-8 from the fixed point in Br's uncontracted
  x2c-SVPall set, which moved the random operator's active matrices by
  1.5e-8 between runs. So 30 plain Roothaan steps follow it
  (`ATOM_POLISH`), and the last must change the density by under 1e-9;
  they reach the Fock build's noise (Br 2e-12, I's uncontracted set about
  3e-10). The active orbitals are `p_x, p_y, p_z` in that order; the
  generator asserts the open level is three orbitals at occupation 5/3,
  degenerate to 1e-10, each with its whole p weight on one m (to 1e-12).
  Core: 15 orbitals in Br, 24 in I.
- **Hydrides**: CASCI(4,3) in the RHF orbitals, active `π_x, π_y, σ*`
  (HOMO−1 and HOMO, degenerate, and LUMO). The bond is turned off every
  axis, so the RHF's π pair comes out in an arbitrary rotation; the
  generator fixes it in a frame: `u` the bond from X to H, `e1 = u × ẑ`
  normalized, `e2 = u × e1`, and the pair rotated so that π_x's p
  coefficients lie along e1 and π_y's along e2 (the pair's 2 × 2 form of
  the e1 share, diagonalized). It asserts the character: the p-coefficient
  share along `(u, e1, e2)` is (0, 1, 0), (0, 0, 1) and (1, 0, 0) for π_x,
  π_y and σ*, to 1e-6. Core: 16 orbitals in HBr, 25 in HI.
- **States**: atoms, the three ²P states `doublet0..2` at M_S = ½, the
  hole in p_x, p_y, p_z. Hydrides, `singlet0` (X¹Σ⁺, π⁴) and the two ¹Π
  components `singlet1, singlet2` at M_S = 0; the two ³Π components
  `triplet0, triplet1` at M_S = 1 (the (3, 1) sector holds only the three
  triplets; ³Π is its lowest two). Each pair: the hole in π_x first.
  The dense diagonalization is #5450's; a degenerate group (roots within
  1e-6 hartree, and the generator asserts the pattern: atoms 3, hydride
  singlets 1 + 2, triplets 2, each group set off from the next root by
  more than that) comes out of `eigh` in an arbitrary rotation, so `split`
  replaces it by the eigenvectors, inside the group, of the occupation
  weights `W = Σ_p w_p n_p` with `w = (1, 2, 4)`: one configuration's
  occupations give an integer W, the hole in orbital 0 the largest. The
  generator asserts each W is an integer to 1e-8 and the group's distinct,
  so each component is pure (Π_x is π_x¹ π_y² σ*¹ alone by symmetry). A
  resolved vector's energy is its Rayleigh quotient.
- **Rerun stability**: PySCF's two-thread J/K reductions move an
  uncontracted heavy-atom set's orbitals by ~1e-10 between runs, and the
  random operator (O(1) on every AO pair, the tight primitives included)
  carries that to the active matrices: two reruns of HI's uncontracted
  set differed by 1.4e-9, HBr's (cc-pVDZ) by 1.1e-9, past the 1e-9 stale
  bar. The cause is rounding, not convergence: the RHF's orbital gradient
  stalls at 7e-10 (HBr uncontracted cc-pVDZ), 1.4e-10 and 2.3e-9 (HBr, HI
  uncontracted x2c-SVPall) after 200 cycles at any `conv_tol_grad`,
  which is ε times the Fock matrix's ~1e7 hartree elements on the
  tightest s primitives. So every SCF of the new cases runs on one OpenMP
  thread (`lib.with_omp_threads(1)`), which is bitwise repeatable here
  (the HI LUMO differed by 2.8e-10 between two 2-thread runs, by 0 on one
  thread) and was faster with siblings on the box (10.6 s against 29.2 s
  for HI uncontracted). On another machine or BLAS, those arrays are
  reproducible only to that ~1e-9 floor; everything physical (pnucxp is
  1e-4 smaller) is far inside it.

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

**Odd electron counts** (#5639): a doublet is `S = 0.5`, its sublevels
`M = ½, −½`, the second by the same `S₋`. A density between doublets is
`summed` and `difference` (S > 0), every ordered pair; no `flip` (no
pair differs in S by one).

**The sublevel matrix** (#5639), for each case under `random` and
`pnucxp` (`SO_OPERATORS`; the full molecular `amfi` is milestone 103's
carbonyls' alone and is not taken):

    H[a, b] = <a| H_spin-free |b> + e_core δ_ab + <a| H^SO |b>

over every sublevel `a, b` in matrix order, complex Hermitian. The
spin-free part is the active Hamiltonian
`Σ_pq h_pq Σ_σ a†_pσ a_qσ + ½ Σ_pqrs (pq|rs) Σ_στ a†_pσ a†_rτ a_sτ a_qσ`
(`h`, `(pq|rs)` from `mcscf.CASCI`'s `get_h1eff`/`get_h2eff` in the
case's orbitals) applied as explicit operators to each Fock vector
(`Fock.hamiltonian`), the H^SO part the existing `hso` matrix: no
Wigner–Eckart, no use of `[H, S₋] = 0`. It is block diagonal in S only
because the vectors are. Its eigenvalues are `so_levels`, ascending,
`H − e_core` diagonalized and `e_core` added back. `so_matrix(fock,
vectors, h1, eri, ecore, h_active, gammas=None)` builds it from the
sublevels' Fock vectors (`sublevel_vectors(fock, states)`) and is what
#5643 imports; `build_case(stem)` returns everything it takes
(`fock`, `sublevels`, `h1`, `eri`, `ecore`, and each operator's
`h_active`).

Under `pnucxp` the levels are physical (one-electron Breit–Pauli, bare
charges, in nonrelativistic orbitals). The atoms' ²P: the lower four
(²P3/2, inverted as p⁵ must be) and the upper two (²P1/2) split by
`3ζ/2`, `ζ = √(Σ_k ‖h^k_active‖²_F / 6)` (`x2c_soc.py`'s
one-configuration formula):

| Atom, set | 3ζ/2 (cm⁻¹) |
|-----------|-------------|
| Br, cc-pVDZ contracted | 3535.32 |
| Br, cc-pVDZ uncontracted | 3552.77 |
| Br, x2c-SVPall contracted | 4289.52 |
| Br, x2c-SVPall uncontracted | 3560.58 |
| I, x2c-SVPall contracted | 10821.98 |
| I, x2c-SVPall uncontracted | 6736.68 |

(experiment: Br 3685, I 7603.) x2c-SVPall's contractions are fit to a
relativistic atom, so in this nonrelativistic SCF the contracted set's
valence p is distorted (Br's contracted SCF energy is 14.6 hartree above
the uncontracted one, I's 193); the uncontracted sets agree with each
other and are the ones to read. HBr and HI under `pnucxp`, levels above
the ground state (cm⁻¹), the ³Π and ¹Π manifold, contracted cc-pVDZ and
uncontracted x2c-SVPall:

| Case | levels − lowest (cm⁻¹) |
|------|------------------------|
| `hbr_contracted` | 0, 56751.9 ×2, 57692.3 ×2, 59094.2, 59117.8, 63867.1 ×2 |
| `hbr_x2c-svpall_uncontracted` | 0, 57157.4 ×2, 58105.0 ×2, 59520.9, 59548.1, 64303.6 ×2 |
| `hi_x2c-svpall_uncontracted` | 0, 43584.3 ×2, 45194.2 ×2, 48088.7, 48222.8, 53734.0 ×2 |

the Hund's-case-(c) pattern: ³Π's Ω = 2 and 1 pairs, its 0⁻ and 0⁺
singles, and ¹Π's Ω = 1 pair (×2 is a pair degenerate to the print).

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
`formaldehyde` or `thioformaldehyde` (milestone 103's), or one of #5639's
ten stems: `br_contracted`, `br_uncontracted`,
`br_x2c-svpall_{contracted,uncontracted}`, `hbr_contracted`,
`hbr_uncontracted`, `hbr_x2c-svpall_{contracted,uncontracted}`,
`i_x2c-svpall_{contracted,uncontracted}`,
`hi_x2c-svpall_{contracted,uncontracted}`. A new case writes every file
below with its own state labels and sizes (an atom: `doublet0..2`, CI
(1, 3), 6 sublevels; a hydride: `singlet0..2` CI (3, 3), `triplet0..1`
CI (1, 3), 9 sublevels) and only the `random` and `pnucxp` operators.

| File | Shape | What |
|------|-------|------|
| `<case>.json` | | method, `nao`, `ncas`, `ncore`, the active labels, RHF and core energies, `states` (label, S, nelec, energy, CI shape), `sublevels` (state, S, M; matrix order), `strings` for each electron count, `pairs` for each density kind, `operators`; #5639's cases also `molecule`, `scf` (`RHF` or `AtomSphAverageRHF`, whose energy `e_rhf` then is), each state's `multiplicity`, and `so_operators` |
| `<case>_mo_active` | nao × 3 | the active orbitals π, n, π* in the **tree's** AO order and normalization (a PySCF coefficient divided by the contraction norm d); `Cᵀ S_tree C = 1` to 1.3e-14 |
| `<case>_ci_<state>` | (3, 3) singlets, (1, 3) triplets | `c[ia, ib]`, PySCF string order |
| `<case>_summed_<bra>_<ket>` | 3 × 3 | spin-summed `D`, every same-spin ordered pair |
| `<case>_difference_<bra>_<ket>` | 3 × 3 | spin-difference `D`, every triplet ordered pair |
| `<case>_flip_<triplet>_<singlet>` | 3 × 3 | spin-flip `⟨T,1,1| a†_pα a_qβ |S,0,0⟩`, every triplet–singlet pair |
| `<case>_<op>_h{x,y,z}_ao` | nao × nao | the operator, tree AO basis |
| `<case>_<op>_h{x,y,z}_active` | 3 × 3 | `Cᵀ h C` with C = `mo_active` |
| `<case>_<op>_hso_{re,im}` | 8 × 8 | H^SO over the sublevels |
| `<case>_<op>_soc` | 4 × 4 | SOC_IJ over the states |
| `<case>_<op>_so_matrix_{re,im}` | sublevels × sublevels | `H = H_spin-free + e_core + H^SO` (#5639), `<op>` = `random`, `pnucxp` |
| `<case>_<op>_so_levels` | sublevels | its eigenvalues, ascending, total energies (hartree) |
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

## The run at #5639 (2 threads, the cloud container)

Every case, the new checks included, `--check` after a fresh write (the
largest over all fourteen cases):

| Check | Bar | Largest |
|-------|-----|---------|
| ⟨S²⟩ = S(S+1), every sublevel | 1e-12 | 8.9e-16 |
| ⟨S_z⟩ = M_S, every sublevel | 1e-12 | 4.4e-16 |
| ⟨I\|H\|I⟩ in the Fock space vs PySCF's CASCI root, active part | 1e-10 | 8.9e-15 |
| H^SO Hermitian: `random`; `pnucxp` | 1e-13 | 2.1e-15; 5.6e-18 |
| `H` (the sublevel matrix) Hermitian: `random`; `pnucxp` | 1e-13 | 2.1e-15; 1.3e-15 |
| Kramers: odd electron count, each eigenvalue pair, of the largest splitting: `random`; `pnucxp` | 1e-10 | 2.4e-15; 3.9e-13 |
| the levels under the seeded rotation of (h^x, h^y, h^z), absolute: `random`; `pnucxp` | 1e-10 | 6.2e-15; 6.2e-15 |
| atoms, `pnucxp`: the ²P degeneracy 4 + 2, of 3ζ/2 | 1e-8 | 6.6e-13 |
| atoms, `pnucxp`: the ²P splitting vs 3ζ/2, relative | 1e-8 | 2.8e-13 |
| `so_levels − e_core` vs the eigenvalues of `H`'s active part built without `e_core` | 1e-9 | 6.7e-13 |
| SOC_IJ rotation invariant: `random`; `pnucxp` | 1e-12 | 1.8e-15; 5.2e-18 |
| active orbitals orthonormal in the tree's basis | 1e-12 | 5.4e-15 |
| committed files vs recomputation | 1e-9 | 9.1e-13 |

The rows' bars are #5450's: dense diagonalization's rounding, relative to
an O(1) matrix (`random`) and far under it for `pnucxp` (O(1e-4)). The
Kramers and ²P rows are measured on `H − e_core` built without `e_core`
(the active part, 4–6 hartree): on the stored total (to 6900 hartree)
one ulp is 9e-13, which would swallow what they measure. Kramers' worst,
3.9e-13 of a `pnucxp` splitting of 0.016–0.05 hartree, is ~1e-14
absolute, a few ε times the active part's norm. The rotation's 4.5e-13 seen
on the totals at first was that ulp too.

Times (2 threads, siblings on the box): one full write 23.4 s, one
`--check` 27.0 s (the bar is 5 minutes), about 1 s for the carbonyls
and most new cases each, the uncontracted hydrides 2–6 s (HI 5.8 s, its
SCF). Files: 726 under `data/spin_states/` (711 `.npy`, 15 JSON), 5.4 MB
in all; the largest is 100 KB (`hi_x2c-svpall_uncontracted_*_h?_ao`, 112 ×
112), under pre-commit's 3 MB. `git status` after the write shows only new
files: milestone 103's 108 files, the formaldehyde and thioformaldehyde
`so_matrix`/`so_levels` aside (new), are byte for byte as committed.

