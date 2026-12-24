# dlpno — domain-based local pair natural orbital methods, on the host

The DLPNO prototypes (milestone 105 and on). `mp2/` is the first: the
closed-shell DLPNO-MP2 energy (`fb-dlpno-mp2`, its own README), complete
and closed out (#5535): zero thresholds equal canonical DF-MP2, paper I's
defaults recover 99.94–99.97% of it on the n-alkanes C4 to C16, and its
README has the threshold sweeps, the alkane scaling, the port plan onto
the card (each stage, where it runs and the tree crate it meets) and
which of its modules the next prototypes take unchanged. `mp2_gradient/`
is that energy's analytic nuclear gradient (`fb-dlpno-mp2-gradient`, "The
gradient" below), complete and closed out (#5766): within 2e-10 Eh/bohr of
a finite difference at zero thresholds and at the defaults, at about five
times one energy's cost. `ccsd/` is the closed-shell DLPNO-CCSD energy
over the same machinery (`fb-dlpno-ccsd`, "What CCSD adds" below), complete and closed out (#5744):
zero thresholds equal canonical DF-CCSD, the defaults recover 99.88% of it on
butane and 99.85% on octane, and its README has the threshold sweeps, the
alkane scaling, the port plan and what a (T) needs. Later methods are meant to
take the shared machinery unchanged; this file is that machinery, in this
tree's words, digested from the papers below. The papers are not in the
repository.

## The papers

- **Paper I**: P. Pinski, C. Riplinger, E. F. Valeev, F. Neese, "Sparse
  maps — A systematic infrastructure for reduced-scaling electronic
  structure methods. I. An efficient and simple linear scaling local MP2
  method that uses an intermediate basis of pair natural orbitals",
  J. Chem. Phys. 143, 034108 (2015). The method `mp2/` builds, and the
  source of every threshold default below but CCSD's own.
- **Paper II**: C. Riplinger, P. Pinski, U. Becker, E. F. Valeev, F. Neese,
  "Sparse maps — A systematic infrastructure for reduced-scaling electronic
  structure methods. II. Linear scaling domain based pair natural orbital
  coupled cluster theory", J. Chem. Phys. 144, 024109 (2016): the same
  maps under DLPNO-CCSD.
- C. Riplinger, F. Neese, J. Chem. Phys. 138, 034106 (2013): DLPNO-CCSD,
  the PAO domains and the PNOs built in them.
- C. Riplinger, B. Sandhoefer, A. Hansen, F. Neese, J. Chem. Phys. 139,
  134101 (2013): DLPNO-CCSD(T), the triples natural orbitals (TNOs).
- F. Neese, A. Hansen, D. G. Liakos, J. Chem. Phys. 131, 064103 (2009):
  LPNO-CCSD, the pair natural orbitals of a pair's semicanonical
  amplitudes.
- J. M. Foster, S. F. Boys, Rev. Mod. Phys. 32, 300 (1960): the
  localization criterion `mp2/` uses.

## The spaces

- **Occupied**: the valence occupied orbitals, Foster–Boys localized (the
  LMOs, i, j, k). The core is frozen and never mixed in.
- **Virtual, redundant**: projected atomic orbitals (PAOs, μ̃): each AO with
  the whole occupied space (core included) projected out,
  `P̃ = 1 − C_occ C_occᵀ S`, normalized. One per AO, so they sit on atoms
  and are local by construction, but they are `n_ao` functions spanning an
  `n_ao − n_occ` space.
- **Virtual, per domain**: inside a set of atoms, the PAOs' overlap block
  is diagonalized, the directions below `s_cut` (relative to the largest)
  dropped, and the Fock block diagonalized in what is left: the
  quasi-canonical non-redundant PAOs, with energies of their own.
- **Virtual, per pair**: the pair natural orbitals (PNOs) of pair ij, the
  eigenvectors of its semicanonical pair density in the pair domain's PAOs
  whose occupation is at least `t_cut_pno`, recanonicalized.
- **Fitting**: the aux functions (cc-pVDZ-JKFIT in `mp2/`), on atoms; a
  pair's exchange integrals are fitted in a local block of the metric.

## Sparse maps

A sparse map `L(f→φ)` relates each member of one index set to a sorted
list of members of another: the index structure of a CSR matrix with no
values. Paper I's point is that every truncation of the method is one
such map, and that every loop of every step is driven by maps, so the
cost follows the maps' sizes and not the molecule's.

The operations every method reuses (`mp2/src/sparse_map.rs`):

- **from a dense matrix and a threshold**: `φ ∈ L(f)` when `|x_φf| > ε`;
- **inversion**: `L⁻¹(f→φ) = L(φ→f)`, the transpose;
- **union** and **intersection** of two maps over the same index sets;
- **chaining**: `L(f→h) = L(f→g) ⊂ L(g→h)`, h in f's list when some g
  links them: the boolean matrix product;
- **contraction to groups and expansion back**: a map over functions made
  a map over shells or atoms (a group is in when any member is) and back
  (a group brings every member). Taking whole atoms is what keeps the
  method invariant to rotating the molecule: a solid harmonic shell is
  never split;
- **row union**: a pair's list as the union of its two orbitals' lists,
  an orbital's extended list as the union over its pairs.

**The linked-index rule.** A loop nest scales linearly only when an
unbroken chain of sparse maps links every index of it to every other:
then only the outermost loop runs over a whole index set, and each inner
loop runs over a list whose length does not grow with the molecule. An
index left unlinked is a loop over everything, and the step is quadratic
or worse whatever the other maps say. Building a step is therefore
choosing the outer index and a chain of maps from it to each inner one.

## The maps and their thresholds

Paper I's defaults, `fb_dlpno_mp2::thresholds::Thresholds::default()`.
Every atom-based map is closed under atoms: an atom is wholly in or out.

| Map or step | Rule | Threshold | Default |
|---|---|---|---|
| `L(i→μ)`, the LMO's AO domain | atom in when any `\|C_μi\|` on it exceeds the cutoff | `t_cut_c` | 1e-3 |
| `L(μ̃→ν)`, the PAO's AO domain | the same on the PAO coefficients | `t_cut_c` | 1e-3 |
| `L(i→μ̃)`, the LMO's PAO domain | atom in when any `DOI(i, μ̃)` on it exceeds the cutoff | `t_cut_do` | 1e-2 |
| `L(i→K)`, the fitting domain | atom in when the LMO's gross Mulliken population on it exceeds the cutoff | `t_cut_mkn` | 1e-3 |
| prescreening domain | `L(i→μ̃)` at the looser cutoff, for the dipole estimate | `t_cut_do_pre` | 3e-2 |
| `L(i→j)`, the pair list | kept when `DOI(i, j)` exceeds `t_cut_do_ij`, else when the dipole estimate's collinear bound exceeds `t_cut_pre`; dropped pairs' dipole energies summed into `ΔE_DIP` | `t_cut_do_ij`, `t_cut_pre` | 1e-5, 1e-6 Eh |
| pair domains | `L(ij→μ̃) = L(i→μ̃) ∪ L(j→μ̃)`, `L(ij→K)` likewise | — | — |
| extended domains | `L_ext(i→μ̃) = ∪_{j ∈ L(i→j)} L(ij→μ̃)`, and for K | — | — |
| `L(K→i)` | inverse of `L_ext(i→K)` | — | — |
| `L(K→μ̃)` | `L(K→i) ⊂ L_ext(i→μ̃)` | — | — |
| `L(K→μ)` | `L(K→i) ⊂ L(i→μ)` | — | — |
| `L(K→ν)` | `L(K→μ̃) ⊂ L(μ̃→ν)` | — | — |
| PAO redundancy | domain overlap eigenvectors below the cutoff, relative to the largest, dropped | `s_cut` | 1e-8 |
| PNOs | occupation at least the cutoff kept; the rest's energy is `ΔE_PNO` | `t_cut_pno` | 1e-8 |
| residual couplings | `F_ik` terms below the cutoff skipped | `f_cut` | 1e-5 Eh |

`DOI(f, g) = sqrt(∫ f(r)² g(r)² dr)`, the differential overlap, on a
molecular grid (paper I, Eq. 4). At `Thresholds::zero()` every map is full
and the energy is canonical DF-MP2 over the same fitting set.

## The pipeline

1. **Localize** the valence occupied orbitals (Foster–Boys); the LMOs'
   centroids and their Fock matrix `F_ij`.
2. **PAOs**: project the occupied space out of every AO; their overlap
   `S̃` and Fock `F̃`.
3. **Differential overlaps** `DOI(i, μ̃)` and `DOI(i, j)` on a grid.
4. **Prescreen the pairs**: each orbital's prescreening domain, the dipole
   estimate `ε^DIP_ij` (Eq. 17) and its collinear bound; the pair list
   `L(i→j)` and `ΔE_DIP`.
5. **Build every map** above at that pair list.
6. **Transform the three-index integrals** `(μν|K) → (i μ̃|K)`, one aux
   shell K at a time over `L(K→μ)`, `L(K→ν)` (Scheme 1): the step that
   dominates large runs, linear by the linked-index rule with K outermost.
7. **Per pair**: the pair domain's quasi-canonical PAOs; the local fit
   `K^ij = (i μ̃|K) V_(ij)⁻¹ (K|j ν̃)` over the pair's fitting domain (by
   Cholesky, Eqs. 15–16); the semicanonical amplitudes (Eq. 18), the pair
   density and the PNOs; `ΔE_PNO(ij)`.
8. **Solve** the local MP2 residual equations in the PNOs (Eq. 13), the
   pairs coupled through `F_ik` and the PNO–PNO overlaps, by Jacobi
   updates with DIIS; the energy (Eq. 14) plus `ΔE_PNO` plus `ΔE_DIP`.

## What CCSD adds

`ccsd/` (milestone 112, `fb-dlpno-ccsd`) is the closed-shell DLPNO-CCSD
energy of paper II over the same machinery. Its `notes/equations.md` has the
equations, its README the results.

- **Pair classes.** CCSD is spent only where MP2 is not enough. After the
  dipole prescreening, a **crude** semicanonical MP2 pass over small domains
  drops the pairs below `t_cut_pairs_mp2`, keeping their crude energies
  (`ΔE_crude`). A **fine** pass over the plain domains sorts the rest: weak
  pairs keep the MP2 energy, strong ones go to CCSD. Maps, integrals and
  PNOs are built once, over strong and weak together, because the weak
  pairs' fixed amplitudes enter the strong pairs' residuals.
- **Singles spaces.** LMO i's singles live in the diagonal pair ii's PNOs
  at a tighter cutoff, `singles_pno_scale × t_cut_pno`, a space of their
  own that no pair's contains.
- **More integral classes.** `(μ̃ ν̃|K)` and `(i j|K)` beside `(i μ̃|K)`, by
  the same transformation, K outermost, and the same maps.
- **A pair's blocks.** Over the pair's PNOs, its interacting occupied list
  (every k with a kept pair to i or j) and its fitting domain:
  `B_kc`, `B_ac`, and `B_ke`, `B_ae` for e an end of the pair, each with
  `L⁻¹` of the local metric applied. Four-index integrals are products of
  these and are not stored.
- **The T1-dressed residual.** The singles are folded into the blocks and
  the Fock matrix once an iteration, and the doubles equation keeps its CCD
  form: a one-index group with the hole–hole ladder (`r2_fock`), the
  particle–particle ladder (`r2_ladder`) and the ring terms (`r2_ring`). The
  Coulomb part of the dressing is long-ranged and is one vector over the
  global fitting set.
- **Which pair's space holds an integral** is a choice the exact theory
  does not see and the truncated one does. Amplitudes are carried by
  PNO–PNO overlaps into the space the integral was built in: exchange-type
  integrals `(kc|ld)` in PNO(kl), `(ai|kc)` in PNO(ik), and the
  Coulomb-type `(ki|ac)` in the target pair's PNO(ij). The last in PNO(ik)
  costs ten times the error (`ccsd/notes/r2_ring.md`).

| Step | Rule | Threshold | Default |
|---|---|---|---|
| strong pairs | crude and fine pair energies both at least the cutoff | `t_cut_pairs` | 1e-4 Eh |
| crude pass | below the cutoff a pair is dropped at its crude energy | `t_cut_pairs_mp2` | `t_cut_pairs`/10 |
| prescreening | as above, tied to `t_cut_pairs` | `t_cut_pre` | `t_cut_pairs`/100 |
| PNOs | as above, CCSD's own default | `t_cut_pno` | 3.33e-7 |
| singles spaces | pair ii's PNOs at this × `t_cut_pno` | `singles_pno_scale` | 0.03 |
| crude domains | the crude pass's `t_cut_do`, `t_cut_mkn`, × the fine ones | `crude_do_scale`, `crude_mkn_scale` | 2, 100 |

At `CcsdThresholds::zero()` the energy is canonical DF-CCSD over the same
fitting set.

## The gradient

`mp2_gradient/` (milestone 113, `fb-dlpno-mp2-gradient`) is the analytic
nuclear gradient of the DLPNO-MP2 correlation energy, the pipeline above
differentiated in reverse. The reference is P. Pinski, F. Neese,
J. Chem. Phys. 148, 031101 (2018) and 150, 164102 (2019); the papers are
not in the repository, and what follows is derived from this tree's
forward code, in its symbols.

**Notation.** `X̄` is the adjoint of X, `dE = ⟨X̄, dX⟩ = Σ_pq X̄_pq dX_pq`,
symmetric when X is; `sym(A) = (A + Aᵀ)/2`. `T̃` and `D` are `pno`'s
`contravariant` and `pair_density`: `T̃ = (4T − 2Tᵀ)/(1 + δ_ij)`,
`D[T] = T̃ᵀ T + T̃ Tᵀ`. `D^x`, with a Cartesian superscript, is a dipole
matrix.

### What is differentiated

`E = E_iterated + ΔE_PNO`, as a function of the geometry x, the occupied
orbitals `C_core`, `C_val` and the AO Fock matrix `F_ao`. Everything
discrete is **frozen at the reference geometry**: every sparse map, the
pair list, the residual's partner lists (`f_cut`'s choice, so the frozen
equations run at `f_cut = 0` over those lists), each pair's PNO count and
each domain's `s_cut` rank. The gradient is the exact derivative of that
frozen energy. `ΔE_DIP` is left out: it is below `t_cut_pre` per dropped
pair. The SCF's own gradient is not included either; it is the
correlation energy's gradient alone.

### The amplitudes

At `R(T) = 0` the Hylleraas functional `E_H` equals `E_iterated` and is
stationary in T (`mp2/notes/residual.md`, "The Hylleraas functional and
its gradient"), so the amplitudes need no multiplier and the derivatives
are `E_H`'s partials at fixed T. Per stored pair, i ≤ j:

- `K̄^ij = 2 T̃^ij`;
- the virtual Fock block in the pair's PNOs, `f^ij = dᵀ diag(ε) d`:
  `f̄^ij = D[T^ij]`, the **whole** matrix; the PNO energies' adjoint
  `ē_a` is its diagonal;
- `F̄_ii` and `F̄_jj`: `−⟨T̃^ij, T^ij⟩` each (twice into `F̄_ii` for i = j);
- a partner term `−F_ik S T^kj Sᵀ`, `S = S^{ij,kj}` and `T^kj` oriented:
  `F̄_ik −= ⟨T̃^ij, S T^kj Sᵀ⟩` and
  `S̄ = −F_ik (T̃^ij S T^kjᵀ + T̃^ijᵀ S T^kj)`; an ik partner likewise with
  `F_kj`. `F̄` is symmetrized at the end.

The semicanonical pair energy has the same partials at its own
amplitudes, in the PAOs and in the PNOs, so
`ΔE_PNO(ij) = ε_ij[PAO] − ε_ij[PNO]` adds `2 T̃`, `D[T]` and `−⟨T̃, T⟩` of
the PAO amplitudes and subtracts those of the PNO ones.

### The PNOs

`d = U W`: U the kept eigenvectors of the pair density D, occupations
`n_a`, and W the recanonicalization. Two rotations respond to `dD`:

- **Kept-dropped**, a real response: `u_a` moves along a dropped `u_x` by
  `u_xᵀ dD u_a / (n_a − n_x)`.
- **Kept-kept**, W's: the energy is invariant to it **when the PNOs' K,
  overlaps and Fock block rotate together**. The forward code holds only
  the block's diagonal e, so at fixed e the energy is not invariant to a
  rotation of d: `(dᵀ d̄)_ab − (dᵀ d̄)_ba = 2 (e_b − e_a) f̄_ab`, not zero,
  because the converged `D[T]` and the semicanonical one that `ΔE_PNO`
  subtracts differ off the diagonal wherever `F_ij` couples pairs.
  Carrying the whole `f̄` instead of its diagonal takes that rotation in
  full, with no `1/(e_a − e_b)`:

      d̄ ← d̄ + 2 diag(ε) d f̄,    φ̄ += d f̄ dᵀ,    f̄ ← 0,

  `φ̄` the adjoint of the domain's PAO Fock block `φ = T_Dᵀ F̃ T_D`, whose
  value is `diag(ε)`. It is kept **whole**, not as its diagonal `ε̄`: the
  domain's step below needs the rest.

  After it `dᵀ d̄` is symmetric to the residual's tolerance (the check
  that nothing is missing), and only the kept-dropped rotation is left.
  Taking `ē` alone, the off-diagonal of `f̄` dropped, is an error at first
  order, and `dᵀ d̄` is not symmetric before this step.

So `D̄ = sym(Σ_{a kept, x dropped} u_x [u_xᵀ d̄ Wᵀ]_a (n_a − n_x)⁻¹ u_aᵀ)`,
which is zero when nothing is dropped. (The `f̄` step is not part of that
response: switching the PNO response off keeps it.) Then through the
semicanonical amplitudes, `Δ_ab = ε_a + ε_b − F_ii − F_jj`:

    T̄ = 2 (T̃ D̄ + D̄ T̃),   K̄_ab −= T̄_ab / Δ_ab,   w_ab = T̄_ab T_ab / Δ_ab,
    φ̄ −= sym(λ Tᵀ + λᵀ T),  λ_ab = T̄_ab / Δ_ab,   F̄_ii, F̄_jj += Σ_ab w_ab each.

(`φ̄`'s diagonal is `ε̄_a −= Σ_b (w_ab + w_ba)`.) `ΔE_PNO`'s `D[T]` of the
PAO amplitudes goes to `φ̄` whole too.

### The domain, the local fit and the PAOs

Each in closed form:

- The PNOs in the redundant PAOs, `Q = T_D d`, `T_D` the domain's
  transform; `S^{ij,kl} = Q^ijᵀ S̃ Q^kl` gives `Q̄^ij += S̃ Q^kl S̄ᵀ`,
  `Q̄^kl += S̃ Q^ij S̄`, `S̃̄ += Q^ij S̄ Q^klᵀ`; then `d̄ += T_Dᵀ Q̄`,
  `T̄_D += Q̄ dᵀ`.
- The domain's quasi-canonical PAOs at a fixed rank, `S̃_D = V s Vᵀ`: the
  kept-dropped rotation carries `1/(s_a − s_x)` and the normalization
  `s_a^{-1/2}`. The Fock rediagonalization would carry `1/(ε_a − ε_b)`,
  which symmetry makes infinite, but the energy does not depend on which
  orthonormal basis of the kept span it is given: with the whole `φ̄`,
  `Tᵀ (T̄ + 2 F̃_D T φ̄)` is symmetric and that rotation drops out. The code
  takes this route, `pao::invariant_domain_adjoint`, and checks the
  symmetry; no energy gap is needed (`mp2_gradient/notes/pao.md`). The
  code's Löwdin step is the identity in exact arithmetic and has no
  derivative.
- The local fit `K = B^i V⁻¹ B^jᵀ`, with `X_i = V⁻¹ B^iᵀ` (aux × PAO):
  `B̄^i = K̄ X_jᵀ`, `B̄^j = K̄ᵀ X_iᵀ`, `V̄ = −sym(X_i K̄ X_jᵀ)`.
- The transformation is linear in `C_loc`, in `P̃` and in `(μν|K)`; its
  adjoint gives both coefficients' and the three-index density `Γ_{μν,K}`.
- The projector: `P̃ = (1 − C_occ C_occᵀ S) N`, N the columns'
  normalization `(pᵀ S p)^{-1/2}`, `S̃ = P̃ᵀ S P̃`, `F̃ = P̃ᵀ F_ao P̃`, with
  C not assumed orthonormal. `C_occ` holds the core too.

### The localization

Foster–Boys stationarity `Q_ij = 0` is a constraint on the rotation U in
`C_loc = C_val U`. With `mp2/notes/localize.md`'s angle (`i → i + θ_ij j`,
`j → j − θ_ij i`, i < j) the functional's first derivative is
`g_ij = 4 Q_ij`, `Q_ij = Σ_x D^x_ij (D^x_ii − D^x_jj)`, and H, its second
derivative, is symmetric and negative definite at a maximum (its diagonal
is `−16 P_ij`). First the Fock matrix folds in,
`C̄_loc += 2 F_ao C_loc F̄` and `F̄_ao += C_loc F̄ C_locᵀ`. Then, with
`Λ = C_locᵀ C̄_loc`, one linear solve

    H z = −(Λ_ji − Λ_ij)

and the energy's change is `Σ_{i<j} z_ij dg_ij` at fixed U: with
`D̄^x_ij = 4 z_ij (D^x_ii − D^x_jj)`, `D̄^x_ii += 4 z_ij D^x_ij`,
`D̄^x_jj −= 4 z_ij D^x_ij`, symmetrized, the AO dipoles' adjoint is
`C_loc D̄^x C_locᵀ`, `C̄_loc += 2 M^x C_loc D̄^x` (`M^x` the AO dipoles) and
`C̄_val = C̄_loc Uᵀ`. The origin is frozen: it moves the functional by a
constant over a fixed span.

### The SCF

What the reverse pass leaves is `C̄_core`, `C̄_val`, `F̄_ao` and the
integrals' adjoints. The orbitals obey `Cᵀ S C = 1`, Brillouin's condition
`F_ai = 0`, and `F_ci = 0` between the core c and the valence i, which the
frozen core leaves non-redundant; a rotation inside the core or inside the
valence changes nothing. With `G[X] = J[X] − ½ K[X]`, fitted,
`F_ao = h + G[D]`, `D = 2 C_occ C_occᵀ` the SCF's density, and
`A = Cᵀ [C̄_core, C̄_val]`:

1. core-valence, closed form: `z_ci = (A_ci − A_ic) / (ε_c − ε_i)` and
   `F̄ ← F̄_ao − sym(C_core z C_valᵀ)`;
2. occupied-virtual, the z-vector equation: with
   `Y = A + 4 Cᵀ G[F̄] C_occ`,

       (ε_a − ε_i) z_ai + (C_virᵀ G[δD(z)] C_occ)_ai = Y_ai,
       δD(z) = 2 (C_vir z C_occᵀ + h.c.),

   the coupled-perturbed operator of `experimental/host_scf`'s `cphf`
   (its `solve` takes an AO perturbation `h¹` and solves
   `H z = −C_virᵀ h¹ C_occ`, so `h¹ = −S (C_vir Y C_occᵀ + h.c.) S`), and
   `F̄ ← F̄ − ¼ δD(z)`;
3. the energy-weighted density, `Y` re-evaluated at this final `F̄`:
   `W̄_pq = −½ Y_pq` in the core-core and valence-valence blocks,
   `W̄_ci = ε_i z_ci − Y_ic`, `W̄_ai = ε_i z_ai`, contracted with
   `Cᵀ S^x C`.

### The final contraction

    dE/dx = ⟨S̄, S^x⟩ + Σ_k ⟨M̄^k, (M^k)^x⟩ + Σ Γ_{μν,K} (μν|K)^x + ⟨V̄, V^x⟩
          + ⟨F̄, F^(x)⟩ + ⟨C W̄ Cᵀ, S^x⟩

`S̄` is the projector's, the dipoles' term is the Boys condition's (at the
frozen origin), `V = (K|L)`, and `F^(x)` is the Fock matrix's derivative
at fixed D, itself through `T^x`, `V_ne^x`, `(μν|K)^x` and `(K|L)^x`.
A packed adjoint contracted over pairs stored once (`Γ` in
`three_center_gradient::contract_gamma`, the metric's lower triangle)
holds the sum of both orders off the diagonal.

### The hazards

- **A near-degenerate cut.** A kept and a dropped occupation close
  together make `1/(n_a − n_x)` large (and a domain's overlap eigenvalues
  across its rank, `1/(s_a − s_x)`). The derivative is then of a frozen
  energy that really is that steep; a gap at rounding is an error, not a
  number.
- **Smooth only between map changes.** The frozen energy is smooth, but
  the DLPNO surface steps when a map, a pair, a count or a rank changes:
  a finite difference is taken of the frozen energy, not of
  `dlpno_mp2`'s.

## PNO → TNO → QNO

The hierarchy each higher method extends. Each excitation level gets its
own compact virtual space, built from the level below's amplitudes and
truncated by an occupation threshold:

- **PNOs** (pairs ij): the natural orbitals of the pair density of
  semicanonical first-order amplitudes in the pair domain. MP2 and CCSD
  are solved in them.
- **TNOs** (triples ijk): the natural orbitals of a density built from the
  three pairs' amplitudes, in the union of the PNO spaces of ij, jk and
  ik (Riplinger, Sandhoefer, Hansen, Neese 2013). The perturbative
  triples are evaluated in them.
- **QNOs** (quadruples ijkl): the same construction one level up, the
  union of the triples' spaces truncated by its own density. Not in the
  papers above; named here as where the sequence goes.

At each level the sparse maps are the same machinery over a longer index
tuple: the tuple list is prescreened, each tuple's domain is the union of
its members', and the linked-index rule decides the loop order.
