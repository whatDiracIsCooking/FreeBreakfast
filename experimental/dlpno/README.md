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
times one energy's cost. `mp2_hessian/` is the same energy's analytic nuclear
Hessian (`fb-dlpno-mp2-hessian`, "The Hessian" below), complete and closed
out (#6121): within 8e-10 hartree/bohr² of canonical DF-MP2 at zero
thresholds and 4e-8 of the gradient's finite difference at the defaults, its
largest element at the defaults 4.8e-4 from zero thresholds on the water
dimer and 1.2e-4 on butane, the whole matrix 0.60 to 0.63 of the time of `6N`
gradients on both (`mp2_hessian/notes/study.md`). Two things the study asked
for were not met: planning's figures are not all reproduced, and octane's
matrix does not fit in 15 GB, so its cost is not known. Its README has the
port plan and what of it the canonical Hessian already has.
`ccsd/` is the closed-shell DLPNO-CCSD energy
over the same machinery (`fb-dlpno-ccsd`, "What CCSD adds" below), complete and closed out (#5744):
zero thresholds equal canonical DF-CCSD, the defaults recover 99.88% of it on
butane and 99.85% on octane, and its README has the threshold sweeps, the
alkane scaling, the port plan and what a (T) needs. `ccsd_gradient/` is that
energy's analytic nuclear gradient (`fb-dlpno-ccsd-gradient`, "The CCSD
gradient" below), complete and closed out (#6231): within 1e-10 Eh/bohr of
a finite difference of canonical DF-CCSD at zero thresholds and within 1e-11
of one of the frozen energy at the defaults
(`ccsd_gradient/notes/gradient.md`), at about four times one energy's cost,
and at the defaults 1.3e-4 and 1.5e-4 from the canonical gradient on butane
and the water dimer (`ccsd_gradient/notes/study.md`); its README has the
study's tables, the port plan and what a (T) gradient would add.
`ccsd_hessian/` is that energy's analytic nuclear Hessian
(`fb-dlpno-ccsd-hessian`, "The CCSD Hessian" below), complete and closed out
(#6601): within 1.9e-9 hartree/bohr² of the canonical DF-CCSD Hessian at zero
thresholds and within 2.4e-9 of a finite difference of the frozen gradient at
the defaults (`ccsd_hessian/notes/hessian.md` and `hessian_vector.md`); at the
defaults its frequencies are 3.5 cm⁻¹ RMS from the canonical ones on the water
dimer, one soft mode 11.9 out, and 0.87 on butane. **It saves little over
differences**: the whole matrix is 0.83 of the time of `6N` gradients on the
dimer and 0.93 on butane, computed from one timed direction each
(`ccsd_hessian/notes/study.md`).
Its README has the tables, what one check does not show, and the port plan.
`ccsdt/` is
the closed-shell DLPNO-CCSDT energy over `mp2/` and `ccsd/` (`fb-dlpno-ccsdt`, "What CCSDT adds"
below), complete and closed out (#6258): zero thresholds equal canonical
DF-CCSDT on water and its dimer, the defaults recover 99.89% of it on propane,
the largest molecule with a canonical number, and the kept triples are linear
from C4 on; its README has the thresholds against canonical, the alkane
scaling, the port plan with its verdict (not worth filing now) and what a (Q)
or a gradient would need.
`ic_mr_ccsd/` is a local internally contracted multireference CCSD energy over
the same two (`fb-dlpno-ic-mr-ccsd`, "What a multireference adds" below),
complete and closed out (#6332): zero thresholds equal the dense method, which
no outside program has confirmed, and the defaults recover 99.91 to 99.96% of it
on butadiene, butene and hexene. Along a stretched double bond they are not good
enough: an orbital leaving the active region makes a jump of 0.16 millihartree.
The active region stays at 11 orbitals in the 1-alkenes from C4 to C12, and is
still 85% of an iteration there. Its README has the sweeps, the curves and the
port plan. Later methods are meant to take the shared machinery unchanged; this
file is that machinery, in this tree's words, digested from the papers below.
The papers are not in the repository.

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
- A. Jiang, Z. L. Glick, D. Poole, J. M. Turney, C. D. Sherrill,
  H. F. Schaefer, J. Chem. Phys. 161, 082502 (2024): DLPNO-CCSD(T) with the
  TNO machinery `ccsdt/` extends.
- A. Jiang, H. F. Schaefer, J. M. Turney, "Linear-Scaling Local Natural
  Orbital-Based Full Triples Treatment in Coupled-Cluster Theory", J. Chem.
  Theory Comput. (2025), PMC11912218: DLPNO-CCSDT, the source of
  `ccsdt/`'s threshold defaults.
- F. Neese, A. Hansen, D. G. Liakos, J. Chem. Phys. 131, 064103 (2009):
  LPNO-CCSD, the pair natural orbitals of a pair's semicanonical
  amplitudes.
- Y. Guo, K. Sivalingam, E. F. Valeev, F. Neese, "SparseMaps — A systematic
  infrastructure for reduced-scaling electronic structure methods. III.
  Linear-scaling multireference domain-based pair natural orbital N-electron
  valence perturbation theory", J. Chem. Phys. 144, 094111 (2016),
  doi:10.1063/1.4942769: DLPNO-NEVPT2.
- F. Menezes, D. Kats, H.-J. Werner, "Local complete active space
  second-order perturbation theory using pair natural orbitals
  (PNO-CASPT2)", J. Chem. Phys. 145, 124115 (2016), doi:10.1063/1.4963019.
- O. Demel, J. Pittner, F. Neese, "A Local Pair Natural Orbital-Based
  Multireference Mukherjee's Coupled Cluster Method", J. Chem. Theory
  Comput. 11, 3104 (2015), doi:10.1021/acs.jctc.5b00334: a local
  multireference coupled cluster, but not an internally contracted one.
- A local icMRCCSD, which `ic_mr_ccsd/` is: none found.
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

## What CCSDT adds

`ccsdt/` (milestone 125, `fb-dlpno-ccsdt`) is the closed-shell
DLPNO-CCSDT energy over `ccsd/`: T1, T2 and T3 relaxed together, every term
of the triples residual kept.

- **The triples.** ijk, i ≤ j ≤ k and not all equal, is listed when its three
  pairs are kept and at least one is strong.
- **A triple's domain** is the union of its three LMOs' PAO domains at
  `t_cut_do_triples`, and of their fitting domains at `t_cut_mkn_triples`,
  whole atoms. The integrals transformed for the pairs cover it.
- **The TNOs** are the natural orbitals of `(D^ij + D^jk + D^ik) / 3`, the
  three pair densities of the converged doubles carried into the triple's
  domain, cut by occupation and recanonicalized.
- **The (T0) energy has three uses** and is never the answer. In the loosest
  TNOs it screens the triples: one below `t_cut_triples` is dropped and its
  energy kept (`ΔE_screened`). In the tightest it sorts the rest: the
  largest that cover `strong_fraction` of it are strong, and are iterated in
  more TNOs than the weak ones. Its change between the tightest and the
  iterated TNOs is the correction for the truncation, `ΔE_TNO`.
- **Which space holds what.** T1 and T2 stay where `ccsd/` has them. T3 of
  ijk, and every integral of its residual, are in the triple's TNOs; the
  other amplitudes, another triple's T3 among them, are carried there by
  overlaps, made each time and not stored. The T3 · T2 intermediates sum over
  triples of their own, so they are kept elsewhere: the one with one open
  virtual over the redundant PAOs, exactly, and the one with three in an LMO's
  singles space, a truncation (`ccsdt/notes/quadratic.md`).
- **The feedback.** Each triple adds to its LMOs' singles residuals and to the
  strong pairs' doubles residuals, formed in its TNOs and carried out, also to
  pairs that share only one LMO with it. A weak pair's doubles stay fixed.
- **What is held.** T3, and as many triples' integrals and DIIS vectors as two
  memory caps allow; the other integrals are made again each iteration, with
  the same bits (`ccsdt/notes/store.md`).

| Step | Rule | Threshold | Default |
|---|---|---|---|
| triple's PAO domain | an LMO's atoms by `DOI(i, μ̃)` | `t_cut_do_triples` | 1e-2 |
| triple's fitting domain | an LMO's atoms by population | `t_cut_mkn_triples` | 1e-2 |
| screening TNOs | occupation at least the cutoff | `t_cut_tno_pre` | 1e-7 |
| screening | below the cutoff a triple is dropped at its screening energy | `t_cut_triples` | 1e-7 Eh |
| accurate TNOs | occupation at least the cutoff | `t_cut_tno` | 1e-9 |
| strong triples | the largest (T0) energies that cover this share | `strong_fraction` | 0.9 |
| iterated TNOs | cutoff × `t_cut_tno`, strong and weak | `tno_strong_scale`, `tno_weak_scale` | 10, 100 |

At `CcsdtThresholds::zero()` the energy is canonical DF-CCSDT over the same
fitting set (`ccsdt/tests/energy.rs`: water to 1.6e-11 Eh, its dimer to
2.4e-12).

What the thresholds cost, on propane against canonical DF-CCSDT
(`ccsdt/README.md`, "Accuracy"; one run each, four threads):

| Thresholds | Recovery | E − canonical (Eh) | of it, CCSD | Seconds |
|---|---|---|---|---|
| the defaults | 99.892% | 5.50e-4 | 5.02e-4 | 319 |
| `t_cut_tno` 1e-8 | 99.897% | 5.25e-4 | 5.02e-4 | 124 |
| `t_cut_tno` 1e-10 | 99.887% | 5.74e-4 | 5.02e-4 | 606 |
| `t_cut_pno` 1e-6 | 99.828% | 8.74e-4 | 7.24e-4 | 232 |
| `t_cut_pno` 1e-7 | 99.943% | 2.88e-4 | 2.83e-4 | 493 |
| `t_cut_pno` 1e-7, `t_cut_tno` 1e-10 | 99.939% | 3.12e-4 | 2.83e-4 | 816 |
| tighter pairs, domains, PNOs and TNOs | 99.980% | 9.95e-5 | 1.08e-4 | 1187 |

CCSD's cutoffs hold nearly all of the error. That a looser `t_cut_tno` looks
better is two errors cancelling: `ΔE_TNO` gives back too much. What CCSDT adds
to CCSD(T) on propane is −8.27e-4 Eh, so at the defaults the error of the
total is two thirds of it.

## What a multireference adds

`ic_mr_ccsd/` (milestone 127, `fb-dlpno-ic-mr-ccsd`) is the energy of one
singlet over a CASSCF reference, its CI vector c relaxed. The dense method is
[`../ic_mr_ccsd`](../ic_mr_ccsd/README.md)'s recommended icMRCCSD: the second
commutator in the residual, the energy and the effective Hamiltonian, and the
metric of the shifted doubles cut absolutely at 2η. Its README has how good it
is and where it is not.

- **The split.** The residual is `ccsd/`'s, over every pair of the molecule at
  the CASSCF's generalised Fock matrix F⁰, plus an **active part**, every term
  with an active label. So the terms with no active label are complete
  closed-shell CCSD, not cut at the second commutator: the one difference from
  the dense method above.
- **The region.** The active part exists only for the LMOs near the active
  space, those whose first-order pair energy with it is at least
  `t_cut_active` in magnitude: 11 of them in the 1-alkenes from C4 to C12. The
  first-order energies of the rest are kept (`ΔE_active`). A pair with an end
  outside the region takes no active part.
- **How the active part is made.** Dense, by one executor from the generated
  term lists, over one virtual basis of the region, its integrals from a B
  fitted over the region's own lists, under a cap on memory.
- **What joins the two.** One set of singles, and the region's `Sir` is also
  given the singles' closed-shell residual that comes from outside the region:
  the plain double overlaps the single, so without it the energy moves by what
  the region leaves out.
- **The active orbitals** are never localized or truncated.

The amplitudes live in natural orbitals, a space for each LMO, pair or the
active space alone, and are carried into the region's basis and out. A space is
cut from first-order densities. **A class whose own density cannot span its
space takes another's beside it**; without that no cutoff but zero gives the
orbitals back (`ic_mr_ccsd/notes/spaces.md`):

| Space | Classes | Density |
|---|---|---|
| PNO(ij) | `Sijrs` | `ccsd/`'s own |
| V(ij) | `Sijr` | its own, and PNO(ij)'s |
| W(i) | `Srsi` | its own |
| W(A) | `Srs` | its own |
| V(i) | `ia`, `Sir` | their own, and the pair (i, i)'s |
| V(A) | `at`, `Sr` | their own, and W(A)'s |

A single and the double projected off it share one space, V(i) or V(A).

| Step | Rule | Threshold | Default |
|---|---|---|---|
| natural orbitals | occupation at least the cutoff | `ccsd.mp2.t_cut_pno` | 1e-7 |
| V(i), V(A) and V(ij) | the same, the cutoff × this | `ccsd.singles_pno_scale` | 0.03 |
| region | first-order pair energy with the active space at least the cutoff | `t_cut_active` | 1e-4 Eh |
| metric | eigenvalue over 2η, absolute; not a local cutoff | `eta` | 1e-4 |

The rest are `ccsd/`'s. The presets move `t_cut_active` with `t_cut_pairs`:
1e-3, 1e-4 and 1e-5 for Loose, Normal (the defaults) and Tight, `t_cut_pno`
1e-6, 1e-7 and 1e-8. For a curve take `t_cut_pno` 1e-8 and `t_cut_active` 1e-5.

At `MrThresholds::zero()`, which keeps `eta`, the energy is the dense method's
over the same fitting set. It covers singlets, one state, energies and at most
four active orbitals, with a frozen core.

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

## The Hessian

`mp2_hessian/` (milestone 120, `fb-dlpno-mp2-hessian`) is the analytic
nuclear Hessian of the DLPNO-MP2 correlation energy: "The gradient"
differentiated once more, forwards, along one nuclear direction v at a
time. The notation is that section's. Beside it, `X^v` is X's derivative
along v, in X's own layout, and `X^(x)`, `X^(xy)` are an integral's
derivatives at fixed coefficients. Every equation below is held by the
module that implements it; one found wrong is corrected here.

### What is differentiated twice

The same frozen energy, `E_iterated + ΔE_PNO`: `H v` is the derivative
along v of `gradient::frozen_gradient`, with every map, pair, partner list,
PNO count, `s_cut` rank and the dipoles' origin held at the reference
geometry, while the SCF, the LMOs, the PAOs, the PNOs and the amplitudes
follow. `ΔE_DIP` and the SCF energy are left out, as the gradient leaves
them out; only the frequencies add the DF-RHF Hessian.

### Forward over reverse

The gradient is a forward pass, a reverse pass and one contraction. Every
forward stage gets a tangent, every adjoint gets a tangent, and `H v` is
the contraction differentiated once:

    (H v)_x = Σ_X [ ⟨X̄^v, X^(x)⟩ + Σ_y ⟨X̄, X^(xy)⟩ v_y ]     X = S, M^k, (μν|K), V
            + ⟨F̄^v, F^(x)[D]⟩ + ⟨F̄, G^(x)[D^v]⟩ + Σ_y ⟨F̄, F^(xy)[D]⟩ v_y
            + ⟨(C W̄ Cᵀ)^v, S^(x)⟩ + Σ_y ⟨C W̄ Cᵀ, S^(xy)⟩ v_y,

`F̄` and `W̄` the relaxed ones of "The SCF", D the SCF's density. The terms
in `X^(xy)` are one matrix, the same for every direction. No second-order
quantity (`U^{xy}`, `T^{xy}`) appears. H is symmetric though the form is
not: the asymmetry of the assembled matrix is a check on every term in it.

### The frames

Each kept space is an orthonormal basis of a span, and the energy does not
depend on which one, **provided the Fock block over it is carried whole**
(`φ = T_Dᵀ F̃ T_D`, `f = dᵀ φ d`) and K and the overlaps turn with it. So
the derivative may be taken in any basis that moves smoothly and is the
forward code's at the reference. The one used moves only by its turn into
the dropped space, and has no rotation within the kept one:

- a domain, `S̃_D = V s Vᵀ`, k kept, x dropped, `T_D = V_k R`:

      η_xk = (V_xᵀ S̃_D^v V_k)_xk / (s_k − s_x),
      T_D^v = −½ T_D (T_Dᵀ S̃_D^v T_D) + V_x η R,
      φ^v = T_D^vᵀ F̃_D T_D + T_Dᵀ F̃_D^v T_D + T_Dᵀ F̃_D T_D^v;

  its first term keeps `T_Dᵀ S̃_D T_D = 1`;
- a pair's PNOs, `d = U W`, X the dropped eigenvectors of the pair density
  D^ij:

      θ_xa = (Xᵀ D^{ij,v} U)_xa / (n_a − n_x),   d^v = X θ W,
      f^v = d^vᵀ φ d + dᵀ φ^v d + dᵀ φ d^v;

- the occupied orbitals, core and valence apart: `U^v = −½ Cᵀ S^v C` inside
  each.

**Which denominators this leaves out.** `1/(ε_a − ε_b)` and `1/(e_a − e_b)`
come only from asking a Fock block to stay diagonal, `1/(n_a − n_b)` and
`1/(s_a − s_b)` only from asking each kept, or each dropped, vector to stay
an eigenvector. Neither is asked, so none appears, and an exact degeneracy
inside a set is no special case. The price is that `φ^v` and `f^v` are whole
matrices, and that every ε and e the gradient reads off a diagonal is
differentiated as `φ` or `f`. The denominators left are `n_a − n_x` and
`s_k − s_x` across a cut, the amplitudes' `Δ_ab`, and the SCF's
`ε_a − ε_i` and `ε_c − ε_i`.

A check therefore compares what the frame drops out of: `T_D T_Dᵀ`,
`T_D φ T_Dᵀ`, `d dᵀ`, `d f dᵀ`, `Q T^ij Qᵀ`, and the pair stage's outputs,
which are adjoints of frame-free inputs. Over a molecule's redundant PAOs it
compares them between two of the reference's `S̃`: `T_D` and Q reach
`s^{-1/2}` along a domain's near-null combinations, and a difference carries
its rounding there (`mp2_hessian/notes/pair_stage.md`).

### The forward tangents

**The orbitals** (`orbital_response`), `C^v = C U^v`, with
`Ŝ = Cᵀ S^v C` and `F̂ = Cᵀ (F^(v)[D] + G[D^v]) C`, a virtual, i and j
occupied, c core:

    F̂_ai + (ε_a − ε_i) U_ai − ε_i Ŝ_ai = 0,   U_ia = −U_ai − Ŝ_ai,
    D^v = δD(U_ai) − 2 C_occ Ŝ_occ C_occᵀ,   F_ao^v = F^(v)[D] + G[D^v],

the coupled-perturbed equations, since `D^v` holds `U_ai`. Then in closed
form, i a valence orbital here, `U_ci = (F̂_ci − ε_i Ŝ_ci) / (ε_i − ε_c)`
and `U_ic = −U_ci − Ŝ_ci`. The Fock matrix over the moving orbitals,
`F̂ + U^vᵀ ε + ε U^v`, has whole core-core, valence-valence and
virtual-virtual blocks, and zero ones between them.

**The LMOs** (`localize`). At fixed rotation U the condition moves by
`4 Q^v`; the turn κ that restores it is `H κ = −4 Q^v`, H the Boys Hessian,
and

    C_loc^v = C_val^v U + C_loc A(κ),   A_ji = κ_ij = −A_ij, i < j;

`F_ij^v` and the LMO dipoles' `D^{x,v}` are the product rule.

**The PAOs** (`projector`): `P₀^v = −(C^v Cᵀ S + C C^vᵀ S + C Cᵀ S^v)`, C
the occupied orbitals, and, a column at a time with `q_μ = N_μ p₀_μ^v`,
`p_μ^v = q_μ − (p_μᵀ S q_μ + ½ p_μᵀ S^v p_μ) p_μ`; `S̃^v` and `F̃^v` are the
product rule.

**The slabs** (`transform`) are linear in each of `(μν|K)`, `C_loc` and
`P̃`: three transformations over the frozen maps, one argument replaced in
each. An element outside a map has no first-order value either.

**The fit** (`local_fit`), `X_i = V⁻¹ B^iᵀ`:

    K^v = B^{i,v} X_j + X_iᵀ B^{j,v}ᵀ − X_iᵀ V^v X_j.

**The pair density** (`pno`), at `k = T_Dᵀ K T_D`:

    T^v = −[k^v + φ^v T + T φ^v − (F_ii^v + F_jj^v) T] / Δ,

and `D^{ij,v}` from it by the product rule. `ΔE_PNO`'s derivative needs no
`T^v`: it is the partials of "The amplitudes" paired with the inputs'
tangents.

**The iterated amplitudes** (`amplitudes`). Write the residual equations as
`R(T) = K + L T = 0`, L linear. Then

    L T^v = −(K^v + L^v T),

`L^v` through every coefficient: `f^v` whole, `F_ij^v` with its diagonal,
and `S^v` on both sides of a partner's amplitudes.

### The reverse tangents

Each is the product rule over its adjoint's closed form; what is more than
that:

- **The partials** (`partials`): `K̄^v = 2 T̃^v`, `f̄^v = D[T]^v`, and the
  partner terms of `S̄` and `F̄_ij` with each factor moved in turn.
- **The PNO chain** (`pno_adjoint`). `d̄ += 2 φ d f̄` and `φ̄ += d f̄ dᵀ` are
  differentiated with `φ^v` whole. The division by Δ is an equation in φ,
  `φ λ + λ φ − (F_ii + F_jj) λ = T̄`, so

      λ^v = [T̄^v − φ^v λ − λ φ^v + (F_ii^v + F_jj^v) λ] / Δ.

- **The PNO space** (`subspace`): `D̄ = sym(X Y Uᵀ)`, where Y solves the
  Sylvester equation `Y N_k − N_x Y = Xᵀ d̄ Wᵀ`, `N_k = Uᵀ D^ij U` and
  `N_x = Xᵀ D^ij X`. In the frame above `U^v = X θ`, `X^v = −U θᵀ` and
  `W^v = 0`, so

      Y^v N_k − N_x Y^v = Xᵀ d̄^v Wᵀ − θ Uᵀ d̄ Wᵀ − Y N_k^v + N_x^v Y,
      N_k^v = Uᵀ D^{ij,v} U,   N_x^v = Xᵀ D^{ij,v} X,
      D̄^v = sym(X Y^v Uᵀ + X^v Y Uᵀ + X Y U^vᵀ),

  divided by the same `n_a − n_x`.
- **The domain** (`domain_adjoint`), with `M = T̄_D + 2 F̃_D T_D φ̄`: the
  same, the bracket `V_xᵀ M Rᵀ / (s_k − s_x)` the solution of a Sylvester
  equation in the kept and dropped blocks of `S̃_D`, `V_k^v = V_x η`,
  `V_x^v = −V_k ηᵀ` and `R^v = −½ R (T_Dᵀ S̃_D^v T_D)`.
- **The fit** (`local_fit`), through `X_i^v = V⁻¹ (B^{i,v}ᵀ − V^v X_i)`.
- **The localization** (`localize_adjoint`), whose one solve is
  differentiated:

      H z^v = −(Λ_ji − Λ_ij)^v − H^v z.

  `H z` is quadratic in the LMO dipoles, so `H^v z` is a polarization of the
  Boys Hessian-vector product, not a third derivative written by hand.
- **The SCF** (`relax`). `A^v = U^vᵀ A + Cᵀ C̄^v` takes the whole `U^v`, the
  virtual columns' `U_ab = −½ Ŝ_ab` too. Every `ε_p` of "The SCF" is a block
  of the first-order Fock matrix: the core-valence multipliers obey
  `F_cc z − z F_vv = A_cv − A_vcᵀ` and are differentiated and divided by the
  same `ε_c − ε_i`, and the z-vector equation gives

      H z^v = Y^v − H^v z,

  `H^v z` holding the blocks' change, G over the moving orbitals and G's own
  geometry derivative `G^(v)`, as `Y^v` does.

### The solves of one direction

Five, each with an operator the gradient's code already solves with; only
the right-hand sides are new:

| Solve | For | Operator |
|---|---|---|
| the coupled-perturbed equations | `U^v` | `host_scf`'s `cphf` |
| the Boys response | the LMOs' turn κ | `boys::solve` |
| the first-order residual equations | `T^v` | `mp2`'s `residual::solve`, `f_cut = 0` |
| the first-order Boys multipliers | the localization's `z^v` | `boys::solve` |
| the first-order orbital multipliers | the SCF's `z^v` | `host_scf`'s `cphf` |

The two multipliers' solves can be spared when every direction's `U^v` and κ
are at hand: what is linear in `z^y` sums to `⟨z^y, B^x⟩`, `B^x` the
coupled-perturbed right-hand side, and `z^y = H⁻¹ r^y`, so it is
`⟨r^y, U^x⟩`. The LMOs' turn solves `H κ^x = −4 Q^x`, so the Boys
multipliers' part has the other sign:

    H_xy = H_xy[z^y = z_loc^y = 0] + ⟨r^y, U_vo^x⟩ − ⟨r_loc^y, κ^x⟩.

That is `interchange`, the 2n+1 form of `docs/mp2_hessian.md`, for the whole
matrix: `3N` orbital solves and not `6N`. The core-valence multipliers are a
division and stay.

### What drops

- **The amplitudes' multiplier.** `R(T) = 0` holds at every displaced point,
  so the Hylleraas functional is stationary all along the path and the
  gradient's expression, with no multiplier in it, is what is
  differentiated. `T^v` enters the adjoints' tangents; no adjoint of T is
  ever formed.
- **The antisymmetric part of `dᵀ d̄`**, and of a domain's `T_Dᵀ M`. After
  the `f̄` step each is zero at every point of the path, so its derivative is
  too: nothing answers to a rotation of the kept space. It is computed and
  checked, not used, relative to the gradient's own terms as well as the
  tangent's: along a translation the tangent's are rounding.
- **Every term in a condition that holds at each displaced point**: `R = 0`,
  `Q_ij = 0`, `F_ai = 0` and `F_ci = 0`. The gradient's formulas drop them,
  and the derivative of such a term is zero as well, not only its value.

### The hazards

- **A cut's gap enters squared.** θ carries `1/(n_a − n_x)` and `Y^v`
  divides by it again: `1/(n_a − n_x)²`, and `1/(s_k − s_x)²` in a domain.
  "The gradient" meets gaps of 2.5e-10 at the defaults on butane. The errors
  are the gradient's: a gap at rounding is an error, not a number.
- **The differenced reference feels the gap too**, truncation at a wide step
  and rounding at a narrow one. Measured while planning, at the defaults:
  the four-point Hessian of the water dimer is symmetric to 3.6e-7
  hartree/bohr² at 5e-3 bohr and to 5.4e-10 at 1e-3 (#6093), and butane's
  two-point one to 3.3e-8 at 1e-3 and only 6.2e-8 at 5e-4 (#6117). 1e-3 is
  the step.
- **It is the frozen energy's Hessian.** Between two geometries whose maps,
  counts or ranks differ the DLPNO surface steps, and no Hessian sees that.

## The CCSD gradient

`ccsd_gradient/` (milestone 123, `fb-dlpno-ccsd-gradient`) is the analytic
nuclear gradient of the DLPNO-CCSD correlation energy, `ccsd/`'s pipeline
differentiated in reverse, built and closed out (#6231). The notation is "The
gradient"'s, and only what CCSD adds to that section is here. K, L are fitting functions, k, l, m
LMOs, a to d orbitals of the space at hand; p and q are kept pairs `[i, j]`,
`i ≤ j`, stored once; e is one of a pair's two ends; `x^e` is a pair's
matrix with end e's orbital first (x or `xᵀ`); `u = 2t − tᵀ` for a doubles
block and `L[K] = 2K − Kᵀ` for an exchange block. Every equation below was
written before the code and is now a module's, checked by that module's test
against a finite difference of its forward; none was found wrong, and the
whole passes both gates of `ccsd_gradient/README.md`, "The close-out":

| Here | In `ccsd_gradient` |
|---|---|
| "What is differentiated in CCSD" | `frozen` |
| "The Lagrangian" | `lambda::solve`, over `residual::Point::transpose` |
| "The energy backwards", "The weak pairs" | `energy` |
| "The carries", "The spaces' adjoints" | `spaces` |
| "The residual backwards" | `own_terms` (the ladder, the exchange part), `fock`, `ring`, `singles`, put together by `residual` |
| "The dressing backwards" | `dress` |
| "The fitted blocks" | `blocks` |
| "Two cuts of one density" | `pno`; every pair's chain and the pair stage as a whole, `pairs` |
| "The two new transformations" | `transform_vv`; the orbital stage as a whole, `orbitals` |
| "The dropped pairs" | `crude` |
| the whole | `gradient::gradient`, or `frozen_gradient` at captured choices |

### What is differentiated in CCSD

`E_frozen = E_CCSD + E_weak + ΔE_PNO + ΔE_crude`, `ccsd/`'s own sum less
`ΔE_DIP`, as a function of what "The gradient" lists. Frozen at the
reference geometry, beside every map, rank and pair PNO count: each pair's
class (strong, weak, dropped), each LMO's singles count, the crude pass's
maps, and the dipoles' origin. **`f_cut` is 0**: `ccsd/` decides it on `G_kj`,
which holds the doubles, so it could switch inside a difference, and it
saves no work there. The SCF's own gradient is not included.

`F_ia` is zero by Brillouin's theorem at every displaced SCF too. `ccsd/`
never forms it, so it is no input and has no adjoint.

### The Lagrangian

    L = E_frozen + Σ_i ⟨λ_i, R_i⟩ + Σ_{p strong} ⟨Λ_p, R_p⟩

`R_i` over i's singles space, `R_p` over p's PNOs, each strong pair's one
stored residual met once. (So an off-diagonal `Λ_p` is twice the `λ_ij^ab` of
a sum over ordered pairs.) `∂L/∂λ = 0` is the amplitude equations; the Λ
equations are `∂L/∂t = 0`:

    ∂E_CCSD/∂t + Jᵀ λ = 0,   J = ∂R/∂t of the truncated residual,

over the singles and the strong pairs' doubles. `Jᵀ` is **the exact
transpose of the truncated PNO residual**, every carry between spaces and
every choice of the space that holds an integral included, never the
canonical Λ equations projected into the PNOs: the two agree only in
complete spaces, and only the first makes `∂L/∂x` the derivative of
`E_frozen`. J is not symmetric, so unlike MP2's amplitudes these need a
solve of their own. Its diagonal is the amplitudes', so
`λ −= (∂L/∂t) / Δ` is the same Jacobi step, `Δ` being `f_aa − F_ii` or
`f_aa + f_bb − F_ii − F_jj`.

**A diagonal pair's `t_ii` is symmetric**, and the forward code reads it as
such in more than one way (`fock`'s `particle` and `hole` count one order of
it). Only the symmetric part of `t̄_ii` has a meaning: a check moves
`t_ii` symmetrically, the Λ equations take `sym(t̄_ii)`, and `Λ_ii` is
symmetric.

**No other amplitude needs a solve.** Each is semicanonical, a division:

- a weak pair's `t_w = −k / Δ` in its PNOs is read by the strong residuals.
  Its multiplier is `λ_w = −t̄_w / Δ`, "The weak pairs" below;
- `E_weak`, `ΔE_PNO` and `ΔE_crude` are sums of semicanonical pair energies,
  each stationary in its own amplitudes (the Hylleraas functional of one
  uncoupled pair), so `2 T̃`, `D[T]` and `−⟨T̃, T⟩` are their whole partials.

At the solution every integral, Fock and overlap adjoint is a partial of L at
fixed t and λ. **One reverse function per forward one, used twice**: for
`t̄` in the iterations, and for everything else in one pass after them. The
iterations do need the dressed blocks' adjoints, which reach `t̄_1` through the
dressing; what they leave out is `B̄_kc`'s and the overlaps', and everything
undressed.

### The energy backwards

`E_p = (2 − δ_ij) ⟨τ, L[K]⟩`, `τ = t_p + t_i t_jᵀ`, K the pair's
**undressed** `(ia|jb)` and `t_i`, `t_j` the singles carried into p:

    t̄_p += (2 − δ) L[K],   t̄_i += (2 − δ) L[K] t_j,   t̄_j += (2 − δ) L[K]ᵀ t_i,
    K̄ = (2 − δ) L[τ].

Wherever `K = B_iᵀ B_j` (`B_i` the matrix `B^K_ic`, K by c), an exchange
block's adjoint goes back by

    B̄_i += B_j K̄ᵀ,   B̄_j += B_i K̄.

### The carries

With `S = S^{p,q}`, the two maps every coupling is made of:

    Y = S x S^{q,p}:           x̄ = Sᵀ Ȳ S,            S̄ = Ȳ S xᵀ + Ȳᵀ S x
    Y = S^{p,q} X S^{r,p}:     X̄ = S^{q,p} Ȳ S^{p,r},  S̄^{p,q} = Ȳ S^{p,r} Xᵀ,  S̄^{p,r} = Ȳᵀ S^{p,q} X

An overlap's adjoint is kept once a pair of spaces: what is found for
`S^{q,p}` is transposed into `S^{p,q}`'s. A space's overlap with itself is
the identity at every geometry and has no adjoint.
A block read as `x^e` hands its adjoint back turned the same way, and
wherever u is read, `t̄ += 2 ū − ūᵀ`.

The singles: `t_k` in pair p is `S^{k,p}ᵀ t_k`, in i's singles space
`S^{i,k} t_k`. So `t̄_k += S^{k,p} t̄_k^{(p)}`, `S̄^{k,p} += t_k (t̄_k^{(p)})ᵀ`;
and `t̄_k += S^{i,k}ᵀ t̄_k^{(i)}`, `S̄^{i,k} += t̄_k^{(i)} t_kᵀ`.

### The residual backwards

The forward makes two passes, `parts` of every pair (its dressed blocks
read once) and then the couplings. The reverse makes them in the opposite
order: every strong pair's `Λ_p` and every `λ_i` through the couplings, onto
every pair's parts; then, a pair at a time, its parts and its own terms onto
the dressed blocks, and those through the dressing. Blocks are dressed (B̃,
F̃) unless said otherwise; `B_kc` is the same either way. `Λ = Λ_p`.

**`ladder`**, `R = Σ_K B̃^K t B̃^Kᵀ`, `B̃^K` the matrix `B̃^K_ac`:

    t̄ += Σ_K B̃^Kᵀ Λ B̃^K,   B̃̄^K += Λ B̃^K tᵀ + Λᵀ B̃^K t.

**`ring`, the exchange part.** With `I^e_ac,k = Σ_K B̃^K_ac B̃^K_ke` and
`t_ek`, e's orbital first, carried into p's space, the forward is
`R = h⁰ + (h¹)ᵀ`, `f = 1 − e`,

    h^e_ab = −Σ_kc I^e_ac,k t_fk^bc − Σ_kc I^f_ac,k t_ek^cb.

Backwards, over both e, `Λ⁰ = Λ`, `Λ¹ = Λᵀ`:

    Ī^e_ac,k −= Σ_b Λ^e_ab t_fk^bc,         Ī^f_ac,k −= Σ_b Λ^e_ab t_ek^cb,
    t̄_fk^bc −= Σ_a Λ^e_ab I^e_ac,k,         t̄_ek^cb −= Σ_a Λ^e_ab I^f_ac,k,
    B̃̄_ac += Σ_ke Ī^e_ac,k B̃_ke,            B̃̄_ke += Σ_ac Ī^e_ac,k B̃_ac,

the `t̄_ek` through the carry. A diagonal pair runs both e over its one
orbital, as the forward does.

**`fock`, the couplings.** `R = driving + t Aᵀ + A t + Σ_q S (c₀ t_q +
c₁ t_qᵀ) Sᵀ` with `A = F̃_vv − Σ_q S particle_q Sᵀ`, q = kl over p's
neighbours, and `G_ke = F̃_ke + g_k,e`, `g = hole_fock`:

    c₀ = W_kl − [k = i] G_l,j − [l = j] G_k,i,
    c₁ = W_lk − [l = i] G_k,j − [k = j] G_l,i,   absent for k = l.

Backwards, with `Z = Sᵀ Λ S` (one carry a pair) and `x = c₀ t_q + c₁ t_qᵀ`:

    driving‾ += Λ,   t̄_p += Λ A + Aᵀ Λ,   Ā = Λᵀ t_p + Λ t_pᵀ,   F̃̄_vv += Ā,
    particle‾_q −= Sᵀ Ā S,   S̄ −= Ā S particle_qᵀ + Āᵀ S particle_q,
    t̄_q += c₀ Z + c₁ Zᵀ,     S̄ += Λ S xᵀ + Λᵀ S x,
    c̄₀ = ⟨Z, t_q⟩,   c̄₁ = ⟨Zᵀ, t_q⟩,
    W̄_kl += c̄₀,   W̄_lk += c̄₁,   each Ḡ of a bracket −= its c̄,
    F̃̄_ke += Ḡ_ke,   ḡ_k,e += Ḡ_ke;

then `hole_fock` backwards, once every strong pair is in:
`hole‾_p[k, e] += ḡ_k,e` for every k of p's list, weak pairs too.

**`fock`, one pair's parts**, `K = (ia|jb)`, `v_e` and `o_e` the matrices
`B̃^K_ae` and `B̃^K_ke` of end e:

- `driving = v_iᵀ v_j`: `v̄_i += v_j driving‾ᵀ`, `v̄_j += v_i driving‾`;
- `W = o_iᵀ o_j + Σ_Kcd t_cd B_kc B_ld`: `ō_i += o_j W̄ᵀ`, `ō_j += o_i W̄`,
  `t̄_cd += Σ W̄_kl B_kc B_ld`, `B̄_kc += Σ_ld W̄_kl t_cd B_ld`,
  `B̄_ld += Σ_kc W̄_kl t_cd B_kc`;
- `particle = u Kᵀ`, and `+ uᵀ K` for i ≠ j; with P̄ its adjoint:
  `ū += P̄ K`, `K̄ += P̄ᵀ u`, and for i ≠ j `ū += K P̄ᵀ`, `K̄ += u P̄`;
- `hole`, for `G_kj` the sum `Σ_Kd B_kd z_d`, `z = B_i u`; with h̄ its
  adjoint and `H^K_d = Σ_k h̄_k B^K_kd`: `B̄_kd += h̄_k z_d`,
  `B̄_i += H uᵀ`, `ū += B_iᵀ H`. For i ≠ j, `G_ki`'s is the same with `B_j`
  for `B_i` and `uᵀ` for u, so `ū += Hᵀ B_j`. (i = j has the first alone.)

**`ring`, the couplings.** The linear part of k, `R += ½ S₁ D S₂ uᵀ S₃ᵀ` with
`D = D⁰(ik)`, `u = u_jk` (j first), `S₁ = S^{p,ik}`, `S₂ = S^{ik,jk}`,
`S₃ = S^{p,jk}`, and its partner, i and j exchanged and the result
transposed. With `Ȳ = ½ Λ` (`½ Λᵀ` for the partner) and `Z = S₁ᵀ Ȳ S₃`:

    D̄ += Z u S₂ᵀ,   ū += Zᵀ D S₂,   S̄₂ += Dᵀ Z u,
    S̄₁ += Ȳ S₃ (D S₂ uᵀ)ᵀ,   S̄₃ += Ȳᵀ S₁ D S₂ uᵀ.

The quadratic part is `½ Q + Qᵀ + ½ Σ_k M^D_k u_jkᵀ S₃ᵀ`,
`Q = Σ_k M^C_k t_jk S₃ᵀ`, t and u of jk with j first, and the forward's sums
over l at fixed k, over PNO(p) by PNO(jk), t and u of il with i first,
`E = (kc|ld)` in PNO(kl) with k first:

    M^C_k = Σ_l S₁ t_ilᵀ S₂ E S₄ᵀ,   M^D_k = Σ_l S₁ u_il S₂ L[E]ᵀ S₄ᵀ,
    S₁ = S^{p,il},   S₂ = S^{il,kl},   S₄ = S^{jk,kl}.

The adjoint runs the same nest backwards. **At each k**, with
`Q̄ = ½ Λ + Λᵀ`, `Y = Q̄ S₃` and `Y′ = ½ Λ S₃`:

    t̄_jk += (M^C)ᵀ Y,   ū_jk += Y′ᵀ M^D,   S̄₃ += Q̄ᵀ M^C t_jk + ½ Λᵀ M^D u_jkᵀ,
    M̄^C = Y t_jkᵀ,     M̄^D = Y′ u_jk;

**then at each l**, with `x = S₁ᵀ M̄^C S₄`, `y = S₁ᵀ M̄^D S₄`,
`m = t_ilᵀ S₂ E`, `m′ = u_il S₂ L[E]ᵀ` and `N = S₂ᵀ u_ilᵀ y`:

    t̄_il += S₂ E xᵀ,   ū_il += y L[E] S₂ᵀ,   Ē += S₂ᵀ t_il x + 2 Nᵀ − N,
    S̄₂ += t_il x Eᵀ + u_ilᵀ y L[E],
    S̄₁ += M̄^C S₄ mᵀ + M̄^D S₄ m′ᵀ,   S̄₄ += (M̄^C)ᵀ S₁ m + (M̄^D)ᵀ S₁ m′.

No third occupied sum appears: `M^C_k` and `M^D_k` are the forward's, made
first, and `M̄^C`, `M̄^D` are carried once a (k, l).

**`ring`, one pair's parts.** `D⁰_e = 2 v_eᵀ B_k`, k the other end:
`v̄_e += 2 B_k D̄_eᵀ`, `B̄_k += 2 v_e D̄_e`; and `(ia|jb)`, its `Ē` turned back
to i first and added to `fock`'s K̄.

**`r1`.** `R_i = F̃_ai + Σ_p S^{i,p} r_p[:, i]`, `F̃_ai` from the **second**
set of blocks, the diagonal pair's in i's singles space:

    F̃̄_ai = λ_i in that set (end 0 alone),
    r̄_p[:, i] = S^{i,p}ᵀ λ_i,   S̄^{i,p} += λ_i r_p[:, i]ᵀ.

One pair's `r`, per end e = i with the other end k (once for a diagonal
pair), through `M^K_d = Σ_c B^K_kc u^e_dc`:

    r[:, i] += Σ_Kd B̃_ad M_d + Σ_c u^e_ac F̃_kc,     r[a, m] −= Σ_K M_a B̃_em, every m.

Backwards, `ρ = r̄[:, i]`:

    M̄_d = Σ_a B̃_ad ρ_a − Σ_m B̃_em r̄[d, m],
    B̃̄_ad += ρ_a M_d,   B̃̄_em −= Σ_a M_a r̄[a, m],   F̃̄_kc += Σ_a ρ_a u^e_ac,
    B̄_kc += Σ_d M̄_d u^e_dc,   ū^e_dc += Σ_K M̄_d B_kc + ρ_d F̃_kc.

### The dressing backwards

`dress` maps a pair's undressed B, its SCF Fock blocks `F_ke` and `F_ac`,
the singles `t_k^a` in its space and `j = L⁻¹ 2X|_{ij}` to B̃ and F̃. With
`W_kl = Σ_c B_kc t_l^c` and `V_ak = Σ_c B_ac t_k^c`, and F′ the Fock blocks
with the mean field in, the reverse is its three steps backwards, W, V and
F′ formed again. A B without a tilde is undressed, `B_ke` is the block `oo`
and `B_ae` the block `vo`. An adjoint starts as the dressed quantity's and
ends as the undressed one's; each line reads the ones above it.

3. The creation indices:

       t̄_k^a −= Σ_e F̄_ae F̃_ke + Σ_c F̄_ac F′_kc + Σ_Ke B̄_ae B̃_ke + Σ_Kc B̄_ac B_kc,
       F̄_ke −= Σ_a t_k^a F̄_ae,   F̄_kc −= Σ_a t_k^a F̄_ac,
       B̄_ke −= Σ_a t_k^a B̄_ae,   B̄_kc −= Σ_a t_k^a B̄_ac;

2. the annihilation indices, e the orbital of that end:

       t̄_e^c += Σ_a F̄_ae F′_ac + Σ_k F̄_ke F′_kc,
       F̄_ac += Σ_e F̄_ae t_e^c,   F̄_kc += Σ_e F̄_ke t_e^c,
       W̄_ke += B̄_ke,   W̄_el += B̄_el (the block `eo`),   V̄_ae += B̄_ae;

1. the mean field, `F′_pq = F_pq + Σ_K j_K B_pq − exchange`:

       j̄_K = Σ F̄_pq B_pq over the four blocks,   B̄_pq += j F̄_pq in each,
       W̄_kl −= Σ_c F̄_kc B_lc + Σ_e F̄_ke B_le,
       V̄_al −= Σ_c F̄_ac B_lc + Σ_e F̄_ae B_le,
       B̄_lc −= Σ_k F̄_kc W_kl + Σ_a F̄_ac V_al,
       B̄_le −= Σ_k F̄_ke W_kl + Σ_a F̄_ae V_al,
       B̄_kc += Σ_l W̄_kl t_l^c,   B̄_ac += Σ_l V̄_al t_l^c,
       t̄_l^c += Σ_Kk W̄_kl B_kc + Σ_Ka V̄_al B_ac.

The forward returns its arguments when every single is zero; the adjoint
must not, since `t̄` is not zero there. What is left of `F̄_ke` is
`F̄_{k,e}` of the LMO Fock matrix (symmetrized at the end), of `F̄_ac` the
space's `f̄`; `F_kc` and `F_ae` are zero before the dressing and their
adjoints are dropped.

**The Coulomb vector.** `X̄_K += 2 (L⁻ᵀ j̄)_K` of every pair and of every
second set, summed over the whole fitting set; then
`t̄_m^c += Σ_K (m c|K) X̄_K` and `(m c|K)‾ += t_m^c X̄_K` in m's singles space
(`singles_slabs`, no fit). It couples every pair to every LMO, in the
iterations too.

### The fitted blocks

A pair's undressed blocks are `B = L⁻¹ I`, I the unfitted `(K|pq)`,
`V = L Lᵀ` the metric's block, and `j = L⁻¹ x`, `x = 2X|_{ij}`. A change of L is

    dL = L Φ(L⁻¹ dV L⁻ᵀ),   Φ the lower triangle with half the diagonal,

which would cost a derivative of the Cholesky factor. It is not needed: every
use of B and j contracts K with K, so L (the Lagrangian) does not change
when all of a set's blocks and its j are rotated in K together. Then
`M = Σ B̄ Bᵀ + j̄ jᵀ`, over every block of the set, is symmetric, and
`⟨M, Φ(s)⟩ = ½ ⟨M, s⟩` for a symmetric s:

    Ī = L⁻ᵀ B̄,   x̄ = L⁻ᵀ j̄,   V̄ = −½ L⁻ᵀ M L⁻¹.

M's antisymmetric part, relative, is a check that no block was left out.
It is zero for each pair's set apart, whatever t and λ are. For a strong
pair the energy's share of `B̄_kc` is in it (invariant by itself).

`eo` and `vo` are copies of `oo` and of `ov`'s two ends, so their adjoints
are added into those, before M, which is the same sum over fewer products
(`ccsd_gradient/notes/blocks.md`). Then, Q the space's orbitals over its PAOs
and J^K the matrix `(μ̃ ν̃|K)`:

    I_kc = Σ_μ̃ (k μ̃|K) Q_μ̃c:    (k μ̃|K)‾ += Σ_c Q_μ̃c Ī_kc,   Q̄_μ̃c += Σ_kK (k μ̃|K) Ī_kc
    I_ac = (Qᵀ J^K Q)_ac:        (μ̃ ν̃|K)‾ += (Q sym(Ī^K) Qᵀ)_μ̃ν̃,   Q̄ += 2 Σ_K J^K Q sym(Ī^K)
    I_ke = (k e|K):              (k e|K)‾ += Ī_ke

and `singles_slabs`' values as the first, with no fit. Both like-index sets
are packed: an off-diagonal element takes the sum of both orders. An element
outside a map is a zero of the forward and takes nothing.

### The spaces' adjoints

A space, a pair's or an LMO's, is its Q, and everything it touches is
`f = Qᵀ F̃ Q`, `S^{x,y} = Q_xᵀ S̃ Q_y` and the integrals above:

    Q̄ += 2 F̃ Q sym(f̄),                          F̃̄ += Q sym(f̄) Qᵀ,
    Q̄_x += S̃ Y_x,   Y_x = Σ_y Q_y (S̄^{x,y})ᵀ,     S̃̄ += ½ Σ_x sym(Q_x Y_xᵀ),

each stored overlap met once from each of its two ends, transposed at the
second (`mp2_gradient/notes/pairs.md`, "The overlaps"): one product with S̃ a
space. f is carried **whole**; no denominator lies inside a kept space.

### The weak pairs

`t̄_w` is what the strong pairs' couplings, the singles residual and its own
parts leave. `t_w` solves `k + f t + t f − (F_ii + F_jj) t = 0` in the
weak pair's PNOs, `k = dᵀ K d` the exchange block the PNOs were made from,
so `λ_w = −t̄_w / Δ` and

    k̄ += λ_w,   f̄ += sym(λ_w tᵀ + λ_wᵀ t),   F̄_ii −= ⟨λ_w, t⟩,   F̄_jj −= ⟨λ_w, t⟩.

(`pno::density`'s last step in the PNOs; its λ is `−λ_w`.) `E_weak` is the
PAO half of `pno::correction` alone: `2 T̃`, `D[T]`, `−⟨T̃, T⟩` of the PAO
amplitudes. A weak pair with no PNO has no `t_w` and keeps `E_weak`.

### Two cuts of one density

A pair's `Q = T_D d`. LMO i's singles space is `Q_i = T_D d_i`: the
**same** domain and the same density D as the diagonal pair ii's, kept to a
larger count. For each, `d̄ = T_Dᵀ Q̄`; for the pair's, `pno::exchange` of
`k̄` (a weak pair's `λ_w`), `pno::correction` (a strong pair's) and
`pno::absorb_fock` of their `f̄` are added. The f̄ of the residual's own Fock blocks is
already in Q̄ and F̃̄ ("The spaces' adjoints") and must not pass
through `absorb_fock` again. Then

- `dᵀ d̄` and `d_iᵀ d̄_i` are each symmetric, the check that the space's every
  use is in. It holds at converged t and λ only: a rotation of a space with
  its amplitudes and multipliers fixed is no invariance of L;
- `D̄ = subspace(D, d, d̄) + subspace(D, d_i, d̄_i)`, each over its own gap
  `n_a − n_x`, and **one** `pno::density` takes the sum, being linear in it;
- `T̄_D = Q̄ dᵀ + Q̄_i d_iᵀ + K T_D k̄ᵀ + Kᵀ T_D k̄`, k̄ here the adjoint of the
  domain's block `T_Dᵀ K T_D`.

### The two new transformations

`(μ̃ ν̃|K) = P̃_Kᵀ I_K P̃_K` and `(i j|K) = C_Kᵀ I_K C_K`, `I_K` the AO block
and `P̃_K`, `C_K` the coefficients cut to the shell's lists. With `X̄^K` the
set's adjoint as a full symmetric matrix (**half** of a packed off-diagonal
element, which holds both orders, in each place):

    P̃̄ += 2 I_K P̃_K X̄^K,   C̄_loc += 2 I_K C_K X̄^K, on the elements not cut,
    Γ_K += P̃_K X̄^K P̃_Kᵀ + C_K X̄^K C_Kᵀ,

Γ packed again as the sum of both orders. All three add into the `C̄_loc`,
`P̃̄` and Γ that `mp2_gradient::transform::transform_adjoint` fills for
`(i μ̃|K)`: one Γ, one projector's adjoint, one localization's.

### The dropped pairs

A dropped pair's energy is its semicanonical one in the whole PAO domain of
the **crude** maps: no PNO, no coupling. So `ΔE_crude` is a frozen MP2
problem of its own over the crude maps and the dropped pairs, with its own
`(i μ̃|K)`: per pair `k̄ = 2 T̃`, `φ̄ = D[T]`, `F̄_ii`, `F̄_jj −= ⟨T̃, T⟩`,
`T̄_D = K T_D k̄ᵀ + Kᵀ T_D k̄`, then the MP2 gradient's stages as they stand,
and the result is added to the rest's before the geometry is met.

### What is unchanged

Called as they are, all in `mp2_gradient`:

| Function | What |
|---|---|
| `frozen::{orbital_stage, pair_stage}` | the forward: the half slabs and the PAOs; the domains, fits and PNOs, with no partner and no iteration |
| `pno::{exchange, correction, absorb_fock, subspace, density}` | a pair's chain, twice `subspace` for a diagonal pair |
| `pao::invariant_domain_adjoint` | the domain, from `T̄_D` and the whole `φ̄` |
| `local_fit::exchange_block_adjoint` | the MP2 exchange block K the PNOs are made from: a second reader of the slabs and the metric beside the fitted blocks |
| `transform::transform_adjoint` | `(i μ̃\|K)` |
| `pao::projector_adjoint`, `localize::localize_adjoint` | the PAOs and the Foster–Boys maximum, once each, after all three transformations |
| `orbitals::orbitals_adjoint` | the dropped pairs' orbital stage alone; the kept pairs' has two more integral sets, so its pieces are called apart |
| `explicit::explicit_gradient`, `gradient::relax`, `fock_gradient` | the geometry and the orbital response, from the same `FrozenAdjoint` |

`F̄_ij` is the sum of the dressings' (`F̄_ke` of every pair and every second
set), the weak pairs', the pair densities' and `ΔE_PNO`'s, symmetrized.

### The hazards of CCSD's gradient

- **Converged t and λ.** L's derivative is first order in both residuals.
  The symmetry of `dᵀ d̄` and of the domain's rotation is what sees it;
  M's does not. `pairs_adjoint` refuses either above 1e-8, which a solve
  stopped at 1e-5 does not pass (`ccsd_gradient/notes/pairs.md`); the
  gradient's own stop at 1e-12.
- **Singles spaces cut deeper.** Their `1/(n_a − n_x)` is at smaller
  occupations than a pair's: the smallest gaps at the defaults are 5.9e-9 on
  h2o_dimer and 1.4e-9 on butane, against the pairs' 3.9e-8 and 2.5e-8
  (`ccsd_gradient/notes/gradient.md`).
- **More to step.** Beside a map, a rank and a count, a pair's class can
  change with the geometry, and the DLPNO surface steps there.

## The CCSD Hessian

`ccsd_hessian/` (milestone 131, `fb-dlpno-ccsd-hessian`) is the analytic
nuclear Hessian of the DLPNO-CCSD correlation energy: "The CCSD gradient"
differentiated once more, forwards, along one nuclear direction v at a time,
as "The Hessian" does for MP2, built and closed out (#6601). The notation is
those two sections', and only what neither has is here. Every equation was
written before the code and is now a module's, checked by that module's test,
and the whole passes both gates of `ccsd_hessian/README.md`, "The close-out".
**No derivative written out was found wrong. What was said of forming some of
them was**, each corrected below:

- **The coefficients of the like-index transformations** stand on both sides
  of J and of Γ, so those two are quadratic in them, not linear (#6580).
- **`λ^v` is not `ccsd_gradient::lambda::solve` with another source**: that
  function makes the energy's right-hand side itself and takes no other. The
  loop is `amplitudes`' own, over `residual::Point::transpose` (#6595).
- **`E_weak`'s partials' tangents** are `pno::pao_energy_tangent`, here, and
  not a function of `mp2_hessian::pno_adjoint` (#6581).
- **The dropped pairs are not in the pair stage backwards, and are not without
  a solve**: `pairs_adjoint` has none of them, `hessian_vector` adds `crude`'s
  after the orbital stage, and `crude` makes the two Boys solves of a direction
  over again (#6589, #6596, #6597).
- **`(dᵀ d̄)^v` is symmetric in the whole pass alone.** In the interchange's,
  at `λ^y = 0`, nothing makes it so (#6596).
- **`⟨F̄, G^(x)[D^v]⟩` is not `mp2_hessian::fock`'s** as it is called here, but
  `mp2_gradient::fock_gradient`'s at `D^v` (#6597).

Two were only made whole: L's share of `X̄^v` (#6590), and the interchange's
three products with their signs (#6599).

| Here | In `ccsd_hessian` |
|---|---|
| "The amplitudes to first order" | `amplitudes`, over `residual`; a weak pair's, `energy` |
| "The multipliers to first order" | `lambda`, over `residual`, `energy` and `amplitudes`' loop; a weak pair's, `energy`; `E_weak`'s partials, `pno` |
| "The residual to first order, both ways" | `own_terms`, `fock`, `ring`, `ring_adjoint`, `singles`, `dress`, put together by `residual` |
| "The fitted blocks in the symmetric K frame" | `blocks` |
| "The spaces to first order" | `spaces`; the two cuts, `pno`; the forward pair stage as a whole, `pair_stage` |
| "The two like-index transformations to first order" | `transform_vv`; the orbital stage as a whole, `orbital_stage` and `orbitals_adjoint` |
| "The pair stage backwards, to first order" | `pairs_adjoint`; the dropped pairs, `crude`, added by `hessian_vector` |
| "One direction" | `hessian_vector`; every coordinate, `hessian`, against `goldens` |
| "The interchange" | `interchange` |
| the finite differences | `harness` |
| the frequencies against canonical, the thresholds, the cost | `dlpno_ccsd_hessian_study` |

### What is differentiated twice in CCSD

`ccsd_gradient`'s frozen energy, `E_CCSD + E_weak + ΔE_PNO + ΔE_crude`, with
every map, class, rank and count, the crude pass's maps and the dipoles'
origin held at the reference geometry and `f_cut` 0. `H v` is the derivative
along v of `gradient::frozen_gradient`. `ΔE_DIP` and the SCF energy are out;
only the frequencies add the DF-RHF Hessian.

### Forward over reverse through the Lagrangian

The gradient is `∂L/∂x` at the t and λ of that geometry, so along v both
move. **The energy is not stationary in t**, so unlike MP2 a direction has
two first-order solves of its own in the pair spaces: t's, because `t^v`
enters every adjoint's tangent as `T^v` does there, and λ's, which MP2 has
no counterpart of. `X^{(v)}` below is a derivative at fixed t and λ, every
other input moving.

### The amplitudes to first order

`R(t) = 0` holds at every displaced point, so

    J t^v = −R^{(v)},   J = ∂R/∂t,

over the singles and the strong pairs' doubles, `R^{(v)}` the residual's
tangent at fixed t with every input moving: the fitted blocks, `F_ij`, the
Fock blocks, the overlaps, **and the weak pairs' amplitudes**, which come
first, in closed form in the weak pair's PNOs:

    t_w^v = −[k^v + f^v t + t f^v − (F_ii^v + F_jj^v) t] / Δ.

It is linear: `x −= (J x + R^{(v)}) / Δ` with DIIS, Δ the amplitudes' own,
J x the same tangent function with t alone moving. J is the transpose of the
operator the Λ equations iterate, never formed. `t_ii^v` is symmetric.

### The multipliers to first order

`∂E_CCSD/∂t + Jᵀ λ = 0` differentiated:

    Jᵀ λ^v = −s^v,   s^v = (∂E_CCSD/∂t)^v + (Jᵀ)^v λ,

`s^v` at fixed λ with everything else moving, `t^v` and `t_w^v` included. It
is solved by the loop that solves for `t^v`, `Jᵀ` being
`ccsd_gradient::residual::Point::transpose`: `ccsd_gradient::lambda::solve`
takes no right-hand side but the energy's. `Λ_ii^v` is symmetric
and the solve takes `sym(t̄_ii^v)`; `source` leaves it as it falls, since a
symmetric `t_ii^x` reads that part alone. A weak pair's multiplier obeys
`f λ_w + λ_w f − (F_ii + F_jj) λ_w = −t̄_w`, so

    λ_w^v = −[t̄_w^v + f^v λ_w + λ_w f^v − (F_ii^v + F_jj^v) λ_w] / Δ,

after `λ^v`, which `t̄_w^v` reads. Its adjoints move by the product rule,
`k̄^v = λ_w^v`, `f̄^v = sym(λ_w tᵀ + λ_wᵀ t)^v`, `F̄_ii^v = F̄_jj^v =
−⟨λ_w, t⟩^v`. A strong pair's energy partials are polynomial, and with
`τ^v = t_p^v + t_i^v t_jᵀ + t_i t_j^vᵀ`:

    t̄_p^v = (2 − δ) L[K^v],   K̄^v = (2 − δ) L[τ^v],
    t̄_i^v = (2 − δ) (L[K^v] t_j + L[K] t_j^v),   and t̄_j^v likewise.

`E_weak` is stationary in its own PAO amplitudes, and its partials' tangents
are `pno::pao_energy_tangent`'s, `T̃` and D the contravariant amplitudes and the
density of its T:

    K̄^v = 2 T̃^v,   φ̄^v = D^v,   F̄_ii^v = F̄_jj^v = −2 ⟨T̃^v, T⟩.

### The residual to first order, both ways

Every term of "The residual backwards" and "The dressing backwards", and of
the forward functions they reverse, is a polynomial in t, λ, the blocks and
the overlaps, of degree four at most in any one array. So each tangent, of
the forward and of the reverse, is the product rule and nothing else: no
solve, no denominator. Three rules keep it short:

- **A factor made twice is made once with its tangent.** `ring`'s `M^C_k`
  and `M^D_k`, `fock`'s `c₀`, `c₁` and A, `singles`' `M^K_d` and `dress`'s W,
  V and F′ are formed with their `^v` beside them, and what follows reads
  the pair:

      M^{C,v}_k = Σ_l (S₁ t_ilᵀ S₂ E S₄ᵀ)^v,   five factors, each moved once.

  At a (k, l) the products up to a moved factor are shared, so `ring`'s
  tangent is 3 times `ring`'s products with everything moving and 2 in t
  alone, not five; the reverse's tangent is 2.6 times the reverse. The reverse's
  `M̄^{C,v} = Y^v t_jkᵀ + Y t_jk^vᵀ` is carried with `M̄^C` in the same nest.
- **A function linear in an argument** is called again with that argument's
  tangent in its place.
- **A carry** has two or three factors: `(S x S^{q,p})^v` is the carry of
  `x^v`, and x between `S^v` and S both ways; its adjoint's tangents are the
  same over "The carries".

`residual` puts them together: `R^v` in t and every input (in t alone it is
`J x`), and the tangent of `residual::Point::transpose` and `adjoint` along
λ, t and every input. **The Coulomb vector** `X_K = Σ_mc (m c|K) t_m^c` moves
by both factors and couples every pair to every LMO in both; its reverse
starts from `X̄^v = 2 Σ (L⁻ᵀ j̄)^v`, in which L moves too:

    X̄^v = 2 Σ L⁻ᵀ (j̄^v − L^vᵀ L⁻ᵀ j̄),   over every fitted set.

### The fitted blocks in the symmetric K frame

`B = L⁻¹ I`, `V = L Lᵀ`. Every use of B and j contracts K with K, so the K
index of a set may turn along v as any orthogonal matrix, as an orbital
space may ("The frames"). The turn chosen makes `L⁻¹ L^v` symmetric:

    L^v = ½ V^v L⁻ᵀ,     L^v Lᵀ + L L^vᵀ = V^v,
    B^v = L⁻¹ (I^v − ½ V^v L⁻ᵀ B),   j^v = L⁻¹ (x^v − ½ V^v L⁻ᵀ j),

no derivative of the Cholesky factor. **A check compares K-contracted
products only**, `(Bᵀ B)^v`, never `B^v` with a difference of B. All of a
set's blocks and its j turn together, and the dressing, being linear in K,
keeps the frame. The slabs move by

    I_kc^v = Σ_μ̃ [(k μ̃|K)^v Q + (k μ̃|K) Q^v],
    I_ac^v = Qᵀ J^{K,v} Q + Q^vᵀ J^K Q + Qᵀ J^K Q^v,   I_ke^v = (k e|K)^v.

Backwards, with `Y = L⁻ᵀ B = V⁻¹ I` and `y = L⁻ᵀ j` over a set,

    Ī^v = L⁻ᵀ B̄^v − ½ V⁻¹ V^v Ī,      x̄^v the same from j̄^v,
    V̄ = −½ (Σ Ī Yᵀ + x̄ yᵀ),
    V̄^v = −½ (Σ Ī^v Yᵀ + Ī Y^vᵀ + x̄^v yᵀ + x̄ y^vᵀ),
    Y^v = V⁻¹ (I^v − V^v Y),          y^v the same,

the sum over every block of the set. M is symmetric at every point of the
path, so its tangent, `M^v = Σ (B̄^v Bᵀ + B̄ B^vᵀ) + (j̄ jᵀ)^v`, is too: a
check that no block was left out. The slabs' adjoints of "The fitted blocks"
follow by the product rule in `Ī` and Q.

### The spaces to first order

Every space, a pair's or an LMO's, is one Q and moves as "The frames" say:
its turn into the dropped space alone. A diagonal pair's PNOs and LMO i's
singles space are two cuts of one density and one domain,

    Q^v = T_D^v d + T_D d^v,      θ_xa = (Xᵀ D^v U)_xa / (n_a − n_x),
    Q_i^v = T_D^v d_i + T_D d_i^v,

each `d^v` by its own cut's X, U, W and gap: `D^v` once, `pnos_tangent`
twice. The two frames are independent, and their overlap `S^{i,ii}` carries
the difference. Then

    S^{x,y,v} = Q_x^vᵀ S̃ Q_y + Q_xᵀ S̃^v Q_y + Q_xᵀ S̃ Q_y^v,
    f^v = Q^vᵀ F̃ Q + Qᵀ F̃^v Q + Qᵀ F̃ Q^v,   whole,

a space with itself keeping the identity. The adjoints' tangents are the
product rule over "The spaces' adjoints":

    Q̄^v += 2 (F̃ Q sym(f̄))^v + (S̃ Y_x)^v,   Y_x^v = Σ_y (Q_y (S̄^{x,y})ᵀ)^v,
    F̃̄^v += (Q sym(f̄) Qᵀ)^v,                S̃̄^v += ½ Σ_x sym(Q_x Y_xᵀ)^v.

A space is differentiated with its amplitudes in the same frame: `t^v` is
the amplitudes' tangent in the moving PNOs, and only `Q t^v Qᵀ` with Q's
moves added is a difference of `Q t Qᵀ`.

### The two like-index transformations to first order

`J^K = P̃_Kᵀ I_K P̃_K` and `(i j|K) = C_Kᵀ I_K C_K` over the frozen maps:

    J^{K,v} = P̃_K^vᵀ I_K P̃_K + P̃_Kᵀ I_K^v P̃_K + P̃_Kᵀ I_K P̃_K^v,

and C_K's the same, `I^v = (μν|K)^v` from `mp2_hessian::geometry`. An element
outside a map has no first-order value. Backwards, "The two new
transformations" is linear in each of `X̄` and `I_K`, one replaced at a time,
and in the coefficients `C̄` is linear and Γ quadratic, as J is. A function f
at most quadratic in C has

    f'(C; C^v) = [f(C + s C^v) − f(C − s C^v)] / 2s

exactly at any s, so the coefficients' part is two calls of the function, not
a mixed product written again. `orbital_stage` is `mp2_hessian::orbital_stage`
and these two; `orbitals_adjoint` adds all three transformations' `C̄_loc^v`,
`P̃̄^v` and `Γ^v` before the projector and the localization, each met once.

### The pair stage backwards, to first order

The order of `ccsd_gradient::pairs`, every step with its tangent beside it: the
residual's adjoint at `λ`, `λ^v`, `t`, `t^v`; the energies' partials; the
dressing and the Coulomb vector; the fitted blocks; the spaces; then a
pair's chain. For each cut `d̄^v = (T_Dᵀ Q̄)^v`, the pair's own `k̄` and `f̄`
added through `mp2_hessian::pno_adjoint`, and

    D̄^v = subspace(D, d, d̄)^v + subspace(D, d_i, d̄_i)^v,
    T̄_D^v = (Q̄ dᵀ + Q̄_i d_iᵀ)^v + (K T_D k̄ᵀ + Kᵀ T_D k̄)^v,

each `subspace` over its own gap, one `density` for their sum, then
`mp2_hessian::domain_adjoint`. `(dᵀ d̄)^v` and `(d_iᵀ d̄_i)^v` are symmetric
only at converged `t^v` and `λ^v`, which is what makes them the check of
both solves; at `λ^v` left out, the interchange's pass, they are not, and are
reported and not held. **The dropped pairs** are a frozen MP2 problem of their
own over the crude maps and no part of `pairs_adjoint`: `crude` is
`mp2_hessian`'s stages, the orbital one and the localization's two solves with
them, with no partner, no PNO and so no amplitude to solve for. Its
`FrozenAdjoint^v` is added to `orbitals_adjoint`'s, before the orbital
multipliers and the geometry.

### Reused from `mp2_hessian`

Called as they are: `geometry` (the integrals' derivatives along v),
`explicit` and `fock`'s second derivatives (the final contraction),
`orbital_response`, `relax`,
`localize`, `localize_adjoint`, `projector`, `domain`, `domain_adjoint`,
`local_fit` (the MP2 exchange block the PNOs are made from), `transform`,
`subspace`, `pno`, `pno_adjoint`, `hessian`'s frequencies, and `harness`'s
directions and stencils. `⟨F̄^v, F^(x)[D]⟩` and `⟨F̄, G^(x)[D^v]⟩` are
`mp2_gradient::fock_gradient` twice, where `mp2_hessian` reads both from
matrices its references hold privately.
Everything past the pair and orbital stages sees one `FrozenAdjoint` and its
tangent, whatever method they came from.

### One direction

`H v` is "Forward over reverse"'s contraction of "The Hessian", with CCSD's
adjoints and their tangents in it, one pass:

| Solve | For | Operator |
|---|---|---|
| the coupled-perturbed equations | `U^v` | `host_scf`'s `cphf` |
| the Boys response | the LMOs' turn κ | `boys::solve` |
| the first-order amplitudes | `t^v` | J, `residual`'s tangent in t |
| the first-order multipliers | `λ^v` | Jᵀ, `ccsd_gradient`'s `residual::Point::transpose` |
| the first-order Boys multipliers | the localization's `z^v` | `boys::solve` |
| the first-order orbital multipliers | the SCF's `z^v` | `host_scf`'s `cphf` |

`t^v` and `λ^v` stop at a norm of 1e-12, the Boys solves at 1e-11 of their
right-hand sides and the two `cphf` ones at a largest element of 1e-10. Where
pairs are dropped `crude` makes the two Boys solves again, over the same LMOs.

### The interchange

Let u be every unknown with a condition (t, κ, the SCF's rotations), m its
multipliers (λ and both z) and `c(x, u) = 0` the conditions. The gradient
is linear in m, so what `m^y` adds to `H_xy` is `⟨m^y, c^{(x)}⟩`, and
`c^{(x)} = −c_u u^x` with `c_uᵀ m^y = −r^y`, `r^y` the right-hand side at
fixed m. So

    ⟨m^y, c^{(x)}⟩ = ⟨r^y, u^x⟩:     no m^y is needed.

For λ, with `λ^y = 0` in **everything after it**, the weak pairs' `t̄_w^y`
and both z's right-hand sides among them, the whole of what is left out is

    H_xy += Σ_i ⟨s_i^y, t_i^x⟩ + Σ_{p strong} ⟨s_p^y, t_p^x⟩,

`s^y` the source of "The multipliers to first order"; the two z's follow as
in `mp2_hessian::interchange`, from right-hand sides made at that `λ^y = 0`,
the kept and the dropped pairs' `r_loc^y` added. With the signs of "The solves
of one direction",

    H_xy = H_xy[λ^y = z_loc^y = z^y = 0]
         + Σ_i ⟨s_i^y, t_i^x⟩ + Σ_{p strong} ⟨s_p^y, t_p^x⟩
         − ⟨r_loc^y, κ^x⟩ + ⟨r^y, U_vo^x⟩.

This is 2n + 1 in t and 2n + 2 in λ: the whole matrix takes `U^x`, κ and
`t^x` of every coordinate, three solves each and not six, and zero-order λ
and z. The weak pairs' multipliers and the core-valence ones are closed forms
and stay in the first term.

### What drops in CCSD

- **Every condition's own term**: `⟨λ^v, R⟩`, `⟨λ, R⟩^v` and the t part of
  L's derivative are zero at each displaced point, as `R = 0` and
  `∂L/∂t = 0` hold there. The gradient drops them and so does its derivative.
- **The antisymmetric parts** of `dᵀ d̄`, `d_iᵀ d̄_i`, a domain's `T_Dᵀ M` and
  M of the fitted blocks: zero along the path, computed and checked, the first
  three not at a `λ^v` left out.
- **`F_ia`**, which is zero at every displaced SCF and is no input.
- **No second-order quantity** (`t^{xy}`, `λ^{xy}`, `U^{xy}`) appears.

### The hazards of CCSD's Hessian

- **The gaps are squared**, `1/(n_a − n_x)²`, and the singles spaces are cut
  deeper than any pair's: 5.9e-9 on h2o_dimer and 1.4e-9 on butane at the
  defaults, where the pairs' own are 3.9e-8 and 2.5e-8. A
  difference taken as the reference feels it first; 1e-3 bohr is the step.
  And a tighter cut has smaller gaps: at `t_cut_pno` 1e-8 h2o_dimer's Hessian
  is 3.5e-3 from canonical where the default's is 4.2e-4
  (`ccsd_hessian/notes/study.md`), for which they are the likely cause and
  were not shown to be it.
- **Four solves stand on each other**: `λ^v` reads `t^v`, both read t and λ.
  An error in t at 1e-12 is one of 1e-12 over the smallest Δ in `t^v`; each
  is stopped at 1e-12.
- **Only the frozen surface is differentiated.** A map, a rank, a count or a
  pair's class that changes with the geometry steps the DLPNO surface, and no
  Hessian sees that.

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
