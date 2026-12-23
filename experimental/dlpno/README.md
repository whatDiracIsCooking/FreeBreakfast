# dlpno — domain-based local pair natural orbital methods, on the host

The DLPNO prototypes (milestone 105 and on). `mp2/` is the first: the
closed-shell DLPNO-MP2 energy (`fb-dlpno-mp2`, its own README), complete
and closed out (#5535): zero thresholds equal canonical DF-MP2, paper I's
defaults recover 99.94–99.97% of it on the n-alkanes C4 to C16, and its
README has the threshold sweeps, the alkane scaling, the port plan onto
the card (each stage, where it runs and the tree crate it meets) and
which of its modules the next prototypes take unchanged. Later
methods (`ccsd/` and on) are meant to take its shared machinery
unchanged; this file is that machinery, in this tree's words, digested
from the papers below. The papers are not in the repository.

## The papers

- **Paper I**: P. Pinski, C. Riplinger, E. F. Valeev, F. Neese, "Sparse
  maps — A systematic infrastructure for reduced-scaling electronic
  structure methods. I. An efficient and simple linear scaling local MP2
  method that uses an intermediate basis of pair natural orbitals",
  J. Chem. Phys. 143, 034108 (2015). The method `mp2/` builds, and the
  source of every threshold default below.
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
