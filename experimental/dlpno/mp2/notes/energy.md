# energy — the pipeline end to end

`src/energy.rs` (#5534), checked by `tests/energy.rs`. The digest's
"The pipeline" (`../../README.md`) is the method. `dlpno_mp2(molecule,
thresholds) -> Result<Energy>` calls the modules in order, and adds only
that order, the adapters between their surfaces and the sums.

## The steps

1. C and ε from the molecule's own DF-RHF (`TestMolecule::computed`,
   `fb-host-scf`'s, #5789). `localize` the valence orbitals about the
   centre of nuclear charge (`Localized`: the LMOs, centroids, `F_ij`).
2. `Paos::new` over every occupied orbital, core included. `doi` gives
   `DOI(i, μ̃)` (`nao × n`, PAO index fastest, the layout `prescreen` and
   `domains` read) and `DOI(i, j)` on `doi::grid`.
3. `prescreen::orbitals` (with the same dipole integrals as step 1) and
   `pair_list`: the pair list and `ΔE_DIP`.
4. `Domains::new` at that pair list.
5. `fb_integrals_host::df_metric::metric` and `transform`: one slab
   `(i μ̃|K)` per LMO.
6. Per pair, one rayon task each:
   - `Paos::domain` on the atoms of `pair_pao`'s row. The domain's PAOs
     are checked to be that row.
   - `exchange_block` over `pair_pao` and `pair_aux`, carried to the
     quasi-canonical PAOs as `Tᵀ K T`.
   - `pno::pair`, which gives the PNOs, `dᵀ K d`, `ΔE_PNO(ij)`.
   - `Q = T d`, the PNOs in the redundant PAOs.
7. Each pair's partners, again one rayon task per pair. A `kj` partner
   is k ≠ i with `{k, j}` kept; an `ik` partner is k ≠ j with `{i, k}`
   kept. Each has the overlap `S^{ij,kl} = Q^ijᵀ S̃_{ij,kl} Q^kl`.
8. `residual::solve` with `Solver::default()` (1e-9 on the largest
   element).
9. `E = E_iterated + ΔE_PNO + ΔE_DIP` (`Energy::correlation`).

## The stages (#5732)

Each step is a public function that returns its state, and `dlpno_mp2` is
their composition: the same operations in the same order, so the same bits.
CCSD (`../../ccsd`) calls them itself, steps 4 to 6 twice.

| Function | Steps | Returns |
|---|---|---|
| `orbitals(molecule)`, or `Orbitals::from_reference(...)` ("Any reference") | 1, 2, and step 5's metric | `Orbitals`: the reference, both bases, the LMOs with `F_ij`, the PAOs with `S̃` and `F̃`, both DOI matrices, the packed metric. No threshold enters |
| `pairs(orbitals, thresholds)` | 3 | `prescreen::PairList`: `L(i→j)`, `ΔE_DIP` |
| `domains(orbitals, pair_list, thresholds)` | 4 | `Domains`, at any symmetric pair list holding the diagonal |
| `half_transform(orbitals, domains)` | 5 | `transform::Transformed`: the `(i μ̃\|K)` slabs |
| `pair_states(orbitals, domains, transformed, thresholds)` | 6 | one `PairState` per pair: its domain, `K^ij` in the quasi-canonical PAOs, the PNOs with `ΔE_PNO`, `Q` |
| `equations(orbitals, domains, states, thresholds)` | 7 | `residual::Equations` |
| `assemble(...)` | 9 | `Energy`, its timings zero |

`PairState` keeps no amplitudes: they are `pno::amplitudes` of the
exchange block and the energies beside it, in the PAOs or the PNOs.

## Any reference (#6311)

`Orbitals::from_reference(molecule, reference, c_local, c_internal, f_ao)`
is steps 1 and 2 without the SCF, for a reference that is not a DF-RHF:

- `c_local` (`nao × n`) are the orbitals to localize, by
  `localize_from_fock`; `n_lmo()` is their count.
- `c_internal` is every orbital that is not virtual: the frozen core,
  `c_local` and anything else occupied, such as a CASSCF's active orbitals.
  The PAOs are projected against them (`Paos::from_fock`). It must be
  orthonormal and its span must hold `c_local`: debug contracts, to 1e-8.
- `f_ao` is the AO Fock matrix `F_ij` and `F̃` are made from.

An orbital of `c_internal` outside `c_local` is then in no LMO, no pair and
no PAO. The later stages read only `nao` and `s` of `Orbitals::reference`,
so its closed-shell counts, C and ε may be anything there.

`orbitals` keeps its own arithmetic for two of the arrays, `F_ij = Uᵀ ε U`
and `F̃ = Mᵀ ε M`: from an AO Fock matrix they differ in the last bits.
Everything else is one body, `Orbitals::build`, and `dlpno_mp2`'s and
`dlpno_ccsd`'s energies on `h2o_dimer` and `butane` at the defaults are the
bits they were before it.

`tests/energy.rs` checks `from_reference` two ways, both to 1e-10 Eh:

| Check | Seen |
|---|---|
| the DF-RHF's own orbitals and Fock matrix against `dlpno_mp2`, `h2o_dimer` and `butane`, at zero thresholds and at the defaults | 6.7e-16 at worst |
| `h2o` at zero thresholds, each valence orbital in turn internal but not localized: the energies without k, less those of k alone, sum to `(n − 2) E` | 3.7e-11 |

`C_internalᵀ S P̃` is held to 1e-10, the bar of `tests/pao.rs`, and is not
zero to 1e-12: it is 1.6e-12 on `h2o`. A heavy atom's 1s function lies in
the occupied space but for a remainder of norm 1.5e-3, and scaling that
remainder to 1 scales its rounding, and the orbitals' own orthonormality
error, by 650.

## Decisions

- **Adapted at the call, no surface changed.** `localize` returns
  `Localized`, while `prescreen` reads `Lmos` (borrowed arrays, with
  `F_ii` alone). energy.rs takes `F`'s diagonal and borrows the rest.
  `transform::Slab` owns its arrays and `local_fit::Slab` borrows them,
  so each transformed slab is borrowed as a `local_fit::Slab`. Each
  adapter is a field-by-field borrow, and changing either surface would
  only move that code somewhere else.
- **A coupling below `f_cut` is not built.** The residual skips a term
  with `|F_ik| < f_cut`, so its partner (and that partner's overlap) is
  left out of the lists. That gives the same equations at less cost.
  `|F_ik|` is symmetric, so the lists stay mutual, as
  `notes/residual.md` requires for the Hylleraas gradient.
- **Per-pair energies** are each pair's Eq. 14 term at the converged
  amplitudes, with its `ΔE_PNO(ij)` and PNO count (`PairEnergy`).
- **Mean domain sizes** are per kept pair, in atoms: the pair PAO domain
  and the pair fitting domain.

## Results

One run each, release (the test profile, opt-level 3), 4 rayon threads,
on the 4-core cloud host:

| Case | E − golden (Eh) | Pairs kept / dropped | PAO / fit atoms | PNOs | Iterations |
|---|---|---|---|---|---|
| h2o, zero | 7.5e-11 | 10 / 0 | 3 / 3 | 19 | 11 |
| h2o_dimer, zero | 6.2e-12 | 36 / 0 | 6 / 6 | 38 | 12 |
| butane, zero | 1.9e-11 | 91 / 0 | 14 / 14 | 89 | 11 |
| octane, defaults | 5.27e-4 (99.9546%) | 325 / 0 | 19.06 / 12.76 | 32.43 | 10 |

The orbitals are the crate's own SCF's (#5789), so these are also two
SCFs' difference: an SCF error is first order in the correlation energy,
and against goldens stopped at 1e-10 in the energy alone the dimer was
1.2e-8 off, all of it the golden's. `reference/molecules.py` now
stops at 1e-9 in the orbital gradient too. `tests/reference.rs` compares
the SCFs themselves on all six molecules: E(RHF) within 3.8e-12, D within
8.1e-10 of its largest element.

At zero thresholds `ΔE_PNO` is about 1e-15 and `ΔE_DIP` is 0. For
octane at defaults, `ΔE_PNO` is −7.42e-5 and no pair is dropped. Every
octane LMO pair either overlaps or has a dipole bound of at least 1e-6.
The transformation computes all `nao² naux` integrals: in an
eight-carbon chain, every aux shell's L(K→μ) and L(K→ν) still reaches
every AO shell.

### The separated dimer

At defaults, h2o_dimer_60 keeps the 20 intramolecular pairs and drops
the 16 intermolecular ones (ΔE_DIP = −3.35e-10). The gap
`E(dimer_60) − 2 E(h2o)` is 3.746e-7. The canonical gap is 3.724e-7.
The gap minus (canonical + ΔE_DIP) is 2.6e-9, under the 1e-8 bar.

Why the bar holds: the canonical gap is the correlation correction to
the dipole–dipole interaction (R⁻³), and it is carried by the
intramolecular pairs. The dropped dispersion is about 1e-9.

### Octane: per-stage wall time, defaults

| Stage | Seconds |
|---|---|
| localize | 0.018 |
| pao | 0.004 |
| doi | 1.361 |
| prescreen | 0.044 |
| domains | 0.029 |
| transform | 6.318 |
| pairs | 2.231 |
| overlaps | 0.330 |
| residual | 0.654 |
| **total** | **10.99** |

The transformation dominates, as the digest expects. One evaluation
takes about 11 s, well inside the issue's "about a minute", so octane is
gated directly.

## The t_cut_c history

Before #5606, `transform` cut each PAO to its own `L(μ̃→ν)`. Octane then
reached 100.290%, and the dimer's gap was 6.95e-6 off. The truncation
errors in the PAOs were magnified by the near-redundant directions
`Paos::domain` keeps above `s_cut` in a truncated domain. Measured:

- `t_cut_c` with `t_cut_do`: −3.8e-3;
- `t_cut_c` alone: −4.6e-6;
- the same pair with `s_cut` 1e-6: +7e-5.

Since #5606, every PAO of an aux shell is cut to the common `L(K→ν)`,
and both cases pass.
