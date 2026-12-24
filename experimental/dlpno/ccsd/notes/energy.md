# energy — the pipeline end to end

`src/energy.rs` (#5742), checked by `tests/energy.rs` and
`tests/equations.rs`. `dlpno_ccsd` takes a molecule; `correlate` takes
orbitals already made, which no threshold enters; `converge` is `correlate`
with the state it ends in.

## The equations

`Equations` holds what no iteration changes: every kept pair's undressed
blocks and SCF Fock blocks, the overlaps, and per LMO i the **diagonal pair
ii's blocks once more in i's singles space**, for `F̃_ai` (`notes/r1.md`).
`residual` makes two passes over the pairs, each one rayon task a pair:

1. every pair, weak ones too: dress its blocks, take from them what `fock`,
   `ring` and the singles read (`parts`), and for a strong pair the ladder
   and `exchange_part`, which need nothing else; drop the dressed blocks. So
   only one dressed set a thread is alive.
2. every strong pair: `fock_term` and `ring_term` from all the parts; every
   LMO: its `F̃_ai` and the singles residual.

## The iteration

Start: `t1 = 0` and every pair's semicanonical doubles. Jacobi over the
diagonals of the pair's and the singles space's Fock blocks (both canonical
by construction) and `F_ii`, then mp2's DIIS over the last 8 updates of the
singles and the strong doubles together. The weak doubles are constants: they
stay at SC-LMP2 and are read by the strong pairs' residuals. It stops at a
residual norm of 1e-9 with the energy's last change at most 1e-10 Eh, the
default `Solver`.

## What a caller can open

For the gradient's forward energy and its reverse pass, and for a triples
correction (#6197). No energy moved: h2o_dimer's and butane's at the defaults
are the same to the bit as before.

- **`Equations::from_spaces`** builds the equations from the pairs, their
  classes, each pair's and each LMO's `Space`, the integrals (`Source`: the
  metric and the three sets), `S̃`, `F_ij` and `f_cut`. It reads no threshold
  and no `Orbitals`, so a frozen choice of spaces or a seeded system of no
  molecule serves as well. `Equations::new` chooses the spaces and calls it.
- **`Solver`** has the two tolerances and the updates. From `converge`'s
  amplitudes h2o_dimer reaches 1e-12 in 7 updates more.
- **`converge`** returns the energy, the classified pairs, `(μ̃ ν̃|K)` and
  `(i j|K)`, the `Equations` and the amplitudes. It holds the two sets
  through the iterations, which `correlate` dropped before them (23 MB on
  butane).
- **`transform_like`** is `transform_vv` over any tensor, coefficients and
  maps; `Pairs::crude` the maps the dropped pairs' energies were made over.
- What the residual's two passes hand each other (`FockParts`, `RingParts`,
  `SinglesSlab`), the overlaps and the neighbour lists are public fields. The
  overlaps are in ordered maps, so that a pass over all of them has one
  order.

## The energy

    E = E_CCSD + E_weak + ΔE_PNO + ΔE_crude + ΔE_DIP

- `E_CCSD = Σ_{i≤j strong} (2 − δ_ij) Σ_ab (t_ij^ab + t_i^a t_j^b) L_iajb`,
  each pair in its PNOs, its singles carried there. `F_ia = 0`.
- `E_weak`: SC-LMP2 in the whole PAO domain. The `t_i t_j` term of a weak
  pair is left out.
- `ΔE_PNO`: the SC-LMP2 truncation correction of the strong pairs.
- `ΔE_crude`, `ΔE_DIP`: `notes/pairs.md`.

## Results

Zero thresholds against the golden (bar 1e-8 Eh):

| | E_corr | E − golden | iterations |
|---|---|---|---|
| h2o | −0.2112575476 | −6.9e-10 | 18 |
| h2o_dimer | −0.4242654568 | +6.8e-11 | 22 |
| butane | −0.6508819407 | −1.2e-10 | 19 |

At the defaults:

| | E_corr | E − canonical | recovery | iterations |
|---|---|---|---|---|
| h2o | −0.2111872798 | +7.03e-5 | 99.967% | 16 |
| h2o_dimer_60 | −0.4223741230 | +1.41e-4 | 99.967% | 17 |
| octane | −1.2729695737 | +1.90e-3 | 99.851% | 15 |

- **octane**'s band, 99.7% to 100.1%, is an estimate: paper II reports
  99.91% on average.
- **The separated dimer.** `E(dimer_60) − 2 E(h2o)` is 4.366e-7 Eh against
  the canonical 4.250e-7, 1.2e-8 apart (bar 1e-7). The gap is not
  dispersion, about 1e-9 at that distance, but each monomer's correlation
  energy in the other's dipole field (mp2's README, "The molecules"), and the
  same intramolecular pairs are truncated on both sides of the difference.

## Where the truncation error is

At the exact CCSD amplitudes of butane projected into the default PNOs, each
term's error weighted by u is its first-order effect on the energy: `fock`
+5.8e-4 Eh, `ladder` −6.6e-5, `ring` +2.4e-4 (of which the exchange integrals'
part +3.1e-4). `ΔE_PNO`, −5.2e-4, cancels what the projection takes from
the energy expression itself, +5.4e-4. So what is left at the defaults is
the couplings' share of the PNO truncation, which `ΔE_PNO` does not see, and
no single term has most of it (`notes/r2_ring.md` for the choice of space
that did).
