# crude — the dropped pairs' energy and its derivative

`src/crude.rs` (#6219), checked by `tests/crude.rs`. The digest's "The dropped
pairs" (`../../README.md`) is the definition.

A pair the crude pass drops keeps its semicanonical MP2 energy in the whole
PAO domain of the crude maps. No PNO is cut and no pair couples to another, so
nothing is solved: `ΔE_crude` is a sum of closed forms, a frozen MP2 problem of
its own.

## The surface

| Item | What |
|---|---|
| `choices(orbitals, pairs, thresholds)` | `../mp2_gradient`'s `Frozen` over `pairs.crude`, cut to `pairs.dropped`; `classify` is not run again |
| `crude_energy(frozen, integrals, orbitals)` | `ΔE_crude` at any orbitals and integrals |
| `crude_adjoint(frozen, integrals, orbitals)` | `CrudePass { energy, adjoint, asymmetry }`; `adjoint` is a `FrozenAdjoint`, to be added to the rest's element by element |

## The pass

1. `../mp2_gradient`'s `orbital_stage` over the crude maps, for the crude
   `(i μ̃|K)`, and its `pair_stage` with no partner and an infinite tolerance
   (`frozen.md`, "Decisions"): each pair's `T_D`, ε, K and energy.
2. Per pair, `pno::pao_energy`: `k̄ = 2 T̃`, `φ̄ = D[T]`, and `−⟨T̃, T⟩` to
   `F̄_ii` and `F̄_jj`, both to the one element of a diagonal pair.
3. `T̄_D = K T_D k̄ᵀ + Kᵀ T_D k̄` with `φ̄` into `invariant_domain_adjoint`, and
   `K̄ = T_D k̄ T_Dᵀ` into `exchange_block_adjoint`.
4. `orbitals_adjoint` as it stands.

## Decisions

- **Only the pair lists are cut.** `domains.pairs`, `pair_pao` and `pair_aux`
  hold the dropped pairs alone; the pair list and every map the
  transformation reads are the crude pass's own, over all the pairs it saw.
  The slabs are then `classify`'s, longer than the dropped pairs need, and an
  element no dropped pair reads has a zero adjoint.
- **The crude pass's `s_cut`** (`CcsdThresholds::crude()`) decides the ranks.
- **The asymmetry is an error here**, not only a number returned: above
  `mp2_gradient::pairs::ASYMMETRY`, 1e-8, the pair is named. No amplitude is
  converged, so it is rounding.
- **No pair dropped**: the energy is 0 and every array of the adjoint is
  there, zero, so that a caller adds without a case. Neither stage runs.

## What was measured

At `t_cut_pairs` = 1e-3, nine pairs dropped in each. Bars: 1e-12 Eh, 1e-8, and
1e-6 of the derivative.

| | h2o_dimer | butane |
|---|---|---|
| `ΔE_crude`, Eh | −2.4809e-4 | −2.7830e-4 |
| less `classify`'s | 7.4e-17 | 1.3e-16 |
| the domains' asymmetry | 7.8e-16 | 1.9e-13 |
| `C_core`, h = 1e-7 | 1.4e-11 | 1.6e-9 |
| `C_val`, 1e-6 | 2.1e-10 | 2.4e-9 |
| `F_ao`, 1e-4 | 2.5e-10 | 3.1e-9 |
| S, 1e-6 | 4.0e-9 | 3.5e-9 |
| dipoles, 1e-3 | 1.6e-10 | 1.3e-9 |
| `(μν\|K)`, 1e-2 | 8.3e-11 | 2.8e-10 |
| metric, 1e-5 | 7.5e-12 | 4.3e-10 |

**The steps.** `C_core`, `C_val` and `F_ao` are at
`../../mp2_gradient/notes/orbitals.md`'s steps for the whole pass, the dipoles
at its step for the stage; S is at `C_val`'s, since both move the 1s PAOs. At
ten times and a tenth of each, butane:

| | 10 h | h | h / 10 |
|---|---|---|---|
| `C_core` | 4.1e-6 | 1.6e-9 | 8.9e-9 |
| `C_val` | 1.9e-6 | 2.4e-9 | 2.3e-8 |
| `F_ao` | 8.2e-10 | 3.1e-9 | 4.9e-10 |
| S | 1.7e-6 | 3.5e-9 | 2.5e-8 |
| dipoles | 1.6e-10 | 1.3e-9 | 3.0e-8 |
| `(μν\|K)` | 1.8e-8 | 2.8e-10 | 3.2e-10 |
| metric | 6.5e-8 | 4.3e-10 | 1.6e-8 |

The energy is of fourth degree in `(μν|K)`, so the stencil has no truncation
there and the larger step's error is rounding.
