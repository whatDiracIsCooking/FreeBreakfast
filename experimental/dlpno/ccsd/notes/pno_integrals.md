# pno_integrals — a pair's fitted blocks, the singles spaces, the overlaps

`src/pno_integrals.rs` (#5736), checked by `tests/pno_integrals.rs`: what
the residual reads.

## The spaces

A `Space` is a set of orthonormal virtual orbitals `Q` over a list of
redundant PAOs, with its SCF Fock block `Qᵀ F̃ Q`. Two kinds:

- **a pair's**: its PNOs, `Q = T d` of mp2's `PairState`;
- **LMO i's singles space** (`singles_space`): the diagonal pair ii's
  semicanonical density cut again, at `singles_pno_scale × t_cut_pno`, and
  recanonicalized. The singles are first order in what the PNOs of ii miss,
  so their space is the larger one (butane: 32 to 51 against 21 to 31).

Nothing reads a `Space` as canonical but the Jacobi denominators, which take
`fock`'s diagonal, so any orthonormal basis may stand in for one; the tests
of every residual term use random ones.

## The occupied list

Pair ij's interacting occupied orbitals are every k with a kept (strong or
weak) pair to i or to j. At the defaults on octane that is 21 of 25.

## The blocks

`PairBlocks`, every one over the pair's fitting domain `{ij}` (mp2's
`pair_aux`) with `L⁻¹` applied, `V_{ij} = L Lᵀ`, K fastest. e is an **end**
of the pair, i or j:

| Block | Element | Read by |
|---|---|---|
| `ov` | `B_kc`, k in the list, c in the pair's space | everything |
| `oo` | `B_ke` | `(ki\|ac)~`, `(ki\|lj)~`, `F̃_ke` |
| `eo` | `B_ek` | the singles' `(ki\|lc)~`, i outside the pair kl |
| `vv` | `B_ac` | the ladder, `(ki\|ac)~`, `(ad\|kc)~`, `F̃_ac` |
| `vo` | `B_ae` | `(ai\|bj)~`, `(ai\|kc)~`, `F̃_ae` |

The first index is the creation operator's, so `oo` and `eo` differ once
dressed; undressed one is a copy of the other, and `vo` of `ov`'s two ends.
`B_kl` with neither index an end is in no term and is not stored: #5736's
Scope has the whole square, of which this is `2 / n_occ`.

Every kept pair has blocks, the weak ones too. Their amplitudes are fixed,
but the ring terms of a strong pair ij take the intermediates of ik from
that pair's own space whether ik is strong or weak.

The struct is `Blocks<E>` over `E` ends and `PairBlocks` is `Blocks<2>`:
`../../ccsdt` builds and dresses a triple's three by the same functions.

An integral the sparse maps do not hold is zero: `(k c|K)` for a k of the
list paired with i alone, where c or K is only near j.

## The overlaps

`S^{p,q} = Q_pᵀ S̃ Q_q` for every q whose two orbitals are both in p's
list (`Bases::neighbours`), which holds the pairs sharing an orbital with p,
those of the hole–hole ladder, and p itself (the identity, not stored). One
triangle is kept. `S^{i,p}` between LMO i's singles space and pair p's for
every i in p's list.

## The storage

At `CcsdThresholds::default()`, GB:

| | pairs | `metric` | `ov` | `vv` | `oo` + `eo` | `vo` | blocks | overlaps |
|---|---|---|---|---|---|---|---|---|
| butane | 91 | 0.13 | 0.08 | 0.14 | 0.02 | 0.01 | 0.37 | 0.01 |
| octane | 237 | 0.49 | 0.36 | 0.36 | 0.08 | 0.03 | 1.33 | 0.06 |

`metric` holds `L`, kept because the dressing applies it to the singles'
Coulomb vector (`notes/dress.md`). Octane's blocks take 12 s on 4 cores.

## Results

Each pair in its own random complete basis, zero thresholds, largest
absolute difference from the oracle over the comparisons of
`tests/pno_integrals.rs`:

| | `Bᵀ B` (bar 1e-10) | `S` (bar 1e-12) | `S Sᵀ − 1` (bar 1e-12) |
|---|---|---|---|
| h2o_dimer | 1.6e-13 | 2.0e-14 | 6.0e-15 |
| butane | 1.7e-12 | 3.6e-14 | 9.6e-15 |
