# dress — the singles folded into a pair's blocks

`src/dress.rs` (#5737), checked by `tests/dress.rs`: `notes/equations.md`'s
"The dressing", for one pair, in its own space, over its own occupied list
and fitting domain.

## The inputs

- the pair's undressed `PairBlocks` and `FockBlocks::scf`: `F_ke` from the
  LMO Fock matrix, `F_ac` from the space's, no `F_kc`;
- `t_k^a` for every k of the pair's list, LMO k's singles carried from its
  singles space into the pair's by `S^{k,p}` (`Bases::singles_in_pair`).
  What of `t_k` lies outside the pair's space is dropped: it is in the
  singles residual through i's own dressing (`notes/r1.md`);
- `X_K = Σ_mc (m c|K) t_m^c` (`coulomb`).

## The Coulomb part is not the pair's

`F'_pq = F_pq + Σ_mc t_m^c [2 (pq|mc) − (pc|mq)]`. The exchange part needs m
near both p and q, so m runs over the pair's list and everything is in the
pair's blocks. The Coulomb part is the potential of the density the singles
add, long-ranged, over every LMO m of the molecule. It is one vector over
the global fitting set, each m contracted in its own singles space from its
own `(m μ̃|K)` slab, `O(naux)` numbers an iteration. A pair fits its own
`(pq|K)` over `{ij}`:

    2 Σ_mc (pq|mc) t_m^c = Σ_{K∈{ij}} B^K_pq [L⁻¹ 2X|_{ij}]_K

which is why `PairBlocks` keeps `L`. The slabs in the singles spaces do not
change with the iterations; `singles_slabs` makes them once.

## The order

With `W^K_kl = Σ_c B^K_kc t_l^c` and `V^K_ak = Σ_c B^K_ac t_k^c`:

1. F' from `B`, `W`, `V` and the Coulomb vector;
2. the annihilation indices: `B̃_ke = B_ke + W_ke`, `B̃_ek = B_ek + W_ek`,
   and `V_ae`, `F'_kc t_e^c`, `F'_ac t_e^c` onto the vo and oo blocks;
3. the creation indices: `−Σ_k t_k^a` of `B̃_kc = B_kc`, `B̃_ke`, `F'_kc`
   and `F̃_ke`.

The largest step is `V`, `2 naux n² n_occ` operations. With no singles both
arguments come back unchanged, so the first CCSD iteration costs no
dressing.

## Results

Zero thresholds, seeded random `t1` up to 0.05, each space its own random
complete basis; the largest absolute difference from `dense::dress` (bar
1e-10):

| | integrals `Bᵀ B` | Fock blocks |
|---|---|---|
| h2o_dimer, 36 pairs | 1.2e-13 | 7.0e-14 |
| butane, every 7th of 91 | 8.5e-13 | 9.3e-13 |
