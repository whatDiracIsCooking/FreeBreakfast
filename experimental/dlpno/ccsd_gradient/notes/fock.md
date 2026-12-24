# fock — the one-index terms and the hole–hole ladder, backwards

`src/fock.rs`, checked by `tests/fock.rs` on the seeded system (#6209). The
method is `../../README.md`, "The CCSD gradient", "The residual backwards";
the forward is `../../ccsd/notes/r2_fock.md`'s.

## Three steps, last first

1. `fock_term_adjoint`, for each strong pair p, from `Λ_p`: every
   neighbour's `particle‾` and `t̄`, p's own `driving‾`, `F̃̄_vv`, `F̃̄_ke` and
   `W̄`, and `Ḡ`, into a `CouplingsAdjoint`; the overlaps' if asked.
2. `hole_fock_adjoint`, once every strong pair is in: `Ḡ` onto each pair's
   `hole‾`, weak pairs' too.
3. `parts_adjoint`, for each pair, weak ones too: onto its dressed blocks,
   its Fock blocks and its own doubles, whose `t` in W and `u` in `particle`
   and `hole` both add, `t̄ += 2 ū − ūᵀ`.

A caller with an accumulator a thread sums them (`CouplingsAdjoint::add`)
between 1 and 2.

## The carries

At a neighbour q the forward sums the coefficients of `t_q` and `t_qᵀ` and
carries one matrix, and carries `particle_q` up for A. The reverse carries
`Z = Sᵀ Λ S` down once: `t̄_q`, both coefficients' adjoints and through them
W's and the four brackets' are read off it. Beside it are `Ā` down, and
`particle_q` up again, `t̄_p = Λ A + Aᵀ Λ` needing A: three carries to the
forward's two. An overlap's adjoint is another two half carries each for
`particle` and for the doubles.

Which `G_ke` a coefficient holds is written once (`brackets`), and both the
coefficient and its scatter read it.

## Decisions

- **`f_cut` is refused above zero**, an `Error::unsupported`: which coupling
  the forward skips depends on the doubles, so the term steps, and the
  milestone's frozen energy has none skipped.
- **`with_ov` is what the Λ iterations go without.** They need every other
  block's adjoint, for `t̄_1` through the dressing, whose reverse reads all of
  them but `B̄_kc`'s; that one takes most of the products of the size of `B_kc`
  here. What is left does not change, to the bit.
- **`exchange_adjoint`** is apart: the ring's and the energy's `(ia|jb)` go
  back through it too.

## Results

Four-point stencil at 1/8, each array moved alone, bar 1e-10; the largest
error at every strong pair (the term) and every pair (the parts):

| | |
|---|---|
| the term, in the parts, `G`, the doubles, the overlaps | 2.8e-12, 3.3e-14, 5.8e-12, 1.6e-14 |
| one pair's parts, in the blocks, the Fock blocks, the doubles | 4.9e-16, 1.4e-15, 2.8e-15 |
| the three composed, in the doubles, the blocks, the Fock blocks, the overlaps | 5.7e-15, 2.8e-15, 4.9e-14, 1.2e-13 |
