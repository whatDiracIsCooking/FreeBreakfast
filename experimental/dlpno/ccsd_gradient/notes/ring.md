# ring — the ring terms, backwards

`src/ring.rs`, checked by `tests/ring.rs` on the seeded system (#6211). The
method is `../../README.md`, "The CCSD gradient", "The residual backwards";
the forward is `../../ccsd/notes/r2_ring.md`'s. The part with `(ki|ac)~` in
the pair's own space is `own_terms`'.

## The two parts

**Linear**, for each k of the pair's list with ik and jk kept, and its
partner with i and j exchanged: `Y = S₁ D⁰ S₂ uᵀ S₃ᵀ` is `r2_ring::gathered` of
`D⁰ S₂ uᵀ`, so `S₁` and `S₃` go back through `gathered_adjoint` and the rest is
three products more: `D̄⁰`, `ū` and, with the overlaps, `S̄₂`.

**Quadratic**, a double sum over k and l. `R` is linear in
`M^C_k = Σ_l S₁ t_ilᵀ S₂ E S₄ᵀ` and `M^D_k` (u_il for `t_ilᵀ`, `L[E]ᵀ` for E),
and each meets `t_jk` once, after the sum over l. So at each k:

1. `M̄ = Ȳ S₃ t_jkᵀ` first, from `Λ` and `t_jk` alone;
2. then one loop over l, which makes the forward's `x = a S₂ b` and its share of
   M, and from M̄ carried to il by kl, `x̄ = S₁ᵀ M̄ S₄`, everything of il, kl and
   the two overlaps they have with p and jk;
3. then `t̄_jk = Mᵀ Ȳ S₃` and `S̄₃`, from M whole.

The nest is the forward's, run once and not twice: M is needed only after the
loop, M̄ only inside it. No third occupied sum appears.

## The count

Products of `n × n` matrices a (k, l), both halves (C and D) together:

| | the forward | `t̄` and the integrals | with the overlaps |
|---|---|---|---|
| M: `S₂ b`, `a ·`, two carries | 8 | 8 | 8 |
| M̄ to il by kl: two carries | | 4 | 4 |
| `ā = x̄ (S₂ b)ᵀ`; `a S₂` and `b̄ = (a S₂)ᵀ x̄` | | 6 | 6 |
| `S̄₁`, `S̄₄`, and `S̄₂` by `x̄ bᵀ` | | | 8 |
| | 8 | 18 | 26 |

2.25 and 3.25 times the forward's: the first at every Λ iteration, the second
once.

## Decisions

- **The integrals' adjoints are in every path** and the overlaps' in the last
  one: `D̄⁰` reaches `t̄_1` through `B̃̄_ae` and the dressing. `Ē` does not, it
  ends in `B̄_kc`; it is one product a half, kept so that there is one path.
- **`parts_adjoint`'s `with_ov`** is `fock`'s: without it `Ē` and `D̄⁰`'s other
  half are not taken on to `B̄_kc`.

## Results

Four-point stencil at 1/8 at every strong pair, each array moved alone, bar
1e-10. The linear part is the term with every `(kc|ld)` zero, the quadratic
with every `D⁰` zero:

| | integrals | doubles | overlaps |
|---|---|---|---|
| linear | 2.7e-13 | 1.8e-13 | 6.5e-15 |
| quadratic | 1.3e-12 | 2.5e-14 | 1.8e-13 |
| the whole term | 1.5e-12 | 5.7e-14 | 1.0e-13 |

One pair's integrals, in its blocks: 3.2e-16.
