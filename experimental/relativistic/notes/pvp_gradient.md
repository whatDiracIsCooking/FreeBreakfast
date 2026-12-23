# pvp_gradient — nuclear derivatives of `⟨∂ₐμ|V|∂_bν⟩`, contracted (#5453)

## What was built

`src/pvp_gradient.rs`, two functions and a constant:

- `pvp_gradient(basis, charges, m) -> Vec<f64>`:
  `g_A = Σ_μν M_μν ∂/∂R_A (p·Vp)_μν`, `3 n_atom` numbers at `3A + k`.
- `pvxp_gradient(basis, charges, [Option<&[f64]>; 3]) -> Vec<f64>`:
  `g_A = Σ_c Σ_μν M^c_μν ∂/∂R_A (pV×p)_c,μν`, `pvp::pvxp`'s components
  (`G_yz − G_zy` and cyclic). One component's gradient is the others'
  `None`; all three together cost one pass (what a spin-orbit gradient
  contracting three spin densities wants).
- `MAX_MOMENTUM` (8): a pair asks the Boys function for `la + lb + 3`.

`m` is column-major `n × n` over the basis passed, any real matrix (no
symmetry is assumed; only `M`'s symmetric part reaches `p·Vp`, only its
antisymmetric part a `pV×p` component). `charges` are the nuclei, one per
atom in the basis's atom order (`point_charges` of the molecule the basis
was placed on), each moving with its atom. The uncontracted,
primitive-indexed form the X2C (#5456) and DLU (#5458) gradients need is
the same call over `Contraction::Uncontracted`'s basis: the basis is the
argument, nothing else changes.

**The integral.** McMurchie-Davidson, as `pvp`. Moving a centre is minus
the function's derivative, so the bra's centre derivative along `k` of
`G_ab` is `−⟨∂_k∂_a μ|V|∂_b ν⟩`. On each axis the bra then carries up to
two derivatives and the ket up to two (at most three on one axis
together), each `i x^(i−1) − 2α x^(i+1)` on a primitive's power; each
axis's Hermite expansion is run two powers past each shell and read off
as the tables `T^(na, nb)`; the Hermite Coulomb integrals run to
`la + lb + 3`.

**The contraction** (`experimental/one_electron_gradients`' V): per
primitive pair, `M`'s shell block is carried to the Cartesian functions
through the solid harmonics' nonzeros and contracted with the tables into
six Hermite cubes `X_tuv` (bra's and ket's centre derivative on each
axis), once; each nucleus then costs six dot products against its
`R_tuv`. The nucleus's own derivative is minus the bra's and the ket's
(translation invariance per nucleus term), folded into theirs where it
shares their atom, and a term whose bra, ket and nucleus are one atom is
skipped (it moves rigidly). Every ordered shell pair, both orders; one
rayon task per bra shell, the parts summed in shell order (a rerun is
bit-identical); no pair screened.

## The bar and the errors

`tests/pvp_gradient.rs`, water and H2S, contracted cc-pVDZ and
uncontracted, at seeded (ChaCha8, seed 5453) random `M` in `[−1, 1)`:
symmetric for `p·Vp`, antisymmetric for each `pV×p` component. Against a
central difference of `pvp::components` folded and contracted, step
`h = 1e-3` bohr, one Richardson level, relative to each gradient's largest
element:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| each of the four vs the difference | 1e-7 | 1.6e-10 (H2S uncontracted, `pV×p` z) |
| `Σ_A g_A = 0` | 1e-11 | 4.5e-15 (H2S uncontracted, `p·Vp`) |

The contracted sets agree to 2e-12 at worst (water `p·Vp`); the
uncontracted to 1.6e-10 (H2S) and 1.7e-11 (water).

**What the difference contracts.** A plain difference of the whole
`Σ M ⊙ O` missed the bar on H2S uncontracted, at 2.0e-7 of `p·Vp`'s
largest element, and the miss grew as the step shrank (1.5e-7 at 2e-3,
2.0e-7 at 1e-3, 4.8e-7 at 5e-4, 1.2e-6 at 2.5e-4) and never fell below
about 5e-8 at any step up to 1.6e-2: it is the forward integrals'
rounding over `2h`, not the `O(h⁴)` truncation the bar was set for. S's
tightest uncontracted primitives give `p·Vp` elements near `Z α^(3/2)`,
up to 1.9e9 (`reference/data/pvp/h2s_uncontracted_pvp`), whose rounding, ~4e-7 each, over `2h` is ~1e-7 of a gradient of 2e3. Those
elements are in terms that do not move: displacing atom A changes only
the terms holding A as bra, ket or nucleus, and of the nucleus-A terms
not A's own one-centre block, which moves rigidly. The test's difference
contracts exactly those (`components` over the other nuclei for the
blocks touching A, plus `components` over A's nucleus alone outside A's
block): the same difference in exact arithmetic, the constant terms'
contribution being identically zero, and the agreement went from 2.0e-7
to 1.6e-10, now falling with the step as truncation-limited. The analytic
gradient is unchanged by this; only the reference's noise floor is.

The sum rule was 2.2e-11 on H2S uncontracted before the nucleus term was
folded into the bra's or ket's when they share its atom (the three were
summed into `g` separately, the one-centre S terms cancelling between
values ~1e6 times the gradient); after, 4.5e-15.

## Runs

On the cloud container (4 cores, no GPU), debug, `-j 2`:

- `cargo test --locked --test pvp_gradient`: 8–10 s for the one test
  (four cases, each four analytic gradients and 36 forward evaluations of
  `components` twice over). The four analytic gradients per case take
  0.1–0.9 s (H2S contracted the slowest, its long contracted s shells).
- No Python: the reference is `pvp`'s forward function, itself held to
  PySCF by `tests/pvp.rs`.

## Decisions

- **The Boys function** is `src/pvp/boys.rs`, the file `pvp` compiles,
  compiled a second time into this module by `#[path = "pvp"]` (with
  `#[allow(clippy::duplicate_mod)]`): `pvp`'s `mod boys` is private and
  `pvp.rs` was not this issue's to change. Making it `pub(crate) mod boys`
  there would drop the second compilation and the allow; the Hermite
  expansion and Hermite Coulomb recurrences are copied from `pvp.rs` for
  the same reason (both private there).
- **The API** is two functions by operator, not a nine-matrix
  contraction: `p·Vp` takes one `M`, `pV×p` up to three, both over any
  basis.
- **Charges** are one per atom, each moving with its atom; a point charge
  that does not move with an atom (or a one-nucleus gradient) is not
  offered.
