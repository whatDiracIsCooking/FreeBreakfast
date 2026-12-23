# soc_integral_gradient — the spin-orbit operator's integral derivative at fixed densities (#5641)

`src/soc_integral_gradient.rs` is, for three AO matrices `P^k`
(k = x, y, z; in use a transition spin density folded to the AO basis with
the weights `soc::block` gives each component),

```
g_A = Σ_k Σ_μν P^k_μν ∂h^k_μν/∂R_A
```

`3 n_atom` numbers at `3A + k`, for three operators. No response of any
density or decoupling is in it: it is the integral-derivative term alone.

## What was built

One function and one enum:

- `soc_integral_gradient(operator, basis, molecule, c, p: &[Vec<f64>; 3])
  -> Result<Vec<f64>>`. `basis` is the contracted working basis placed on
  `molecule` (primitive-normalized, as `TestMolecule::basis` gives it);
  each `p[k]` is column-major `n × n` over it, any real matrix (only its
  antisymmetric part counts).
- `Operator<'a>`:
  - `BreitPauli { effective }`: `soc::breit_pauli` at
    `soc::nuclear_charges(molecule, effective)`. `h^k = (pV×p)_k / 2c²`,
    so the term is `pvp_gradient::pvxp_gradient` at `P^k / 2c²` and those
    charges. An effective charge sits on its nucleus and moves with it,
    so the derivative is the bare one's at the scaled charge.
  - `Amfi`: `amfi::operator`. Its term is the bare Breit–Pauli one (below).
  - `X2c { stamp, decoupling, scaling }`: `x2c_soc::x2c_soc(stamp, ..,
    Source::Atomic(decoupling), scaling).contracted()`. With
    `h^k = Pᵀ (F ⊙ Rᵀ Xᵀ (pV×p)_k X R) P / 2c²` (`F` the SNSO factors,
    ones for `Scaling::Bare`) and `D^k = P P^k Pᵀ`, the term is
    `pvxp_gradient` over the uncontracted set at
    `X R (F ⊙ D^k) Rᵀ Xᵀ / 2c²` and the bare point charges: `X` and `R`
    are each atom's own (`Decoupling::Dlu`) and `F` depends only on each
    primitive's `l` and nucleus, so none of them moves, as
    `dlu_gradient` treats `W`. `Decoupling::AtomicX` is refused with
    `Error::config` naming it: its `R` is the molecule's and has a
    response. The molecular-X2C source (with the response of `X` and `R`)
    is not here.

**The AMFI statement.** `amfi::operator` is the bare Breit–Pauli operator
plus, on each atom's diagonal, a block made of that atom's one-centre
integrals over its own full shells and its spherical free-atom SAD
density. Such a block is invariant under translating the atom, and (full
shells, spherical density) under rotating it. A nuclear displacement
translates each atom's centre and rotates nothing, so the blocks are the
same at every geometry and contribute no gradient. This is tested, not
assumed: `amfi_blocks_do_not_move` holds `amfi::operator − soc::breit_pauli`
fixed between thioformaldehyde's geometry and one displaced atom by atom
by a seeded random shift (each coordinate in `[−0.3, 0.3)` bohr, largest
0.265), and the `Amfi` gradient is checked against the difference of the
full AMFI operator.

## The checks and the bars

`tests/soc_integral_gradient.rs`, contracted cc-pVDZ, at a seeded
(ChaCha8, seeds 5641–5643, one per operator) random antisymmetric triple
`P^k`, entries in `[−1, 1)`. Against a central difference of
`Σ_k ⟨P^k, h^k(R)⟩`, `h^k` from each operator's forward function at the
displaced geometry, step 1e-3 bohr, one Richardson level (truncation
`O(h⁴)`), relative to the gradient's largest element. The Breit–Pauli
case runs at a test table of effective charges, O 5.5 and S 12.25 (no
table is shipped), so an effective charge is held; the bare charges are
the `Amfi` case's. The picture-changed operator runs both `Scaling::Bare`
and `Scaling::Snso`.

| Molecule | Operator | n | vs difference (bar 1e-7) | `Σ_A g_A` (bar 1e-10) | largest element |
|----------|----------|---|--------------------------|-----------------------|-----------------|
| formaldehyde | Breit–Pauli (effective) | 38 | 1.6e-11 | 7.3e-16 | 4.07e-4 |
| thioformaldehyde | Breit–Pauli (effective) | 42 | 2.1e-10 | 1.8e-15 | 9.11e-4 |
| formaldehyde | AMFI | 38 | 7.0e-12 | 5.2e-16 | 4.69e-4 |
| thioformaldehyde | AMFI | 42 | 2.3e-10 | 1.8e-15 | 9.47e-4 |
| formaldehyde | X2C DLU bare | 38 | 1.0e-11 | 8.0e-16 | 4.08e-4 |
| formaldehyde | X2C DLU SNSO | 38 | 8.1e-12 | 3.8e-16 | 4.62e-4 |
| thioformaldehyde | X2C DLU bare | 42 | 1.9e-10 | 2.3e-16 | 9.57e-4 |
| thioformaldehyde | X2C DLU SNSO | 42 | 5.4e-10 | 3.3e-16 | 4.91e-4 |
| HBr | X2C DLU bare | 32 | 4.8e-9 | 2.1e-16 | 2.09e-3 |
| HBr | X2C DLU SNSO | 32 | 6.3e-9 | 2.7e-16 | 4.00e-4 |

The AMFI blocks' change between the two geometries: 1.1e-18 of their
largest element (6.18e-3), bar 1e-13: rounding of the subtraction alone.

Largest seen against the difference: 6.3e-9 (HBr, SNSO), 16× under the
bar. The plain difference of the whole forward operator was enough here,
with no term-by-term split as `tests/pvp_gradient.rs` needs: the forward
rounding over `2h` is `ε Σ|P^k ⊙ h^k| / 2h`, and it grows with the
heavy atom's tight primitives (Br's core `pV×p` elements) against a
gradient whose largest element is 4e-4 to 2e-3. The error rises from
~1e-11 (C, O, H) to ~2e-10 (S) to ~5e-9 (Br), which reads as that
rounding (not split term by term to prove it). `atomic_x_is_refused` holds the refusal.

## Run times

Debug build (the gated `cargo test --locked`), 2 rayon threads, on the
cloud container: the analytic gradient 0.3–1.8 s a case, each case's 48
(formaldehyde, thioformaldehyde) or 24 (HBr) forward evaluations 6–34 s;
the test binary 88.5 s. A release build of the same test: the gradient
15–135 ms, the whole binary 7.5 s.
