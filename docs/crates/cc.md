# The crates: cc

The rows of the coupled-cluster methods. [`crates.md`](../crates.md) is the index: what the
workspace depends on, the other areas, and the crate graph.

## What is here

One row for each crate or module of one: what it is, and for a crate why
it is its own. The reference is each item's doc comment.

| Crate or module | What |
|---|---|
| `fb_cc` | The coupled-cluster methods, a module a method (`ccsd`, `eom`), over its own kernel library `libfb_cc_kernels.so`; its own crate because it links that library |
| `fb_cc::ccsd::iteration` | The closed-shell DF-CCSD iteration, the `ccsd` step's body, with its cut and layout |
| `fb_cc::ccsd::lambda` | The Λ phase and the Λ iteration over it, the `ccsd_lambda` step's body |
| `fb_cc::ccsd::density` | The density phase and the densities over it, the `ccsd_density` step's body |
| `fb_cc::ccsd::relaxation` | The DF-CCSD gradient's orbital relaxation, where it differs from the DF-MP2 gradient's |
| `fb_cc::eom::solve` | The EOM-CCSD solve, the `eom` step's body, over the right sigma `Sigma` across every GPU, which also serves the DF-CCSD Hessian's ξ^x (`Sigma::xi`) and ζ^x (`Sigma::zeta`) |
| `fb_cc::ccsd::hessian::density` | The first-order densities, the density phase's tangent in t by aux batch, apart from the blocks' family at a first-order B |
| `fb_cc::ccsd::hessian::dress` | The DF-CCSD Hessian's first-order dress along B^x and t1^x, and F̃^(x) |
| `fb_cc::ccsd::hessian::store` | A coordinate's first-order densities over every GPU, D^(x), Γ3^(x) and Γ3_rel[X], with its cut and layout |
| `fb_cc::ccsd::hessian::lambda` | The Λ residual's tangent in its integrals: g2's over the Λ phase, g1's over the density phase; g2's in t2; ζ's g2 rows, its tangent in t |
| `fb_cc::ccsd::hessian::omega` | ξ, the amplitudes' residual's tangent in its integrals, the DF-CCSD Hessian's first-order right-hand side, a share over the EOM right phase |
| `fb_cc::ccsd::hessian::response` | The DF-CCSD Hessian's response part, its terms traces of `n_mo²` stacks on the host |
| `fb_cc::ccsd::hessian::amplitudes` | The first-order amplitudes' solve, `A t^x = −ξ^x` a column at a time over EOM's right sigma |
