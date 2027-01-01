# The crates: mrpt

The rows of the multireference perturbation theories. [`crates.md`](../crates.md) is the index: what the
workspace depends on, the other areas, and the crate graph.

## What is here

One row for each crate or module of one: what it is, and for a crate why
it is its own. The reference is each item's doc comment.

| Crate or module | What |
|---|---|
| `fb_mrpt` | NEVPT2 and CASPT2 over a reference of `fb-mcscf`'s, a CASCI's or a CASSCF's, on one GPU's guard; its own crate because its dependents differ from `fb-mcscf`'s: it depends on `fb-mcscf` and takes no edge back, so a PT2 push selects `fb-mrpt` and `fb-steps` and none of `fb-mcscf`'s cases |
| `fb_mrpt::inputs` | One state's arrays the classes read, `EnergyInputs`, and the bars a reverse walk adds onto, `EnergyBars` |
| `fb_mrpt::integrals` | What both theories read of the fitted B: its MO blocks, the active `h2e` and the external slabs, a batch at a time, and their adjoints; how B is lent and read, `BMo`, `BPieces` and `BRead`, and the tile cap, `TILE_BYTES` |
| `fb_mrpt::intermediates` | The classes' RDM-only intermediates and the einsum they are written in, each with its reverse |
| `fb_mrpt::class` | The eight excitation classes, a walk's batch, and a class's layout |
| `fb_mrpt::class_solve` | A class's metric, its cut and its eigenbasis over a K the caller gives, a batch's finish and its poles, Sijrs's energy, a pair's coupling against a held ket, the answer, `ClassEnergies`, and H_eff's eigenpairs, `heff`; its `adjoint` takes the bars on the metric back onto the RDMs |
| `fb_mrpt::functional` | An energy's shape as E(h, B, c), `Functional`, and where its Λ lies; the orbital source term and dm3's traces backwards |
| `fb_mrpt::zc` | The inactive multipliers z^c and Φ = ⟨z^c, f⟩'s adjoint |
| `fb_mrpt::lagrangian` | What a Lagrangian takes after its functional's adjoint, for either theory: the tenants and their layout, z^c and Φ, the right-hand sides and the Z-vector, the symmetry gate, and the checks on a multistate W |
| `fb_mrpt::coupling` | Two multistate states' W^PQ and T^PQ, `Pair`, and the sum of their nonadiabatic coupling, `coupling` and `sum_pieces`, not `class_solve`'s element of H_eff; what both D^PT2s read, T's weights and the classes' S₁ over ρ |
| `fb_mrpt::nevpt2` | The DF-NEVPT2, strongly and partially contracted and quasi-degenerate: the energy, and the gradient's, coupling's, Hessian's and cubic's pieces |
| `fb_mrpt::caspt2` | The DF-CASPT2, safe Rust over the crate's top and `fb-mcscf`'s `canonical`. The energy: a state's or an average's Fock and E0, the classes and their couplings, the coupled solve, the state-specific, XMS, XDW and RMS results |
| `fb_mrpt::caspt2::adjoint` | The energy as a function of (h, B, c), one state's or an average's E\[W\], and its adjoint |
| `fb_mrpt::caspt2::{classes_adjoint, sigma_it_adjoint, sigma_ta_adjoint, sigma_ia_adjoint}` | The classes and the couplings between them backwards, bilinear in the amplitudes |
| `fb_mrpt::caspt2::xms_adjoint` | The multistate couplings, the rotation U and the model Fock backwards |
| `fb_mrpt::caspt2::lagrangian` | The Lagrangians over a one-root or an averaged CASSCF, at fixed and dynamic weights: one root's, and one XMS, XDW or RMS state's or coupling's W, over `fb_mrpt::lagrangian` |
| `fb_mrpt::caspt2::nac` | The multistate coupling beside h_PQ: T over the input roots, d^XMS, D^PT2, and the fold of the pieces into one solve |

## What the two theories share

Code that `nevpt2` and `caspt2` both use lives at the crate's top, in a
module of its own beside `class`, `class_solve`, `coupling`, `functional`, `inputs`,
`integrals`, `intermediates`, `lagrangian` and `zc`. Neither theory's module names the
other, and no module at the top names either, in code or in a string: an
error raised there names the piece that failed, and a caller adds its
method by `with_context` or as the `method` it passes.
