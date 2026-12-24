# `experimental/grid/`: per-atom DFT grids (`fb-grid`)

The prototype of the tree's DFT integration grid, on the host (milestones
99, 102, 106, 116, 119, 126 and 130): the atomic grids, their partition into a molecular grid
by Stratmann-Scuseria-Frisch's (SSF) scheme, the SAD density integrated
on it, each point's neighbour list, the partition's nuclear derivatives
through third order over those lists, and the grid response of a model
functional through its cubic, fused over the lists so that no
`points × 3N` array is formed; and a real functional on it, `lda,vwn` and
`pbe,pbe`: the AOs, the density from a density matrix, E_xc and V_xc,
and the xc gradient with every grid-response term; and the
self-consistent density-fitted Kohn-Sham energy, its nuclear gradient and
Hessian, its static polarizability and its excitations, for
`lda,vwn`, `pbe,pbe` and B3LYP, of a closed shell (its triplets too) and of
an open one; for a closed shell, that energy's cubic contracted with two
directions, and the energy and gradient of two meta-GGAs (TPSS, r2SCAN) and
two range-separated hybrids (CAM-B3LYP, wB97X), with D3(BJ) on
either if asked; and its singlets' excited-state gradients. Every piece is checked
against PySCF's goldens (`tests/data/`, so no test needs PySCF) or
against a central difference of the piece one order down. The last
section is the plan for moving it into the tree.

## The scheme (decided)

PySCF's defaults (`pyscf.dft.gen_grid`), with SSF's partition:

- the **Treutler-Ahlrichs** (M4) radial rule, `radi.treutler_ahlrichs`, with
  PySCF's atom-specific scale ξ;
- the **Lebedev** angular rules;
- **NWChem pruning**, `gen_grid.nwchem_prune`, over `radi.BRAGG_RADII`;
- PySCF's **levels 0 to 9** (`gen_grid.RAD_GRIDS`, `ANG_ORDER`), by period;
- the **SSF** partition, `gen_grid.stratmann`: Becke's cell products with
  Stratmann, Scuseria and Frisch's pair factor (`fb_grid::ssf`), exactly 0
  or 1 outside `|ν| < a = 0.64`, with Treutler's radius adjustment,
  `radi.treutler_atomic_radii_adjust`, over `radi.BRAGG_RADII`. As PySCF's
  `stratmann`, it is the pair factor alone: none of the paper's weight
  screening is applied, and every weight is `P_A / Σ_B P_B` exactly.

`fb_grid::becke::Scheme` is spelled at every `Becke::new` and
`MolecularGrid::new`: `Scheme::Ssf` is the decided one, and
`Scheme::OriginalBecke` (`gen_grid.original_becke`, PySCF's default
`becke_scheme`) stays, the reference every SSF test is run beside.

The atomic grid is a stamp keyed by **(Z, level)**: a standard grid does not
depend on the orbital basis.

## The modules

Each is a file of its own (`src/lib.rs`), and each module's doc is its
derivation:

| module | what it is | checked by |
|---|---|---|
| `lebedev` | the 32 Lebedev-Laikov rules of PySCF's `LEBEDEV_ORDER` | `tests/lebedev.rs`, PySCF's points |
| `radial` | the Treutler-Ahlrichs rule, the Bragg radii, the level table | `tests/radial.rs`, PySCF's |
| `becke` | the partition weights, under either `Scheme`: Becke's cell function or SSF's | `tests/becke.rs`, PySCF's under both |
| `ssf` | SSF's pair factor and its first three derivatives | `tests/ssf.rs` |
| `density` | the spherically averaged SAD density of an atom, and its sum | `tests/density.rs` |
| `atomic` | one element's pruned grid, the stamp per (Z, level) | `tests/atomic.rs`, PySCF's; `tests/atom_count.rs` |
| `molecule` | the stamps placed and partitioned by a `Scheme`, and a grid restricted to a subset of its points | `tests/molecule.rs`, PySCF's under both |
| `neighbours` | each riding point's neighbour list under SSF, the nuclei its weight depends on near the geometry, found through a cell list over the nuclei, in compressed rows: the layout of every local derivative | `tests/neighbours.rs`, a weight over its list alone against the grid's, to 1e-14; an unlisted nucleus flat; the cell-list search's lists the ones testing every pair gives |
| `becke_d1`, `becke_d2`, `becke_d3` | the weights' first, second and third nuclear derivatives, the points riding on their atoms, the second and third as products with one or two 3N-vectors by running products over the cell products' factors: dense over every nucleus (the reference) and local over each point's list (`*_local`), one per-point routine for both | each `tests/becke_d<n>.rs`, a central difference of the order below; the local against the dense |
| `response` | a model functional's gradient, Hessian-vector product and cubic contraction, every grid-response term included, the weight terms fused over each chunk's lists; the gradient's weight term over any per-point values (`weight_term`) | `tests/response.rs`, central differences of the energy, the gradient and the Hessian product; the fused against the dense |
| `xc`, `xc::lda`, `xc::pbe`, `xc::b88`, `xc::lyp` | the functionals at one point, unpolarised in libxc's conventions: `Xc` (`e = ρ ε_xc`, `vrho`, `vsigma`) from `Functional::eval(ρ, σ)`; Slater, VWN5 (`LDA_C_VWN`), PW92 (`LDA_C_PW`, and `LDA_C_PW_MOD` as `lda::pw92_mod`), `lda,vwn`, PBE exchange and correlation (`GGA_X_PBE`, `GGA_C_PBE`), `pbe,pbe`, Becke 88 (`GGA_X_B88`), closed-shell LYP (`GGA_C_LYP`), `LDA_C_VWN_RPA` and B3LYP's semilocal sum, its exact-exchange fraction from `Functional::exact_exchange`, zeros at ρ ≤ 0; the second partials `Xc2` (`v2rho2`, `v2rhosigma`, `v2sigma2`) from `Functional::eval2`, and the third `Xc3` (`v3rho3`, `v3rho2sigma`, `v3rhosigma2`, `v3sigma3`) from `Functional::eval3` | `tests/xc_lda.rs`, `tests/xc_pbe.rs` and `tests/xc_b3lyp.rs`, libxc's values over the golden's (ρ, s) ladder to 1e-12 relative; `vrho` and `vsigma` against central differences of `e`; PBE at σ = 0 is Slater plus `pw92_mod`, B88 there Slater, LYP its local part; the second partials to libxc's 1e-12 relative (where a row's terms cancel, PBE correlation at s >= 8 and four more, to a bound on libxc's cancellation) and against central differences of `vrho` and `vsigma`; the third to the same (PBE correlation at s >= 5.5 and five more rows to the bound, B3LYP to its parts' bars together at five zero crossings) and against central differences of the second, B88's near σ = 0 against its power series |
| `xc::tpss` | the meta-GGAs' entry point `Functional::eval_tau(ρ, σ, τ)`, `XcTau` (`e`, `vrho`, `vsigma`, `vtau`), τ = ½ Σ_i \|∇φ_i\|² (`Functional::needs_tau`), σ past its bound 8ρτ taken at it; TPSS exchange (`MGGA_X_TPSS`), correlation (`MGGA_C_TPSS`, over PBE's) and their sum. First partials, closed-shell | `tests/xc_tpss.rs`, libxc's values over the golden's (ρ, s, α) ladder to 1e-12 relative (`vtau` of `e/τ_unif` where it is 0 or beside a sign change), and central differences of `e` in ρ, σ and τ there |
| `xc::r2scan` | r2SCAN exchange (`MGGA_X_R2SCAN`), correlation (`MGGA_C_R2SCAN`) and their sum, for `Functional::eval_tau` | `tests/xc_r2scan.rs`, as `tests/xc_tpss.rs` (`vrho` at (s, α) = (5, 9/4) to a bound on the rounding of the switch's polynomial, `vsigma` of `e/σ₁` on 12 rows near a sign change) |
| `xc::cam_b3lyp` | CAM-B3LYP's semilocal part (`HYB_GGA_XC_CAM_B3LYP`), closed-shell with first partials alone, from `Functional::eval` at `Functional::CamB3lyp`: 0.35 B88 + 0.46 B88 of `erfc(ωr)/r` + 0.19 VWN5 + 0.81 LYP, ω = 0.33; `attenuate`, the short range of any closed-shell exchange by the ITYH factor (`GGA_X_ITYH` over B88). `Functional::exact_exchange` is 0.19 and `Functional::long_range` `(0.33, 0.46)`, `fb_host_scf::rhf`'s `Options::long_range` | `tests/xc_cam_b3lyp.rs`, libxc's values of the sum and of `GGA_X_ITYH` over the golden's (ρ, s) ladder to 1e-12 of each value's terms (one of the sum's `vsigma` cancels, and libxc's own `GGA_X_ITYH` `vsigma` in a dilute gas, where it is held to its series); `vrho` and `vsigma` against central differences of `e` at its points; no step where the factor's series meets its closed form; finite down to 1e-300 |
| `xc::wb97x` | wB97X's semilocal part (`HYB_GGA_XC_WB97X`), closed-shell with first partials alone, from `Functional::eval` at `Functional::Wb97x`: B97's series in the reduced gradient over Slater of `erfc(ωr)/r`, ω = 0.3, and over PW92's same- and opposite-spin parts. `Functional::exact_exchange` is 0.157706 and `Functional::long_range` `(0.3, 0.842294)` | `tests/xc_wb97x.rs`, libxc's values over the golden's (ρ, s) ladder to 1e-12 of the magnitude of the terms, which alternate in sign; `vrho` and `vsigma` against central differences of `e` at its points; the σ = 0 limit; finite down to 1e-300 |
| `xc::lda`, spin-polarised | the LDAs of two spin densities in libxc's polarised conventions and order: `XcSpin` (`e`, `vrho` a, b, `vsigma` aa, ab, bb) from `Functional::eval_spin([ρ_a, ρ_b], [σ_aa, σ_ab, σ_bb])`, a channel at or below 0 empty: Slater by the spin scaling, VWN5, VWN_RPA and PW92 by their interpolations in ζ, `lda,vwn`, and `LDA_C_PW_MOD` as `lda::pw92_mod_spin`; the second partials `XcSpin2` (`v2rho2` aa, ab, bb) from `Functional::eval_spin2` and `lda::pw92_mod_spin_d2` | `tests/xc_spin_lda.rs`, libxc's polarised values over the (ρ, ζ) ladder, ζ = 1 included, to 1e-12 relative; `vrho` against central differences of `e`; the closed-shell limit; finite down to 1e-30 in either channel; `v2rho2` to 1e-12 relative or a bound on the rounding where its terms cancel, and against central differences of `vrho`, the mixed one from both sides |
| `xc::pbe`, `xc::b88`, spin-polarised | PBE exchange and correlation, `pbe,pbe` and Becke 88 of two spin densities, from `Functional::eval_spin`: the exchanges by the spin scaling, correlation over the polarised `LDA_C_PW_MOD` with the spin factor φ(ζ) and the total gradient `σ_aa + 2σ_ab + σ_bb`; the fifteen second partials from `Functional::eval_spin2` | `tests/xc_spin_pbe.rs`, libxc's polarised values over the (ρ, ζ, s, cosine) ladder, ζ = 1 included, to 1e-12 relative (PBE correlation past `t = 1`, where libxc's terms cancel, to a bound on its rounding); the five first partials against central differences of `e`; the closed-shell limit; at σ = 0 the LDAs; finite down to 1e-300 in either channel; the second partials to the same bars, against central differences of the first, each mixed one from both sides, and at ζ = 0 their singlet combinations `eval2`'s |
| `xc::lyp`, spin-polarised | Lee-Yang-Parr correlation of two spin densities in Miehlich's open-shell form (`GGA_C_LYP`), by `Functional::eval_spin`, and B3LYP's semilocal sum at `Functional::eval`'s coefficients; the second partials of both from `Functional::eval_spin2` | `tests/xc_spin_b3lyp.rs`, libxc's polarised values over the (ρ, ζ, s, angle) ladder, ζ = 1 included, to 1e-12 relative, 17 named values where the terms cancel to a bar on the terms; LYP's five partials against central differences of `e`; the closed-shell limit; finite down to 1e-300 in either channel; the fifteen second partials to 1e-12 relative, 71 named `v2rho2` values where the terms cancel to a bar on the terms, LYP's against central differences of the first, each mixed one from both sides, and the singlet combinations against `eval2` |
| `ao` | every spherical AO of a placed basis at points, in the tree's order and normalisation, with its first to fourth derivatives in r, chunk by chunk into a caller's buffer; and a chunk's shells that can exceed a cutoff, by a bound (`screen`, `mask`), and the block over them alone (`eval_chunk_masked`) | `tests/ao.rs`, `ks`'s AO golden on water and formaldehyde; central differences of the values and of the first to third derivatives (the third in cc-pVDZ and cc-pVTZ, through f, the fourth in cc-pVDZ and cc-pVTZ-JKFIT, through g); `trace(D S)` on the level-3 grid; what a mask leaves out below its cutoff, what it keeps to the bit |
| `ks_density` | ρ, ∇ρ and σ, and τ when asked (`*_with_tau`), at points from a symmetric AO density matrix and the AOs, `φD` once per chunk reused for both; per chunk from an evaluated AO block (`chunk`) or over a whole grid on rayon (`density`), and over each chunk's surviving AOs alone at a cutoff (`density_masked`) | `tests/ks_density.rs`, `ks`'s ρ golden on water and formaldehyde; ∇ρ against a central difference of ρ at a random D; `Σ w ρ` against the golden's electron count at levels 1 and 3; τ against `ks`'s τ golden on water, and `Σ w τ` at a random D against `trace(D T)`; the masked density against the dense one |
| `ks` | an LDA's, a GGA's or a meta-GGA's N, E_xc and V_xc at a fixed symmetric D on a molecular grid, PySCF's `nr_rks`: per chunk ρ (and ∇ρ, σ, and τ) by `ks_density::chunk`, the functional at each point (`chunk`), and V's lower triangle as one product, an LDA's `φᵀ (w vrho φ)`, a GGA's symmetrised `φᵀB + Bᵀφ` with `B = ½ w vrho φ + 2 w vsigma ∇ρ·∇φ`, a meta-GGA's with `Σ_k (∂_kφ)ᵀ(½ w vtau ∂_kφ)` more, the chunks added in point order (`vxc`); or, at a cutoff, over each chunk's surviving AOs alone (`vxc_masked`) | `tests/ks.rs`, `ks`'s `lda,vwn` and `pbe,pbe` E_xc, V_xc and N on water and formaldehyde at SSF levels 1 and 3; `⟨V, δD⟩` against a central difference of E_xc at a random `D = C Cᵀ`, for each and for TPSS exchange; V symmetric, and the same on one thread; the masked against the dense, to a bound; `tests/kohn_sham.rs`, the SCF it is put through ("A Kohn-Sham SCF", below) |
| `uks` | an LDA's or a GGA's (or a hybrid's semilocal part's) N of each spin, E_xc and `V_s = ∂E_xc/∂D_s` at fixed symmetric `[D_a, D_b]`, PySCF's `nr_uks`: `ks` for two spins, chunk for chunk, each spin's density by `ks_density::chunk`, `Functional::eval_spin` at each point (`chunk`), and per spin `φᵀB + Bᵀφ` with `B_s = ½ w vrho_s φ + w (2 vsigma_ss ∇ρ_s + vsigma_ab ∇ρ_s')·∇φ` (`vxc`) | `tests/uks.rs`, `lda,vwn`, `pbe,pbe` and B3LYP on water and formaldehyde at SSF level 1: `⟨V_s, δD_s⟩` against a central difference of E_xc at random `D_s = C_s C_sᵀ` of unequal occupations, each spin; `ks::vxc`'s at equal spin densities; each `V_s` symmetric, and the same on one thread |
| `ks_kernel` | the xc response matrix of a trial density, `f_xc[δD]`, the linear change of `ks::vxc`'s V at a ground-state D with the grid and the AOs fixed: an LDA's `φᵀ (w v2rho2 δρ φ)`, a GGA's (and a hybrid's semilocal part's) `φᵀB + Bᵀφ` through all three second partials, `δσ = 2 ∇ρ·δ∇ρ`; the ground state's partials held (`KsKernel::new`), the AOs evaluated again per chunk at each trial density (`KsKernel::apply`), which is `fb_host_scf::cphf`'s `Kernel`; and its derivative by D along a second trial density, through the third partials (`KsKernel::apply2`), each over every AO or, at a cutoff, each chunk's surviving ones alone (`KsKernel::masked`); and the nuclear gradient of `⟨X, f_xc[Y]⟩` at fixed matrices with the grid's whole response (`gradient`, by term `gradient_terms`), and the derivative of `f_xc[X]`'s matrix along one direction of the nuclei (`derivative`) | `tests/ks_kernel.rs`, a central difference of V along a random δD on water and formaldehyde at a random `D = C Cᵀ`; `⟨a, f[b]⟩ = ⟨b, f[a]⟩`; the same bits on one thread; `apply2` against a central difference of `apply` along a random δD of D, and each GGA function's at zero σ partials against the LDA's (`src/ks_kernel/tests.rs`); the masked kernel against the dense one, to a bound, its symmetry and its `apply2`; `tests/ks_kernel_nuclear.rs`, on `tests/ks_hessian.rs`'s seeded molecules under both schemes, `gradient` against a five-point difference of the form with the grid and the AOs rebuilt, its sum over the atoms and its symmetry, and `derivative` against that of the matrix |
| `uks_kernel` | the xc response matrices of a pair of trial densities, the linear change of `uks::vxc`'s two along `(δD_a, δD_b)` at a ground-state `[D_a, D_b]`: `ks_kernel` for two spins, through all fifteen of `Functional::eval_spin2`'s second partials, held with each spin's ∇ρ from one walk (`UksKernel::new`), the AOs evaluated again at each pair (`UksKernel::apply`), which is `fb_host_scf::ucphf`'s `SpinKernel`; at a closed shell its value at `(δD/2, −δD/2)` is the triplet response | `tests/uks_kernel.rs`, `lda,vwn` and `pbe,pbe` on water and formaldehyde: a central difference of both `V_s` along independent random `δD_s` at random `D_s` of unequal occupations; the symmetry of the form over both spins; `KsKernel::apply` at equal spin densities; the same bits on one thread |
| `vxc_derivative` | `ks::vxc`'s matrix differentiated by every nuclear coordinate at a fixed D, the xc part of a nuclear perturbation's right-hand side: `3N` symmetric matrices in three terms, explicit (the AOs moving with their atoms, and ρ through them: a fixed grid's derivative), riding (the points on their parents) and weight (over each chunk's neighbour lists) (`vxc_derivative`, `VxcDerivative::total`), of an LDA, a GGA or a hybrid's semilocal part; and the second derivative along two directions, one matrix, as `ks_cubic` takes its own (`second`) | `tests/vxc_derivative.rs`, a five-point difference of V with the grid and the AOs rebuilt, `lda,vwn` and `pbe,pbe` on water under both schemes and formaldehyde under SSF (the points clear of its switch), B3LYP on water, at a random `D = C Cᵀ`; the sum over the atoms, zero; the same bits on one thread; `second` against a five-point difference of the first's contracted matrix on `tests/response.rs`'s seeded molecules |
| `uks_vxc_derivative` | `uks::vxc`'s two matrices differentiated by every nuclear coordinate at fixed `[D_a, D_b]`: `vxc_derivative`'s terms per spin, each spin's density changing through its own D and both meeting in the spin-polarised second partials; the terms' sum, `3N` symmetric matrices a spin, contracted once a coordinate (`vxc_derivative`), or the three apart (`vxc_derivative_terms`) | `tests/uks_vxc_derivative.rs`, `lda,vwn` and `pbe,pbe` on water and formaldehyde at SSF level 1: a five-point difference of `uks::vxc`'s matrices with the grid and the AOs rebuilt, on the points clear of the partition's switch, at random `D_s = C_s C_sᵀ` of unequal occupations; the sum over the atoms, zero; `vxc_derivative`'s at equal spin densities; the terms' sum; the same bits on one thread |
| `ks_scf` | the self-consistent closed-shell DF-RKS of a pure functional (a meta-GGA's energy and gradient alone, the rest refused by name), a hybrid or, for the energy and the gradient, a range-separated hybrid: `fb_host_scf::rhf` at the functional's exact exchange, `Functional::exact_exchange` and `long_range`, with `ks::vxc` through its Fock hook, on one SSF grid (`rks`), returning the `Scf` with E_xc, the electron count and the grid; and its nuclear gradient with the grid's and the fitting set's whole response, `fb_host_scf::rhf_gradient` with `ks_gradient::gradient` as its hook's term (`gradient`); D3(BJ) on both if asked (`Options::dispersion`, refused by the Hessian and the cubic); and its static polarizability, `fb_host_scf::cphf` with `ks_kernel` as its `Kernel` (`polarizability`) | `tests/ks_scf_rsh.rs`, CAM-B3LYP and wB97X against PySCF's on water, formaldehyde and H2S; `tests/ks_scf.rs`, PySCF's `dft.RKS(mol).density_fit()` on the same three, `lda,vwn`, `pbe,pbe` and B3LYP at levels 1 and 3; the energy's central difference along a seeded orbital rotation, zero at the converged orbitals and `⟨F, δD⟩` at the Hartree-Fock ones; `tests/ks_scf_gradient.rs`, the gradient against PySCF's with `grid_response` and `auxbasis_response` at level 1, against a five-point difference of the energy along seeded directions, and its translation invariance; `tests/ks_polarizability.rs`, the polarizability against PySCF's and a difference of the dipole in a finite field; `tests/ks_scf_mgga.rs`, TPSS's and r2SCAN's energy, D and gradient against PySCF's, and each refusal |
| `ks_scf::hessian` | the nuclear Hessian of `ks_scf`'s energy, the derivative of its gradient with the grid's and the fitting set's whole response: `fb_host_scf::rhf_hessian` with `ks_hessian` over the 3N unit directions, `vxc_derivative` and `ks_kernel` as its hook's three parts; or with the grid held (`GridResponse::Fixed`), PySCF's analytic one | `tests/ks_scf_hessian.rs`, on water, formaldehyde and H2S, `lda,vwn`, `pbe,pbe` and B3LYP at level 1: seeded products against a five-point difference of `ks_scf::gradient`, every element against `ks_response`'s difference of PySCF's gradient, symmetry and translation invariance, and the held grid's against PySCF's analytic Hessian |
| `ks_scf::cubic` | the third nuclear derivatives of `ks_scf`'s energy contracted with two directions, the derivative of its Hessian's product along the first, the grid's and the fitting set's whole response in it: `fb_host_scf::rhf_cubic`, the 2n+1 rule over the Hessian's own first-order responses, with `ks_cubic`, `vxc_derivative` and its `second`, `ks_hessian::hessian_times_density` and `ks_kernel` as its hook's parts | `tests/ks_scf_cubic.rs`, on water, formaldehyde and H2S, `lda,vwn`, `pbe,pbe` and B3LYP at level 1: against `ks_cubic.json`'s difference of the Hessian's product along two seeded pairs of directions, 1e-7; symmetry in the two directions and translation invariance, 1e-9 |
| `ks_excitations` | the singlet and the triplet excitations of a converged `ks_scf::Rks`, dense over the occupied-virtual pairs: `A` and `B` over the SCF's fitted integrals, `ks_kernel` and the scaled exchange of the nonsymmetric transition densities (`matrices`), the triplets' without the Coulomb term and with `uks_kernel` at opposite spin densities (`triplet_matrices`), the Tamm-Dancoff states (`tda`, `triplet_tda`) and the full linear response's by `(A−B)^½ (A+B) (A−B)^½` (`tddft`, `triplet_tddft`, a triplet instability its error), each with X and Y, a singlet with its transition dipole and oscillator strength; no iterative solver. A singlet state's difference density, unrelaxed and relaxed by the Z-vector (`relaxed_density`), and its excitation energy's nuclear gradient, the grid's response in every term (`gradient`) or the grid held (`gradient_on`), to which `ks_scf::gradient` adds the ground state's | `tests/ks_excited_gradient.rs`, the total gradient against differences of PySCF's excited-state energy along three directions, its translation invariance, and what a held grid costs it at levels 1 and 3; `tests/ks_excited_density.rs`, the relaxed dipole against the excitation energy's difference over a field and against PySCF's; `tests/ks_excitations.rs`, PySCF's dense TDA and TDDFT energies, singlet and triplet, on `ks_scf`'s nine level-1 cases; the singlet TDDFT states' sum against the golden polarizability; the symmetry of `A` and `B`; the equations' and the normalisation's residuals; stretched H2's triplet instability |
| `uks_excitations` | the spin-conserving excitations of a converged `uks_scf::Uks`, dense over the alpha and the beta occupied-virtual pairs together: `A` and `B` over the SCF's fitted integrals, `uks_kernel` and each spin's own scaled exchange (`matrices`), and `ks_excitations`' two solves (`tda`, `tddft`) with the vectors, the transition dipoles and the oscillator strengths; no spin-flip states, no `⟨S²⟩`, no iterative solver | `tests/uks_excitations.rs`, PySCF's dense TDA and TDDFT energies on triplet methylene and NH2, three functionals at level 1; the TDDFT states' sum against the golden polarizability; the symmetry of `A` and `B`, and `A + B` against `ucphf::product`; the residuals; water's singlet against `ks_excitations` |
| `uks_scf` | the self-consistent open-shell DF-UKS of a pure functional or a hybrid, at the molecule's multiplicity: `fb_host_scf::uhf` at the functional's fraction of exact exchange with `uks::vxc` through its spin hook, on one SSF grid (`uks`), returning the `Uhf` with E_xc, each spin's electron count and the grid; and its nuclear gradient with the grid's and the fitting set's whole response, `fb_host_scf::uhf_gradient` with `uks_gradient::gradient` as its spin hook's term (`gradient`); and its static polarizability, `fb_host_scf::ucphf` with `uks_kernel` as its `SpinKernel` (`polarizability`) | `tests/uks_scf.rs`, PySCF's `dft.UKS(mol).density_fit()` on triplet methylene and NH2, `lda,vwn`, `pbe,pbe` and B3LYP at levels 1 and 3; the energy's central difference along a seeded rotation of each spin's orbitals, zero at the converged ones and `⟨F_σ, δD_σ⟩` at the Hartree-Fock ones; water's singlet against `ks_scf::rks`; `tests/uks_scf_gradient.rs`, the gradient against PySCF's with `grid_response` and `auxbasis_response` and against a five-point difference of `uks`'s energy, and water's singlet against `ks_scf::gradient`; `tests/uks_polarizability.rs`, the polarizability against PySCF's, a difference of the dipole in a finite field, and `ks_scf`'s at water's singlet |
| `uks_scf::hessian` | the nuclear Hessian of `uks_scf`'s energy, the derivative of its gradient with the grid's and the fitting set's whole response: `fb_host_scf::uhf_hessian` with `uks_hessian` over the 3N unit directions, `uks_vxc_derivative` and `uks_kernel` as its spin hook's three parts; or with the grid held (`GridResponse::Fixed`), PySCF's analytic one | `tests/uks_scf_hessian.rs`, on triplet methylene and NH2, `lda,vwn`, `pbe,pbe` and B3LYP at level 1: seeded products against a five-point difference of `uks_scf::gradient`, every element against the `uks` golden's difference of PySCF's gradient, symmetry and translation invariance, and the held grid's against PySCF's analytic Hessian; water's singlet against `ks_scf::hessian` |
| `dispersion` | Grimme's D3 with Becke-Johnson damping, two-body only, of the nuclei alone, H to Kr: the coordination numbers (`coordination_numbers`), the C6 interpolated in them (`pair_c6`) and the damped sum (`d3bj`), and its nuclear gradient, the coordination numbers' in it (`d3bj_gradient`), at B3LYP's or PBE's `Parameters`; its numbers (`dispersion/tables.rs`) the `dftd3` package's, copied by `tools/grid/d3_reference.py` | `tests/dispersion.rs`, the package's coordination numbers, C6, energies and gradients on `ks_scf`'s three molecules and a seeded 12-atom H/C/N/O/S cluster; the gradient against a five-point difference on the cluster, and its translation invariance; B3LYP-D3(BJ)'s SCF on water against PySCF's plus the package's; far from every reference, the nearest's C6 |
| `ks_gradient` | an LDA's, a GGA's or a meta-GGA's E_xc gradient at a fixed D (D's elements fixed, the AOs riding on their atoms), every grid-response term, as `response::Gradient`'s three: the explicit `−2 Σ w t` over each atom's AOs, `t = vrho ∇φ (φD) + ∇∇φ u (φD) + ∇φ (u · ∇φD)` with `u = 2 vsigma ∇ρ` (a meta-GGA's with `½ vtau ∇∇φ (∇φD)` more), the points riding on their parents (`w (vrho ∇ρ + ∇∇ρ u)`, and `w vtau ∇τ`), and `response::weight_term` at `e`; per chunk `ks::chunk` on an AO block one order past the density's, a GGA's `u · ∇φ D` one more product with D, the chunks added in point order (`gradient`); or, at a cutoff, over each chunk's surviving AOs alone (`gradient_masked`) | `tests/ks_gradient.rs`, `ks`'s `grid_response=True` `lda,vwn` and `pbe,pbe` gradient goldens, weight term and total, on water and formaldehyde under SSF; on `tests/response.rs`'s seeded molecules at a random `D = C Cᵀ`, under both schemes, for each functional and for TPSS exchange, the gradient against a five-point difference of E_xc with the grid and AOs rebuilt, and its translation invariance; the same on one thread; the masked against the dense, to a bound |
| `uks_gradient` | an LDA's or a GGA's (or a hybrid's semilocal part's) E_xc gradient at fixed `[D_a, D_b]`, every grid-response term, as `response::Gradient`'s three: `ks_gradient`'s explicit and riding sums once per spin, at `D_s`, `vrho_s` and `u_s = 2 vsigma_ss ∇ρ_s + vsigma_ab ∇ρ_s'`, and `response::weight_term` at the total `e` (`gradient`) | `tests/uks_gradient.rs`, on `tests/ks_gradient.rs`'s seeded molecules at random `D_s = C_s C_sᵀ` of unequal occupations under SSF, `lda,vwn` and `pbe,pbe`: a five-point difference of `uks::vxc`'s E_xc with the grid and AOs rebuilt, and the translation invariance; `ks_gradient::gradient`'s three terms at equal spin densities; the `uks` golden's `grid_response=True` xc gradient, those two and B3LYP, on methylene and NH2; the same on one thread |
| `ks_hessian` | an LDA's or a GGA's E_xc Hessian (a hybrid's semilocal part) at a fixed D times a direction, the derivative of `ks_gradient::gradient`'s total along it, every grid-response term, split into the gradient's three; many directions over one evaluation of each chunk's AOs, φD, functional and weights (`hessian_products`), or with the grid held (`GridResponse::Fixed`); and the product differentiated along a trial density, `ks_cubic`'s sums with it in the first direction's place (`hessian_times_density`) | `tests/ks_hessian.rs`, `lda,vwn` and `pbe,pbe`, on `tests/ks_gradient.rs`'s seeded molecules at a random `D = C Cᵀ`, under both schemes: a five-point difference of the gradient with the grid and AOs rebuilt (SSF's on the points clear of its switch), and of its explicit term at a held grid; `⟨a, H b⟩ = ⟨b, H a⟩`, zero at a uniform translation; the same bits on one thread and among other directions; `hessian_times_density` against a five-point difference of the product along X, and `⟨c, H_X b⟩ = ⟨X, V[b, c]⟩` with `vxc_derivative::second` |
| `ks_cubic` | an LDA's or a GGA's E_xc third derivatives (a hybrid's semilocal part) at a fixed D contracted with two directions, the derivative of `ks_hessian::hessian_times` along the first, every grid-response term, the weights' `becke_d3` among them: the gradient's formula with each factor carried beside its derivatives along the two (`cubic_times`) | `tests/ks_cubic.rs`, `lda,vwn` and `pbe,pbe`, on `tests/response.rs`'s seeded molecules at a random `D = C Cᵀ`: a five-point difference of `hessian_times` with the grid and AOs rebuilt, on the points clear of SSF's switch, and under the original scheme; `⟨c, C(a, b)⟩ = ⟨a, C(b, c)⟩`; the same bits on one thread |
| `uks_hessian` | an LDA's or a GGA's E_xc Hessian (a hybrid's semilocal part) at fixed `[D_a, D_b]` times a direction, the derivative of `uks_gradient::gradient`'s total along it, every grid-response term, split into the gradient's three: `ks_hessian`'s sums once per spin at `D_s`, `vrho_s` and `u_s`, the spins meeting in the partials' change along both `ρ_s[b]` and `∇ρ_s[b]`, `uks_kernel`'s; many directions at once, or with the grid held (`hessian_products`) | `tests/uks_hessian.rs`, `lda,vwn`, `pbe,pbe` and B3LYP, on `tests/ks_hessian.rs`'s seeded molecules at random `D_s = C_s C_sᵀ` of unequal occupations, under both schemes: that test's differences, of `uks_gradient::gradient`; `⟨a, H b⟩ = ⟨b, H a⟩`, zero at a uniform translation; `ks_hessian::hessian_products`' three terms at equal spin densities; the same bits on one thread and among other directions |

## Dependencies

As `experimental/sad_factor` takes them, by path: `fb-basis`, `fb-core`,
`fb-io` and `fb-stamps`, which link nothing; `fb-host-scf`
(`../host_scf`), the density-fitted restricted and unrestricted SCF
`ks_scf` and `uks_scf` hand their hooks, which links nothing and never depends on this crate; `fb-integrals-host`, the one-electron derivatives
`ks_excitations::gradient` takes; and `rayon`, for
a grid's atoms and points on the caller's pool. Dev-dependencies: `serde_json` (with
`float_roundtrip`, so a golden's float reads back to the bit) for the
goldens' headers, and
for seeded random inputs `rand` (no default features)
with `rand_xorshift`'s seedable `XorShiftRng`, and `proptest`, the
workspace's property-test crate. Every crate the workspace's `Cargo.lock` holds is at that
version here: this package's own `Cargo.lock` is that lock, pruned by
cargo to this package's graph, with what `fb-host-scf`'s `faer` brings
that the workspace has no use for, so `--locked` holds and the versions
cannot drift from the tree's.

## Running

Host-only and outside the workspace: no CMake build, no card, and no gate
runs it. In this directory:

```sh
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
cargo fmt --check
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps
cargo run --release --bin grid_atoms     # the per-element table below
cargo run --release --bin grid_timings   # the timing tables below, about 40 minutes
cargo run --release --bin grid_ks_hessians # what the grid's response is worth in a Hessian
cargo run --release --bin grid_ks_hessians -- open # the same of the two radicals
cargo run --release --bin grid_ks_cubic_reference # rewrites the cubic's references, `tests/data/ks_cubic.json` and host_scf's
cargo run --release --bin grid_ks_timings # the Kohn-Sham SCF's, response's, Hessian's and two spins' timing tables
```

`grid_timings weights` runs the weights' and the model functional's
tables alone (about 30 minutes), `grid_timings ks` the real functional's
(32 minutes); a number first is the limit in seconds (the
timings' section), and `atoms=24` keeps to the molecules of up to 24 atoms. `grid_ks_timings scf`, `response` and `open` run its three parts
apart.

`grid_ks_cubic_reference` took 1142 s of wall time and 572 s of CPU at
milestone 130, on 4 threads of a 4-core cloud container it shared with other
builds: 216 SCFs and Hessians.

`tests/goldens.rs` loads every golden and checks its dimensions against its
own header. The goldens are regenerated by `tools/grid/reference.py`;
`tests/data/README.md` is their layout and how.

**The box, and the one run of milestone 119's numbers.** A claude.ai cloud
container (`cloud_default`), 4 vCPU Intel Xeon @ 2.30GHz, 15 GB, no card.
Nothing else ran on it while `cargo test --locked -- --nocapture`,
`grid_ks_hessians` and `grid_ks_timings` ran one after the other, all built
beforehand; the closed-shell Kohn-Sham sections' numbers are what they printed. The other
sections' timings are earlier runs' and name their own box.

**The box, and the one run of milestone 126's numbers**, every open-shell
number and the triplets': a claude.ai cloud container, 4 cores of an
Intel(R) Xeon(R) Processor @ 2.10GHz, 15 GB, no card. Nothing else ran on it while
`cargo test --locked -- --nocapture`, `grid_ks_hessians -- open` and
`grid_ks_timings open` ran one after the other, all built beforehand. The
suite, now with the two spins' tests, took 249 s; its largest files are
`tests/ks_scf_hessian.rs` (47 s), `tests/ks_excitations.rs` (34 s, with the
triplets) and `tests/uks_scf_hessian.rs` (24 s).

At milestone 119 the whole suite took 140 s in debug on 4 threads, this crate at
`opt-level = 1` (`Cargo.toml`). Its largest files, by `cargo test`'s own
line: 48 s `tests/ks_scf_hessian.rs`, whose gradients at displaced
geometries each take an SCF; 16 s `tests/ks_scf_gradient.rs`, its displaced
SCFs; 14 s `tests/ks_excitations.rs`, a build a pair; 14 s
`tests/ks_gradient.rs`, central differences that rebuild the grid and the
basis; 13 s `tests/ks_polarizability.rs`, SCFs in a field; and 10 s
`tests/ks_hessian.rs`.

**Milestone 130's numbers.** Each table names its command. They were rerun
together, in debug, on a claude.ai cloud container (4 vCPU, no card) that
other builds shared, so no time of that run is quoted; the errors do not
depend on it. The whole suite then took 451 s of wall time in one
`cargo test --locked`, in debug, on that container with nothing else running:
489 passed, and one is ignored, `lists_are_bounded_by_the_density` ("The
neighbour lists"). Its largest files, by `cargo test`'s own line: 65 s
`tests/ks_excited_density.rs`, SCFs in a field; 63 s
`tests/ks_scf_cubic.rs`; 43 s `tests/ks_scf_hessian.rs`; 35 s
`tests/ks_excitations.rs`; 34 s `tests/ks_excited_gradient.rs`; 31 s
`tests/ks_gradient.rs`; and 21 s `tests/uks_scf_hessian.rs`.

## A Kohn-Sham SCF

`tests/kohn_sham.rs` (#5788) runs a closed-shell Kohn-Sham SCF:
`fb_host_scf::rhf` with `ks::vxc` through its Fock hook. That SCF builds
`F = h + J − K/2 + V[D]`, and a pure functional has no exact exchange, so
the hook returns `V_xc[D] + K[D]/2` with the energy
`E_xc[D] + tr(D K[D])/4`, K over the same fit, and what is left is
`F = h + J + V_xc`. For `lda,vwn` and `pbe,pbe` on water and formaldehyde,
in the tree's cc-pVDZ fitted in cc-pVDZ-JKFIT on the level-3 SSF grid, the
result is held to PySCF's density-fitted RKS on the same grid: the energy
to 1e-8 hartree and D to 1e-6 of its largest element, `host_scf`'s bars.
It is the hook's contract alone, before the SCF had an exchange fraction;
`ks_scf`, the next section, is the module to use.

| molecule | functional | E, hartree | ΔE against PySCF | D, of its largest element | Fock builds |
|---|---|---:|---:|---:|---:|
| water | `lda,vwn` | −75.854716273921 | 2.0e-13 | 2.9e-11 | 13 |
| water | `pbe,pbe` | −76.333469526988 | 4.3e-13 | 2.2e-11 | 13 |
| formaldehyde | `lda,vwn` | −113.589588391071 | 4.7e-13 | 8.1e-11 | 13 |
| formaldehyde | `pbe,pbe` | −114.374422410234 | 5.0e-13 | 5.1e-11 | 13 |

The `ks` golden's densities (`tests/data/ks_<name>_dm.npy`) stay as they
are, a fixed input that nothing relies on being stationary. They are
PySCF's PBE over the **exact** J, so they are not this SCF's: PySCF's own
fitted densities are 7.9e-5 (water) and 2.4e-4 (formaldehyde) from them in
their largest element, which is the fit and not the grid.

## A self-consistent Kohn-Sham energy and gradient, against PySCF

`ks_scf::rks` and `ks_scf::gradient` (milestone 116): the closed-shell
density-fitted SCF with `ks::vxc` as its Fock hook and the functional's
fraction of exact exchange, in cc-pVDZ fitted in cc-pVDZ-JKFIT on the SSF
grid, against PySCF's `dft.RKS(mol).density_fit()` on the same grid
(`tests/data/README.md`, "`ks_scf`"). The differences are in hartree, D's
over its largest element (`tests/ks_scf.rs`; bars 1e-8 and 1e-6):

| molecule | functional | level | E (hartree) | ΔE | ΔE_xc | ΔN | ΔD | Fock builds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| water | `lda,vwn` | 1 | −75.854671910278 | 4.0e-13 | 2.5e-11 | 3.0e-14 | 2.7e-11 | 12 |
| water | `lda,vwn` | 3 | −75.854674908148 | 5.7e-14 | 2.6e-11 | 7.1e-15 | 2.4e-11 | 13 |
| water | `pbe,pbe` | 1 | −76.333425791396 | 8.5e-14 | 2.2e-11 | 1.4e-14 | 3.4e-11 | 13 |
| water | `pbe,pbe` | 3 | −76.333427919273 | 1.3e-13 | 3.4e-11 | 1.8e-14 | 3.2e-11 | 13 |
| water | B3LYP | 1 | −76.420361320308 | 3.0e-13 | 3.4e-11 | 1.6e-14 | 7.5e-11 | 12 |
| water | B3LYP | 3 | −76.420361595114 | 1.7e-13 | 8.8e-12 | 1.6e-14 | 1.1e-11 | 12 |
| formaldehyde | `lda,vwn` | 1 | −113.588928115641 | 8.2e-13 | 1.8e-10 | 4.6e-14 | 2.2e-10 | 13 |
| formaldehyde | `lda,vwn` | 3 | −113.588923389704 | 8.5e-14 | 1.2e-11 | 2.1e-14 | 6.2e-11 | 13 |
| formaldehyde | `pbe,pbe` | 1 | −114.373783494739 | 5.7e-14 | 7.3e-11 | 1.1e-14 | 1.2e-10 | 13 |
| formaldehyde | `pbe,pbe` | 3 | −114.373785030159 | 6.8e-13 | 9.5e-11 | 2.8e-14 | 8.5e-11 | 13 |
| formaldehyde | B3LYP | 1 | −114.507185192292 | 1.1e-13 | 9.5e-11 | 1.1e-14 | 8.4e-11 | 13 |
| formaldehyde | B3LYP | 3 | −114.507180110992 | 5.7e-14 | 9.5e-11 | 2.5e-14 | 8.2e-11 | 13 |
| H2S | `lda,vwn` | 1 | −397.991536560518 | 0 | 1.7e-11 | 2.1e-14 | 2.0e-10 | 12 |
| H2S | `lda,vwn` | 3 | −397.991550875138 | 4.5e-13 | 4.1e-10 | 4.3e-14 | 4.8e-10 | 11 |
| H2S | `pbe,pbe` | 1 | −399.210711485369 | 7.4e-13 | 3.9e-10 | 3.2e-14 | 6.8e-10 | 11 |
| H2S | `pbe,pbe` | 3 | −399.210730904255 | 5.7e-13 | 8.4e-10 | 2.1e-14 | 1.3e-9 | 10 |
| H2S | B3LYP | 1 | −399.409285140909 | 1.1e-13 | 1.9e-12 | 3.6e-14 | 2.8e-11 | 12 |
| H2S | B3LYP | 3 | −399.409299983729 | 1.7e-13 | 3.8e-11 | 2.8e-14 | 5.3e-10 | 10 |

The nuclear gradient at level 1, hartree/bohr, against PySCF's with
`grid_response` and `auxbasis_response`, and against the five-point
difference of the energy along three seeded directions, the grid rebuilt at
each displaced geometry (`tests/ks_scf_gradient.rs`; bars 1e-7, and 1e-9
for the sum over the atoms):

| molecule | functional | largest component | against PySCF | its xc part | against the difference | sum over atoms |
|---|---|---:|---:|---:|---:|---:|
| water | `lda,vwn` | 0.018591 | 4.2e-12 | 4.3e-12 | 2.2e-10 | 8.6e-15 |
| water | `pbe,pbe` | 0.019561 | 8.2e-12 | 8.6e-12 | 2.2e-10 | 4.3e-15 |
| water | B3LYP | 0.011917 | 1.7e-11 | 1.9e-11 | 7.8e-11 | 9.7e-15 |
| formaldehyde | `lda,vwn` | 0.018903 | 4.8e-12 | 1.2e-11 | 3.3e-10 | 9.9e-15 |
| formaldehyde | `pbe,pbe` | 0.017094 | 8.1e-12 | 1.2e-11 | 4.0e-10 | 6.9e-14 |
| formaldehyde | B3LYP | 0.010946 | 1.7e-11 | 6.5e-11 | 5.7e-10 | 3.7e-14 |
| H2S | `lda,vwn` | 0.017367 | 1.1e-11 | 8.9e-12 | 1.3e-9 | 1.0e-14 |
| H2S | `pbe,pbe` | 0.016233 | 7.5e-12 | 1.0e-11 | 1.9e-9 | 2.0e-14 |
| H2S | B3LYP | 0.011393 | 5.1e-12 | 3.8e-12 | 2.7e-9 | 2.2e-14 |

**CAM-B3LYP and wB97X** (`tests/ks_scf_rsh.rs`, the same bars; SCFs at 1e-10;
hartree and hartree/bohr) against PySCF's, its long-range K fitted in the
same cc-pVDZ-JKFIT. `polarizability` and `hessian` refuse both by name.

| molecule | functional | level | E (hartree) | ΔE | ΔE_xc | ΔD | gradient | its xc part | sum over atoms |
|---|---|---|---|---|---|---|---|---|---|
| water | CAM-B3LYP | 1 | −76.391795095945 | 7.1e-14 | 1.4e-11 | 5.7e-11 | 1.7e-10 | 1.5e-11 | 5.8e-15 |
| water | CAM-B3LYP | 3 | −76.391792952654 | 1.7e-13 | 1.3e-11 | 5.9e-11 | | | |
| water | wB97X | 1 | −76.400453204400 | 1.3e-13 | 3.8e-12 | 1.1e-10 | 9.4e-10 | 2.4e-11 | 9.1e-15 |
| water | wB97X | 3 | −76.400377049006 | 7.1e-14 | 3.7e-11 | 7.7e-11 | | | |
| formaldehyde | CAM-B3LYP | 1 | −114.456040304416 | 1.4e-12 | 2.6e-11 | 1.4e-10 | 5.3e-10 | 2.3e-11 | 1.4e-14 |
| formaldehyde | wB97X | 1 | −114.474507181346 | 7.4e-13 | 2.1e-11 | 8.4e-11 | 1.2e-9 | 2.2e-11 | 3.5e-14 |
| H2S | CAM-B3LYP | 1 | −399.396448852960 | 8.5e-13 | 7.1e-12 | 3.8e-11 | 7.5e-9 | 5.5e-12 | 2.5e-14 |
| H2S | wB97X | 1 | −399.386451845983 | 2.2e-12 | 1.1e-12 | 6.6e-11 | 3.7e-9 | 1.7e-11 | 1.3e-14 |

(`cargo test --locked --test ks_scf_rsh -- --nocapture`.)

**TPSS and r2SCAN** (`cargo test --locked --test ks_scf_mgga -- --nocapture`;
the same bars, SCFs at `rhf`'s default 1e-9), against PySCF's on the same grid
(`tests/data/README.md`, "`ks_breadth`"). What takes a second partial refuses
both by name. Hartree, D over its largest element:

| molecule | functional | level | E (hartree) | ΔE | ΔE_xc | ΔN | ΔD | Fock builds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| water | TPSS | 1 | −76.423083232238 | 3.6e-12 | 4.1e-10 | 1.1e-14 | 3.6e-10 | 10 |
| water | TPSS | 3 | −76.423105965904 | 3.4e-12 | 4.4e-10 | 2.7e-14 | 5.6e-10 | 10 |
| water | r2SCAN | 1 | −76.381343217999 | 1.3e-13 | 1.2e-11 | 2.0e-14 | 1.9e-11 | 12 |
| water | r2SCAN | 3 | −76.381370773006 | 9.9e-14 | 2.0e-11 | 1.4e-14 | 1.3e-11 | 13 |
| formaldehyde | TPSS | 1 | −114.524380440869 | 4.9e-12 | 1.7e-10 | 1.1e-14 | 8.1e-11 | 13 |
| formaldehyde | r2SCAN | 1 | −114.442327644144 | 2.8e-14 | 1.3e-10 | 4.3e-14 | 4.7e-10 | 13 |
| H2S | TPSS | 1 | −399.413103873116 | 4.4e-12 | 1.2e-10 | 3.9e-14 | 4.0e-10 | 11 |
| H2S | r2SCAN | 1 | −399.360029123967 | 1.9e-12 | 1.5e-11 | 2.1e-14 | 9.8e-11 | 12 |

Their gradients at level 1, hartree/bohr:

| molecule | functional | largest component | against PySCF | its xc part | sum over atoms |
|---|---|---:|---:|---:|---:|
| water | TPSS | 0.019235 | 1.0e-10 | 2.8e-10 | 5.1e-15 |
| water | r2SCAN | 0.011699 | 3.5e-12 | 1.6e-11 | 3.9e-14 |
| formaldehyde | TPSS | 0.014943 | 2.8e-11 | 4.4e-11 | 3.8e-14 |
| formaldehyde | r2SCAN | 0.012106 | 9.1e-11 | 3.5e-10 | 3.0e-14 |
| H2S | TPSS | 0.012672 | 6.0e-11 | 1.2e-10 | 1.2e-13 |
| H2S | r2SCAN | 0.010540 | 1.6e-11 | 9.1e-12 | 6.7e-14 |

**D3(BJ)**, two-body (`cargo test --locked --test dispersion -- --nocapture`),
against the `dftd3` package's, hartree (bar 1e-12):

| system | parameters | E (hartree) | ΔE |
|---|---|---:|---:|
| water | B3LYP | −0.000573874150 | 0 |
| water | PBE | −0.000359467906 | 5.4e-20 |
| formaldehyde | B3LYP | −0.001835137096 | 6.5e-19 |
| formaldehyde | PBE | −0.001093339951 | 2.2e-19 |
| H2S | B3LYP | −0.001401530856 | 4.3e-19 |
| H2S | PBE | −0.000801485291 | 0 |
| a seeded 12-atom H/C/N/O/S cluster | B3LYP | −0.027640057403 | 3.5e-18 |
| the cluster | PBE | −0.016111295738 | 0 |

The coordination numbers and the pairs' C6 are the package's to 4.4e-16
relative (bar 1e-10).

Its gradient, the coordination numbers' derivative in it, is the package's to
1.2e-17 hartree/bohr on the same eight cases (bar 1e-10) and its own energy's
five-point difference on the cluster to 4.3e-14 (bars, derived in the test, of
at most 1.2e-12); it sums to 3.8e-19 over the atoms (1e-13). In the SCF
(`ks_scf::Options::dispersion`), B3LYP-D3(BJ) on water at level 1 is PySCF's
B3LYP plus the package's D3 to 3.0e-13 hartree and 1.7e-11 hartree/bohr (1e-8
and 1e-7).

### An open shell's

`uks_scf::uks` and `uks_scf::gradient` (milestone 126): the unrestricted
density-fitted SCF with `uks::vxc` as its spin hook, on triplet methylene
and the NH2 radical, a doublet, against PySCF's `dft.UKS(mol).density_fit()`
on the same grid (`tests/data/README.md`, "`uks`"). `cargo test --locked
--test uks_scf -- --nocapture` prints the first table (bars 1e-8 hartree,
1e-6 for each spin's D over its largest element and for ⟨S²⟩), alpha before
beta where a cell has two:

| molecule | functional | level | E (hartree) | ΔE | ΔE_xc | ΔN | ΔD | ⟨S²⟩ | Δ⟨S²⟩ | Fock builds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| methylene | `lda,vwn` | 1 | −38.744989062720 | 0.0e0 | 1.8e-11 | 3.6e-15, 6.2e-15 | 1.4e-10, 8.0e-11 | 2.00462448 | 8.3e-12 | 12 |
| methylene | `lda,vwn` | 3 | −38.744980654751 | 1.4e-13 | 1.8e-11 | 1.1e-14, 4.9e-15 | 1.2e-10, 8.0e-11 | 2.00462429 | 8.3e-12 | 12 |
| methylene | `pbe,pbe` | 1 | −39.089261697690 | 6.4e-14 | 7.0e-11 | 8.9e-16, 8.0e-15 | 2.0e-10, 1.6e-10 | 2.00547872 | 6.3e-12 | 13 |
| methylene | `pbe,pbe` | 3 | −39.089260893440 | 5.7e-14 | 7.9e-11 | 1.8e-15, 6.2e-15 | 7.4e-10, 6.1e-10 | 2.00547797 | 1.7e-11 | 12 |
| methylene | B3LYP | 1 | −39.153176841066 | 5.0e-14 | 2.2e-10 | 4.9e-14, 8.4e-15 | 1.0e-9, 1.2e-9 | 2.00524724 | 8.2e-14 | 12 |
| methylene | B3LYP | 3 | −39.153171378247 | 1.4e-14 | 2.2e-10 | 8.9e-15, 8.9e-16 | 9.5e-10, 1.1e-9 | 2.00524746 | 5.3e-15 | 12 |
| NH2 | `lda,vwn` | 1 | −55.386555957076 | 4.3e-14 | 3.0e-10 | 1.7e-14, 8.9e-15 | 2.3e-9, 2.2e-9 | 0.75203149 | 4.7e-11 | 12 |
| NH2 | `lda,vwn` | 3 | −55.386571283234 | 1.6e-13 | 3.0e-10 | 7.1e-15, 1.4e-14 | 2.3e-9, 2.2e-9 | 0.75203152 | 4.7e-11 | 12 |
| NH2 | `pbe,pbe` | 1 | −55.800932709322 | 1.2e-13 | 9.5e-11 | 1.4e-14, 4.9e-15 | 1.0e-9, 3.9e-10 | 0.75236680 | 5.8e-12 | 13 |
| NH2 | `pbe,pbe` | 3 | −55.800950228611 | 1.4e-14 | 9.0e-11 | 1.1e-14, 4.4e-15 | 1.0e-9, 3.9e-10 | 0.75236666 | 5.8e-12 | 13 |
| NH2 | B3LYP | 1 | −55.876669088554 | 8.5e-14 | 6.2e-10 | 1.2e-14, 9.1e-14 | 3.0e-9, 6.9e-9 | 0.75264070 | 1.3e-10 | 13 |
| NH2 | B3LYP | 3 | −55.876681219079 | 2.1e-14 | 5.9e-10 | 1.8e-14, 6.2e-15 | 3.0e-9, 2.7e-9 | 0.75264084 | 1.3e-10 | 13 |

The gradient at level 1, as the closed shell's table above has it (`--test
uks_scf_gradient`, the same bars):

| molecule | functional | largest component | against PySCF | its xc part | against the difference | sum over atoms |
|---|---|---:|---:|---:|---:|---:|
| methylene | `lda,vwn` | 0.019337 | 1.2e-11 | 1.6e-11 | 1.2e-10 | 2.7e-15 |
| methylene | `pbe,pbe` | 0.016086 | 8.3e-12 | 1.0e-11 | 8.0e-11 | 1.3e-14 |
| methylene | B3LYP | 0.011482 | 2.4e-11 | 2.3e-11 | 4.6e-11 | 3.1e-15 |
| NH2 | `lda,vwn` | 0.033953 | 7.7e-12 | 6.0e-12 | 2.1e-10 | 4.5e-15 |
| NH2 | `pbe,pbe` | 0.033576 | 2.2e-11 | 2.5e-11 | 1.7e-10 | 4.6e-15 |
| NH2 | B3LYP | 0.023798 | 4.2e-12 | 4.5e-12 | 1.7e-10 | 3.6e-15 |

**Hydroxyl is no Kohn-Sham test molecule**, though `host_scf` runs its
Hartree-Fock on it. Its hole is in a degenerate π pair, so the occupied and
the empty beta π orbital differ only by how the hole is turned about the
bond: its UKS does not converge (PySCF's stalls near 1e-5 under `pbe,pbe`
and B3LYP, #6270), and the orbital Hessian has a zero eigenvalue, the turn
itself. Methylene's and NH2's open shells are not
degenerate, and at each of their goldens' SCFs the lowest eigenvalue of
`A + B` and of `A − B` is positive.

## The Kohn-Sham response, against PySCF

`ks_scf::polarizability` (#6063): the coupled-perturbed equations of the
level-1 SCF, `fb_host_scf::cphf` at the functional's fraction of exact
exchange with `ks_kernel` as its kernel, against PySCF's dense solve over
the same fitted integrals (`tests/data/README.md`, "`ks_response`"), a.u.;
its column along a seeded direction against the five-point difference of
the dipole in a field of 1e-3 a.u., each point its own SCF
(`tests/ks_polarizability.rs`; bars 1e-6, and the difference's own from its
step and the SCFs' residuals, 7.9e-7 to 2.3e-6); and the products of the
orbital Hessian the three axes took to a residual of 1e-8:

| molecule | functional | largest element | against PySCF | against the difference | products |
|---|---|---:|---:|---:|---|
| water | `lda,vwn` | 7.018014 | 3.7e-8 | 5.0e-9 | 11, 10, 10 |
| water | `pbe,pbe` | 7.110927 | 3.1e-8 | 1.7e-8 | 10, 10, 10 |
| water | B3LYP | 7.046841 | 7.1e-9 | 2.6e-9 | 11, 11, 11 |
| formaldehyde | `lda,vwn` | 15.037522 | 7.6e-9 | 1.3e-8 | 12, 12, 12 |
| formaldehyde | `pbe,pbe` | 14.879774 | 5.7e-9 | 2.0e-8 | 12, 12, 12 |
| formaldehyde | B3LYP | 14.341264 | 8.6e-9 | 1.7e-8 | 12, 12, 12 |
| H2S | `lda,vwn` | 17.974905 | 4.9e-8 | 3.6e-8 | 11, 11, 11 |
| H2S | `pbe,pbe` | 17.855812 | 2.6e-8 | 1.8e-8 | 11, 11, 11 |
| H2S | B3LYP | 17.846444 | 2.6e-8 | 2.2e-8 | 12, 11, 11 |

`ks_excitations` (#6064): every singlet TDA and TDDFT state of the same
SCFs, the ten lowest energies against PySCF's (hartree), and `Σ 2 d dᵀ/ω`
over all the TDDFT states against the same golden polarizability (a.u.),
which holds the matrices, the solve and the transition dipoles together
(`tests/ks_excitations.rs`; bars 1e-7 and 1e-6). A and B are symmetric to
3.2e-17 of A's largest element (bar 1e-12). The last column is
`matrices`, one Coulomb, kernel and exchange build a pair, in debug with
other cases running beside it; the two solves take 0.1 s at most:

| molecule | functional | pairs | lowest TDA | lowest TDDFT | TDA against PySCF | TDDFT | the states' sum | matrices, s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| water | `lda,vwn` | 95 | 0.273670 | 0.272474 | 1.3e-11 | 1.3e-11 | 1.6e-10 | 1.1 |
| water | `pbe,pbe` | 95 | 0.270922 | 0.269897 | 1.2e-11 | 1.2e-11 | 2.0e-10 | 0.7 |
| water | B3LYP | 95 | 0.280891 | 0.279847 | 2.1e-11 | 2.1e-11 | 3.0e-10 | 2.7 |
| formaldehyde | `lda,vwn` | 240 | 0.140030 | 0.138972 | 2.5e-11 | 2.7e-11 | 7.5e-10 | 8.4 |
| formaldehyde | `pbe,pbe` | 240 | 0.144476 | 0.143712 | 3.7e-11 | 3.9e-11 | 1.5e-10 | 8.7 |
| formaldehyde | B3LYP | 240 | 0.147957 | 0.147091 | 1.3e-10 | 1.3e-10 | 1.6e-9 | 11.6 |
| H2S | `lda,vwn` | 171 | 0.230600 | 0.230023 | 4.2e-12 | 4.2e-12 | 1.8e-10 | 3.7 |
| H2S | `pbe,pbe` | 171 | 0.229239 | 0.228769 | 9.4e-12 | 9.6e-12 | 3.6e-10 | 3.6 |
| H2S | B3LYP | 171 | 0.230575 | 0.230174 | 6.8e-12 | 6.9e-12 | 4.7e-11 | 9.1 |

**The triplets** of the same nine SCFs (#6291), beside the singlets: the
lowest energies (hartree), the ten lowest triplets against PySCF's, and the
time of `triplet_matrices`, in debug as above. `cargo test --locked --test
ks_excitations -- --nocapture` prints both; bar 1e-7:

| molecule | functional | lowest singlet, TDA | TDDFT | lowest triplet, TDA | TDDFT | triplet TDA against PySCF | TDDFT | matrices, s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| water | `lda,vwn` | 0.273670 | 0.272474 | 0.250478 | 0.249912 | 1.3e-11 | 1.3e-11 | 0.89 |
| water | `pbe,pbe` | 0.270922 | 0.269897 | 0.245858 | 0.244870 | 1.1e-11 | 1.1e-11 | 0.77 |
| water | B3LYP | 0.280891 | 0.279847 | 0.254585 | 0.253315 | 2.1e-11 | 2.0e-11 | 3.31 |
| formaldehyde | `lda,vwn` | 0.140030 | 0.138972 | 0.114982 | 0.114103 | 2.5e-11 | 2.5e-11 | 11.79 |
| formaldehyde | `pbe,pbe` | 0.144476 | 0.143712 | 0.116272 | 0.114294 | 3.4e-11 | 3.3e-11 | 11.90 |
| formaldehyde | B3LYP | 0.147957 | 0.147091 | 0.121015 | 0.118439 | 1.2e-10 | 1.2e-10 | 13.88 |
| H2S | `lda,vwn` | 0.230600 | 0.230023 | 0.212415 | 0.211967 | 4.1e-12 | 4.1e-12 | 5.20 |
| H2S | `pbe,pbe` | 0.229239 | 0.228769 | 0.207336 | 0.206151 | 7.6e-12 | 7.7e-12 | 5.22 |
| H2S | B3LYP | 0.230575 | 0.230174 | 0.209437 | 0.207990 | 6.4e-12 | 6.3e-12 | 13.06 |

The lowest triplet is 0.018 to 0.029 hartree below the lowest singlet. A
closed shell with a determinant of broken spin symmetry below it has no real
triplet energy: `triplet_tddft` returns an error that names the triplet
instability, held on H2 at 6 bohr.

### An open shell's

`uks_scf::polarizability` (#6290) on the radicals at level 1, checked as the
closed shell's (`cargo test --locked --test uks_polarizability --
--nocapture`; bar 1e-6, and the difference's own):

| molecule | functional | largest element | against PySCF | against the difference | products |
|---|---|---:|---:|---:|---|
| methylene | `lda,vwn` | 11.824690 | 7.7e-9 | 1.2e-8 | 12, 12, 12 |
| methylene | `pbe,pbe` | 11.789884 | 1.2e-8 | 4.0e-8 | 12, 12, 12 |
| methylene | B3LYP | 11.699131 | 2.1e-8 | 2.5e-8 | 12, 12, 12 |
| NH2 | `lda,vwn` | 9.379492 | 1.4e-8 | 1.0e-8 | 12, 12, 12 |
| NH2 | `pbe,pbe` | 9.424905 | 2.6e-8 | 6.0e-9 | 12, 13, 12 |
| NH2 | B3LYP | 9.335274 | 1.5e-8 | 2.8e-8 | 13, 13, 13 |

`uks_excitations` (#6292): every spin-conserving TDA and TDDFT state, the
two spins' pairs in one dense problem, so its size is their sum and its cost
one build a pair (`cargo test --locked --test uks_excitations --
--nocapture`; bars 1e-7 and 1e-6):

| molecule | functional | pairs, both spins | lowest TDA | lowest TDDFT | TDA against PySCF | TDDFT | the states' sum | matrices, s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| methylene | `lda,vwn` | 158 | 0.249631 | 0.248360 | 9.2e-12 | 1.0e-11 | 4.7e-10 | 2.79 |
| methylene | `pbe,pbe` | 158 | 0.254752 | 0.253581 | 2.4e-11 | 2.4e-11 | 5.1e-11 | 2.83 |
| methylene | B3LYP | 158 | 0.257036 | 0.255895 | 5.2e-11 | 5.2e-11 | 1.1e-9 | 3.99 |
| NH2 | `lda,vwn` | 175 | 0.080809 | 0.078197 | 2.3e-11 | 2.3e-11 | 9.1e-10 | 3.05 |
| NH2 | `pbe,pbe` | 175 | 0.096191 | 0.092965 | 8.8e-11 | 8.8e-11 | 1.6e-9 | 3.31 |
| NH2 | B3LYP | 175 | 0.091942 | 0.089251 | 1.1e-11 | 1.1e-11 | 1.4e-10 | 4.61 |

## The Kohn-Sham Hessian, against PySCF

`ks_scf::hessian` (#6065) at level 1, hartree/bohr², SCFs converged to 1e-10
and responses to 1e-8 (`tests/ks_scf_hessian.rs`): the largest error of its
product with three seeded unit directions against the five-point difference
of `ks_scf::gradient` along them (2e-3 bohr, each point its own SCF and
grid; bar 1e-6); the largest error of an element against the same
difference of PySCF's gradient (`tests/data/README.md`, "`ks_response`";
1e-6); the largest `H − Hᵀ` and sum of a row over the atoms (1e-7); and the
products of the orbital Hessian a coordinate took. With the points and
weights held (`GridResponse::Fixed`) it is PySCF's analytic Hessian (1e-5),
and what that leaves out is the last column, larger than the largest
element of H2S's whole Hessian:

| molecule | functional | largest element | against the difference | against PySCF | asymmetry | row sums | products | held grid, against PySCF | the grid's response |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| water | `lda,vwn` | 0.6871 | 5.5e-8 | 5.7e-8 | 1.9e-9 | 3.2e-9 | 9 | 1.8e-9 | 8.3e-2 |
| water | `pbe,pbe` | 0.6764 | 5.7e-8 | 6.0e-8 | 2.1e-9 | 1.6e-9 | 9 | 2.1e-9 | 4.4e-2 |
| water | B3LYP | 0.6779 | 4.7e-8 | 4.7e-8 | 2.5e-9 | 2.5e-9 | 9 to 10 | 2.8e-9 | 1.2e-1 |
| formaldehyde | `lda,vwn` | 0.6546 | 5.2e-8 | 1.1e-7 | 8.5e-9 | 1.1e-8 | 10 to 11 | 8.3e-9 | 8.3e-2 |
| formaldehyde | `pbe,pbe` | 0.6555 | 5.6e-8 | 1.2e-7 | 4.7e-9 | 6.6e-9 | 10 to 11 | 4.6e-9 | 4.5e-2 |
| formaldehyde | B3LYP | 0.6642 | 4.8e-8 | 9.4e-8 | 8.4e-9 | 1.1e-8 | 11 | 7.8e-9 | 1.2e-1 |
| H2S | `lda,vwn` | 0.3045 | 2.9e-9 | 1.5e-8 | 1.9e-9 | 2.5e-9 | 10 | 2.3e-9 | 1.4e0 |
| H2S | `pbe,pbe` | 0.3030 | 3.2e-9 | 1.6e-8 | 1.8e-9 | 3.5e-9 | 10 | 2.7e-9 | 3.9e0 |
| H2S | B3LYP | 0.3030 | 3.2e-9 | 1.4e-8 | 4.5e-9 | 5.3e-9 | 10 to 11 | 4.9e-9 | 3.7e0 |

### An open shell's

`uks_scf::hessian` (#6293) on the radicals, with the same checks and bars
(`cargo test --locked --test uks_scf_hessian -- --nocapture`). **The
reference is the five-point difference of PySCF's gradient, never PySCF's
analytic UKS Hessian**: that one has no semilocal grid response, and is
4.3e-3 to 4.6e-2 hartree/bohr² from the difference on these six
(`tests/data/uks.json`'s `grid_response_gap`). The held-grid column is this
Hessian under `GridResponse::Fixed` against that analytic one:

| molecule | functional | largest element | against the difference | against PySCF | asymmetry | row sums | products | held grid, against PySCF | the grid's response |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| methylene | `lda,vwn` | 0.6601 | 2.9e-8 | 5.7e-8 | 4.7e-9 | 7.7e-9 | 10 to 11 | 5.2e-9 | 4.4e-2 |
| methylene | `pbe,pbe` | 0.6531 | 3.7e-8 | 6.1e-8 | 1.5e-9 | 1.8e-9 | 11 | 1.6e-9 | 4.8e-3 |
| methylene | B3LYP | 0.6492 | 3.4e-8 | 4.9e-8 | 1.2e-9 | 2.2e-9 | 11 | 2.0e-9 | 2.1e-2 |
| NH2 | `lda,vwn` | 0.5489 | 5.9e-8 | 1.6e-7 | 1.2e-9 | 3.1e-9 | 11 | 1.2e-9 | 4.6e-2 |
| NH2 | `pbe,pbe` | 0.5420 | 5.9e-8 | 1.7e-7 | 2.1e-9 | 2.5e-9 | 11 to 12 | 2.2e-9 | 2.1e-2 |
| NH2 | B3LYP | 0.5405 | 4.9e-8 | 1.4e-7 | 1.7e-9 | 2.6e-9 | 12 to 13 | 1.6e-9 | 4.3e-3 |

## The Kohn-Sham cubic, against differences of the Hessian

`ks_scf::cubic` (#6567) at level 1, hartree/bohr³: the energy's third nuclear
derivatives contracted with two directions, `3N` values, at SCFs and
responses converged to 1e-10 (`cargo test --locked --test ks_scf_cubic --
--nocapture`). It is held to the five-point difference along the first
direction of `ks_scf::hessian`'s product with the second, each point its own
SCF and grid (`tests/data/README.md`, "`ks_cubic`"; bar 1e-7), on two seeded
pairs of unit directions; "its own" is how far that difference moves when its
step is doubled. The last two columns are the largest sum over the atoms, and
the largest change when the directions change places, taken on the first pair
(1e-9 both):

| molecule | functional | pair | largest component | against the difference | its own | sum over atoms | asymmetry |
|---|---|---:|---:|---:|---:|---:|---:|
| water | `lda,vwn` | 1 | 0.8326 | 6.3e-11 | 3.0e-10 | 5.1e-12 | 2.3e-15 |
| water | `lda,vwn` | 2 | 0.3534 | 1.9e-11 | 2.4e-11 | 6.2e-12 |  |
| water | `pbe,pbe` | 1 | 0.8266 | 5.2e-11 | 3.5e-10 | 6.1e-12 | 3.2e-15 |
| water | `pbe,pbe` | 2 | 0.3509 | 2.5e-11 | 2.0e-11 | 2.9e-12 |  |
| water | B3LYP | 1 | 0.8245 | 7.4e-11 | 3.2e-10 | 3.5e-12 | 2.2e-15 |
| water | B3LYP | 2 | 0.3499 | 4.9e-11 | 1.0e-10 | 1.4e-12 |  |
| formaldehyde | `lda,vwn` | 1 | 0.4072 | 3.0e-10 | 3.8e-10 | 1.2e-11 | 3.1e-15 |
| formaldehyde | `lda,vwn` | 2 | 0.2751 | 6.4e-10 | 7.5e-10 | 4.1e-12 |  |
| formaldehyde | `pbe,pbe` | 1 | 0.4046 | 2.6e-10 | 3.5e-10 | 1.3e-11 | 3.2e-15 |
| formaldehyde | `pbe,pbe` | 2 | 0.2737 | 7.6e-10 | 6.9e-10 | 9.1e-12 |  |
| formaldehyde | B3LYP | 1 | 0.4043 | 3.9e-10 | 5.3e-10 | 5.7e-11 | 4.0e-15 |
| formaldehyde | B3LYP | 2 | 0.2732 | 4.0e-10 | 1.5e-10 | 1.8e-11 |  |
| H2S | `lda,vwn` | 1 | 0.2722 | 3.7e-10 | 9.1e-11 | 2.2e-12 | 1.4e-15 |
| H2S | `lda,vwn` | 2 | 0.1289 | 1.3e-10 | 4.8e-11 | 2.7e-12 |  |
| H2S | `pbe,pbe` | 1 | 0.2709 | 9.3e-11 | 8.1e-11 | 1.0e-12 | 6.4e-16 |
| H2S | `pbe,pbe` | 2 | 0.1286 | 4.9e-11 | 3.8e-11 | 7.4e-13 |  |
| H2S | B3LYP | 1 | 0.2716 | 5.5e-11 | 1.2e-10 | 1.2e-12 | 1.3e-15 |
| H2S | B3LYP | 2 | 0.1289 | 4.0e-11 | 4.5e-11 | 5.3e-13 |  |

No error is more than about four times the difference's own, so the table
bounds the cubic's error and does not measure it. PySCF has no analytic cubic
to hold it to. Without the exchange-correlation term the same contraction is
`fb_host_scf::rhf_cubic`'s, in [its section](../host_scf/README.md#rhf_cubic).

## An excited state's gradient, against PySCF

`ks_excitations::relaxed_density` (#6568) and `ks_excitations::gradient`
(#6570), for the two lowest singlet states of each case by TDA and TDDFT, at
level 1.

The relaxed density's dipole, a.u., against the five-point difference of the
excitation energy in a uniform field along one seeded direction (water and
formaldehyde; bar 1e-7), and each of its components against PySCF's (1e-6);
the largest of the four states' errors (`cargo test --locked --test
ks_excited_density -- --nocapture`):

| molecule | functional | against the difference | against PySCF |
|---|---|---:|---:|
| water | `lda,vwn` | 7.0e-11 | 3.5e-10 |
| water | `pbe,pbe` | 3.7e-10 | 3.6e-10 |
| water | B3LYP | 9.4e-10 | 3.5e-11 |
| formaldehyde | `lda,vwn` | 5.6e-10 | 6.6e-10 |
| formaldehyde | `pbe,pbe` | 3.3e-10 | 4.1e-10 |
| formaldehyde | B3LYP | 3.1e-10 | 4.3e-10 |
| H2S | `lda,vwn` | not taken | 1.7e-9 |
| H2S | `pbe,pbe` | not taken | 1.2e-9 |
| H2S | B3LYP | not taken | 4.8e-10 |

The state's total gradient, `ks_scf::gradient`'s plus the excitation
energy's, hartree/bohr, projected on three seeded directions, against the
differences of PySCF's total excited-state energy along them (bar 1e-7;
`cargo test --locked --test ks_excited_gradient -- --nocapture`). A pair is
TDA's, then TDDFT's; the last two columns are the larger of the two, "its own"
the difference's own error (`tests/data/README.md`):

| molecule | functional | state | largest component | against the difference | its own | sum over atoms |
|---|---|---:|---:|---:|---:|---:|
| water | `lda,vwn` | 1 | 0.098720, 0.098912 | 2.5e-9, 2.4e-9 | 1.8e-9 | 1.5e-14 |
| water | `lda,vwn` | 2 | 0.109662, 0.109939 | 2.1e-9, 2.1e-9 | 2.3e-9 | 1.4e-14 |
| water | `pbe,pbe` | 1 | 0.094194, 0.094339 | 3.2e-9, 3.5e-9 | 2.6e-9 | 1.2e-14 |
| water | `pbe,pbe` | 2 | 0.103807, 0.104020 | 3.0e-9, 3.0e-9 | 2.9e-9 | 8.0e-15 |
| water | B3LYP | 1 | 0.088315, 0.089141 | 9.0e-9, 9.0e-9 | 2.4e-9 | 1.3e-14 |
| water | B3LYP | 2 | 0.099695, 0.099916 | 8.4e-9, 8.4e-9 | 3.1e-9 | 1.2e-14 |
| formaldehyde | `lda,vwn` | 1 | 0.092379, 0.092945 | 5.7e-9, 5.8e-9 | 1.5e-8 | 4.9e-14 |
| formaldehyde | `lda,vwn` | 2 | 0.051082, 0.053488 | 1.1e-8, 1.1e-8 | 8.9e-9 | 5.9e-14 |
| formaldehyde | `pbe,pbe` | 1 | 0.106393, 0.106790 | 3.7e-9, 3.7e-9 | 1.3e-8 | 2.5e-14 |
| formaldehyde | `pbe,pbe` | 2 | 0.048215, 0.050640 | 6.6e-9, 6.7e-9 | 4.9e-9 | 3.2e-14 |
| formaldehyde | B3LYP | 1 | 0.096260, 0.096645 | 2.0e-10, 1.9e-10 | 1.4e-8 | 4.1e-14 |
| formaldehyde | B3LYP | 2 | 0.046530, 0.048746 | 3.0e-9, 3.1e-9 | 6.3e-9 | 3.1e-14 |
| H2S | `lda,vwn` | 1 | 0.110211, 0.110498 | 4.8e-9, 4.9e-9 | 2.5e-8 | 8.4e-15 |
| H2S | `lda,vwn` | 2 | 0.074722, 0.075812 | 5.9e-9, 6.1e-9 | 2.3e-8 | 1.4e-14 |
| H2S | `pbe,pbe` | 1 | 0.109511, 0.109761 | 4.3e-9, 4.1e-9 | 1.4e-8 | 1.3e-14 |
| H2S | `pbe,pbe` | 2 | 0.074544, 0.075613 | 4.1e-9, 4.2e-9 | 1.4e-8 | 2.3e-14 |
| H2S | B3LYP | 1 | 0.105142, 0.105356 | 2.6e-9, 2.7e-9 | 1.3e-8 | 2.9e-14 |
| H2S | B3LYP | 2 | 0.070796, 0.071848 | 3.1e-9, 3.2e-9 | 1.0e-8 | 2.0e-14 |

**What a held grid costs it**: the largest component of what
`GridResponse::Fixed` (`ks_excitations::gradient_on`) leaves out of the lowest
TDA state's gradient on water, hartree/bohr, by the same command:

| functional | level | the state's gradient | the ground state's part | the excitation energy's part |
|---|---:|---:|---:|---:|
| `lda,vwn` | 1 | 7.7e-5 | 6.7e-5 | 5.0e-5 |
| `lda,vwn` | 3 | 9.8e-6 | 9.1e-6 | 3.3e-6 |
| `pbe,pbe` | 1 | 5.0e-5 | 5.0e-5 | 4.1e-5 |
| `pbe,pbe` | 3 | 1.0e-5 | 9.2e-6 | 3.6e-6 |
| B3LYP | 1 | 4.8e-5 | 6.6e-5 | 3.1e-5 |
| B3LYP | 3 | 8.1e-6 | 7.3e-6 | 3.0e-6 |

At level 3 it is 1.0e-5 or less, 5 to 8 times under level 1's. The ground
state's part is the larger: 1.2 to 2.1 times the excitation energy's at level
1, 2.4 to 2.8 times at level 3.

## What the grid's response is worth

The same Hessian with the points and weights held (`GridResponse::Fixed`,
PySCF's analytic one) and with the grid's whole response, at both levels,
from `cargo run --release --bin grid_ks_hessians` (87 s). hartree/bohr², the
gradient hartree/bohr; "held" is the held grid:

| molecule | functional | level | gradient | largest element | what a held grid leaves out | row sums | row sums, held |
|---|---|---:|---:|---:|---:|---:|---:|
| water | `lda,vwn` | 1 | 0.0186 | 0.6871 | 8.3e-2 | 3.4e-11 | 8.4e-2 |
| water | `lda,vwn` | 3 | 0.0186 | 0.6899 | 2.6e-4 | 2.7e-11 | 5.2e-5 |
| water | `pbe,pbe` | 1 | 0.0196 | 0.6764 | 4.4e-2 | 1.7e-11 | 4.4e-2 |
| water | `pbe,pbe` | 3 | 0.0195 | 0.6794 | 6.5e-4 | 3.0e-11 | 4.5e-4 |
| water | B3LYP | 1 | 0.0119 | 0.6779 | 1.2e-1 | 3.4e-11 | 1.2e-1 |
| water | B3LYP | 3 | 0.0119 | 0.6800 | 4.9e-4 | 2.3e-11 | 3.2e-4 |
| formaldehyde | `lda,vwn` | 1 | 0.0189 | 0.6546 | 8.3e-2 | 1.3e-11 | 8.4e-2 |
| formaldehyde | `lda,vwn` | 3 | 0.0189 | 0.6545 | 3.4e-4 | 8.9e-12 | 5.4e-5 |
| formaldehyde | `pbe,pbe` | 1 | 0.0171 | 0.6555 | 4.5e-2 | 2.5e-11 | 4.6e-2 |
| formaldehyde | `pbe,pbe` | 3 | 0.0171 | 0.6557 | 4.5e-4 | 6.1e-12 | 4.3e-4 |
| formaldehyde | B3LYP | 1 | 0.0109 | 0.6642 | 1.2e-1 | 3.1e-11 | 1.2e-1 |
| formaldehyde | B3LYP | 3 | 0.0110 | 0.6641 | 3.0e-4 | 1.3e-11 | 2.9e-4 |
| H2S | `lda,vwn` | 1 | 0.0174 | 0.3045 | 1.4e0 | 2.5e-10 | 1.4e0 |
| H2S | `lda,vwn` | 3 | 0.0174 | 0.3056 | 1.6e-2 | 6.0e-10 | 1.6e-2 |
| H2S | `pbe,pbe` | 1 | 0.0162 | 0.3030 | 3.9e0 | 7.1e-10 | 3.9e0 |
| H2S | `pbe,pbe` | 3 | 0.0163 | 0.3042 | 1.1e-1 | 7.8e-10 | 1.1e-1 |
| H2S | B3LYP | 1 | 0.0114 | 0.3030 | 3.7e0 | 6.8e-10 | 3.7e0 |
| H2S | B3LYP | 3 | 0.0114 | 0.3039 | 6.3e-2 | 1.5e-9 | 6.3e-2 |

At level 1 a held grid's error is as large as its row sums: most of it is a
Hessian that is not translation invariant, whose rows ought to sum to 0 over
the atoms. That part goes when the translations and the rotations are projected
out, so the harmonic frequencies (cm⁻¹, the most abundant isotopes' masses;
the geometries are not stationary points, the gradient above) move by much
less:

| molecule | functional | level | the grid's whole response | held grid, less it |
|---|---|---:|---|---|
| water | `lda,vwn` | 1 | 1503.5, 3916.5, 4043.8 | −3.0, +10.2, +8.7 |
| water | `lda,vwn` | 3 | 1504.3, 3926.8, 4053.2 | −0.3, +0.5, +0.5 |
| water | `pbe,pbe` | 1 | 1544.5, 3885.9, 4014.2 | −1.0, +10.6, +9.5 |
| water | `pbe,pbe` | 3 | 1545.6, 3896.4, 4023.9 | −0.3, +0.5, +0.5 |
| water | B3LYP | 1 | 1610.3, 3888.6, 4004.6 | −4.3, +7.6, +6.2 |
| water | B3LYP | 3 | 1610.8, 3896.7, 4012.1 | −0.2, +0.4, +0.4 |
| formaldehyde | `lda,vwn` | 1 | 1048.2, 1153.3, 1419.1, 1826.4, 3057.2, 3124.2 | −14.7, −12.8, −3.7, −27.9, −8.8, −10.1 |
| formaldehyde | `lda,vwn` | 3 | 1046.7, 1152.6, 1418.1, 1828.7, 3049.3, 3116.0 | −0.4, +0.1, +0.1, −0.4, −0.1, −0.1 |
| formaldehyde | `pbe,pbe` | 1 | 1065.5, 1175.4, 1448.4, 1834.5, 3043.3, 3102.9 | −1.4, −3.1, −2.3, −6.5, −8.6, −8.8 |
| formaldehyde | `pbe,pbe` | 3 | 1064.3, 1174.7, 1447.4, 1836.7, 3035.0, 3094.2 | −0.4, +0.1, +0.1, −0.2, −0.1, −0.2 |
| formaldehyde | B3LYP | 1 | 1139.6, 1228.4, 1500.2, 1834.7, 3042.1, 3111.0 | −7.5, −9.5, −5.6, −25.8, −7.1, −7.9 |
| formaldehyde | B3LYP | 3 | 1138.7, 1227.9, 1499.5, 1836.2, 3035.5, 3104.2 | −0.3, +0.1, +0.1, −0.2, −0.1, −0.1 |
| H2S | `lda,vwn` | 1 | 1085.1, 2834.8, 2859.8 | −15.1, −3.3, −4.5 |
| H2S | `lda,vwn` | 3 | 1086.4, 2837.3, 2861.9 | −0.4, −0.3, −0.3 |
| H2S | `pbe,pbe` | 1 | 1111.8, 2827.1, 2849.8 | −44.8, −12.8, −15.4 |
| H2S | `pbe,pbe` | 3 | 1113.0, 2830.2, 2852.5 | +1.2, +0.2, +0.2 |
| H2S | B3LYP | 1 | 1169.1, 2822.0, 2838.6 | −41.4, −13.0, −15.6 |
| H2S | B3LYP | 3 | 1170.2, 2824.3, 2840.5 | +0.6, +0.1, +0.1 |

At level 1 a held grid moves a frequency by up to 44.8 cm⁻¹ (H2S,
`pbe,pbe`) and at level 3 by up to 1.2 (the same). The grid itself, level 1
to 3 with its whole response, moves one by up to 10.5:

| molecule | functional | change |
|---|---|---:|
| water | `lda,vwn` | 10.3 |
| water | `pbe,pbe` | 10.5 |
| water | B3LYP | 8.1 |
| formaldehyde | `lda,vwn` | 8.2 |
| formaldehyde | `pbe,pbe` | 8.6 |
| formaldehyde | B3LYP | 6.8 |
| H2S | `lda,vwn` | 2.6 |
| H2S | `pbe,pbe` | 3.1 |
| H2S | B3LYP | 2.3 |

So at level 3 a held grid is good to about 1 cm⁻¹ on these three; at level 1
its error is of the size of the level's own on water and larger on the other
two but for `pbe,pbe` on formaldehyde.

### On the radicals

The same tables of triplet methylene and NH2, by `cargo run --release --bin
grid_ks_hessians -- open` (41 s):

| molecule | functional | level | gradient | largest element | what a held grid leaves out | row sums | row sums, held |
|---|---|---:|---:|---:|---:|---:|---:|
| methylene | `lda,vwn` | 1 | 0.0193 | 0.6601 | 4.4e-2 | 1.2e-11 | 4.2e-2 |
| methylene | `lda,vwn` | 3 | 0.0193 | 0.6582 | 1.3e-4 | 9.4e-12 | 1.3e-5 |
| methylene | `pbe,pbe` | 1 | 0.0161 | 0.6531 | 4.8e-3 | 5.7e-12 | 5.4e-3 |
| methylene | `pbe,pbe` | 3 | 0.0160 | 0.6512 | 1.3e-4 | 1.1e-11 | 2.8e-5 |
| methylene | B3LYP | 1 | 0.0115 | 0.6492 | 2.1e-2 | 8.9e-12 | 1.9e-2 |
| methylene | B3LYP | 3 | 0.0114 | 0.6477 | 9.3e-5 | 1.2e-11 | 1.3e-5 |
| NH2 | `lda,vwn` | 1 | 0.0340 | 0.5489 | 4.6e-2 | 1.4e-11 | 4.5e-2 |
| NH2 | `lda,vwn` | 3 | 0.0338 | 0.5495 | 1.6e-4 | 9.9e-12 | 2.1e-5 |
| NH2 | `pbe,pbe` | 1 | 0.0336 | 0.5420 | 2.1e-2 | 1.4e-11 | 2.0e-2 |
| NH2 | `pbe,pbe` | 3 | 0.0334 | 0.5424 | 2.3e-4 | 1.9e-11 | 1.5e-4 |
| NH2 | B3LYP | 1 | 0.0238 | 0.5405 | 4.3e-3 | 1.1e-11 | 3.8e-3 |
| NH2 | B3LYP | 3 | 0.0237 | 0.5409 | 1.9e-4 | 2.4e-11 | 1.1e-4 |

| molecule | functional | level | the grid's whole response | held grid, less it |
|---|---|---:|---|---|
| methylene | `lda,vwn` | 1 | 873.3, 3295.0, 3552.2 | −9.2, −5.8, −7.2 |
| methylene | `lda,vwn` | 3 | 870.8, 3290.0, 3547.2 | −0.3, −0.5, −0.4 |
| methylene | `pbe,pbe` | 1 | 925.9, 3277.9, 3532.4 | −1.6, −5.5, −5.5 |
| methylene | `pbe,pbe` | 3 | 923.5, 3272.9, 3527.2 | −0.4, −0.4, −0.4 |
| methylene | B3LYP | 1 | 996.6, 3266.5, 3519.0 | −4.6, −4.5, −5.2 |
| methylene | B3LYP | 3 | 994.7, 3262.5, 3514.9 | −0.3, −0.3, −0.3 |
| NH2 | `lda,vwn` | 1 | 1387.0, 3587.2, 3704.7 | +3.0, −2.2, −3.6 |
| NH2 | `lda,vwn` | 3 | 1392.2, 3586.1, 3702.1 | +0.1, −0.5, −0.1 |
| NH2 | `pbe,pbe` | 1 | 1431.2, 3570.1, 3682.6 | +5.7, −1.8, −2.9 |
| NH2 | `pbe,pbe` | 3 | 1435.7, 3568.7, 3679.6 | +0.1, −0.5, −0.1 |
| NH2 | B3LYP | 1 | 1497.7, 3564.6, 3665.2 | +4.2, −1.5, −2.5 |
| NH2 | B3LYP | 3 | 1501.6, 3563.7, 3662.9 | +0.1, −0.5, −0.1 |

| molecule | functional | level 1 to 3, whole response |
|---|---|---:|
| methylene | `lda,vwn` | 5.1 |
| methylene | `pbe,pbe` | 5.2 |
| methylene | B3LYP | 4.1 |
| NH2 | `lda,vwn` | 5.1 |
| NH2 | `pbe,pbe` | 4.5 |
| NH2 | B3LYP | 3.9 |

A held grid is no better founded here than on the closed shells: its rows do
not sum to zero, and at level 1 it leaves out 4.3e-3 to 4.6e-2
hartree/bohr². Projected, it moves a frequency by up to 9.2 cm⁻¹ at level 1
(methylene, `lda,vwn`), more than the level itself does in every case but
NH2's `lda,vwn`, and by up to 0.5 at level 3.

## One atom: the density integrates to Z

`Σ_g w_g ρ_Z(|s_g|)` over each element's atomic grid (`fb_grid::atomic`,
NWChem-pruned) with its SAD density in the tree's cc-pVDZ
(`fb_grid::density`), whose exact integral is `trace(D S) = Z`, against
PySCF's on the same density and grid (`tests/data/errors.json`).
`tests/atom_count.rs` holds every element at every level to
`|N − Z| <= max(2 |PySCF's|, 1e-10 Z)`; the table is
`cargo run --release --bin grid_atoms` with PySCF's column joined from
`errors.json`. Every pair agrees to 1% or within 1e-12 Z: the same
discretisation error where it is the rule's, rounding where it is not.
K is not in the tree's cc-pVDZ, so it has no numbers.

| Z | | level 1 (points) | N − Z | PySCF | level 3 (points) | N − Z | PySCF | level 5 (points) | N − Z | PySCF |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | H | 2472 | +8.88e-10 | +8.88e-10 | 9808 | -2.54e-13 | -2.49e-13 | 23540 | +5.97e-14 | +1.87e-14 |
| 2 | He | 2292 | +2.23e-09 | +2.24e-09 | 7936 | -3.84e-14 | -1.60e-14 | 18272 | +5.51e-14 | -2.44e-15 |
| 3 | Li | 5084 | -9.80e-09 | -9.80e-09 | 13722 | -2.49e-13 | -1.18e-13 | 41574 | -2.40e-13 | +2.22e-15 |
| 4 | Be | 5084 | +4.55e-08 | +4.55e-08 | 13722 | -1.26e-13 | -2.15e-13 | 42114 | -2.94e-13 | +1.78e-15 |
| 5 | B | 5180 | +7.13e-08 | +7.13e-08 | 14046 | -2.55e-12 | -2.44e-12 | 43158 | -2.68e-13 | +0.00e+00 |
| 6 | C | 5180 | +4.16e-08 | +4.16e-08 | 14118 | -4.35e-12 | -4.33e-12 | 42978 | +3.93e-13 | -1.42e-14 |
| 7 | N | 5120 | +9.33e-08 | +9.33e-08 | 13902 | -3.38e-14 | +2.93e-14 | 42114 | -2.09e-13 | -1.78e-15 |
| 8 | O | 5180 | -1.90e-07 | -1.90e-07 | 14082 | +2.25e-12 | +2.03e-12 | 42978 | +1.63e-13 | -1.07e-14 |
| 9 | F | 5300 | -3.95e-07 | -3.95e-07 | 14262 | +1.85e-12 | +1.83e-12 | 43878 | -6.93e-14 | -1.42e-14 |
| 10 | Ne | 4532 | +4.05e-07 | +4.05e-07 | 11814 | -3.59e-11 | -3.56e-11 | 34698 | -6.57e-14 | -1.78e-15 |
| 11 | Na | 6112 | +3.62e-07 | +3.62e-07 | 18100 | -3.63e-10 | -3.64e-10 | 40600 | +8.94e-13 | +8.37e-13 |
| 12 | Mg | 6232 | +2.49e-07 | +2.49e-07 | 18580 | -1.15e-11 | -1.14e-11 | 41644 | +4.57e-13 | +4.71e-13 |
| 13 | Al | 6352 | -5.55e-07 | -5.55e-07 | 19180 | +5.12e-10 | +5.13e-10 | 43048 | -1.17e-12 | +6.61e-13 |
| 14 | Si | 6412 | -4.60e-07 | -4.60e-07 | 19180 | +3.60e-11 | +3.51e-11 | 43552 | +2.31e-12 | +1.97e-12 |
| 15 | P | 6412 | -4.09e-07 | -4.09e-07 | 19180 | -7.09e-11 | -7.17e-11 | 43588 | +1.61e-12 | +2.10e-12 |
| 16 | S | 6316 | -4.37e-07 | -4.37e-07 | 18880 | +2.52e-10 | +2.52e-10 | 43048 | +2.14e-12 | +1.07e-12 |
| 17 | Cl | 6316 | -8.47e-08 | -8.47e-08 | 18880 | -1.20e-09 | -1.20e-09 | 43048 | +1.41e-12 | +2.49e-12 |
| 18 | Ar | 5788 | +3.04e-07 | +3.04e-07 | 16888 | -1.57e-09 | -1.57e-09 | 37432 | -3.44e-12 | -3.72e-12 |
| 19 | K | not in the tree's cc-pVDZ | | | | | | | | |
| 20 | Ca | 7332 | -2.83e-07 | -2.83e-07 | 20424 | +1.64e-09 | +1.64e-09 | 44736 | +1.56e-11 | +1.57e-11 |
| 21 | Sc | 7440 | -3.43e-08 | -3.43e-08 | 20640 | -3.02e-09 | -3.02e-09 | 44736 | -1.89e-11 | -1.91e-11 |
| 22 | Ti | 7452 | -4.75e-08 | -4.75e-08 | 20904 | -2.87e-09 | -2.87e-09 | 45276 | -2.98e-11 | -3.02e-11 |
| 23 | V | 7560 | -1.68e-08 | -1.68e-08 | 20904 | -2.65e-09 | -2.65e-09 | 45780 | -1.27e-11 | -1.15e-11 |
| 24 | Cr | 7452 | +1.32e-07 | +1.32e-07 | 20904 | -1.15e-09 | -1.15e-09 | 45276 | -7.43e-12 | -7.18e-12 |
| 25 | Mn | 7452 | +1.19e-07 | +1.19e-07 | 20904 | +1.38e-09 | +1.39e-09 | 45276 | +3.62e-11 | +3.59e-11 |
| 26 | Fe | 7452 | +2.21e-07 | +2.21e-07 | 20904 | +3.09e-09 | +3.09e-09 | 45276 | +6.46e-11 | +6.52e-11 |
| 27 | Co | 7560 | +3.24e-07 | +3.24e-07 | 20904 | +3.17e-09 | +3.17e-09 | 45780 | +8.83e-11 | +8.87e-11 |
| 28 | Ni | 7440 | +1.95e-07 | +1.95e-07 | 20640 | +2.81e-09 | +2.81e-09 | 44736 | +5.78e-11 | +5.86e-11 |
| 29 | Cu | 7440 | +2.89e-07 | +2.89e-07 | 20640 | +3.30e-09 | +3.30e-09 | 44736 | +8.07e-11 | +8.18e-11 |
| 30 | Zn | 7440 | +3.75e-07 | +3.75e-07 | 20640 | +2.44e-09 | +2.44e-09 | 44736 | +9.53e-11 | +9.54e-11 |
| 31 | Ga | 7416 | +1.88e-08 | +1.88e-08 | 20904 | -4.15e-09 | -4.15e-09 | 45276 | +4.41e-11 | +4.30e-11 |
| 32 | Ge | 7416 | +2.62e-07 | +2.62e-07 | 20640 | -1.05e-09 | -1.05e-09 | 44736 | -2.31e-11 | -2.31e-11 |
| 33 | As | 7332 | +2.36e-07 | +2.36e-07 | 20424 | +2.39e-09 | +2.39e-09 | 44736 | -3.00e-11 | -2.71e-11 |
| 34 | Se | 7332 | +3.02e-07 | +3.02e-07 | 20424 | +1.02e-09 | +1.01e-09 | 44736 | -3.52e-11 | -3.51e-11 |
| 35 | Br | 7332 | +2.62e-07 | +2.62e-07 | 20424 | -8.21e-10 | -8.20e-10 | 44736 | -2.39e-11 | -2.43e-11 |
| 36 | Kr | 6804 | +1.51e-07 | +1.51e-07 | 18312 | -2.54e-09 | -2.54e-09 | 39264 | +3.08e-12 | +3.41e-12 |

## A molecule: the density integrates to N

The superposed SAD density in cc-pVDZ on the whole molecular grid
(`fb_grid::molecule`), water and formaldehyde (`tests/data/README.md`'s
geometries), against the electron count N, under each partition.
`tests/molecule.rs` holds each to `max(2 |PySCF's|, 1e-10 N)`, PySCF's
error from `errors.json` (original Becke) and `ssf.json` (SSF); the tree's
error is PySCF's to the five digits printed at every level, so one column
is both. The two schemes share the stamps, so the point counts are the
same.

| molecule | level 1 (points) | SSF N − N₀ | original N − N₀ | level 3 (points) | SSF N − N₀ | original N − N₀ | level 5 (points) | SSF N − N₀ | original N − N₀ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| water | 10124 | −1.3623e-4 | −5.7456e-5 | 33698 | −5.7602e-7 | +2.0672e-7 | 90058 | +4.0370e-8 | −1.0455e-8 |
| formaldehyde | 15304 | −4.4814e-5 | −4.5060e-5 | 47816 | +1.6600e-6 | +2.8791e-7 | 133036 | −9.6409e-8 | +2.2313e-9 |

The molecular error at level 1 is a few hundred times its atoms' (the
table above), so it is the partition's: the weights' cell boundaries are
where the integrand stops being smooth on each atom's rule. SSF's sharper
boundaries, flat outside `|ν| < a` and switching inside it, make the error
larger in every cell but formaldehyde's at level 1, by 2.4 to 43 times,
by PySCF's own numbers as by the tree's.

## A real functional: E_xc against PySCF

`fb_grid::ks::vxc` at the golden's D (`tests/data/README.md`, "`ks`") in
the tree's cc-pVDZ, on water's and formaldehyde's SSF grids, against
PySCF's `nr_rks` with libxc (`tests/ks.rs`, whose bar is 1e-10; `cargo
test --release --test ks -- --nocapture` prints every number here). E_xc
is PySCF's to rounding at both levels, and so are N and every element of
V_xc:

| molecule | functional | level | points | \|E_xc − PySCF's\| | \|N − PySCF's\| | worst \|V_xc − PySCF's\| |
|---|---|---:|---:|---:|---:|---:|
| water | `lda,vwn` | 1 | 10124 | 3.6e-15 | 3.6e-15 | 2.2e-15 |
| water | `lda,vwn` | 3 | 33698 | 3.6e-15 | 8.9e-15 | 8.9e-16 |
| formaldehyde | `lda,vwn` | 1 | 15304 | 0.0e0 | 3.6e-15 | 8.9e-16 |
| formaldehyde | `lda,vwn` | 3 | 47816 | 3.6e-15 | 3.6e-15 | 1.6e-15 |
| water | `pbe,pbe` | 1 | 10124 | 7.1e-15 | 3.6e-15 | 1.3e-15 |
| water | `pbe,pbe` | 3 | 33698 | 1.8e-14 | 8.9e-15 | 8.9e-16 |
| formaldehyde | `pbe,pbe` | 1 | 15304 | 8.9e-15 | 3.6e-15 | 1.8e-15 |
| formaldehyde | `pbe,pbe` | 3 | 47816 | 3.6e-15 | 3.6e-15 | 1.8e-15 |

The energies themselves are the golden header's (`ks.json`'s `exc`):
water's `lda,vwn` E_xc is −8.800109148005408 E_h at level 1 and
−8.80016743890749 at level 3, its `pbe,pbe` −9.279571090477454 and
−9.279622541605544; formaldehyde's −13.78905362979321 and
−13.789053958834074, and −14.575007990887421 and −14.57501580084314. So
level 1 is off level 3 by 5.8e-5 and 5.2e-5 E_h on water and by 3.3e-7
and 7.8e-6 on formaldehyde: the fixed grid's own error in the energy,
of the size of its error in N (the section above), where the tree and
PySCF agree to 1e-14.

## The grid response: how far a fixed grid is

The model functional of `fb_grid::response` (its module doc: one s
Gaussian per atom, `F = Σ_i w_i ρ_i^{4/3}`) at level 1 on the seeded random
molecules of `tests/response.rs`, under SSF. Its gradient is the explicit
term (the gradient of a fixed grid) plus two grid-response terms, the
points riding on their atoms and the weights' derivatives; each response
term is O(0.1) and they cancel to within the explicit term's distance from
the five-point central difference of F (FD), the grid rebuilt at every
displaced geometry. `cargo test --release --test response -- --nocapture`
prints every number here.

| seed | atoms | explicit only − FD | max \|FD\| | full − FD |
|---|---|---:|---:|---:|
| 52900 | HOH | 1.03e-4 | 5.95e-2 | 6.4e-13 |
| 52901 | CCO | 1.57e-5 | 2.85e-2 | 3.9e-13 |
| 52902 | COHO | 5.75e-5 | 5.81e-2 | 5.7e-13 |
| 52903 | CCHO | 2.99e-5 | 6.01e-2 | 1.0e-12 |

A gradient that ignores the grid is off by up to 1.7e-3 of its largest
component at level 1 under SSF (6.4e-4 under the original scheme, whose
smoother cells move less); with the response it is the difference's own
error, under bars of 3.1e-12 to 4.8e-12. The Hessian-vector product `H b`
matches a central difference of the full gradient along b to at most
4.6e-13 (against `max |H b|` of 1.3e-2 to 2.3e-2), `⟨a, H b⟩ = ⟨b, H a⟩`
to 2.5e-16 relative, and the cubic `C(a, b)` matches a central difference
of `H b` along a to at most 1.8e-13 (against `max |C|` of 3.3e-3 to
2.4e-2). Under SSF the Hessian's and the cubic's differences integrate on
the points clear of the switch (93% to 97% of them), so that no pair of a
kept point crosses `|ν| = a`, where the weight is only C³; each bar, its
step and that rule are derived in the test.

### A real functional's

`fb_grid::ks_gradient` on the same seeded molecules in cc-pVDZ, at the
seeded `D = C Cᵀ` of `tests/ks_gradient.rs`, level 1, under SSF and under
the original scheme: the explicit term alone (a fixed grid's gradient,
the AOs moving with their atoms) and the full gradient against the
five-point central difference of E_xc, the grid and the AOs rebuilt at
every displaced geometry. `cargo test --release --test ks_gradient --
--nocapture` prints every number here. `pbe,pbe` runs on three of the
four molecules (the test's `PBE_SYSTEMS`: the fourth puts the debug run
past 3 minutes).

| seed | atoms | AOs | functional | SSF: explicit only − FD | max \|FD\| | full − FD | original: explicit only − FD | max \|FD\| | full − FD |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| 52900 | HOH | 24 | `lda,vwn` | 2.94e-4 | 4.788e-2 | 1.4e-11 | 2.05e-4 | 4.792e-2 | 8.3e-13 |
| 52901 | CCO | 42 | `lda,vwn` | 2.16e-4 | 2.116e-1 | 3.5e-12 | 3.21e-4 | 2.112e-1 | 1.8e-12 |
| 52902 | COHO | 47 | `lda,vwn` | 2.15e-4 | 2.003e-1 | 1.1e-11 | 2.03e-4 | 2.003e-1 | 1.9e-12 |
| 52903 | CCHO | 47 | `lda,vwn` | 3.08e-4 | 2.624e-1 | 6.9e-12 | 1.58e-4 | 2.624e-1 | 2.4e-12 |
| 52900 | HOH | 24 | `pbe,pbe` | 2.86e-4 | 4.655e-2 | 1.6e-11 | 4.01e-4 | 4.666e-2 | 2.7e-12 |
| 52901 | CCO | 42 | `pbe,pbe` | 1.56e-3 | 2.073e-1 | 1.5e-12 | 1.57e-3 | 2.069e-1 | 1.4e-12 |
| 52902 | COHO | 47 | `pbe,pbe` | 1.13e-3 | 1.881e-1 | 1.2e-11 | 1.10e-3 | 1.881e-1 | 1.5e-12 |

A real functional's gradient that ignores the grid is off by about as
much as the model's, 1.6e-4 to 3.2e-4 E_h/bohr for `lda,vwn` and up to
1.6e-3 for `pbe,pbe`, whose σ terms move with the points too: up to
6.1e-3 of the largest component for `lda,vwn` (water, SSF) and 8.6e-3
for `pbe,pbe` (water, the original scheme). With the response it is the
difference's own error, 8.3e-13 to 1.6e-11, under least bars of 1.3e-10
to 4.0e-10 derived in the test; against PySCF's `grid_response=True`
gradient on water and formaldehyde (`tests/ks_gradient.rs`'s golden
check) the total is off at most 4.3e-15.

## The neighbour lists (decided: dense at these sizes)

Under SSF a point's weight and its derivatives depend, near the geometry,
only on the live nuclei (cell product not 0) and their partners in a
switch (`|ν_AB| < a`): the point's list (`fb_grid::neighbours`'s module
doc). The milestone took the list to be the nuclei near the point, and on
the molecules timed here it is not: `n_max` is every nucleus at every
size.

The partition stays PySCF's exact, unscreened `stratmann` (#5491, decided
by the user: accept the dense lists). #5491 measured a screen, a live
nucleus dropped when its `P_A / Σ P` is below τ, on `grid_timings`'
lattice at level 1:

| τ | 12 atoms: mean / n_max | 24 atoms: mean / n_max | 36 atoms: mean / n_max |
|---|---|---|---|
| 1e-10 | 6.76 / 12 | 12.20 / 24 | 17.51 / 36 |
| 1e-12 | 6.80 / 12 | 12.37 / 24 | 17.88 / 36 |
| 1e-14 | 6.82 / 12 | 12.45 / 24 | 18.08 / 36 |
| 0 (PySCF exact) | 6.84 / 12 | 12.56 / 24 | 18.35 / 36 |

No τ up to 1e-10 bounds them, because the reach comes from kept nuclei
with real weight, not from tiny products. With Treutler's adjustment
(`|a_AB|` up to 0.5) a pair stays in the switch out to `|μ| ≈ 0.82`, so a
kept nucleus at `d_A` from the point reaches every B out to
`R_AB ≈ 11 d_A`, about 30 bohr at `d_A = 2.8`: a point 2.8 bohr from its
parent on the 36-atom lattice keeps four nuclei, all within 2.8 bohr
(the smallest `P/ΣP` 6.2e-7), and lists all 36. Even τ ≈ 1e-6 would
leave such lists whole. `tests/neighbours.rs`'s
`lists_are_bounded_by_the_density` stays ignored, its reason citing the
table below.

The screen is an option, off by default: `MolecularGrid::screened` and
`Neighbours::screened` at a τ, everything else exact. Its error against
τ = 0 on the level-1 lattices, `lda,vwn` in cc-pVDZ at a seeded random D
(`cargo run --release --bin grid_timings screen`, one run; `Δw` is the
change of a point's partition weight, in [0, 1]):

| atoms | τ | mean list | n_max | max abs Δw | ΔN | ΔN / N | ΔE_xc (Eh) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | 0 | 12.56 | 24 | 0 | 0 | 0 | 0 |
| 24 | 1e-6 | 11.27 | 24 | 2.1e-6 | -2.8e-7 | -3.9e-9 | 1.1e-7 |
| 24 | 1e-5 | 10.79 | 24 | 2.0e-5 | 4.7e-6 | 6.7e-8 | -1.7e-6 |
| 24 | 1e-4 | 10.08 | 24 | 2.2e-4 | 7.5e-6 | 1.1e-7 | -7.3e-7 |
| 24 | 1e-3 | 9.14 | 24 | 2.5e-3 | 3.4e-5 | 4.8e-7 | -3.4e-5 |
| 48 | 0 | 23.40 | 48 | 0 | 0 | 0 | 0 |
| 48 | 1e-6 | 19.35 | 48 | 2.0e-6 | 5.0e-7 | 3.5e-9 | -3.0e-7 |
| 48 | 1e-5 | 18.08 | 48 | 2.9e-5 | 1.3e-5 | 8.8e-8 | -5.1e-6 |
| 48 | 1e-4 | 16.42 | 48 | 2.5e-4 | -3.7e-5 | -2.6e-7 | 1.0e-5 |
| 48 | 1e-3 | 14.31 | 48 | 3.3e-3 | 9.5e-5 | 6.7e-7 | -1.1e-4 |
| 96 | 0 | 41.11 | 96 | 0 | 0 | 0 | 0 |
| 96 | 1e-6 | 30.05 | 96 | 2.5e-6 | 6.9e-7 | 2.5e-9 | -4.0e-7 |
| 96 | 1e-5 | 27.37 | 96 | 2.8e-5 | -5.5e-6 | -2.0e-8 | 2.8e-6 |
| 96 | 1e-4 | 24.14 | 96 | 2.4e-4 | -1.2e-4 | -4.5e-7 | 5.7e-5 |
| 96 | 1e-3 | 20.33 | 96 | 2.8e-3 | 1.1e-3 | 3.9e-6 | -5.2e-4 |
| 144 | 0 | 55.87 | 144 | 0 | 0 | 0 | 0 |
| 144 | 1e-6 | 37.54 | 143 | 2.9e-6 | -2.2e-6 | -5.2e-9 | 8.2e-7 |
| 144 | 1e-5 | 33.77 | 143 | 2.5e-5 | 5.1e-6 | 1.2e-8 | -5.8e-7 |
| 144 | 1e-4 | 29.37 | 142 | 2.9e-4 | -2.3e-5 | -5.5e-8 | 3.4e-6 |
| 144 | 1e-3 | 24.34 | 140 | 3.1e-3 | -7.4e-5 | -1.8e-7 | -1.5e-4 |

Even τ = 1e-3 leaves some list whole up to 96 atoms and 140 of 144 there,
so no τ in this range bounds `n_max`; it shortens the mean, which grows
2.39 times from 48 to 144 atoms at τ = 0, 1.94 at 1e-6 and 1.70 at 1e-3.
The largest `Δw` is 2.0 to 3.3 τ at every size. `ΔN` and `ΔE_xc` take either
sign and do not fall steadily with τ: the points' changes cancel.

The screened weight jumps where a nucleus crosses τ, and no derivative has
the jump: `ks_gradient::gradient` on a screened grid is that of the kept
nuclei held fixed. Away from the crossings it is the screened E_xc's
gradient (`tests/ks_gradient.rs`, off its central difference by at most
9.2e-12 Eh/bohr). With every point included it is not. At τ = 1e-4,
`lda,vwn`, level 1, on that test's seeded molecules, `crossing` the points
whose kept nuclei change on some coordinate's stencil (steps up to
8e-3 bohr), and the largest component's distance from the five-point
difference at h = 2e-3 bohr and at 2h:

| atoms | points | crossing | max abs g (Eh/bohr) | off at h | off at 2h |
|---:|---:|---:|---:|---:|---:|
| 3 | 10124 | 64 (0.63 %) | 4.80e-2 | 1.7e-4 | 3.2e-4 |
| 3 | 15540 | 71 (0.46 %) | 2.12e-1 | 3.0e-4 | 1.8e-4 |
| 4 | 18012 | 140 (0.78 %) | 2.00e-1 | 8.8e-4 | 6.6e-4 |
| 4 | 18012 | 142 (0.79 %) | 2.63e-1 | 4.1e-4 | 4.5e-4 |

That is as large as the whole grid response on these molecules, 2.2e-4 to
3.1e-4 (the same test file's central-difference lines, under SSF): at τ = 1e-4
the screened energy is too rough for a gradient. (`cargo test --locked --test
ks_gradient -- --nocapture` prints both.)

`grid_timings`' own lists, at SSF, unscreened (the timing tables below;
the 96-atom level-3 row over every second point):

| atoms | level | mean list | n_max |
|---:|---:|---:|---:|
| 24 | 1 | 12.56 | 24 |
| 48 | 1 | 23.40 | 48 |
| 96 | 1 | 41.11 | 96 |
| 144 | 1 | 55.87 | 144 |
| 96 | 3 | 45.52 | 96 |

The mean grows as N^0.83 from 24 to 144 atoms: the 144-atom lattice,
14 × 14 × 8.4 bohr, is past the reach along none of its edges, and the
lists begin to bound only on average.

## The AO mask

At a cutoff, `ks::vxc_masked`, `ks_density::density_masked`,
`ks_gradient::gradient_masked` and `KsKernel::masked` run each chunk over the
AOs that can exceed it there, `ao`'s bound (`Ao::screen`); without one they are
the dense paths. On the 144-atom lattice at level 1, 515740 points in chunks of
128, at 1e-10 (`cargo test --locked --test ao -- --nocapture`):

| through the AOs' | AO columns masked | `n_kept²` of `nao²` |
|---|---:|---:|
| values | 32.6% | 48.6% |
| first derivatives | 30.6% | 51.3% |
| second derivatives | 28.7% | 53.8% |

Of the single values there 64.9% are below 1e-10: a chunk is 128 consecutive
points of one atom's shells, spread around the atom, so it reaches AOs that few
of its points need.

What the mask changes, against the dense path at a random `D = C Cᵀ`, on every
eighth (V) or sixteenth (the gradient and the kernel) chunk of the 24-atom
lattice. The bar is derived point by point (`tests/common/mask_bar.rs`):

| | functional | largest change | bar |
|---|---|---:|---:|
| V | `lda,vwn` | 2.0e-12 | 3.5e-8 |
| V | `pbe,pbe` | 7.5e-13 | 8.5e-8 |
| V | TPSS exchange | 6.6e-13 | 1.3e-7 |
| the gradient's explicit term | `lda,vwn` | 7.7e-14 | 1.9e-7 |
| the gradient's explicit term | `pbe,pbe` | 3.3e-14 | 3.7e-7 |
| the gradient's explicit term | TPSS exchange | 2.9e-14 | 5.1e-7 |
| `f_xc[δD]` | `lda,vwn` | 2.0e-13 | 2.2e-8 |
| `f_xc[δD]` | `pbe,pbe` | 1.1e-14 | 7.5e-8 |

(`cargo test --locked --test ks --test ks_gradient --test ks_kernel --
--nocapture`.) On water, formaldehyde and H2S V, the gradient and the kernel
move by at most 1.7e-18: next to nothing is masked there.

## Host timings

`cargo run --release --bin grid_timings` as milestone 102 left it (its
`weights` part now), on a claude.ai cloud container,
4 vCPU Intel Xeon @ 2.10GHz, host only, no card; no other build ran on the
box during the run, but sibling builds may have shared it at other times
and the VM's host is shared. The molecules are generated (the binary's
doc): jittered H/C/O lattices of spacing 2.8 bohr, partitioned by SSF.
Each call is timed first on 256 strided points on 1 thread; one whose
whole-grid estimate is past 30 s (the binary's default limit, its
numeric argument; the issue's rule was 10 minutes, and the whole table would then
have taken some hours) runs on 1 point in k and is scaled by
`points / kept`, which the table prints. The 1- and 4-thread columns time
the same points. The whole run took about 30 minutes.

24 atoms (14 H, 4 C, 6 O, a 4 × 3 × 2 lattice), level 1, 86408 points, 3N = 72

| call | points timed | 1 thread (s) | 4 threads (s) | speed-up |
|---|---|---:|---:|---:|
| molecular grid, `MolecularGrid::new` | all | 0.17 | 0.05 | 3.5 |
| neighbour lists, `Neighbours::new` | all | 0.22 | 0.08 | 2.7 |
| `dW`, `weight_d1_local` | all | 0.64 | 0.16 | 4.0 |
| `dW · b`, `weight_d2_times_local` | all | 2.33 | 0.74 | 3.1 |
| `dW(a, b)`, `weight_d3_times_local` | all | 23.39 | 4.16 | 5.6 |
| `gradient` | all | 0.82 | 0.22 | 3.8 |
| `hessian_times(b)` | all | 2.91 | 0.95 | 3.1 |
| `cubic_times(a, b)` | all | 20.07 | 6.36 | 3.2 |

48 atoms (27 H, 8 C, 13 O, 4 × 4 × 3), level 1, 175524 points, 3N = 144

| call | points timed | 1 thread (s) | 4 threads (s) | speed-up |
|---|---|---:|---:|---:|
| molecular grid, `MolecularGrid::new` | all | 1.24 | 0.31 | 4.0 |
| neighbour lists, `Neighbours::new` | all | 1.25 | 0.41 | 3.1 |
| `dW`, `weight_d1_local` | all | 4.00 | 1.24 | 3.2 |
| `dW · b`, `weight_d2_times_local` | all | 15.12 | 4.09 | 3.7 |
| `dW(a, b)`, `weight_d3_times_local` | 1 in 5, × 5.00 | 140.80 | 37.69 | 3.7 |
| `gradient` | all | 5.29 | 1.42 | 3.7 |
| `hessian_times(b)` | all | 21.22 | 5.88 | 3.6 |
| `cubic_times(a, b)` | 1 in 8, × 8.00 | 177.30 | 53.70 | 3.3 |

96 atoms (58 H, 16 C, 22 O, 6 × 4 × 4), level 1, 340216 points, 3N = 288

| call | points timed | 1 thread (s) | 4 threads (s) | speed-up |
|---|---|---:|---:|---:|
| molecular grid, `MolecularGrid::new` | all | 11.62 | 3.24 | 3.6 |
| neighbour lists, `Neighbours::new` | all | 9.05 | 2.27 | 4.0 |
| `dW`, `weight_d1_local` | all | 29.35 | 7.68 | 3.8 |
| `dW · b`, `weight_d2_times_local` | 1 in 5, × 5.00 | 173.65 | 31.97 | 5.4 |
| `dW(a, b)`, `weight_d3_times_local` | 1 in 48, × 48.00 | 1588.70 | 406.41 | 3.9 |
| `gradient` | 1 in 2, × 2.00 | 33.97 | 8.63 | 3.9 |
| `hessian_times(b)` | 1 in 5, × 5.00 | 164.32 | 45.60 | 3.6 |
| `cubic_times(a, b)` | 1 in 48, × 48.00 | 1359.32 | 413.81 | 3.3 |

144 atoms (85 H, 28 C, 31 O, 6 × 6 × 4), level 1, 515740 points, 3N = 432

| call | points timed | 1 thread (s) | 4 threads (s) | speed-up |
|---|---|---:|---:|---:|
| molecular grid, `MolecularGrid::new` | all | 34.48 | 8.49 | 4.1 |
| neighbour lists, `Neighbours::new` | all | 25.25 | 7.32 | 3.4 |
| `dW`, `weight_d1_local` | 1 in 3, × 3.00 | 74.17 | 19.04 | 3.9 |
| `dW · b`, `weight_d2_times_local` | 1 in 12, × 12.00 | 357.24 | 97.75 | 3.7 |
| `dW(a, b)`, `weight_d3_times_local` | 1 in 140, × 139.99 | 4726.92 | 1281.57 | 3.7 |
| `gradient` | 1 in 4, × 4.00 | 127.45 | 27.69 | 4.6 |
| `hessian_times(b)` | 1 in 18, × 18.00 | 476.78 | 137.11 | 3.5 |
| `cubic_times(a, b)` | 1 in 187, × 187.00 | 5466.03 | 1525.82 | 3.6 |

96 atoms (58 H, 16 C, 22 O, 6 × 4 × 4), level 3, 1104556 points, 3N = 288

| call | points timed | 1 thread (s) | 4 threads (s) | speed-up |
|---|---|---:|---:|---:|
| molecular grid, `MolecularGrid::new` | all | 30.58 | 7.58 | 4.0 |
| neighbour lists, `Neighbours::new` | 1 in 2, × 2.00 | 27.22 | 9.23 | 2.9 |
| `dW`, `weight_d1_local` | 1 in 4, × 4.00 | 90.83 | 24.02 | 3.8 |
| `dW · b`, `weight_d2_times_local` | 1 in 14, × 14.00 | 397.43 | 99.70 | 4.0 |
| `dW(a, b)`, `weight_d3_times_local` | 1 in 134, × 134.00 | 3916.41 | 968.42 | 4.0 |
| `gradient` | 1 in 5, × 5.00 | 119.20 | 30.50 | 3.9 |
| `hessian_times(b)` | 1 in 17, × 17.00 | 515.75 | 190.46 | 2.7 |
| `cubic_times(a, b)` | 1 in 177, × 176.98 | 5691.35 | 1510.82 | 3.8 |

One point's cost on 1 thread (µs), the 1-thread time over the points
timed, with the lists' mean and `n_max` over their row's points:

| atoms | level | points | mean list | n_max | lists | dW | dW · b | dW(a, b) | gradient | hessian_times | cubic_times |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | 1 | 86408 | 12.56 | 24 | 2.49 | 7.36 | 27 | 271 | 9.47 | 34 | 232 |
| 48 | 1 | 175524 | 23.40 | 48 | 7.14 | 23 | 86 | 802 | 30 | 121 | 1010 |
| 96 | 1 | 340216 | 41.11 | 96 | 27 | 86 | 510 | 4670 | 100 | 483 | 3995 |
| 144 | 1 | 515740 | 55.87 | 144 | 49 | 144 | 693 | 9165 | 247 | 924 | 10598 |
| 96 | 3 | 1104556 | 45.52 | 96 | 25 | 82 | 360 | 3546 | 108 | 467 | 5153 |
| fitted power, level 1 | | | N^0.83 | | N^1.69 | N^1.70 | N^1.92 | N^2.03 | N^1.80 | N^1.87 | N^2.11 |
| 144 / 48 atoms, level 1 | | | 2.39× | 3.00× | 6.86× | 6.31× | 8.04× | 11.43× | 8.20× | 7.65× | 10.49× |

**The 1.5× bar misses.** From 48 to 144 atoms at level 1 one point's `dW`
grows 6.31×, its `dW · b` 8.04× and its `dW(a, b)` 11.43×, against a bar
of 1.5× for bounded lists; beside them the mean list grows 2.39× (23.40 to
55.87) and `n_max` 3.00× (48 to 144, every nucleus). The local routines
are O(n²) in a point's list length n (running products over the factors
of the pairs on the list), and 2.39² = 5.7: the growth is the lists', not
the routines'. With the lists dense (the section above) the whole grid is
not linear in the points: a point's cost goes as N^1.7 to N^2.0, and a
whole-grid call as N^2.7 to N^3.0. At 96 atoms one point costs about the
same at levels 1 and 3 (its list is about as long), so a level-3 call is
dearer by its 3.2 times the points.

The grid itself is cheap beside its derivatives: its build at 144 atoms,
O(N²) a point for the cell products, is 8.5 s on 4 threads, and the lists
7.3 s. The functional's calls cost about their own weight derivatives:
`gradient` a list build and `dW` per chunk (247 µs a point at 144 atoms
against 49 + 144); `hessian_times` adds `dW · b`; `cubic_times` two
`dW · b` and `dW(a, b)`, which is most of it. At 24 atoms the standalone
`dW(a, b)` was timed above `cubic_times`, which contains it (271 against
232 µs a point on 1 thread, and a 4-thread speed-up of 5.6); the run is
reported as measured.

At 24 atoms and level 1 `cubic_times` is 6.4 s on 4 threads, where
milestone 99's, under the original scheme with dense `points × 3N` rows
and explicit sums over every pair and triple of factors, was 12.5 min:
120 times faster.

### A real functional: E_xc, V_xc and the xc gradient

`cargo run --release --bin grid_timings ks`, one run on the box above (a
claude.ai cloud container, 4 vCPU Intel(R) Xeon(R) Processor @ 2.10GHz,
host only, no card; nothing else ran on the box during the run, its load
average 1.4 at the start and 1.5 at the end, and the VM's host is
shared). The whole run took 11 minutes. `fb_grid::ks::vxc` (E_xc and
V_xc) and `fb_grid::ks_gradient::gradient`, `lda,vwn` and `pbe,pbe`, on
the level-1 lattices above in the tree's cc-pVDZ, at a seeded `D = C Cᵀ`
(the binary's doc), under the same 30 s rule: a call whose whole-grid
estimate on 1 thread is past it runs on 1 point in k and is scaled. Each
molecule's line gives the dense AO block over its whole grid (every AO
at every point, 8 bytes each) and the share of the AO values below 1e-15
and 1e-10 in `|φ|`, over the points `lda,vwn`'s E_xc was timed on.

24 atoms, level 1, 86408 points, nao = 210; the dense AO block over the
whole grid 0.15 GB (values), 0.58 GB (and ∇φ), 1.45 GB (and ∇∇φ); AO
values `|φ| < 1e-15` 22.2%, `< 1e-10` 33.7%

| call | points timed | 1 thread (s) | 4 threads (s) | speed-up |
|---|---|---:|---:|---:|
| call | points timed | 1 thread (s) | 4 threads (s) | speed-up |
|---|---|---:|---:|---:|
| E_xc and V_xc, `ks::vxc`, `lda,vwn` | all | 2.25 | 0.68 | 3.3 |
| xc gradient, `ks_gradient::gradient`, `lda,vwn` | all | 2.16 | 0.66 | 3.3 |
| E_xc and V_xc, `ks::vxc`, `pbe,pbe` | all | 3.67 | 1.10 | 3.3 |
| xc gradient, `ks_gradient::gradient`, `pbe,pbe` | all | 4.10 | 1.08 | 3.8 |

48 atoms, level 1, 175524 points, nao = 429; 0.60 GB, 2.41 GB, 6.02 GB;
`|φ| < 1e-15` 30.1%, `< 1e-10` 43.5%

| call | points timed | 1 thread (s) | 4 threads (s) | speed-up |
|---|---|---:|---:|---:|
| call | points timed | 1 thread (s) | 4 threads (s) | speed-up |
|---|---|---:|---:|---:|
| E_xc and V_xc, `ks::vxc`, `lda,vwn` | all | 20.53 | 5.83 | 3.5 |
| xc gradient, `ks_gradient::gradient`, `lda,vwn` | all | 15.90 | 3.92 | 4.1 |
| E_xc and V_xc, `ks::vxc`, `pbe,pbe` | all | 32.39 | 8.16 | 4.0 |
| xc gradient, `ks_gradient::gradient`, `pbe,pbe` | all | 26.03 | 7.14 | 3.6 |

96 atoms, level 1, 340216 points, nao = 822; 2.24 GB, 8.95 GB, 22.37 GB;
`|φ| < 1e-15` 42.6%, `< 1e-10` 56.9% (over 68044 points)

| call | points timed | 1 thread (s) | 4 threads (s) | speed-up |
|---|---|---:|---:|---:|
| call | points timed | 1 thread (s) | 4 threads (s) | speed-up |
|---|---|---:|---:|---:|
| E_xc and V_xc, `ks::vxc`, `lda,vwn` | 1 in 5, × 5.00 | 132.10 | 53.36 | 2.5 |
| xc gradient, `ks_gradient::gradient`, `lda,vwn` | 1 in 4, × 4.00 | 81.32 | 26.20 | 3.1 |
| E_xc and V_xc, `ks::vxc`, `pbe,pbe` | 1 in 6, × 6.00 | 174.74 | 69.79 | 2.5 |
| xc gradient, `ks_gradient::gradient`, `pbe,pbe` | 1 in 6, × 6.00 | 195.63 | 47.18 | 4.1 |

144 atoms, level 1, 515740 points, nao = 1251; 5.16 GB, 20.65 GB,
51.62 GB; `|φ| < 1e-15` 50.6%, `< 1e-10` 64.9% (over 32234 points)

| call | points timed | 1 thread (s) | 4 threads (s) | speed-up |
|---|---|---:|---:|---:|
| call | points timed | 1 thread (s) | 4 threads (s) | speed-up |
|---|---|---:|---:|---:|
| E_xc and V_xc, `ks::vxc`, `lda,vwn` | 1 in 16, × 16.00 | 558.41 | 217.49 | 2.6 |
| xc gradient, `ks_gradient::gradient`, `lda,vwn` | 1 in 15, × 15.00 | 324.39 | 87.29 | 3.7 |
| E_xc and V_xc, `ks::vxc`, `pbe,pbe` | 1 in 31, × 31.00 | 721.43 | 338.83 | 2.1 |
| xc gradient, `ks_gradient::gradient`, `pbe,pbe` | 1 in 24, × 24.00 | 527.52 | 165.20 | 3.2 |

One point's cost on 1 thread (µs), the call's 1-thread time over the
points timed, and its pieces run apart over the same points, chunk by
chunk of 128: the AO block (`Ao::eval_chunk`, through the call's order),
the density (`ks_density::chunk`: φD and its contractions), the
functional (`Functional::eval` at each point) and, for the gradient, the
weight term (`response::weight_term` at the points' `e`). The rest of the
call is its own pass, the difference of the two runs: V's product for
E_xc, the explicit and riding terms for the gradient.

E_xc and V_xc, `ks::vxc`:

| atoms | nao | points | functional | the call | AO block | density | functional | V's product |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 24 | 210 | 86408 | `lda,vwn` | 26 | 5.13 | 7.48 | 0.10 | 13 |
| 24 | 210 | 86408 | `pbe,pbe` | 42 | 9.85 | 12 | 0.27 | 21 |
| 48 | 429 | 175524 | `lda,vwn` | 117 | 12 | 33 | 0.12 | 73 |
| 48 | 429 | 175524 | `pbe,pbe` | 185 | 19 | 45 | 0.25 | 121 |
| 96 | 822 | 340216 | `lda,vwn` | 388 | 28 | 145 | 0.22 | 215 |
| 96 | 822 | 340216 | `pbe,pbe` | 514 | 33 | 146 | 0.28 | 334 |
| 144 | 1251 | 515740 | `lda,vwn` | 1083 | 42 | 344 | 0.22 | 697 |
| 144 | 1251 | 515740 | `pbe,pbe` | 1399 | 57 | 396 | 0.33 | 946 |
| fitted power, `lda,vwn` | | | | N^2.03 | N^1.19 | N^2.14 | N^0.51 | N^2.12 |
| fitted power, `pbe,pbe` | | | | N^1.89 | N^0.95 | N^1.92 | N^0.10 | N^2.05 |

The xc gradient, `ks_gradient::gradient`:

| atoms | nao | points | functional | the call | AO block | density | functional | explicit + riding | weight term |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 24 | 210 | 86408 | `lda,vwn` | 25 | 7.00 | 9.84 | 0.12 | -2.22 | 10 |
| 24 | 210 | 86408 | `pbe,pbe` | 47 | 11 | 7.98 | 0.23 | 20 | 8.28 |
| 48 | 429 | 175524 | `lda,vwn` | 91 | 13 | 26 | 0.13 | 23 | 28 |
| 48 | 429 | 175524 | `pbe,pbe` | 148 | 24 | 41 | 0.23 | 47 | 35 |
| 96 | 822 | 340216 | `lda,vwn` | 239 | 30 | 132 | 0.18 | -26.37 | 103 |
| 96 | 822 | 340216 | `pbe,pbe` | 575 | 48 | 170 | 0.28 | 232 | 125 |
| 144 | 1251 | 515740 | `lda,vwn` | 629 | 59 | 398 | 0.26 | -115.08 | 287 |
| 144 | 1251 | 515740 | `pbe,pbe` | 1023 | 94 | 443 | 0.37 | 190 | 296 |
| fitted power, `lda,vwn` | | | | N^1.74 | N^1.17 | N^2.08 | N^0.42 | — | N^1.84 |
| fitted power, `pbe,pbe` | | | | N^1.75 | N^1.16 | N^2.22 | N^0.26 | N^1.42 | N^1.97 |

**The dense products are the cost.** One point's E_xc and V_xc grows as
N^2.03 (`lda,vwn`) and N^1.89 (`pbe,pbe`) from 24 to 144 atoms, so a
whole-grid call as about N³: at 144 atoms it is 218 s (`lda,vwn`) and
339 s (`pbe,pbe`) on 4 threads, where the model functional's whole
gradient is 28 s. Of one point's 1083 µs (`lda,vwn`, 144 atoms) the
density is 344 µs and V's product 697 µs, each `n nao²` a chunk (φD, and
`φᵀB` over the lower triangle), every AO at every point; the AO block,
`n nao` values each a sum over its shell's primitives, is 42 µs and grows
as N^0.95 to N^1.19, and the functional, a closed form at one point, is 0.1 to
0.4 µs whatever the size. V's product, half φD's multiplications for an
LDA, takes twice its time: its entries are dot products over a chunk's
points summed in order, where φD is an update over whole columns, which
the compiler vectorises (by the loops' shape; not profiled).

The gradient's pieces are the same products and the partition's. Its
weight term, the neighbour lists and `dW` of every chunk, is 287 to
296 µs a point at 144 atoms, about the model's gradient (247 µs above),
as it should be: the same lists and the same `dW` at another `e`. For
`lda,vwn` the explicit and riding pass is `3 n nao` a chunk, below the
two runs' noise: their difference is negative at 24, 96 and 144 atoms
(−2.22, −26.37 and −115.08 µs, the pieces run apart summing past the call),
so no power is fitted to it. For `pbe,pbe` it adds `y D`, one more
`n nao²` product (190 µs at 144 atoms), and its AO block is the second
derivatives' (94 µs).

On 4 threads the gradient runs 3.1 to 4.1 times faster, and E_xc and V_xc
3.3 to 4.0 times up to 48 atoms but 2.1 to 2.6 at 96 and 144: each chunk
of a group of 64 holds its own `nao²` partial V (12.5 MB at 1251 AOs, so
800 MB a group) for the in-order sum, which is memory traffic the threads
share (by its size; not profiled).

### The same calls under the AO mask, one kernel apply, and the lists' build

`cargo run --release --bin grid_timings ks`, one run at milestone 130 on a
claude.ai cloud container, 4 vCPU Intel(R) Xeon(R) Processor, 15 GB, host
only, no card; nothing else ran on it. The load average was 0.95 at the
start and 1.80 at the end, and the run took 32 minutes of wall time. Each call of the section above and one `KsKernel::apply` (at a
second seeded matrix, the kernel built outside the timing) runs dense and
then masked: over the AOs of each chunk of 128 points that can exceed 1e-10
in it, through the call's derivative order (`ks::vxc_masked`,
`ks_gradient::gradient_masked`, `KsKernel::masked`). The rule is the same
30 s, but a call past it keeps 1 whole chunk in k, not 1 point in k: a mask
is a chunk's, and points strided apart would reach more AOs than a chunk of
the whole grid does. The dense rows are this run's too, so a pair of rows
differs by the mask alone.

24 atoms, level 1, 86408 points, cc-pVDZ, nao = 210; the dense AO block over the whole grid: 0.15 GB (values), 0.58 GB (and ∇φ), 1.45 GB (and ∇∇φ); AO values |φ| < 1e-15: 22.2%, < 1e-10: 33.7%, over 86408 points

| call | points timed | 1 thread (s) | 4 threads (s) | speed-up |
|---|---|---:|---:|---:|
| E_xc and V_xc, `ks::vxc`, `lda,vwn`, dense | all | 1.99 | 0.58 | 3.4 |
| xc gradient, `ks_gradient::gradient`, `lda,vwn`, dense | all | 1.98 | 0.56 | 3.5 |
| one `KsKernel::apply`, `lda,vwn`, dense | all | 1.99 | 0.56 | 3.5 |
| E_xc and V_xc, `ks::vxc`, `lda,vwn`, masked | all | 1.78 | 0.54 | 3.3 |
| xc gradient, `ks_gradient::gradient`, `lda,vwn`, masked | all | 1.77 | 0.48 | 3.7 |
| one `KsKernel::apply`, `lda,vwn`, masked | all | 1.76 | 0.48 | 3.7 |
| E_xc and V_xc, `ks::vxc`, `pbe,pbe`, dense | all | 2.89 | 0.79 | 3.7 |
| xc gradient, `ks_gradient::gradient`, `pbe,pbe`, dense | all | 2.82 | 0.75 | 3.8 |
| one `KsKernel::apply`, `pbe,pbe`, dense | all | 2.85 | 0.76 | 3.8 |
| E_xc and V_xc, `ks::vxc`, `pbe,pbe`, masked | all | 2.55 | 0.85 | 3.0 |
| xc gradient, `ks_gradient::gradient`, `pbe,pbe`, masked | all | 2.60 | 0.70 | 3.7 |
| one `KsKernel::apply`, `pbe,pbe`, masked | all | 2.51 | 0.71 | 3.5 |

48 atoms, level 1, 175524 points, cc-pVDZ, nao = 429; the dense AO block over the whole grid: 0.60 GB (values), 2.41 GB (and ∇φ), 6.02 GB (and ∇∇φ); AO values |φ| < 1e-15: 30.1%, < 1e-10: 43.5%, over 175524 points

| call | points timed | 1 thread (s) | 4 threads (s) | speed-up |
|---|---|---:|---:|---:|
| E_xc and V_xc, `ks::vxc`, `lda,vwn`, dense | all | 14.15 | 3.95 | 3.6 |
| xc gradient, `ks_gradient::gradient`, `lda,vwn`, dense | all | 10.62 | 3.16 | 3.4 |
| one `KsKernel::apply`, `lda,vwn`, dense | all | 14.63 | 4.73 | 3.1 |
| E_xc and V_xc, `ks::vxc`, `lda,vwn`, masked | all | 11.84 | 3.97 | 3.0 |
| xc gradient, `ks_gradient::gradient`, `lda,vwn`, masked | all | 11.13 | 3.42 | 3.3 |
| one `KsKernel::apply`, `lda,vwn`, masked | all | 11.40 | 3.21 | 3.5 |
| E_xc and V_xc, `ks::vxc`, `pbe,pbe`, dense | all | 20.88 | 6.28 | 3.3 |
| xc gradient, `ks_gradient::gradient`, `pbe,pbe`, dense | all | 18.30 | 4.91 | 3.7 |
| one `KsKernel::apply`, `pbe,pbe`, dense | all | 20.68 | 5.55 | 3.7 |
| E_xc and V_xc, `ks::vxc`, `pbe,pbe`, masked | all | 16.95 | 5.11 | 3.3 |
| xc gradient, `ks_gradient::gradient`, `pbe,pbe`, masked | all | 15.39 | 5.54 | 2.8 |
| one `KsKernel::apply`, `pbe,pbe`, masked | all | 18.36 | 6.44 | 2.9 |

96 atoms, level 1, 340216 points, cc-pVDZ, nao = 822; the dense AO block over the whole grid: 2.24 GB (values), 8.95 GB (and ∇φ), 22.37 GB (and ∇∇φ); AO values |φ| < 1e-15: 42.5%, < 1e-10: 56.8%, over 85120 points

| call | points timed | 1 thread (s) | 4 threads (s) | speed-up |
|---|---|---:|---:|---:|
| E_xc and V_xc, `ks::vxc`, `lda,vwn`, dense | 1 in 4, × 4.00 | 87.49 | 37.70 | 2.3 |
| xc gradient, `ks_gradient::gradient`, `lda,vwn`, dense | 1 in 2, × 2.00 | 82.33 | 22.20 | 3.7 |
| one `KsKernel::apply`, `lda,vwn`, dense | 1 in 4, × 4.00 | 96.96 | 39.48 | 2.5 |
| E_xc and V_xc, `ks::vxc`, `lda,vwn`, masked | 1 in 3, × 3.00 | 59.68 | 19.27 | 3.1 |
| xc gradient, `ks_gradient::gradient`, `lda,vwn`, masked | 1 in 2, × 2.00 | 58.32 | 13.14 | 4.4 |
| one `KsKernel::apply`, `lda,vwn`, masked | 1 in 2, × 2.00 | 59.29 | 21.72 | 2.7 |
| E_xc and V_xc, `ks::vxc`, `pbe,pbe`, dense | 1 in 5, × 5.00 | 143.58 | 43.70 | 3.3 |
| xc gradient, `ks_gradient::gradient`, `pbe,pbe`, dense | 1 in 5, × 5.00 | 112.75 | 44.45 | 2.5 |
| one `KsKernel::apply`, `pbe,pbe`, dense | 1 in 5, × 5.00 | 144.72 | 52.84 | 2.7 |
| E_xc and V_xc, `ks::vxc`, `pbe,pbe`, masked | 1 in 3, × 3.00 | 89.07 | 28.21 | 3.2 |
| xc gradient, `ks_gradient::gradient`, `pbe,pbe`, masked | 1 in 3, × 3.00 | 81.74 | 21.41 | 3.8 |
| one `KsKernel::apply`, `pbe,pbe`, masked | 1 in 3, × 3.00 | 92.97 | 28.61 | 3.2 |

144 atoms, level 1, 515740 points, cc-pVDZ, nao = 1251; the dense AO block over the whole grid: 5.16 GB (values), 20.65 GB (and ∇φ), 51.62 GB (and ∇∇φ); AO values |φ| < 1e-15: 50.3%, < 1e-10: 64.7%, over 43008 points

| call | points timed | 1 thread (s) | 4 threads (s) | speed-up |
|---|---|---:|---:|---:|
| E_xc and V_xc, `ks::vxc`, `lda,vwn`, dense | 1 in 12, × 11.99 | 333.40 | 114.82 | 2.9 |
| xc gradient, `ks_gradient::gradient`, `lda,vwn`, dense | 1 in 8, × 7.99 | 213.87 | 54.79 | 3.9 |
| one `KsKernel::apply`, `lda,vwn`, dense | 1 in 12, × 11.99 | 334.89 | 122.95 | 2.7 |
| E_xc and V_xc, `ks::vxc`, `lda,vwn`, masked | 1 in 6, × 6.00 | 166.34 | 64.54 | 2.6 |
| xc gradient, `ks_gradient::gradient`, `lda,vwn`, masked | 1 in 5, × 5.00 | 145.24 | 51.09 | 2.8 |
| one `KsKernel::apply`, `lda,vwn`, masked | 1 in 6, × 6.00 | 172.79 | 61.87 | 2.8 |
| E_xc and V_xc, `ks::vxc`, `pbe,pbe`, dense | 1 in 17, × 16.99 | 520.19 | 208.45 | 2.5 |
| xc gradient, `ks_gradient::gradient`, `pbe,pbe`, dense | 1 in 13, × 13.00 | 353.15 | 96.34 | 3.7 |
| one `KsKernel::apply`, `pbe,pbe`, dense | 1 in 16, × 15.99 | 504.07 | 210.22 | 2.4 |
| E_xc and V_xc, `ks::vxc`, `pbe,pbe`, masked | 1 in 9, × 8.99 | 277.19 | 106.49 | 2.6 |
| xc gradient, `ks_gradient::gradient`, `pbe,pbe`, masked | 1 in 8, × 7.99 | 242.89 | 90.13 | 2.7 |
| one `KsKernel::apply`, `pbe,pbe`, masked | 1 in 9, × 8.99 | 264.10 | 86.20 | 3.1 |

E_xc and V_xc, `ks::vxc`: one point's cost on 1 thread (µs), the 1-thread time over the points timed, and its pieces run apart; the AOs are a chunk's, a mean.

| atoms | nao | points | functional | AOs taken | AOs | the call | AO block | density | functional | V's product |
|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| 24 | 210 | 86408 | `lda,vwn` | dense | 210 | 23 | 8.35 | 6.44 | 0.09 | 8.19 |
| 24 | 210 | 86408 | `lda,vwn` | masked | 195 | 21 | 7.43 | 5.89 | 0.08 | 7.22 |
| 24 | 210 | 86408 | `pbe,pbe` | dense | 210 | 33 | 11 | 6.54 | 0.15 | 15 |
| 24 | 210 | 86408 | `pbe,pbe` | masked | 196 | 29 | 9.78 | 6.13 | 0.14 | 13 |
| 48 | 429 | 175524 | `lda,vwn` | dense | 429 | 81 | 16 | 28 | 0.10 | 37 |
| 48 | 429 | 175524 | `lda,vwn` | masked | 373 | 67 | 15 | 23 | 0.11 | 30 |
| 48 | 429 | 175524 | `pbe,pbe` | dense | 429 | 119 | 21 | 28 | 0.15 | 69 |
| 48 | 429 | 175524 | `pbe,pbe` | masked | 379 | 97 | 19 | 23 | 0.15 | 54 |
| 96 | 822 | 340216 | `lda,vwn` | dense | 822 | 257 | 31 | 101 | 0.14 | 125 |
| 96 | 822 | 340216 | `lda,vwn` | masked | 615 | 175 | 25 | 64 | 0.13 | 86 |
| 96 | 822 | 340216 | `pbe,pbe` | dense | 822 | 422 | 43 | 82 | 0.18 | 296 |
| 96 | 822 | 340216 | `pbe,pbe` | masked | 629 | 262 | 34 | 54 | 0.18 | 174 |
| 144 | 1251 | 515740 | `lda,vwn` | dense | 1251 | 646 | 46 | 238 | 0.15 | 362 |
| 144 | 1251 | 515740 | `lda,vwn` | masked | 840 | 323 | 34 | 101 | 0.14 | 188 |
| 144 | 1251 | 515740 | `pbe,pbe` | dense | 1251 | 1009 | 64 | 281 | 0.19 | 663 |
| 144 | 1251 | 515740 | `pbe,pbe` | masked | 869 | 537 | 51 | 127 | 0.20 | 359 |
| fitted power | | | `lda,vwn` | dense | N^0.99 | N^1.83 | N^0.96 | N^2.00 | N^0.31 | N^2.06 |
| fitted power | | | `lda,vwn` | masked | N^0.81 | N^1.52 | N^0.84 | N^1.59 | N^0.30 | N^1.78 |
| fitted power | | | `pbe,pbe` | dense | N^0.99 | N^1.89 | N^0.97 | N^2.01 | N^0.14 | N^2.11 |
| fitted power | | | `pbe,pbe` | masked | N^0.82 | N^1.60 | N^0.90 | N^1.63 | N^0.20 | N^1.82 |

xc gradient, `ks_gradient::gradient`: one point's cost on 1 thread (µs), the 1-thread time over the points timed, and its pieces run apart; the AOs are a chunk's, a mean.

| atoms | nao | points | functional | AOs taken | AOs | the call | AO block | density | functional | explicit + riding | weight term |
|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 24 | 210 | 86408 | `lda,vwn` | dense | 210 | 23 | 10 | 6.46 | 0.08 | -0.27 | 6.17 |
| 24 | 210 | 86408 | `lda,vwn` | masked | 196 | 20 | 11 | 5.82 | 0.10 | -2.10 | 6.16 |
| 24 | 210 | 86408 | `pbe,pbe` | dense | 210 | 33 | 13 | 7.82 | 0.16 | 5.57 | 6.17 |
| 24 | 210 | 86408 | `pbe,pbe` | masked | 198 | 30 | 12 | 4.92 | 0.16 | 6.52 | 6.18 |
| 48 | 429 | 175524 | `lda,vwn` | dense | 429 | 61 | 21 | 28 | 0.11 | -9.82 | 21 |
| 48 | 429 | 175524 | `lda,vwn` | masked | 379 | 63 | 20 | 26 | 0.11 | -3.69 | 21 |
| 48 | 429 | 175524 | `pbe,pbe` | dense | 429 | 104 | 24 | 28 | 0.16 | 32 | 21 |
| 48 | 429 | 175524 | `pbe,pbe` | masked | 385 | 88 | 23 | 28 | 0.17 | 15 | 21 |
| 96 | 822 | 340216 | `lda,vwn` | dense | 822 | 242 | 45 | 105 | 0.15 | 26 | 65 |
| 96 | 822 | 340216 | `lda,vwn` | masked | 630 | 171 | 34 | 75 | 0.13 | -1.49 | 64 |
| 96 | 822 | 340216 | `pbe,pbe` | dense | 822 | 331 | 51 | 105 | 0.20 | 112 | 63 |
| 96 | 822 | 340216 | `pbe,pbe` | masked | 644 | 240 | 37 | 71 | 0.18 | 68 | 63 |
| 144 | 1251 | 515740 | `lda,vwn` | dense | 1251 | 415 | 62 | 247 | 0.15 | -15 | 120 |
| 144 | 1251 | 515740 | `lda,vwn` | masked | 865 | 282 | 48 | 111 | 0.14 | 3.39 | 120 |
| 144 | 1251 | 515740 | `pbe,pbe` | dense | 1251 | 685 | 76 | 243 | 0.20 | 250 | 117 |
| 144 | 1251 | 515740 | `pbe,pbe` | masked | 889 | 471 | 64 | 141 | 0.22 | 95 | 171 |
| fitted power | | | `lda,vwn` | dense | N^0.99 | N^1.67 | N^1.01 | N^2.02 | N^0.33 | — | N^1.66 |
| fitted power | | | `lda,vwn` | masked | N^0.82 | N^1.47 | N^0.83 | N^1.65 | N^0.22 | — | N^1.66 |
| fitted power | | | `pbe,pbe` | dense | N^0.99 | N^1.69 | N^1.00 | N^1.91 | N^0.16 | N^2.10 | N^1.64 |
| fitted power | | | `pbe,pbe` | masked | N^0.83 | N^1.52 | N^0.88 | N^1.82 | N^0.17 | N^1.58 | N^1.81 |

one `KsKernel::apply`: one point's cost on 1 thread (µs), the 1-thread time over the points timed, and its pieces run apart; the AOs are a chunk's, a mean.

| atoms | nao | points | functional | AOs taken | AOs | the call | AO block | density | V's product |
|---:|---:|---:|---|---|---:|---:|---:|---:|---:|
| 24 | 210 | 86408 | `lda,vwn` | dense | 210 | 23 | 8.35 | 6.43 | 8.24 |
| 24 | 210 | 86408 | `lda,vwn` | masked | 195 | 20 | 7.67 | 5.67 | 7.07 |
| 24 | 210 | 86408 | `pbe,pbe` | dense | 210 | 33 | 11 | 7.49 | 14 |
| 24 | 210 | 86408 | `pbe,pbe` | masked | 196 | 29 | 11 | 5.96 | 12 |
| 48 | 429 | 175524 | `lda,vwn` | dense | 429 | 83 | 16 | 27 | 40 |
| 48 | 429 | 175524 | `lda,vwn` | masked | 373 | 65 | 14 | 22 | 29 |
| 48 | 429 | 175524 | `pbe,pbe` | dense | 429 | 118 | 21 | 28 | 69 |
| 48 | 429 | 175524 | `pbe,pbe` | masked | 379 | 105 | 21 | 20 | 63 |
| 96 | 822 | 340216 | `lda,vwn` | dense | 822 | 285 | 31 | 103 | 151 |
| 96 | 822 | 340216 | `lda,vwn` | masked | 615 | 174 | 24 | 66 | 85 |
| 96 | 822 | 340216 | `pbe,pbe` | dense | 822 | 425 | 43 | 82 | 301 |
| 96 | 822 | 340216 | `pbe,pbe` | masked | 629 | 273 | 34 | 55 | 184 |
| 144 | 1251 | 515740 | `lda,vwn` | dense | 1251 | 649 | 49 | 241 | 359 |
| 144 | 1251 | 515740 | `lda,vwn` | masked | 840 | 335 | 32 | 127 | 175 |
| 144 | 1251 | 515740 | `pbe,pbe` | dense | 1251 | 977 | 64 | 195 | 719 |
| 144 | 1251 | 515740 | `pbe,pbe` | masked | 869 | 512 | 47 | 136 | 328 |
| fitted power | | | `lda,vwn` | dense | N^0.99 | N^1.85 | N^0.98 | N^2.01 | N^2.09 |
| fitted power | | | `lda,vwn` | masked | N^0.81 | N^1.55 | N^0.80 | N^1.72 | N^1.77 |
| fitted power | | | `pbe,pbe` | dense | N^0.99 | N^1.88 | N^0.98 | N^1.78 | N^2.18 |
| fitted power | | | `pbe,pbe` | masked | N^0.82 | N^1.58 | N^0.82 | N^1.70 | N^1.81 |

The neighbour lists' build, `Neighbours::new` over the cell list:

| atoms | points | points timed | 1 thread (s) | 4 threads (s) | speed-up | mean list | n_max | a point on 1 thread (µs) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 24 | 86408 | all | 0.13 | 0.05 | 2.5 | 12.56 | 24 | 1.54 |
| 48 | 175524 | all | 0.59 | 0.16 | 3.6 | 23.40 | 48 | 3.39 |
| 96 | 340216 | all | 2.45 | 0.79 | 3.1 | 41.11 | 96 | 7.19 |
| 144 | 515740 | all | 5.81 | 1.87 | 3.1 | 55.87 | 144 | 11 |
| fitted power | | | | | | N^0.83 | | N^1.11 |

**What the mask buys.** A masked `ks::vxc` point costs N^1.52 for `lda,vwn`
and N^1.60 for `pbe,pbe`, a dense one N^1.83 and N^1.89; at 144 atoms that
is 2.0 and 1.9 times less, at 24 atoms 1.1 times. The AOs a chunk keeps
still grow, as N^0.81, 840 of 1251 at 144 atoms, so the density and V's
product, quadratic in them, are still growing (N^1.6 and N^1.8). The
gradient gains less, 1.5 times at 144 atoms, as its weight term takes no
mask. The lists' build is N^1.11 a point: the search is no longer the cost,
the lists themselves are (N^0.83).

The last piece of each row, V's product or the explicit and riding terms, is
the difference of two runs. For the LDA's gradient it is smaller than their
scatter, a few µs to 15, and comes out negative in places: read it as zero
there.

### The Kohn-Sham SCF: J, K, E_xc and V_xc a build, and the whole run

`cargo run --release --bin grid_ks_timings scf` (milestone 116; the
binary's doc is the protocol), in milestone 119's run on its box
(`## Running`). B3LYP; the lattice is the 24-atom one above. It took 451 s,
so no SCF is cut short.

One Fock build, ms on 1 / 4 threads; the last two columns are on 1 thread:

| molecule | level | points | nao | naux | J | K | E_xc and V_xc | the build | AO blocks, of V_xc | of the build |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| water | 1 | 10124 | 24 | 116 | 0.0105 / 0.0128 | 0.226 / 0.199 | 12.3 / 4.48 | 12.5 / 4.69 | 54% | 53% |
| water | 3 | 33698 | 24 | 116 | 0.0104 / 0.0104 | 0.229 / 0.194 | 40.4 / 14.8 | 40.7 / 15.0 | 56% | 56% |
| formaldehyde | 1 | 15304 | 38 | 186 | 0.0377 / 0.0375 | 1.26 / 0.489 | 30.2 / 9.11 | 31.5 / 9.63 | 55% | 52% |
| formaldehyde | 3 | 47816 | 38 | 186 | 0.0372 / 0.0397 | 1.31 / 0.459 | 97.8 / 28.2 | 99.2 / 28.7 | 55% | 54% |
| H2S | 1 | 11260 | 28 | 158 | 0.0173 / 0.0171 | 0.523 / 0.341 | 17.8 / 5.92 | 18.3 / 6.27 | 60% | 59% |
| H2S | 3 | 38496 | 28 | 158 | 0.0177 / 0.0174 | 0.525 / 0.283 | 61.2 / 19.6 | 61.7 / 19.9 | 61% | 60% |
| lattice, 24 atoms, charge 0 | 1 | 86408 | 210 | 1022 | 41.7 / 30.7 | 1300 / 385 | 2624 / 840 | 3965 / 1256 | 22% | 14% |

The whole SCF and its gradient, seconds on 1 / 4 threads:

| molecule | level | Fock builds | E (hartree) | grid | fit | SCF, both in it | gradient |
|---|---:|---:|---:|---:|---:|---:|---:|
| water | 1 | 12 | −76.420361 | 0.000547 / 0.000488 | 0.00938 / 0.00505 | 0.165 / 0.0611 | 0.0636 / 0.0258 |
| water | 3 | 12 | −76.420362 | 0.00154 / 0.00105 | 0.00904 / 0.00354 | 0.538 / 0.191 | 0.109 / 0.0383 |
| formaldehyde | 1 | 13 | −114.507185 | 0.00141 / 0.000626 | 0.0546 / 0.0157 | 0.520 / 0.152 | 0.247 / 0.0836 |
| formaldehyde | 3 | 13 | −114.507180 | 0.00248 / 0.00137 | 0.0376 / 0.0113 | 1.50 / 0.451 | 0.345 / 0.102 |
| H2S | 1 | 12 | −399.409285 | 0.000483 / 0.000432 | 0.0363 / 0.0146 | 0.280 / 0.0983 | 0.222 / 0.0687 |
| H2S | 3 | 10 | −399.409300 | 0.00150 / 0.00102 | 0.0354 / 0.0125 | 0.721 / 0.253 | 0.286 / 0.109 |
| lattice, 24 atoms, charge 0 | 1 | 47 | −610.068865 | 0.181 / 0.0500 | 7.21 / 2.31 | 263 / 74.1 | 46.8 / 14.3 |

**The quadrature is most of a build.** On the three molecules it is 95% or
more of a build on 1 thread, and 66% at 24 atoms (2624 of 3965 ms), where K
is 33%. J is about 1% there and less on the molecules, and gains little from
4 threads. **The AO blocks, evaluated again at every build, are 52% to 60%
of a build on the small molecules and 14% at 24 atoms**: that is what
keeping them would save, for 0.58 GB on the lattice (86408 points × 210 AOs
× 4 values). The share falls with the size because the dense products grow
faster than the blocks. The lattice, no real molecule, takes 47 builds to
the molecules' 10 to 13.

### The response and the Hessian

`cargo run --release --bin grid_ks_timings response` (milestone 119), the
same run and box: B3LYP at level 1, at the converged SCF, 774 s in all. The
Hessian is the sum of its last five parts. A part that is one call a
coordinate and past 120 s on 1 thread is estimated from its first two
coordinates, and the responses from one solve times 3N; the table says
which.

Formaldehyde: 15304 points, nao = 38, naux = 186, 3N = 12; the solve took 12
products:

| call | timed | 1 thread (s) | 4 threads (s) |
|---|---|---:|---:|
| the kernel's partials, `KsKernel::new` | whole | 0.0269 | 0.0117 |
| one kernel, `KsKernel::apply` | whole | 0.0308 | 0.0128 |
| one orbital Hessian product, `cphf::product` | whole | 0.0374 | 0.0134 |
| one coupled-perturbed solve | whole | 0.388 | 0.159 |
| E_xc's second derivatives, `hessian_products` | whole | 0.667 | 0.308 |
| V_xc's derivatives, `vxc_derivative` | whole | 0.414 | 0.148 |
| J and K's second derivatives, `two_electron_hessian` | whole | 0.649 | 0.251 |
| J and K's first derivatives, `JkDerivative` | whole | 0.390 | 0.155 |
| the 3N responses, the rest of `rhf_hessian` | whole | 5.22 | 2.15 |
| the Hessian, the last five | whole | 7.34 | 3.01 |

The 24-atom lattice: 86408 points, nao = 210, naux = 1022, 3N = 72; the
solve took 29 products:

| call | timed | 1 thread (s) | 4 threads (s) |
|---|---|---:|---:|
| the kernel's partials, `KsKernel::new` | whole | 1.23 | 0.463 |
| one kernel, `KsKernel::apply` | whole | 2.67 | 1.06 |
| one orbital Hessian product, `cphf::product` | whole | 3.88 | 1.36 |
| one coupled-perturbed solve | whole | 133 | 42.2 |
| E_xc's second derivatives, `hessian_products` | estimate | 161 | 85.6 |
| V_xc's derivatives, `vxc_derivative` | whole | 322 | 130 |
| J and K's second derivatives, `two_electron_hessian` | not run: 13.0 GB | — | — |
| J and K's first derivatives, `JkDerivative` | estimate | 361 | 86.0 |
| the 3N responses, the rest of `rhf_hessian` | estimate | 9568 | 3040 |
| the Hessian, the last five | not run: 13.0 GB | — | — |

**The lattice's Hessian was not run.** `two_electron_hessian` keeps a fitted
tensor a coordinate for the exchange, 13.0 GB here, past the binary's 8 GB
bound and too much for the 15 GB box, so neither it nor the sum has a time.
`hessian_products`, `JkDerivative` and the responses are estimates there.
The other four parts come to 2.9 hours on 1 thread and 56 minutes on 4.

**The responses are where the time goes**: 71% of formaldehyde's Hessian on
1 thread, and 92% of the lattice's four timed parts. A solve is its
products, and the xc kernel is 82% of a product on formaldehyde and 69% on
the lattice. The grid's own two parts, `hessian_products` and
`vxc_derivative`, are 15% of formaldehyde's Hessian; on the lattice they
gain only 1.9 and 2.5 times from 4 threads.

### Two spins

`cargo run --release --bin grid_ks_timings open` (milestone 126, its box and
run in `## Running`), B3LYP at level 1, 199 s in all. Each call is
timed beside the closed shell's at the sum of the two densities, on the same
grid and in the same run, so the last column is the second spin's cost
alone; the tables above are another box's. The densities are the SAD
guess's, as no time depends on them. A `≈` is an estimate, a line through
the first two coordinates or a time on one point in 16 scaled by the points,
of a call past 120 s on 1 thread; both of its times are.

NH2, multiplicity 2: 10064 points, nao = 24, naux = 116, 5 + 4 occupied orbitals, 3N = 9

| call | one density, ms on 1 / 4 threads | two spins | two over one, 1 thread |
|---|---:|---:|---:|
| J, `coulomb` | 0.0120 / 0.0121 | 0.0240 / 0.0241 | 2.00 |
| K, the rest of `jk` | 0.270 / 0.170 | 0.538 / 0.312 | 1.99 |
| E_xc and V_xc, `vxc` | 14.5 / 4.03 | 20.0 / 5.59 | 1.38 |
| one Fock build, the first three | 14.8 / 4.21 | 20.6 / 5.92 | 1.39 |
| the xc gradient, `gradient` | 21.5 / 6.25 | 29.3 / 8.46 | 1.36 |
| the kernel's partials, `KsKernel::new`, `UksKernel::new` | 11.7 / 3.57 | 18.3 / 4.86 | 1.57 |
| one kernel, `apply` | 11.6 / 3.33 | 15.9 / 4.62 | 1.38 |
| E_xc's second derivatives, `hessian_products` | 246 / 65.3 | 427 / 112 | 1.74 |
| V_xc's derivatives, `vxc_derivative` | 128 / 36.4 | 156 / 45.9 | 1.22 |

lattice, 24 atoms, charge 0, multiplicity 3: 86408 points, nao = 210, naux = 1022, 44 + 42 occupied orbitals, 3N = 72

| call | one density, ms on 1 / 4 threads | two spins | two over one, 1 thread |
|---|---:|---:|---:|
| J, `coulomb` | 37.8 / 37.0 | 73.5 / 71.8 | 1.94 |
| K, the rest of `jk` | 1178 / 287 | 2328 / 576 | 1.98 |
| E_xc and V_xc, `vxc` | 2756 / 726 | 4779 / 1254 | 1.73 |
| one Fock build, the first three | 3972 / 1050 | 7181 / 1901 | 1.81 |
| the xc gradient, `gradient` | 2863 / 745 | 3987 / 1047 | 1.39 |
| the kernel's partials, `KsKernel::new`, `UksKernel::new` | 724 / 189 | 879 / 217 | 1.21 |
| one kernel, `apply` | 2727 / 722 | 4796 / 1261 | 1.76 |
| E_xc's second derivatives, `hessian_products` | ≈ 312055 / 87252 | ≈ 463055 / 132605 | 1.48 |
| V_xc's derivatives, `vxc_derivative` | ≈ 317029 / 149455 | ≈ 307775 / 114093 | 0.97 |

The radical's whole SCF, seconds on 1 / 4 threads. The lattice's triplet was
not run: 47 builds, its closed shell's number, are 338 s on 1 thread, past the
same limit. Nor was its Hessian, for the 13.0 GB of the section above.

| molecule | level | points | Fock builds | E (hartree) | grid | fit | SCF, both in it | gradient |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NH2 | 1 | 10064 | 13 | −55.876669 | 0.000497 / 0.000430 | 0.0111 / 0.00370 | 0.313 / 0.0958 | 0.0849 / 0.0256 |
| NH2 | 3 | 33518 | 13 | −55.876681 | 0.00165 / 0.000828 | 0.0106 / 0.00365 | 1.05 / 0.280 | 0.153 / 0.0435 |

The Hessian of NH2 at level 1, 3N = 9; the kernel was called 131 times, the responses' products [12, 13, 12, 13, 13, 12, 13, 13, 12]:

| part | 1 thread (s) | 4 threads (s) |
|---|---:|---:|
| E_xc's second derivatives, `hessian_products` | 0.436 | 0.141 |
| V_xc's derivatives, `vxc_derivative` | 0.151 | 0.0435 |
| the kernel's partials, `UksKernel::new` | 0.0225 | 0.00591 |
| the rest at fixed densities, `uhf_hessian` up to its hook's term | 0.232 | 0.0731 |
| J and K's first derivatives and the 3N responses, the rest of `uhf_hessian` | 2.63 | 0.763 |
| of which the kernel, `UksKernel::apply` | 2.55 | 0.711 |
| the Hessian, all but the line above | 3.47 | 1.03 |

**A second spin costs less than a second calculation.** K and J double, and
so do V's product and φD, but one evaluation of the AOs, the grid and its
weight derivatives serves both spins. So a build is 1.39 times the closed
shell's on NH2, where the AO blocks weigh most, and 1.81 times on the
lattice, where the dense products do; a kernel call is 1.38 and 1.76 times,
the xc gradient 1.36 and 1.39. The host's two J are its own choice: they are
of one total density, and one contraction would do.

**V_xc's derivatives are not a like comparison**: the closed shell's
`vxc_derivative` forms its explicit, riding and weight matrices apart, three
sets of `3N`, and the two spins' forms their sum alone, one set a spin. That
is why two spins cost no more there.

**The `≈` rows are rough.** The line through one and two coordinates
magnifies their difference 71 times: the closed shell's
`hessian_products` comes to 312 s on 1 thread here and to 161 s in the
section above, on the other box, where the 4-thread times are 87 and 86 s.
Their ratio is not evidence of what a spin costs.

**The kernel is where a radical's Hessian goes too**: 73% of NH2's on 1
thread, 131 calls for its nine coordinates.

## The port plan

The move is a later milestone, run in the devcontainer. From the costs
above:

- **Into `fb-stamps`**: `lebedev`, `radial` and `atomic`, the stamp per
  (Z, level), beside the SAD stamps and the acCD shells it already keys by
  element. They depend on nothing but (Z, level), as the SAD stamps
  depend on (Z, basis). **Computed at run time, not baked under `data/`**:
  a stamp is a fraction of a millisecond (the whole 24-atom grid, three
  stamps and 86408 partition weights, is 0.17 s on one thread), where a
  3d element's SAD stamp is minutes; baking would add a regeneration rule
  and 10³ to 10⁵ points × 4 doubles per (Z, level) of data for nothing.
  The Lebedev orbit tables stay what they are, Rust source compiled in
  (`src/lebedev/tables.rs`, PySCF's literals), and the radial rule and the
  level and Bragg tables stay closed forms and constants. `tests/data/`'s
  goldens and `tools/grid/reference.py` move with them, as the stamps'
  reference.
- **With a future DFT step, on the GPU**: `becke`, `ssf`, `molecule`,
  `neighbours` and the three derivative modules, the partition and its
  derivatives, which depend on the geometry and are recomputed at every
  one. The partition is one independent evaluation per point, and so are
  its derivatives: a kernel over points, no reduction but the
  functional's sum.
- **What the kernel takes from here** (done in milestone 102, where the
  plan before it said the dense 3N storage must go): the neighbour list
  per point, in compressed rows (`fb_grid::neighbours`); the local layout,
  three values per listed nucleus, fused chunk by chunk into the
  functional's contraction so that no `points × 3N` array is formed
  (`fb_grid::response`); and the per-point routines of `becke_d1`,
  `becke_d2` and `becke_d3`, running products over a list's factors,
  O(n²) a point, as its reference, with `response`'s model functional its
  end-to-end check.
- **The neighbour search** goes through a cell list over the nuclei (done in
  milestone 130, #6528), its lists the ones testing every pair gives; a
  kernel takes the finished lists. **Still unscreened**: the model
  functional's density sums every Gaussian at every point (O(N) a point).
- **Locality at molecule scale is a later milestone.** On the molecules
  here the exact SSF lists are every nucleus (the section above), so the
  per-point cost grows as N^1.7 to N^2.0. #5491's measurement names the
  three ways to bound them: a screen at τ near a point's parent's own
  `P/ΣP` (about 1e-4 to 1e-3), which changes the weights by that much
  against PySCF's; molecules much wider than the reach of about 30 bohr,
  where the exact lists bound themselves; or a narrower switch than
  Treutler-adjusted SSF's. The first was measured in milestone 130 and is an
  option here, off by default (`MolecularGrid::screened`; "The neighbour
  lists", above): τ up to 1e-3 shortens the mean list and bounds no longest
  one, and at 1e-4 it makes the energy too rough for a gradient, by 1.7e-4 to
  8.8e-4 hartree/bohr. A step should not take it as it is; a cutoff that
  switches smoothly at τ is not written.
- **The real functional (milestone 106), with the DFT step, on the
  GPU.** Each module goes where the partition goes, into the DFT step's
  kernel library and its binding crate, and stays here, or beside the
  binding crate's tests, as the host reference each kernel is checked
  against, its goldens (`tests/data/`'s `xc` and `ks` files, and
  `tools/grid/reference_xc.py` and `reference_ks.py`) moving with it:
  - `xc` (`lda`, `pbe`, `b88`, `lyp`): device functions, one evaluation per point in
    the kernel that already walks the points. It costs 0.1 to 0.4 µs a
    point on the host at any size (the timings above), nothing beside the
    products. The second partials are here (`Functional::eval2`), and so are
    both orders of two spin densities (`eval_spin`, `eval_spin2`; "Two
    spins", below), and one density's third partials (`Functional::eval3`),
    checked against libxc's ladder (`tests/xc_*.rs`) as the first two orders
    are.
  - `ao`: a kernel over a block of points and the basis's shells,
    writing the block in this module's layout from `fb-basis`'s shells
    and `SolidHarmonics::through`, as the host does. It never forms the
    whole grid's block: dense at 144 atoms in cc-pVDZ that is 5.16 GB of
    values, 20.65 GB with ∇φ (a GGA's E_xc) and 51.62 GB with ∇∇φ (a
    GGA's gradient), so it goes block by block, as `ks::vxc` and
    `ks_gradient::gradient` go chunk by chunk here. **It takes the mask**
    (`Ao::screen`; "The AO mask", above), a per-block list of the shells that
    can exceed a cutoff there, so that the products below cost the surviving
    AOs and not every one: at 144 atoms 50.6% of the AO values are
    below 1e-15 in `|φ|` and 64.9% below 1e-10 (22.2% and 33.7% at 24
    atoms), and the share grows with the molecule.
  - `ks_density` and `ks`: φD and V's `φᵀB` are block GEMMs through
    `GpuResources::gemm`, `(n × nao)(nao × nao)` and `(nao × n)(n ×
    nao)`, with the per-point contractions (ρ, ∇ρ, B) a small kernel.
    Dense they are 96% of a point's E_xc and V_xc at 144 atoms (344 and
    697 of 1083 µs for `lda,vwn`), `n nao²` a block, so the whole grid
    goes as N³ until the mask above cuts them to the surviving AOs'
    `n nao_kept²`. The host sums V's chunks in point order so that it does
    not depend on the thread count; a device GEMM's order is the
    library's, so the port's checks take a rounding bar where these take
    bit-equality.
  - `ks_gradient`: the same blocks through one derivative more, `y D` one
    more GEMM for a GGA, the per-AO pass a kernel reducing each block's
    `−2 w t_μk` onto the atoms (`6N` values a block), and the weight term
    `response::weight_term`'s kernel at `e`. The weight term is 287 of
    629 µs a point for `lda,vwn` at 144 atoms, the dense lists' cost (the
    neighbour lists' section), so the locality milestone above bounds it
    as it bounds the model's.
  - `ks_kernel`: `ks`'s two GEMMs at a trial density, and a per-point
    contraction between them over what it holds from the ground state, one
    double a point for an LDA and seven for a GGA. Nothing held grows with
    `nao`. The host evaluates the AO block again at every call; a solver
    that steps many right-hand sides together, as
    `cphf::solve_right_hand_sides` does its 3N, should hand the kernel all
    their densities at once, so that each block's AOs are evaluated once a
    sweep. That entry is not written here.
  - `ks_hessian`: many directions over one evaluation of a block's AOs
    (through the second derivatives for an LDA, the third for a GGA), φD,
    the functional, the lists and dW. A direction then costs its own
    products with D, one for an LDA and two for a GGA, and `dW[b]`. Along
    one nucleus's coordinate `φ[b]` is zero outside that nucleus's AOs, but
    for the points riding on it, so those GEMMs take `nao_C` columns.
  - `vxc_derivative`: V's contraction at each coordinate's change, and the
    AOs' own change as one matrix per axis and parent. **Its result is the
    size to plan for**: `3N nao²` doubles, 25 MB on the 24-atom lattice and
    5.4 GB at 144 atoms, and three times that here, where the explicit,
    riding and weight terms are held apart. A step needs their sum alone,
    a nucleus at a time, each `∂V/∂R` projected onto the occupied-virtual
    block of the right-hand side as it is made.
- **What a DFT step takes from the SCF (milestone 116).** The AOs, the
  density from a density matrix, the SCF and its gradient are done here, on
  the host, and their goldens (`tests/data/`'s `ks_scf` files,
  `tools/grid/reference_ks_scf.py`) are the step's:
  - **the hook's shape**: one call a Fock build, `D -> (V_xc[D], E_xc[D])`,
    and one a gradient, `∂E_xc/∂R` at the converged D held fixed
    (`fb_host_scf::hook`). The SCF needs nothing else of the functional, and
    `W = ½ D F D` over the full F carries V_xc into the overlap term;
  - **the exchange fraction**: x of `F = h + J − (x/2) K + V_xc`
    (`Options::exchange`), from `Functional::exact_exchange`, in the energy
    and the gradient alike, with no K built at 0;
  - **the AO blocks are recomputed at every build**, about half of a build
    on the three molecules and 14% of one at 24 atoms (the timings above).
    Keeping them trades that for `n nao` values a component over the whole
    grid, so it is a choice for small molecules only.
- **What it takes from the response and the Hessian (milestone 119)**, done
  here on the host, their goldens `tests/data/`'s `ks_response` files and
  `tools/grid/reference_ks_response.py`:
  - **the kernel's shape**: one call a product of the orbital Hessian,
    `δD -> f_xc[δD]` (`fb_host_scf::cphf::Kernel`), beside J and the
    exchange at the SCF's fraction. The polarizability, the excitations and
    the Hessian's response all take that one call;
  - **the Hessian's shape**: one call at the converged D, returning
    `∂²E_xc/∂R∂R'` at D fixed and the 3N matrices `∂V_xc/∂R`
    (`fb_host_scf::hook::HessianHook`), and the kernel. `∂V_xc/∂R` joins the
    Fock matrix's derivative in the right-hand sides, and nothing else of
    the functional is needed;
  - **the responses are where the time goes**: the 3N coupled-perturbed
    solves and their right-hand sides are 71% of formaldehyde's Hessian on 1 thread (the
    timings above), so the kernel call is what to make fast;
  - **the grid's response belongs in it**. Without it a Hessian is neither
    translation invariant nor the derivative of the gradient, and at level 1
    it moves frequencies by up to 44.8 cm⁻¹ ("What the grid's response is
    worth", above). At level 3 that is 1.2 cm⁻¹ or less.
- **What a step takes for two spins (milestone 126)**, done here on the host
  module by module beside the closed shell's (`uks`, `uks_kernel`,
  `uks_gradient`, `uks_hessian`, `uks_vxc_derivative`, `uks_scf`,
  `uks_excitations`), their goldens `tests/data/`'s `uks` and `xc_spin` files
  with `tools/grid/reference_uks.py`:
  - **once, whatever the spins**: the grid, its weights, neighbour lists and
    weight derivatives, a block's AOs, and the gradient's and the Hessian's
    weight terms, which take the total `e`; and J, of the total density. (`fb_host_scf::uhf` forms a
    hybrid's J a spin at a time, a second contraction a step need not make);
  - **twice**: φD and V's `φᵀB`, one GEMM pair a spin over one AO block, K,
    each Fock matrix's diagonalization, a direction's products with D in the
    Hessian, and `∂V/∂R`, two sets of `3N nao²` doubles, so a step should
    fold each into its right-hand side as it is made, as above;
  - **more than twice, at a point only**: the functional is one call at five
    variables, three second partials for an LDA and fifteen for a GGA where
    one density has one and three; the kernel holds 3 and 24 doubles a point
    where the closed shell's holds 1 and 7. Neither grows with `nao`;
  - **the shapes**: every hook and kernel takes and returns a pair
    (`fb_host_scf::hook`'s `SpinHook`, `SpinGradientHook`,
    `SpinHessianHook`, `ucphf`'s `SpinKernel`), and the coupled-perturbed
    equations are one system over both spins' occupied-virtual blocks, not
    two: J and `f_xc` couple them, so a coordinate is still one right-hand
    side;
  - **a closed shell's triplets** take `uks_kernel` at `(D/2, D/2)` and
    opposite trial densities, and no J: no kernel of their own.
- **What a step takes of the cubic (milestone 130)**, done here on the host
  for a closed shell; its goldens are `tests/data/ks_cubic.json` and
  `host_scf`'s `reference/data/rhf_cubic/`, both written by
  `grid_ks_cubic_reference`:
  - **the shape**: `(a, b) -> 3N` values, by the 2n + 1 rule over the 3N
    first-order responses the Hessian already solves, so no second-order
    coupled-perturbed solve (`fb_host_scf::rhf_cubic`);
  - **the hook** (`fb_host_scf::hook::CubicHook`) is one call at the converged
    D, returning `∂³E_xc/∂R∂a∂b`, the 3N matrices `∂V_xc/∂R` the Hessian also
    takes, and one matrix `∂²V_xc/∂a∂b`; `∂/∂R Σ δ ∂V_xc/∂a` for a change δ of
    D; and the kernel with its derivatives by D (`KsKernel::apply2`) and by
    the nuclei, as a matrix along one direction and as a gradient
    (`ks_kernel::derivative`, `ks_kernel::gradient`);
  - **`∂V_xc/∂R` stays the size to plan for**: everything the cubic adds is
    one matrix or 3N values a direction pair;
  - **the fields**: the third partials at a point, the AOs through their
    fourth derivatives for a GGA, and `becke_d3` fused over the lists, as
    `response::cubic_times` fuses it. The sums are the gradient's own with
    each factor carried beside its derivatives along the two directions
    (`ks_cubic`, `vxc_derivative::second`,
    `ks_hessian::hessian_times_density`), one body for all of them, so a
    kernel library needs one such walk and not three.
- **What it takes of an excited state's gradient (milestone 130)**, done here
  for a closed shell's singlets, TDA and TDDFT (`ks_excitations`), its
  references PySCF's (`tests/common/ks_excited.rs`):
  - **one more coupled-perturbed solve**, the Z-vector, a single right-hand
    side whatever the number of nuclei, with the same kernel call;
  - **the kernel's derivatives again, the cubic's**: `KsKernel::apply2` at the
    transition density twice, for the right-hand side, and
    `ks_kernel::gradient` at it; and `vxc_derivative` contracted with the
    relaxed density. The third partials enter through both;
  - **J and K between two different densities**
    (`fb_host_scf::jk_derivative::jk_gradient_pair`), and an exchange of the
    transition density, which is not symmetric;
  - **D3** is a function of the nuclei alone (`dispersion`), no kernel and no
    grid: host work beside a step's energy and gradient.
- **What it takes of the attenuated integrals (milestone 130)**: a
  range-separated hybrid adds `−(β/2) K_lr` to F, K over `erf(ω r)/r`:
  - **the operator is a parameter of the integrals** and of the fit's metric
    (`fb_host_scf::three_center::Operator`), for the values and, in the
    gradient, their first derivatives, so a step's three-centre and
    two-centre kernels owe it as an argument of the Boys function;
  - **a second fitted tensor**, `Fit::with_operator`'s, beside the Coulomb
    one, and a second K over it;
  - **its metric has no Cholesky factor**: the fitting functions tighter than
    ω are alike under it. The fit keeps the eigenvectors above 1e-7, PySCF's
    floor, and has to keep that floor to agree with it;
  - the functional's part is a closed-shell exchange times a factor of the
    point (`xc::cam_b3lyp::attenuate`), no new input.
- **What it takes for a meta-GGA (milestone 130)**: τ at a point and `vtau`,
  so ∇φD where a GGA has φD alone, three more products a block in V, and
  `∇∇φ (∇φD)` in the gradient (`ks_density::chunk`, `ks`, `ks_gradient`).
- **What it takes of the masks (milestone 130)**: each block's surviving AOs
  and D's submatrix over them, the products otherwise unchanged, and V's
  block scattered back. The host's blocks are consecutive points of one
  atom's shells, which reach most of the neighbours; compact blocks of points
  (PySCF's `arg_group_grids`) are what the mask still wants.
  A masked `ks::vxc` point costs N^1.52 (`lda,vwn`) and N^1.60 (`pbe,pbe`)
  from 24 to 144 atoms, a dense one N^1.83 and N^1.89; at 144 atoms a chunk
  still keeps 840 of 1251 AOs ("The same calls under the AO mask").
- **Still owed**, each a later milestone's:
  - the open shell's cubic: the third partials of two spin densities, and
    `uks_*` siblings of the cubic's pieces;
  - the triplets' and the open shells' excited-state gradients;
  - the kernels of TPSS, r2SCAN, CAM-B3LYP and wB97X: their second partials,
    τ's response and `K_lr` in the response, without which they have no
    polarizability, excitation or Hessian;
  - D3's three-body term (the two-body energy and gradient are here,
    `dispersion`), and D3's second derivatives, without which the Hessian and
    the cubic refuse it.
