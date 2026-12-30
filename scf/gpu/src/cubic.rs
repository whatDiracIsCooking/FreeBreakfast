//! The closed-shell DF-RHF cubic force constants' bodies that are not the
//! ERI manager's (`docs/cubic.md`, "The four groups", "The passes",
//! "Steps").
//!
//! They are the one-electron part, E3's and E2's terms on the host
//! ([`one_electron`], at the layout [`one_electron_tenants`]); the
//! width of `df_cubic`'s run ([`fit_width`], each width's bytes
//! [`fit_bytes`]), whose body is [`EriManager::rhf_cubic_fit`]; the
//! widths of `cubic_response`'s run ([`response_widths`], each width's
//! bytes [`response_bytes`]), whose body is
//! [`EriManager::rhf_cubic_response`]; and the `cubic` step's sum and
//! transform ([`sum_groups`], [`normal_modes`] at the layout
//! [`normal_modes_tenants`], [`reduced_constant`]). Each term is
//! `(3 n_atom)³` in hartree/bohr³ at `(x 3 n_atom + y) 3 n_atom + z`,
//! `x = 3 A + k`, in the atoms' order.
//!
//! `fb-steps`' `one_electron_cubic`, `df_cubic`, `cubic_response` and
//! `cubic` steps are the wrappers (`docs/step.md`, "The step's side and
//! the method crate's"): their tables, budgets, limits, log lines, records
//! and files are their own.
//!
//! **The fit's width** is the widest run, at most `3 n_atom` coordinates,
//! whose caller's buffers on gpu0 ([`EriManager::cubic_first_order_work`],
//! the pair's `C^z`, `c^z` transposed and the row-dots, and X) fit beside
//! the call's least ([`EriManager::cubic_first_order_least`]) within the
//! caller's limit. A width changes only which coordinates share a
//! derivative transform or a pass, and a coordinate's slices then only by
//! the order of the kernels' atomic adds.
//!
//! **The tensor** is the four groups' sum `E^xyz = ∂³E / ∂x ∂y ∂z`, its
//! largest asymmetry under a permutation of its indices, which
//! symmetrizing discards, its symmetrized form, each orbit's mean, and its
//! largest sum over the atoms on an index, the translational sum rule's
//! residual. Then the cubic force constants in the Hessian's normal modes,
//!
//! ```text
//! Φ_ijk = Σ_xyz L_xi L_yj L_zk E^xyz,   L = M^(−1/2) V
//! ```
//!
//! over the internal modes of the Hessian's harmonic analysis, in
//! hartree/(bohr³ Da^(3/2)): one transform on gpu0, three gemms over the
//! tensor, a contraction an index; and, in the modes' reduced
//! (dimensionless) coordinates `q_i = √ω_i Q_i`, `φ_ijk = Φ_ijk /
//! √(|ω_i ω_j ω_k|)` in cm⁻¹ ([`reduced_constant`]), ω in atomic units
//! (`V = ½ Σ ω_i q_i² + ⅙ Σ φ_ijk q_i q_j q_k`, the convention of the
//! VPT2 literature). An imaginary mode enters by its modulus.
//!
//! **E3** is the host functions' own output at the SCF's D and the
//! gradient's `W = 2 C_occ diag(ε_occ) C_occᵀ`
//! ([`energy_weighted_density`]), each
//! written straight into its output slab: d³T and d³V contracted with D
//! ([`kinetic_cubic_into`], [`potential_en_cubic_into`]), d³S with W
//! ([`overlap_cubic_into`]), its sign applied, and d³V_nn
//! ([`nuclear_repulsion_cubic_into`]).
//!
//! **E2** is `hessian_shell`'s second-derivative store contracted at the
//! first-order weights, in the AO basis `C D^z Cᵀ = 2 (Y C_oᵀ + C_o Yᵀ)`,
//! `Y = C U^z_{:,o}`, and `C W^z Cᵀ = Ȳ C_oᵀ + C_o Ȳᵀ`, `Ȳ = C B̄^z_{:,o}`,
//! formed on the host from `hessian_response`'s U^x, S^x and `F^[x]`
//! (`docs/cubic.md`, "The first-order quantities"): `U^z_ai` the CPHF's,
//! `U^z_ji = −½ S^z_ji`, and `B̄^z_pi = F^[z]_pi + (ε_p + ε_i) U^z_pi −
//! ε_i S^z_pi`. They are formed a run of coordinates at a time into the
//! pinned scratch, and the store is contracted with the whole run in one
//! walk ([`HessianLayout::contract_invariant`]'s "A run of weights a
//! walk"), coordinate z's Hessian `⟨D^z, h^xy⟩` into slice z, the
//! `(3 n_atom)²` values at `z (3 n_atom)²`. After the last run each term
//! is summed over the three ways to split `(x, y, z)` into a pair and a
//! single, in place ([`sum_splits`]), `T_zxy + T_xyz + T_yxz` written to
//! every permutation of the triple: E2's terms are the page's, symmetric
//! by construction.
//!
//! **Past the host cap**, where the caller holds no second-derivative
//! store and hands runs of atoms instead, each run's S, T and V are built
//! in turn into one run's space of the pinned scratch and contracted with
//! the run of weights before the next: the same terms, each coordinate's
//! Hessian bitwise (the layout's "A run at a time"), the store built once
//! a run of weights.
//!
//! **The widths** of `cubic_response`'s run: the run the widest, at most
//! every atom, and at it the block of left factors the widest, at most
//! every one, whose buffers on gpu0 fit beside the least of the calls a
//! run makes within the caller's limit. The run is widened first, at a
//! block of one and `B^[z]` an atom at a time: a run half-transforms B by
//! every left factor again, a block only makes fewer passes. Then the
//! block, and last the slab of `B^[z]`, at most the run, since a narrower
//! slab only walks the derivative integrals' cells again.

pub(crate) mod density;
mod fit;
mod tensor;

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::{Molecule, nuclear_repulsion_cubic_into};
use fb_core::le;
use fb_core::primitives::chunk_ranges;
use fb_core_gpu::budget::{Layout, Lease, Span, widest};
use fb_core_gpu::scope;
use fb_integrals::df_eri::{CubicResponseSpans, EriDims, EriManager, sum_splits};
use fb_integrals_host::hessian_store::HessianLayout;
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::s_overlap_cubic::overlap_cubic_into;
use fb_integrals_host::t_kinetic_cubic::kinetic_cubic_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_cubic::potential_en_cubic_into;
pub use fit::{fit_bytes, fit_width};
pub use tensor::{normal_modes, normal_modes_tenants, reduced_constant, sum_groups};

use crate::{Dims, GPU0, energy_weighted_density};

/// [`one_electron`]'s pinned scratch, in its layout's order.
///
/// W, `n²`; a
/// run of `width` coordinates' D^z and W^z, `width n²` each; `U^z_{:,o}`,
/// `B̄^z_{:,o}`, Y and Ȳ, `n n_occ` each; then, with `runs`, the largest
/// of their S and V runs ([`HessianLayout::invariant_run`],
/// [`HessianLayout::potential_run`]), its last span. The caller declares
/// the layout's bytes; [`one_electron`] carves the spans again.
#[must_use]
pub fn one_electron_tenants(
    dims: Dims,
    width: usize,
    layout: &HessianLayout,
    runs: &[Range<usize>],
) -> (Layout, [Span<f64>; 8]) {
    let Dims { n, o: n_occ } = dims;
    let space = runs
        .iter()
        .map(|atoms| {
            let st = layout.invariant_run(atoms.clone()).len();
            st.max(layout.potential_run(atoms.clone()).len())
        })
        .max()
        .unwrap_or(0);
    let mut l = Layout::new();
    let w = l.span(n * n);
    let d_run = l.span(width * n * n);
    let w_run = l.span(width * n * n);
    let u = l.span(n * n_occ);
    let b = l.span(n * n_occ);
    let y = l.span(n * n_occ);
    let y_bar = l.span(n * n_occ);
    let run = l.span(space);
    (l, [w, d_run, w_run, u, b, y, y_bar, run])
}

/// The molecule [`one_electron`] differentiates, and the pool it runs on.
#[derive(Clone, Copy)]
pub struct Host<'a> {
    /// The orbital basis.
    pub basis: &'a BasisSet,
    /// The molecule.
    pub molecule: &'a Molecule,
    /// Its atoms.
    pub n_atom: usize,
    /// The host pool.
    pub pool: &'a HostPool,
}

/// The SCF's orbitals, each matrix `n × n` column-major, the occupied
/// orbitals first.
#[derive(Clone, Copy)]
pub struct Scf<'a> {
    /// The AOs and the occupied orbitals.
    pub dims: Dims,
    /// C.
    pub c: &'a [f64],
    /// ε.
    pub epsilon: &'a [f64],
    /// D.
    pub d: &'a [f64],
}

/// The first-order quantities, a coordinate after the other.
#[derive(Clone, Copy)]
pub struct FirstOrder<'a> {
    /// The CPHF's U^x, `n_vir × n_occ` a coordinate.
    pub u_x: &'a [f64],
    /// S^x, `n²` a coordinate.
    pub s_x: &'a [f64],
    /// `F^[x]`, `n²` a coordinate.
    pub f_x: &'a [f64],
}

/// Where the second derivatives come from.
#[derive(Clone, Copy)]
pub struct SecondDerivatives<'a> {
    /// The store's layout.
    pub layout: &'a HessianLayout,
    /// The runs of atoms each built in turn (the module doc's "Past the
    /// host cap"), where the caller holds no store.
    pub runs: Option<&'a [Range<usize>]>,
    /// T, V and S whole in `layout`'s order; unread with `runs`.
    pub store: [&'a [f64]; 3],
}

/// Where [`one_electron`]'s terms go, `(3 n_atom)³` each.
pub struct Terms<'a, 'b> {
    /// E3's `Σ D d³T`, `Σ D d³V`, `−Σ W d³S` and `d³V_nn`.
    pub third: &'a mut [&'b mut [f64]; 4],
    /// E2's `Σ_(xy|z) ⟨D^z, T^xy⟩`, `Σ_(xy|z) ⟨D^z, V^xy⟩` and
    /// `−Σ_(xy|z) ⟨W^z, S^xy⟩`.
    pub second: &'a mut [&'b mut [f64]; 3],
}

/// The one-electron part of the cubic (the module doc's "E3", "E2"), on
/// the host pool.
///
/// E3's and E2's terms go into `into`, from the SCF's C, ε and D, the
/// CPHF's U^x and the first-order S^x and `F^[x]`. The weights are formed
/// `width` coordinates a run into the pinned scratch at
/// [`one_electron_tenants`]; the second derivatives are `second`'s store,
/// or each of its runs of atoms built in turn.
#[debug_requires(
    le!(scf.dims.n * scf.dims.n, scf.c.len())
        && le!(scf.dims.n, scf.epsilon.len())
        && le!(scf.dims.o, scf.dims.n),
    "C and ε hold n orbitals, the occupied among them"
)]
#[debug_requires(
    le!(scf.dims.n * scf.dims.n * 3 * host.n_atom, first.s_x.len())
        && le!(scf.dims.n * scf.dims.n * 3 * host.n_atom, first.f_x.len()),
    "S^x and F^[x] hold every coordinate"
)]
#[debug_requires(le!(1, width), "a run holds a coordinate")]
pub fn one_electron(
    scratch: &Lease<'_>,
    width: usize,
    host: Host<'_>,
    scf: Scf<'_>,
    first: FirstOrder<'_>,
    second: SecondDerivatives<'_>,
    into: Terms<'_, '_>,
) {
    let (basis, molecule, n_atom, pool) = (host.basis, host.molecule, host.n_atom, host.pool);
    let (Dims { n, o: n_occ }, c, epsilon, d) = (scf.dims, scf.c, scf.epsilon, scf.d);
    let FirstOrder { u_x, s_x, f_x } = first;
    let (layout, runs, store) = (second.layout, second.runs, second.store);
    let Terms { third, second } = into;
    let x3 = 3 * n_atom;
    let [kinetic_store, potential_store, overlap_store] = store;
    let (_, [w, d_run, w_run, u, b, y, y_bar, space]) =
        one_electron_tenants(scf.dims, width, layout, runs.unwrap_or_default());
    let [mut w, mut d_run, mut w_run] = [w, d_run, w_run].map(|s| scratch.pinned(GPU0, s));
    let [mut u, mut b, mut y, mut y_bar] = [u, b, y, y_bar].map(|s| scratch.pinned(GPU0, s));
    let mut space = scratch.pinned(GPU0, space);
    let charges = point_charges(molecule);

    energy_weighted_density(n, n_occ, c, epsilon, &mut w);
    {
        let _third = scope!(info, "third derivatives");
        let [kinetic, potential, overlap, nuclear] = third;
        pool.install(|| {
            kinetic_cubic_into(basis, d, kinetic);
            potential_en_cubic_into(basis, &charges, d, potential);
            overlap_cubic_into(basis, &w, overlap);
            nuclear_repulsion_cubic_into(molecule, nuclear);
        });
        for o in overlap.iter_mut() {
            *o = -*o;
        }
    }

    let _second = scope!(info, "second derivatives at first-order weights");
    for term in second.iter_mut() {
        term.fill(0.0);
    }
    let n_vir = n - n_occ;
    for zs in chunk_ranges(0..x3, width) {
        let k = zs.len();
        for (j, z) in zs.clone().enumerate() {
            let sz = &s_x[z * n * n..][..n * n];
            let fz = &f_x[z * n * n..][..n * n];
            let uz = &u_x[z * n_vir * n_occ..][..n_vir * n_occ];
            // U^z's and B̄^z's occupied columns, every row p.
            for i in 0..n_occ {
                let ei = epsilon[i];
                for p in 0..n {
                    let ep = epsilon[p];
                    let upi = if p < n_occ {
                        -0.5 * sz[p + n * i]
                    } else {
                        uz[p - n_occ + n_vir * i]
                    };
                    u[p + n * i] = upi;
                    b[p + n * i] = fz[p + n * i] + (ep + ei) * upi - ei * sz[p + n * i];
                }
            }
            rotate(n, n_occ, c, &u, &mut y);
            rotate(n, n_occ, c, &b, &mut y_bar);
            symmetric_product(n, n_occ, 2.0, &y, c, &mut d_run[j * n * n..][..n * n]);
            symmetric_product(n, n_occ, 1.0, &y_bar, c, &mut w_run[j * n * n..][..n * n]);
        }
        let (d_z, w_z) = (&d_run[..k * n * n], &w_run[..k * n * n]);
        let slices = zs.start * x3 * x3..zs.end * x3 * x3;
        let [kinetic, potential, overlap] = second;
        let (kinetic, potential, overlap) = (
            &mut kinetic[slices.clone()],
            &mut potential[slices.clone()],
            &mut overlap[slices],
        );
        if let Some(runs) = runs {
            for atoms in runs {
                let (st, v) = (
                    layout.invariant_run(atoms.clone()).len(),
                    layout.potential_run(atoms.clone()).len(),
                );
                pool.install(|| {
                    let x = &mut space[..st];
                    layout.kinetic_into(basis, atoms.clone(), x);
                    layout.contract_invariant(x, atoms.clone(), d_z, kinetic);
                    layout.overlap_into(basis, atoms.clone(), x);
                    layout.contract_invariant(x, atoms.clone(), w_z, overlap);
                    let x = &mut space[..v];
                    layout.potential_en_into(basis, &charges, atoms.clone(), x);
                    layout.contract_potential_en(x, atoms.clone(), d_z, potential);
                });
            }
        } else {
            let every = 0..n_atom;
            pool.install(|| {
                layout.contract_invariant(kinetic_store, every.clone(), d_z, kinetic);
                layout.contract_potential_en(potential_store, every.clone(), d_z, potential);
                layout.contract_invariant(overlap_store, every, w_z, overlap);
            });
        }
    }
    for o in second[2].iter_mut() {
        *o = -*o;
    }
    for term in second.iter_mut() {
        sum_splits(x3, term);
    }
}

/// `C A` into `y`, `n × n_occ` column-major, `c` the `n × n` orbitals and
/// `a` an `n × n_occ` MO block, column-major.
fn rotate(n: usize, n_occ: usize, c: &[f64], a: &[f64], y: &mut [f64]) {
    y.fill(0.0);
    for i in 0..n_occ {
        let yi = &mut y[n * i..][..n];
        for p in 0..n {
            let api = a[p + n * i];
            for (to, cp) in yi.iter_mut().zip(&c[n * p..][..n]) {
                *to = cp.mul_add(api, *to);
            }
        }
    }
}

/// `scale (Y C_oᵀ + C_o Yᵀ)` into `m`, `n × n` column-major, exactly
/// symmetric, Y `n × n_occ` and `c` the `n × n` orbitals, the occupied
/// first.
fn symmetric_product(n: usize, n_occ: usize, scale: f64, y: &[f64], c: &[f64], m: &mut [f64]) {
    m.fill(0.0);
    for i in 0..n_occ {
        let (yi, ci) = (&y[n * i..][..n], &c[n * i..][..n]);
        for q in 0..n {
            let (yq, cq) = (yi[q], ci[q]);
            for ((to, yp), cp) in m[n * q..][..n].iter_mut().zip(yi).zip(ci) {
                *to += yp * cq + cp * yq;
            }
        }
    }
    for v in m.iter_mut() {
        *v *= scale;
    }
}

/// `cubic_response`'s widths (the module doc's "The widths").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Widths {
    /// The atoms a run.
    pub s: usize,
    /// The left factors a block.
    pub b: usize,
    /// The atoms of `B^[z]` a slab.
    pub a: usize,
}

/// `cubic_response`'s widths within `limit` bytes (the module doc's "The
/// widths"), each the [`widest`].
///
/// They are the most atoms a run,
/// `s`, from one to `n_atom`, at a block of one left factor and `B^[z]` an
/// atom at a time; at it the most left factors a block, `b`, at most
/// `3 n_atom`; then the most atoms of `B^[z]` a slab, `a`, at most `s`;
/// each with every BLAS extent a 32-bit index and its
/// [`response_bytes`], the device's alone, within `limit`. All zero
/// when a run of one atom at a block of one does not fit.
#[must_use]
pub fn response_widths(
    dims: &EriDims,
    aux: &BasisSet,
    n_atom: usize,
    n_occ: usize,
    limit: u64,
) -> Widths {
    let bytes = |(s, b, a)| {
        let device = response_bytes(dims, aux, n_atom, n_occ, Widths { s, b, a });
        (usize::try_from(device).unwrap_or(usize::MAX), 0)
    };
    let fit = |s, b| extents_fit(dims, n_atom, n_occ, s, b);
    let atoms: Vec<usize> = (1..=n_atom).filter(|&s| fit(s, 1)).collect();
    let Some(s) = widest(&atoms, (limit, limit), |s| bytes((s, 1, 1))) else {
        return Widths::default();
    };
    let blocks: Vec<usize> = (1..=3 * n_atom).filter(|&b| fit(s, b)).collect();
    let b = widest(&blocks, (limit, limit), |b| bytes((s, b, 1))).unwrap_or(0);
    let a = widest(&Vec::from_iter(1..=s), (limit, limit), |a| bytes((s, b, a))).unwrap_or(0);
    Widths { s, b, a }
}

/// The bytes a `cubic_response` run at `widths` is sized within.
///
/// They are its own buffers on gpu0 ([`CubicResponseSpans::own`]) beside
/// the least of the calls a run makes of the ERI buffer
/// ([`EriManager::rhf_cubic_response_least`]).
#[must_use]
pub fn response_bytes(
    dims: &EriDims,
    aux: &BasisSet,
    n_atom: usize,
    n_occ: usize,
    widths: Widths,
) -> u64 {
    let Widths { s, b, a } = widths;
    let least = EriManager::rhf_cubic_response_least(dims, aux, n_occ, (s, b)).0;
    let own = CubicResponseSpans::new(dims, (n_atom, n_occ), (s, b, a)).own();
    (least + own) as u64
}

/// Every BLAS extent of `cubic_response`'s run over `n_atom` atoms and `o`
/// occupied orbitals, at runs of `s` atoms and blocks of `b` left factors,
/// each an i32.
fn extents_fit(dims: &EriDims, n_atom: usize, o: usize, s: usize, b: usize) -> bool {
    let (n, q, x) = (dims.n_ao, dims.n_aux, 3 * n_atom);
    let w = 3 * s;
    [
        q.checked_mul(o * o).and_then(|v| v.checked_mul(w)),
        n.checked_mul(o * w).and_then(|v| v.checked_mul(b)),
        n.checked_mul(o).and_then(|v| v.checked_mul(x)),
        n.checked_mul(n).and_then(|v| v.checked_mul(w)),
        x.checked_mul(x).and_then(|v| v.checked_mul(x)),
        n.checked_mul(o).and_then(|v| v.checked_mul(w)),
    ]
    .into_iter()
    .all(|e| e.is_some_and(|e| i32::try_from(e).is_ok()))
}
