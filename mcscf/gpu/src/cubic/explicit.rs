//! The cubic's explicit pass, k = 3's (`docs/casscf_cubic.md`, "Steps"):
//! the third-derivative integrals contracted at a CASSCF gradient's
//! density `d = (D, Γ, ω)`, every fitted coefficient held fixed,
//!
//! ```text
//! ⟨I^(xyz), d⟩ = ⟨D, h^xyz⟩ + ω V_nn^xyz + Σ_P ⟨Γ_P, T_P^xyz⟩ + ⟨W, M^xyz⟩
//! ```
//!
//! h = T + V the one-electron integrals, T_P the three-centre `(mn|P)`
//! and M the metric `(P|Q)`. Γ is the gradient's store and Coulomb pairs
//! as [`crate::hessian_explicit`] hands them to [`EriManager::hessian`]
//! (`docs/casscf_gradient.md`, "The store and the pairs"), here to
//! [`EriManager::cubic`]; W is the fit's metric weight
//! [`crate::gradient::build`] leaves, and D its AO density. So the tensor
//! is the derivative along z of the Hessian's direct pass, its terms but
//! the cross terms, at the same fixed d. The overlap's `−⟨W_S, S^xyz⟩`
//! and the derivative of the store along the fit are not its.
//!
//! The terms, each written into the caller's work then added: the
//! manager's pass into `into` first, then on the host pool
//! [`kinetic_cubic_into`] and [`potential_en_cubic_into`] at D,
//! [`nuclear_repulsion_cubic_into`] at ω and [`metric_cubic_into`] at W.
//!
//! **The store along the fit**, [`Tenants::fit`]: the second line of eq.
//! skel3 (`docs/casscf_cubic.md`, "The fit"), the fit's own 2n + 1 over
//! the first-order fits `c^x = L⁻ᵀ r^x`,
//!
//! ```text
//! Σ_(xy|z) [ Σ_P ⟨Γ^(z)_P, T_P^xy⟩ + ⟨W^(z), M^xy⟩ + ⟨W^(x,y), M^z⟩ ]
//! ```
//!
//! added onto the tensor, so [`build`] and it are the whole two-electron
//! `½ Σ Γ (pq|kl)^(xyz)` at fixed orbitals. On gpu0: the fitted pairs `c
//! = L⁻ᵀ B` over (C_occ, C_occ), and every coordinate's r^x by
//! [`EriManager::transform_derivative`] moved to the r gauge as the
//! Hessian's active block is ([`crate::hessian_explicit`], "The
//! gauges"), one more trsm to c^x. On the host, each c^x's store Γ^(z) in
//! the gradient's table (`fb_mcscf::gradient`, "The store") and its two
//! Coulomb pairs `(ω d_c^z + d_a^z, D_c)` and `(d_c^z, D_a)`, `d^z` the
//! pairs' traces against D_c and D_a; and `S^z`, the store at twice its
//! slab, as the fit's weight `sym(store cᵀ) = −½ Σ Γ c c` reads it, with
//! the pairs folded in, so that `Σ Γ_pqkl a_pq b_kl = Σ S(a)_P,kl b_P,kl`
//! (at a = c^x and b = M c^y the Hessian's cross terms). Then
//!
//! - `Σ_P ⟨Γ^(z)_P, T_P^xy⟩` by [`EriManager::hessian_run`] over the run
//!   of stores, one density a coordinate z;
//! - `W^(z) = −½ (X^z + X^zᵀ)`, `X^z = S^z cᵀ` by one strided-batched
//!   gemm, and [`metric_second_into`] over the run;
//! - `⟨W^(x,y), M^z⟩ = −Σ_(P on A) (⟨S^x_P, (M¹_k c^y)_P⟩ + ⟨(M¹_k
//!   S^x)_P, c^y_P⟩)`, z = 3 A + k, by M¹'s rows on the atom alone: both
//!   blocks transposed, a pair of occupied orbitals fastest, `M¹_k`
//!   applied by a strided-batched gemm a k, and two gemms an atom and k
//!   over its aux rows.
//!
//! Each is summed over the splits of `(x, y, z)` ([`sum_splits`]) on the
//! host and added.
//!
//! **The rotation**, [`Tenants::rotated`]: both tensors' derivative along
//! C → C (1 + ε K) at fixed MO-basis RDMs, as
//! [`crate::hessian_explicit::Tenants::rotated`] is the Hessian's: k = 3's
//! share of z's orbital part z_o at a state average's root, on the
//! average's RDMs (`docs/casscf_cubic.md`, "A state average's root"),
//! formed from C, K and the RDMs and never from a store at displaced
//! orbitals. Every object of the density is a polynomial in C, so each
//! derivative is the product rule's sum: a store's two orbital factors by
//! its symmetrized slab against (C_occ, C̃_occ), C̃ = C K, and each fitted
//! object at the derivative of what it fits.

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::{Molecule, nuclear_repulsion_cubic_into};
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, Part, PartMut, part, part_mut, wwr_blas_diag_type,
    wwr_blas_fill_mode, wwr_blas_side_mode,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{
    CoulombPair, CubicInto, EriDims, EriManager, ResidentScratch, Store, sum_splits,
};
use fb_integrals_host::df_metric_cubic::metric_cubic_into;
use fb_integrals_host::df_metric_hessian::metric_second_into;
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::t_kinetic_cubic::kinetic_cubic_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_cubic::potential_en_cubic_into;

use crate::gradient::{self, whole};
use crate::hessian_explicit::atom_functions;
use crate::{OP_N, OP_T, home};

/// The GPU everything past the manager's passes runs on.
const GPU0: usize = 0;
/// The triangular solves' side, triangle and diagonal: `L⁻¹ X` and `L⁻ᵀ X`
/// against the metric's lower factor.
const LEFT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT;
const LOWER: wwr_blas_fill_mode = wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER;
const NON_UNIT: wwr_blas_diag_type = wwr_blas_diag_type::WWR_BLAS_DIAG_NON_UNIT;

/// `⟨I^(xyz), d⟩` into `into` (the module's sum), at `density` D
/// (column-major), the fit's metric weight `w`, ω, and the gradient's
/// `store` and `coulomb` pairs, which [`EriManager::cubic`] takes as
/// [`EriManager::hessian`] does. `term` is the host's work for one term.
/// `scratch` holds the
/// pass's tenants: the step's regions on every GPU hold
/// [`EriManager::cubic_scratch`]'s bytes at `coulomb`'s count, past the
/// scratch's own `past`. The manager is the SCF's, its passes over every
/// GPU with the GPU guards and the manager's in `held`; `bases` are the
/// orbital and aux sets it was built for, on `molecule`'s atoms.
///
/// # Errors
/// [`EriManager::cubic`]'s, `Unsupported` among them for a basis past the
/// cubic kernels ([`EriManager::cubic_reach`]) before anything is
/// launched.
///
/// # Panics
/// [`EriManager::cubic`]'s: the manager's state held elsewhere, or a
/// scratch carved by another kind of call.
#[debug_requires(
    eq!(molecule.natoms(), bases.0.natoms()),
    "the bases are placed on the molecule"
)]
#[debug_requires(
    eq!(density.len(), dims.n_ao * dims.n_ao) && eq!(w.len(), dims.n_aux * dims.n_aux),
    "D is n_ao² and W n_aux²"
)]
#[debug_requires(
    eq!(into.len(), (3 * molecule.natoms() as usize).pow(3)) && eq!(term.len(), into.len()),
    "the tensor and the work are (3 n_atom)³"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the manager's pass, the density's three parts and where the tensor goes"
)]
#[track_caller]
pub fn build(
    manager: &EriManager,
    (dims, bases, molecule): (&EriDims, (&BasisSet, &BasisSet), &Molecule),
    (held, pool): (&mut Held<'_>, &HostPool),
    scratch: &mut ResidentScratch<'_>,
    (store, coulomb): (Store<'_>, &[CoulombPair<'_>]),
    (density, w, omega): (&[f64], &[f64], f64),
    (into, term): (&mut [f64], &mut [f64]),
) -> Status {
    manager.cubic(
        dims,
        bases,
        held,
        scratch,
        coulomb,
        store,
        CubicInto {
            three_center: into,
            exchange: None,
            hessian: None,
        },
    )?;
    let (basis, aux) = bases;
    let charges = point_charges(molecule);
    let add = |into: &mut [f64], term: &[f64], scale: f64| {
        for (t, x) in into.iter_mut().zip(term) {
            *t += scale * x;
        }
    };
    pool.install(|| {
        kinetic_cubic_into(basis, density, term);
        add(into, term, 1.0);
        potential_en_cubic_into(basis, &charges, density, term);
        add(into, term, 1.0);
        nuclear_repulsion_cubic_into(molecule, term);
        add(into, term, omega);
        metric_cubic_into(aux, w, term);
        add(into, term, 1.0);
    });
    Ok(())
}

/// What [`Spans::new`] lays out for: `n_ao`, `n_mo` (0 without the
/// rotation), `n_aux`, the core and active orbitals, the atoms and the
/// transform's run of atoms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    n: usize,
    m: usize,
    q: usize,
    nc: usize,
    a: usize,
    atoms: usize,
    most: usize,
}

/// [`Tenants::fit`]'s tenants of the caller's step scratch on gpu0, the
/// next of the caller's layouts, and with [`Spans::with_rotation`]
/// [`Tenants::rotated`]'s past them.
pub struct Spans {
    shape: Shape,
    factor: Span<f64>,
    tile: Span<f64>,
    flag: Span<i32>,
    pairs: Span<f64>,
    slab: Span<f64>,
    term: Span<f64>,
    cx: Span<f64>,
    ct: Span<f64>,
    st: Span<f64>,
    z: Span<f64>,
    x: Span<f64>,
    gram: Span<f64>,
    h_cx: Span<f64>,
    h_store: Span<f64>,
    h_vectors: Span<f64>,
    h_x: Span<f64>,
    h_terms: Span<f64>,
    h_gram: Span<f64>,
    rotation: Option<RotationSpans>,
}

/// [`Tenants::rotated`]'s own spans past [`Spans::new`]'s.
struct RotationSpans {
    c_tilde: Span<f64>,
    gamma: Span<f64>,
    half: Span<f64>,
    d_core: Span<f64>,
    d_act: Span<f64>,
    d_core_l: Span<f64>,
    d_act_l: Span<f64>,
    d_sum: Span<f64>,
    pairs: Span<f64>,
    cx: Span<f64>,
    ct: Span<f64>,
    st: Span<f64>,
    symmetric: Span<f64>,
    wide: Span<f64>,
    h_vectors: Span<f64>,
    h_partners: Span<f64>,
    h_tables: Span<f64>,
    h_w: Span<f64>,
    h_wide: Span<f64>,
    h_density: Span<f64>,
    h_term: Span<f64>,
    h_cx: Span<f64>,
    h_store: Span<f64>,
    h_first: Span<f64>,
    h_run: Span<f64>,
}

/// [`RotationSpans`] carved.
struct Rotation<'a> {
    c_tilde: DeviceScratch<'a, f64>,
    gamma: DeviceScratch<'a, f64>,
    half: DeviceScratch<'a, f64>,
    d_core: DeviceScratch<'a, f64>,
    d_act: DeviceScratch<'a, f64>,
    d_core_l: DeviceScratch<'a, f64>,
    d_act_l: DeviceScratch<'a, f64>,
    d_sum: DeviceScratch<'a, f64>,
    pairs: DeviceScratch<'a, f64>,
    cx: DeviceScratch<'a, f64>,
    ct: DeviceScratch<'a, f64>,
    st: DeviceScratch<'a, f64>,
    symmetric: DeviceScratch<'a, f64>,
    wide: DeviceScratch<'a, f64>,
    h_vectors: PinnedScratch<'a, f64>,
    h_partners: PinnedScratch<'a, f64>,
    h_tables: PinnedScratch<'a, f64>,
    h_w: PinnedScratch<'a, f64>,
    h_wide: Option<PinnedScratch<'a, f64>>,
    h_density: Option<PinnedScratch<'a, f64>>,
    h_term: PinnedScratch<'a, f64>,
    h_cx: Option<PinnedScratch<'a, f64>>,
    h_store: PinnedScratch<'a, f64>,
    h_first: PinnedScratch<'a, f64>,
    h_run: PinnedScratch<'a, f64>,
}

impl Spans {
    /// The tenants for `n_atom` atoms at `(n_core, n_act)` orbitals of the
    /// manager of `dims`, the transform taken in runs of at most `most`
    /// atoms, the next tenants of `device` and `pinned`, the step's gpu0
    /// layouts. With a block `n_aux n_occ²`: on the device the metric's
    /// factor and its tile and flag, the fitted pairs, the transform's
    /// slab and its metric term (`3 most` blocks each), four blocks a
    /// coordinate (c^x, then S^x, then `M¹_k c^x`; c^x and S^x transposed;
    /// `M¹_k S^x`), X^z, `n_aux²` a coordinate, and the Gram matrices,
    /// `(3 n_atom)³`; pinned two blocks a coordinate, three fitted vectors
    /// and X^z a coordinate, and three `(3 n_atom)³`.
    #[debug_requires(
        le!(1, n_act) && le!(1, most) && le!(most, n_atom),
        "an active orbital, and a run of at least one atom and at most every atom"
    )]
    #[must_use]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        n_atom: usize,
        (n_core, n_act): (usize, usize),
        most: usize,
    ) -> Spans {
        let shape = Shape {
            n: dims.n_ao,
            m: 0,
            q: dims.n_aux,
            nc: n_core,
            a: n_act,
            atoms: n_atom,
            most,
        };
        let (q, o, n3) = (shape.q, n_core + n_act, 3 * n_atom);
        let blk = q * o * o;
        Spans {
            shape,
            factor: device.span(q * q),
            tile: device.span(fb_recipes::CHOLESKY_TILE * fb_recipes::CHOLESKY_TILE),
            flag: device.span(1),
            pairs: device.span(blk),
            slab: device.span(3 * most * blk),
            term: device.span(3 * most * blk),
            cx: device.span(n3 * blk),
            ct: device.span(n3 * blk),
            st: device.span(n3 * blk),
            z: device.span(n3 * blk),
            x: device.span(n3 * q * q),
            gram: device.span(n3.pow(3)),
            h_cx: pinned.span(n3 * blk),
            h_store: pinned.span(n3 * blk),
            h_vectors: pinned.span(3 * n3 * q),
            h_x: pinned.span(n3 * q * q),
            h_terms: pinned.span(2 * n3.pow(3)),
            h_gram: pinned.span(n3.pow(3)),
            rotation: None,
        }
    }

    /// [`Tenants::rotated`]'s own tenants past these in `device` and
    /// `pinned`, the layouts [`Spans::new`] was given, at `n_mo`
    /// orbitals. With a block `n_aux n_occ²`: on the device C̃_occ
    /// (`n_ao n_occ`), γ, `C_act γ`, five `n_ao²` (D_c, D_a, their
    /// derivatives and the sum of those), the fitted pairs' derivative, a
    /// block, three blocks a coordinate (c^x′, c^x′ and S^x′ transposed),
    /// the symmetrized store, a block, and the widened store, `n_aux
    /// n_occ n_mo`; pinned six fitted vectors, the pairs and their
    /// derivative, their two stores, two `n_aux²` weights, the widened
    /// store, an `n_ao²` density, a `(3 n_atom)³` work, two blocks and
    /// three fitted vectors a coordinate, and `2 (3 n_atom)³` for the
    /// run's pass. [`Tenants::fit`] is the same in either.
    #[debug_requires(
        le!(self.shape.nc + self.shape.a, n_mo) && le!(n_mo, self.shape.n),
        "the occupied orbitals within n_mo, at most n_ao"
    )]
    #[must_use]
    pub fn with_rotation(
        mut self,
        (device, pinned): (&mut Layout, &mut Layout),
        n_mo: usize,
    ) -> Spans {
        self.shape.m = n_mo;
        let Shape {
            n, q, nc, a, atoms, ..
        } = self.shape;
        let (o, n3) = (nc + a, 3 * atoms);
        let blk = q * o * o;
        self.rotation = Some(RotationSpans {
            c_tilde: device.span(n * o),
            gamma: device.span(a * a),
            half: device.span(n * a),
            d_core: device.span(n * n),
            d_act: device.span(n * n),
            d_core_l: device.span(n * n),
            d_act_l: device.span(n * n),
            d_sum: device.span(n * n),
            pairs: device.span(blk),
            cx: device.span(n3 * blk),
            ct: device.span(n3 * blk),
            st: device.span(n3 * blk),
            symmetric: device.span(blk),
            wide: device.span(q * o * n_mo),
            h_vectors: pinned.span(6 * q),
            h_partners: pinned.span(2 * blk),
            h_tables: pinned.span(2 * blk),
            h_w: pinned.span(2 * q * q),
            h_wide: pinned.span(q * o * n_mo),
            h_density: pinned.span(n * n),
            h_term: pinned.span(n3.pow(3)),
            h_cx: pinned.span(n3 * blk),
            h_store: pinned.span(n3 * blk),
            h_first: pinned.span(3 * n3 * q),
            h_run: pinned.span(2 * n3.pow(3)),
        });
        self
    }

    /// The tenants carved from `scratch` on gpu0, once for the body:
    /// [`Tenants::fit`] and [`Tenants::rotated`] run in them as often as
    /// they are called.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        let dev = |span| scratch.device(GPU0, span);
        let pin = |span| scratch.pinned(GPU0, span);
        Tenants {
            shape: self.shape,
            factor: dev(self.factor),
            tile: dev(self.tile),
            flag: scratch.device(GPU0, self.flag),
            pairs: dev(self.pairs),
            slab: dev(self.slab),
            term: dev(self.term),
            cx: dev(self.cx),
            ct: dev(self.ct),
            st: dev(self.st),
            z: dev(self.z),
            x: dev(self.x),
            gram: dev(self.gram),
            h_cx: Some(pin(self.h_cx)),
            h_store: pin(self.h_store),
            h_vectors: pin(self.h_vectors),
            h_x: Some(pin(self.h_x)),
            h_terms: pin(self.h_terms),
            h_gram: Some(pin(self.h_gram)),
            rotation: self.rotation.map(|r| Rotation {
                c_tilde: dev(r.c_tilde),
                gamma: dev(r.gamma),
                half: dev(r.half),
                d_core: dev(r.d_core),
                d_act: dev(r.d_act),
                d_core_l: dev(r.d_core_l),
                d_act_l: dev(r.d_act_l),
                d_sum: dev(r.d_sum),
                pairs: dev(r.pairs),
                cx: dev(r.cx),
                ct: dev(r.ct),
                st: dev(r.st),
                symmetric: dev(r.symmetric),
                wide: dev(r.wide),
                h_vectors: pin(r.h_vectors),
                h_partners: pin(r.h_partners),
                h_tables: pin(r.h_tables),
                h_w: pin(r.h_w),
                h_wide: Some(pin(r.h_wide)),
                h_density: Some(pin(r.h_density)),
                h_term: pin(r.h_term),
                h_cx: Some(pin(r.h_cx)),
                h_store: pin(r.h_store),
                h_first: pin(r.h_first),
                h_run: pin(r.h_run),
            }),
        }
    }
}

/// [`Spans::new`]'s tenants carved for one body ([`Spans::carve`]).
pub struct Tenants<'a> {
    shape: Shape,
    factor: DeviceScratch<'a, f64>,
    tile: DeviceScratch<'a, f64>,
    flag: DeviceScratch<'a, i32>,
    pairs: DeviceScratch<'a, f64>,
    slab: DeviceScratch<'a, f64>,
    term: DeviceScratch<'a, f64>,
    cx: DeviceScratch<'a, f64>,
    ct: DeviceScratch<'a, f64>,
    st: DeviceScratch<'a, f64>,
    z: DeviceScratch<'a, f64>,
    x: DeviceScratch<'a, f64>,
    gram: DeviceScratch<'a, f64>,
    /// The host ends a copy takes and gives back.
    h_cx: Option<PinnedScratch<'a, f64>>,
    h_store: PinnedScratch<'a, f64>,
    h_vectors: PinnedScratch<'a, f64>,
    h_x: Option<PinnedScratch<'a, f64>>,
    h_terms: PinnedScratch<'a, f64>,
    h_gram: Option<PinnedScratch<'a, f64>>,
    rotation: Option<Rotation<'a>>,
}

/// The extents a call's BLAS takes: `n_aux`, a pair block's `n_occ²`, a
/// block `n_aux n_occ²` and the coordinates.
#[derive(Clone, Copy)]
struct Extents {
    q: usize,
    o2: usize,
    blk: usize,
    n3: usize,
}

impl Extents {
    fn new(q: usize, o: usize, n3: usize) -> Extents {
        Extents {
            q,
            o2: o * o,
            blk: q * o * o,
            n3,
        }
    }
}

/// The gradient's table (`fb_mcscf::gradient`, "The store") over the
/// pairs `from`, `(Q, x, y)` at `Q + n_aux (x + n_occ y)`, into `store`,
/// zeroed first: core row i `ω from_ij` against core j and `Σ_u from_iu
/// γ_ut` against active t, active rows t, u `−½ Σ_vw Γ_tuvw from_vw`.
fn table(
    from: &[f64],
    store: &mut [f64],
    (q, nc, a): (usize, usize, usize),
    (gamma, gamma2, omega): (&[f64], &[f64], f64),
) {
    let o = nc + a;
    let at = |x: usize, y: usize| q * (x + o * y);
    store.fill(0.0);
    let mut axpy = |into: (usize, usize), scale: f64, from_at: (usize, usize)| {
        if scale != 0.0 {
            let (to, at_from) = (at(into.0, into.1), at(from_at.0, from_at.1));
            for p in 0..q {
                store[to + p] += scale * from[at_from + p];
            }
        }
    };
    for i in 0..nc {
        for j in 0..nc {
            axpy((i, j), omega, (i, j));
        }
        for t in 0..a {
            for u in 0..a {
                axpy((i, nc + t), gamma[u + a * t], (i, nc + u));
            }
        }
    }
    for u in 0..a {
        for t in 0..a {
            for w in 0..a {
                for v in 0..a {
                    let g = gamma2[t + a * (u + a * (v + a * w))];
                    axpy((nc + t, nc + u), -0.5 * g, (nc + v, nc + w));
                }
            }
        }
    }
}

/// One coordinate's first-order fit c^z in `cz`: its store in the
/// gradient's table into `store`, its pairs' fitted vectors `(d_c, d_a, ω
/// d_c + d_a)` into `vectors`, `3 n_aux`, and S^z, twice the store with
/// the pairs folded in (the module's), in place of c^z.
fn first_order(
    cz: &mut [f64],
    store: &mut [f64],
    vectors: &mut [f64],
    (q, nc, a): (usize, usize, usize),
    (gamma, gamma2, omega): (&[f64], &[f64], f64),
) {
    let o = nc + a;
    let at = |x: usize, y: usize| q * (x + o * y);
    table(cz, store, (q, nc, a), (gamma, gamma2, omega));
    let (d_c, rest) = vectors.split_at_mut(q);
    let (d_a, v) = rest.split_at_mut(q);
    for p in 0..q {
        d_c[p] = 2.0 * (0..nc).map(|i| cz[at(i, i) + p]).sum::<f64>();
        d_a[p] = (0..a * a)
            .map(|tu| gamma[tu] * cz[at(nc + tu % a, nc + tu / a) + p])
            .sum::<f64>();
        v[p] = omega * d_c[p] + d_a[p];
    }
    for (s, t) in cz.iter_mut().zip(store.iter()) {
        *s = -2.0 * t;
    }
    for p in 0..q {
        for i in 0..nc {
            cz[at(i, i) + p] += 2.0 * v[p];
        }
        for tu in 0..a * a {
            cz[at(nc + tu % a, nc + tu / a) + p] += d_c[p] * gamma[tu];
        }
    }
}

/// `x + xᵀ` over the pair of orbitals of each of `x`'s blocks `(Q, x, y)`
/// at `Q + n_aux (x + n_occ y)`, in place.
fn symmetrized(x: &mut [f64], (q, o): (usize, usize)) {
    for block in x.chunks_mut(q * o * o) {
        for y in 0..o {
            for w in 0..=y {
                let (p, r) = (q * (w + o * y), q * (y + o * w));
                for k in 0..q {
                    let s = block[p + k] + block[r + k];
                    block[p + k] = s;
                    block[r + k] = s;
                }
            }
        }
    }
}

/// One run's first-order fits `L⁻ᵀ (B^[x] + α L⁻¹ M^x p)` into its
/// coordinates' blocks of `out`, `derivative` the transform's B^[x] of
/// the run and `p` the fitted pairs: M^x p from M¹'s rows on the
/// coordinate's atom by two gemms, into `term` (the module's).
#[allow(
    clippy::too_many_arguments,
    reason = "the run, its slab, the metric's rows and factor, the pairs and where it goes"
)]
fn gauge(
    gpu: &GpuResources,
    run: &Range<usize>,
    derivative: &Part<'_, f64>,
    (functions, m1, factor): (&[Range<usize>], &Part<'_, f64>, &PartMut<'_, f64>),
    (fitted, alpha): (&PartMut<'_, f64>, f64),
    (term, out): (&mut PartMut<'_, f64>, &mut PartMut<'_, f64>),
    e: Extents,
) -> Status {
    let Extents { q, o2, blk, .. } = e;
    let (qi, o2i) = (q as i32, o2 as i32);
    let s = run.len();
    let cols = (3 * s * o2) as i32;
    let mut t = part_mut(term, 0, 3 * s * blk);
    gpu.stream().zero(&mut t)?;
    for atom in run.clone() {
        let pa = &functions[atom];
        if pa.is_empty() {
            continue;
        }
        let qai = pa.len() as i32;
        for k in 0..3 {
            let at = (3 * (atom - run.start) + k) * blk;
            let m1k = part(m1, k * q * q + pa.start, q * q - pa.start);
            gpu.gemm(
                OP_N,
                OP_N,
                qai,
                o2i,
                qi,
                1.0,
                &m1k,
                qi,
                fitted,
                qi,
                1.0,
                &mut part_mut(&mut t, at + pa.start, blk - pa.start),
                qi,
            )?;
            gpu.gemm(
                OP_T,
                OP_N,
                qi,
                o2i,
                qai,
                1.0,
                &m1k,
                qi,
                &part(fitted, pa.start, blk - pa.start),
                qi,
                1.0,
                &mut part_mut(&mut t, at, blk),
                qi,
            )?;
        }
    }
    fb_recipes::trsm(
        gpu, LEFT, LOWER, OP_N, NON_UNIT, qi, cols, 1.0, factor, qi, &mut t, qi,
    )?;
    let mut into = part_mut(out, 3 * run.start * blk, 3 * s * blk);
    gpu.geam(
        OP_N, OP_N, qi, cols, 1.0, derivative, qi, alpha, &t, qi, &mut into, qi,
    )?;
    fb_recipes::trsm(
        gpu, LEFT, LOWER, OP_T, NON_UNIT, qi, cols, 1.0, factor, qi, &mut into, qi,
    )
}

/// Every coordinate's block of `from` transposed into `to`, a pair of
/// orbitals fastest.
fn transposed(
    gpu: &GpuResources,
    from: &PartMut<'_, f64>,
    to: &mut PartMut<'_, f64>,
    e: Extents,
) -> Status {
    let Extents { q, o2, blk, n3 } = e;
    let (qi, o2i) = (q as i32, o2 as i32);
    for c in 0..n3 {
        let from = part(from, c * blk, blk);
        gpu.geam(
            OP_T,
            OP_N,
            o2i,
            qi,
            1.0,
            &from,
            qi,
            0.0,
            &from,
            o2i,
            &mut part_mut(to, c * blk, blk),
            o2i,
        )?;
    }
    Ok(())
}

/// `⟨W^(x,y), M^z⟩` at the transposed blocks `(st, ct)` of S and c added
/// onto the Gram matrices `gram`, z's at `z (3 n_atom)²` (the module's):
/// `(mc, ms)` take `M¹_k c` and `M¹_k S`.
fn gram_add(
    gpu: &GpuResources,
    (functions, m1): (&[Range<usize>], &Part<'_, f64>),
    (st, ct): (&PartMut<'_, f64>, &PartMut<'_, f64>),
    (mc, ms): (&mut PartMut<'_, f64>, &mut PartMut<'_, f64>),
    gram: &mut PartMut<'_, f64>,
    e: Extents,
) -> Status {
    let Extents { q, o2, blk, n3 } = e;
    let (qi, o2i, n3i) = (q as i32, o2 as i32, n3 as i32);
    let blkl = blk as i64;
    for k in 0..3 {
        let m1k = part(m1, k * q * q, q * q);
        gpu.gemm_strided_batched(
            OP_N, OP_T, o2i, qi, qi, 1.0, ct, o2i, blkl, &m1k, qi, 0, 0.0, mc, o2i, blkl, n3i,
        )?;
        gpu.gemm_strided_batched(
            OP_N, OP_T, o2i, qi, qi, 1.0, st, o2i, blkl, &m1k, qi, 0, 0.0, ms, o2i, blkl, n3i,
        )?;
        for (atom, pa) in functions.iter().enumerate() {
            if pa.is_empty() {
                continue;
            }
            let (off, kk) = (o2 * pa.start, (o2 * pa.len()) as i32);
            let len = n3 * blk - off;
            let mut gz = part_mut(gram, (3 * atom + k) * n3 * n3, n3 * n3);
            for (left, right) in [(st, &*mc), (&*ms, ct)] {
                gpu.gemm(
                    OP_T,
                    OP_N,
                    n3i,
                    n3i,
                    kk,
                    -1.0,
                    &part(left, off, len),
                    blk as i32,
                    &part(right, off, len),
                    blk as i32,
                    1.0,
                    &mut gz,
                    n3i,
                )?;
            }
        }
    }
    Ok(())
}

/// `W = −½ (X + Xᵀ)` of every coordinate's `n_aux²` block of `w`, in place.
fn metric_weights(w: &mut [f64], q: usize) {
    for wz in w.chunks_mut(q * q) {
        for col in 0..q {
            for row in 0..=col {
                let s = -0.5 * (wz[row + q * col] + wz[col + q * row]);
                wz[row + q * col] = s;
                wz[col + q * row] = s;
            }
        }
    }
}

impl Tenants<'_> {
    /// The store along the fit (the module's) added onto `into`, for the
    /// functional `E_ω(γ, Γ)` of [`crate::gradient`] at the occupied
    /// orbitals `c_occ`, `n_ao × n_occ` on gpu0, and its densities D_c and
    /// D_a there, `n_ao²` each. γ, Γ and ω are [`crate::gradient::build`]'s;
    /// `metric` is `(P|Q)`, `n_aux²` on gpu0, factored here, and `m1` M¹
    /// as [`crate::hessian_explicit::Tenants::build`] takes it. `partner`
    /// is the half-fitted `B = L⁻¹ (mn|P)` over (C_occ, C_occ), `n_aux ×
    /// n_occ × n_occ`, as that call leaves it.
    ///
    /// `pass` holds [`EriManager::hessian_scratch`]'s tenants at two
    /// Coulomb pairs and `records` [`EriManager::transform_derivative_scratch`]'s,
    /// each past its own start on every GPU. The manager is the SCF's,
    /// made at a least holding [`EriManager::transform_derivative_least`]
    /// at `(n_occ, n_occ)` and [`EriManager::three_center_least`] at a
    /// store of `n_occ × n_occ` and two pairs, its passes over every GPU
    /// with the GPU guards and the manager's in `held`; `bases` are the
    /// orbital and aux sets it was built for. `pool` runs the host's metric
    /// term.
    ///
    /// # Errors
    /// `Unsupported` for a basis past the derivative kernels
    /// ([`EriManager::derivatives_reach`]), before anything is enqueued;
    /// an enqueue's, a launch's or a read's failure, and the manager
    /// calls'.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If an earlier call failed partway, which took a
    /// host end of the tenants with it.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao)
            && eq!(self.shape.q, dims.n_aux)
            && eq!(self.shape.nc, n_core)
            && eq!(self.shape.atoms, bases.0.natoms() as usize),
        "the tenants were laid out for these dimensions"
    )]
    #[debug_requires(
        fits_i32!((3 * self.shape.atoms * dims.n_aux)
            .checked_mul((n_core + self.shape.a) * (n_core + self.shape.a))),
        "every coordinate's block, 3 n_atom n_aux n_occ², is a 32-bit extent"
    )]
    #[debug_requires(
        eq!(c_occ.len(), dims.n_ao * (n_core + self.shape.a))
            && eq!(d_core.len(), dims.n_ao * dims.n_ao)
            && eq!(d_act.len(), dims.n_ao * dims.n_ao),
        "C_occ is n_ao × n_occ, D_c and D_a n_ao²"
    )]
    #[debug_requires(
        eq!(metric.len(), dims.n_aux * dims.n_aux) && eq!(m1.len(), 3 * dims.n_aux * dims.n_aux),
        "the metric is n_aux² and M¹ 3 n_aux²"
    )]
    #[debug_requires(
        eq!(gamma.len(), self.shape.a.pow(2)) && eq!(gamma2.len(), self.shape.a.pow(4)),
        "γ is n_act² and Γ n_act⁴"
    )]
    #[debug_requires(
        eq!(partner.len(), dims.n_aux * (n_core + self.shape.a).pow(2)),
        "B is n_aux × n_occ × n_occ"
    )]
    #[debug_requires(
        eq!(into.len(), (3 * self.shape.atoms).pow(3)),
        "the tensor is (3 n_atom)³"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's passes, the orbitals, the functional, the fit and the tensor"
    )]
    #[allow(clippy::too_many_lines, reason = "the call, term by term")]
    #[track_caller]
    pub fn fit(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        (held, pool): (&mut Held<'_>, &HostPool),
        (pass, records): (&mut ResidentScratch<'_>, &mut ResidentScratch<'_>),
        (c_occ, n_core): (Part<'_, f64>, usize),
        (d_core, d_act): (Part<'_, f64>, Part<'_, f64>),
        (gamma, gamma2, omega): (&[f64], &[f64], f64),
        (metric, m1): (Part<'_, f64>, Part<'_, f64>),
        partner: &[f64],
        into: &mut [f64],
    ) -> Status {
        EriManager::derivatives_reach(dims)?;
        let Shape {
            q, a, atoms, most, ..
        } = self.shape;
        let (nc, o, n3) = (n_core, n_core + a, 3 * atoms);
        let e = Extents::new(q, o, n3);
        let (o2, n33, blk) = (e.o2, n3.pow(3), e.blk);
        let (qi, o2i, n3i) = (q as i32, o2 as i32, n3 as i32);
        let (blkl, q2l) = (blk as i64, (q * q) as i64);
        let Tenants {
            factor,
            tile,
            flag,
            pairs,
            slab,
            term,
            cx,
            ct,
            st,
            z,
            x,
            gram,
            h_cx,
            h_store,
            h_vectors,
            h_x,
            h_terms,
            h_gram,
            ..
        } = self;
        let (mut factor, mut tile, mut pairs) = (whole(factor), whole(tile), whole(pairs));
        let (mut slab, mut term) = (whole(slab), whole(term));
        let (mut cx, mut ct, mut st, mut z) = (whole(cx), whole(ct), whole(st), whole(z));
        let (mut xw, mut gram) = (whole(x), whole(gram));

        // 1. The metric's factor and the fitted pairs c = L⁻ᵀ B.
        {
            let gpu = held.gpu(GPU0);
            gpu.stream().copy_device(&mut factor, &metric)?;
            // The manager factored this metric at its build and refused one
            // not positive definite: the flag is not read.
            fb_recipes::cholesky(gpu, q, &mut factor, &mut tile, flag)?;
            let mut up = home(h_cx, "pairs");
            up[..blk].copy_from_slice(partner);
            *h_cx = Some(turn_read!(gpu.stream().upload(&mut pairs, up)?)?);
            fb_recipes::trsm(
                gpu, LEFT, LOWER, OP_T, NON_UNIT, qi, o2i, 1.0, &factor, qi, &mut pairs, qi,
            )?;
        }

        // 2. Every coordinate's c^x = L⁻ᵀ (B^[x] − ½ L⁻¹ M^x c), a run of
        //    atoms at a time: M^x c from M¹'s rows on the coordinate's atom.
        let functions = atom_functions(bases.1);
        manager.transform_derivative(
            dims,
            bases,
            held,
            records,
            0..atoms,
            (c_occ, o),
            (c_occ, o),
            m1,
            (&mut slab, most),
            |gpu, run, derivative| {
                gauge(
                    gpu,
                    &run,
                    &derivative,
                    (&functions, &m1, &factor),
                    (&pairs, -0.5),
                    (&mut term, &mut cx),
                    e,
                )
            },
        )?;

        // 3. c^x transposed, a pair of orbitals fastest, and down.
        let gpu = held.gpu(GPU0);
        transposed(gpu, &cx, &mut ct, e)?;
        let mut fits = turn_read!(gpu.stream().download(home(h_cx, "first-order fits"), &cx)?)?;

        // 4. On the host, each coordinate's store in the gradient's table,
        //    its pairs' vectors, and S^x, twice the store with the pairs
        //    folded in (the module's), in place of c^x.
        for c in 0..n3 {
            first_order(
                &mut fits[c * blk..(c + 1) * blk],
                &mut h_store[c * blk..(c + 1) * blk],
                &mut h_vectors[3 * q * c..3 * q * (c + 1)],
                (q, nc, a),
                (gamma, gamma2, omega),
            );
        }

        // 5. S^x up, transposed, and X^z = S^z cᵀ down: W^(z) = −½ (X^z +
        //    X^zᵀ), and its metric term on the host.
        *h_cx = Some(turn_read!(gpu.stream().upload(&mut cx, fits)?)?);
        transposed(gpu, &cx, &mut st, e)?;
        gpu.gemm_strided_batched(
            OP_N, OP_T, qi, qi, o2i, 1.0, &cx, qi, blkl, &pairs, qi, 0, 0.0, &mut xw, qi, q2l, n3i,
        )?;
        let mut w = turn_read!(gpu.stream().download(home(h_x, "metric weights"), &xw)?)?;
        metric_weights(&mut w[..n3 * q * q], q);
        let (three_center, metric_term) = h_terms.split_at_mut(n33);
        pool.install(|| metric_second_into(bases.1, &w, metric_term));
        *h_x = Some(w);

        // 6. Σ_P ⟨Γ^(z)_P, T_P^xy⟩, a density a coordinate.
        let coulomb: Vec<[CoulombPair<'_>; 2]> = (0..n3)
            .map(|c| {
                let vectors = &h_vectors[3 * q * c..3 * q * (c + 1)];
                [(&vectors[2 * q..], d_core), (&vectors[..q], d_act)]
            })
            .collect();
        let run: Vec<(Store<'_>, &[CoulombPair<'_>])> = (0..n3)
            .map(|c| {
                (
                    Store::new(&h_store[c * blk..(c + 1) * blk], c_occ, c_occ, -1.0),
                    &coulomb[c][..],
                )
            })
            .collect();
        manager.hessian_run(dims, bases, held, pass, &run, (three_center, None))?;

        // 7. ⟨W^(x,y), M^z⟩ by M¹'s rows on z's atom, into Gram matrix z,
        //    and down.
        let gpu = held.gpu(GPU0);
        gpu.stream().zero(&mut gram)?;
        gram_add(
            gpu,
            (&functions, &m1),
            (&st, &ct),
            (&mut cx, &mut z),
            &mut gram,
            e,
        )?;
        let back = turn_read!(
            gpu.stream()
                .download(home(h_gram, "Gram matrices"), &gram)?
        )?;

        // 8. The three terms, t[z][x][y] at (z 3 n_atom + x) 3 n_atom + y,
        //    summed over the splits and added.
        for (t, (m, g)) in three_center
            .iter_mut()
            .zip(metric_term.iter().zip(back.iter()))
        {
            *t += m + g;
        }
        *h_gram = Some(back);
        sum_splits(n3, three_center);
        for (i, t) in into.iter_mut().zip(three_center.iter()) {
            *i += t;
        }
        Ok(())
    }
}

impl Tenants<'_> {
    /// [`build`]'s tensor and [`Self::fit`]'s, each differentiated along
    /// the orbital rotation C → C (1 + ε K) at fixed MO-basis RDMs (the
    /// module's "The rotation"), into `pass` and `fit` for the functional
    /// at ω = 1 and `(γ, Γ)`: z's orbital part z_o at a state average's
    /// root, its base the average's RDMs. `c` is C, `n_ao × n_mo` on gpu0,
    /// and `kappa` the generator K, `n_mo × n_mo` there (column-major, C's
    /// columns), C̃ = C K; `metric` and `m1` are [`Self::fit`]'s.
    ///
    /// `cubic` holds [`EriManager::cubic_scratch`]'s tenants at four
    /// Coulomb pairs, `fit` [`EriManager::fit_scratch`]'s, and `pass` and
    /// `records` [`Self::fit`]'s, each past its own start on every GPU.
    /// The manager is made at a least holding [`Self::fit`]'s,
    /// [`EriManager::transform_least`] at `(n_occ, n_occ)`,
    /// [`EriManager::coulomb_vector_least`], the fit's chunk of a column of
    /// the store and its partner, and [`EriManager::three_center_least`]
    /// at a store of `n_occ × n_mo` and four pairs, its passes over every
    /// GPU with the GPU guards and the manager's in `held`. `molecule` and
    /// `pool` are [`build`]'s. Both tensors are written.
    ///
    /// | Tensor | Its derivative |
    /// |---|---|
    /// | `pass` | [`build`] at the derivative of its density at ω's own part 0: B over (C_occ, C_occ) and its derivative `B′ = X + Xᵀ`, X over (C̃_occ, C_occ) ([`EriManager::transform`]); the store `S(B′)` in the gradient's table over (C_occ, C_occ) beside `sym S(B)` over (C_occ, C̃_occ), one store over (C_occ, C) by one gemm with K, each fitted ([`EriManager::fit`]); W′ the two fits' weights and the four Coulomb pairs' `(d_aL + d_cL, D_c)`, `(d_c, D_aL)`, `(d_c + d_a, D_cL)`, `(d_cL, D_a)`, `D_L` the densities' derivatives; D′ = D_cL + D_aL |
    /// | `fit` | [`Self::fit`]'s three terms by the product rule: c′ = L⁻ᵀ B′ and `c^x′ = Y + Yᵀ`, `Y = L⁻ᵀ (B^[x] − ¼ L⁻¹ M^x c′)` over (C̃_occ, C_occ); the run's pass at two densities a coordinate, `S(c^z′)` over (C_occ, C_occ) with its pairs' derivatives and `sym S(c^z)` over (C_occ, C̃_occ) with D_cL and D_aL; `W^(z)′` from `S^z′ cᵀ + S^z c′ᵀ`; the Gram matrices at (S′, c) and (S, c′) |
    ///
    /// # Errors
    /// [`Self::fit`]'s and [`build`]'s.
    ///
    /// # Panics
    /// If the spans were laid out without [`Spans::with_rotation`]. As
    /// [`Self::fit`]'s.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao)
            && eq!(self.shape.q, dims.n_aux)
            && eq!(self.shape.m, n_mo)
            && eq!(self.shape.nc, n_core)
            && eq!(self.shape.atoms, bases.0.natoms() as usize)
            && eq!(molecule.natoms(), bases.0.natoms()),
        "the tenants were laid out for these dimensions, the bases on the molecule"
    )]
    #[debug_requires(
        fits_i32!((3 * self.shape.atoms * dims.n_aux)
            .checked_mul((n_core + self.shape.a) * (n_core + self.shape.a))),
        "every coordinate's block, 3 n_atom n_aux n_occ², is a 32-bit extent"
    )]
    #[debug_requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao)),
        "n_ao² is a 32-bit extent"
    )]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * n_mo)
            && eq!(metric.len(), dims.n_aux * dims.n_aux)
            && eq!(m1.len(), 3 * dims.n_aux * dims.n_aux)
            && eq!(kappa.len(), n_mo * n_mo),
        "C is n_ao × n_mo, the metric n_aux², M¹ 3 n_aux² and K n_mo²"
    )]
    #[debug_requires(
        eq!(gamma.len(), self.shape.a.pow(2)) && eq!(gamma2.len(), self.shape.a.pow(4)),
        "γ is n_act² and Γ n_act⁴"
    )]
    #[debug_requires(
        eq!(pass.len(), (3 * self.shape.atoms).pow(3)) && eq!(fit.len(), pass.len()),
        "each tensor is (3 n_atom)³"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's passes, the orbitals, the RDMs, the fit, the rotation and the tensors"
    )]
    #[allow(clippy::too_many_lines, reason = "the call, term by term")]
    #[track_caller]
    pub fn rotated(
        &mut self,
        manager: &EriManager,
        (dims, bases, molecule): (&EriDims, (&BasisSet, &BasisSet), &Molecule),
        (held, pool): (&mut Held<'_>, &HostPool),
        (cubic, fit_scratch, run_scratch, records): (
            &mut ResidentScratch<'_>,
            &mut ResidentScratch<'_>,
            &mut ResidentScratch<'_>,
            &mut ResidentScratch<'_>,
        ),
        (c, n_mo): (Part<'_, f64>, usize),
        n_core: usize,
        (gamma, gamma2): (&[f64], &[f64]),
        (metric, m1): (Part<'_, f64>, Part<'_, f64>),
        kappa: Part<'_, f64>,
        (pass, fit): (&mut [f64], &mut [f64]),
    ) -> Status {
        EriManager::derivatives_reach(dims)?;
        EriManager::cubic_reach(dims)?;
        let Shape {
            n,
            m,
            q,
            a,
            atoms,
            most,
            ..
        } = self.shape;
        let (nc, o, n3) = (n_core, n_core + a, 3 * atoms);
        let e = Extents::new(q, o, n3);
        let (o2, n33, blk) = (e.o2, n3.pow(3), e.blk);
        let (ni, mi, qi, ai, ci, oi) =
            (n as i32, m as i32, q as i32, a as i32, nc as i32, o as i32);
        let (o2i, n3i) = (o2 as i32, n3 as i32);
        let (blkl, q2l) = (blk as i64, (q * q) as i64);
        let rdms = (gamma, gamma2, 1.0);
        let Tenants {
            factor,
            tile,
            flag,
            pairs,
            slab,
            term,
            cx,
            ct,
            st,
            z,
            x,
            gram,
            h_cx,
            h_store,
            h_vectors,
            h_x,
            h_terms,
            h_gram,
            rotation,
            ..
        } = self;
        let Rotation {
            c_tilde,
            gamma: gamma_device,
            half,
            d_core,
            d_act,
            d_core_l,
            d_act_l,
            d_sum,
            pairs: pairs_l,
            cx: cx_l,
            ct: ct_l,
            st: st_l,
            symmetric,
            wide,
            h_vectors: h_pass_vectors,
            h_partners,
            h_tables,
            h_w,
            h_wide,
            h_density,
            h_term,
            h_cx: h_cx_l,
            h_store: h_store_l,
            h_first,
            h_run,
        } = rotation
            .as_mut()
            .expect("the spans were laid out with the rotation");
        let (mut factor, mut tile, mut pairs) = (whole(factor), whole(tile), whole(pairs));
        let (mut slab, mut term) = (whole(slab), whole(term));
        let (mut cx, mut ct, mut st, mut z) = (whole(cx), whole(ct), whole(st), whole(z));
        let (mut xw, mut gram) = (whole(x), whole(gram));
        let (mut c_tilde, mut gamma_device, mut half) =
            (whole(c_tilde), whole(gamma_device), whole(half));
        let (mut d_core, mut d_act) = (whole(d_core), whole(d_act));
        let (mut d_core_l, mut d_act_l, mut d_sum) =
            (whole(d_core_l), whole(d_act_l), whole(d_sum));
        let (mut pairs_l, mut cx_l, mut ct_l, mut st_l) =
            (whole(pairs_l), whole(cx_l), whole(ct_l), whole(st_l));
        let (mut symmetric, mut wide) = (whole(symmetric), whole(wide));
        let c_occ = part(&c, 0, n * o);
        let c_act = part(&c, n * nc, n * a);
        let functions = atom_functions(bases.1);

        // 1. On gpu0: γ, C̃_occ = C K_occ, D_c = 2 C_core C_coreᵀ, D_a =
        //    (C_act γ) C_actᵀ, their derivatives D_cL and D_aL, and the
        //    metric's factor.
        {
            let gpu = held.gpu(GPU0);
            let mut up = home(h_cx, "uploads'");
            up[..a * a].copy_from_slice(gamma);
            *h_cx = Some(turn_read!(gpu.stream().upload(&mut gamma_device, up)?)?);
            gpu.gemm(
                OP_N,
                OP_N,
                ni,
                oi,
                mi,
                1.0,
                &c,
                ni,
                &part(&kappa, 0, m * o),
                mi,
                0.0,
                &mut c_tilde,
                ni,
            )?;
            if nc > 0 {
                let c_core = part(&c, 0, n * nc);
                let c_tilde_core = part(&c_tilde, 0, n * nc);
                gpu.gemm(
                    OP_N,
                    OP_T,
                    ni,
                    ni,
                    ci,
                    2.0,
                    &c_core,
                    ni,
                    &c_core,
                    ni,
                    0.0,
                    &mut d_core,
                    ni,
                )?;
                for (left, right, beta) in
                    [(&c_tilde_core, &c_core, 0.0), (&c_core, &c_tilde_core, 1.0)]
                {
                    gpu.gemm(
                        OP_N,
                        OP_T,
                        ni,
                        ni,
                        ci,
                        2.0,
                        left,
                        ni,
                        right,
                        ni,
                        beta,
                        &mut d_core_l,
                        ni,
                    )?;
                }
            } else {
                gpu.stream().zero(&mut d_core)?;
                gpu.stream().zero(&mut d_core_l)?;
            }
            gpu.gemm(
                OP_N,
                OP_N,
                ni,
                ai,
                ai,
                1.0,
                &c_act,
                ni,
                &gamma_device,
                ai,
                0.0,
                &mut half,
                ni,
            )?;
            gpu.gemm(
                OP_N, OP_T, ni, ni, ai, 1.0, &half, ni, &c_act, ni, 0.0, &mut d_act, ni,
            )?;
            let c_tilde_act = part(&c_tilde, n * nc, n * a);
            let half_part = part(&half, 0, n * a);
            for (left, right, beta) in [
                (&c_tilde_act, &half_part, 0.0),
                (&half_part, &c_tilde_act, 1.0),
            ] {
                gpu.gemm(
                    OP_N,
                    OP_T,
                    ni,
                    ni,
                    ai,
                    1.0,
                    left,
                    ni,
                    right,
                    ni,
                    beta,
                    &mut d_act_l,
                    ni,
                )?;
            }
            gpu.geam(
                OP_N, OP_N, ni, ni, 1.0, &d_core_l, ni, 1.0, &d_act_l, ni, &mut d_sum, ni,
            )?;
            gpu.stream().copy_device(&mut factor, &metric)?;
            // The manager factored this metric at its build and refused one
            // not positive definite: the flag is not read.
            fb_recipes::cholesky(gpu, q, &mut factor, &mut tile, flag)?;
        }
        let (dc, da, dcl, dal) = (
            part(&d_core, 0, n * n),
            part(&d_act, 0, n * n),
            part(&d_core_l, 0, n * n),
            part(&d_act_l, 0, n * n),
        );

        // 2. The fitted vectors d_c, d_a, d_cL and d_aL, and the pairs'
        //    d_aL + d_cL and d_c + d_a.
        let (v_c, rest) = h_pass_vectors.split_at_mut(q);
        let (v_a, rest) = rest.split_at_mut(q);
        let (v_cl, rest) = rest.split_at_mut(q);
        let (v_al, rest) = rest.split_at_mut(q);
        let (v_first, v_third) = rest.split_at_mut(q);
        for (density, into) in [
            (dc, &mut *v_c),
            (da, &mut *v_a),
            (dcl, &mut *v_cl),
            (dal, &mut *v_al),
        ] {
            manager.coulomb_vector(dims, bases.0, held, density, into)?;
        }
        for i in 0..q {
            v_first[i] = v_al[i] + v_cl[i];
            v_third[i] = v_c[i] + v_a[i];
        }
        let (v_c, v_a, v_cl, v_al) = (&*v_c, &*v_a, &*v_cl, &*v_al);
        let (v_first, v_third) = (&*v_first, &*v_third);

        // 3. B over (C_occ, C_occ), and B′ = X + Xᵀ, X over (C̃_occ, C_occ).
        let (partner, partner_l) = h_partners.split_at_mut(blk);
        manager.transform(dims, bases.0, held, (c_occ, o), (c_occ, o), (None, partner))?;
        manager.transform(
            dims,
            bases.0,
            held,
            (part(&c_tilde, 0, n * o), o),
            (c_occ, o),
            (None, partner_l),
        )?;
        symmetrized(partner_l, (q, o));
        let (partner, partner_l) = (&*partner, &*partner_l);

        // 4. The pass's store: S(B′) and S(B) in the gradient's table, each
        //    fitted, W′ their two weights and the four pairs'; sym S(c)
        //    widened by K, S(c′) in its occupied columns, the one store over
        //    (C_occ, C).
        let (table_l, table_b) = h_tables.split_at_mut(blk);
        let (w_l, w_b) = h_w.split_at_mut(q * q);
        table(partner_l, table_l, (q, nc, a), rdms);
        table(partner, table_b, (q, nc, a), rdms);
        manager.fit(
            dims,
            held,
            fit_scratch,
            usize::MAX,
            (None, table_l),
            (None, partner),
            w_l,
        )?;
        manager.fit(
            dims,
            held,
            fit_scratch,
            usize::MAX,
            (None, table_b),
            (None, partner_l),
            w_b,
        )?;
        for (l, b) in w_l.iter_mut().zip(w_b.iter()) {
            *l += b;
        }
        gradient::add_coulomb_weight(
            w_l,
            q,
            &[(v_first, v_c), (v_c, v_al), (v_third, v_cl), (v_cl, v_a)],
        );
        symmetrized(table_b, (q, o));
        {
            let gpu = held.gpu(GPU0);
            let mut up = home(h_cx, "uploads'");
            up[..blk].copy_from_slice(table_b);
            *h_cx = Some(turn_read!(gpu.stream().upload(&mut symmetric, up)?)?);
            let mut store = home(h_wide, "widened store");
            store.fill(0.0);
            store[..blk].copy_from_slice(table_l);
            let store = turn_read!(gpu.stream().upload(&mut wide, store)?)?;
            gpu.gemm(
                OP_N,
                OP_T,
                qi * oi,
                mi,
                oi,
                1.0,
                &symmetric,
                qi * oi,
                &part(&kappa, 0, m * o),
                mi,
                1.0,
                &mut wide,
                qi * oi,
            )?;
            *h_wide = Some(turn_read!(gpu.stream().download(store, &wide)?)?);
            *h_density = Some(turn_read!(
                gpu.stream()
                    .download(home(h_density, "density's derivative"), &d_sum)?
            )?);
        }

        // 5. The pass at the derivative density.
        {
            let store = h_wide.as_ref().expect("the widened store is home");
            let density = h_density.as_ref().expect("the density is home");
            let coulomb = [(v_first, dc), (v_c, dal), (v_third, dcl), (v_cl, da)];
            build(
                manager,
                (dims, bases, molecule),
                (held, pool),
                cubic,
                (Store::new(&store[..q * o * m], c_occ, c, -1.0), &coulomb),
                (&density[..n * n], &*w_l, 0.0),
                (pass, &mut h_term[..]),
            )?;
        }

        // 6. The fitted pairs c = L⁻ᵀ B and c′ = L⁻ᵀ B′.
        {
            let gpu = held.gpu(GPU0);
            for (from, into) in [(partner, &mut pairs), (partner_l, &mut pairs_l)] {
                let mut up = home(h_cx, "uploads'");
                up[..blk].copy_from_slice(from);
                *h_cx = Some(turn_read!(gpu.stream().upload(into, up)?)?);
                fb_recipes::trsm(
                    gpu, LEFT, LOWER, OP_T, NON_UNIT, qi, o2i, 1.0, &factor, qi, into, qi,
                )?;
            }
        }

        // 7. c^x over (C_occ, C_occ), and Y over (C̃_occ, C_occ) at c′ and
        //    −¼, so that c^x′ = Y + Yᵀ.
        for (left, (fitted, alpha), out) in [
            (c_occ, (&pairs, -0.5), &mut cx),
            (part(&c_tilde, 0, n * o), (&pairs_l, -0.25), &mut cx_l),
        ] {
            manager.transform_derivative(
                dims,
                bases,
                held,
                records,
                0..atoms,
                (left, o),
                (c_occ, o),
                m1,
                (&mut slab, most),
                |gpu, run, derivative| {
                    gauge(
                        gpu,
                        &run,
                        &derivative,
                        (&functions, &m1, &factor),
                        (fitted, alpha),
                        (&mut term, out),
                        e,
                    )
                },
            )?;
        }

        // 8. c^x and c^x′ transposed and down, c^x′ symmetrized on the host
        //    and up between; then on the host each one's store, vectors and
        //    S, S(c^z) symmetrized over its pair.
        let gpu = held.gpu(GPU0);
        transposed(gpu, &cx, &mut ct, e)?;
        let mut fits = turn_read!(gpu.stream().download(home(h_cx, "first-order fits"), &cx)?)?;
        let mut fits_l = turn_read!(
            gpu.stream()
                .download(home(h_cx_l, "first-order fits' derivatives"), &cx_l)?
        )?;
        symmetrized(&mut fits_l[..n3 * blk], (q, o));
        fits_l = turn_read!(gpu.stream().upload(&mut cx_l, fits_l)?)?;
        transposed(gpu, &cx_l, &mut ct_l, e)?;
        for (c, (cz, cz_l)) in fits
            .chunks_mut(blk)
            .zip(fits_l.chunks_mut(blk))
            .take(n3)
            .enumerate()
        {
            let at = c * blk..(c + 1) * blk;
            let vectors = 3 * q * c..3 * q * (c + 1);
            first_order(
                cz,
                &mut h_store[at.clone()],
                &mut h_vectors[vectors.clone()],
                (q, nc, a),
                rdms,
            );
            first_order(
                cz_l,
                &mut h_store_l[at.clone()],
                &mut h_first[vectors],
                (q, nc, a),
                rdms,
            );
            symmetrized(&mut h_store[at], (q, o));
        }

        // 9. S and S′ up, transposed, and W^(z)′ = −½ sym(S^z′ cᵀ + S^z
        //    c′ᵀ) down, and its metric term on the host.
        *h_cx = Some(turn_read!(gpu.stream().upload(&mut cx, fits)?)?);
        *h_cx_l = Some(turn_read!(gpu.stream().upload(&mut cx_l, fits_l)?)?);
        transposed(gpu, &cx, &mut st, e)?;
        transposed(gpu, &cx_l, &mut st_l, e)?;
        for (s, fitted, beta) in [(&cx_l, &pairs, 0.0), (&cx, &pairs_l, 1.0)] {
            gpu.gemm_strided_batched(
                OP_N, OP_T, qi, qi, o2i, 1.0, s, qi, blkl, fitted, qi, 0, beta, &mut xw, qi, q2l,
                n3i,
            )?;
        }
        let mut w = turn_read!(gpu.stream().download(home(h_x, "metric weights"), &xw)?)?;
        metric_weights(&mut w[..n3 * q * q], q);
        let (_, metric_term) = h_terms.split_at_mut(n33);
        pool.install(|| metric_second_into(bases.1, &w, metric_term));
        *h_x = Some(w);

        // 10. The run's pass, two densities a coordinate: S(c^z′) over
        //     (C_occ, C_occ) with its pairs' derivatives, and sym S(c^z)
        //     over (C_occ, C̃_occ) with D_cL and D_aL.
        let c_tilde_occ = part(&c_tilde, 0, n * o);
        let coulomb: Vec<[CoulombPair<'_>; 2]> = (0..n3)
            .flat_map(|c| {
                let first = &h_vectors[3 * q * c..3 * q * (c + 1)];
                let first_l = &h_first[3 * q * c..3 * q * (c + 1)];
                [
                    [(&first_l[2 * q..], dc), (&first_l[..q], da)],
                    [(&first[2 * q..], dcl), (&first[..q], dal)],
                ]
            })
            .collect();
        let run: Vec<(Store<'_>, &[CoulombPair<'_>])> = (0..2 * n3)
            .map(|d| {
                let c = d / 2;
                let store = if d % 2 == 0 {
                    Store::new(&h_store_l[c * blk..(c + 1) * blk], c_occ, c_occ, -1.0)
                } else {
                    Store::new(&h_store[c * blk..(c + 1) * blk], c_occ, c_tilde_occ, -1.0)
                };
                (store, &coulomb[d][..])
            })
            .collect();
        manager.hessian_run(dims, bases, held, run_scratch, &run, (&mut h_run[..], None))?;

        // 11. The Gram matrices at (S′, c) and (S, c′), and down.
        let gpu = held.gpu(GPU0);
        gpu.stream().zero(&mut gram)?;
        for (s, f) in [(&st_l, &ct), (&st, &ct_l)] {
            gram_add(
                gpu,
                (&functions, &m1),
                (s, f),
                (&mut cx, &mut z),
                &mut gram,
                e,
            )?;
        }
        let back = turn_read!(
            gpu.stream()
                .download(home(h_gram, "Gram matrices"), &gram)?
        )?;

        // 12. The three terms summed over the splits.
        let n32 = n3 * n3;
        for (zz, out) in fit.chunks_mut(n32).enumerate() {
            let (p, r) = (&h_run[2 * zz * n32..], &h_run[(2 * zz + 1) * n32..]);
            for (k, t) in out.iter_mut().enumerate() {
                let i = zz * n32 + k;
                *t = p[k] + r[k] + metric_term[i] + back[i];
            }
        }
        *h_gram = Some(back);
        sum_splits(n3, fit);
        Ok(())
    }
}
