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

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::{Molecule, nuclear_repulsion_cubic_into};
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, Part, part, part_mut, wwr_blas_diag_type, wwr_blas_fill_mode, wwr_blas_side_mode,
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

use crate::gradient::whole;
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

/// What [`Spans::new`] lays out for: `n_ao`, `n_aux`, the core and active
/// orbitals, the atoms and the transform's run of atoms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    n: usize,
    q: usize,
    nc: usize,
    a: usize,
    atoms: usize,
    most: usize,
}

/// [`Tenants::fit`]'s tenants of the caller's step scratch on gpu0, the
/// next of the caller's layouts.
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
        }
    }

    /// The tenants carved from `scratch` on gpu0, once for the body:
    /// [`Tenants::fit`] runs in them as often as it is called.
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
        let (o2, n33) = (o * o, n3.pow(3));
        let blk = q * o2;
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
                let s = run.len();
                let cols = (3 * s * o2) as i32;
                let mut t = part_mut(&mut term, 0, 3 * s * blk);
                gpu.stream().zero(&mut t)?;
                for atom in run.clone() {
                    let pa = &functions[atom];
                    if pa.is_empty() {
                        continue;
                    }
                    let qai = pa.len() as i32;
                    for k in 0..3 {
                        let at = (3 * (atom - run.start) + k) * blk;
                        let m1k = part(&m1, k * q * q + pa.start, q * q - pa.start);
                        gpu.gemm(
                            OP_N,
                            OP_N,
                            qai,
                            o2i,
                            qi,
                            1.0,
                            &m1k,
                            qi,
                            &pairs,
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
                            &part(&pairs, pa.start, blk - pa.start),
                            qi,
                            1.0,
                            &mut part_mut(&mut t, at, blk),
                            qi,
                        )?;
                    }
                }
                fb_recipes::trsm(
                    gpu, LEFT, LOWER, OP_N, NON_UNIT, qi, cols, 1.0, &factor, qi, &mut t, qi,
                )?;
                let mut out = part_mut(&mut cx, 3 * run.start * blk, 3 * s * blk);
                gpu.geam(
                    OP_N,
                    OP_N,
                    qi,
                    cols,
                    1.0,
                    &derivative,
                    qi,
                    -0.5,
                    &t,
                    qi,
                    &mut out,
                    qi,
                )?;
                fb_recipes::trsm(
                    gpu, LEFT, LOWER, OP_T, NON_UNIT, qi, cols, 1.0, &factor, qi, &mut out, qi,
                )
            },
        )?;

        // 3. c^x transposed, a pair of orbitals fastest, and down.
        let gpu = held.gpu(GPU0);
        for c in 0..n3 {
            let from = part(&cx, c * blk, blk);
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
                &mut part_mut(&mut ct, c * blk, blk),
                o2i,
            )?;
        }
        let mut fits = turn_read!(gpu.stream().download(home(h_cx, "first-order fits"), &cx)?)?;

        // 4. On the host, each coordinate's store in the gradient's table,
        //    its pairs' vectors, and S^x, twice the store with the pairs
        //    folded in (the module's), in place of c^x.
        let at = |x: usize, y: usize| q * (x + o * y);
        for c in 0..n3 {
            let cz = &mut fits[c * blk..(c + 1) * blk];
            let store = &mut h_store[c * blk..(c + 1) * blk];
            let vectors = &mut h_vectors[3 * q * c..3 * q * (c + 1)];
            let (d_c, rest) = vectors.split_at_mut(q);
            let (d_a, v) = rest.split_at_mut(q);
            store.fill(0.0);
            let mut axpy = |into: (usize, usize), scale: f64, from: (usize, usize)| {
                if scale != 0.0 {
                    let (to, from) = (at(into.0, into.1), at(from.0, from.1));
                    for p in 0..q {
                        store[to + p] += scale * cz[from + p];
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
                        for vv in 0..a {
                            let g = gamma2[t + a * (u + a * (vv + a * w))];
                            axpy((nc + t, nc + u), -0.5 * g, (nc + vv, nc + w));
                        }
                    }
                }
            }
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

        // 5. S^x up, transposed, and X^z = S^z cᵀ down: W^(z) = −½ (X^z +
        //    X^zᵀ), and its metric term on the host.
        *h_cx = Some(turn_read!(gpu.stream().upload(&mut cx, fits)?)?);
        for c in 0..n3 {
            let from = part(&cx, c * blk, blk);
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
                &mut part_mut(&mut st, c * blk, blk),
                o2i,
            )?;
        }
        gpu.gemm_strided_batched(
            OP_N, OP_T, qi, qi, o2i, 1.0, &cx, qi, blkl, &pairs, qi, 0, 0.0, &mut xw, qi, q2l, n3i,
        )?;
        let mut w = turn_read!(gpu.stream().download(home(h_x, "metric weights"), &xw)?)?;
        for c in 0..n3 {
            let wz = &mut w[c * q * q..(c + 1) * q * q];
            for col in 0..q {
                for row in 0..=col {
                    let s = -0.5 * (wz[row + q * col] + wz[col + q * row]);
                    wz[row + q * col] = s;
                    wz[col + q * row] = s;
                }
            }
        }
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
        for k in 0..3 {
            let m1k = part(&m1, k * q * q, q * q);
            for (from, to) in [(&ct, &mut cx), (&st, &mut z)] {
                gpu.gemm_strided_batched(
                    OP_N, OP_T, o2i, qi, qi, 1.0, from, o2i, blkl, &m1k, qi, 0, 0.0, to, o2i, blkl,
                    n3i,
                )?;
            }
            for (atom, pa) in functions.iter().enumerate() {
                if pa.is_empty() {
                    continue;
                }
                let (off, kk) = (o2 * pa.start, (o2 * pa.len()) as i32);
                let len = n3 * blk - off;
                let mut gz = part_mut(&mut gram, (3 * atom + k) * n3 * n3, n3 * n3);
                for (left, right, beta) in [(&st, &cx, 0.0), (&z, &ct, 1.0)] {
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
                        beta,
                        &mut gz,
                        n3i,
                    )?;
                }
            }
        }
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
