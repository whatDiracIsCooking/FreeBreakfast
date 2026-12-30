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

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::{Molecule, nuclear_repulsion_cubic_into};
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{GpuResources, LEFT, LOWER, NON_UNIT, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{
    Bases, CoulombPair, CubicInto, EriDims, EriManager, ResidentScratch, Store,
};
use fb_integrals_host::df_metric_cubic::metric_cubic_into;
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::t_kinetic_cubic::kinetic_cubic_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_cubic::potential_en_cubic_into;

use crate::{OP_N, OP_T, as_i32, as_i64};

mod fit;
mod rotated;

/// The GPU everything past the manager's passes runs on.
const GPU0: usize = 0;

/// Writes `⟨I^(xyz), d⟩` (the module's sum) into `into`, at `density` D, the
/// metric weight `w` and ω.
///
/// `density` is column-major, `w` is the fit's metric weight, and the
/// gradient's `store` and `coulomb` pairs are what [`EriManager::cubic`]
/// takes as [`EriManager::hessian`] does. `term` is the host's work for one
/// term. `scratch` holds the pass's tenants: the step's regions on every GPU
/// hold [`EriManager::cubic_scratch`]'s bytes at `coulomb`'s count, past the
/// scratch's own `past`. The manager is the SCF's, its passes over every GPU
/// with the GPU guards and the manager's in `held`; `bases` are the orbital
/// and aux sets it was built for, on `molecule`'s atoms.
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
        Bases::new(bases.0, bases.1),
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
    ) -> Self {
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
        Self {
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
    ) -> Self {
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

/// The extents a call's BLAS takes: `n_aux`, `n_occ`, a pair block's
/// `n_occ²`, a block `n_aux n_occ²` and the coordinates.
#[derive(Clone, Copy)]
struct Extents {
    q: usize,
    o: usize,
    o2: usize,
    blk: usize,
    n3: usize,
}

impl Extents {
    fn new(q: usize, o: usize, n3: usize) -> Self {
        Self {
            q,
            o,
            o2: o * o,
            blk: q * o * o,
            n3,
        }
    }
}

/// [`Extents`] with those a call's BLAS reads as its 32- and 64-bit
/// arguments: `n_aux`, `n_occ²`, the coordinates, a block and `n_aux²`.
#[derive(Clone, Copy)]
struct Blas {
    e: Extents,
    qi: i32,
    o2i: i32,
    n3i: i32,
    blkl: i64,
    q2l: i64,
}

impl Blas {
    fn new(e: Extents) -> Result<Self> {
        let (qi, o2i, n3i) = (as_i32(e.q)?, as_i32(e.o2)?, as_i32(e.n3)?);
        let (blkl, q2l) = (as_i64(e.blk)?, as_i64(e.q * e.q)?);
        Ok(Self {
            e,
            qi,
            o2i,
            n3i,
            blkl,
            q2l,
        })
    }
}

/// The SCF's manager, the dimensions it was made at and its orbital and
/// aux sets.
#[derive(Clone, Copy)]
struct Manager<'a> {
    manager: &'a EriManager,
    dims: &'a EriDims,
    bases: (&'a BasisSet, &'a BasisSet),
}

/// The orbital spaces a table is over: `n_aux`, the core and the active
/// orbitals.
#[derive(Clone, Copy)]
struct Space {
    q: usize,
    nc: usize,
    a: usize,
}

/// The functional `E_ω(γ, Γ)`: γ (`n_act²`), Γ (`n_act⁴`) and ω.
#[derive(Clone, Copy)]
struct Functional<'a> {
    gamma: &'a [f64],
    gamma2: &'a [f64],
    omega: f64,
}

/// M¹'s rows as the first-order terms read them: each atom's aux
/// functions, M¹ on gpu0 and the call's extents.
struct MetricRows<'a> {
    functions: &'a [Range<usize>],
    m1: Part<'a, f64>,
    e: Extents,
}

/// What a run's first-order fits are formed at: the metric's factor, the
/// fitted pairs and their term's weight α.
#[derive(Clone, Copy)]
struct Fitted<'a, 'p> {
    factor: &'a PartMut<'p, f64>,
    pairs: &'a PartMut<'p, f64>,
    alpha: f64,
}

/// The gradient's table (`fb_mcscf::gradient`, "The store") over the
/// pairs `from`, `(Q, x, y)` at `Q + n_aux (x + n_occ y)`, into `store`,
/// zeroed first: core row i `ω from_ij` against core j and `Σ_u from_iu
/// γ_ut` against active t, active rows t, u `−½ Σ_vw Γ_tuvw from_vw`.
fn table(
    from: &[f64],
    store: &mut [f64],
    Space { q, nc, a }: Space,
    Functional {
        gamma,
        gamma2,
        omega,
    }: Functional<'_>,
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
    space: Space,
    functional: Functional<'_>,
) {
    let Space { q, nc, a } = space;
    let Functional { gamma, omega, .. } = functional;
    let o = nc + a;
    let at = |x: usize, y: usize| q * (x + o * y);
    table(cz, store, space, functional);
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
fn symmetrized(x: &mut [f64], q: usize, o: usize) {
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
fn gauge(
    gpu: &GpuResources,
    rows: &MetricRows<'_>,
    run: &Range<usize>,
    derivative: &Part<'_, f64>,
    Fitted {
        factor,
        pairs: fitted,
        alpha,
    }: Fitted<'_, '_>,
    term: &mut PartMut<'_, f64>,
    out: &mut PartMut<'_, f64>,
) -> Status {
    let MetricRows { functions, m1, e } = rows;
    let Extents { q, o2, blk, .. } = *e;
    let (qi, o2i) = (as_i32(q)?, as_i32(o2)?);
    let s = run.len();
    let cols = as_i32(3 * s * o2)?;
    let mut t = part_mut(term, 0, 3 * s * blk);
    gpu.stream().zero(&mut t)?;
    for atom in run.clone() {
        let pa = &functions[atom];
        if pa.is_empty() {
            continue;
        }
        let qai = as_i32(pa.len())?;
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

/// `⟨W^(x,y), M^z⟩` at the transposed blocks `(st, ct)` of S and c added
/// onto the Gram matrices `gram`, z's at `z (3 n_atom)²` (the module's):
/// `(mc, ms)` take `M¹_k c` and `M¹_k S`.
fn gram_add(
    gpu: &GpuResources,
    rows: &MetricRows<'_>,
    st: &PartMut<'_, f64>,
    ct: &PartMut<'_, f64>,
    mc: &mut PartMut<'_, f64>,
    ms: &mut PartMut<'_, f64>,
    gram: &mut PartMut<'_, f64>,
) -> Status {
    let MetricRows { functions, m1, e } = rows;
    let Extents { q, o2, blk, n3, .. } = *e;
    let (qi, o2i, n3i) = (as_i32(q)?, as_i32(o2)?, as_i32(n3)?);
    let blkl = as_i64(blk)?;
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
            let (off, kk) = (o2 * pa.start, as_i32(o2 * pa.len())?);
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
                    as_i32(blk)?,
                    &part(right, off, len),
                    as_i32(blk)?,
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
