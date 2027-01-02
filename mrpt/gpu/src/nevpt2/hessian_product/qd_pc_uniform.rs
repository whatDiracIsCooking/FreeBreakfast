//! Computes PC-QD's Hessian-vector product over the uniform perturber space.
//!
//! # Uniform PC-QD
//!
//! [`qd_pc_uniform_hessian_product`] is [`qd_pc_hessian_product`] over
//! [`qd_uniform_adjoint_tangent`] (`docs/nevpt2.md`, "The uniform
//! perturber space"; `docs/nevpt2_hessian.md`, "PC"), every pair at the
//! caller's floor. The walk backwards runs each class with a solve by
//! `pc_adjoint`'s `uniform_class_walk` at h = diag of `active_hamiltonian`'s,
//! its report on, and h̄ through h after them, as
//! `pc_effective_hamiltonian_uniform_adjoint` ends; the first chunk's walk
//! keeps the base walks, each holding its matrices, every later chunk's is
//! the fixed walk at them, and each chunk's h̄ is what its walk laid, so no
//! walk runs twice. Along each direction, first `qd_hvp`'s
//! `pc_effective_hamiltonian_uniform_lifts`, ℓ and t* per class of the
//! stacked metric along the root set's path, returned; then
//! `pc_effective_hamiltonian_uniform_hvp` at those base walks and h̄. A
//! uniform lift carries no bra overlap (each root's right-hand side is a
//! column block of the one stacked metric), so the product refuses no
//! block and takes no partners: the refusal of a t* under the step's
//! bound is its caller's. Φ^SA, X and A, the root set's terms and ṗ are
//! [`qd_pc_hessian_product`]'s.

use std::cell::RefCell;
use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::phi::phi_held;
#[cfg(doc)]
use super::qd_chunk::qd_chunk;
use super::qd_chunk::{QdChunk, QdChunked, QdDirections, QdFields, QdProduct, QdSizes};
#[cfg(doc)]
use super::qd_pc::qd_pc_hessian_product;
#[cfg(doc)]
use super::qd_sc::QdScHessianProduct;
use super::qd_uniform_body::{qd_uniform_adjoint_tangent, qd_uniform_adjoint_tangent_scratch};
use super::sc::{Directions, Ends, Fields, Lens, Point, Walks, product_len};
use crate::class::{Batch, Class, shares, sizes, tuples};
use crate::functional::Functional;
use crate::inputs::{EnergyBars, EnergyInputs};
use crate::integrals::Counts;
use crate::nevpt2::adjoint::{put, read};
use crate::nevpt2::pc_adjoint::{Held, HeldPool, Pooled, uniform_adjoint_scratch, uniform_walk};
use crate::nevpt2::pc_hvp::host_end;
use crate::nevpt2::pc_lift::Lift;
#[cfg(doc)]
use crate::nevpt2::qd_adjoint::qd_adjoint;
use crate::nevpt2::qd_adjoint::{self, QdAdjoint, QdBuilt, active_hamiltonian};
use crate::nevpt2::qd_hvp::{
    pc_effective_hamiltonian_uniform_hvp, pc_effective_hamiltonian_uniform_hvp_pool,
    pc_effective_hamiltonian_uniform_hvp_scratch, pc_effective_hamiltonian_uniform_lifts,
    pc_effective_hamiltonian_uniform_lifts_scratch,
};
use crate::nevpt2::tangent::qd_uniform_outputs_len;
use crate::{class_solve, zc};

/// What [`qd_pc_uniform_hessian_product`] returns beside the product.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct QdPcUniformHessianProduct {
    /// [`qd_adjoint()`]'s at the point: the uniform walk's n² elements at
    /// the floor, ε_SA, γ̄_SA and the weights' bars.
    pub adjoint: QdAdjoint<Vec<class_solve::ClassEnergies>>,
    /// Φ^SA = ⟨z, f^SA⟩ at the point.
    pub phi: f64,
    /// Per direction, each class's Schur lift of the stacked metric in
    /// [`Class::ALL`]'s order along the root set's path, ℓ and t* in the
    /// direction's own units (the module's "Uniform PC-QD").
    pub lifts: Vec<[Lift; 8]>,
    /// ṗ_r of direction k at `k n + r`, as [`QdScHessianProduct::p_dot`].
    pub p_dot: Vec<f64>,
}

/// [`qd_pc_uniform_hessian_product`]'s name in its errors.
const QD_PC_UNIFORM_WHO: &str = "nevpt2::qd_pc_uniform_hessian_product";

/// The `(device, pinned)` doubles past the uniform PC-QD product's held
/// head: the more of [`qd_uniform_adjoint_tangent_scratch`]'s at the
/// uniform walk backwards', its second order's and the lifts', and Φ^SA's
/// tangent's, `zc` being [`zc::adjoint_scratch`]'s at the roots; pinned,
/// under [`Batch::Budget`], [`host_end`]'s at least.
fn qd_pc_uniform_product_work(
    f: &Functional,
    roots: usize,
    n_det: usize,
    (batch, lwork): (Batch, usize),
    zc: (usize, usize, usize),
) -> Result<(usize, usize)> {
    let c = &f.counts;
    let (ad, ap) = uniform_adjoint_scratch(c, roots, batch, lwork)?;
    let (hd, hp) = pc_effective_hamiltonian_uniform_hvp_scratch(c, roots, batch, lwork)?;
    let (ld, lp) = pc_effective_hamiltonian_uniform_lifts_scratch(c, n_det, roots, lwork)?;
    let walks = (ad.max(hd).max(ld), ap.max(hp).max(lp).max(c.act.pow(4)));
    let stage = |walks| qd_uniform_adjoint_tangent_scratch(f, roots, n_det, walks);
    let (td, tp) = stage(walks)?;
    let (work, pinned) = (td.max(phi_held(f, roots * n_det) + zc.0), tp.max(zc.1));
    let end = host_end(
        c,
        batch,
        work,
        |device| Ok(stage((device, 0))?.0),
        |batch| pc_effective_hamiltonian_uniform_hvp_scratch(c, roots, batch, lwork),
    )?;
    Ok((work, pinned.max(end)))
}

/// The uniform QD product's held head that no set takes: the builders'
/// value, Ē, Ė, the base adjoint, the moved ẏ, 𝒲 and four n × n overlaps,
/// and the most unused doubles `sc`'s "The even carve" leaves after the two
/// runs of directions and before the work.
fn qd_uniform_product_fixed(f: &Functional, roots: usize, n_det: usize) -> usize {
    let (m, q, a) = (f.n_mo(), f.counts.aux, f.counts.act);
    let bars = qd_adjoint::arrays_len(f, roots).1;
    let tenants = qd_uniform_outputs_len(f, roots)
        + 2 * bars
        + m * m
        + q * m * m
        + 2 * roots * n_det
        + a * a
        + 4 * roots * roots;
    tenants + 2 + tenants % 2
}

/// One direction's share of the uniform QD product's held head: its
/// tangent and its u.
fn qd_uniform_product_set(f: &Functional, roots: usize, n_det: usize) -> usize {
    qd_uniform_outputs_len(f, roots) + roots * n_det
}

/// Returns the `(device, pinned, host work)` doubles of scratch
/// [`qd_pc_uniform_hessian_product`] takes at `f`'s shape over `roots`
/// roots and `count` directions.
///
/// It takes them at the sigma `sigma` lays out, the walk's `batch` and
/// `lwork`, syevd's work at every order up to the stacks'. They are the
/// held head (the uniform builders' value, Ē and one direction's Ė, the
/// base adjoint, the moved ẏ, 𝒲 and the roots' overlaps, and a direction's
/// tangent and generator u each) beside the more of
/// [`qd_uniform_adjoint_tangent_scratch`]'s at the uniform walks and lifts
/// and Φ^SA's at the roots; the host end the more of theirs, `n_act⁴` at
/// least; and the host work [`zc::adjoint`]'s at the roots. The caller
/// adds one `i32` on the device and one pinned. A smaller scratch is taken
/// in chunks of directions, at least one direction's.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mrpt::functional::Functional;
/// use fb_mrpt::integrals::{Counts, TILE_BYTES};
/// use fb_mrpt::nevpt2::hessian_product::{
///     qd_pc_hessian_product_scratch, qd_pc_uniform_hessian_product_scratch,
/// };
/// use fb_mrpt::class::Batch;
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let one = qd_pc_uniform_hessian_product_scratch(&f, &sigma, 2, 1, (Batch::Width(0), 64)).unwrap();
/// let more = qd_pc_uniform_hessian_product_scratch(&f, &sigma, 2, 3, (Batch::Width(0), 64)).unwrap();
/// // Each direction holds its tangent, the pairs' f3s among it.
/// assert!(more.0 >= one.0 + 2 * 2 * 2 * 4usize.pow(6));
/// ```
///
/// # Errors
/// The walks' scratch's and [`qd_uniform_adjoint_tangent_scratch`]'s.
pub fn qd_pc_uniform_hessian_product_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    roots: usize,
    count: usize,
    (batch, lwork): (Batch, usize),
) -> Result<(usize, usize, usize)> {
    let n_det = sigma.dim(fb_ci::sigma::Layout::Full);
    let zc = zc::adjoint_scratch(f, roots, sigma);
    let (work, pinned) = qd_pc_uniform_product_work(f, roots, n_det, (batch, lwork), zc)?;
    Ok((
        qd_uniform_product_fixed(f, roots, n_det)
            + count * qd_uniform_product_set(f, roots, n_det)
            + work,
        pinned,
        zc.2,
    ))
}

/// Returns the slabs, in doubles, of the [`HeldPool`]
/// [`qd_pc_uniform_hessian_product`] holds its base walks' reports on and
/// lends its hvp's from (the module's "Uniform PC-QD").
///
/// They are over `counts` at `roots` roots:
/// [`pc_effective_hamiltonian_uniform_hvp_pool`]'s, then every class with
/// a solve and a tuple its base walk's seven, at `m` kept modes of the
/// stack's `roots · d`, charged at `m = roots · d`: U, V, M and M_Δ
/// `(roots d)²` each, its rows, y and ȳ, `roots · shares · tuples · roots
/// d` each, and Δ `tuples`. A step's `mem_budget` makes each through its
/// `Budget`; the base walks are held across the call and every slab is
/// back by its return.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::hessian_product::qd_pc_uniform_hessian_product_pool;
/// use fb_mrpt::nevpt2::qd_hvp::pc_effective_hamiltonian_uniform_hvp_pool;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let hvp = pc_effective_hamiltonian_uniform_hvp_pool(&counts, 2).count();
/// // Seven classes with a solve, seven slabs each.
/// assert_eq!(qd_pc_uniform_hessian_product_pool(&counts, 2).count(), hvp + 7 * 7);
/// // Sr's stack is 2 · 27 on a side.
/// assert_eq!(qd_pc_uniform_hessian_product_pool(&counts, 2).max(), Some(54 * 54));
/// ```
pub fn qd_pc_uniform_hessian_product_pool(
    counts: &Counts,
    roots: usize,
) -> impl Iterator<Item = usize> {
    let hvp = pc_effective_hamiltonian_uniform_hvp_pool(counts, roots);
    let counts = *counts;
    let bases = (Class::ALL.into_iter())
        .filter(|&c| c != Class::Sijrs)
        .flat_map(move |c| {
            let (d, extent) = sizes(c, &counts);
            let count = tuples(c, &counts, extent);
            let big = roots * d;
            let rows = roots * shares(c) * count * big;
            std::iter::repeat_n(big * big, 4)
                .chain([rows, rows, count])
                .filter(move |&len| len > 0 && count > 0)
        });
    hvp.chain(bases)
}

/// What the uniform walks read, and hold between the walk backwards and
/// the directions': the first chunk's base walks, a class each in
/// [`Class::ALL`]'s order, on the pool's slabs, the h̄ the last walk
/// backwards laid, and the solver's flag.
struct UniformWalks<'r, 's, I> {
    gpu: &'r GpuResources,
    counts: Counts,
    strings: (&'r DeviceStringSet<'r>, &'r DeviceStringSet<'r>),
    /// The roots, stacked.
    vectors: Part<'r, f64>,
    /// H̄ = W.
    w: &'r [f64],
    batch: Batch,
    floor: f64,
    pool: &'r HeldPool,
    /// Every direction's raw ċ.
    raw: Part<'r, f64>,
    /// The direction the next second walk runs along, of all of them.
    next: usize,
    bases: Vec<Held<Pooled>>,
    h_bar: Vec<f64>,
    info: PartMut<'s, i32>,
    host_info: &'s mut Option<I>,
}

impl<I: HostSliceMut<i32> + DerefMut<Target = [i32]>> UniformWalks<'_, '_, I> {
    /// The uniform couplings backwards at H̄ = W over `pairs` (n × n, as
    /// [`qd_adjoint::pc_effective_hamiltonian_uniform_adjoint`] takes
    /// them) at the floor onto the room's bars and Λ; returns the n²
    /// elements.
    ///
    /// Each class is `pc_adjoint::uniform_class_walk`'s at h = diag of
    /// [`qd_adjoint::active_hamiltonian`]'s, the h
    /// [`pc_effective_hamiltonian_uniform_hvp`] takes, then h̄ goes
    /// through h. The first chunk's walk is the base walk, its report on
    /// the pool's slabs, and is kept; every later chunk's is the fixed
    /// walk at it, so every chunk of directions reads one set of matrices
    /// (`docs/nevpt2_hessian.md`, "PC"). The h̄ the classes laid is kept
    /// for the second order.
    #[expect(
        clippy::disallowed_macros,
        reason = "h, h̄ and the n² elements of eight classes on the host"
    )]
    #[track_caller]
    fn back<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &mut self,
        qd: &QdBuilt<'_>,
        pairs: &[EnergyInputs<'_>],
        room: UniformRoom<'_, '_, '_, '_, H>,
    ) -> Result<Vec<class_solve::ClassEnergies>> {
        let UniformRoom {
            bars,
            lambda: (lambda, frozen),
            host,
            scratch,
        } = room;
        let (nn, w) = (pairs.len(), self.w);
        let n = nn.isqrt();
        let fill = self.bases.is_empty();
        if n == 0 || n * n != nn || w.len() != nn || bars.len() != nn {
            return Err(Error::config(format!(
                "{QD_PC_UNIFORM_WHO}: {nn} pairs take n × n of them, a W and a bar set each; \
                 given W of {} and {} bar sets",
                w.len(),
                bars.len()
            )));
        }
        if !fill && self.bases.len() != Class::ALL.len() {
            return Err(Error::config(format!(
                "{QD_PC_UNIFORM_WHO}: {} held walks for {} classes",
                self.bases.len(),
                Class::ALL.len()
            )));
        }
        let whole = active_hamiltonian(self.gpu, pairs, host)?;
        let h: Vec<f64> = (0..nn)
            .map(|at| if at % (n + 1) == 0 { whole[at] } else { 0.0 })
            .collect();
        let refs: Vec<&EnergyInputs<'_>> = pairs.iter().collect();
        let blocks = qd.blocks();
        let mut h_bar = vec![0.0; nn];
        let mut columns = Vec::new();
        let mut bases = Vec::new();
        for (x, &class) in Class::ALL.iter().enumerate() {
            // Sijrs has no solve to hold.
            let at = (class != Class::Sijrs && !fill).then(|| &self.bases[x]);
            let (column, base) = uniform_walk(
                self.gpu,
                class,
                &self.counts,
                &blocks,
                &refs,
                (&h, w),
                (self.batch, self.floor),
                (at, None),
                fill.then_some(self.pool),
                bars,
                &mut h_bar,
                (&mut *lambda, frozen),
                (&mut *host, &mut *self.host_info),
                &mut *scratch,
                &mut self.info,
            )?;
            columns.push(column);
            if fill {
                bases.push(base);
            }
        }
        uniform_through_h(self.gpu, pairs, &h_bar, bars, host)?;
        let elements = (0..nn)
            .map(|at| {
                let classes: Vec<class_solve::ClassEnergy> =
                    columns.iter().map(|of| of[at].clone()).collect();
                let total = classes.iter().map(|c| c.energy).sum();
                let classes = <[class_solve::ClassEnergy; 8]>::try_from(classes).map_err(|_| {
                    Error::config(format!("{QD_PC_UNIFORM_WHO}: not eight classes"))
                })?;
                Ok(class_solve::ClassEnergies { classes, total })
            })
            .collect::<Result<Vec<_>>>()?;
        // The first chunk's base walks are kept; every later chunk's are
        // the fixed walks at them.
        if fill {
            self.bases = bases;
        }
        self.h_bar = h_bar;
        Ok(elements)
    }

    /// The Schur lift of the stacked metric, then the uniform walk's
    /// second order over the base walks, along the next direction; returns
    /// the direction's lifts.
    fn second<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &mut self,
        along: &UniformAlong<'_, '_>,
        room: UniformRoom<'_, '_, '_, '_, H>,
    ) -> Result<[Lift; 8]> {
        let UniformRoom {
            bars,
            lambda: (lambda, frozen),
            host,
            scratch,
        } = room;
        let at = self.next;
        self.next += 1;
        let (raw, ny) = (self.raw, self.vectors.len());
        // The Schur lift of the stacked metric, before the walk: no bra
        // overlaps a ket's null modes, so no block is refused here.
        let lift = pc_effective_hamiltonian_uniform_lifts(
            self.gpu,
            (&self.counts, self.strings),
            along.x_pairs,
            self.floor,
            self.vectors,
            &[(along.dot_pairs, part(&raw, at * ny, ny))],
            (&mut *host, &mut *self.host_info),
            (&mut *scratch, &mut self.info),
        )?
        .pop()
        .ok_or_else(|| {
            Error::config(format!("{QD_PC_UNIFORM_WHO}: the lifts gave no direction"))
        })?;
        pc_effective_hamiltonian_uniform_hvp(
            self.gpu,
            &self.counts,
            &along.x.blocks(),
            along.x_pairs,
            self.w,
            (self.batch, self.floor),
            (&self.bases, &self.h_bar, self.pool),
            &[(&along.dot.blocks(), along.dot_pairs)],
            bars,
            (std::slice::from_mut(lambda), frozen),
            (&mut *host, &mut *self.host_info),
            (&mut *scratch, &mut self.info),
        )?;
        Ok(lift)
    }
}

/// The directions one chunk of [`qd_pc_uniform_hessian_product`] takes in
/// `room` doubles of scratch at the point `at`, of `count`.
///
/// # Errors
/// `InvalidConfig` for a room under one direction's; the walks' scratch's.
fn uniform_width(
    at: &Point<'_>,
    sigma: &Sigma<'_>,
    batch: Batch,
    lwork: usize,
    count: usize,
    room: usize,
) -> Result<usize> {
    let (f, n) = (at.f, at.weights.len());
    let n_det = at.vector.len() / n.max(1);
    let layout = fb_ci::sigma::Layout::Full;
    let zc = zc::lens(
        f,
        n,
        (
            sigma.dim(layout),
            sigma.scratch_len(layout),
            sigma.staging_len(),
        ),
    );
    let (need, _) = qd_pc_uniform_product_work(f, n, n_det, (batch, lwork), zc)?;
    let (fixed, per) = (
        qd_uniform_product_fixed(f, n, n_det),
        qd_uniform_product_set(f, n, n_det),
    );
    let width = (room.saturating_sub(fixed + need) / per).min(count);
    if (count > 0 && width == 0) || room < fixed + need {
        return Err(Error::config(format!(
            "{QD_PC_UNIFORM_WHO}: the scratch is {room} doubles, under the {} one direction takes",
            fixed + need + per
        )));
    }
    Ok(width)
}

/// `h_bar` (n × n) through h_rs = ½ (a_rs + a_sr), a_rs = ⟨h1e − ½ K,
/// dm1_rs⟩ + ½ ⟨(tu|vw), dm2_rs⟩, `K_ps = Σ_k (pk|ks)`, onto `bars` as
/// [`qd_adjoint::pc_effective_hamiltonian_uniform_adjoint`] ends: onto
/// the first set's h1e and h2e bars from each pair's dm1 and dm2, and onto
/// pair (r, s)'s dm1 and dm2 bars from the shared h1e and h2e.
///
/// # Errors
/// A read's, a copy's or a permute's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[expect(
    clippy::disallowed_macros,
    reason = "K and Σ h̄ dm1, n_act² doubles on the host"
)]
#[track_caller]
fn uniform_through_h<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    pairs: &[EnergyInputs<'_>],
    h_bar: &[f64],
    bars: &mut [EnergyBars<'_>],
    host: &mut Option<H>,
) -> Status {
    let n = pairs.len().isqrt();
    let fields = &pairs[0];
    let a = fields.h1e.len().isqrt();
    let h2e = read(gpu, host, &fields.h2e)?;
    // K_ps = Σ_k h2e[p, k, k, s].
    let k: Vec<f64> = (0..a * a)
        .map(|ps| {
            let (p, s) = (ps / a, ps % a);
            (0..a).map(|x| h2e[((p * a + x) * a + x) * a + s]).sum()
        })
        .collect();
    let square = Block::whole(&[a, a]);
    let four = Block::whole(&[a; 4]);
    let swapped = four.permuted(&[0, 2, 1, 3]);
    let mut dm1_sum = vec![0.0; a * a];
    for (at, pair) in pairs.iter().enumerate() {
        let e_bar = 0.5 * (h_bar[at] + h_bar[(at % n) * n + at / n]);
        let first = &mut bars[0];
        permute(
            gpu,
            e_bar,
            (&pair.dm1, &square),
            1.0,
            (&mut first.h1e, &square),
        )?;
        permute(
            gpu,
            0.5 * e_bar,
            (&pair.dm2, &swapped),
            1.0,
            (&mut first.h2e, &four),
        )?;
        let mine = &mut bars[at];
        permute(
            gpu,
            e_bar,
            (&fields.h1e, &square),
            1.0,
            (&mut mine.dm1, &square),
        )?;
        permute(
            gpu,
            0.5 * e_bar,
            (&fields.h2e, &swapped),
            1.0,
            (&mut mine.dm2, &four),
        )?;
        let dm1 = read(gpu, host, &pair.dm1)?;
        for (sum, d) in dm1_sum.iter_mut().zip(&dm1) {
            *sum += e_bar * d;
        }
        let mut bar = read(gpu, host, &mine.dm1)?;
        for (b, k) in bar.iter_mut().zip(&k) {
            *b -= 0.5 * e_bar * k;
        }
        put(gpu, host, &mut mine.dm1, bar.into_iter())?;
    }
    let first = &mut bars[0];
    let mut bar = read(gpu, host, &first.h2e)?;
    for (at, b) in bar.iter_mut().enumerate() {
        let (p, q, r, s) = (at / a.pow(3), (at / (a * a)) % a, (at / a) % a, at % a);
        if q == r {
            *b -= 0.5 * dm1_sum[p * a + s];
        }
    }
    put(gpu, host, &mut first.h2e, bar.into_iter())
}

/// Returns uniform PC-QD-NEVPT2's Hessian-vector product of E\[W\] + Φ^SA
/// in (h, B, {c_r}) and, with a weight slot, in the weights (the module's
/// "Uniform PC-QD").
///
/// It is [`qd_pc_hessian_product`] over [`qd_uniform_adjoint_tangent`],
/// the uniform walk in the pair walk's place, every pair at the
/// conditioning floor `floor` (`[hessian] pc_floor`), `lwork` as
/// [`qd_pc_uniform_hessian_product_scratch`] takes it.
///
/// Its arguments are [`qd_pc_hessian_product`]'s but the partners, which it
/// takes none of, and the product, its layout and ṗ the same. It returns
/// [`qd_adjoint()`]'s result over the uniform elements, Φ^SA, each
/// direction's lifts and ṗ. The host end and `work` hold
/// [`qd_pc_uniform_hessian_product_scratch`]'s, `info` and `host_info` one
/// `i32` each, and `pool` [`qd_pc_uniform_hessian_product_pool`]'s slabs
/// at the roots (the base walks' reports and the hvp's), every one back in
/// it by the return; the directions are taken in chunks
/// of the most `scratch` holds.
///
/// # Errors
/// `InvalidConfig`, before the adjoint runs, for a scratch under one
/// direction's, an extent past the BLAS's 32-bit dispatch, or two roots
/// whose overlap is more than 1e-10 from δ_rs; then
/// [`qd_uniform_adjoint_tangent`]'s, the uniform walks' (a class the
/// energy refuses, a stack kept under 1e-10 of its metric's largest
/// eigenvalue, `Numerical` naming the class), the lifts',
/// [`zc::adjoint`]'s, Φ^SA's and [`source_tangent`]'s; a gemm's, a read's,
/// a copy's or a permute's failure.
///
/// # Panics
/// [`qd_uniform_adjoint_tangent`]'s; if the host end is not home: an
/// earlier read failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the product is all-electron")]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(z.len(), f.n_mo() * f.n_mo()),
    "h and z are n_mo²"
)]
#[debug_requires(
    eq!(b_mo.len(), f.counts.aux * f.n_mo() * f.n_mo()),
    "B is n_aux n_mo²"
)]
#[debug_requires(
    eq!(vectors.len(), weights.len() * sigma.dim(fb_ci::sigma::Layout::Full))
        && eq!(w.len(), weights.len() * weights.len()),
    "a vector a weight, and W n × n"
)]
#[debug_requires(
    (0..weights.len()).all(|i| (0..i).all(|j| {
        w[i * weights.len() + j] == w[j * weights.len() + i]
    })),
    "W is symmetric"
)]
#[debug_requires(
    eq!(directions.0.len() % h_mo.len(), 0)
        && eq!(directions.1.len() * h_mo.len(), directions.0.len() * b_mo.len())
        && eq!(directions.2.len() * h_mo.len(), directions.0.len() * vectors.len()),
    "ḣ, Ḃ and every ċ_r are whole directions"
)]
#[debug_requires(
    eq!(
        directions.3.map_or(directions.0.len() * weights.len(), |w| w.len() * h_mo.len()),
        directions.0.len() * weights.len()
    ),
    "ẇ is one number a root and direction"
)]
#[debug_requires(
    directions.3.is_none_or(|w| w.chunks(weights.len().max(1)).all(|d| {
        d.iter().sum::<f64>().abs() <= 1e-12 * d.iter().map(|x| x.abs()).sum::<f64>()
    })),
    "each direction's ẇ sums to 0, so the weights stay an average"
)]
#[debug_requires(
    eq!(
        product.len(),
        directions.0.len() / h_mo.len() * product_len(f, vectors.len())
    ),
    "product holds every direction's"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "qd_pc_hessian_product's but the partners"
)]
#[expect(
    clippy::type_complexity,
    reason = "the directions with their weight slot, as qd_uniform_adjoint_tangent takes them"
)]
#[track_caller]
#[expect(
    clippy::float_cmp,
    reason = "the contract asks the exact symmetry its caller builds, element copied to element"
)]
pub fn qd_pc_uniform_hessian_product<H, I>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (weights, vectors): (&[f64], Part<'_, f64>),
    (w, z): (&[f64], Part<'_, f64>),
    (batch, floor, lwork): (Batch, f64, usize),
    directions: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
    product: &mut impl DeviceSliceMut<f64>,
    (host, host_info, work, pool): (&mut Option<H>, &mut Option<I>, &mut [f64], &HeldPool),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<QdPcUniformHessianProduct>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (h_dot, b_dot, c_dot, w_dot) = directions;
    let directions = Directions::from((h_dot, b_dot, c_dot));
    let (m, q, n) = (f.n_mo(), f.counts.aux, weights.len());
    let ny = vectors.len();
    let (m2, bq) = (m * m, q * m * m);
    let count = directions.h.len() / m2;
    let per = Lens {
        h: m2,
        b: bq,
        c: ny,
    };
    let point = Point {
        f,
        h_mo,
        b_mo,
        strings,
        weights,
        vector: vectors,
        z,
        who: QD_PC_UNIFORM_WHO,
    };
    let width = uniform_width(&point, sigma, batch, lwork, count, scratch.len())?;

    let walks = RefCell::new(UniformWalks {
        gpu,
        counts: f.counts,
        strings,
        vectors,
        w,
        batch,
        floor,
        pool,
        raw: directions.c,
        next: 0,
        bases: Vec::new(),
        h_bar: Vec::new(),
        info: part_mut(info, 0, 1),
        host_info,
    });
    #[expect(clippy::disallowed_methods, reason = "a direction's lifts")]
    let mut lifts = Vec::with_capacity(count);
    #[expect(clippy::disallowed_methods, reason = "ṗ, n numbers a direction")]
    let mut p_dot = Vec::with_capacity(count * n);
    let mut first = None;
    let mut k = 0;
    loop {
        let width = width.min(count - k);
        walks.borrow_mut().next = k;
        let chunked = qd_uniform_chunk(
            gpu,
            point,
            &mut *sigma,
            QdDirections {
                set: directions.run(k, width, per),
                w_dot: w_dot.map(|w| &w[k * n..(k + width) * n]),
            },
            QdProduct {
                product: &mut *product,
                count,
                k,
            },
            Ends {
                host: &mut *host,
                work: &mut *work,
                scratch: &mut *scratch,
            },
            Walks {
                back: |qd: &QdBuilt<'_>,
                       pairs: &[EnergyInputs<'_>],
                       room: UniformRoom<'_, '_, '_, '_, H>| {
                    walks.borrow_mut().back(qd, pairs, room)
                },
                second: |along: UniformAlong<'_, '_>, room: UniformRoom<'_, '_, '_, '_, H>| {
                    walks.borrow_mut().second(&along, room)
                },
            },
        )?;
        lifts.extend(chunked.reports);
        p_dot.extend(chunked.p_dot);
        first.get_or_insert((chunked.adjoint, chunked.phi));
        k += width;
        if k >= count {
            break;
        }
    }
    let (adjoint, phi) =
        first.ok_or_else(|| Error::config(format!("{QD_PC_UNIFORM_WHO}: no chunk ran")))?;
    Ok(QdPcUniformHessianProduct {
        adjoint,
        phi,
        lifts,
        p_dot,
    })
}

/// What a uniform walk writes: a pair's bars each, Λ at its frozen
/// offset, the host end and the scratch.
struct UniformRoom<'r, 'b, 'l, 's, H> {
    bars: &'r mut [EnergyBars<'b>],
    lambda: (&'r mut PartMut<'l, f64>, usize),
    host: &'r mut Option<H>,
    scratch: &'r mut PartMut<'s, f64>,
}

/// What a uniform walk's second order reads: the builders' value and the
/// direction's tangent, each with its pairs.
struct UniformAlong<'r, 'a> {
    x: &'r QdBuilt<'a>,
    x_pairs: &'r [EnergyInputs<'a>],
    dot: &'r QdBuilt<'a>,
    dot_pairs: &'r [EnergyInputs<'a>],
}

/// One chunk of a uniform QD product's directions into the chunk's fields
/// of the product, the uniform walk backwards and its second order
/// `walks`: [`qd_chunk`] over [`qd_uniform_adjoint_tangent`] and no
/// partners.
#[track_caller]
fn qd_uniform_chunk<H, S, P, W, V, T, R>(
    gpu: &GpuResources,
    at: Point<'_>,
    sigma: &mut Sigma<'_>,
    directions: QdDirections<'_>,
    product: QdProduct<'_, P>,
    ends: Ends<'_, H, S>,
    walks: Walks<W, V>,
) -> Result<QdChunked<T, R>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    S: DeviceSliceMut<f64>,
    P: DeviceSliceMut<f64>,
    W: FnOnce(&QdBuilt<'_>, &[EnergyInputs<'_>], UniformRoom<'_, '_, '_, '_, H>) -> Result<T>,
    V: FnMut(UniformAlong<'_, '_>, UniformRoom<'_, '_, '_, '_, H>) -> Result<R>,
{
    let w = directions.set.h.len() / (at.f.n_mo() * at.f.n_mo());
    product.chunk(&at, w, |fields: QdFields<'_, '_>| {
        uniform_chunk_fields(gpu, at, sigma, directions, fields.fields, ends, walks)
    })
}

/// [`qd_uniform_chunk`] at the chunk's fields `fields`: the extents, the
/// carve of the scratch and the stages in order.
#[track_caller]
fn uniform_chunk_fields<H, S, W, V, T, R>(
    gpu: &GpuResources,
    at: Point<'_>,
    sigma: &mut Sigma<'_>,
    directions: QdDirections<'_>,
    mut fields: Fields<'_, '_>,
    ends: Ends<'_, H, S>,
    walks: Walks<W, V>,
) -> Result<QdChunked<T, R>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    S: DeviceSliceMut<f64>,
    W: FnOnce(&QdBuilt<'_>, &[EnergyInputs<'_>], UniformRoom<'_, '_, '_, '_, H>) -> Result<T>,
    V: FnMut(UniformAlong<'_, '_>, UniformRoom<'_, '_, '_, '_, H>) -> Result<R>,
{
    let n = QdSizes::of(&at, &directions.set)?;
    let Ends {
        host,
        work,
        scratch,
    } = ends;

    // `sc`'s "The even carve": one unused double after an odd run of
    // directions, and the work at an even offset.
    let outputs = qd_uniform_outputs_len(at.f, n.n);
    let bars_len = qd_adjoint::arrays_len(at.f, n.n).1;
    let room = scratch.len();
    let (value, mut rest) = split_at_mut(scratch, outputs);
    let (tangents, mut rest) = split_at_mut(&mut rest, n.count * outputs);
    let (_, mut rest) = split_at_mut(&mut rest, n.count * outputs % 2);
    let (bars, mut rest) = split_at_mut(&mut rest, bars_len);
    let (bar_dot, mut rest) = split_at_mut(&mut rest, bars_len);
    let (h_bar, mut rest) = split_at_mut(&mut rest, n.m2);
    let (lambda, mut rest) = split_at_mut(&mut rest, n.bq);
    let (y, mut rest) = split_at_mut(&mut rest, n.ny);
    let (moved, mut rest) = split_at_mut(&mut rest, n.ny);
    let (u, mut rest) = split_at_mut(&mut rest, n.count * n.ny);
    let (_, mut rest) = split_at_mut(&mut rest, n.count * n.ny % 2);
    let (w_act, mut rest) = split_at_mut(&mut rest, n.a * n.a);
    let (gram, mut rest) = split_at_mut(&mut rest, 4 * n.n * n.n);
    let odd = (room - rest.len()) % 2;
    let (_, work_d) = split_at_mut(&mut rest, odd);
    let mut c = QdChunk {
        gpu,
        at,
        directions,
        n,
        outputs,
        host,
        value,
        tangents,
        bars,
        bar_dot,
        h_bar,
        lambda,
        y,
        moved,
        u,
        w_act,
        gram,
        work: work_d,
    };

    let s = c.orthonormal()?;
    c.generators()?;
    let (adjoint, reports, mut p_dot) = uniform_adjoint(&mut c, &mut fields, walks)?;
    let phi = c.tail(sigma, &mut fields, None, &s, &mut p_dot, work)?;
    Ok(QdChunked {
        adjoint,
        phi,
        reports,
        p_dot,
    })
}

/// E\[W\]'s adjoint over the uniform pairs and its tangent along (ḣ, Ḃ,
/// u) onto `fields`, at the chunk `c`'s tenants; returns [`qd_adjoint()`]'s
/// result, each direction's walk result and ṗ.
#[track_caller]
fn uniform_adjoint<H, W, V, T, R>(
    c: &mut QdChunk<'_, '_, H>,
    fields: &mut Fields<'_, '_>,
    walks: Walks<W, V>,
) -> Result<(QdAdjoint<T>, Vec<R>, Vec<f64>)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    W: FnOnce(&QdBuilt<'_>, &[EnergyInputs<'_>], UniformRoom<'_, '_, '_, '_, H>) -> Result<T>,
    V: FnMut(UniformAlong<'_, '_>, UniformRoom<'_, '_, '_, '_, H>) -> Result<R>,
{
    let (at, directions) = (c.at, c.directions);
    let Walks {
        back,
        second: mut hvp,
    } = walks;
    qd_uniform_adjoint_tangent(
        c.gpu,
        at.f,
        at.weights,
        (at.h_mo, at.b_mo),
        at.strings,
        &at.vector,
        (
            directions.set.h,
            directions.set.b,
            part(&c.u, 0, c.n.count * c.n.ny),
            directions.w_dot,
        ),
        (
            |x: &QdBuilt<'_>,
             pairs: &[EnergyInputs<'_>],
             bars: &mut [EnergyBars<'_>],
             lambda: (&mut PartMut<'_, f64>, usize),
             host: &mut Option<H>,
             scratch: &mut PartMut<'_, f64>| {
                back(
                    x,
                    pairs,
                    UniformRoom {
                        bars,
                        lambda,
                        host,
                        scratch,
                    },
                )
            },
            |(x, x_pairs): (&QdBuilt<'_>, &[EnergyInputs<'_>]),
             (dot, dot_pairs): (&QdBuilt<'_>, &[EnergyInputs<'_>]),
             bars: &mut [EnergyBars<'_>],
             lambda: (&mut PartMut<'_, f64>, usize),
             host: &mut Option<H>,
             scratch: &mut PartMut<'_, f64>| {
                hvp(
                    UniformAlong {
                        x,
                        x_pairs,
                        dot,
                        dot_pairs,
                    },
                    UniformRoom {
                        bars,
                        lambda,
                        host,
                        scratch,
                    },
                )
            },
        ),
        (&mut c.value, &mut c.tangents, &mut c.bars, &mut c.bar_dot),
        (&mut c.h_bar, &mut c.lambda, &mut c.y),
        (&mut *fields.h, &mut *fields.lambda, &mut *fields.y),
        c.host,
        &mut c.work,
    )
}
