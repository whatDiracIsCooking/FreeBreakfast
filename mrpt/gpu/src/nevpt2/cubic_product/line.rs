//! Holds a single state's second line tangent: one body over SC's or PC's
//! walks, its scratch and its even stencil over the reverse pass.
//!
//! # The line on the bars
//!
//! The adjoint is Jᵀ Ē, Ē the class walk's bars on the builders' outputs
//! and J their Jacobian, so along a straight line e of (h, B, c) its second
//! derivative is J̈ᵀ Ē + 2 J̇ᵀ Ė + Jᵀ Ë (eq. `line`). All three are the second
//! derivative at 0 of one function,
//!
//! ```text
//! g(t) = J(I + t e)ᵀ (Ē + t Ė + ½ t² Ë)
//! ```
//!
//! [`sc_adjoint`]'s reverse pass at the shifted inputs seeded with the bars'
//! Taylor line in the walk's place. Ė is the walk's second order
//! ([`class_energies_hvp_partnered`]) and Ë [`class_energy_second`] of every
//! class along [`builders_tangent`]'s and [`builders_second`]'s outputs, the
//! class multipliers differentiated analytically there. At fixed bars J is a
//! polynomial of degree at most four along the line (the builders' outputs
//! are of degree five, [`builders_second`]), so g is of degree six and the
//! even stencil
//!
//! ```text
//! Σ_k w_k [g(k t) + g(−k t) − 2 g(0)] / (k t)²,   k = 1, 2, 3,   w = (3/2, −3/5, 1/10)
//! ```
//!
//! exact through degree seven, is its second derivative exactly, not a
//! difference: the step is chosen for rounding alone, the power of two
//! nearest an eighth of the smallest of ‖h‖ / ‖ḣ‖, ‖B‖ / ‖Ḃ‖ and 1 / ‖u‖.
//! Seven reverse passes, the centre's at Ē. The walk's bars on B's blocks
//! reach Λ by a constant map, so their second derivative is Ë's alone,
//! which [`class_energy_second`] adds onto Λ̈ before the passes.
//!
//! **Φ's share** at fixed z^c is a cubic along the same line, Φ reading no
//! h, so the same stencil over [`zc::adjoint`] at the shifted (B, c) is its
//! second derivative exactly, each rung at z scaled by its weight, since
//! Φ's adjoint is linear in z; h̄^Φ = z does not move.
//!
//! # X and A
//!
//! The orbital source term X = 2 h h̄ + 2 Σ_L B^L Λ_L at the summed adjoint
//! has the second derivative
//!
//! ```text
//! Ẍ = 2 h ḧ̄ + 2 Σ_L B^L Λ̈_L + 4 ḣ ḣ̄ + 4 Σ_L Ḃ^L Λ̇_L,    Ä = Ẍ − Ẍᵀ
//! ```
//!
//! along the straight (h, B) of the line, which is [`source_tangent`] at
//! the first tangents doubled in the adjoint's place.

use std::ops::DerefMut;

use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_T, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

mod stages;

use crate::functional::Functional;
use crate::inputs::{EnergyBars, EnergyInputs};
use crate::integrals::MoBlocks;
#[cfg(doc)]
use crate::nevpt2::adjoint::sc_adjoint;
use crate::nevpt2::adjoint::{Built, Field, Shape, read};
use crate::nevpt2::hessian_product::phi_tangent_scratch;
#[cfg(doc)]
use crate::nevpt2::hessian_product::{adjoint_tangent, phi_tangent, source_tangent};
use crate::nevpt2::sc::ClassEnergies;
#[cfg(doc)]
use crate::nevpt2::sc_hvp::class_energies_hvp_partnered;
#[cfg(doc)]
use crate::nevpt2::sc_second::class_energy_second;
#[cfg(doc)]
use crate::nevpt2::tangent::{builders_second, builders_tangent};
use crate::zc;

/// How far |c|² may sit from 1, [`sc_hessian_product`](crate::nevpt2::hessian_product::sc_hessian_product)'s bound.
const UNIT: f64 = 1e-10;

/// The even stencil's weights, rung k = 1, 2, 3 (the module's "The line on
/// the bars").
pub(super) const WEIGHTS: [f64; 3] = [1.5, -0.6, 0.1];

/// The walk's bars' fields in [`EnergyBars`]' order.
const WALK: [Field; 10] = [
    Field::H1e,
    Field::H2e,
    Field::Sr,
    Field::Si,
    Field::Sir,
    Field::Dm1,
    Field::Dm2,
    Field::Dm3,
    Field::F3ca,
    Field::F3ac,
];

/// Each walk field's run in a set of the walk's bars, laid one after
/// another in [`WALK`]'s order.
pub(super) fn runs(s: &Shape) -> [(usize, usize); 10] {
    let mut at = 0;
    WALK.map(|field| {
        let len = s.run(field).1;
        at += len;
        (at - len, len)
    })
}

/// The doubles of one set of the walk's bars.
fn walk_len(s: &Shape) -> usize {
    runs(s).iter().map(|r| r.1).sum()
}

/// The held head over `n_det` determinants: the two stacked directions
/// (the line and the curve's (0, 0, ĉ″)), the builders' value and two
/// sets of outputs, the bars and their tangent, the base adjoint and its
/// two first tangents, the three sets of the walk's bars, the shifted
/// point and a pass's adjoint, z's rung, a sink each for h̄^Φ and 𝒲, and a
/// dot.
fn held_len(f: &Functional, n_det: usize) -> usize {
    let (m2, a) = (f.n_mo() * f.n_mo(), f.counts.act);
    let set = m2 + f.counts.aux * m2 + n_det;
    7 * set
        + 3 * f.outputs_len()
        + 2 * f.arrays_len()
        + 3 * walk_len(&Shape::of(f))
        + 2 * m2
        + a * a
        + 1
}

/// The `(device, pinned, host work)` doubles of the line's scratch at `f`'s
/// shape over the sigma `sigma` lays out: the held head beside the most of
/// [`adjoint_tangent`]'s at the walks' `(walks_device, walks_pinned)`, [`builders_tangent`]'s, the
/// bars' second tangent's `(second_device, second_pinned)`, [`sc_adjoint`]'s, [`zc::adjoint`]'s and
/// [`phi_tangent`]'s, which take the rest in turn; the host end the most of
/// theirs, and the host work [`zc::adjoint`]'s.
pub(super) fn line_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    walks_device: usize,
    walks_pinned: usize,
    second_device: usize,
    second_pinned: usize,
) -> Result<(usize, usize, usize)> {
    let n_det = sigma.dim(fb_ci::sigma::Layout::Full);
    let at = f.adjoint_tangent_scratch(n_det, (walks_device, walks_pinned))?;
    let tangent = f.tangent_scratch(n_det)?;
    let adjoint = f.adjoint_scratch(n_det)?;
    let zc = zc::adjoint_scratch(f, 1, sigma);
    let phi = phi_tangent_scratch(f, sigma);
    let device = [at.0, tangent.0, second_device, adjoint.0, zc.0, phi.0]
        .into_iter()
        .fold(0, usize::max);
    let pinned = [at.1, tangent.1, second_pinned, adjoint.1, zc.1, phi.1]
        .into_iter()
        .fold(0, usize::max);
    Ok((held_len(f, n_det) + device, pinned, zc.2.max(phi.2)))
}

/// The builders' value at a point or along a line, as the class walks
/// take it: its MO blocks and its energy inputs.
pub(super) type At<'b, 'i> = (&'b MoBlocks<Part<'b, f64>>, &'b EnergyInputs<'i>);

/// What a class walk writes: the bars, Λ and its frozen offset, the host
/// end and the scratch.
pub(super) struct Room<'r, 'b, 'l, 's, H> {
    pub(super) bars: &'r mut EnergyBars<'b>,
    pub(super) lambda: &'r mut PartMut<'l, f64>,
    pub(super) frozen: usize,
    pub(super) host: &'r mut Option<H>,
    pub(super) scratch: &'r mut PartMut<'s, f64>,
}

/// What the line's body reads from its caller: the guard, the functional,
/// the point, the string sets, the root, z, the line and the product's
/// name in its errors.
#[derive(Clone, Copy)]
pub(super) struct Inputs<'a> {
    pub(super) gpu: &'a GpuResources,
    pub(super) f: &'a Functional,
    pub(super) h_mo: Part<'a, f64>,
    pub(super) b_mo: Part<'a, f64>,
    pub(super) strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    pub(super) vector: Part<'a, f64>,
    pub(super) z: Part<'a, f64>,
    pub(super) h_dot: Part<'a, f64>,
    pub(super) b_dot: Part<'a, f64>,
    pub(super) c_dot: Part<'a, f64>,
    pub(super) who: &'a str,
}

/// The walks a line's body runs, SC's or PC's, each given what it writes.
pub(super) trait LineWalks<H> {
    /// What the second order reports along a direction.
    type Report;

    /// The class walk backwards at the value `x`; it returns the walk's
    /// energies.
    fn walk_back(
        &mut self,
        x: &Built<'_>,
        room: &mut Room<'_, '_, '_, '_, H>,
    ) -> Result<ClassEnergies>;

    /// The walk's second order at `x` along `dot`, given the line's CI
    /// part `u` along the line and none along the curve's (0, 0, ĉ″).
    fn second_order(
        &mut self,
        x: &Built<'_>,
        dot: &Built<'_>,
        u: Option<Part<'_, f64>>,
        room: &mut Room<'_, '_, '_, '_, H>,
    ) -> Result<Self::Report>;

    /// Every class's bars' second tangent at the value `at` along the
    /// builders' first and second tangents `first` and `second`, onto the
    /// bars and Λ̈.
    fn bars_second(
        &mut self,
        at: At<'_, '_>,
        first: At<'_, '_>,
        second: At<'_, '_>,
        room: &mut Room<'_, '_, '_, '_, H>,
    ) -> Status;
}

/// The second line tangent's one body over the walks `walks` (the module's
/// "The line on the bars"), onto `product`.
///
/// It returns the walk's energies, Φ and the second order's report along
/// the line.
#[track_caller]
pub(super) fn line_product<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, W: LineWalks<H>>(
    inputs: Inputs<'_>,
    sigma: &mut Sigma<'_>,
    product: &mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    work: &mut [f64],
    scratch: &mut impl DeviceSliceMut<f64>,
    walks: &mut W,
) -> Result<(ClassEnergies, f64, W::Report)> {
    let (f, who) = (inputs.f, inputs.who);
    let s = Shape::of(f);
    let n_det = inputs.vector.len();
    let held = held_len(f, n_det);
    if scratch.len() < held {
        return Err(Error::config(format!(
            "{who}: the scratch is {} doubles, under the {held} its head holds",
            scratch.len()
        )));
    }
    let x = Extents::new(f, &s, n_det, who)?;
    let (m2, bq, a) = (x.m2, x.bq, x.a);
    let (outputs, arrays, walk_set) = (x.outputs, x.arrays, x.walk_set);

    let (h2, mut rest) = split_at_mut(scratch, 2 * m2);
    let (b2, mut rest) = split_at_mut(&mut rest, 2 * bq);
    let (c2, mut rest) = split_at_mut(&mut rest, 2 * n_det);
    let (value, mut rest) = split_at_mut(&mut rest, outputs);
    let (tangents, mut rest) = split_at_mut(&mut rest, 2 * outputs);
    let (bars, mut rest) = split_at_mut(&mut rest, arrays);
    let (bar_dot, mut rest) = split_at_mut(&mut rest, arrays);
    let (h_bar, mut rest) = split_at_mut(&mut rest, m2);
    let (lambda, mut rest) = split_at_mut(&mut rest, bq);
    let (y, mut rest) = split_at_mut(&mut rest, n_det);
    let (h_t, mut rest) = split_at_mut(&mut rest, 2 * m2);
    let (lambda_t, mut rest) = split_at_mut(&mut rest, 2 * bq);
    let (y_t, mut rest) = split_at_mut(&mut rest, 2 * n_det);
    let (e0, mut rest) = split_at_mut(&mut rest, walk_set);
    let (e1, mut rest) = split_at_mut(&mut rest, walk_set);
    let (e2, mut rest) = split_at_mut(&mut rest, walk_set);
    let (h_s, mut rest) = split_at_mut(&mut rest, m2);
    let (b_s, mut rest) = split_at_mut(&mut rest, bq);
    let (c_s, mut rest) = split_at_mut(&mut rest, n_det);
    let (h_p, mut rest) = split_at_mut(&mut rest, m2);
    let (lambda_p, mut rest) = split_at_mut(&mut rest, bq);
    let (y_p, mut rest) = split_at_mut(&mut rest, n_det);
    let (z_s, mut rest) = split_at_mut(&mut rest, m2);
    let (sink, mut rest) = split_at_mut(&mut rest, m2);
    let (w_act, mut rest) = split_at_mut(&mut rest, a * a);
    let (dot, work_d) = split_at_mut(&mut rest, 1);
    let mut carved = Carved {
        h2,
        b2,
        c2,
        value,
        tangents,
        bars,
        bar_dot,
        h_bar,
        lambda,
        y,
        h_t,
        lambda_t,
        y_t,
        e0,
        e1,
        e2,
        h_s,
        b_s,
        c_s,
        h_p,
        lambda_p,
        y_p,
        z_s,
        sink,
        w_act,
    };
    let mut ends = Ends {
        sigma,
        host,
        work,
        dot,
        work_d,
    };
    let line = Line {
        i: inputs,
        s: &s,
        x,
    };
    line.run(&mut carved, &mut ends, product, walks)
}

/// The line's extents: the orbitals, the auxiliaries and the active
/// orbitals, the lengths of h, B and c, of the builders' outputs, the bars'
/// arrays and one set of the walk's bars, and the BLAS's three.
#[derive(Clone, Copy)]
struct Extents {
    m: usize,
    q: usize,
    a: usize,
    m2: usize,
    bq: usize,
    n_det: usize,
    outputs: usize,
    arrays: usize,
    walk_set: usize,
    ni: i32,
    mi: i32,
    bqi: i32,
}

impl Extents {
    /// The extents at `f`'s shape `s` over `n_det` determinants.
    ///
    /// # Errors
    /// `InvalidConfig`, naming `who`, for an extent past the BLAS's 32-bit
    /// dispatch.
    fn new(f: &Functional, s: &Shape, n_det: usize, who: &str) -> Result<Self> {
        let (m, q, a) = (f.n_mo(), f.counts.aux, f.counts.act);
        let (m2, bq) = (m * m, q * m * m);
        // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
        let blas = |what: &str, extent: usize| {
            i32::try_from(extent).map_err(|_| {
                Error::config(format!(
                    "{who}: {what} of {extent} is past the BLAS's 32-bit dispatch"
                ))
            })
        };
        Ok(Self {
            m,
            q,
            a,
            m2,
            bq,
            n_det,
            outputs: f.outputs_len(),
            arrays: f.arrays_len(),
            walk_set: walk_len(s),
            ni: blas("n_det", n_det)?,
            mi: blas("n_mo²", m2)?,
            bqi: blas("n_aux n_mo²", bq)?,
        })
    }
}

/// The held head's runs, in the scratch's order: the two stacked
/// directions, the builders' value and two sets of outputs, the bars and
/// their tangent, the base adjoint and its two first tangents, the three
/// sets of the walk's bars, the shifted point, a pass's adjoint, z's rung
/// and a sink each for h̄^Φ and 𝒲.
struct Carved<'c> {
    h2: PartMut<'c, f64>,
    b2: PartMut<'c, f64>,
    c2: PartMut<'c, f64>,
    value: PartMut<'c, f64>,
    tangents: PartMut<'c, f64>,
    bars: PartMut<'c, f64>,
    bar_dot: PartMut<'c, f64>,
    h_bar: PartMut<'c, f64>,
    lambda: PartMut<'c, f64>,
    y: PartMut<'c, f64>,
    h_t: PartMut<'c, f64>,
    lambda_t: PartMut<'c, f64>,
    y_t: PartMut<'c, f64>,
    e0: PartMut<'c, f64>,
    e1: PartMut<'c, f64>,
    e2: PartMut<'c, f64>,
    h_s: PartMut<'c, f64>,
    b_s: PartMut<'c, f64>,
    c_s: PartMut<'c, f64>,
    h_p: PartMut<'c, f64>,
    lambda_p: PartMut<'c, f64>,
    y_p: PartMut<'c, f64>,
    z_s: PartMut<'c, f64>,
    sink: PartMut<'c, f64>,
    w_act: PartMut<'c, f64>,
}

/// What every stage shares: sigma, the host end and the host's work, a
/// dot's double and the device scratch past the held head.
struct Ends<'e, 'g, H> {
    sigma: &'e mut Sigma<'g>,
    host: &'e mut Option<H>,
    work: &'e mut [f64],
    dot: PartMut<'e, f64>,
    work_d: PartMut<'e, f64>,
}

impl<H: HostSliceMut<f64> + DerefMut<Target = [f64]>> Ends<'_, '_, H> {
    /// ⟨x, v⟩ over `n` doubles, through the dot's double and the host end.
    fn inner(
        &mut self,
        gpu: &GpuResources,
        x: &Part<'_, f64>,
        v: &Part<'_, f64>,
        n: i32,
    ) -> Result<f64> {
        inner_product(gpu, x, v, n, &mut self.dot, self.host)
    }
}

/// The product's fields: ḧ̄, Λ̈, ỹ″, Ẍ and Ä.
pub(super) struct Out<'o> {
    pub(super) h_out: PartMut<'o, f64>,
    pub(super) lambda_out: PartMut<'o, f64>,
    pub(super) y_out: PartMut<'o, f64>,
    pub(super) x_out: PartMut<'o, f64>,
    pub(super) a_out: PartMut<'o, f64>,
}

/// Each kept set's orbital energies' bars, ε_core's and ε_virt's: Ē's, Ė's
/// and Ë's.
type Hosts = [(Vec<f64>, Vec<f64>); 3];

/// What the line's stages read: the caller's inputs, the functional's
/// shape and the extents.
struct Line<'a> {
    i: Inputs<'a>,
    s: &'a Shape,
    x: Extents,
}

/// ⟨x, v⟩ over `n` doubles, through `dot` and the host end.
pub(super) fn inner_product<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    x: &Part<'_, f64>,
    v: &Part<'_, f64>,
    n: i32,
    dot: &mut PartMut<'_, f64>,
    host: &mut Option<H>,
) -> Result<f64> {
    // Not fb_recipes::dot: the BLAS's gemv sums in its own order, so it rounds otherwise.
    gpu.gemv(OP_T, n, 1, 1.0, x, n, v, 0.0, dot)?;
    Ok(read(gpu, host, &*dot)?[0])
}

/// The walk's bars `bars` into one set `to` laid out by [`runs`], the
/// orbital energies' into `core` and `virt`.
fn keep(
    gpu: &GpuResources,
    s: &Shape,
    bars: &EnergyBars<'_>,
    to: &mut PartMut<'_, f64>,
    core: &mut [f64],
    virt: &mut [f64],
) -> Status {
    let from = [
        &bars.h1e,
        &bars.h2e,
        &bars.h1e_v_sr,
        &bars.h1e_v_si,
        &bars.h1e_v_sir,
        &bars.dm1,
        &bars.dm2,
        &bars.dm3,
        &bars.f3ca,
        &bars.f3ac,
    ];
    for ((at, len), from) in runs(s).into_iter().zip(from) {
        if len > 0 {
            gpu.stream().copy_device(&mut part_mut(to, at, len), from)?;
        }
    }
    core.copy_from_slice(bars.e_core);
    virt.copy_from_slice(bars.e_virt);
    Ok(())
}

/// The walk's bars `to` seeded with Σ_k c_k E_k over the sets and scales
/// `sets` and their orbital energies' `host`, a set of zero scale skipped.
fn seed(
    gpu: &GpuResources,
    s: &Shape,
    sets: &[(&PartMut<'_, f64>, f64); 3],
    host: [&(Vec<f64>, Vec<f64>); 3],
    to: &mut EnergyBars<'_>,
) -> Status {
    let into = [
        &mut to.h1e,
        &mut to.h2e,
        &mut to.h1e_v_sr,
        &mut to.h1e_v_si,
        &mut to.h1e_v_sir,
        &mut to.dm1,
        &mut to.dm2,
        &mut to.dm3,
        &mut to.f3ca,
        &mut to.f3ac,
    ];
    for ((at, len), into) in runs(s).into_iter().zip(into) {
        if len == 0 {
            continue;
        }
        let whole = Block::whole(&[len]);
        let mut beta = 0.0;
        for &(set, scale) in sets.iter().filter(|(_, scale)| *scale != 0.0) {
            permute(
                gpu,
                scale,
                (&part(set, at, len), &whole),
                beta,
                (&mut *into, &whole),
            )?;
            beta = 1.0;
        }
    }
    for (i, e) in to.e_core.iter_mut().enumerate() {
        *e = sets.iter().zip(host).map(|((_, c), h)| c * h.0[i]).sum();
    }
    for (i, e) in to.e_virt.iter_mut().enumerate() {
        *e = sets.iter().zip(host).map(|((_, c), h)| c * h.1[i]).sum();
    }
    Ok(())
}
