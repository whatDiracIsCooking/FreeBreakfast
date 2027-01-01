//! Holds a QD state's second line tangent: one body over SC-QD's or
//! PC-QD's pair walks, its scratch and the root sets' kept bars.

use std::ops::DerefMut;

use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::line::inner_product;
mod stages;

use super::qd_sc::QD_WHO;
#[cfg(doc)]
use super::qd_sc::qd_sc_cubic_product;
use crate::inputs::EnergyBars;
use crate::nevpt2::adjoint::Functional;
use crate::nevpt2::hessian_product::qd_adjoint_tangent_scratch;
use crate::nevpt2::qd_adjoint::{self, Handoff, QdAdjoint, QdBuilt};
use crate::nevpt2::sc_adjoint::transition_len;
use crate::nevpt2::tangent::qd_outputs_len;
use crate::nevpt2::zc;

/// The odd five-point stencil's rungs and weights, exact through degree
/// four: f′(0) = Σ_k w_k [f(k t) − f(−k t)] / t.
const ODD: [(f64, f64); 2] = [(1.0, 2.0 / 3.0), (2.0, -1.0 / 12.0)];

/// [`qd_sc_cubic_product`]'s held head over `n` roots of `n_det`: the
/// builders' value and two tangents, the base adjoint's bars and its
/// tangent's, the adjoint and its first tangent, the bars' Taylor line
/// (Ē, Ė and Ë, each with every ordered pair's transition bars) and one
/// pair's combination, the shifted inputs, one pass's adjoint, z's rung,
/// two sinks and the roots' overlaps.
fn qd_held_len(f: &Functional, n: usize, n_det: usize) -> usize {
    let (m, q, a) = (f.n_mo(), f.counts.aux, f.counts.act);
    let (m2, bq, ny) = (m * m, q * m * m, n * n_det);
    let bars = qd_adjoint::arrays_len(f, n).1;
    let pairs = n * n.saturating_sub(1) * transition_len(a);
    3 * qd_outputs_len(f, n)
        + 5 * bars
        + 3 * pairs
        + transition_len(a)
        + 4 * (m2 + bq + ny)
        + 3 * m2
        + a * a
        + 4 * n * n
        + 1
}

/// The `(device, pinned, host work)` doubles of the QD line's scratch at
/// `f`'s shape over `roots` roots and the sigma `sigma` lays out: its held
/// head beside the most of [`qd_adjoint_tangent_scratch`]'s at the pair
/// walks' `(walks_device, walks_pinned)`, the bars' second tangent's
/// `(second_device, second_pinned)`, the builders' second tangent's
/// ([`Functional::tangent_scratch`]), a seeded pass's and Φ^SA's at the
/// roots ([`zc::adjoint_scratch`]), which take the rest in turn; the host
/// end the most of theirs, and the host work Φ^SA's.
pub(super) fn qd_line_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    roots: usize,
    walks_device: usize,
    walks_pinned: usize,
    second_device: usize,
    second_pinned: usize,
) -> Result<(usize, usize, usize)> {
    let n_det = sigma.dim(fb_ci::sigma::Layout::Full);
    let (td, tp) = qd_adjoint_tangent_scratch(f, roots, n_det, (walks_device, walks_pinned))?;
    let (bd, bp) = f.tangent_scratch(n_det)?;
    let (pd, pp) = qd_adjoint::adjoint_scratch(f, n_det, (0, 0))?;
    let zc = zc::adjoint_scratch(f, roots, sigma);
    Ok((
        qd_held_len(f, roots, n_det) + td.max(second_device).max(bd).max(pd).max(zc.0),
        tp.max(second_pinned).max(bp).max(pp).max(zc.1),
        zc.2,
    ))
}

/// What a pair walk writes: the root sets' bars, Λ and its frozen offset,
/// every ordered pair's transition bars' hand-off, the host end and the
/// scratch.
pub(super) struct QdRoom<'r, 'b, 'l, 't, 's, H> {
    pub(super) sets: &'r mut [EnergyBars<'b>],
    pub(super) lambda: &'r mut PartMut<'l, f64>,
    pub(super) frozen: usize,
    pub(super) transition: &'r mut Handoff<'t>,
    pub(super) host: &'r mut Option<H>,
    pub(super) scratch: &'r mut PartMut<'s, f64>,
}

/// What the QD line's body reads from its caller: the guard, the
/// functional, the point, the string sets, the weights and the roots, z,
/// the line with its weight slot, and the product's name in its errors.
#[derive(Clone, Copy)]
pub(super) struct QdInputs<'a> {
    pub(super) gpu: &'a GpuResources,
    pub(super) f: &'a Functional,
    pub(super) h_mo: Part<'a, f64>,
    pub(super) b_mo: Part<'a, f64>,
    pub(super) strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    pub(super) weights: &'a [f64],
    pub(super) vectors: Part<'a, f64>,
    pub(super) z: Part<'a, f64>,
    pub(super) h_dot: Part<'a, f64>,
    pub(super) b_dot: Part<'a, f64>,
    pub(super) c_dot: Part<'a, f64>,
    pub(super) w_dot: Option<&'a [f64]>,
    pub(super) who: &'a str,
}

/// The pair walks a QD line's body runs, SC-QD's or PC-QD's, each given
/// what it writes.
pub(super) trait QdLineWalks<H> {
    /// What the walk backwards returns.
    type Walked;
    /// What the second order reports along the line.
    type Report;
    /// What the bars' second tangent reports.
    type Second;

    /// The pair walk backwards at the value `qd`.
    fn walk_back(
        &mut self,
        qd: &QdBuilt<'_>,
        room: QdRoom<'_, '_, '_, '_, '_, H>,
    ) -> Result<Self::Walked>;

    /// The pair walks' second order at `x` along `along`.
    fn second_order(
        &mut self,
        x: &QdBuilt<'_>,
        along: &QdBuilt<'_>,
        room: QdRoom<'_, '_, '_, '_, '_, H>,
    ) -> Result<Self::Report>;

    /// The pair walks' bars' second tangent at the value `v` along the
    /// builders' first and second tangents `first` and `second`, onto
    /// zeroed sets and Λ̈.
    fn bars_second(
        &mut self,
        v: &QdBuilt<'_>,
        first: &QdBuilt<'_>,
        second: &QdBuilt<'_>,
        room: QdRoom<'_, '_, '_, '_, '_, H>,
    ) -> Result<Self::Second>;
}

/// The QD second line tangent's one body over the pair walks `walks` (the
/// module's "A QD state"), onto `product`.
///
/// The pair walk backwards, its second order along the line and the bars'
/// second tangent are each handed every ordered pair's transition bars'
/// hand-off, which keeps them. It returns
/// [`qd_adjoint()`](crate::nevpt2::qd_adjoint::qd_adjoint)'s result, Φ^SA, p̈, the
/// second order's along the line and the bars' second tangent's.
#[track_caller]
pub(super) fn qd_line_product<
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    W: QdLineWalks<H>,
>(
    inputs: QdInputs<'_>,
    sigma: &mut Sigma<'_>,
    product: &mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    work: &mut [f64],
    scratch: &mut impl DeviceSliceMut<f64>,
    walks: &mut W,
) -> Result<Walked<W::Walked, W::Report, W::Second>> {
    let (f, weights, who) = (inputs.f, inputs.weights, inputs.who);
    let (n, n_det) = (weights.len(), inputs.vectors.len() / weights.len());
    let held = qd_held_len(f, n, n_det);
    if scratch.len() < held {
        return Err(Error::config(format!(
            "{who}: the scratch is {} doubles, under the {held} its head holds",
            scratch.len()
        )));
    }
    // ẇ = 0 is no weight slot: the fixed-weight path, bitwise.
    let w_dot = inputs.w_dot.filter(|d| d.iter().any(|&x| x != 0.0));
    let moved = weight_reach(w_dot, weights, who)?;
    let x = Extents::new(f, n, n_det, who)?;
    let (m2, bq, ny, a) = (x.m2, x.bq, x.ny, x.a);
    let (outputs, bars_len, tl, pairs) = (x.outputs, x.bars_len, x.tl, x.pairs);

    let (value, mut rest) = split_at_mut(scratch, outputs);
    let (tangents, mut rest) = split_at_mut(&mut rest, 2 * outputs);
    let (bars, mut rest) = split_at_mut(&mut rest, bars_len);
    let (bar_dot, mut rest) = split_at_mut(&mut rest, bars_len);
    let (h_bar, mut rest) = split_at_mut(&mut rest, m2);
    let (lambda, mut rest) = split_at_mut(&mut rest, bq);
    let (y, mut rest) = split_at_mut(&mut rest, ny);
    let (h_t, mut rest) = split_at_mut(&mut rest, m2);
    let (lambda_t, mut rest) = split_at_mut(&mut rest, bq);
    let (y_t, mut rest) = split_at_mut(&mut rest, ny);
    let (e0, mut rest) = split_at_mut(&mut rest, bars_len);
    let (e1, mut rest) = split_at_mut(&mut rest, bars_len);
    let (e2, mut rest) = split_at_mut(&mut rest, bars_len);
    let (p0, mut rest) = split_at_mut(&mut rest, pairs * tl);
    let (p1, mut rest) = split_at_mut(&mut rest, pairs * tl);
    let (p2, mut rest) = split_at_mut(&mut rest, pairs * tl);
    let (one_pair, mut rest) = split_at_mut(&mut rest, tl);
    let (h_s, mut rest) = split_at_mut(&mut rest, m2);
    let (b_s, mut rest) = split_at_mut(&mut rest, bq);
    let (c_s, mut rest) = split_at_mut(&mut rest, ny);
    let (h_p, mut rest) = split_at_mut(&mut rest, m2);
    let (lambda_p, mut rest) = split_at_mut(&mut rest, bq);
    let (y_p, mut rest) = split_at_mut(&mut rest, ny);
    let (z_s, mut rest) = split_at_mut(&mut rest, m2);
    let (sink, mut rest) = split_at_mut(&mut rest, m2);
    let (w_act, mut rest) = split_at_mut(&mut rest, a * a);
    let (gram, mut rest) = split_at_mut(&mut rest, 4 * n * n);
    let (dot, work_d) = split_at_mut(&mut rest, 1);
    let mut carved = Carved {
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
        p0,
        p1,
        p2,
        one_pair,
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
        gram,
        dot,
        work_d,
    };
    let line = QdLine {
        i: QdInputs { w_dot, ..inputs },
        x,
        moved,
    };
    line.run(&mut carved, &mut ends, product, walks)
}

/// What the body returns: the adjoint's result, Φ^SA, p̈, the second
/// order's along the line and the bars' second tangent's.
type Walked<T, R, S> = (QdAdjoint<T>, f64, Vec<f64>, R, S);

/// How far the line moves each weight, max_r |ẇ_r| / w_r, so every stencil
/// point's weights stay an average (ẇ sums to 0).
///
/// # Errors
/// `InvalidConfig`, naming `who`, for a weight slot that moves a weight
/// the line would take negative.
fn weight_reach(w_dot: Option<&[f64]>, weights: &[f64], who: &str) -> Result<f64> {
    w_dot
        .map_or(&[][..], |d| d)
        .iter()
        .zip(weights)
        .try_fold(0.0_f64, |most, (&d, &w)| match d {
            0.0 => Ok(most),
            _ if w > 0.0 => Ok(most.max(d.abs() / w)),
            _ => Err(Error::config(format!(
                "{who}: the weight slot moves a weight of {w}, which the line would take \
                 negative"
            ))),
        })
}

/// The QD line's extents: the orbitals, the auxiliaries, the active
/// orbitals and the roots, the lengths of h, B, the roots' stack and one
/// root, of the builders' outputs, the adjoint's arrays and the bars, one
/// pair's transition bars and the ordered pairs, and the BLAS's five.
#[derive(Clone, Copy)]
struct Extents {
    m: usize,
    q: usize,
    a: usize,
    n: usize,
    m2: usize,
    bq: usize,
    ny: usize,
    outputs: usize,
    arrays: usize,
    bars_len: usize,
    tl: usize,
    pairs: usize,
    n32: i32,
    d32: i32,
    y32: i32,
    mi: i32,
    bqi: i32,
}

impl Extents {
    /// The extents at `f`'s shape over `n` roots of `n_det` determinants.
    ///
    /// # Errors
    /// `InvalidConfig`, naming `who`, for an extent past the BLAS's 32-bit
    /// dispatch.
    fn new(f: &Functional, n: usize, n_det: usize, who: &str) -> Result<Self> {
        let (m, q, a) = (f.n_mo(), f.counts.aux, f.counts.act);
        let (m2, bq, ny) = (m * m, q * m * m, n * n_det);
        // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
        let blas = |what: &str, extent: usize| {
            i32::try_from(extent).map_err(|_| {
                Error::config(format!(
                    "{who}: {what} of {extent} is past the BLAS's 32-bit dispatch"
                ))
            })
        };
        let (n32, d32, y32, mi, bqi) = (
            blas("n", n)?,
            blas("n_det", n_det)?,
            blas("n n_det", ny)?,
            blas("n_mo²", m2)?,
            blas("n_aux n_mo²", bq)?,
        );
        let (outputs, (arrays, bars_len)) = (qd_outputs_len(f, n), qd_adjoint::arrays_len(f, n));
        let (tl, pairs) = (transition_len(a), n * (n - 1));
        Ok(Self {
            m,
            q,
            a,
            n,
            m2,
            bq,
            ny,
            outputs,
            arrays,
            bars_len,
            tl,
            pairs,
            n32,
            d32,
            y32,
            mi,
            bqi,
        })
    }
}

/// The held head's runs, in the scratch's order: the builders' value and
/// two tangents, the base adjoint's bars and its tangent's, the adjoint and
/// its first tangent, the bars' Taylor line with every ordered pair's
/// transition bars and one pair's combination, the shifted inputs, one
/// pass's adjoint, z's rung and two sinks.
struct Carved<'c> {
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
    p0: PartMut<'c, f64>,
    p1: PartMut<'c, f64>,
    p2: PartMut<'c, f64>,
    one_pair: PartMut<'c, f64>,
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

/// What every stage shares: sigma, the host end and the host's work, the
/// roots' overlaps, a dot's double and the device scratch past the held
/// head.
struct Ends<'e, 'g, H> {
    sigma: &'e mut Sigma<'g>,
    host: &'e mut Option<H>,
    work: &'e mut [f64],
    gram: PartMut<'e, f64>,
    dot: PartMut<'e, f64>,
    work_d: PartMut<'e, f64>,
}

impl<H: HostSliceMut<f64> + DerefMut<Target = [f64]>> Ends<'_, '_, H> {
    /// ⟨x, v⟩ over `len` doubles, through the dot's double and the host end.
    fn inner(
        &mut self,
        gpu: &GpuResources,
        x: &Part<'_, f64>,
        v: &Part<'_, f64>,
        len: i32,
    ) -> Result<f64> {
        inner_product(gpu, x, v, len, &mut self.dot, self.host)
    }
}

/// What the walks' bars leave on the host between the stages: each set's
/// field lengths, and Ē's, Ė's and Ë's orbital energies' bars.
#[derive(Default)]
struct KeptHosts {
    lens: Vec<SetLens>,
    host0: EnergyHost,
    host1: EnergyHost,
    host2: EnergyHost,
}

/// What the QD line's stages read: the caller's inputs, their weight slot
/// none where it moves nothing, the extents and how far the slot moves a
/// weight.
struct QdLine<'a> {
    i: QdInputs<'a>,
    x: Extents,
    moved: f64,
}

/// The ordered pair (`bra`, `ket`)'s transition bars `got` (dm1, dm2, dm3)
/// of `n` roots into its run of `store`, the pairs in [`off_diagonal`]'s order.
fn keep_transition(
    gpu: &GpuResources,
    n: usize,
    bra: usize,
    ket: usize,
    got: [Part<'_, f64>; 3],
    store: &mut PartMut<'_, f64>,
) -> Status {
    let len: usize = got.iter().map(DeviceSlice::len).sum();
    let mut at = (bra * (n - 1) + ket - usize::from(ket > bra)) * len;
    for g in got {
        gpu.stream()
            .copy_device(&mut part_mut(store, at, g.len()), &g)?;
        at += g.len();
    }
    Ok(())
}

/// A set's ten device fields, in [`EnergyBars`]' order.
fn fields<'s>(b: &'s EnergyBars<'_>) -> [&'s PartMut<'s, f64>; 10] {
    [
        &b.h1e,
        &b.h2e,
        &b.h1e_v_sr,
        &b.h1e_v_si,
        &b.h1e_v_sir,
        &b.dm1,
        &b.dm2,
        &b.dm3,
        &b.f3ca,
        &b.f3ac,
    ]
}

/// One kept set's lengths: its ten device fields', in [`EnergyBars`]'
/// order, and its orbital energies' bars', ε_core's and ε_virt's.
#[derive(Clone, Copy)]
struct SetLens {
    fields: [usize; 10],
    e_core: usize,
    e_virt: usize,
}

/// Each kept set's orbital energies' bars, ε_core's and ε_virt's.
type EnergyHost = Vec<(Vec<f64>, Vec<f64>)>;

/// The walk's bars `sets` into `store`, set after set and field after
/// field, their orbital energies' into `host`; it returns each set's
/// field lengths and its orbital energies' two.
///
/// # Errors
/// `InvalidConfig` for sets past `store`; a copy's failure.
fn keep_sets(
    gpu: &GpuResources,
    sets: &[EnergyBars<'_>],
    store: &mut PartMut<'_, f64>,
    host: &mut EnergyHost,
) -> Result<Vec<SetLens>> {
    host.clear();
    let mut at = 0;
    #[expect(
        clippy::disallowed_methods,
        reason = "twelve lengths and the orbital energies' bars a set"
    )]
    let mut lens = Vec::with_capacity(sets.len());
    for set in sets {
        let mut fields_len = [0; 10];
        for (k, from) in fields(set).into_iter().enumerate() {
            fields_len[k] = from.len();
            if at + from.len() > store.len() {
                return Err(Error::config(format!(
                    "{QD_WHO}: the walk's bars are past the {} doubles held for them",
                    store.len()
                )));
            }
            if !from.is_empty() {
                gpu.stream().copy_device(
                    &mut part_mut(store, at, from.len()),
                    &part(from, 0, from.len()),
                )?;
            }
            at += from.len();
        }
        host.push((set.e_core.to_vec(), set.e_virt.to_vec()));
        lens.push(SetLens {
            fields: fields_len,
            e_core: set.e_core.len(),
            e_virt: set.e_virt.len(),
        });
    }
    Ok(lens)
}

/// The walk's bars `sets` seeded with Σ_k c_k E_k over the `stores`
/// [`keep_sets`] wrote, their `scales` c_k and orbital energies' bars
/// `hosts`, a store of zero scale skipped.
fn seed_sets(
    gpu: &GpuResources,
    stores: [&PartMut<'_, f64>; 3],
    scales: [f64; 3],
    hosts: [&EnergyHost; 3],
    sets: &mut [EnergyBars<'_>],
) -> Status {
    let mut at = 0;
    for (r, set) in sets.iter_mut().enumerate() {
        let into = [
            &mut set.h1e,
            &mut set.h2e,
            &mut set.h1e_v_sr,
            &mut set.h1e_v_si,
            &mut set.h1e_v_sir,
            &mut set.dm1,
            &mut set.dm2,
            &mut set.dm3,
            &mut set.f3ca,
            &mut set.f3ac,
        ];
        for into in into {
            let len = into.len();
            if len == 0 {
                continue;
            }
            let whole = Block::whole(&[len]);
            let mut beta = 0.0;
            for (store, &scale) in stores.iter().zip(&scales) {
                if scale != 0.0 {
                    permute(
                        gpu,
                        scale,
                        (&part(*store, at, len), &whole),
                        beta,
                        (&mut *into, &whole),
                    )?;
                    beta = 1.0;
                }
            }
            at += len;
        }
        for (i, e) in set.e_core.iter_mut().enumerate() {
            *e = (0..3).map(|k| scales[k] * hosts[k][r].0[i]).sum();
        }
        for (i, e) in set.e_virt.iter_mut().enumerate() {
            *e = (0..3).map(|k| scales[k] * hosts[k][r].1[i]).sum();
        }
    }
    Ok(())
}

/// `to = from + at along`, all of `from`'s length.
fn moved_onto(
    gpu: &GpuResources,
    at: f64,
    from: &Part<'_, f64>,
    along: &Part<'_, f64>,
    to: &mut PartMut<'_, f64>,
) -> Status {
    let whole = Block::whole(&[from.len()]);
    gpu.stream().copy_device(to, from)?;
    permute(gpu, at, (along, &whole), 1.0, (to, &whole))
}
