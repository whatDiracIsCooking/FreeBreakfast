//! A class's right-hand side over a transition, backwards at held
//! amplitudes.
//!
//! `w y·V`, V = Uᵀ⟨Ω bra|H|ket⟩ the module's V with S and S₁ over the
//! pair's transition RDMs: S is not symmetric there and is read as it is
//! built, its bar raw. V itself comes out beside the bars, of the same walk
//! over the slabs.

use std::ops::DerefMut;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::PinnedBuf;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, PartMut, part, part_mut, split_at_mut,
};

use super::pairs::{coordinates, linear_rows};
use super::turn::LinearResidual;
use super::walk::{Linear, Reverse};
use super::{Plan, ends, fit, walk_len};
use crate::caspt2::classes::{Metric, empty, one_body_rows, rows_len, rows_scratch};
use crate::caspt2::{Inputs, Solved};
use crate::class::{Class, n1, sizes, tuples};
use crate::class_solve::Walk;
use crate::integrals::{Counts, LambdaTarget};

/// One class of an ordered pair's coupling `weight · amplitudes · V`.
pub(in crate::caspt2) struct Transition<'a, 'i> {
    /// The bra's frame, its RDMs the pair's transition ones, ⟨bra|E…|ket⟩.
    pub(in crate::caspt2) inputs: &'a Inputs<'i>,
    /// The bra's bases, held fixed.
    pub(in crate::caspt2) basis: &'a Solved,
    /// The bra's amplitudes of the class, held fixed.
    pub(in crate::caspt2) amplitudes: &'a [f64],
    /// The coupling's weight.
    pub(in crate::caspt2) weight: f64,
}

/// The bars [`transition_adjoint`] adds onto.
pub(in crate::caspt2) struct TransitionBars<'a, 'b> {
    /// On the transition dm1, dm2 and dm3.
    pub(in crate::caspt2) rdms: [&'a mut PartMut<'b, f64>; 3],
    /// On F^I, `n_mo²`, at the block the class reads.
    pub(in crate::caspt2) inactive: &'a mut PartMut<'b, f64>,
    /// On the class's amplitudes: `weight · V`.
    pub(in crate::caspt2) amplitudes: &'a mut [f64],
    /// Where the basis has a span, `weight V_nᵀ b yᵀ` over its dropped
    /// modes, [`Span::residuals`](crate::caspt2::Span::residuals) doubles;
    /// else empty.
    pub(in crate::caspt2) dropped: &'a mut [f64],
}

/// The `(device, pinned)` doubles of scratch [`transition_adjoint`] takes
/// for `class` at a batch of one of its batch axis.
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub(in crate::caspt2) fn transition_adjoint_scratch(
    class: Class,
    c: &Counts,
) -> Result<(usize, usize)> {
    transition_plan(class, c, 1).map(|p| (p.device, p.pinned))
}

/// The scratch at a batch of `width`: δ, the metric's intermediates, S, S̄,
/// U, T and T̄ (`d²` each), S₁, S̄₁, t1 and t̄1 (`d n1` each), the one-body
/// rows and their bar, then the most of the metric's builds and way back,
/// the rows' contraction, a batch's two rows and walk and the residual
/// over a span's dropped modes; pinned, a batch's
/// rows, U or δ. Nothing for Sijrs or a class of no perturber.
fn transition_plan(class: Class, c: &Counts, width: usize) -> Result<Plan> {
    let (d, extent) = sizes(class, c);
    let step = width.min(extent).max(1);
    if class == Class::Sijrs || empty(class, c) {
        return Ok(Plan {
            step,
            device: 0,
            pinned: 0,
        });
    }
    let n = c.act;
    let rows = tuples(class, c, step) * d;
    let (made, metric) = Metric::scratch(class, c)?;
    let stages = metric
        .max(rows_scratch(class, c)?)
        .max(2 * rows + walk_len(class, c, step, d)?)
        .max(3 * d * d);
    let held = n * n + made + 5 * d * d + 4 * d * n1(class, n) + 2 * rows_len(class, c);
    Ok(Plan {
        step,
        device: held + stages,
        pinned: rows.max(d * d).max(n * n),
    })
}

/// Adds the bars of the coupling's class `of` onto `bars` and, the slabs',
/// onto `lambda`.
///
/// It walks the slabs the widest batch `scratch` and `host` hold
/// ([`transition_adjoint_scratch`]'s at least). Sijrs couples no two
/// orthogonal states and adds nothing, as a class of no coordinate does.
///
/// # Errors
/// `Unsupported` for a frame whose core-refilling functions are struck;
/// `InvalidConfig` for `scratch` or `host` under a batch of one's; an
/// intermediate's, a slab's, a contraction's, a copy's or a gemm's failure,
/// the bars then unspecified.
#[track_caller]
pub(in crate::caspt2) fn transition_adjoint<H>(
    gpu: &GpuResources,
    of: &Transition<'_, '_>,
    bars: TransitionBars<'_, '_>,
    lambda: impl LambdaTarget,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let (inputs, basis) = (of.inputs, of.basis);
    let (class, c) = (basis.class, inputs.space.counts);
    if class == Class::Sijrs || basis.len == 0 {
        return Ok(());
    }
    let step = fit(class, &c, ends(scratch, host), transition_plan)?.step;
    let (n, d) = (c.act, sizes(class, &c).0);
    let (m, one) = (basis.u.len() / d, n1(class, n));
    let weighted: Vec<f64> = of.amplitudes.iter().map(|y| of.weight * y).collect();
    let reverse = Reverse {
        gpu,
        inputs,
        class,
        step,
        rows: linear_rows(basis, &c, &weighted),
    };

    let (mut delta, mut rest) = split_at_mut(scratch, n * n);
    let (mut made, mut rest) = split_at_mut(&mut rest, Metric::scratch(class, &c)?.0);
    let (mut s, mut rest) = split_at_mut(&mut rest, d * d);
    let (mut s_bar, mut rest) = split_at_mut(&mut rest, d * d);
    let (u, mut rest) = split_at_mut(&mut rest, d * m);
    let (t, mut rest) = split_at_mut(&mut rest, d * m);
    let (t_bar, mut rest) = split_at_mut(&mut rest, d * m);
    let (mut s1, mut rest) = split_at_mut(&mut rest, d * one);
    let (mut s1_bar, mut rest) = split_at_mut(&mut rest, d * one);
    let (t1, mut rest) = split_at_mut(&mut rest, m * one);
    let (t1_bar, mut rest) = split_at_mut(&mut rest, m * one);
    let (mut h1, mut rest) = split_at_mut(&mut rest, rows_len(class, &c));
    let (rows_bar, mut rest) = split_at_mut(&mut rest, rows_len(class, &c));

    let tenants = [&mut delta, &mut made];
    let metric = Metric::build_transition(gpu, class, inputs, host, tenants, &mut s, &mut rest)?;
    if one > 0 {
        metric.one_body(&c, [&mut s, &mut s1], &mut rest)?;
        one_body_rows(gpu, class, inputs, &mut h1, &mut rest)?;
    }
    let mut y: Vec<f64> = std::iter::repeat_n(0.0, reverse.rows.len()).collect();
    let mut no_flag = None::<PinnedBuf<i32>>;
    let mut walk = Walk {
        gpu,
        counts: &c,
        inputs: metric.inputs(),
        host,
        host_info: &mut no_flag,
    };
    let mut at = Linear {
        basis: &basis.u,
        s: part(&s, 0, d * d),
        s1: part(&s1, 0, d * one),
        h1: part(&h1, 0, h1.len()),
        u,
        t,
        t_bar,
        s_bar: part_mut(&mut s_bar, 0, d * d),
        t1,
        t1_bar,
        s1_bar: part_mut(&mut s1_bar, 0, d * one),
        rows_bar,
        transition: Some(&mut y),
    };
    reverse.linear(&mut walk, &mut at, bars.inactive, lambda, &mut rest)?;
    let Linear { t_bar, t1_bar, .. } = at;
    if let Some(span) = &basis.span {
        let n_d = span.dropped;
        let (mut v_n, mut rest) = split_at_mut(&mut rest, d * n_d);
        let (mut r, mut work) = split_at_mut(&mut rest, n_d * m);
        walk.put(&mut v_n, span.v.iter().copied())?;
        let [s, s1, t_bar, t1_bar] = [&s, &s1, &t_bar, &t1_bar].map(|x| part(x, 0, x.len()));
        let linear = LinearResidual([s, s1, t_bar, t1_bar]);
        linear.over(gpu, [d, m], part(&v_n, 0, d * n_d), &mut r, &mut work)?;
        let to = bars.dropped;
        walk.read(&r, |r| to.iter_mut().zip(r).for_each(|(to, r)| *to += r))?;
    }
    let onto = bars.rdms.map(|b| {
        let len = b.len();
        part_mut(b, 0, len)
    });
    let s1_bar = part(&s1_bar, 0, d * one);
    metric.onto_rdms(part(&s_bar, 0, d * d), Some(s1_bar), onto, &mut rest)?;
    for (to, v) in bars.amplitudes.iter_mut().zip(coordinates(basis, &c, y)) {
        *to += of.weight * v;
    }
    Ok(())
}
