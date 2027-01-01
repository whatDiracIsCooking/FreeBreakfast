//! Takes the ket's solve onto the walk's tenants: its kept matrices, its report's fields, U, and a fixed walk's T and t1.

use std::ops::DerefMut;

use fb_core::error_handling::Status;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, PartMut, part,
    part_mut, split_at_mut,
};

use super::super::held::{Held, HeldField, Report};
use super::super::matrices::{Rebuilt, rebuilt};
use crate::class::Class;
use crate::class_solve::{Solved, Walk, dispatch, u_at};
use crate::intermediates::Intermediate;

/// The solve's S, K and S₁ into `keep`, from where `solve_class` left
/// them in `region`: S and K symmetrized at 0 and d², S₁ at 7d² + 3d.
#[track_caller]
pub(super) fn keep_matrices(
    gpu: &GpuResources,
    keep: &mut PartMut<'_, f64>,
    region: &impl DeviceSlice<f64>,
    d: usize,
    n1: usize,
) -> Status {
    let d2 = d * d;
    let on = gpu.stream();
    let s1_at = 7 * d2 + 3 * d;
    for (to, from, len) in [(0, 0, d2), (d2, d2, d2), (2 * d2, s1_at, d * n1)] {
        let mut to = part_mut(keep, to, len);
        on.copy_device(&mut to, &part(region, from, len))?;
    }
    Ok(())
}

/// The solve's V and σ into the report `seen`, from where `solve_class`
/// left them in `region`: V at 2d², σ at 7d².
#[track_caller]
pub(super) fn report_solve<H, I, R>(
    walk: &mut Walk<'_, '_, H, I>,
    rep: &R,
    region: &impl DeviceSlice<f64>,
    d: usize,
    seen: &mut Held<R::Buf>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    R: Report,
{
    let d2 = d * d;
    seen.v = walk.read(&part(region, 2 * d2, d2), |x| rep.hold("V", x))??;
    seen.sigma = walk.read(&part(region, 7 * d2, d), <[f64]>::to_vec)?;
    Ok(())
}

/// A fixed walk's solve: the held set `h`'s λ, and its cut from its σ
/// of `d` modes.
pub(super) fn held_solve<B>(h: &Held<B>, d: usize) -> Solved {
    let m = h.lambda.len();
    let dropped = d - m;
    let s_max = h.sigma[d - 1];
    Solved {
        lambda: h.lambda.clone(),
        dropped,
        cut: if dropped > 0 {
            h.sigma[dropped - 1] / s_max
        } else {
            0.0
        },
        kept: h.sigma[dropped] / s_max,
        u: Vec::new(),
    }
}

/// U of `m` kept modes onto its tenant `u`: a fixed walk's from the held
/// set through `host`, an own walk's from where its solve left it in
/// `region`.
#[track_caller]
pub(super) fn u_onto<B, H>(
    gpu: &GpuResources,
    held: Option<&Held<B>>,
    host: &mut Option<H>,
    u: &mut impl DeviceSliceMut<f64>,
    region: &impl DeviceSlice<f64>,
    d: usize,
    m: usize,
) -> Status
where
    B: HeldField,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    match held {
        Some(h) => h.u.onto(gpu, host, u)?,
        None => gpu.stream().copy_device(u, &part(region, u_at(d), d * m))?,
    }
    Ok(())
}

/// What a fixed walk's T and t1 read: the class and its intermediates,
/// the held matrices or none, and U of `m` kept modes over `d`, `n1`
/// the one-body rows.
pub(super) struct FixedT<'a, G> {
    pub(super) class: Class,
    pub(super) get: &'a G,
    pub(super) mats: Option<&'a Part<'a, f64>>,
    pub(super) u: Part<'a, f64>,
    pub(super) d: usize,
    pub(super) n1: usize,
    pub(super) m: usize,
    pub(super) di: i32,
    pub(super) mi: i32,
}

impl<'m, G: Fn(Intermediate) -> Part<'m, f64>> FixedT<'_, G> {
    /// A fixed walk's T = S U into `t` and t1 = S₁ᵀ U into `t1`, over
    /// the held matrices or its own inputs', rebuilt in `region` (the
    /// module's "The fixed walk").
    #[track_caller]
    pub(super) fn form_fixed<H, I>(
        &self,
        walk: &Walk<'_, '_, H, I>,
        t: &mut impl DeviceSliceMut<f64>,
        t1: &mut impl DeviceSliceMut<f64>,
        region: &mut impl DeviceSliceMut<f64>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let (gpu, class, get, u) = (walk.gpu, self.class, self.get, self.u);
        let (d, n1, m, di, mi) = (self.d, self.n1, self.m, self.di, self.mi);
        let d2 = d * d;
        let (mut s_own, mut rest) = split_at_mut(region, d2);
        let (mut k_own, mut rest) = split_at_mut(&mut rest, d2);
        let (mut s1_own, mut rest) = split_at_mut(&mut rest, d * n1);
        let (mut raw_s, mut rest) = split_at_mut(&mut rest, d2);
        let (mut raw_k, mut work) = split_at_mut(&mut rest, d2);
        let (s, s1) = if let Some(x) = self.mats {
            (part(x, 0, d2), part(x, 2 * d2, d * n1))
        } else {
            let into = Rebuilt {
                s: &mut s_own,
                k: &mut k_own,
                s1: &mut s1_own,
            };
            rebuilt(walk, class, get, into, &mut raw_s, &mut raw_k, &mut work)?;
            (part(&s_own, 0, d2), part(&s1_own, 0, d * n1))
        };
        let mut t = part_mut(t, 0, d * m);
        gpu.gemm(OP_T, OP_N, mi, di, di, 1.0, &u, di, &s, di, 0.0, &mut t, mi)?;
        if n1 > 0 {
            let n1i = dispatch(class, n1)?;
            let mut t1 = part_mut(t1, 0, n1 * m);
            gpu.gemm(
                OP_T, OP_T, mi, n1i, di, 1.0, &u, di, &s1, n1i, 0.0, &mut t1, mi,
            )?;
        }
        Ok(())
    }
}

/// The report's rows lent, zeroed: y of `shares` shares and each of
/// `nbra` bras' over `rows`, Δ of `tuples`, and with `own` ȳ and the
/// bras'. A fixed walk ran at the held set's ȳ: its report leaves them
/// empty, not a row-long copy.
pub(super) fn lend_rows<R: Report>(
    rep: &R,
    sh_all: usize,
    nbra: usize,
    rows_all: usize,
    tuples: usize,
    own: bool,
    seen: &mut Held<R::Buf>,
) -> Status {
    seen.y = rep.lend("y", sh_all * rows_all)?;
    seen.ys = rep.lend("the bras' y", nbra * rows_all)?;
    seen.delta = rep.lend("Δ", tuples)?;
    if own {
        seen.y_bar = rep.lend("ȳ", sh_all * rows_all)?;
        seen.ys_bar = rep.lend("the bras' ȳ", nbra * rows_all)?;
    }
    Ok(())
}
