//! Holds the uniform walk's report: U, M and M_Δ read off the device beside the host sums.

use std::ops::DerefMut;

use fb_core::error_handling::Result;
use fb_core_gpu::device::{HostSliceMut, Part, part};

use super::super::held::{Held, Report};
use super::Stack;
use super::bars::SpanReport;
use super::batch::Tally;
use crate::class_solve::Walk;

/// The walk's report where `rep` is on, else an empty one: U, M and M_Δ
/// read in that order, the pencil's `lambda`, the span's V and σ and the
/// batches' host sums.
///
/// # Errors
/// A read's failure, or the report's refusal to hold a field.
#[track_caller]
pub(super) fn held_report<R, H, I>(
    walk: &mut Walk<'_, '_, H, I>,
    rep: &R,
    st: &Stack<'_>,
    u: Part<'_, f64>,
    lambda: Vec<f64>,
    tally: Tally<R::Buf>,
    span: SpanReport<R::Buf>,
) -> Result<Held<R::Buf>>
where
    R: Report,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let m = lambda.len();
    let report = if rep.on() {
        Held {
            u: walk.read(&u, |x| rep.hold("U", x))??,
            lambda,
            v: span.v,
            sigma: span.sigma,
            y: tally.rep_y,
            delta: tally.rep_delta,
            y_bar: tally.rep_y_bar,
            m: walk.read(&part(&st.mgg, 0, m * m), |x| rep.hold("M", x))??,
            m_delta: walk.read(&part(&st.mgg_delta, 0, m * m), |x| rep.hold("M_Δ", x))??,
            core_bar: tally.core_bar,
            virt_bar: tally.virt_bar,
            ys: R::Buf::default(),
            ys_bar: R::Buf::default(),
            h_frame: tally.h_frame,
        }
    } else {
        Held::empty()
    };
    Ok(report)
}
