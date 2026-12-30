//! Takes the tangent of the gradient's fold of one unordered uniform pair.
//!
//! Its terms are derived in `qd_uniform_body`'s header, the uniform pairs of
//! the module's "The QD body".

use contracts::debug_requires;
use fb_ci::rdm::{Parity, rdm3_adjoint_scratch_len, trans_rdm3_f3_adjoint};
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::{Error, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut, split_at_mut,
};

use super::qd_body::add_onto;
use crate::nevpt2::adjoint::{Functional, tile_of, whole};
use crate::nevpt2::qd_adjoint::{self, reverse_dm3_onto, reversed_f3_adjoint};

/// Adds the tangent of [`qd_adjoint::uniform_pair_fold`] (the module's
/// "The QD body", the uniform pairs), ẏ_I, ẏ_J and the tangent of
/// (tu|vw)'s bar, onto `onto`.
///
/// It is taken at its point, `vectors` (c_I, c_J) of the swap `parity`,
/// `eri`, `delta` and (I, J)'s transition `dm3`, and the bars `bars` (I,
/// J)'s dm3, f3ca and f3ac then (J, I)'s, along `vectors_dot`, `eri`'s and
/// `dm3`'s tangents `dot` and the bars' tangents `bars_dot`, laid as the
/// fold takes them: ẏ_I, ẏ_J and (tu|vw)'s bar's tangent added onto
/// `onto`. `bars` is read; `bars_dot`'s (I, J) three and (J, I)'s dm3 bar
/// are consumed, as the fold consumes its bars. `scratch` holds `5 n_act⁶`
/// doubles beyond [`qd_adjoint::uniform_pair_fold_scratch`]'s.
/// Enqueue-only.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for `scratch` under its
/// need; a copy's, a zero's, the reversals' and `trans_rdm3_f3_adjoint`'s
/// failures.
#[debug_requires(
    eq!(eri.len(), f.counts.act.pow(4))
        && eq!(delta.len(), f.counts.act.pow(2))
        && eq!(dm3.len(), f.counts.act.pow(6))
        && eq!(dot.0.len(), f.counts.act.pow(4))
        && eq!(dot.1.len(), f.counts.act.pow(6)),
    "eri and its tangent are n_act⁴, delta n_act², dm3 and its tangent n_act⁶"
)]
#[debug_requires(
    bars.iter().all(|b| b.len() == f.counts.act.pow(6))
        && bars_dot.0.iter().all(|b| b.len() == f.counts.act.pow(6))
        && eq!(bars_dot.1.0.len(), f.counts.act.pow(6))
        && eq!(bars_dot.1.1.len(), f.counts.act.pow(6))
        && eq!(bars_dot.1.2.len(), f.counts.act.pow(6)),
    "both orders' bars and their tangents are n_act⁶"
)]
#[debug_requires(
    eq!(vectors_dot.0.len(), vectors.0.len())
        && eq!(vectors_dot.1.len(), vectors.1.len())
        && eq!(onto.0.len(), vectors.0.len())
        && eq!(onto.1.len(), vectors.1.len())
        && eq!(onto.2.len(), f.counts.act.pow(4)),
    "the vectors' tangents and bars are theirs and (tu|vw)'s n_act⁴"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the fold's arguments beside the point's and the bars' tangents"
)]
#[expect(
    clippy::type_complexity,
    reason = "the fold's, (J, I)'s consumed dm3 bar beside its two read f3 bars"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the point's folded bars, then Jᵀ Ė, then J̇ᵀ Ē's three products, in order"
)]
#[track_caller]
pub fn uniform_pair_fold_tangent(
    gpu: &GpuResources,
    f: &Functional,
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, vectors_dot, parity): (
        (Part<'_, f64>, Part<'_, f64>),
        (Part<'_, f64>, Part<'_, f64>),
        Parity,
    ),
    (eri, delta, dm3): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    dot: (Part<'_, f64>, Part<'_, f64>),
    bars: [Part<'_, f64>; 6],
    bars_dot: (
        [&mut PartMut<'_, f64>; 3],
        (&mut PartMut<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    ),
    onto: (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    scratch: &mut PartMut<'_, f64>,
) -> Status {
    let ((bra, ket), (bra_dot, ket_dot)) = (vectors, vectors_dot);
    let (eri_dot, dm3_dot) = dot;
    let a = f.counts.act;
    let (a4, a6) = (a.pow(4), a.pow(6));
    let n_det = strings.0.strings().len() * strings.1.strings().len();
    let need = 5 * a6 + qd_adjoint::uniform_pair_fold_scratch(f, n_det, parity)?;
    if scratch.len() < need {
        return Err(Error::config(format!(
            "nevpt2 uniform pair fold's tangent: its scratch is {} doubles, under the {need} it \
             takes",
            scratch.len()
        )));
    }
    let (bra_out, ket_out, eri_out) = onto;
    let stream = gpu.stream();
    let (mut m3, mut rest) = split_at_mut(scratch, a6);
    let (mut mca, mut rest) = split_at_mut(&mut rest, a6);
    let (mut mac, mut rest) = split_at_mut(&mut rest, a6);
    let (mut t1, mut rest) = split_at_mut(&mut rest, a6);
    let (mut t2, mut work) = split_at_mut(&mut rest, a6);

    // The point's folded bars, as the fold folds them, (tu|vw)'s dropped.
    for (to, from) in [
        (&mut m3, bars[0]),
        (&mut mca, bars[1]),
        (&mut mac, bars[2]),
        (&mut t1, bars[3]),
    ] {
        stream.copy_device(to, &from)?;
    }
    reversed_f3_adjoint(
        gpu,
        a,
        (eri, delta),
        dm3,
        (bars[4], bars[5]),
        (
            &mut part_mut(&mut t2, 0, a4),
            &mut whole(&mut m3),
            &mut whole(&mut mca),
            &mut whole(&mut mac),
        ),
        &mut work,
    )?;
    reverse_dm3_onto(gpu, a, &mut t1, &mut t2, &mut m3)?;

    // Jᵀ Ė, the fold's at the point; then the reversal's adjoint at (tu|vw)'s
    // and dm3's tangents over the point's (J, I) f3 bars, its f3 rows'
    // constant share dropped into t1 and t2.
    let ([d3, dca, dac], (o3, oca, oac)) = bars_dot;
    let mut eri_bar = part_mut(eri_out, 0, a4);
    reversed_f3_adjoint(
        gpu,
        a,
        (eri, delta),
        dm3,
        (oca, oac),
        (
            &mut whole(&mut eri_bar),
            &mut whole(d3),
            &mut whole(dca),
            &mut whole(dac),
        ),
        &mut work,
    )?;
    reversed_f3_adjoint(
        gpu,
        a,
        (eri_dot, delta),
        dm3_dot,
        (bars[4], bars[5]),
        (
            &mut whole(&mut eri_bar),
            &mut whole(d3),
            &mut whole(&mut t1),
            &mut whole(&mut t2),
        ),
        &mut work,
    )?;
    reverse_dm3_onto(gpu, a, o3, &mut t1, d3)?;

    let (mut y_bra, mut rest) = split_at_mut(&mut work, n_det);
    let (mut y_ket, mut rest) = split_at_mut(&mut rest, n_det);
    let (mut eri_one, mut tile) = split_at_mut(&mut rest, a4);
    let mut tile = tile_of(f.tile_bytes, &mut tile, n_det, |w| {
        rdm3_adjoint_scratch_len(a, n_det, w, parity, true)
    });
    // Jᵀ Ė through the bra/ket adjoint at the point, all three bars kept.
    trans_rdm3_f3_adjoint(
        gpu,
        strings,
        (&bra, &ket),
        (parity, parity),
        &eri,
        &*d3,
        (part(dca, 0, a6), part(dac, 0, a6), Some(dm3)),
        (&mut y_bra, &mut y_ket),
        &mut eri_one,
        &mut tile,
    )?;
    add_onto(gpu, &y_bra, bra_out)?;
    add_onto(gpu, &y_ket, ket_out)?;
    add_onto(gpu, &eri_one, &mut eri_bar)?;
    // J̇ᵀ Ē, bilinear in (bra, ket): at (ċ_I, c_J) the ket's bar and
    // (tu|vw)'s are the tangent's share, the bra's the point's; at
    // (c_I, ċ_J) the bra's and (tu|vw)'s.
    let f3_bars = (part(&mca, 0, a6), part(&mac, 0, a6));
    for (moved_bra, (b, k)) in [(true, (bra_dot, ket)), (false, (bra, ket_dot))] {
        trans_rdm3_f3_adjoint(
            gpu,
            strings,
            (&b, &k),
            (parity, parity),
            &eri,
            &m3,
            (f3_bars.0, f3_bars.1, None),
            (&mut y_bra, &mut y_ket),
            &mut eri_one,
            &mut tile,
        )?;
        if moved_bra {
            add_onto(gpu, &y_ket, ket_out)?;
        } else {
            add_onto(gpu, &y_bra, bra_out)?;
        }
        add_onto(gpu, &eri_one, &mut eri_bar)?;
    }
    // and at (tu|vw)'s tangent, dm3's bar zero: the vectors' bars are
    // linear in (tu|vw) through the f3s alone; its (tu|vw) bar is blind to
    // (tu|vw), dropped.
    stream.zero(&mut t1)?;
    trans_rdm3_f3_adjoint(
        gpu,
        strings,
        (&bra, &ket),
        (parity, parity),
        &eri_dot,
        &t1,
        (f3_bars.0, f3_bars.1, Some(dm3)),
        (&mut y_bra, &mut y_ket),
        &mut eri_one,
        &mut tile,
    )?;
    add_onto(gpu, &y_bra, bra_out)?;
    add_onto(gpu, &y_ket, ket_out)
}
