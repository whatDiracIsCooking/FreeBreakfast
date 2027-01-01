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
use crate::functional::Functional;
use crate::integrals::tile_of;
use crate::nevpt2::adjoint::whole;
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
    reason = "the fold's arguments beside the point's and the bars' tangents; its callers are outside this file group"
)]
#[expect(
    clippy::type_complexity,
    reason = "the fold's, (J, I)'s consumed dm3 bar beside its two read f3 bars; its callers are outside this file group"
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
    let (m3, mut rest) = split_at_mut(scratch, a6);
    let (mca, mut rest) = split_at_mut(&mut rest, a6);
    let (mac, mut rest) = split_at_mut(&mut rest, a6);
    let (t1, mut rest) = split_at_mut(&mut rest, a6);
    let (t2, work) = split_at_mut(&mut rest, a6);
    let mut room = FoldScratch {
        m3,
        mca,
        mac,
        t1,
        t2,
        work,
    };
    let at = FoldPoint {
        f,
        strings,
        vectors,
        vectors_dot,
        parity,
        eri,
        delta,
        dm3,
        eri_dot: dot.0,
        dm3_dot: dot.1,
        bars,
    };
    let ([d3, dca, dac], (o3, oca, oac)) = bars_dot;
    let mut bars_dot = FoldDot {
        d3,
        dca,
        dac,
        o3,
        oca,
        oac,
    };
    let mut eri_bar = part_mut(eri_out, 0, a4);

    room.point_bars(gpu, &at)?;
    room.reversed(gpu, &at, &mut bars_dot, &mut eri_bar)?;
    room.vectors_back(gpu, &at, &bars_dot, bra_out, ket_out, &mut eri_bar)
}

/// The fold's point and the direction through it: the pair's vectors and
/// their tangents, (tu|vw), δ and (I, J)'s dm3 with (tu|vw)'s and dm3's
/// tangents, and Ē's bars, (I, J)'s dm3, f3ca and f3ac then (J, I)'s.
struct FoldPoint<'r> {
    f: &'r Functional,
    strings: (&'r DeviceStringSet<'r>, &'r DeviceStringSet<'r>),
    /// (c_I, c_J).
    vectors: (Part<'r, f64>, Part<'r, f64>),
    /// (ċ_I, ċ_J).
    vectors_dot: (Part<'r, f64>, Part<'r, f64>),
    parity: Parity,
    eri: Part<'r, f64>,
    delta: Part<'r, f64>,
    dm3: Part<'r, f64>,
    eri_dot: Part<'r, f64>,
    dm3_dot: Part<'r, f64>,
    bars: [Part<'r, f64>; 6],
}

/// The bars' tangents Ė of one unordered pair: (I, J)'s dm3, f3ca and f3ac
/// and (J, I)'s dm3, consumed, and (J, I)'s f3ca and f3ac, read.
struct FoldDot<'r, 'x, 'o> {
    d3: &'r mut PartMut<'x, f64>,
    dca: &'r mut PartMut<'x, f64>,
    dac: &'r mut PartMut<'x, f64>,
    o3: &'r mut PartMut<'o, f64>,
    oca: Part<'r, f64>,
    oac: Part<'r, f64>,
}

/// [`uniform_pair_fold_tangent`]'s scratch, carved: the point's folded
/// bars (dm3's, f3ca's and f3ac's), two spare `n_act⁶` runs and the work.
struct FoldScratch<'s> {
    m3: PartMut<'s, f64>,
    mca: PartMut<'s, f64>,
    mac: PartMut<'s, f64>,
    t1: PartMut<'s, f64>,
    t2: PartMut<'s, f64>,
    work: PartMut<'s, f64>,
}

impl FoldScratch<'_> {
    /// The point's folded bars, as the fold folds them, (tu|vw)'s dropped.
    #[track_caller]
    fn point_bars(&mut self, gpu: &GpuResources, at: &FoldPoint<'_>) -> Status {
        let a = at.f.counts.act;
        let stream = gpu.stream();
        for (to, from) in [
            (&mut self.m3, at.bars[0]),
            (&mut self.mca, at.bars[1]),
            (&mut self.mac, at.bars[2]),
            (&mut self.t1, at.bars[3]),
        ] {
            stream.copy_device(to, &from)?;
        }
        reversed_f3_adjoint(
            gpu,
            a,
            (at.eri, at.delta),
            at.dm3,
            (at.bars[4], at.bars[5]),
            (
                &mut part_mut(&mut self.t2, 0, a.pow(4)),
                &mut whole(&mut self.m3),
                &mut whole(&mut self.mca),
                &mut whole(&mut self.mac),
            ),
            &mut self.work,
        )?;
        reverse_dm3_onto(gpu, a, &mut self.t1, &mut self.t2, &mut self.m3)
    }

    /// Jᵀ Ė's reversal, the fold's at the point, onto `eri_bar` and (I,
    /// J)'s Ė; then the reversal's adjoint at (tu|vw)'s and dm3's tangents
    /// over the point's (J, I) f3 bars, its f3 rows' constant share dropped
    /// into the spare runs.
    #[track_caller]
    fn reversed(
        &mut self,
        gpu: &GpuResources,
        at: &FoldPoint<'_>,
        dot: &mut FoldDot<'_, '_, '_>,
        eri_bar: &mut PartMut<'_, f64>,
    ) -> Status {
        let a = at.f.counts.act;
        reversed_f3_adjoint(
            gpu,
            a,
            (at.eri, at.delta),
            at.dm3,
            (dot.oca, dot.oac),
            (
                &mut whole(eri_bar),
                &mut whole(dot.d3),
                &mut whole(dot.dca),
                &mut whole(dot.dac),
            ),
            &mut self.work,
        )?;
        reversed_f3_adjoint(
            gpu,
            a,
            (at.eri_dot, at.delta),
            at.dm3_dot,
            (at.bars[4], at.bars[5]),
            (
                &mut whole(eri_bar),
                &mut whole(dot.d3),
                &mut whole(&mut self.t1),
                &mut whole(&mut self.t2),
            ),
            &mut self.work,
        )?;
        reverse_dm3_onto(gpu, a, dot.o3, &mut self.t1, dot.d3)
    }

    /// The bra/ket adjoints onto ẏ_I in `bra_out`, ẏ_J in `ket_out` and
    /// `eri_bar`: Jᵀ Ė at the point, then J̇ᵀ Ē's three products at the
    /// point's folded bars.
    #[track_caller]
    fn vectors_back(
        &mut self,
        gpu: &GpuResources,
        at: &FoldPoint<'_>,
        dot: &FoldDot<'_, '_, '_>,
        bra_out: &mut impl DeviceSliceMut<f64>,
        ket_out: &mut impl DeviceSliceMut<f64>,
        eri_bar: &mut PartMut<'_, f64>,
    ) -> Status {
        let (f, strings, parity) = (at.f, at.strings, at.parity);
        let ((bra, ket), (bra_dot, ket_dot)) = (at.vectors, at.vectors_dot);
        let (eri, dm3, eri_dot) = (at.eri, at.dm3, at.eri_dot);
        let a = f.counts.act;
        let (a4, a6) = (a.pow(4), a.pow(6));
        let n_det = strings.0.strings().len() * strings.1.strings().len();
        let Self {
            m3,
            mca,
            mac,
            t1,
            work,
            ..
        } = self;
        let (mut y_bra, mut rest) = split_at_mut(work, n_det);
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
            &*dot.d3,
            (part(&*dot.dca, 0, a6), part(&*dot.dac, 0, a6), Some(dm3)),
            (&mut y_bra, &mut y_ket),
            &mut eri_one,
            &mut tile,
        )?;
        add_onto(gpu, &y_bra, bra_out)?;
        add_onto(gpu, &y_ket, ket_out)?;
        add_onto(gpu, &eri_one, eri_bar)?;
        // J̇ᵀ Ē, bilinear in (bra, ket): at (ċ_I, c_J) the ket's bar and
        // (tu|vw)'s are the tangent's share, the bra's the point's; at
        // (c_I, ċ_J) the bra's and (tu|vw)'s.
        let f3_bars = (part(&*mca, 0, a6), part(&*mac, 0, a6));
        for (moved_bra, (b, k)) in [(true, (bra_dot, ket)), (false, (bra, ket_dot))] {
            trans_rdm3_f3_adjoint(
                gpu,
                strings,
                (&b, &k),
                (parity, parity),
                &eri,
                &*m3,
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
            add_onto(gpu, &eri_one, eri_bar)?;
        }
        // and at (tu|vw)'s tangent, dm3's bar zero: the vectors' bars are
        // linear in (tu|vw) through the f3s alone; its (tu|vw) bar is blind to
        // (tu|vw), dropped.
        gpu.stream().zero(&mut *t1)?;
        trans_rdm3_f3_adjoint(
            gpu,
            strings,
            (&bra, &ket),
            (parity, parity),
            &eri_dot,
            &*t1,
            (f3_bars.0, f3_bars.1, Some(dm3)),
            (&mut y_bra, &mut y_ket),
            &mut eri_one,
            &mut tile,
        )?;
        add_onto(gpu, &y_bra, bra_out)?;
        add_onto(gpu, &y_ket, ket_out)
    }
}
