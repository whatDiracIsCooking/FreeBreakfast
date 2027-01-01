//! Runs one direction's sweep of the QD body: the pair walk's second
//! order, the pairs, then every root's own reverse pass.
//!
//! The structs name what a QD sweep reads, its room and its bars; the
//! uniform sweep takes the same and shares [`qd_roots_back`]. The sections
//! an item cites are `qd_body`'s.

use std::ops::DerefMut;

use fb_ci::rdm::{Parity, rdm3_adjoint, rdm3_adjoint_scratch_len, trans_rdm3_adjoint};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::back::{
    Arrays, Frame, Line, RdmBars, RdmOnto, Slot, integrals_back, polarized, table_back,
};
use super::body::Spares;
#[cfg(doc)]
use super::body::adjoint_tangent;
use super::qd_body::{QD_WHO, add_onto, fold, keep_pair};
use crate::functional::{Functional, traces_adjoint};
use crate::inputs::EnergyBars;
use crate::integrals::tile_of;
use crate::nevpt2::adjoint::{Built, Field, Field as F, Shape, read, whole};
use crate::nevpt2::qd_adjoint::{self, Handoff, QdBuilt, off_diagonal, own_len};
use crate::nevpt2::sc_adjoint::transition_len;
use crate::nevpt2::tangent::QdOutputs;

/// What a QD sweep reads: the functional, the roots at their weights, one
/// direction's ċ and ẇ, the arrays' value, tangent and Ē, and Ē's own and
/// pair bars.
pub(super) struct QdPoint<'r, V> {
    pub(super) f: &'r Functional,
    pub(super) weights: &'r [f64],
    /// The direction's ẇ, none at fixed weights.
    pub(super) w_dot: Option<&'r [f64]>,
    /// γ̄_SA at the point.
    pub(super) gamma_bar: &'r [f64],
    /// Each root's γ_r at the point.
    pub(super) gammas: &'r [Vec<f64>],
    pub(super) strings: (&'r DeviceStringSet<'r>, &'r DeviceStringSet<'r>),
    /// The roots, stacked.
    pub(super) vectors: &'r V,
    /// The direction's ċ, every root's, stacked.
    pub(super) c_dot: Part<'r, f64>,
    /// Each root's polarization step.
    pub(super) steps: &'r [Option<f64>],
    pub(super) x: &'r QdBuilt<'r>,
    pub(super) dot: &'r QdBuilt<'r>,
    /// Ē's shared bars.
    pub(super) fixed: &'r Built<'r>,
    /// Ē's bars of each root's own RDMs.
    pub(super) fixed_own: Part<'r, f64>,
    /// Ē's pair bars, folded.
    pub(super) fixed_pairs: Part<'r, f64>,
}

/// What a QD entry reads over every direction, a [`QdPoint`] before it is
/// sliced: the functional, the roots at their weights, the integrals, and
/// every direction's ḣ, Ḃ, ċ, ẇ and polarization steps.
pub(super) struct QdWhole<'r, V> {
    pub(super) f: &'r Functional,
    pub(super) weights: &'r [f64],
    /// h and B at the point.
    pub(super) integrals: (Part<'r, f64>, Part<'r, f64>),
    pub(super) strings: (&'r DeviceStringSet<'r>, &'r DeviceStringSet<'r>),
    /// The roots, stacked.
    pub(super) vectors: &'r V,
    /// Every direction's ḣ.
    pub(super) h_dot: Part<'r, f64>,
    /// Every direction's Ḃ.
    pub(super) b_dot: Part<'r, f64>,
    /// Every direction's ċ, every root's, stacked.
    pub(super) c_dot: Part<'r, f64>,
    /// Every direction's ẇ, none at fixed weights.
    pub(super) w_dot: Option<&'r [f64]>,
    /// Each root's polarization step, direction after direction.
    pub(super) steps: &'r [Option<f64>],
}

impl<V: DeviceSlice<f64>> QdWhole<'_, V> {
    /// Direction `k`'s [`QdPoint`] over the point's `folded` and Ē's pair
    /// bars `fixed_pairs`.
    pub(super) fn direction<'p>(
        &'p self,
        k: usize,
        folded: &'p QdFolded<'_>,
        fixed_pairs: Part<'p, f64>,
    ) -> QdPoint<'p, V> {
        let (n, ny) = (self.weights.len(), self.vectors.len());
        QdPoint {
            f: self.f,
            weights: self.weights,
            w_dot: self.w_dot.map(|w| &w[k * n..(k + 1) * n]),
            gamma_bar: folded.gamma_bar,
            gammas: &folded.gammas,
            strings: self.strings,
            vectors: self.vectors,
            c_dot: part(&self.c_dot, k * ny, ny),
            steps: &self.steps[k * n..(k + 1) * n],
            x: &folded.x.qd,
            dot: &folded.dots[k].qd,
            fixed: &folded.fixed,
            fixed_own: folded.fixed_own,
            fixed_pairs,
        }
    }
}

/// What every direction's sweep reads at the point beside a [`QdWhole`]:
/// γ̄_SA, each root's γ_r, the builders' value and every direction's
/// tangent, and Ē's shared and own bars.
pub(super) struct QdFolded<'r> {
    /// γ̄_SA at the point.
    pub(super) gamma_bar: &'r [f64],
    /// Each root's γ_r at the point.
    pub(super) gammas: Vec<Vec<f64>>,
    pub(super) x: QdOutputs<'r>,
    /// A direction's tangent each.
    pub(super) dots: Vec<QdOutputs<'r>>,
    /// Ē's shared bars.
    pub(super) fixed: Built<'r>,
    /// Ē's bars of each root's own RDMs.
    pub(super) fixed_own: Part<'r, f64>,
}

/// The three runs of an adjoint or of a product, each of its own type: h̄,
/// Λ and every root's ȳ, or every direction's ḣ̄, Λ̇ and ẏ.
pub(super) struct QdTriple<'r, A, B, C> {
    pub(super) h: &'r mut A,
    pub(super) lambda: &'r mut B,
    pub(super) y: &'r mut C,
}

impl<'r, A, B, C> From<(&'r mut A, &'r mut B, &'r mut C)> for QdTriple<'r, A, B, C> {
    fn from((h, lambda, y): (&'r mut A, &'r mut B, &'r mut C)) -> Self {
        Self { h, lambda, y }
    }
}

impl<A, B, C> QdTriple<'_, A, B, C>
where
    A: DeviceSliceMut<f64>,
    B: DeviceSliceMut<f64>,
    C: DeviceSliceMut<f64>,
{
    /// Direction `k`'s runs of a product, `lens` doubles a direction each.
    pub(super) fn direction(&mut self, k: usize, lens: [usize; 3]) -> [PartMut<'_, f64>; 3] {
        let [h, lambda, y] = lens;
        [
            part_mut(self.h, k * h, h),
            part_mut(self.lambda, k * lambda, lambda),
            part_mut(self.y, k * y, y),
        ]
    }
}

/// A QD sweep's room beside Ė's bars: the pairs' Ė, the held spares, the
/// host end and the work.
pub(super) struct QdScratch<'r, 's, 'p, 'w, H> {
    pub(super) pairs_dot: &'r mut PartMut<'p, f64>,
    pub(super) spares: &'r mut Spares<'s>,
    pub(super) host: &'r mut Option<H>,
    pub(super) work: &'r mut PartMut<'w, f64>,
}

/// Ė's bars of a QD sweep, cut: the shared fields' runs, each root's own
/// ten, and ε's bars' tangents, the traces each root's own.
pub(super) struct QdBars<'r, 'a> {
    pub(super) shared: &'r mut [PartMut<'a, f64>],
    pub(super) owns: &'r mut [PartMut<'a, f64>],
    pub(super) frame: Frame,
}

/// The lengths of a QD sweep's bars over `n` roots: the shared fields'
/// then each root's own ten.
pub(super) fn qd_bars_lens(s: &Shape, n: usize) -> Vec<usize> {
    let (a2, a4, a6) = (s.a * s.a, s.a.pow(4), s.a.pow(6));
    s.lens()
        .into_iter()
        .chain((0..n).flat_map(|_| [a2, a4, a6, a6, a6, 0, 0, 0, 0, 0]))
        .collect()
}

/// One direction's QD sweep (the module's "The QD body"): the pair walk's
/// second order onto Ė in `bar_dot` and Λ̇, each pair's transition bars'
/// tangent kept in the room's `pairs_dot`; each pair's Ė folded and onto
/// ẏ_bra and ẏ_ket at the roots, and Ē's at the direction's (ċ_bra,
/// ċ_ket); the frame and the table but the traces backwards; each root's
/// own RDM step, as [`adjoint_tangent`]'s sweep at its root with w_r
/// γ̄_SA's tangent onto its dm1 bar first; then the integrals, into `slot`.
pub(super) fn qd_sweep<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, R>(
    gpu: &GpuResources,
    at: &QdPoint<'_, impl DeviceSlice<f64>>,
    hvp: &mut impl FnMut(
        &QdBuilt<'_>,
        &QdBuilt<'_>,
        &mut [EnergyBars<'_>],
        (&mut PartMut<'_, f64>, usize),
        &mut Handoff<'_>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<R>,
    bar_dot: &mut impl DeviceSliceMut<f64>,
    slot: Slot<'_, '_>,
    room: &mut QdScratch<'_, '_, '_, '_, H>,
) -> Result<(R, Vec<f64>)> {
    let s = at.x.built.shape;
    let n = at.weights.len();
    let stream = gpu.stream();
    stream.zero(&mut *slot.h)?;
    stream.zero(&mut *slot.lambda)?;
    stream.zero(&mut *slot.y)?;
    let (_, bars_len) = qd_adjoint::arrays_len(at.f, n);
    let mut bars = part_mut(bar_dot, 0, bars_len);
    stream.zero(&mut bars)?;
    let lens = qd_bars_lens(&s, n);
    fb_mcscf::cut(
        bars,
        &lens,
        Vec::new(),
        |runs: &mut [PartMut<'_, f64>]| {
            let (shared, owns) = runs.split_at_mut(Field::ALL.len());
            #[expect(
                clippy::disallowed_macros,
                reason = "the orbital energies' bars' tangents, a double an orbital"
            )]
            let frame = Frame {
                e_core: vec![0.0; s.c],
                e_virt: vec![0.0; s.v],
                traces: false,
            };
            let mut bars = QdBars {
                shared,
                owns,
                frame,
            };

            // The pair walk's second order onto Ė, each root's own RDMs' on
            // its set and the shared fields' on root 0's, onto Λ̇, and each
            // pair's transition bars' tangent kept.
            let report = qd_second_order(gpu, at, &mut bars, hvp, &mut *slot.lambda, room)?;

            // Each pair: Ė folded and through the bra/ket adjoint at the roots
            // onto ẏ_bra and ẏ_ket, Jᵀ Ė; and Ē's at the direction's
            // (ċ_bra, ċ_ket), J̇ᵀ Ē, bilinear in (bra, ket), so one call is
            // both roots' tangent.
            qd_pairs_back(
                gpu,
                at,
                room.pairs_dot,
                &mut *slot.y,
                room.spares,
                room.work,
            )?;

            let p_dot = qd_roots_back(gpu, at, bars, slot, room.spares, room.host, room.work)?;
            Ok((report, p_dot))
        },
    )
}

/// One [`EnergyBars`] a root over Ė's bars `bars`: each root's own RDMs'
/// runs, the shared fields' and ε's bars' tangents on root 0's, the other
/// roots' on their own empty runs; `who` names the caller in its errors.
pub(super) fn root_bar_sets<'s>(
    who: &str,
    bars: &'s mut QdBars<'_, '_>,
) -> Result<Vec<EnergyBars<'s>>> {
    let QdBars {
        shared,
        owns,
        frame,
    } = bars;
    let [
        ..,
        h2e_b,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        h1e_b,
        sr_b,
        _,
        _,
        _,
        _,
        si_b,
        sir_b,
    ] = <&mut [PartMut<'_, f64>; 27]>::try_from(&mut **shared)
        .map_err(|_| Error::config(format!("{who}: the shared bars are not laid out")))?;
    let mut first = Some([h1e_b, h2e_b, sr_b, si_b, sir_b].map(|b| whole(b)));
    let mut energies = Some((&mut frame.e_core[..], &mut frame.e_virt[..]));
    owns.chunks_mut(10)
        .map(|chunk| {
            let [dm1, dm2, dm3, f3ca, f3ac, x1, x2, x3, x4, x5] =
                <&mut [PartMut<'_, f64>; 10]>::try_from(chunk)
                    .map_err(|_| Error::config(format!("{who}: a root's bars are not laid out")))?;
            let [h1e, h2e, h1e_v_sr, h1e_v_si, h1e_v_sir] = first
                .take()
                .unwrap_or_else(|| [x1, x2, x3, x4, x5].map(|b| whole(b)));
            let (e_core, e_virt): (&mut [f64], &mut [f64]) =
                energies.take().unwrap_or((&mut [], &mut []));
            Ok(EnergyBars {
                h1e,
                h2e,
                h1e_v_sr,
                h1e_v_si,
                h1e_v_sir,
                dm1: whole(dm1),
                dm2: whole(dm2),
                dm3: whole(dm3),
                f3ca: whole(f3ca),
                f3ac: whole(f3ac),
                e_core,
                e_virt,
            })
        })
        .collect()
}

/// The pair walk's second order of a QD sweep: `hvp` at the value and the
/// direction onto Ė's sets over `bars` and onto Λ̇ in `lambda_k`, each
/// pair's transition bars' tangent kept in the room's `pairs_dot`; it
/// returns the walk's report.
fn qd_second_order<H, R>(
    gpu: &GpuResources,
    at: &QdPoint<'_, impl DeviceSlice<f64>>,
    bars: &mut QdBars<'_, '_>,
    hvp: &mut impl FnMut(
        &QdBuilt<'_>,
        &QdBuilt<'_>,
        &mut [EnergyBars<'_>],
        (&mut PartMut<'_, f64>, usize),
        &mut Handoff<'_>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<R>,
    lambda_k: &mut PartMut<'_, f64>,
    room: &mut QdScratch<'_, '_, '_, '_, H>,
) -> Result<R> {
    let n = at.weights.len();
    let mut energy_bars = root_bar_sets(QD_WHO, bars)?;
    let pairs_dot = &mut *room.pairs_dot;
    let mut keep = |bra: usize, ket: usize, got: [Part<'_, f64>; 3]| -> Status {
        keep_pair(gpu, n, bra, ket, got, &mut *pairs_dot)
    };
    hvp(
        at.x,
        at.dot,
        &mut energy_bars,
        (lambda_k, 0),
        &mut keep,
        room.host,
        room.work,
    )
}

/// Each ordered pair of a QD sweep: its Ė in `pairs_dot` folded and through
/// the bra/ket adjoint at the roots onto ẏ_bra and ẏ_ket in `y_k`, and Ē's
/// at the direction's (ċ_bra, ċ_ket) where any ċ moves.
fn qd_pairs_back(
    gpu: &GpuResources,
    at: &QdPoint<'_, impl DeviceSlice<f64>>,
    pairs_dot: &mut PartMut<'_, f64>,
    y_k: &mut PartMut<'_, f64>,
    spares: &mut Spares<'_>,
    work: &mut PartMut<'_, f64>,
) -> Status {
    let a = at.x.built.shape.a;
    let (a2, a4, a6) = (a * a, a.pow(4), a.pow(6));
    let n = at.weights.len();
    let n_det = at.vectors.len() / n;
    let tl = transition_len(a);
    let c = |r: usize| part(at.vectors, r * n_det, n_det);
    let u = |r: usize| part(&at.c_dot, r * n_det, n_det);
    let x_pairs = at.x.pairs();
    let delta = at.x.built.get(F::DeltaA);
    let Spares { y: [y0, y1], .. } = spares;
    let moves = at.steps.iter().any(Option::is_some);
    for (k, (bra, ket)) in off_diagonal(n).enumerate() {
        let mut slot = part_mut(pairs_dot, k * tl, tl);
        fold(
            gpu,
            a,
            at.f.electrons,
            delta,
            &x_pairs[bra * n + ket],
            &mut slot,
            work,
        )?;
        let tile = |w| rdm3_adjoint_scratch_len(a, n_det, w, Parity::None, false);
        let points = [
            Some((c(bra), c(ket), part(&slot, a2 + a4, a6))),
            moves.then(|| {
                let dm3_bar = part(&at.fixed_pairs, k * tl + a2 + a4, a6);
                (u(bra), u(ket), dm3_bar)
            }),
        ];
        for (bra_v, ket_v, dm3_bar) in points.into_iter().flatten() {
            trans_rdm3_adjoint(
                gpu,
                at.strings,
                (&bra_v, &ket_v),
                (Parity::None, Parity::None),
                &dm3_bar,
                (&mut *y0, &mut *y1),
                &mut tile_of(at.f.tile_bytes, work, n_det, tile),
            )?;
            add_onto(gpu, &*y0, &mut part_mut(y_k, bra * n_det, n_det))?;
            add_onto(gpu, &*y1, &mut part_mut(y_k, ket * n_det, n_det))?;
        }
    }
    Ok(())
}

/// ṗ_r = ⟨γ̄̇_SA, γ_r⟩ + ⟨γ̄_SA, γ̇_r⟩ a root, E[W]'s weight row: γ̄̇_SA read
/// from `gamma_bar_dot` and each γ̇_r from `dot`'s diagonal pair.
fn weight_row<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    host: &mut Option<H>,
    gamma_bar_dot: &Part<'_, f64>,
    dot: &QdBuilt<'_>,
    gamma_bar: &[f64],
    gammas: &[Vec<f64>],
) -> Result<Vec<f64>> {
    let n = gammas.len();
    let gamma_bar_dot = read(gpu, host, gamma_bar_dot)?;
    let dot_pairs = dot.pairs();
    (0..n)
        .map(|r| {
            let gamma_dot = read(gpu, host, &dot_pairs[r * n + r].dm1)?;
            let along = |p: &[f64], q: &[f64]| -> f64 { p.iter().zip(q).map(|(p, q)| p * q).sum() };
            Ok(along(&gamma_bar_dot, &gammas[r]) + along(gamma_bar, &gamma_dot))
        })
        .collect()
}

/// A root's dm1 bar's tangent: `weight` γ̄_SA's tangent `gamma` onto
/// `dm1_b`, and the weight slot's one-slot term, `rate` γ̄_SA at Ē's bar,
/// where the weight moves.
fn own_dm1_bar(
    gpu: &GpuResources,
    a: usize,
    weight: f64,
    rate: Option<f64>,
    gamma: &Part<'_, f64>,
    fixed: &Built<'_>,
    dm1_b: &mut PartMut<'_, f64>,
) -> Status {
    let square = Block::whole(&[a, a]);
    permute(gpu, weight, (gamma, &square), 1.0, (&mut *dm1_b, &square))?;
    // The weight slot's one-slot term: ẇ_r γ̄_SA at Ē's bar.
    if let Some(rate) = rate.filter(|&w| w != 0.0) {
        let bar = fixed.get(F::Dm1);
        let gamma = part(&bar, 0, a * a);
        permute(gpu, rate, (&gamma, &square), 1.0, (dm1_b, &square))?;
    }
    Ok(())
}

/// A QD sweep's rest once its pairs are folded (the module's "The QD
/// body"): the frame and the table but the traces backwards over the
/// shared bars, ṗ, each root's own RDM step over its own bars and the
/// integrals, into `slot`; it returns ṗ. [`qd_sweep`]'s and
/// the uniform sweep's, whose pairs differ.
pub(super) fn qd_roots_back<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    at: &QdPoint<'_, impl DeviceSlice<f64>>,
    bars: QdBars<'_, '_>,
    slot: Slot<'_, '_>,
    spares: &mut Spares<'_>,
    host: &mut Option<H>,
    work: &mut PartMut<'_, f64>,
) -> Result<Vec<f64>> {
    let QdPoint {
        f, x, dot, fixed, ..
    } = *at;
    let QdBars {
        shared,
        owns,
        frame,
    } = bars;
    let a = x.built.shape.a;
    let (a2, a4, a6) = (a * a, a.pow(4), a.pow(6));
    let n = at.weights.len();
    let n_det = at.vectors.len() / n;
    let own = own_len(a);
    let c = |r: usize| part(at.vectors, r * n_det, n_det);
    let xs = Arrays {
        f,
        x: &x.built,
        dot: &dot.built,
        fixed,
    };
    let x_pairs = x.pairs();
    let delta = x.built.get(F::DeltaA);
    // 1. to 3. The frame and the table but the traces backwards, and
    // B_cc's diagonal: γ̄_SA's tangent collects in the shared dm1 bar.
    table_back(gpu, xs, shared, frame, slot.h, host, work)?;

    // ṗ_r = ⟨γ̄̇_SA, γ_r⟩ + ⟨γ̄_SA, γ̇_r⟩, E[W]'s weight row.
    let gamma_bar_dot = part(&shared[Field::Dm1 as usize], 0, a2);
    let p_dot = weight_row(gpu, host, &gamma_bar_dot, dot, at.gamma_bar, at.gammas)?;

    // 4. Each root's own: w_r γ̄_SA's tangent onto its dm1 bar, the
    // traces backwards, its RDMs' Ė onto ẏ_r and (tu|vw)'s bar; then
    // (tu|vw)'s tangent at Ē's f3 bars, dm3's zero, and Ē's bra/ket
    // share at c_r ± s ċ_r by polarization.
    let len = |w| rdm3_adjoint_scratch_len(a, n_det, w, Parity::None, true);
    for (r, chunk) in owns.chunks_mut(10).enumerate() {
        let [dm1_b, dm2_b, dm3_b, f3ca_b, f3ac_b, ..] =
            <&mut [PartMut<'_, f64>; 10]>::try_from(chunk)
                .map_err(|_| Error::config(format!("{QD_WHO}: a root's bars are not laid out")))?;
        let gamma = part(&shared[Field::Dm1 as usize], 0, a2);
        let rate = at.w_dot.map(|w| w[r]);
        own_dm1_bar(gpu, a, at.weights[r], rate, &gamma, fixed, dm1_b)?;
        let pair = &x_pairs[r * n + r];
        traces_adjoint(
            gpu,
            (a, 1.0 / f.electrons as f64),
            delta,
            (pair.dm2, pair.dm3),
            part(dm1_b, 0, a2),
            dm2_b,
            dm3_b,
            work,
        )?;
        let mut y_r = part_mut(slot.y, r * n_det, n_det);
        let Spares {
            zero_dm3,
            y: [y0, _],
            eri: [eri0, _],
            ..
        } = &mut *spares;
        rdm3_adjoint(
            gpu,
            at.strings,
            (&c(r), Parity::None),
            &x.built.get(F::Eri),
            &part(dm3_b, 0, a6),
            Some((part(f3ca_b, 0, a6), part(f3ac_b, 0, a6), None)),
            &mut *y0,
            &mut *eri0,
            &mut tile_of(f.tile_bytes, work, n_det, len),
        )?;
        add_onto(gpu, &*y0, &mut y_r)?;
        add_onto(gpu, &*eri0, &mut shared[Field::Eri as usize])?;
        let fixed_at = |k: usize| part(&at.fixed_own, r * own + a2 + a4 + k * a6, a6);
        rdm3_adjoint(
            gpu,
            at.strings,
            (&c(r), Parity::None),
            &dot.built.get(F::Eri),
            &*zero_dm3,
            Some((fixed_at(1), fixed_at(2), None)),
            &mut *y0,
            &mut *eri0,
            &mut tile_of(f.tile_bytes, work, n_det, len),
        )?;
        add_onto(gpu, &*y0, &mut y_r)?;
        let line = Line {
            strings: at.strings,
            vector: &c(r),
            c_dot: part(&at.c_dot, r * n_det, n_det),
            step: at.steps[r],
        };
        let bars = RdmBars {
            eri: x.built.get(F::Eri),
            dm3: fixed_at(0),
            f3ca: fixed_at(1),
            f3ac: fixed_at(2),
        };
        let onto = RdmOnto {
            y: &mut y_r,
            eri: &mut shared[Field::Eri as usize],
        };
        polarized(gpu, &line, &bars, spares, onto, work, f.tile_bytes)?;
    }

    // 5. and 6. (tu|vw)'s bar onto h2e's, the integrals backwards, and
    // the symmetrization.
    integrals_back(gpu, xs, shared, slot.h, slot.lambda, work)?;
    Ok(p_dot)
}
