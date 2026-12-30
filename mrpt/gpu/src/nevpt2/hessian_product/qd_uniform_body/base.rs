//! Runs the base point's adjoint over the uniform pairs, Ē's pair bars kept.
//!
//! It is the first stage of the parent's entry: [`uniform_kept_base`] is
//! `qd_adjoint` with the uniform walk, [`UniformKept::walk`], in the pair
//! walk's place.

use std::ops::DerefMut;

use fb_ci::rdm::Parity;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, PartMut, part, part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::super::qd_body::add_onto;
use super::super::qd_sweep::{QdTriple, QdWhole};
use super::{
    EffectiveBars, PairRuns, UNIFORM_WHO, UniformHeld, uniform_bars_lens, uniform_gathered,
    uniform_pair_runs, uniform_sets,
};
use crate::nevpt2::adjoint::Field as F;
use crate::nevpt2::qd_adjoint::{self, Handoff, QdAdjoint, QdBuilt, off_diagonal, qd_adjoint};
use crate::nevpt2::sc::EnergyInputs;
use crate::nevpt2::sc_adjoint::EnergyBars;

/// What the base point's uniform walk reads and keeps: the point, and the
/// held f3s, Ē's pair bars, the pairs' share of ȳ and (tu|vw)'s bar.
struct UniformKept<'r, 's, V> {
    gpu: &'r GpuResources,
    at: &'r QdWhole<'r, V>,
    f3s: &'r mut PartMut<'s, f64>,
    fixed_pairs: &'r mut PartMut<'s, f64>,
    y_pairs: &'r mut PartMut<'s, f64>,
    eri_bar: &'r mut PartMut<'s, f64>,
}

impl<V: DeviceSlice<f64>> UniformKept<'_, '_, V> {
    /// The base point's walk over the uniform pairs at `qd`: their f3s,
    /// `walk` onto the n² bar sets over the roots' `bars` and the kept pair
    /// bars, Ē's pair bars gathered with their traces folded, and each
    /// unordered pair's fold onto its roots' ȳ and (tu|vw)'s bar, that bar
    /// then onto h2e's.
    #[track_caller]
    fn walk<H, T>(
        &mut self,
        qd: &QdBuilt<'_>,
        bars: &mut [EnergyBars<'_>],
        walk: impl FnOnce(
            &[EnergyInputs<'_>],
            &mut [EnergyBars<'_>],
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        host: &mut Option<H>,
        scratch: &mut PartMut<'_, f64>,
    ) -> Result<T> {
        let (gpu, f, strings, vectors) = (self.gpu, self.at.f, self.at.strings, self.at.vectors);
        let (a, n) = (f.counts.act, self.at.weights.len());
        let (a6, n_det) = (a.pow(6), vectors.len() / n);
        let lens = uniform_bars_lens(a, n);
        let ub = lens.iter().sum();
        qd_adjoint::uniform_f3s(
            gpu,
            f,
            qd,
            strings,
            (vectors, Parity::None),
            &mut *self.f3s,
            scratch,
        )?;
        let stream = gpu.stream();
        for run in [
            &mut *self.fixed_pairs,
            &mut *self.y_pairs,
            &mut *self.eri_bar,
        ] {
            stream.zero(run)?;
        }
        let pairs = qd.uniform_pairs(&*self.f3s);
        let (y_pairs, eri_bar) = (&mut *self.y_pairs, &mut *self.eri_bar);
        fb_mcscf::cut(
            part_mut(&mut *self.fixed_pairs, 0, ub),
            &lens,
            Vec::new(),
            |runs: &mut [PartMut<'_, f64>]| {
                let walked = {
                    let mut sets = uniform_sets(bars, runs)?;
                    walk(&pairs, &mut sets, host, scratch)?
                };
                let delta = qd.built.get(F::DeltaA);
                let first = bars
                    .first_mut()
                    .ok_or_else(|| Error::config(format!("{UNIFORM_WHO}: no root's bars")))?;
                let onto = EffectiveBars {
                    h1e: &mut first.h1e,
                    h2e: &mut first.h2e,
                };
                uniform_gathered(gpu, f, qd, &pairs, runs, onto, scratch)?;
                let eri = qd.built.get(F::Eri);
                let c = |r: usize| part(vectors, r * n_det, n_det);
                for (bra, ket) in off_diagonal(n).filter(|(i, j)| i < j) {
                    let PairRuns { mine, theirs } = uniform_pair_runs(runs, n, bra, ket)?;
                    // The fold consumes its dm3s' and f3 bars: it runs
                    // on copies, and Ē's stay for the directions.
                    let (mut t3, mut rest) = split_at_mut(scratch, a6);
                    let (mut tca, mut rest) = split_at_mut(&mut rest, a6);
                    let (mut tac, mut rest) = split_at_mut(&mut rest, a6);
                    let (mut o3, mut work) = split_at_mut(&mut rest, a6);
                    for (to, from) in [
                        (&mut t3, &*mine[0]),
                        (&mut tca, &*mine[1]),
                        (&mut tac, &*mine[2]),
                        (&mut o3, &*theirs[0]),
                    ] {
                        stream.copy_device(to, &part(from, 0, a6))?;
                    }
                    let (mut y_lo, mut y_hi) = split_at_mut(&mut *y_pairs, ket * n_det);
                    qd_adjoint::uniform_pair_fold(
                        gpu,
                        f,
                        strings,
                        ((c(bra), c(ket)), Parity::None),
                        (eri, delta, pairs[bra * n + ket].dm3),
                        [&mut t3, &mut tca, &mut tac],
                        (&mut o3, part(&*theirs[1], 0, a6), part(&*theirs[2], 0, a6)),
                        (
                            &mut part_mut(&mut y_lo, bra * n_det, n_det),
                            &mut part_mut(&mut y_hi, 0, n_det),
                            &mut *eri_bar,
                        ),
                        &mut work,
                    )?;
                }
                // (tu|vw)'s bar onto h2e's, h2e[t, u, v, w] = (tv|uw).
                let swapped = Block::whole(&[a; 4]).permuted(&[0, 2, 1, 3]);
                permute(
                    gpu,
                    1.0,
                    (&*eri_bar, &swapped),
                    1.0,
                    (&mut first.h2e, &Block::whole(&[a; 4])),
                )?;
                Ok(walked)
            },
        )
    }
}

/// The base point's adjoint over the uniform pairs through `walk`, its
/// arrays in `value`'s head and its bars Ē kept in `bars`, Ē's pair bars
/// kept by [`UniformKept::walk`], and the pairs' share of ȳ onto ȳ.
#[track_caller]
pub(super) fn uniform_kept_base<H, T>(
    gpu: &GpuResources,
    at: &QdWhole<'_, impl DeviceSlice<f64>>,
    walk: impl FnOnce(
        &QdBuilt<'_>,
        &[EnergyInputs<'_>],
        &mut [EnergyBars<'_>],
        (&mut PartMut<'_, f64>, usize),
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<T>,
    value: &mut impl DeviceSliceMut<f64>,
    bars: &mut impl DeviceSliceMut<f64>,
    adjoint: QdTriple<
        '_,
        impl DeviceSliceMut<f64>,
        impl DeviceSliceMut<f64>,
        impl DeviceSliceMut<f64>,
    >,
    held: &mut UniformHeld<'_, '_, H>,
) -> Result<QdAdjoint<T>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let (arrays, _) = qd_adjoint::arrays_len(at.f, at.weights.len());
    let mut kept = UniformKept {
        gpu,
        at,
        f3s: &mut held.f3s,
        fixed_pairs: &mut held.fixed_pairs,
        y_pairs: &mut held.y_pairs,
        eri_bar: &mut held.eri_bar,
    };
    let base = qd_adjoint(
        gpu,
        at.f,
        at.weights,
        at.integrals,
        at.strings,
        // The Hessian's callers do not carry the roots' parity yet: none.
        (at.vectors, Parity::None),
        |qd: &QdBuilt<'_>,
         bars: &mut [EnergyBars<'_>],
         lambda: (&mut PartMut<'_, f64>, usize),
         _: &mut Handoff<'_>,
         host: &mut Option<H>,
         scratch: &mut PartMut<'_, f64>| {
            kept.walk(
                qd,
                bars,
                |pairs: &[EnergyInputs<'_>],
                 sets: &mut [EnergyBars<'_>],
                 host: &mut Option<H>,
                 scratch: &mut PartMut<'_, f64>| {
                    walk(qd, pairs, sets, lambda, host, scratch)
                },
                host,
                scratch,
            )
        },
        (&mut part_mut(value, 0, arrays), &mut *bars),
        (&mut *adjoint.h, &mut *adjoint.lambda, &mut *adjoint.y),
        held.host,
        &mut held.work,
    )?;
    add_onto(gpu, &held.y_pairs, adjoint.y)?;
    Ok(base)
}
