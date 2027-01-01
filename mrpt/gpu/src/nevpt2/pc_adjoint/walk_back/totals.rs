//! Holds the walk's host-side sums and takes them, after the loop, onto each seed's orbital bars, its couplings and the return.

use std::ops::DerefMut;

use fb_ci::srsi;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};

use super::super::held::{Held, HeldField, Report};
use super::super::one_class::Ket;
use super::super::span::{span_basis, span_len};
use crate::class::Class;
use crate::class_solve::{ClassEnergy, Poles, Solved, Walk};
use crate::integrals::Counts;
use crate::intermediates::Intermediate;

/// The sums a walk keeps on the host: its energy and poles, an own
/// walk's seed-free terms (each bra's coupling, and the orbital
/// energies' bars a term at a time, the ket's own then each bra's), and
/// each seed's couplings and orbital energies' bars.
pub(super) struct Totals {
    pub(super) energy: f64,
    pub(super) poles: Poles,
    pub(super) shared_couplings: Vec<f64>,
    pub(super) core_terms: Vec<f64>,
    pub(super) virt_terms: Vec<f64>,
    pub(super) couplings: Vec<Vec<f64>>,
    pub(super) core_bars: Vec<Vec<f64>>,
    pub(super) virt_bars: Vec<Vec<f64>>,
}

impl Totals {
    /// The sums at zero before the walk, of `k` seeds and `nbra` bras: an
    /// own walk's orbital energies' bars a seed, a fixed walk's the held
    /// set's.
    #[expect(
        clippy::disallowed_macros,
        reason = "the couplings and the orbital energies' bars"
    )]
    pub(super) fn start<B>(counts: &Counts, nbra: usize, k: usize, held: Option<&Held<B>>) -> Self {
        let terms = 1 + nbra;
        let (core_bars, virt_bars) = match held {
            None => (
                vec![vec![0.0; counts.core]; k],
                vec![vec![0.0; counts.virt]; k],
            ),
            Some(h) => (vec![h.core_bar.clone()], vec![h.virt_bar.clone()]),
        };
        Self {
            energy: 0.0,
            poles: Poles::new(),
            shared_couplings: vec![0.0; nbra],
            core_terms: vec![0.0; terms * counts.core],
            virt_terms: vec![0.0; terms * counts.virt],
            couplings: vec![vec![0.0; nbra]; k],
            core_bars,
            virt_bars,
        }
    }

    /// Srsi's sums on the card, `sums`, down once: the ket's then each
    /// bra's core and virtual bars' terms, then each bra's coupling.
    #[track_caller]
    pub(super) fn down<H, I>(
        &mut self,
        walk: &mut Walk<'_, '_, H, I>,
        sums: &impl DeviceSlice<f64>,
        nbra: usize,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let (nc, nv) = (walk.counts.core, walk.counts.virt);
        let terms = 1 + nbra;
        let (core_at, virt_at) = (terms * nc, terms * (nc + nv));
        let half = srsi::sums_len((nc, nv), nbra) / 2;
        walk.read(&part(sums, 0, half), |x| {
            self.core_terms.copy_from_slice(&x[..core_at]);
            self.virt_terms.copy_from_slice(&x[core_at..virt_at]);
            self.shared_couplings.copy_from_slice(&x[virt_at..half]);
        })?;
        Ok(())
    }

    /// Each seed's orbital energies' bars, the terms' sum at the ket's
    /// weight then each bra's of `weights`, and its couplings.
    pub(super) fn weigh(&mut self, counts: &Counts, ket: &Ket<'_, '_>, weights: &[Vec<f64>]) {
        let nc = counts.core;
        for (s, theirs) in weights.iter().enumerate() {
            let at = std::iter::once(ket.weights[s]).chain(theirs.iter().copied());
            for (j, c) in at.enumerate() {
                let (core, virt) = (
                    &self.core_terms[j * nc..][..nc],
                    &self.virt_terms[j * counts.virt..],
                );
                for (to, v) in self.core_bars[s].iter_mut().zip(core) {
                    *to += c * v;
                }
                for (to, v) in self.virt_bars[s].iter_mut().zip(&virt[..counts.virt]) {
                    *to += c * v;
                }
            }
            self.couplings[s].copy_from_slice(&self.shared_couplings);
        }
    }

    /// The walk's class energy at `solved`'s cut and each seed's
    /// couplings; with `report`, λ, the first seed's orbital energies'
    /// bars and a fixed walk's σ (`held_sigma`) into `seen`.
    pub(super) fn close<S>(
        mut self,
        solved: &Solved,
        held_sigma: Option<&Vec<f64>>,
        report: bool,
        seen: &mut Held<S>,
    ) -> (ClassEnergy, Vec<Vec<f64>>) {
        if report {
            seen.lambda.clone_from(&solved.lambda);
            seen.core_bar = self.core_bars.swap_remove(0);
            seen.virt_bar = self.virt_bars.swap_remove(0);
            if let Some(sigma) = held_sigma {
                seen.sigma.clone_from(sigma);
            }
        }
        let own = ClassEnergy {
            energy: self.energy,
            dropped: solved.dropped,
            cut: solved.cut,
            kept: solved.kept,
            u: Vec::new(),
            g: Vec::new(),
        };
        (own, self.couplings)
    }
}

/// A fixed walk's M and M_Δ, the held set `h`'s, onto the head of `mggs`
/// and of `mgg_deltas` through `host`, the walk's host end.
#[track_caller]
pub(super) fn held_sums<B, H>(
    gpu: &GpuResources,
    h: &Held<B>,
    host: &mut Option<H>,
    mggs: &mut impl DeviceSliceMut<f64>,
    mgg_deltas: &mut impl DeviceSliceMut<f64>,
    m: usize,
) -> Status
where
    B: HeldField,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    h.m.onto(gpu, host, &mut part_mut(mggs, 0, m * m))?;
    h.m_delta
        .onto(gpu, host, &mut part_mut(mgg_deltas, 0, m * m))?;
    Ok(())
}

/// An own walk's M and M_Δ of `m` kept modes into its report, `seen`.
#[track_caller]
pub(super) fn report_sums<H, I, R>(
    walk: &mut Walk<'_, '_, H, I>,
    rep: &R,
    mggs: &impl DeviceSlice<f64>,
    mgg_deltas: &impl DeviceSlice<f64>,
    m: usize,
    seen: &mut Held<R::Buf>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    R: Report,
{
    seen.m = walk.read(&part(mggs, 0, m * m), |x| rep.hold("M", x))??;
    seen.m_delta = walk.read(&part(mgg_deltas, 0, m * m), |x| rep.hold("M_Δ", x))??;
    Ok(())
}

/// The kept span's basis at the head of `region` where the cut drops a
/// mode (`spans`), S, K, V, S₁ and σ, once for every seed (the module's
/// "The kept span's rotation"): the basis, the region's rest and σ.
#[track_caller]
pub(super) fn kept_span<'r, 'm, H, I>(
    walk: &mut Walk<'_, '_, H, I>,
    class: Class,
    get: &impl Fn(Intermediate) -> Part<'m, f64>,
    spans: bool,
    region: &'r mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<(PartMut<'r, f64>, PartMut<'r, f64>, Vec<f64>)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let counts = walk.counts;
    let (mut basis, mut region) =
        split_at_mut(region, if spans { span_len(class, counts) } else { 0 });
    let sigma = match spans {
        true => span_basis(walk, class, get, &mut basis, &mut region, info)?,
        false => Vec::new(),
    };
    Ok((basis, region, sigma))
}

/// Srsi's λ and orbital energies up onto their tenants at the region's
/// tail, where its finish and terms read them on the card, and its
/// terms' running sums zeroed.
#[track_caller]
pub(super) fn srsi_tail<H, I>(
    walk: &mut Walk<'_, '_, H, I>,
    solved: &Solved,
    lambda_d: &mut impl DeviceSliceMut<f64>,
    ec_d: &mut impl DeviceSliceMut<f64>,
    ev_d: &mut impl DeviceSliceMut<f64>,
    sums: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let inputs = walk.inputs;
    walk.put(lambda_d, solved.lambda.iter().copied())?;
    walk.put(ec_d, inputs.e_core.iter().copied())?;
    walk.put(ev_d, inputs.e_virt.iter().copied())?;
    walk.gpu.stream().zero(sums)?;
    Ok(())
}
