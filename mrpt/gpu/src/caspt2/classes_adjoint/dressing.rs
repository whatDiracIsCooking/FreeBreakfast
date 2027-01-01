//! Ā and S̄ backwards onto the RDMs, the connected ones, f_tu and E0^act.
//!
//! A's three terms go back in turn. The label dressing `A[P, a, c] += s
//! Σ_w S[P, w, c] f[w, a]` over each active label of S's columns gives
//! `f̄[w, a] += s Σ_Pc S[P, w, c] Ā[P, a, c]` and `S̄[P, w, c] += s Σ_a
//! Ā[P, a, c] f[w, a]`: f̄ is raw, the derivative along a symmetric f its
//! symmetric part. The rest of A is S's expression over
//! `d1′ = dm2f − E0^act dm1`, `d2′ = dm3f − E0^act dm2` and
//! `d3′ = dm4f − E0^act dm3`, so Ā goes back through S's own regrouping and
//! intermediates onto d̄1′, d̄2′ and d̄3′, and
//!
//! ```text
//! dm2f‾ = d̄1′,  dm1‾ −= E0^act d̄1′        dm3f‾ = d̄2′,  dm2‾ −= E0^act d̄2′
//! dm4f‾ = d̄3′,  dm3‾ −= E0^act d̄3′
//! E0^act‾ = −⟨d̄1′, dm1⟩ − ⟨d̄2′, dm2⟩ − ⟨d̄3′, dm3⟩
//! ```
//!
//! S's reverse is [`Metric::onto_rdms`], run once for S̄ (and S̄₁) onto dm1
//! to dm3 and once for Ā.

use std::ops::DerefMut;

use fb_core::error_handling::Status;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, PartMut,
    blas_extent, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::super::classes::Metric;
use super::{Bars, DRESSING, connected_lens, label_dims};
use crate::class::Class;
use crate::class_solve::Walk;
use crate::inputs::EnergyInputs;
use crate::intermediates::adjoint::whole_mut;
use crate::intermediates::einsum;

/// S's expression backwards, from S̄ onto the RDMs and from Ā onto the
/// connected ones.
pub(super) struct Back<'a, 'i> {
    pub(super) gpu: &'a GpuResources,
    pub(super) class: Class,
    pub(super) inputs: &'a EnergyInputs<'i>,
    /// The class's S as it was built.
    pub(super) metric: Metric<'a>,
    pub(super) e0_act: f64,
}

impl Back<'_, '_> {
    /// The label dressing backwards (the module's "The bars") from S, Ā
    /// and f_tu, onto `s_bar` and f's bar.
    #[track_caller]
    pub(super) fn dressing(
        &self,
        [s, a_bar, f_act]: [Part<'_, f64>; 3],
        s_bar: &mut PartMut<'_, f64>,
        bars: &mut Bars<'_>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let gpu = self.gpu;
        let n = self.inputs.delta.len().isqrt();
        let two = [n, n];
        for (sign, cube) in label_dims(self.class, n, s.len().isqrt()) {
            let ops = [(s, &cube[..]), (a_bar, &cube[..])];
            let to = (&mut bars.f_act, &two[..]);
            einsum(gpu, DRESSING[0], &ops, None, sign, to, scratch)?;
            let ops = [(a_bar, &cube[..]), (f_act, &two[..])];
            let to = (&mut *s_bar, &cube[..]);
            einsum(gpu, DRESSING[1], &ops, None, sign, to, scratch)?;
        }
        Ok(())
    }

    /// S̄ and S̄₁ onto dm1's, dm2's and dm3's bars.
    #[track_caller]
    pub(super) fn metric(
        &self,
        s_bar: Part<'_, f64>,
        s1_bar: Option<Part<'_, f64>>,
        bars: &mut Bars<'_>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let onto = [&mut bars.dm1, &mut bars.dm2, &mut bars.dm3].map(whole_mut);
        self.metric.onto_rdms(s_bar, s1_bar, onto, scratch)
    }

    /// Ā onto d̄1′, d̄2′ and d̄3′, and those onto the connected RDMs', the
    /// RDMs' and E0^act's bars (the module's "The bars").
    #[track_caller]
    pub(super) fn connected<H, I>(
        &self,
        walk: &mut Walk<'_, '_, H, I>,
        a_bar: Part<'_, f64>,
        bars: &mut Bars<'_>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let gpu = self.gpu;
        let n = self.inputs.delta.len().isqrt();
        let [d1_len, d2_len, d3_len] = connected_lens(self.class, n);
        let (mut e0_bar, mut rest) = split_at_mut(scratch, 1);
        let (mut d1, mut rest) = split_at_mut(&mut rest, d1_len);
        let (mut d2, mut rest) = split_at_mut(&mut rest, d2_len);
        let (mut d3, mut work) = split_at_mut(&mut rest, d3_len);
        for to in [&mut e0_bar, &mut d1, &mut d2, &mut d3] {
            gpu.stream().zero(to)?;
        }
        let onto = [&mut d1, &mut d2, &mut d3].map(whole_mut);
        self.metric.onto_rdms(a_bar, None, onto, &mut work)?;
        let of = [
            (&d1, self.inputs.dm1, &mut bars.dm2f, &mut bars.dm1),
            (&d2, self.inputs.dm2, &mut bars.dm3f, &mut bars.dm2),
            (&d3, self.inputs.dm3, &mut bars.dm4f, &mut bars.dm3),
        ];
        for (bar, dm, onto_f, onto) in of {
            if bar.is_empty() {
                continue;
            }
            let run = Block::whole(&[bar.len()]);
            permute(gpu, 1.0, (bar, &run), 1.0, (onto_f, &run))?;
            permute(gpu, -self.e0_act, (bar, &run), 1.0, (onto, &run))?;
            let li = blas_extent("caspt2 reverse: a power of n_act", bar.len())?;
            gpu.gemm(
                OP_T,
                OP_N,
                1,
                1,
                li,
                -1.0,
                bar,
                li,
                &dm,
                li,
                1.0,
                &mut e0_bar,
                1,
            )?;
        }
        *bars.e0_act += walk.read(&e0_bar, |x| x[0])?;
        Ok(())
    }
}
