//! Ā and S̄ backwards onto the RDMs, the connected ones, f_tu and E0^act.
//!
//! A's three terms go back in turn. The label dressing `A[P, a, c] += s
//! Σ_w S[P, w, c] f[w, a]` over each active label of S's columns gives
//! `f̄[w, a] += s Σ_Pc S[P, w, c] Ā[P, a, c]` and `S̄[P, w, c] += s Σ_a
//! Ā[P, a, c] f[w, a]`: f̄ is raw, the derivative along a symmetric f its
//! symmetric part. The rest of A is S's expression over
//! `d1′ = dm2f − E0^act dm1` and `d2′ = dm3f − E0^act dm2`, so Ā goes back
//! through S's own regrouping and intermediates onto d̄1′ and d̄2′, and
//!
//! ```text
//! dm2f‾ = d̄1′,  dm1‾ −= E0^act d̄1′        dm3f‾ = d̄2′,  dm2‾ −= E0^act d̄2′
//! E0^act‾ = −⟨d̄1′, dm1⟩ − ⟨d̄2′, dm2⟩
//! ```
//!
//! S's reverse is PC-NEVPT2's ([`metric_back`], [`builds_adjoint`]), run
//! once for S̄ onto dm1 to dm3 and once for Ā.

use std::ops::DerefMut;

use fb_core::error_handling::Status;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, PartMut,
    blas_extent, part, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::super::classes::metric;
use super::{Bars, DRESSING, d2_len, label_dims};
use crate::class::Class;
use crate::intermediates::einsum;
use crate::nevpt2::pc::Walk;
use crate::nevpt2::pc_adjoint::{MetricBack, metric_back};
use crate::nevpt2::sc::EnergyInputs;
use crate::nevpt2::sc_adjoint::{EnergyBars, builds_adjoint, whole_mut};

/// S's expression backwards, from S̄ onto the RDMs and from Ā onto the
/// connected ones.
pub(super) struct Back<'a, 'i> {
    pub(super) gpu: &'a GpuResources,
    pub(super) class: Class,
    pub(super) inputs: &'a EnergyInputs<'i>,
    /// The metric's intermediates.
    pub(super) made: Part<'a, f64>,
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

    /// `bar`, on a matrix built as S is, row-major `d × d`, back through
    /// the metric's regrouping and intermediates onto `onto`'s dm1, dm2 and
    /// dm3; `scratch` the intermediates' bars, a `d²` and the einsums'.
    #[track_caller]
    fn through(
        &self,
        bar: Part<'_, f64>,
        onto: [PartMut<'_, f64>; 3],
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (gpu, class) = (self.gpu, self.class);
        let n = self.inputs.delta.len().isqrt();
        let built = metric(class);
        let lens: Vec<usize> = built.iter().map(|b| b.len(n)).collect();
        let (mut none, mut rest) = split_at_mut(scratch, 0);
        let (mut made_bar, mut rest) = split_at_mut(&mut rest, self.made.len());
        let (mut z, mut work) = split_at_mut(&mut rest, bar.len());
        gpu.stream().zero(&mut made_bar)?;
        let [dm1, dm2, dm3] = onto;
        let s1_bar = part(&bar, 0, 0);
        // The metric reads no field but the RDMs.
        let (h1e, mut rest) = split_at_mut(&mut none, 0);
        let (h2e, mut rest) = split_at_mut(&mut rest, 0);
        let (h1e_v_sr, mut rest) = split_at_mut(&mut rest, 0);
        let (h1e_v_si, mut rest) = split_at_mut(&mut rest, 0);
        let (h1e_v_sir, mut rest) = split_at_mut(&mut rest, 0);
        let (f3ca, f3ac) = split_at_mut(&mut rest, 0);
        let mut bars = EnergyBars {
            h1e,
            h2e,
            h1e_v_sr,
            h1e_v_si,
            h1e_v_sir,
            dm1,
            dm2,
            dm3,
            f3ca,
            f3ac,
            e_core: &mut [],
            e_virt: &mut [],
        };
        let back = MetricBack {
            gpu,
            class,
            n,
            inputs: self.inputs,
            sym: bar,
            s1_bar,
            built,
            made: self.made,
            lens: &lens,
        };
        metric_back(&back, &mut made_bar, &mut bars, &mut z, &mut work)?;
        builds_adjoint(
            gpu,
            n,
            self.inputs,
            built,
            self.made,
            &lens,
            &mut made_bar,
            &mut bars,
            &mut work,
        )
    }

    /// S̄ onto dm1's, dm2's and dm3's bars.
    #[track_caller]
    pub(super) fn metric(
        &self,
        s_bar: Part<'_, f64>,
        bars: &mut Bars<'_>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let onto = [&mut bars.dm1, &mut bars.dm2, &mut bars.dm3].map(whole_mut);
        self.through(s_bar, onto, scratch)
    }

    /// Ā onto d̄1′ and d̄2′, and those onto dm2f's, dm3f's, dm1's, dm2's
    /// and E0^act's bars (the module's "The bars").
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
        let d2_len = d2_len(self.class, n);
        let (mut e0_bar, mut rest) = split_at_mut(scratch, 1);
        let (mut d1, mut rest) = split_at_mut(&mut rest, n * n);
        let (mut d2, mut rest) = split_at_mut(&mut rest, d2_len);
        for to in [&mut e0_bar, &mut d1, &mut d2] {
            gpu.stream().zero(to)?;
        }
        let (mut no_dm3, mut work) = split_at_mut(&mut rest, 0);
        let onto = [&mut d1, &mut d2, &mut no_dm3].map(whole_mut);
        self.through(a_bar, onto, &mut work)?;
        let of = [
            (&d1, self.inputs.dm1, &mut bars.dm2f, &mut bars.dm1),
            (&d2, self.inputs.dm2, &mut bars.dm3f, &mut bars.dm2),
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
