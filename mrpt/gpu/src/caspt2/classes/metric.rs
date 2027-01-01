//! Builds a class's metric S alone and takes a bar on it back onto the
//! RDMs.
//!
//! S is [`class_block`](super::class_block)'s without A: the class's
//! intermediates and their regrouping over dm1 to dm3. The way back is
//! PC-NEVPT2's ([`metric_back`], [`builds_adjoint`]), the bar raw: S's
//! elements are taken as independent, and nothing is symmetrized.

use std::ops::DerefMut;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, split_at_mut,
};

use super::super::Inputs;
use super::block::{delta_up, make_list, matrix, regroup};
use super::layout::{build_len, made_len, metric, struck};
use crate::class::{Class, sizes};
use crate::class_solve::adjoint::{MetricBack, back_scratch, metric_back};
use crate::inputs::{EnergyBars, EnergyInputs};
use crate::integrals::Counts;
use crate::intermediates::adjoint::{builds_adjoint, rows_adjoint_scratch};

/// No function of `class` is struck at `inputs`.
///
/// # Errors
/// `Unsupported` for a core-excited reference's, which no reverse takes.
pub(in crate::caspt2) fn none_struck(class: Class, inputs: &Inputs<'_>) -> Status {
    if struck(class, inputs).is_some() {
        return Err(Error::unsupported(format!(
            "caspt2 {class:?} reverse: a core-excited reference's struck functions have none"
        )));
    }
    Ok(())
}

/// A class's metric at a state: what built it, held for its way back.
pub(in crate::caspt2) struct Metric<'a> {
    gpu: &'a GpuResources,
    class: Class,
    /// The state's RDMs and δ; every field no metric reads is empty.
    inputs: EnergyInputs<'a>,
    /// The metric's intermediates.
    made: Part<'a, f64>,
}

impl<'a> Metric<'a> {
    /// The doubles of the intermediates [`Metric::build`] holds, and the
    /// scratch it and [`Metric::onto_rdms`] take, the more of the two.
    ///
    /// # Errors
    /// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
    pub(in crate::caspt2) fn scratch(class: Class, c: &Counts) -> Result<(usize, usize)> {
        let (n, d) = (c.act, sizes(class, c).0);
        let made = made_len(class, n);
        let back = Self::back_scratch(class, n, d)?;
        Ok((made, (build_len(class, c)? - made).max(back)))
    }

    /// The scratch [`Metric::onto_rdms`] takes over `n` active orbitals and
    /// a basis of `d`: the intermediates' bars, a `d²` and the einsums'.
    ///
    /// # Errors
    /// [`Metric::scratch`]'s.
    pub(in crate::caspt2) fn back_scratch(class: Class, n: usize, d: usize) -> Result<usize> {
        let mut back = back_scratch(class, n)?;
        for &which in metric(class) {
            back = back.max(rows_adjoint_scratch(which, n)?);
        }
        Ok(made_len(class, n) + d * d + back)
    }

    /// The metric of `class` whose intermediates `made` hold, laid as
    /// [`metric`]'s, built over `inputs`' RDMs and δ.
    pub(in crate::caspt2) fn held(
        gpu: &'a GpuResources,
        class: Class,
        inputs: EnergyInputs<'a>,
        made: Part<'a, f64>,
    ) -> Self {
        Self {
            gpu,
            class,
            inputs,
            made,
        }
    }

    /// S of `class` for the state `inputs`, row-major `d × d`, into `s`: δ
    /// into `delta` through `host`, `n_act²` doubles each, then the
    /// intermediates into `made`, and their regrouping.
    ///
    /// # Errors
    /// `Unsupported` for inputs whose core-refilling functions are struck;
    /// a copy's, an intermediate's or an einsum's failure.
    #[track_caller]
    pub(in crate::caspt2) fn build<'h, H>(
        gpu: &'a GpuResources,
        class: Class,
        inputs: &Inputs<'a>,
        host: &mut Option<H>,
        [delta, made]: [&'a mut PartMut<'h, f64>; 2],
        s: &mut impl DeviceSliceMut<f64>,
        work: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Self>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let c = inputs.space.counts;
        let n = c.act;
        let of = Self::reads(gpu, class, inputs, host, delta)?;
        make_list(gpu, metric(class), n, &of, false, made, work)?;
        let made: &'a PartMut<'_, f64> = made;
        let made = part(made, 0, made_len(class, n));
        matrix(gpu, class, &c, &of, &made, s, work)?;
        Ok(Self::held(gpu, class, of, made))
    }

    /// [`Metric::build`] of a transition: `inputs`' RDMs those of a pair of
    /// orthogonal states, ⟨bra|E…|ket⟩, so S = ⟨Ω_p bra|Ω_q ket⟩, which is
    /// not symmetric, and no term of δ alone is in it.
    ///
    /// # Errors
    /// [`Metric::build`]'s.
    #[track_caller]
    pub(in crate::caspt2) fn build_transition<'h, H>(
        gpu: &'a GpuResources,
        class: Class,
        inputs: &Inputs<'a>,
        host: &mut Option<H>,
        [delta, made]: [&'a mut PartMut<'h, f64>; 2],
        s: &mut impl DeviceSliceMut<f64>,
        work: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Self>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let c = inputs.space.counts;
        let of = Self::reads(gpu, class, inputs, host, delta)?;
        make_list(gpu, metric(class), c.act, &of, true, made, work)?;
        let made: &'a PartMut<'_, f64> = made;
        let made = part(made, 0, made_len(class, c.act));
        matrix(gpu, class, &c, &of, &made, s, work)?;
        Ok(Self::held(gpu, class, of, made))
    }

    /// What a metric of `class` reads of `inputs`, δ into `delta` through
    /// `host`; every other field empty.
    #[track_caller]
    fn reads<'h, H>(
        gpu: &GpuResources,
        class: Class,
        inputs: &Inputs<'a>,
        host: &mut Option<H>,
        delta: &'a mut PartMut<'h, f64>,
    ) -> Result<EnergyInputs<'a>>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        none_struck(class, inputs)?;
        let n = inputs.space.counts.act;
        delta_up(gpu, n, host, delta)?;
        let delta: &'a PartMut<'_, f64> = delta;
        let none = part(delta, 0, 0);
        Ok(EnergyInputs {
            h1e: none,
            h2e: none,
            h1e_v_sr: none,
            h1e_v_si: none,
            h1e_v_sir: none,
            dm1: inputs.dm1,
            dm2: inputs.dm2,
            dm3: inputs.dm3,
            f3ca: none,
            f3ac: none,
            delta: part(delta, 0, n * n),
            e_core: &[],
            e_virt: &[],
        })
    }

    /// What it was built over: the RDMs and δ.
    pub(in crate::caspt2) fn inputs(&self) -> &EnergyInputs<'a> {
        &self.inputs
    }

    /// S again and S₁ of one of Sr, Si and Sir, row-major `d × d` and
    /// `d × n1`, into `to`'s two; `work` as [`Metric::build`]'s.
    #[track_caller]
    pub(in crate::caspt2) fn one_body(
        &self,
        c: &Counts,
        to: [&mut PartMut<'_, f64>; 2],
        work: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        regroup(self.gpu, self.class, c, &self.inputs, &self.made, to, work)
    }

    /// `s_bar`, on S as [`Metric::build`] lays it, and `s1_bar`, on S₁, the
    /// one-body right-hand side's metric (row-major `d × n1`; none is
    /// zero), added onto the bars `onto` of dm1, dm2 and dm3, each its
    /// RDM's length or, where no matrix with a bar reads it, empty.
    ///
    /// # Errors
    /// An einsum's, a permute's or a zero's failure.
    #[track_caller]
    pub(in crate::caspt2) fn onto_rdms(
        &self,
        s_bar: Part<'_, f64>,
        s1_bar: Option<Part<'_, f64>>,
        onto: [PartMut<'_, f64>; 3],
        work: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (gpu, class) = (self.gpu, self.class);
        let n = self.inputs.delta.len().isqrt();
        let built = metric(class);
        let lens: Vec<usize> = built.iter().map(|b| b.len(n)).collect();
        let (mut none, mut rest) = split_at_mut(work, 0);
        let (mut made_bar, mut rest) = split_at_mut(&mut rest, self.made.len());
        let (mut z, mut work) = split_at_mut(&mut rest, s_bar.len());
        gpu.stream().zero(&mut made_bar)?;
        let [dm1, dm2, dm3] = onto;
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
            inputs: &self.inputs,
            sym: s_bar,
            s1_bar: s1_bar.unwrap_or(part(&s_bar, 0, 0)),
            built,
            made: self.made,
            lens: &lens,
        };
        metric_back(&back, &mut made_bar, &mut bars, &mut z, &mut work)?;
        builds_adjoint(
            gpu,
            n,
            &self.inputs,
            built,
            self.made,
            &lens,
            &mut made_bar,
            &mut bars,
            &mut work,
        )
    }
}
