//! Applies the coupled operator `D + Σ + C` to the amplitudes and runs
//! PCG's recurrence over it.

use std::ops::DerefMut;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, LEFT, OP_N, OP_T, Part, PartMut,
    blas_extent, part, part_mut,
};

use super::super::sigma_ta::{Toward, sigma_ta};
use super::super::{Inputs, Shift, sigma_ia, sigma_it};
use super::{CLASSES, IA, Options, Slot, Solution, System, TA, down, up};
use crate::caspt2::classes::pairs_up;
use crate::class::Class;

/// What the product and the recurrence read, fixed for the solve.
pub(super) struct Operator<'a, 'i> {
    pub(super) gpu: &'a GpuResources,
    pub(super) inputs: &'a Inputs<'i>,
    pub(super) slots: &'a [Slot],
    /// Each class's U, `d × m`.
    pub(super) u: [Part<'a, f64>; 8],
    /// Each lower class's S.
    pub(super) s: [Part<'a, f64>; 8],
    /// Each f_it pair's factors.
    pub(super) factors: [Part<'a, f64>; 5],
    /// D + Σ on the device and on the host.
    pub(super) shifted: Part<'a, f64>,
    pub(super) shifted_host: &'a [f64],
    /// The preconditioner, 1 / (D + Σ).
    pub(super) inverse: Part<'a, f64>,
    /// The 1.0 the recurrence's updates read.
    pub(super) one: Part<'a, f64>,
    /// Whether any coupling acts: an active orbital.
    pub(super) coupled: bool,
}

/// What a product works in: the paired classes' per-tuple coordinates and
/// σ, and the couplings' scratch.
pub(super) struct Scratch<'a> {
    pub(super) tin: PartMut<'a, f64>,
    pub(super) tout: PartMut<'a, f64>,
    pub(super) work: PartMut<'a, f64>,
}

/// PCG's vectors over the amplitudes, x, r, z, p and A p, and its three
/// scalars.
pub(super) struct Iterates<'a> {
    pub(super) x: PartMut<'a, f64>,
    pub(super) r: PartMut<'a, f64>,
    pub(super) z: PartMut<'a, f64>,
    pub(super) p: PartMut<'a, f64>,
    pub(super) q: PartMut<'a, f64>,
    pub(super) scalars: PartMut<'a, f64>,
}

/// The index of `class` in [`CLASSES`].
pub(super) fn at(class: Class) -> usize {
    CLASSES.iter().position(|&c| c == class).unwrap_or(0)
}

/// The class `k`'s per-tuple amplitudes: `p`'s own, or the paired
/// region's.
fn input<'a>(
    slot: &Slot,
    p: &'a impl DeviceSlice<f64>,
    tin: &'a impl DeviceSlice<f64>,
) -> Part<'a, f64> {
    if pairs_up(slot.solved.class) {
        part(tin, slot.tin, slot.tuple_len())
    } else {
        part(p, slot.solved.at, slot.solved.len)
    }
}

/// The class `k`'s per-tuple σ: `q`'s own, or the paired region's.
fn output<'a>(
    slot: &Slot,
    q: &'a mut impl DeviceSliceMut<f64>,
    tout: &'a mut impl DeviceSliceMut<f64>,
) -> PartMut<'a, f64> {
    if pairs_up(slot.solved.class) {
        part_mut(tout, slot.tin, slot.tuple_len())
    } else {
        part_mut(q, slot.solved.at, slot.solved.len)
    }
}

impl Operator<'_, '_> {
    /// The slot of `class`.
    fn slot(&self, class: Class) -> &Slot {
        &self.slots[at(class)]
    }

    /// The U of `class`.
    fn basis(&self, class: Class) -> &Part<'_, f64> {
        &self.u[at(class)]
    }

    /// `q = (D + Σ + C) p` (the module's equation), `scratch` the paired
    /// classes' per-tuple coordinates and σ and the couplings' work.
    pub(super) fn apply<H>(
        &self,
        p: &impl DeviceSlice<f64>,
        q: &mut impl DeviceSliceMut<f64>,
        scratch: &mut Scratch<'_>,
        host: &mut Option<H>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let gpu = self.gpu;
        let m = p.len();
        let mi = blas_extent("caspt2 solve: the amplitudes", m)?;
        gpu.dgmm(LEFT, mi, 1, p, mi, &self.shifted, q, mi)?;
        if !self.coupled {
            return Ok(());
        }
        let pm_host = self.spread(p, scratch, host)?;
        self.it_couplings(p, q, scratch)?;
        self.ta_couplings(p, q, scratch)?;
        self.ia_couplings(p, q, scratch)?;
        self.gather(&pm_host, q, scratch, host)
    }

    /// The paired classes' ± coordinates of `p` to their per-tuple ones,
    /// T z, their σ zeroed; it returns each class's z, empty for the rest.
    #[expect(
        clippy::disallowed_methods,
        reason = "the T wrap's host coordinates, as Paired's"
    )]
    fn spread<H>(
        &self,
        p: &impl DeviceSlice<f64>,
        scratch: &mut Scratch<'_>,
        host: &mut Option<H>,
    ) -> Result<Vec<Vec<f64>>>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let gpu = self.gpu;
        let (tin, tout) = (&mut scratch.tin, &mut scratch.tout);
        let mut pm_host: Vec<Vec<f64>> = Vec::with_capacity(self.slots.len());
        for slot in self.slots {
            let Some(pm) = &slot.solved.paired else {
                pm_host.push(Vec::new());
                continue;
            };
            let z = down(gpu, host, &part(p, slot.solved.at, slot.solved.len))?;
            let plus = pm.pairs(0) * pm.lambda[0].len();
            let y = pm.to_tuples([&z[..plus], &z[plus..]]);
            up(gpu, host, &mut part_mut(tin, slot.tin, y.len()), &y)?;
            gpu.stream()
                .zero(&mut part_mut(tout, slot.tin, slot.tuple_len()))?;
            pm_host.push(z);
        }
        Ok(pm_host)
    }

    /// The f_it couplings' σ of `p` into `q`, each pair both ways.
    fn it_couplings(
        &self,
        p: &impl DeviceSlice<f64>,
        q: &mut impl DeviceSliceMut<f64>,
        scratch: &mut Scratch<'_>,
    ) -> Status {
        let (gpu, inputs) = (self.gpu, self.inputs);
        let (tin, tout, work) = (&scratch.tin, &mut scratch.tout, &mut scratch.work);
        for (k, &(pc, qc)) in sigma_it::PAIRS.iter().enumerate() {
            let (sp, sq) = (self.slot(pc), self.slot(qc));
            if sp.kept() * sq.kept() == 0 {
                continue;
            }
            let h = &self.factors[k];
            sigma_it::sigma(
                gpu,
                (pc, qc),
                inputs,
                h,
                (sp.kept(), sq.kept()),
                &input(sq, p, tin),
                &mut output(sp, q, tout),
                work,
            )?;
            sigma_it::sigma(
                gpu,
                (qc, pc),
                inputs,
                h,
                (sq.kept(), sp.kept()),
                &input(sp, p, tin),
                &mut output(sq, q, tout),
                work,
            )?;
        }
        Ok(())
    }

    /// The f_ta couplings' σ of `p` into `q`, each pair toward its lower
    /// class and toward its upper.
    fn ta_couplings(
        &self,
        p: &impl DeviceSlice<f64>,
        q: &mut impl DeviceSliceMut<f64>,
        scratch: &mut Scratch<'_>,
    ) -> Status {
        let (gpu, inputs) = (self.gpu, self.inputs);
        let (tin, tout, work) = (&scratch.tin, &mut scratch.tout, &mut scratch.work);
        for pair in TA {
            let (lo, hi) = pair.classes();
            let (sl, sh) = (self.slot(lo), self.slot(hi));
            if sl.kept() * sh.kept() == 0 {
                continue;
            }
            let metric = &self.s[at(lo)];
            let bases = ((self.basis(lo), sl.kept()), (self.basis(hi), sh.kept()));
            sigma_ta(
                gpu,
                inputs,
                pair,
                Toward::Lower,
                metric,
                bases.0,
                bases.1,
                &input(sh, p, tin),
                &mut output(sl, q, tout),
                work,
            )?;
            sigma_ta(
                gpu,
                inputs,
                pair,
                Toward::Upper,
                metric,
                bases.0,
                bases.1,
                &input(sl, p, tin),
                &mut output(sh, q, tout),
                work,
            )?;
        }
        Ok(())
    }

    /// The f_ia couplings' σ of `p` into `q`, each pair both ways.
    fn ia_couplings(
        &self,
        p: &impl DeviceSlice<f64>,
        q: &mut impl DeviceSliceMut<f64>,
        scratch: &mut Scratch<'_>,
    ) -> Status {
        let (gpu, inputs) = (self.gpu, self.inputs);
        let (tin, tout, work) = (&scratch.tin, &mut scratch.tout, &mut scratch.work);
        for (small, big) in IA {
            let (ss, sb) = (self.slot(small), self.slot(big));
            if ss.kept() * sb.kept() == 0 {
                continue;
            }
            for (from, to) in [(small, big), (big, small)] {
                let (sf, st) = (self.slot(from), self.slot(to));
                sigma_ia::sigma(
                    gpu,
                    inputs,
                    (from, self.basis(from), &input(sf, p, tin)),
                    (to, self.basis(to), &mut output(st, q, tout)),
                    work,
                )?;
            }
        }
        Ok(())
    }

    /// Each paired class's σ back into `q`, Tᵀ σ, beside its diagonal over
    /// its z of `pm_host`.
    fn gather<H>(
        &self,
        pm_host: &[Vec<f64>],
        q: &mut impl DeviceSliceMut<f64>,
        scratch: &mut Scratch<'_>,
        host: &mut Option<H>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let gpu = self.gpu;
        let tout = &scratch.tout;
        for (slot, z) in self.slots.iter().zip(pm_host) {
            let Some(pm) = &slot.solved.paired else {
                continue;
            };
            let sigma = down(gpu, host, &part(tout, slot.tin, slot.tuple_len()))?;
            let [plus, minus] = pm.to_pm(&sigma);
            let at = slot.solved.at;
            let d = &self.shifted_host[at..at + slot.solved.len];
            let out: Vec<f64> = plus
                .iter()
                .chain(&minus)
                .zip(d.iter().zip(z))
                .map(|(s, (d, z))| d * z + s)
                .collect();
            up(gpu, host, &mut part_mut(q, at, out.len()), &out)?;
        }
        Ok(())
    }

    /// PCG's recurrence over `it` to `options`' tolerance, r = −V and x = 0
    /// as it starts; it returns the sweeps run.
    pub(super) fn recurrence<H>(
        &self,
        it: &mut Iterates<'_>,
        scratch: &mut Scratch<'_>,
        options: &Options,
        host: &mut Option<H>,
    ) -> Result<usize>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let gpu = self.gpu;
        let (one, minv) = (&self.one, &self.inverse);
        let mi = blas_extent("caspt2 solve: the amplitudes", it.x.len())?;
        // Each scalar `a·b` into its slot, read after the turn's last enqueue.
        let dot = |a: &PartMut<'_, f64>, b: &PartMut<'_, f64>, to: &mut PartMut<'_, f64>| {
            gpu.gemm(OP_T, OP_N, 1, 1, mi, 1.0, a, mi, b, mi, 0.0, to, 1)
        };
        let read = |host: &mut Option<H>, scalars: &PartMut<'_, f64>| -> Result<[f64; 3]> {
            let v = down(gpu, host, &part(scalars, 0, 3))?;
            Ok([v[0], v[1], v[2]])
        };
        gpu.dgmm(LEFT, mi, 1, &it.r, mi, minv, &mut it.z, mi)?;
        gpu.stream().copy_device(&mut it.p, &it.z)?;
        dot(&it.r, &it.r, &mut part_mut(&mut it.scalars, 1, 1))?;
        dot(&it.r, &it.z, &mut part_mut(&mut it.scalars, 2, 1))?;
        let [_, mut rr, mut rz] = read(host, &it.scalars)?;
        let mut iterations = 0;
        while rr.sqrt() > options.tolerance {
            if iterations == options.max_iterations {
                return Err(Error::numerical(format!(
                    "caspt2 solve: the residual is {:.3e} after {iterations} sweeps, above the \
                     {:.1e} it stops at",
                    rr.sqrt(),
                    options.tolerance
                )));
            }
            iterations += 1;
            self.apply(&it.p, &mut it.q, scratch, host)?;
            dot(&it.p, &it.q, &mut part_mut(&mut it.scalars, 0, 1))?;
            let [pq, _, _] = read(host, &it.scalars)?;
            if pq == 0.0 || !pq.is_finite() {
                return Err(Error::numerical(format!(
                    "caspt2 solve: a direction's p·Ap is {pq:e} at sweep {iterations}"
                )));
            }
            let alpha = rz / pq;
            gpu.gemm(
                OP_N, OP_N, mi, 1, 1, alpha, &it.p, mi, one, 1, 1.0, &mut it.x, mi,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, 1, 1, -alpha, &it.q, mi, one, 1, 1.0, &mut it.r, mi,
            )?;
            gpu.dgmm(LEFT, mi, 1, &it.r, mi, minv, &mut it.z, mi)?;
            dot(&it.r, &it.r, &mut part_mut(&mut it.scalars, 1, 1))?;
            dot(&it.r, &it.z, &mut part_mut(&mut it.scalars, 2, 1))?;
            let [_, next_rr, next_rz] = read(host, &it.scalars)?;
            rr = next_rr;
            if rr.sqrt() <= options.tolerance {
                break;
            }
            let beta = next_rz / rz;
            rz = next_rz;
            gpu.gemm(
                OP_N, OP_N, mi, 1, 1, 1.0, &it.z, mi, one, 1, beta, &mut it.p, mi,
            )?;
        }
        Ok(iterations)
    }

    /// One product more, at `it`'s x: the Hylleraas value, each class's
    /// share of it and the true residual into `solution`.
    pub(super) fn hylleraas<H>(
        &self,
        system: &System,
        shift: Shift,
        it: &mut Iterates<'_>,
        scratch: &mut Scratch<'_>,
        host: &mut Option<H>,
        solution: &mut Solution,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let (gpu, rhs) = (self.gpu, &system.rhs);
        self.apply(&it.x, &mut it.q, scratch, host)?;
        let xs = down(gpu, host, &it.x)?;
        let ax = down(gpu, host, &it.q)?;
        let residual = ax
            .iter()
            .zip(rhs)
            .map(|(a, v)| (a + v) * (a + v))
            .sum::<f64>()
            .sqrt();
        for (slot, solved) in self.slots.iter().zip(&mut solution.classes) {
            let range = slot.solved.at..slot.solved.at + slot.solved.len;
            solved.contribution = range.map(|k| 2.0 * xs[k] * rhs[k] + xs[k] * ax[k]).sum();
        }
        solution.e_shift = solution.classes.iter().map(|s| s.contribution).sum();
        let correction: f64 = xs
            .iter()
            .zip(&system.dens)
            .map(|(x, d)| shift.sigma(*d) * x * x)
            .sum();
        solution.e2 = solution.e_shift - correction;
        solution.norm = xs.iter().map(|x| x * x).sum();
        solution.residual = residual;
        solution.amplitudes = xs;
        Ok(())
    }
}
