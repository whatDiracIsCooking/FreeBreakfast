//! Walks the classes of a state: their bases, and the coupled system's
//! diagonal and right-hand side.

use std::ops::DerefMut;

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{DeviceSliceMut, HostSliceMut, part, part_mut, split_at_mut};
use fb_core_gpu::turn_read;
use fb_recipes::{Parity, symmetrize};

use super::super::classes::{
    Held, Level, OrbitalEnergies, class_block, paired_shifted, pairs_up, run, tuple_delta,
};
use super::{CLASSES, Laid, Regions, Solved, Span, down, up};
use crate::class::{Batch, Class, sizes};
use crate::class_solve::ClassEnergy;
use crate::nevpt2::pc_lift::NULL_MODES;

/// Every class's bases and the system's host side: each coordinate's
/// unshifted denominator and its right-hand side V.
pub(super) struct System {
    pub(super) classes: Vec<Solved>,
    /// [`Solution::metrics`](super::Solution::metrics).
    pub(super) metrics: Vec<Vec<f64>>,
    pub(super) dens: Vec<f64>,
    pub(super) rhs: Vec<f64>,
}

/// One class's part of [`System`].
struct Walked {
    solved: Solved,
    metric: Vec<f64>,
    dens: Vec<f64>,
    rhs: Vec<f64>,
}

/// What the classes' walks read: the state and its level.
pub(super) struct Stages<'a, 'i> {
    pub(super) laid: &'a Laid<'a, 'i>,
    pub(super) at: Level,
    /// The correlated core's and the virtuals' orbital energies.
    pub(super) energies: OrbitalEnergies<'a>,
}

impl Stages<'_, '_> {
    /// Every class's walk at the shift, in [`CLASSES`]' order, the
    /// system's denominators and right-hand side laid class by class.
    #[expect(
        clippy::disallowed_methods,
        reason = "the classes' bases and the system's host side, sized once"
    )]
    #[track_caller]
    pub(super) fn walks<H, I>(
        &self,
        regions: &mut Regions<'_>,
        host: &mut Option<H>,
        host_info: &mut Option<I>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Result<System>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let m = self.laid.lens.m;
        let mut all = System {
            classes: Vec::with_capacity(CLASSES.len()),
            metrics: Vec::with_capacity(CLASSES.len()),
            dens: Vec::with_capacity(m),
            rhs: Vec::with_capacity(m),
        };
        for k in 0..CLASSES.len() {
            let of = self.class_walk(k, all.dens.len(), regions, host, host_info, info)?;
            all.classes.push(of.solved);
            all.metrics.push(of.metric);
            all.dens.extend(of.dens);
            all.rhs.extend(of.rhs);
        }
        Ok(all)
    }

    /// The walk of [`CLASSES`]' class `k` at the shift, its coordinates
    /// from `first` of the amplitudes: its U up, and its S built where σ
    /// reads it.
    #[expect(
        clippy::disallowed_macros,
        reason = "the class's basis, returned whole as ClassEnergy's is; sized once"
    )]
    #[track_caller]
    fn class_walk<H, I>(
        &self,
        k: usize,
        first: usize,
        regions: &mut Regions<'_>,
        host: &mut Option<H>,
        host_info: &mut Option<I>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Result<Walked>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let Laid {
            gpu,
            inputs,
            lens,
            places,
            ..
        } = *self.laid;
        let energies = self.energies;
        let (class, shift) = (CLASSES[k], self.at.shift);
        let work = &mut regions.scratch.work;
        let batch = Batch::Budget;
        let held = Held {
            host: &mut *host,
            host_info,
            scratch: &mut *work,
            info,
        };
        let (energy, corrected, pm, d) = if pairs_up(class) {
            let (energy, corrected, pm) = paired_shifted(gpu, class, inputs, batch, self.at, held)?;
            let [dp, dm] = pm.denominators(energies);
            let d: Vec<f64> = dp.into_iter().chain(dm).collect();
            (energy, corrected, Some(pm), d)
        } else {
            let (energy, corrected, lambda) = run(gpu, class, inputs, batch, self.at, held)?;
            let m = lambda.len();
            let d: Vec<f64> = (0..energy.g.len())
                .map(|x| lambda[x % m] + tuple_delta(class, energies, x / m))
                .collect();
            (energy, corrected, None, d)
        };
        // V = g D: the classes' g over the unshifted denominators, the
        // per-tuple ones over the shifted.
        let g: Vec<f64> = match &pm {
            Some(pm) => pm.g[0].iter().chain(&pm.g[1]).copied().collect(),
            None => energy.g.clone(),
        };
        let v: Vec<f64> = if pm.is_some() {
            g.iter().zip(&d).map(|(g, d)| g * d).collect()
        } else {
            g.iter()
                .zip(&d)
                .map(|(g, d)| g * (d + shift.sigma(*d)))
                .collect()
        };
        let u = if class == Class::Sijrs {
            vec![1.0]
        } else {
            energy.u.clone()
        };
        let mut to = part_mut(&mut regions.u, places.u[k], u.len());
        up(gpu, host, &mut to, &u)?;
        let mut metric = Vec::new();
        if lens.s[k] > 0 && !d.is_empty() {
            let dd = lens.s[k];
            let (mut a, mut rest) = split_at_mut(work, dd);
            let mut s = part_mut(&mut regions.s, places.s[k], dd);
            class_block(gpu, class, inputs, host, &mut s, &mut a, &mut rest)?;
            metric = down(gpu, host, &s)?;
        }
        let span = if self.at.ipea == 0.0 {
            self.span(class, &energy, regions, host, host_info, info)?
        } else {
            None
        };
        Ok(Walked {
            solved: Solved {
                class,
                at: first,
                len: d.len(),
                u,
                paired: pm,
                span,
                uncoupled: energy.energy,
                corrected,
                contribution: 0.0,
            },
            metric,
            dens: d,
            rhs: v,
        })
    }

    /// [`Solved::span`] of `class`, whose walk ended at `energy`: S built
    /// and diagonalized again, none where every dropped mode is null.
    #[track_caller]
    fn span<H, I>(
        &self,
        class: Class,
        energy: &ClassEnergy,
        regions: &mut Regions<'_>,
        host: &mut Option<H>,
        host_info: &mut Option<I>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Result<Option<Span>>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let Laid { gpu, inputs, .. } = *self.laid;
        let counts = &inputs.space.counts;
        let d = sizes(class, counts).0;
        let null = NULL_MODES * f64::EPSILON * (d as f64).sqrt();
        if energy.dropped == 0 || energy.cut <= null || energy.u.is_empty() {
            return Ok(None);
        }
        let dd = d * d;
        let (mut s, mut rest) = split_at_mut(&mut regions.scratch.work, dd);
        let (mut v, mut rest) = split_at_mut(&mut rest, dd);
        class_block(gpu, class, inputs, host, &mut s, &mut v, &mut rest)?;
        symmetrize(gpu, d, (0.5, Parity::Symmetric), &s, &mut v)?;
        let (mut sigma, mut work) = split_at_mut(&mut rest, d);
        gpu.syevd(d, &mut v, &mut sigma, &mut work, info)?;
        let flag = fb_mcscf::home(host_info, "caspt2 solve's flag");
        let flag = turn_read!(gpu.stream().download(flag, &part(info, 0, 1))?)?;
        let failed = flag[0];
        *host_info = Some(flag);
        if failed != 0 {
            return Err(Error::numerical(format!(
                "caspt2 {class:?}: the syevd of its metric returned flag {failed}"
            )));
        }
        let sigma = down(gpu, host, &sigma)?;
        let v = down(gpu, host, &v)?;
        let first = sigma.partition_point(|x| *x <= null * sigma[d - 1]);
        Ok(Some(Span {
            dropped: energy.dropped - first,
            sigma: sigma[first..].to_vec(),
            v: v[first * d..].to_vec(),
        }))
    }
}
