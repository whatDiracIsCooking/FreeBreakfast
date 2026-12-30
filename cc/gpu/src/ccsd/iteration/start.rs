//! The iteration's dress phase and start (`docs/ccsd.md`, "The
//! phases"): each turn's dressing on every GPU and F̃ on the host, and the
//! start's MP2 amplitudes, their energy and Φ.

use std::sync::Mutex;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{DeviceSlice, ForkStream, GpuResources, part, part_mut, split_at_mut};
use fb_core_gpu::flow::fan_out;
use fb_core_gpu::{scope, turn_read};

use super::buffers::{Gpu0, OnGpu, Work, energy_and_phi, home, up_at};
use super::{Context, GPU0, everywhere};
use crate::ccsd::dress::{Dressed, Ends, Undressed};
use crate::ccsd::residual::Energies;
use crate::ccsd::{Share, Vector};

impl Context<'_> {
    /// The dress phase at `t1` on every GPU, its batches dealt, into the
    /// host slabs, then F̃ on the host. Where `B̃_vv` is held
    /// ([`Phases::held`](super::Phases)), one GPU writes it in place
    /// and over several each GPU's batches come down into its host slab,
    /// which then goes up whole to every GPU. `gpus` and `rings` are every
    /// GPU's guard and ring stream, gpu0 first, and `on` its tenants.
    ///
    /// # Errors
    /// A phase's or a copy's failure.
    pub fn dress(
        &self,
        (gpus, rings): (&mut [&mut GpuResources], &[&ForkStream]),
        on: &mut [OnGpu<'_>],
        t1: &[f64],
        work: &mut Work,
    ) -> Status {
        let (p, n) = (&self.phases, gpus.len());
        let stage = scope!("dress");
        let Work {
            oo,
            vo,
            ov,
            vv,
            shares,
            fock,
            ..
        } = work;
        let dressed = Mutex::new(Dressed {
            oo,
            vo,
            ov,
            vv,
            shares,
        });
        let items: Vec<_> = (gpus.iter_mut().map(|g| &mut **g))
            .zip(rings)
            .zip(on.iter_mut())
            .collect();
        let in_place = p.held && n == 1;
        fan_out(items, |((gpu, ring), on)| {
            let k = gpu.gpu();
            let staging = home(&mut on.h_dress)?;
            let mut s = part_mut(&mut on.phases, 0, p.dress.device_len());
            let len = on.vv.len();
            let vv = in_place.then(|| part_mut(&mut on.vv, 0, len));
            let share = Share {
                k,
                n_gpus: n,
                gpu,
                ring,
            };
            let from = Undressed {
                store: self.store,
                t1,
            };
            let to = Ends { host: &dressed, vv };
            let back = (p.dress).run_share(share, staging, from, &mut s, to)?;
            on.h_dress = Some(back);
            Ok(())
        })?;
        let Dressed { shares, vv, .. } = dressed
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if p.held && !in_place {
            let vv: &[f64] = vv;
            let items: Vec<_> = (gpus.iter_mut().map(|g| &mut **g))
                .zip(rings)
                .zip(on.iter_mut())
                .collect();
            fan_out(items, |((gpu, ring), on)| {
                let staging = home(&mut on.h_dress)?;
                let back = (p.dress).upload_vv(gpu, ring, staging, vv, &mut on.vv)?;
                on.h_dress = Some(back);
                Ok(())
            })?;
        }
        p.dress.fock(self.eps, t1, shares, fock);
        everywhere(stage, gpus, rings)
    }

    /// The start on every GPU: the active orbital energies, `B_ov` and
    /// the slabs up, `(ia|jb)`, `t1 = 0`, the MP2 amplitudes and `u`; then
    /// on gpu0 their energy and Φ, read. The energy, the DF-MP2 one.
    /// `gpus` is every GPU's guard, gpu0 first, `on` its tenants, and
    /// `work` the dress's slabs at `t1 = 0`.
    ///
    /// # Errors
    /// A phase's or a copy's failure.
    pub fn start(
        &self,
        gpus: &mut [&mut GpuResources],
        on: &mut [OnGpu<'_>],
        zero: &mut Gpu0<'_>,
        work: &Work,
    ) -> Result<f64> {
        let (c, p) = (&self.cut, &self.phases);
        let (f, o, v, l2) = (c.f, c.o, c.v, c.l2());
        let at = up_at(c);
        let items: Vec<_> = (gpus.iter_mut().map(|g| &mut **g))
            .zip(on.iter_mut())
            .collect();
        fan_out(items, |(gpu, on)| {
            let mut h = home(&mut on.h_up)?;
            h[..at[4].0].fill(0.0);
            h[at[4].0..][..at[4].1].copy_from_slice(&work.oo);
            h[at[5].0..][..at[5].1].copy_from_slice(&work.vo);
            h[at[6].0..][..o].copy_from_slice(&self.eps[f..f + o]);
            h[at[6].0 + o..][..v].copy_from_slice(&self.eps[f + o..f + o + v]);
            h[at[7].0..][..at[7].1].copy_from_slice(&work.ov);
            let up = gpu.stream().upload(&mut on.up, h)?;
            {
                let (mut t2, mut t1) = split_at_mut(&mut on.amps, l2);
                let (b_ov, e) = (part(&on.up, at[7].0, at[7].1), at[6].0);
                let (e_occ, e_vir) = (part(&on.up, e, o), part(&on.up, e + o, v));
                (p.residual).start(
                    gpu,
                    &b_ov,
                    Energies {
                        occ: &e_occ,
                        vir: &e_vir,
                    },
                    &mut on.g,
                    Vector {
                        singles: &mut t1,
                        doubles: &mut t2,
                    },
                    &mut on.phases,
                )?;
            }
            p.residual.form_u(gpu, &part(&on.amps, 0, l2), &mut on.u)?;
            on.h_up = Some(turn_read!(up)?);
            Ok(())
        })?;
        let gpu = &*gpus[GPU0];
        energy_and_phi(gpu, (c, p), &mut on[GPU0], zero)?;
        let down = gpu
            .stream()
            .download(home(&mut zero.h_scalars)?, &zero.scalars)?;
        let h = turn_read!(down)?;
        let mp2 = h[0];
        zero.h_scalars = Some(h);
        Ok(mp2)
    }
}
