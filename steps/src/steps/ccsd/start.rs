//! The `ccsd` step's dress phase and start (`docs/ccsd.md`, "The
//! phases"): each turn's dressing on every GPU and F̃ on the host, and the
//! start's MP2 amplitudes, their energy and Φ.

use std::sync::Mutex;

use fb_cc::ccsd::dress::Dressed;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{DeviceSlice, part, part_mut, split_at_mut};
use fb_core_gpu::flow::{Held, StepStreams, fan_out};
use fb_core_gpu::{scope, turn_read};

use super::buffers::{Gpu0, OnGpu, Work, energy_and_phi, home, up_at};
use super::scopes::everywhere;
use super::turn::{Context, ring_of};
use crate::steps::GPU0;

impl Context<'_> {
    /// The dress phase at `t1` on every GPU, its batches dealt, into the
    /// host slabs, then F̃ on the host. Where `B̃_vv` is held
    /// ([`Phases::held`](super::cut::Phases)), one GPU writes it in place
    /// and over several each GPU's batches come down into its host slab,
    /// which then goes up whole to every GPU.
    pub(super) fn dress(
        &self,
        held: &mut Held<'_>,
        streams: &StepStreams,
        gpus: &mut [OnGpu<'_>],
        t1: &[f64],
        work: &mut Work,
    ) -> Status {
        let p = &self.p;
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
        let items: Vec<_> = (held.all_gpus().into_iter())
            .zip(streams.gpus())
            .zip(gpus.iter_mut())
            .collect();
        let in_place = p.held && self.n == 1;
        fan_out(items, |((gpu, its), on)| {
            let k = gpu.gpu();
            let staging = home(&mut on.h_dress)?;
            let mut s = part_mut(&mut on.phases, 0, p.dress.device_len());
            let len = on.vv.len();
            let vv = in_place.then(|| part_mut(&mut on.vv, 0, len));
            let share = (k, self.n);
            let back = (p.dress).run_share(
                share,
                gpu,
                ring_of(its)?,
                staging,
                self.store,
                t1,
                &mut s,
                &dressed,
                vv,
            )?;
            on.h_dress = Some(back);
            Ok(())
        })?;
        let Dressed { shares, vv, .. } = dressed.into_inner().unwrap_or_else(|e| e.into_inner());
        if p.held && !in_place {
            let vv: &[f64] = vv;
            let items: Vec<_> = (held.all_gpus().into_iter())
                .zip(streams.gpus())
                .zip(gpus.iter_mut())
                .collect();
            fan_out(items, |((gpu, its), on)| {
                let staging = home(&mut on.h_dress)?;
                let back = (p.dress).upload_vv(gpu, ring_of(its)?, staging, vv, &mut on.vv)?;
                on.h_dress = Some(back);
                Ok(())
            })?;
        }
        p.dress.fock(self.eps, t1, shares, fock);
        everywhere(stage, held, streams)
    }

    /// The start on every GPU: the active orbital energies, `B_ov` and
    /// the slabs up, `(ia|jb)`, `t1 = 0`, the MP2 amplitudes and `u`; then
    /// on gpu0 their energy and Φ, read. The energy, the DF-MP2 one.
    pub(super) fn start(
        &self,
        held: &mut Held<'_>,
        streams: &StepStreams,
        gpus: &mut [OnGpu<'_>],
        zero: &mut Gpu0<'_>,
        work: &Work,
    ) -> Result<f64> {
        let (c, p) = (&self.cut, &self.p);
        let (f, o, v, l2) = (c.f, c.o, c.v, c.l2());
        let at = up_at(c);
        let items: Vec<_> = (held.all_gpus().into_iter())
            .zip(streams.gpus())
            .zip(gpus.iter_mut())
            .collect();
        fan_out(items, |((gpu, _), on)| {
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
                    &e_occ,
                    &e_vir,
                    &mut on.g,
                    &mut t1,
                    &mut t2,
                    &mut on.phases,
                )?;
            }
            p.residual.form_u(gpu, &part(&on.amps, 0, l2), &mut on.u)?;
            on.h_up = Some(turn_read!(up)?);
            Ok(())
        })?;
        let gpu = held.gpu(GPU0);
        energy_and_phi(gpu, (&self.cut, &self.p), &mut gpus[GPU0], zero)?;
        let down = gpu
            .stream()
            .download(home(&mut zero.h_scalars)?, &zero.scalars)?;
        let h = turn_read!(down)?;
        let mp2 = h[0];
        zero.h_scalars = Some(h);
        Ok(mp2)
    }
}
