//! The Λ iteration's start (`docs/ccsd_gradient.md`, "Λ", the
//! iteration): h in the orbitals on gpu0; the dress phase at the
//! converged `t1` on every GPU, F̃ and `B̃_vv` exchanged on the host; and
//! on every GPU `(ia|jb)`, the amplitudes, `u` and `λ = t`, Φ on gpu0, and
//! F̃'s blocks with `F′ = F̃ ∓ Φ` up. Moved from `fb-steps`'
//! `ccsd/gradient/lambda/start.rs` (#3677).

use std::sync::Mutex;

use fb_core::error_handling::Status;
use fb_core_gpu::device::{DeviceSlice, ForkStream, GpuResources, part, part_mut, split_at_mut};
use fb_core_gpu::flow::fan_out;
use fb_core_gpu::turn_read;
use wwr_sys::wwr_blas_operation;

use super::cut::{Gpu0, OnGpu, Work, phi_len};
use super::turn::{Context, GPU0};
use crate::ccsd::dress::Dressed;
use crate::ccsd::iteration::{fill_fock, home, up_at};

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

impl Context<'_> {
    /// `h = Cᵀ H C` on gpu0 from the core Hamiltonian `core_h` and the
    /// orbitals `c_mo`, each `n_mo × n_mo` column-major on gpu0, read into
    /// `work.h`, `n_mo × n_mo` and symmetric, so row-major as the density
    /// phase takes it.
    pub(super) fn h_mo(
        &self,
        gpu: &GpuResources,
        (core_h, c_mo): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        zero: &mut Gpu0<'_>,
        work: &mut Work,
    ) -> Status {
        let c = &self.cut;
        // In range: the cut holds n_mo² to i32.
        let n = (c.f + c.o + c.v) as i32;
        gpu.gemm(
            OP_N,
            OP_N,
            n,
            n,
            n,
            1.0,
            core_h,
            n,
            c_mo,
            n,
            0.0,
            &mut zero.hc,
            n,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            n,
            n,
            n,
            1.0,
            c_mo,
            n,
            &zero.hc,
            n,
            0.0,
            &mut zero.h,
            n,
        )?;
        let down = gpu.stream().download(home(&mut zero.h_h)?, &zero.h)?;
        let h = turn_read!(down)?;
        let len = work.h.len();
        work.h.copy_from_slice(&h[..len]);
        zero.h_h = Some(h);
        Ok(())
    }

    /// The dress phase at `t1` on every GPU, its batches dealt, into the
    /// host slabs, then F̃ on the host and `B̃_vv` exchanged.
    pub(super) fn dress(
        &self,
        (gpus, rings): (&mut [&mut GpuResources], &[&ForkStream]),
        on: &mut [OnGpu<'_>],
        t1: &[f64],
        work: &mut Work,
    ) -> Status {
        let (p, n) = (&self.phases, gpus.len());
        let Work {
            oo,
            vo,
            ov,
            vv,
            shares,
            fock,
            exchanged,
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
        fan_out(items, |((gpu, ring), on)| {
            let mut s = part_mut(&mut on.phases, 0, p.dress.device_len());
            let staging = home(&mut on.h_dress)?;
            let share = (gpu.gpu(), n);
            let back = (p.dress).run_share(
                share, gpu, ring, staging, self.store, t1, &mut s, &dressed, None,
            )?;
            on.h_dress = Some(back);
            Ok(())
        })?;
        let Dressed { shares, vv, .. } = dressed.into_inner().unwrap_or_else(|e| e.into_inner());
        p.dress.fock(self.eps, t1, shares, fock);
        p.lambda.exchange(vv, exchanged);
        Ok(())
    }

    /// The start on every GPU: the slabs, the active orbital energies and
    /// `B_ov` up, `(ia|jb)`, the converged amplitudes up over the start's
    /// MP2 ones, `u` and `λ = t`; then on gpu0 Φ, read, and on every GPU
    /// F̃'s blocks with `F′ = F̃ ∓ Φ` up.
    pub(super) fn start(
        &self,
        gpus: &mut [&mut GpuResources],
        on: &mut [OnGpu<'_>],
        zero: &mut Gpu0<'_>,
        work: &Work,
        (t1, t2): (&[f64], &[f64]),
    ) -> Status {
        let (c, p) = (&self.cut, &self.phases);
        let (f, o, v, l2, ov) = (c.f, c.o, c.v, c.l2(), c.o * c.v);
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
            let mut h = home(&mut on.h_amps)?;
            h[..l2].copy_from_slice(t2);
            h[l2..].copy_from_slice(t1);
            {
                let (mut t2d, mut t1d) = split_at_mut(&mut on.amps, l2);
                let (b_ov, e) = (part(&on.up, at[7].0, at[7].1), at[6].0);
                let (e_occ, e_vir) = (part(&on.up, e, o), part(&on.up, e + o, v));
                (p.residual).start(
                    gpu,
                    &b_ov,
                    &e_occ,
                    &e_vir,
                    &mut on.g,
                    &mut t1d,
                    &mut t2d,
                    &mut on.phases,
                )?;
            }
            let amps = gpu.stream().upload(&mut on.amps, h)?;
            let (t2d, t1d) = (part(&on.amps, 0, l2), part(&on.amps, l2, ov));
            p.residual.form_u(gpu, &t2d, &mut on.u)?;
            {
                let (mut l2d, mut l1d) = split_at_mut(&mut on.lam, l2);
                p.lambda.start(gpu, &t1d, &t2d, &mut l1d, &mut l2d)?;
            }
            let (h_up, h_amps) = turn_read!(up.join(amps)?)?;
            (on.h_up, on.h_amps) = (Some(h_up), Some(h_amps));
            Ok(())
        })?;
        {
            let gpu = &*gpus[GPU0];
            let on = &mut on[GPU0];
            let (mut vv, mut oo) = split_at_mut(&mut zero.phi, c.v * c.v);
            (p.residual).phi(gpu, &on.g, &on.u, &mut vv, &mut oo, &mut on.phases)?;
        }
        let gpu = &*gpus[GPU0];
        let down = gpu.stream().download(home(&mut zero.h_phi)?, &zero.phi)?;
        let phi = turn_read!(down)?;
        let items: Vec<_> = (gpus.iter_mut().map(|g| &mut **g))
            .zip(on.iter_mut())
            .collect();
        fan_out(items, |(gpu, on)| {
            let mut h = home(&mut on.h_up)?;
            fill_fock(c, &work.fock, &phi[..phi_len(c)], &mut h);
            let up = gpu
                .stream()
                .upload(&mut part_mut(&mut on.up, 0, at[4].0), h)?;
            on.h_up = Some(turn_read!(up)?);
            Ok(())
        })?;
        zero.h_phi = Some(phi);
        Ok(())
    }
}
