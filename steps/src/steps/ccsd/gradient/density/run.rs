//! The `ccsd_density` step's body (`docs/ccsd_gradient.md`, "The dressed
//! densities", "The generalized Fock matrix and the invariance", "The
//! Z-vector"): h in the orbitals on gpu0, the dress phase, the density
//! phase's three families on every GPU, and on the host the right-hand
//! side's three-index part, x and the checks; and `ccsd_density.json`'s
//! record and its read.

use std::sync::Mutex;

use fb_cc::ccsd::dress::Dressed;
use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::Lease;
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Held, StepStreams, View, fan_out};
use fb_core_gpu::turn_read;
use serde::Deserialize;
use serde_json::{Value, json};

use super::cut::{OnGpu, Tenants, Work, layout_of};
use super::{CcsdDensityOutput, CcsdDensityStep, RECORD};
use crate::bus::MainBus;
use crate::files::read_back;
use crate::steps::ccsd::CcsdStep;
use crate::steps::ccsd::buffers::home;
use crate::steps::ccsd::cut::Cut;
use crate::steps::ccsd::gradient::CcsdLambdaStep;
use crate::steps::ccsd::turn::ring_of;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::mo_store::MoStoreStep;
use crate::steps::scf::ScfStep;
use crate::steps::{GPU0, OP_N, OP_T, log_widths};

/// The fields of `ccsd_density.json` a load reads; the rest are a report's.
#[derive(Deserialize)]
struct Record {
    electronic_energy: f64,
    identity: f64,
    asymmetry_occupied: f64,
    asymmetry_virtual: f64,
}

impl CcsdDensityOutput {
    /// `tr D`.
    pub(super) fn trace(&self) -> f64 {
        let n = self.cut.f + self.cut.o + self.cut.v;
        self.d.iter().step_by(n + 1).fold(0.0, |s, x| s + x)
    }

    /// `ccsd_density.json` (the module doc's "Its files").
    pub(super) fn record(&self) -> Value {
        json!({
            "frozen_orbitals": self.cut.f,
            "active_occupied_orbitals": self.cut.o,
            "virtual_orbitals": self.cut.v,
            "electronic_energy": self.energy,
            "identity": self.identity,
            "asymmetry_occupied": self.asymmetry.0,
            "asymmetry_virtual": self.asymmetry.1,
            "trace": self.trace(),
        })
    }

    /// The fields of `ccsd_density.json` a load reads.
    ///
    /// # Errors
    /// `InvalidConfig` for a record without them.
    pub(super) fn read(&mut self, record: Value) -> Status {
        let r: Record = read_back::<CcsdDensityStep, _>(RECORD, record)?;
        (self.energy, self.identity) = (r.electronic_energy, r.identity);
        self.asymmetry = (r.asymmetry_occupied, r.asymmetry_virtual);
        Ok(())
    }

    /// From D, `F^g` and the orbital energies on the host: ℓ³, x and the
    /// asymmetries.
    fn finish(&mut self, eps: &[f64]) {
        let (f, o, v) = (self.cut.f, self.cut.o, self.cut.v);
        let (no, n) = (f + o, f + o + v);
        let fg = &self.fg;
        let a = |p: usize, q: usize| fg[q + n * p] - fg[p + n * q];
        for i in 0..no {
            for b in 0..v {
                self.rhs[b + v * i] = -a(no + b, i);
            }
        }
        for j in 0..o {
            for c in 0..f {
                self.x[c + f * j] = -a(c, f + j) / (eps[c] - eps[f + j]);
            }
        }
        let largest = |range: std::ops::Range<usize>| {
            (range.clone())
                .flat_map(|p| range.clone().map(move |q| (p, q)))
                .fold(0.0_f64, |m, (p, q)| m.max(a(p, q).abs()))
        };
        self.asymmetry = (largest(f..no), largest(no..n));
    }
}

/// h in the orbitals on gpu0; on every GPU the amplitudes and the
/// multipliers up and the dress phase's batches, `B̃_vv` gathered on the
/// host; the ladder's part of Γ̃3 by virtual row block; the densities by
/// aux batch, D from gpu0; `F^g` and the energy by aux batch, their
/// shares added on the host in batch order; then on the host ℓ³, x and
/// the three checks. Each family's tasks are dealt `p mod n`, each slice
/// of a result one task's, so the result is the same on any GPU count.
///
/// **The host waits** are the phases' own, each on one ring buffer's
/// copy, and the uploads' and h's, each one read of joined copies after
/// the GPU's last enqueue (`fb_core_gpu::turn_read!`).
///
/// # Errors
/// A phase's, a copy's or a product's failure; `InvalidConfig` with no
/// device.
pub(super) fn densities(
    out: &mut CcsdDensityOutput,
    view: &View<'_, MainBus, CcsdDensityStep>,
    held: &mut Held<'_>,
    streams: &StepStreams,
    scratch: &Lease<'_>,
) -> Status {
    if streams.gpus().is_empty() {
        return Err(Error::config("the ccsd_density step runs on a device"));
    }
    let (cut, p) = (out.cut, out.phases);
    log_widths::<CcsdDensityStep>(
        format_args!(
            "dress batches of {} aux rows, ladder rows of {} virtuals (B_vv {}), density \
             batches of {} aux rows",
            p.dress.width(),
            p.density.width(),
            if p.density.resident() {
                "resident"
            } else {
                "streamed"
            },
            p.density.batch(),
        ),
        p.density.batch() == 1 && cut.q > 1,
    );
    let (scf, store) = (view.read(ScfStep), view.read(MoStoreStep));
    let (ccsd, lambda) = (view.read(CcsdStep), view.read(CcsdLambdaStep));
    let store = [store.oo(), store.vo(), store.vv()];
    // The layout is every GPU's; a lease carves a span once.
    let layout = || layout_of(&cut, &p);
    let n = streams.gpus().len();
    let mut gpus: Vec<OnGpu<'_>> = (0..n).map(|k| OnGpu::carve(scratch, k, layout())).collect();
    let (len2, ov) = (cut.l2(), cut.o * cut.v);
    let CcsdDensityOutput {
        d, g3, fg, work, ..
    } = out;
    let Work {
        oo,
        vo,
        ov: b_ov,
        vv,
        shares,
        lad,
        fock,
        h,
    } = work;
    h_mo(held, view, scratch, layout(), &cut, h)?;
    // The amplitudes and the multipliers up, and the dress phase.
    let t1 = ccsd.t1();
    let dressed = Mutex::new(Dressed {
        oo,
        vo,
        ov: b_ov,
        vv,
        shares,
    });
    let items: Vec<_> = (held.all_gpus().into_iter())
        .zip(streams.gpus())
        .zip(gpus.iter_mut())
        .collect();
    fan_out(items, |((gpu, its), on)| {
        let mut h = home(&mut on.h_amps)?;
        h[..len2].copy_from_slice(ccsd.t2());
        h[len2..].copy_from_slice(t1);
        let amps = gpu.stream().upload(&mut on.amps, h)?;
        let mut h = home(&mut on.h_lam)?;
        h[..len2].copy_from_slice(lambda.l2());
        h[len2..].copy_from_slice(lambda.l1());
        let lam = gpu.stream().upload(&mut on.lam, h)?;
        let mut s = part_mut(&mut on.phases, 0, p.dress.device_len());
        let back = (p.dress).run_share(
            (gpu.gpu(), n),
            gpu,
            ring_of(its)?,
            home(&mut on.h_dress)?,
            store,
            t1,
            &mut s,
            &dressed,
            None,
        )?;
        on.h_dress = Some(back);
        let (h_amps, h_lam) = turn_read!(amps.join(lam)?)?;
        (on.h_amps, on.h_lam) = (Some(h_amps), Some(h_lam));
        Ok(())
    })?;
    // The ladder's part of Γ̃3_vv by virtual row block.
    let b_vv: &[f64] = vv;
    let rows = p.density.deal_ladder(n, lad);
    let items: Vec<_> = (held.all_gpus().into_iter())
        .zip(streams.gpus())
        .zip(gpus.iter_mut())
        .zip(rows)
        .collect();
    fan_out(items, |(((gpu, its), on), mut rows)| {
        let (staging, landing) = (p.density).run_ladder_share(
            (gpu.gpu(), n),
            gpu,
            ring_of(its)?,
            home(&mut on.h_stage)?,
            home(&mut on.h_land)?,
            b_vv,
            &part(&on.amps, 0, len2),
            &part(&on.lam, 0, len2),
            &mut on.phases,
            &mut rows,
        )?;
        (on.h_stage, on.h_land) = (Some(staging), Some(landing));
        Ok(())
    })?;
    // The densities by aux batch, D from gpu0.
    let lad: &[f64] = lad;
    let batches = p.density.deal_batches(n, g3);
    let mut d_end = Some(&mut d[..]);
    let items: Vec<_> = (held.all_gpus().into_iter())
        .zip(streams.gpus())
        .zip(gpus.iter_mut())
        .zip(batches)
        .map(|(((gpu, its), on), tasks)| {
            let d = if gpu.gpu() == GPU0 {
                d_end.take()
            } else {
                None
            };
            (gpu, its, on, tasks, d)
        })
        .collect();
    fan_out(items, |(gpu, its, on, mut tasks, d)| {
        let (t2, t1) = (part(&on.amps, 0, len2), part(&on.amps, len2, ov));
        let (l2, l1) = (part(&on.lam, 0, len2), part(&on.lam, len2, ov));
        let (staging, landing) = (p.density).run_share(
            (gpu.gpu(), n),
            gpu,
            ring_of(its)?,
            home(&mut on.h_stage)?,
            home(&mut on.h_land)?,
            store,
            lad,
            &t1,
            &t2,
            &l1,
            &l2,
            &mut on.phases,
            d,
            &mut tasks,
        )?;
        (on.h_stage, on.h_land) = (Some(staging), Some(landing));
        Ok(())
    })?;
    // F^g and the energy by aux batch.
    let (h, d_mo, g3): (&[f64], &[f64], &[f64]) = (h, d, g3);
    let dealt = p.density.deal_fock(n, fock);
    let items: Vec<_> = (held.all_gpus().into_iter())
        .zip(streams.gpus())
        .zip(gpus.iter_mut())
        .zip(dealt)
        .collect();
    fan_out(items, |(((gpu, its), on), mut tasks)| {
        let (staging, landing) = (p.density).run_fock_share(
            (gpu.gpu(), n),
            gpu,
            ring_of(its)?,
            home(&mut on.h_stage)?,
            home(&mut on.h_land)?,
            store,
            h,
            d_mo,
            g3,
            &mut on.phases,
            &mut tasks,
        )?;
        (on.h_stage, on.h_land) = (Some(staging), Some(landing));
        Ok(())
    })?;
    let energy = p.density.gather_fock(fock, fg);
    out.energy = energy;
    out.identity = energy + view.shared().e_nuc - ccsd.energy();
    out.finish(scf.epsilon());
    Ok(())
}

/// `h = Cᵀ H C` on gpu0, read into `h`, `n_mo × n_mo` and symmetric, so
/// row-major as the density phase takes it.
///
/// # Errors
/// A product's or the copy's failure.
fn h_mo(
    held: &mut Held<'_>,
    view: &View<'_, MainBus, CcsdDensityStep>,
    scratch: &Lease<'_>,
    t: Tenants,
    cut: &Cut,
    h: &mut [f64],
) -> Status {
    // In range: the cut holds n_mo² to i32.
    let n = (cut.f + cut.o + cut.v) as i32;
    let (scf, core) = (view.read(ScfStep), view.read(CoreHamiltonianStep));
    let (mut hc, mut h_dev) = (scratch.device(GPU0, t.hc), scratch.device(GPU0, t.h));
    let gpu = held.gpu(GPU0);
    let c = scf.c_device();
    gpu.gemm(OP_N, OP_N, n, n, n, 1.0, core.h(), n, c, n, 0.0, &mut hc, n)?;
    gpu.gemm(OP_T, OP_N, n, n, n, 1.0, c, n, &hc, n, 0.0, &mut h_dev, n)?;
    let down = gpu.stream().download(scratch.pinned(GPU0, t.h_h), &h_dev)?;
    let host = turn_read!(down)?;
    h.copy_from_slice(&host[..h.len()]);
    Ok(())
}
