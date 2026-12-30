//! A QD point on gpu0 outside any plan (`docs/nevpt2_cubic.md`, "A QD
//! state"): the point's all-electron [`functional`], and [`at_point`],
//! which hands a body the [`Card`]: the strings, a sigma, syevd's work and
//! the point's inputs and z^c up on the card.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own buffers and host arrays; it reads its results back"
)]

use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, PinnedBuf};
use fb_core_gpu::device::{GpuResources, part_mut, syevd_lwork};
use fb_core_gpu::testing::{download_at, upload_at};
use fb_mrpt::integrals::Counts;
use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};

use super::super::super::qd_point::ledger;
use super::point::{Point, Qd};

/// The point's functional: all-electron, its counts.
pub(crate) fn functional(p: &Point) -> Functional {
    let w = &p.water;
    let m2 = w.n_mo * w.n_mo;
    Functional {
        counts: Counts {
            aux: p.b_mo.len() / m2,
            core: w.n_core,
            act: w.n_act,
            virt: w.n_mo - w.n_core - w.n_act,
        },
        frozen: 0,
        electrons: w.electrons.0 + w.electrons.1,
        tile_bytes: TILE_BYTES,
    }
}

/// What a body on the card is handed at the point: the card, the
/// functional, a budget on gpu0, the strings and a sigma over them (its
/// spans beside it), syevd's work over every order the walks take, and the
/// point's inputs and z^c up on the card.
pub(crate) struct Card<'a, 'l> {
    pub gpu: &'a GpuResources,
    pub f: Functional,
    pub budget: &'a Budget<'l>,
    pub sets: (&'a DeviceStringSet<'l>, &'a DeviceStringSet<'l>),
    pub sigma: &'a mut Sigma<'l>,
    pub spans: &'a SigmaSpans,
    pub lwork: usize,
    /// h_MO, B_MO, the roots and z^c.
    pub inputs: [&'a DeviceBuf<f64>; 4],
    pub host: Option<PinnedBuf<f64>>,
}

impl Card<'_, '_> {
    /// `from` up into `to`.
    pub(crate) fn upload(&mut self, from: &[f64], to: &mut DeviceBuf<f64>) -> Result<()> {
        let end = self.host.take().expect("the host end is home");
        self.host = Some(upload_at(self.gpu.stream(), from, to, 0, end)?);
        Ok(())
    }

    /// `len` doubles of `from` back.
    pub(crate) fn download(&mut self, from: &DeviceBuf<f64>, len: usize) -> Result<Vec<f64>> {
        let end = self.host.take().expect("the host end is home");
        let (got, end) = download_at(self.gpu.stream(), from, (0, len), end)?;
        self.host = Some(end);
        Ok(got)
    }
}

/// `body` on gpu0 at `p`'s inputs and `qd`'s z^c (the [`Card`]), one
/// ledger, its host end `host` doubles at least.
///
/// # Panics
/// If the strings, the sigma or an upload fail.
pub(crate) fn at_point<T>(
    p: &Point,
    qd: &Qd,
    host: usize,
    body: impl FnOnce(&mut Card<'_, '_>) -> T,
) -> T {
    let w = &p.water;
    let f = functional(p);
    let (m, a, nr) = (w.n_mo, w.n_act, p.weights.len());
    let (m2, dim) = (m * m, p.roots.len() / nr);
    let owner = ledger();
    let budget = owner.budget("qd_n_share");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let alpha = StringSet::new(a, w.electrons.0).unwrap();
    let beta = StringSet::new(a, w.electrons.1).unwrap();
    let tables = ledger();
    let mut at = Layout::new();
    let spans = (
        at.span(DeviceStringSet::staging_len(&alpha)),
        at.span(DeviceStringSet::staging_len(&beta)),
    );
    let sigma_spans = SigmaSpans::new(&mut at, &alpha, &beta).unwrap();
    tables.budget("tables").scratch(0, Kind::Device, at.bytes());
    tables.finish(&["tables"], &[vec![]]).unwrap();
    let lease = tables.lease("tables");
    let mut sets = (
        DeviceStringSet::new(lease.device(0, spans.0), &alpha),
        DeviceStringSet::new(lease.device(0, spans.1), &beta),
    );
    for (set, of) in [(&mut sets.0, &alpha), (&mut sets.1, &beta)] {
        let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(of));
        drop(set.upload(stream, of, staging).unwrap().sync().unwrap());
    }
    let sizing = SigmaSpans::new(&mut Layout::new(), &alpha, &beta).unwrap();
    let mut sigma = sigma_spans.carve(&lease, 0);
    let order = dim.max(a.pow(3)).max(2 * a * a).max(m);
    let lwork = syevd_lwork(1..=order, |k| gpu.syevd_lwork(k)).unwrap();
    let host_len = [host, f.counts.aux * m2, nr * dim]
        .into_iter()
        .max()
        .unwrap_or(1);
    let mut bufs = [m2, f.counts.aux * m2, nr * dim, m2].map(|len| budget.device::<f64>(0, len));
    let mut end = Some(budget.pinned::<f64>(0, host_len));
    for (from, to) in [&p.h_mo, &p.b_mo, &p.roots, &qd.zc]
        .into_iter()
        .zip(&mut bufs)
    {
        let mut e = end.take().expect("the host end is home");
        e[..from.len()].copy_from_slice(from);
        end = Some(
            stream
                .upload(&mut part_mut(to, 0, from.len()), e)
                .unwrap()
                .sync()
                .unwrap(),
        );
    }
    let [h_mo, b_mo, roots, z] = &bufs;
    let mut card = Card {
        gpu: &gpu,
        f,
        budget: &budget,
        sets: (&sets.0, &sets.1),
        sigma: &mut sigma,
        spans: &sizing,
        lwork,
        inputs: [h_mo, b_mo, roots, z],
        host: end,
    };
    body(&mut card)
}
