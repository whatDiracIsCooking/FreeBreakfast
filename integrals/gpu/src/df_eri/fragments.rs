//! A fragment across the GPUs: gpu0's broadcast to the others through the
//! host, and every GPU's summed onto gpu0.

use std::borrow::BorrowMut;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{PinnedTenant, Span};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, Part, PartMut, part_mut, reduce as ccl_reduce, upload_each,
};

use super::GPU0;
use super::manager::GpuState;

/// gpu0's `src` copied to every other GPU, into `device` of its ERI
/// buffer, through the host: downloaded into `host` of gpu0's pinned
/// staging on gpu0's first ring stream, which the caller forked from
/// gpu0's stream after the work that wrote `src`, then that one host end
/// uploaded to every other GPU, each on its first ring stream, under one
/// wait.
pub(crate) fn broadcast<S: BorrowMut<GpuState>>(
    state: &mut [S],
    src: &Part<'_, f64>,
    device: &Span<f64>,
    host: &Span<f64>,
) -> Status {
    let st0: &mut GpuState = state[GPU0].borrow_mut();
    let staged = st0.pinned.tenant(host);
    let staged = ring_wait!(st0.ring[0].stream().download(staged, src)?)?;
    let mut here: Vec<_> = state
        .iter_mut()
        .skip(1)
        .map(|st| st.borrow_mut().buf.tenant(device))
        .collect();
    let dsts = state
        .iter()
        .skip(1)
        .map(|st| &st.borrow().ring[0])
        .zip(here.iter_mut());
    if let Some(copies) = upload_each(staged, dsts)? {
        drop(ring_wait!(copies)?);
    }
    Ok(())
}

/// One fragment every GPU holds, to be summed: its span of each GPU's ERI
/// buffer, its span of each GPU's pinned staging, and the matrix on gpu0
/// the sum goes into.
pub(crate) struct Fragment<'a> {
    device: Span<f64>,
    host: Span<f64>,
    out: PartMut<'a, f64>,
}

impl<'a> Fragment<'a> {
    /// The fragment at `device` and `host`, summed into `out`,
    /// reborrowed, so fragments with outputs of different lifetimes are
    /// one type.
    pub(crate) fn new(device: Span<f64>, host: Span<f64>, out: &'a mut PartMut<'_, f64>) -> Self {
        let len = out.len();
        let out = part_mut(out, 0, len);
        Fragment { device, host, out }
    }
}

/// Each of `fragments` summed over the GPUs into its `out` on gpu0. One
/// GPU: its fragment is the sum, copied on its stream. A clique: the
/// collectives' sum ([`ccl_reduce`]), each GPU's half on its own stream,
/// behind its contractions. Logical GPUs on one device: each GPU's
/// fragments downloaded on its first ring stream after its contractions,
/// one wait a GPU for all of them, summed on the host in gpu0's pinned
/// staging in GPU order, and each sum uploaded to gpu0, one wait for every
/// upload. The fragments of a call share their waits, so a pass hands
/// every sum to one call.
pub(crate) fn reduce<S: BorrowMut<GpuState>>(
    gpus: &mut [&mut GpuResources],
    state: &mut [S],
    fragments: &mut [Fragment<'_>],
) -> Status {
    if fragments.is_empty() {
        return Ok(());
    }
    if gpus.len() == 1 {
        let st0: &mut GpuState = state[GPU0].borrow_mut();
        for f in fragments.iter_mut() {
            let part = st0.buf.tenant(&f.device);
            gpus[GPU0].stream().copy_device(&mut f.out, &part)?;
        }
        return Ok(());
    }
    if gpus[GPU0].in_clique() {
        for f in fragments.iter_mut() {
            let sends: Vec<_> = state
                .iter_mut()
                .map(|st| st.borrow_mut().buf.tenant(&f.device))
                .collect();
            ccl_reduce(gpus, &sends, &mut f.out, GPU0)?;
        }
        return Ok(());
    }
    let mut sums: Option<Vec<PinnedTenant<f64>>> = None;
    for st in state.iter_mut() {
        let st: &mut GpuState = st.borrow_mut();
        let s = st.ring[0].stream();
        let mut reads = fragments.iter().map(|f| {
            let part = st.buf.tenant(&f.device);
            s.download(st.pinned.tenant(&f.host), &part)
        });
        let first = reads.next().expect("at least one fragment")?;
        let rest = reads.collect::<Result<Vec<_>>>()?;
        let (first, rest) = ring_wait!(first.join_all(rest)?)?;
        match &mut sums {
            None => sums = Some(std::iter::once(first).chain(rest).collect()),
            Some(sums) => {
                for (sum, x) in sums.iter_mut().zip(std::iter::once(&first).chain(&rest)) {
                    sum.iter_mut().zip(x.iter()).for_each(|(s, x)| *s += x);
                }
            }
        }
    }
    let sums = sums.expect("at least one GPU");
    // Each sum's one host end, uploaded to gpu0 on its first ring stream.
    let ring0 = &state[GPU0].borrow().ring[0];
    let mut uploads = (sums.into_iter().zip(fragments.iter_mut()))
        .map(|(sum, f)| ring0.stream().upload(&mut f.out, sum));
    let first = uploads.next().expect("at least one fragment")?;
    let rest = uploads.collect::<Result<Vec<_>>>()?;
    drop(ring_wait!(first.join_all(rest)?)?);
    Ok(())
}
