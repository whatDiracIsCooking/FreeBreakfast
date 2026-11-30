//! A fragment across the GPUs: gpu0's broadcast to the others through the
//! host, a weighted sum of a GPU's fragments formed on it, and every
//! GPU's summed onto the GPUs that take the sum.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{PinnedTenant, Span};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, Part, PartMut, all_reduce, part_mut, reduce as ccl_reduce,
    upload_each, wwr_blas_operation,
};

use super::GPU0;
use super::layout::Regions;
use super::manager::GpuState;

/// gpu0's `src` copied to every other GPU, into `device` of its ERI
/// buffer, through the host: downloaded into `host` of gpu0's pinned
/// staging on gpu0's first ring stream, which the caller forked from
/// gpu0's stream after the work that wrote `src`, then that one host end
/// uploaded to every other GPU, each on its first ring stream, under one
/// wait.
pub(crate) fn broadcast(
    state: &mut [GpuState],
    src: &Part<'_, f64>,
    device: &Span<f64>,
    host: &Span<f64>,
) -> Status {
    let st0 = &mut state[GPU0];
    let staged = st0.pinned.tenant(host);
    let staged = ring_wait!(st0.ring[0].stream().download(staged, src)?)?;
    let mut here: Vec<_> = state
        .iter_mut()
        .skip(1)
        .map(|st| st.buf.tenant(device))
        .collect();
    let dsts = state
        .iter()
        .skip(1)
        .map(|st| &st.ring[0])
        .zip(here.iter_mut());
    if let Some(copies) = upload_each(staged, dsts)? {
        drop(ring_wait!(copies)?);
    }
    Ok(())
}

/// One fragment every GPU holds, to be summed: its span of each GPU's ERI
/// buffer, its span of each GPU's pinned staging, and the matrices the sum
/// goes into, gpu0's alone or one per GPU.
pub(crate) struct Fragment<'a> {
    device: Span<f64>,
    host: Span<f64>,
    out: Vec<PartMut<'a, f64>>,
}

impl<'a> Fragment<'a> {
    /// The fragment at `device` and `host`, summed into `out`, each
    /// matrix reborrowed, so fragments with outputs of different
    /// lifetimes are one type.
    pub(crate) fn new(device: Span<f64>, host: Span<f64>, out: &'a mut [PartMut<'_, f64>]) -> Self {
        let out = out
            .iter_mut()
            .map(|m| {
                let len = m.len();
                part_mut(m, 0, len)
            })
            .collect();
        Fragment { device, host, out }
    }
}

/// A weighted sum of a GPU's fragments, formed into region `at` of its ERI
/// buffer, `n × n`, on the GPU's stream: one geam over the first two of
/// `terms`, each a weight and the region of its fragment, then one for
/// each further term, alternating between `at` and region `tmp` so the
/// last lands in `at`.
pub(crate) fn form(
    gpu: &mut GpuResources,
    st: &mut GpuState,
    r: &Regions,
    n: usize,
    at: usize,
    tmp: usize,
    terms: &[(f64, usize)],
) -> Status {
    // In range: the manager's dims refused an n² past i32.
    let ni = n as i32;
    let op = wwr_blas_operation::WWR_BLAS_OP_N;
    let n2 = n * n;
    let geams = terms.len().saturating_sub(1).max(1);
    // The region the sum after `g` geams lies in.
    let after = |g: usize| {
        if (geams - g).is_multiple_of(2) {
            at
        } else {
            tmp
        }
    };
    let Some(&(w0, f0)) = terms.first() else {
        return Ok(());
    };
    {
        let a = st.buf.tenant(&r.span::<f64>(f0, n2));
        let mut c = st.buf.tenant(&r.span::<f64>(after(1), n2));
        match terms.get(1) {
            Some(&(w1, f1)) => {
                let b = st.buf.tenant(&r.span::<f64>(f1, n2));
                gpu.geam(op, op, ni, ni, w0, &a, ni, w1, &b, ni, &mut c, ni)?;
            }
            None => gpu.geam(op, op, ni, ni, w0, &a, ni, 0.0, &a, ni, &mut c, ni)?,
        }
    }
    for (g, &(w, f)) in terms.iter().enumerate().skip(2) {
        let a = st.buf.tenant(&r.span::<f64>(after(g - 1), n2));
        let b = st.buf.tenant(&r.span::<f64>(f, n2));
        let mut c = st.buf.tenant(&r.span::<f64>(after(g), n2));
        gpu.geam(op, op, ni, ni, 1.0, &a, ni, w, &b, ni, &mut c, ni)?;
    }
    Ok(())
}

/// Each of `fragments` summed over the GPUs into its `out`, onto gpu0
/// when `out` is gpu0's alone and onto every GPU when it has one matrix
/// per GPU. One GPU: its fragment is the sum, copied on its stream. A
/// clique: the collectives' sum ([`ccl_reduce`] or [`all_reduce`]), each
/// GPU's half on its own stream, behind its contractions. Logical GPUs on
/// one device: each GPU's fragments downloaded on its first ring stream
/// after its contractions, one wait a GPU for all of them, summed on the
/// host in gpu0's pinned staging in GPU order, and each sum uploaded to
/// every GPU that takes it, one wait for every upload. The fragments of a
/// call share their waits, so a pass hands every sum to one call.
pub(crate) fn reduce(
    gpus: &mut [&mut GpuResources],
    state: &mut [GpuState],
    fragments: &mut [Fragment<'_>],
) -> Status {
    if fragments.is_empty() {
        return Ok(());
    }
    if gpus.len() == 1 {
        let st0 = &mut state[GPU0];
        for f in fragments.iter_mut() {
            let part = st0.buf.tenant(&f.device);
            gpus[GPU0].stream().copy_device(&mut f.out[GPU0], &part)?;
        }
        return Ok(());
    }
    if gpus[GPU0].in_clique() {
        for f in fragments.iter_mut() {
            let sends: Vec<_> = state
                .iter_mut()
                .map(|st| st.buf.tenant(&f.device))
                .collect();
            if f.out.len() == gpus.len() {
                all_reduce(gpus, &sends, &mut f.out)?;
            } else {
                ccl_reduce(gpus, &sends, &mut f.out[GPU0], GPU0)?;
            }
        }
        return Ok(());
    }
    let mut sums: Option<Vec<PinnedTenant<f64>>> = None;
    for st in state.iter_mut() {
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
    // Each sum's one host end, uploaded to every GPU that takes it, all on
    // gpu0's first ring stream.
    let mut uploads = sums.into_iter().zip(fragments.iter_mut()).map(|(sum, f)| {
        let dsts = state.iter().map(|st| &st.ring[0]).zip(f.out.iter_mut());
        upload_each(sum, dsts).map(|p| p.expect("gpu0 takes every sum"))
    });
    let first = uploads.next().expect("at least one fragment")?;
    let rest = uploads.collect::<Result<Vec<_>>>()?;
    drop(ring_wait!(first.join_all(rest)?)?);
    Ok(())
}
