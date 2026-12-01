//! The Hessian's passes across every GPU: [`EriManager::hessian`], the
//! explicit pass, `Σ Γ d²(mn|P)/dR_x dR_y` at the gradient's Γ
//! (`docs/hessian.md`, "The passes", item 1); the cross terms are the next
//! to land here.

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Status};
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::{DeviceScratch, Lease, LockId, ManagerId, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, ForkStream, GpuResources, Part, part, wwr_blas_operation};
use fb_core_gpu::flow::{Held, fan_out};

use super::gradient::{
    ExchangeFactor, Kernel, Plan, copies_of, copy_out, inputs, records, three_center,
};
use super::layout::{ScratchLayout, scratch_layout, share};
use super::manager::GpuState;
use super::{EriDims, EriManager, GPU0};
use crate::records::BraRecords;

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

/// Where the explicit pass ([`EriManager::hessian`]) leaves its terms, on
/// the host: the caller's slices, which the pass only writes.
pub struct HessianInto<'a> {
    /// `Σ Γ d²(mn|P)/dR_x dR_y`, `3 n_atom × 3 n_atom` at `x 3 n_atom + y`
    /// with `x = 3 A + k`, hartree/bohr²: over `Γᴶ + Γᴷ`, or over `Γᴶ`
    /// alone when `exchange` is given.
    pub three_center: &'a mut [f64],
    /// Exchange's term apart, as above: the split pass, a second
    /// `ssd2eri3` launch per class over the same cells into a second
    /// accumulator.
    pub exchange: Option<&'a mut [f64]>,
    /// The gradient's three-center term at the same Γ, `Σ Γ d(mn|P)/dR`
    /// over `Γᴶ + Γᴷ`, `n_atom × 3` at `3 A + k`, hartree/bohr: the pass
    /// again at `ssgeri3`, over the same cells. It is what the explicit
    /// term is the derivative of at fixed Γ.
    pub gradient: Option<&'a mut [f64]>,
}

/// The explicit pass's resident scratch on each GPU, in the caller's
/// lease: the records the build's scratch holds (`scratch_layout`), then D
/// (read on gpu0 alone), d, and the accumulators, the Hessian's two terms
/// and the gradient's two, each but D with its host end.
struct HessianScratch {
    base: ScratchLayout,
    dm: Span<f64>,
    dv: Span<f64>,
    h: Span<f64>,
    g: Span<f64>,
    h_dv: Span<f64>,
    h_h: Span<f64>,
    h_g: Span<f64>,
}

fn hessian_scratch(d: &EriDims, n_atom: usize) -> HessianScratch {
    let mut base = scratch_layout(d);
    let (n2, q) = (d.n_ao * d.n_ao, d.n_aux);
    let (hl, gl) = (
        2 * Kernel::Hessian.len(n_atom),
        2 * Kernel::Gradient.len(n_atom),
    );
    let (dm, dv, h, g) = (
        base.device.span(n2),
        base.device.span(q),
        base.device.span(hl),
        base.device.span(gl),
    );
    let (h_dv, h_h, h_g) = (
        base.pinned.span(q),
        base.pinned.span(hl),
        base.pinned.span(gl),
    );
    HessianScratch {
        base,
        dm,
        dv,
        h,
        g,
        h_dv,
        h_h,
        h_g,
    }
}

/// One GPU's part of the explicit pass: its records, formed again on its
/// stream, and its tenants of the caller's scratch, each carved once.
struct OnGpu<'s> {
    bra: BraRecords<'s>,
    aux_dev: DeviceScratch<'s, f64>,
    aux_rec: Vec<i32>,
    aux_sph: Vec<i32>,
    dv: DeviceScratch<'s, f64>,
    h: DeviceScratch<'s, f64>,
    g: DeviceScratch<'s, f64>,
    h_dv: Option<PinnedScratch<'s, f64>>,
    h_h: Option<PinnedScratch<'s, f64>>,
    h_g: Option<PinnedScratch<'s, f64>>,
}

impl<'s> OnGpu<'s> {
    /// GPU `g`'s records and scratch, on its stream, in `sl`'s spans of
    /// `scratch`, its accumulators zeroed.
    fn form(
        d: &EriDims,
        bases: (&BasisSet, &BasisSet),
        threshold: f64,
        gpu: &GpuResources,
        scratch: &'s Lease<'_>,
    ) -> fb_core::error_handling::Result<Self> {
        let g = gpu.gpu();
        let sl = hessian_scratch(d, bases.0.natoms() as usize);
        let (bra, (aux_dev, aux_rec, aux_sph)) =
            records(d, bases, threshold, gpu, scratch, sl.base)?;
        let mut on = OnGpu {
            bra,
            aux_dev,
            aux_rec,
            aux_sph,
            dv: scratch.device(g, sl.dv),
            h: scratch.device(g, sl.h),
            g: scratch.device(g, sl.g),
            h_dv: Some(scratch.pinned(g, sl.h_dv)),
            h_h: Some(scratch.pinned(g, sl.h_h)),
            h_g: Some(scratch.pinned(g, sl.h_g)),
        };
        gpu.stream().zero(&mut on.h)?;
        gpu.stream().zero(&mut on.g)?;
        Ok(on)
    }
}

impl EriManager {
    /// The bytes of the explicit pass's resident scratch on each GPU,
    /// `(device, pinned)`, for a molecule of `n_atom` atoms: what the
    /// caller's `mem_budget` declares on every GPU of the run, at the start
    /// of its region of each kind, and hands [`Self::hessian`] the lease
    /// of. It holds the bra and aux records (the build's scratch, formed
    /// again), D (`n_ao²`), d, and the accumulators, `2 (3 n_atom)²` and
    /// `6 n_atom`, each with its host end.
    #[must_use]
    pub fn hessian_scratch(dims: &EriDims, n_atom: usize) -> (usize, usize) {
        let s = hessian_scratch(dims, n_atom);
        (s.base.device.bytes(), s.base.pinned.bytes())
    }

    /// The explicit pass: the three-center part of the DF-RHF Hessian's
    /// explicit term at the closed-shell density `D = 2 C Cᵀ`, the
    /// gradient's weight at the second-derivative integrals
    /// (`docs/hessian.md`, "The equations"),
    ///
    /// ```text
    /// Σ Γ d²(mn|P)/dR_x dR_y,    Γ_mnP = d_P D_mn − 2 Σ_ij c_P,ij C_mi C_nj
    /// ```
    ///
    /// with the fitted occupied pairs `c = M⁻¹ (C_iᵀ (mn|P) C_j)` the
    /// gradient pass left (`pairs`, `n_aux × n_occ²`, pair `(i, j)` the
    /// column `i + n_occ j`, as [`Self::gradient`] writes them at one
    /// factor) and `d = M⁻¹ Tᵀ vec D = 2 Σ_i c_ii`. `c` is C, `n_ao ×
    /// n_occ` column-major on gpu0. It has no first pass and no fit: it
    /// reads neither B nor L, only the pairs. `scratch` is the caller's
    /// lease, whose regions on every GPU start with
    /// [`Self::hessian_scratch`]'s bytes. It takes no lock: the GPU guards
    /// and the manager's come in `held`, as for [`Self::build_jk`]; `dims`
    /// and `bases` are the ones the manager was made and built for. It
    /// writes `into` and keeps nothing of the caller's.
    ///
    /// # The pass
    ///
    /// The gradient pass's second pass at the second-derivative kernel,
    /// cut as the gradient pass cuts it: aux batches of whole aux shells, at
    /// most the width the ERI buffer and its staging hold, never past
    /// [`Self::jk_width`], every GPU over its run of them, the `g`-th of
    /// `n` equal runs. [`Self::gradient_fits`] at one factor of `n_occ`
    /// columns asks of a plan whether a batch of one aux shell fits.
    ///
    /// 0. **The records**, formed again on every GPU's stream in its
    ///    scratch, the screen with them; gpu0's cut the batches. D is
    ///    formed on gpu0, and on several GPUs D and C cross from gpu0
    ///    through the host, as the gradient pass's do; d, summed on the
    ///    host from the pairs, goes up to every GPU.
    /// 1. **Each batch**: its rows of c up, Γ by gemms, spherical as built,
    ///    then `ssd2eri3`, one launch per class and aux momentum, adding
    ///    into the GPU's accumulator, or with `into.exchange` Γᴶ's and Γᴷ's
    ///    each into its own. With `into.gradient`, the same again at
    ///    `ssgeri3`.
    /// 2. **The sums.** Every GPU's accumulators come down and are summed
    ///    on the host in GPU order.
    ///
    /// **The screen.** The cells skip the shell pairs B's build dropped
    /// (the records' screen formed again at `[eri] schwarz_threshold`), as
    /// the gradient pass's do.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure. `Unsupported` when no
    /// batch of one aux shell fits the ERI buffer: raise `[eri]
    /// mem_per_gpu`.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock.
    #[allow(
        clippy::too_many_arguments,
        reason = "a manager's call, its inputs spelled out"
    )]
    #[allow(clippy::too_many_lines, reason = "the pass, step for step")]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        le!(1, n_occ) && le!(n_occ, dims.n_ao) && eq!(c.len(), dims.n_ao * n_occ),
        "C is n_ao × n_occ, n_occ at least 1 and at most n_ao"
    )]
    #[debug_requires(
        eq!(pairs.len(), dims.n_aux * n_occ * n_occ),
        "pairs holds n_aux rows of n_occ² pairs"
    )]
    #[debug_requires(
        eq!(into.three_center.len(), Kernel::Hessian.len(bases.0.natoms() as usize))
            && into.exchange.as_ref().is_none_or(|h| {
                h.len() == Kernel::Hessian.len(bases.0.natoms() as usize)
            })
            && into.gradient.as_ref().is_none_or(|g| {
                g.len() == Kernel::Gradient.len(bases.0.natoms() as usize)
            }),
        "each term is 3 n_atom × 3 n_atom, the gradient n_atom × 3"
    )]
    #[debug_requires(lt!(0, bases.0.natoms()), "a molecule of at least one atom")]
    #[track_caller]
    pub fn hessian(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: &Lease<'_>,
        (c, n_occ): (Part<'_, f64>, usize),
        pairs: &[f64],
        into: HessianInto<'_>,
    ) -> Status {
        let d = dims;
        let (n, q, o) = (d.n_ao, d.n_aux, n_occ);
        let n_atom = bases.0.natoms() as usize;
        let (hl, gl) = (Kernel::Hessian.len(n_atom), Kernel::Gradient.len(n_atom));
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();

        // The records on every GPU, and the accumulators zeroed.
        let threshold = self.threshold;
        let mut ons = fan_out(gpus.iter_mut().collect(), |gpu: &mut &mut GpuResources| {
            OnGpu::form(d, bases, threshold, gpu, scratch)
        })?;
        let st0 = &state[GPU0];
        let Some(p) = self.plan(
            d,
            bases,
            &ons[GPU0].bra,
            (&[o], n_gpus),
            (st0.buf.len(), st0.pinned.len()),
            into.exchange.is_some(),
        ) else {
            return Err(Error::unsupported(
                "[eri] mem_per_gpu: no Hessian batch of one aux shell fits the ERI buffer; \
                 raise it",
            ));
        };

        // D = 2 C Cᵀ on gpu0, then D and C to the other GPUs.
        let mut dm = scratch.device(GPU0, hessian_scratch(d, n_atom).dm);
        let (ni, oi) = (n as i32, o as i32);
        gpus[GPU0].gemm(
            OP_N, OP_T, ni, ni, oi, 2.0, &c, ni, &c, ni, 0.0, &mut dm, ni,
        )?;
        let coulomb = part(&dm, 0, n * n);
        let exchange: [ExchangeFactor<'_>; 1] = [(c, o, -1.0)];
        copy_out(&mut state, gpus[GPU0], &p.gl, coulomb, &exchange)?;

        // d = 2 Σ_i c_ii on the host, into every GPU's host end.
        for on in &mut ons {
            let h_dv = on.h_dv.as_mut().expect("d's host end is home");
            for (row, v) in h_dv.iter_mut().enumerate() {
                *v = 2.0 * (0..o).map(|i| pairs[q * (i + o * i) + row]).sum::<f64>();
            }
        }

        // The pass, every GPU over its run of the aux batches.
        let gradient_too = into.gradient.is_some();
        let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
            .zip(ons.iter_mut())
            .collect();
        fan_out(work, |((gpu, st), on)| {
            let g = gpu.gpu();
            let run = share(p.batches.len(), g, n_gpus);
            let copies = copies_of(g, st, &p.gl);
            let mine = inputs(&copies, coulomb, &exchange);
            explicit(&p, run, gpu, st, on, mine, pairs, gradient_too)
        })?;

        // The sums over the GPUs in GPU order, on the host.
        let mut ons = ons.into_iter();
        let mut on0 = ons.next().expect("at least one GPU");
        let (mut h_h, mut h_g) = (
            on0.h_h.take().expect("the accumulators' host end is home"),
            on0.h_g.take().expect("the accumulators' host end is home"),
        );
        for mut on in ons {
            let (h, g) = (
                on.h_h.take().expect("the accumulators' host end is home"),
                on.h_g.take().expect("the accumulators' host end is home"),
            );
            h_h.iter_mut().zip(h.iter()).for_each(|(s, x)| *s += x);
            h_g.iter_mut().zip(g.iter()).for_each(|(s, x)| *s += x);
        }
        let HessianInto {
            three_center,
            exchange: apart,
            gradient,
        } = into;
        three_center.copy_from_slice(&h_h[..hl]);
        if let Some(h_k) = apart {
            h_k.copy_from_slice(&h_h[hl..2 * hl]);
        }
        if let Some(gradient) = gradient {
            for (k, v) in gradient.iter_mut().enumerate() {
                *v = h_g[k] + h_g[gl + k];
            }
        }
        Ok(())
    }
}

/// The explicit pass on one GPU, over its `run` of the aux batches: d up
/// from its host end, then [`three_center`] at `ssd2eri3` into `on.h`, and
/// with `gradient_too` at `ssgeri3` into `on.g`; at the end the
/// accumulators down into their host ends.
#[allow(clippy::too_many_arguments, reason = "a GPU's share of the call")]
fn explicit(
    p: &Plan<'_>,
    run: Range<usize>,
    gpu: &mut GpuResources,
    st: &mut GpuState,
    on: &mut OnGpu<'_>,
    mine: (Part<'_, f64>, Vec<ExchangeFactor<'_>>),
    pairs: &[f64],
    gradient_too: bool,
) -> Status {
    let OnGpu {
        bra,
        aux_dev,
        aux_rec,
        aux_sph,
        dv,
        h,
        g,
        h_dv,
        h_h,
        h_g,
    } = on;
    // d up on the ring stream, behind the records.
    {
        let ring: &ForkStream = &st.ring[0];
        ring.fork_from(gpu.stream())?;
        let d_up = (ring.stream()).upload(&mut *dv, h_dv.take().expect("d's host end is home"))?;
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        *h_dv = Some(ring_wait!(d_up)?);
    }
    let records = (&*bra, (&*aux_dev, &aux_rec[..], &aux_sph[..]));
    three_center(
        p,
        run.clone(),
        gpu,
        st,
        records,
        (&*dv, mine.clone(), pairs),
        (Kernel::Hessian, h),
    )?;
    if gradient_too {
        three_center(
            p,
            run,
            gpu,
            st,
            records,
            (&*dv, mine, pairs),
            (Kernel::Gradient, g),
        )?;
    }
    // The accumulators down on the ring stream behind every launch, one
    // wait.
    let ring: &ForkStream = &st.ring[0];
    let up = ring.stream();
    ring.fork_from(gpu.stream())?;
    let downs = up
        .download(h_h.take().expect("the accumulators' host end is home"), &*h)?
        .join(up.download(h_g.take().expect("the accumulators' host end is home"), &*g)?)?;
    let (h_home, g_home) = ring_wait!(downs)?;
    (*h_h, *h_g) = (Some(h_home), Some(g_home));
    ring.record_join()?;
    ring.join_into(gpu.stream())
}
