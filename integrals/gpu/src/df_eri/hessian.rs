//! The Hessian's passes across every GPU: [`EriManager::hessian`], the
//! explicit pass, `Σ Γ d²(mn|P)/dR_x dR_y` at the gradient's Γ, and the
//! cross terms over the fit, Gram matrices of `L⁻¹ R^x`
//! (`docs/hessian.md`, "The passes", items 1 and 2).

use std::ops::Range;
use std::sync::{Mutex, PoisonError};

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Status};
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::{
    DeviceBuf, DeviceScratch, Lease, LockId, ManagerId, PinnedScratch, Span,
};
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, Part, part, part_mut, wwr_blas_diag_type,
    wwr_blas_fill_mode, wwr_blas_operation, wwr_blas_side_mode,
};
use fb_core_gpu::flow::{Held, fan_out};

use super::fragments::broadcast;
use super::gradient::{
    ExchangeFactor, Kernel, Plan, copies_of, copy_out, inputs, records, three_center,
};
use super::jk_derivative::{CELL_FIELDS, atom_blocks, block_sizes, derivative_block, kept_pairs};
use super::layout::{Regions, ScratchLayout, scratch_layout, share, widest};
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
    /// The cross terms over the fit: given `M¹` on gpu0,
    /// `3 n_aux²`, `∂(P|Q)/∂A_k` with A the centre of P at
    /// `k n_aux² + P + n_aux Q` (`fb_integrals_host`'s
    /// `metric_derivative_into`), Coulomb's `g^xᵀ M⁻¹ g^y` and exchange's
    /// `−2 Σ_ij R^xᵀ_ij M⁻¹ R^y_ij`, in that order, each laid out as
    /// `three_center`.
    pub cross: Option<(Part<'a, f64>, [&'a mut [f64]; 2])>,
}

/// The explicit pass's resident scratch on each GPU, in the caller's
/// lease: the records the build's scratch holds (`scratch_layout`), then D
/// (read on gpu0 alone), d, the accumulators, the Hessian's two terms and
/// the gradient's two, and the cross terms' two Gram blocks, each but D
/// with its host end.
struct HessianScratch {
    base: ScratchLayout,
    dm: Span<f64>,
    dv: Span<f64>,
    h: Span<f64>,
    g: Span<f64>,
    gram: Span<f64>,
    h_dv: Span<f64>,
    h_h: Span<f64>,
    h_g: Span<f64>,
    h_gram: Span<f64>,
}

fn hessian_scratch(d: &EriDims, n_atom: usize) -> HessianScratch {
    let mut base = scratch_layout(d);
    let (n2, q) = (d.n_ao * d.n_ao, d.n_aux);
    let (hl, gl) = (
        2 * Kernel::Hessian.len(n_atom),
        2 * Kernel::Gradient.len(n_atom),
    );
    let (dm, dv, h, g, gram) = (
        base.device.span(n2),
        base.device.span(q),
        base.device.span(hl),
        base.device.span(gl),
        base.device.span(hl),
    );
    let (h_dv, h_h, h_g, h_gram) = (
        base.pinned.span(q),
        base.pinned.span(hl),
        base.pinned.span(gl),
        base.pinned.span(hl),
    );
    HessianScratch {
        base,
        dm,
        dv,
        h,
        g,
        gram,
        h_dv,
        h_h,
        h_g,
        h_gram,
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
    gram: DeviceScratch<'s, f64>,
    h_dv: Option<PinnedScratch<'s, f64>>,
    h_h: Option<PinnedScratch<'s, f64>>,
    h_g: Option<PinnedScratch<'s, f64>>,
    h_gram: Option<PinnedScratch<'s, f64>>,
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
            gram: scratch.device(g, sl.gram),
            h_dv: Some(scratch.pinned(g, sl.h_dv)),
            h_h: Some(scratch.pinned(g, sl.h_h)),
            h_g: Some(scratch.pinned(g, sl.h_g)),
            h_gram: Some(scratch.pinned(g, sl.h_gram)),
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
    /// again), D (`n_ao²`), d, the accumulators, `2 (3 n_atom)²` and
    /// `6 n_atom`, and the cross terms' Gram blocks, `2 (3 n_atom)²`, each
    /// with its host end.
    #[must_use]
    pub fn hessian_scratch(dims: &EriDims, n_atom: usize) -> (usize, usize) {
        let s = hessian_scratch(dims, n_atom);
        (s.base.device.bytes(), s.base.pinned.bytes())
    }

    /// The `(device, pinned)` bytes of [`Self::hessian`]'s cross terms at
    /// `slots` atom blocks, at `n_occ` occupied orbitals and every shell
    /// pair of `dims` kept: what a plan that asks for them hands
    /// [`Self::new`] as its `least`, so the ERI buffer and its staging hold
    /// them. Two slots, or one for a molecule of one atom, are the least a
    /// call runs with (two batches of one atom); `n_atom` slots take every
    /// atom's block in one walk. It holds them on any number of GPUs: with
    /// room for C and `M¹`, which a GPU past gpu0 holds copies of.
    #[must_use]
    pub fn hessian_least(
        dims: &EriDims,
        aux: &BasisSet,
        n_occ: usize,
        slots: usize,
    ) -> (usize, usize) {
        let kept: Vec<usize> = dims.classes.iter().map(|c| c.n_pair).collect();
        let (nb, cells, h_cells) = block_sizes(aux, &kept);
        let l = cross_layout(dims, (n_occ, slots, nb), (cells, h_cells));
        (l.r.bytes(), l.p.bytes())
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
    /// reads the pairs, not B, and L only for the cross terms. `scratch` is the caller's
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
    /// 3. **The cross terms**, with `into.cross` (`docs/hessian.md`, "The
    ///    passes", item 2): Gram matrices of `r^x = L⁻¹ R^x`, each
    ///    `n_aux × n_occ²`, and of `t^x = L⁻¹ g^x = 2 Σ_i r^x_ii`, with
    ///    `R^x_ij = T^x_ij − M^x c_ij` and `T^x_ij = C_iᵀ (∂(mn|P)/∂x) C_j`.
    ///    An **atom block** is r and t for the three coordinates of one
    ///    atom A, a **slot** of the ERI buffer. A walk over the aux atoms
    ///    builds a batch of them: for aux atom B, `ssxeri3`'s block
    ///    `X = (∇_k m n|P)` of B's functions, and on B's rows, with
    ///    `Y_ij = Σ_{m on A, n} C_mi C_nj X_mn,P` and Z the same over every
    ///    m, `T^x_ij = −(Y_ij + Y_ji) + [P on A] (Z_ij + Z_ji)`. After the
    ///    walk `M^x c` is subtracted through `M¹`, one trsm by L covers the
    ///    batch, and the Gram blocks `−2 r_aᵀ r_b` (exchange) and `t_aᵀ t_b`
    ///    (Coulomb) of a pair of batches come down. Every atom's block is in
    ///    one walk when the ERI buffer holds them; else it is cut into two
    ///    batches of slots, at the least one atom each, and each pair of
    ///    batches walks again for the second. [`Self::hessian_least`] is
    ///    the `least` a plan hands [`Self::new`] for a number of slots.
    ///    The pairs of batches are independent, so every GPU takes its
    ///    share of them, in order, building against its own L, with C and
    ///    `M¹` crossing from gpu0 through the host on several GPUs; each
    ///    element of a term is one pair's, added on the host.
    ///
    /// The cross terms read the manager's L and the pairs, not B; with the
    /// three-center term `Σ Γ d²(mn|P)` and the host's `Σ W d²(P|Q)` at
    /// the gradient's W they are the explicit part's two-electron terms.
    ///
    /// **The screen.** The cells skip the shell pairs B's build dropped
    /// (the records' screen formed again at `[eri] schwarz_threshold`), as
    /// the gradient pass's do.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure. `Unsupported` when no
    /// batch of one aux shell fits the ERI buffer, or with `into.cross`
    /// when it holds no two slots (one for one atom): raise `[eri]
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
            })
            && into.cross.as_ref().is_none_or(|(_, [j, k])| {
                j.len() == Kernel::Hessian.len(bases.0.natoms() as usize)
                    && k.len() == Kernel::Hessian.len(bases.0.natoms() as usize)
            }),
        "each term is 3 n_atom × 3 n_atom, the gradient n_atom × 3"
    )]
    #[debug_requires(
        into.cross.as_ref().is_none_or(|(m1, _)| m1.len() == 3 * dims.n_aux * dims.n_aux),
        "M¹ is 3 n_aux²"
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
        drop(p);

        // The cross terms, every GPU over its share of the pairs of batches.
        let HessianInto {
            three_center,
            exchange: apart,
            gradient,
            cross,
        } = into;
        if let Some((m1, terms)) = cross {
            cross_terms(
                d,
                bases,
                (&mut gpus, &mut state, &self.l),
                &mut ons,
                (c, o),
                pairs,
                m1,
                terms,
            )?;
        }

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
        ..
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

/// The ERI buffer and its staging during the cross terms, at `slots` atom
/// blocks with `n_occ` occupied orbitals, the largest aux atom `nb`
/// functions, the largest launch `cells` cells and a block's cells
/// `h_cells` bytes: a vector of twos (`n_occ`), the fitted pairs c
/// (`n_aux n_occ²`, as the host's), one aux atom's X (`3 n_ao² nb`), its
/// half-transforms W and V (`n_ao nb n_occ` each), the cells of the largest
/// launch, then the slots, each an atom block's r (`3 n_aux n_occ²`), and
/// their t (`3 n_aux` each); on a GPU past gpu0, its copies of C and M¹.
/// Pinned: the twos, one column of the pairs (`n_aux n_occ`), a block's
/// cells, and the host end of C and M¹ crossing from gpu0.
struct CrossLayout {
    r: Regions,
    p: Regions,
    twos: usize,
    cf: usize,
    x: usize,
    w: usize,
    v: usize,
    cells: usize,
    blocks: usize,
    t: usize,
    cc: usize,
    m1: usize,
    h_twos: usize,
    h_pairs: usize,
    h_cells: usize,
    h_x: usize,
}

fn cross_layout(
    d: &EriDims,
    (n_occ, slots, nb): (usize, usize, usize),
    (cells, h_cells): (usize, usize),
) -> CrossLayout {
    let (n, q, oo) = (d.n_ao, d.n_aux, n_occ * n_occ);
    let (mut r, mut p) = (Regions::default(), Regions::default());
    CrossLayout {
        twos: r.add::<f64>(n_occ),
        cf: r.add::<f64>(q * oo),
        x: r.add::<f64>(3 * n * n * nb),
        w: r.add::<f64>(n * nb * n_occ),
        v: r.add::<f64>(n * nb * n_occ),
        cells: r.add::<i32>(CELL_FIELDS * cells),
        blocks: r.add::<f64>(slots * 3 * q * oo),
        t: r.add::<f64>(slots * 3 * q),
        cc: r.add::<f64>(n * n_occ),
        m1: r.add::<f64>(3 * q * q),
        h_twos: p.add::<f64>(n_occ),
        h_pairs: p.add::<f64>(q * n_occ),
        h_cells: p.add::<u8>(h_cells),
        h_x: p.add::<f64>((n * n_occ).max(3 * q * q)),
        r,
        p,
    }
}

/// The cross terms' batches in an ERI buffer of `room` `(device, pinned)`
/// bytes, at `n_occ` occupied orbitals and `sizes` ([`block_sizes`]) over
/// `n_atom` atoms: `(atoms a batch, slots carved)`, every atom in one
/// batch when their slots fit, else two batches of half the slots that
/// fit; `None` when no two slots fit (one for one atom), or a BLAS or
/// kernel extent of them passes an i32.
fn cross_batches(
    d: &EriDims,
    (n_occ, sizes): (usize, (usize, usize, usize)),
    room: (usize, usize),
    n_atom: usize,
) -> Option<(usize, usize)> {
    let (nb, cells, h_cells) = sizes;
    let (q, oo, max) = (d.n_aux, n_occ * n_occ, i32::MAX as usize);
    let fits = |slots: usize| {
        let l = cross_layout(d, (n_occ, slots, nb), (cells, h_cells));
        [
            q * oo,
            3 * slots * oo,
            3 * d.n_ao * d.n_ao * nb,
            q * (n_occ + 1),
        ]
        .iter()
        .all(|&e| e <= max)
            && l.r.bytes() <= room.0
            && l.p.bytes() <= room.1
    };
    let least = n_atom.min(2);
    if !fits(least) {
        return None;
    }
    let slots = widest(least, n_atom, &fits);
    if slots >= n_atom {
        Some((n_atom, n_atom))
    } else {
        Some((slots / 2, 2 * (slots / 2)))
    }
}

/// The cross terms ([`EriManager::hessian`]'s step 3), into `[coulomb,
/// exchange]` on the host, each zeroed first: the batches cut from gpu0's
/// ERI buffer, on several GPUs C and M¹ to the others through the host,
/// then every GPU over its share of the pairs of batches ([`cross_pairs`]).
#[allow(clippy::too_many_arguments, reason = "the cross terms' inputs")]
fn cross_terms(
    d: &EriDims,
    (basis, aux): (&BasisSet, &BasisSet),
    (gpus, state, ls): (&mut [&mut GpuResources], &mut [GpuState], &[DeviceBuf<f64>]),
    ons: &mut [OnGpu<'_>],
    (c, o): (Part<'_, f64>, usize),
    pairs: &[f64],
    m1: Part<'_, f64>,
    [coulomb, exchange]: [&mut [f64]; 2],
) -> Status {
    let (q, n_atom) = (d.n_aux, basis.natoms() as usize);
    let kept = kept_pairs(d, basis, &ons[GPU0].bra);
    let n_kept: Vec<usize> = kept.iter().map(Vec::len).collect();
    let sizes = block_sizes(aux, &n_kept);
    let room = (state[GPU0].buf.len(), state[GPU0].pinned.len());
    let Some((per_batch, slots)) = cross_batches(d, (o, sizes), room, n_atom) else {
        return Err(Error::unsupported(
            "[eri] mem_per_gpu: no two atom blocks of the Hessian's cross terms fit the ERI \
             buffer; raise it, and make the manager with EriManager::hessian_least",
        ));
    };
    let l = cross_layout(d, (o, slots, sizes.0), (sizes.1, sizes.2));
    if gpus.len() > 1 {
        for (gpu, st) in gpus.iter().zip(state.iter()) {
            st.ring[0].fork_from(gpu.stream())?;
        }
        let (n, m) = (d.n_ao * o, 3 * q * q);
        let (to_c, to_m1) = (l.r.span(l.cc, n), l.r.span(l.m1, m));
        broadcast(state, &c, &to_c, &l.p.span(l.h_x, n))?;
        broadcast(state, &m1, &to_m1, &l.p.span(l.h_x, m))?;
    }
    // Each pair of batches: A's atoms against B's, B's the same batch or
    // an earlier one.
    let mut all = Vec::new();
    for first_a in (0..n_atom).step_by(per_batch) {
        all.extend(
            std::iter::once(first_a)
                .chain((0..first_a).step_by(per_batch))
                .map(|b| (first_a, b)),
        );
    }
    coulomb.fill(0.0);
    exchange.fill(0.0);
    let into = Mutex::new([coulomb, exchange]);
    let n_gpus = gpus.len();
    let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
        .zip(ls.iter())
        .zip(ons.iter_mut())
        .collect();
    let plan = CrossPlan {
        l: &l,
        per_batch,
        slots,
        sizes,
        kept: &kept,
        n_kept: &n_kept,
    };
    fan_out(work, |(((gpu, st), l_fac), on)| {
        let g = gpu.gpu();
        let mine = &all[share(all.len(), g, n_gpus)];
        cross_pairs(
            d,
            (basis, aux),
            (gpu, st, l_fac),
            on,
            (c, o),
            pairs,
            m1,
            &plan,
            mine,
            &into,
        )
    })?;
    Ok(())
}

/// What every GPU's share of the cross terms reads of their cut: the
/// layout, the atoms a batch and the slots carved, [`block_sizes`] and
/// the kept pairs.
struct CrossPlan<'p> {
    l: &'p CrossLayout,
    per_batch: usize,
    slots: usize,
    sizes: (usize, usize, usize),
    kept: &'p [Vec<[i32; 4]>],
    n_kept: &'p [usize],
}

/// One GPU's pairs of batches `mine` (`(first atom of A, first atom of
/// B)`, B no later than A), its C and M¹ gpu0's or its copies: the pairs
/// and twos up, then for each pair A's blocks built in the first slots
/// when they are not there already and B's in the second batch's when it
/// is not A, and their Gram blocks added into `into` on the host.
#[allow(clippy::too_many_arguments, reason = "the cross terms' inputs")]
#[allow(clippy::too_many_lines, reason = "the walk, step for step")]
fn cross_pairs(
    d: &EriDims,
    (basis, aux): (&BasisSet, &BasisSet),
    (gpu, st, l_fac): (&mut GpuResources, &mut GpuState, &DeviceBuf<f64>),
    on: &mut OnGpu<'_>,
    (c, o): (Part<'_, f64>, usize),
    pairs: &[f64],
    m1: Part<'_, f64>,
    plan: &CrossPlan<'_>,
    mine: &[(usize, usize)],
    into: &Mutex<[&mut [f64]; 2]>,
) -> Status {
    let (n, q) = (d.n_ao, d.n_aux);
    let (n2, oo, n_atom) = (n * n, o * o, basis.natoms() as usize);
    let n3 = 3 * n_atom;
    let CrossPlan {
        l,
        per_batch,
        slots,
        sizes,
        kept,
        n_kept,
    } = *plan;
    let ring: &ForkStream = &st.ring[0];
    let (buf, pinned) = (&mut st.buf, &mut st.pinned);
    let (cc, m1c) = (
        buf.tenant(&l.r.span::<f64>(l.cc, n * o)),
        buf.tenant(&l.r.span::<f64>(l.m1, 3 * q * q)),
    );
    let (c, m1) = if gpu.gpu() == GPU0 {
        (c, m1)
    } else {
        (part(&cc, 0, n * o), part(&m1c, 0, 3 * q * q))
    };
    let mut twos = buf.tenant(&l.r.span::<f64>(l.twos, o));
    let mut cf = buf.tenant(&l.r.span::<f64>(l.cf, q * oo));
    let mut x = buf.tenant(&l.r.span::<f64>(l.x, 3 * n2 * sizes.0));
    let mut w = buf.tenant(&l.r.span::<f64>(l.w, n * sizes.0 * o));
    let mut v = buf.tenant(&l.r.span::<f64>(l.v, n * sizes.0 * o));
    let mut cells_dev = buf.tenant(&l.r.span::<i32>(l.cells, CELL_FIELDS * sizes.1));
    let block = 3 * q * oo;
    let mut r = buf.tenant(&l.r.span::<f64>(l.blocks, slots * block));
    let mut t = buf.tenant(&l.r.span::<f64>(l.t, slots * 3 * q));
    let (left, lower, non_unit) = (
        wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT,
        wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER,
        wwr_blas_diag_type::WWR_BLAS_DIAG_NON_UNIT,
    );
    let (ni, qi, oi, ooi) = (n as i32, q as i32, o as i32, oo as i32);
    let (nbo, qo) = (|nb: usize| (nb * o) as i64, (q * o) as i64);

    // The twos and the pairs up on the ring stream, a column of pairs at a
    // time, behind the GPU's work so far.
    ring.fork_from(gpu.stream())?;
    let up = ring.stream();
    let mut h_twos = pinned.tenant(&l.p.span::<f64>(l.h_twos, o));
    h_twos.fill(2.0);
    let twos_up = up.upload(&mut twos, h_twos)?;
    let mut h_col = pinned.tenant(&l.p.span::<f64>(l.h_pairs, q * o));
    for j in 0..o {
        h_col.copy_from_slice(&pairs[q * o * j..][..q * o]);
        let col_up = up.upload(&mut part_mut(&mut cf, q * o * j, q * o), h_col)?;
        h_col = ring_wait!(col_up)?;
    }
    drop(ring_wait!(twos_up)?);
    ring.record_join()?;
    ring.join_into(gpu.stream())?;

    let blocks = atom_blocks(aux);
    let orbital: Vec<Range<usize>> = atom_blocks(basis).into_iter().map(|(_, f)| f).collect();
    // A's blocks in the first slots, built once for a run of pairs with
    // the same A; B's in the second batch's when B is not A.
    let mut built = None;
    for &(first_a, first_b) in mine {
        let count_a = per_batch.min(n_atom - first_a);
        let (count_b, slot) = if first_b == first_a {
            (count_a, 0)
        } else {
            (per_batch, per_batch)
        };
        let a_too = (built != Some(first_a)).then_some((first_a, count_a, 0));
        let b_too = (first_b != first_a).then_some((first_b, count_b, slot));
        for (first_b, count_b, slot) in a_too.into_iter().chain(b_too) {
            // The batch's blocks: T^x over the walk, then − M^x c, L⁻¹,
            // and t = 2 Σ_i r_ii.
            let at = slot * block;
            gpu.stream()
                .zero(&mut part_mut(&mut r, at, count_b * block))?;
            let run = first_b..first_b + count_b;
            for (block_atom, (shells, funcs)) in blocks.iter().enumerate() {
                let nb = funcs.len();
                if nb == 0 {
                    continue;
                }
                let (p0, nbi) = (funcs.start, nb as i32);
                derivative_block(
                    gpu,
                    ring,
                    (d, aux, kept, n_kept),
                    (&on.bra, &on.aux_dev, &on.aux_rec, &on.aux_sph),
                    (shells, funcs),
                    (pinned, &l.p, l.h_cells),
                    &mut cells_dev,
                    &mut x,
                )?;
                for k in 0..3 {
                    let xk = part(&x, k * n2 * nb, n2 * nb);
                    // W[m](P, j) = Σ_n X[m][n][P] C_nj, at P + nb (j + o m).
                    gpu.gemm_strided_batched(
                        OP_N,
                        OP_N,
                        nbi,
                        oi,
                        ni,
                        1.0,
                        &xk,
                        nbi,
                        (nb * n) as i64,
                        &c,
                        ni,
                        0,
                        0.0,
                        &mut w,
                        nbi,
                        nbo(nb),
                        ni,
                    )?;
                    for a in run.clone() {
                        let ma = &orbital[a];
                        let own = a == block_atom;
                        if ma.is_empty() && !own {
                            continue;
                        }
                        let slab = at + (3 * (a - first_b) + k) * q * oo + p0;
                        let mut out = part_mut(&mut r, slab, q * oo - p0);
                        let (m0, wa) = (ma.start, ma.len() as i32);
                        let ca = part(&c, m0, n * o - m0);
                        if wa > 0 {
                            // −Y_ij at pair (i, j): Σ_{m on A} C_mi W[m](P, j).
                            gpu.gemm_strided_batched(
                                OP_N,
                                OP_N,
                                nbi,
                                oi,
                                wa,
                                -1.0,
                                &part(&w, nb * o * m0, nb * o * (n - m0)),
                                nbi * oi,
                                nb as i64,
                                &ca,
                                ni,
                                0,
                                1.0,
                                &mut out,
                                qi,
                                qo,
                                oi,
                            )?;
                            // V[n](P, j) = −Σ_{m on A} X[m][n][P] C_mj.
                            gpu.gemm_strided_batched(
                                OP_N,
                                OP_N,
                                nbi,
                                oi,
                                wa,
                                -1.0,
                                &part(&xk, nb * n * m0, nb * n * (n - m0)),
                                nbi * ni,
                                nb as i64,
                                &ca,
                                ni,
                                0,
                                0.0,
                                &mut v,
                                nbi,
                                nbo(nb),
                                ni,
                            )?;
                        }
                        if own {
                            // [P on A]: +Z_ij, and V += Σ_m X[m][n][P] C_mj.
                            gpu.gemm_strided_batched(
                                OP_N,
                                OP_N,
                                nbi,
                                oi,
                                ni,
                                1.0,
                                &w,
                                nbi * oi,
                                nb as i64,
                                &c,
                                ni,
                                0,
                                1.0,
                                &mut out,
                                qi,
                                qo,
                                oi,
                            )?;
                            gpu.gemm_strided_batched(
                                OP_N,
                                OP_N,
                                nbi,
                                oi,
                                ni,
                                1.0,
                                &xk,
                                nbi * ni,
                                nb as i64,
                                &c,
                                ni,
                                0,
                                if wa > 0 { 1.0 } else { 0.0 },
                                &mut v,
                                nbi,
                                nbo(nb),
                                ni,
                            )?;
                        }
                        // The (j, i) half at pair (i, j): Σ_n V[n](P, j) C_ni.
                        gpu.gemm_strided_batched(
                            OP_N,
                            OP_N,
                            nbi,
                            oi,
                            ni,
                            1.0,
                            &v,
                            nbi * oi,
                            nb as i64,
                            &c,
                            ni,
                            0,
                            1.0,
                            &mut out,
                            qi,
                            qo,
                            oi,
                        )?;
                    }
                }
            }
            // − M^x c: M¹[k]'s rows on A against c, and their transpose
            // against c's rows on A.
            for a in run.clone() {
                let pa = &blocks[a].1;
                if pa.is_empty() {
                    continue;
                }
                let qai = pa.len() as i32;
                let cs = part(&cf, pa.start, q * oo - pa.start);
                for k in 0..3 {
                    let slab = at + (3 * (a - first_b) + k) * q * oo;
                    let m1k = part(&m1, k * q * q + pa.start, q * q - pa.start);
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        qai,
                        ooi,
                        qi,
                        -1.0,
                        &m1k,
                        qi,
                        &cf,
                        qi,
                        1.0,
                        &mut part_mut(&mut r, slab + pa.start, q * oo - pa.start),
                        qi,
                    )?;
                    gpu.gemm(
                        OP_T,
                        OP_N,
                        qi,
                        ooi,
                        qai,
                        -1.0,
                        &m1k,
                        qi,
                        &cs,
                        qi,
                        1.0,
                        &mut part_mut(&mut r, slab, q * oo),
                        qi,
                    )?;
                }
            }
            gpu.trsm(
                left,
                lower,
                OP_N,
                non_unit,
                qi,
                (3 * count_b * oo) as i32,
                1.0,
                l_fac,
                qi,
                &mut part_mut(&mut r, at, count_b * block),
                qi,
            )?;
            for xl in 0..3 * count_b {
                gpu.gemv(
                    OP_N,
                    qi,
                    oi,
                    1.0,
                    &part(&r, at + xl * q * oo, q * oo),
                    qi * (oi + 1),
                    &twos,
                    0.0,
                    &mut part_mut(&mut t, (3 * slot + xl) * q, q),
                )?;
            }
        }
        built = Some(first_a);
        let at = slot * block;
        // The Gram blocks, −2 r_aᵀ r_b and t_aᵀ t_b, down on the ring
        // stream and added on the host, both orders.
        let (rows, cols) = (3 * count_a, 3 * count_b);
        let (ri, ci) = (rows as i32, cols as i32);
        gpu.gemm(
            OP_T,
            OP_N,
            ri,
            ci,
            (q * oo) as i32,
            -2.0,
            &part(&r, 0, count_a * block),
            (q * oo) as i32,
            &part(&r, at, count_b * block),
            (q * oo) as i32,
            0.0,
            &mut part_mut(&mut on.gram, 0, rows * cols),
            ri,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            ri,
            ci,
            qi,
            1.0,
            &part(&t, 0, rows * q),
            qi,
            &part(&t, 3 * slot * q, cols * q),
            qi,
            0.0,
            &mut part_mut(&mut on.gram, rows * cols, rows * cols),
            ri,
        )?;
        ring.fork_from(gpu.stream())?;
        let h_gram = on.h_gram.take().expect("the Gram blocks' host end is home");
        let down = ring
            .stream()
            .download(h_gram, &part(&on.gram, 0, 2 * rows * cols))?;
        let h_gram = ring_wait!(down)?;
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        let mut terms = into.lock().unwrap_or_else(PoisonError::into_inner);
        let [coulomb, exchange] = &mut *terms;
        for col in 0..cols {
            for row in 0..rows {
                let (xa, xb) = (3 * first_a + row, 3 * first_b + col);
                let from = row + rows * col;
                let (k, j) = (h_gram[from], h_gram[rows * cols + from]);
                exchange[xa * n3 + xb] += k;
                coulomb[xa * n3 + xb] += j;
                if first_a != first_b {
                    exchange[xb * n3 + xa] += k;
                    coulomb[xb * n3 + xa] += j;
                }
            }
        }
        drop(terms);
        on.h_gram = Some(h_gram);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    //! The cross terms' batches against their ERI buffer (host arithmetic,
    //! no device).

    use super::*;

    /// Water in cc-pVDZ with cc-pVDZ-JKFIT: its dimensions and aux basis.
    fn water() -> (EriDims, BasisSet) {
        let xyz = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/h2o.xyz");
        let molecule = fb_io::xyz::read_xyz(&xyz, 0, 1).unwrap();
        let basis = fb_io::basis::resolve_basis("cc-pvdz")
            .unwrap()
            .primitive_normalized()
            .place(&molecule)
            .unwrap();
        let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
            .unwrap()
            .primitive_normalized()
            .place(&molecule)
            .unwrap();
        (EriDims::count(&basis, Some(&aux)), aux)
    }

    /// [`EriManager::hessian_least`] at two slots holds two batches of one
    /// atom, at three every atom in one walk, and a byte less than two
    /// slots, of either kind, is refused (the call's `Unsupported`).
    #[test]
    fn the_least_holds_two_slots_and_a_byte_less_is_refused() {
        let (d, aux) = &water();
        let (o, n_atom) = (5, 3);
        let kept: Vec<usize> = d.classes.iter().map(|c| c.n_pair).collect();
        let sizes = block_sizes(aux, &kept);
        let two = EriManager::hessian_least(d, aux, o, 2);
        let three = EriManager::hessian_least(d, aux, o, 3);
        let batches = |room| cross_batches(d, (o, sizes), room, n_atom);
        assert_eq!(batches(two), Some((1, 2)));
        assert_eq!(batches(three), Some((3, 3)));
        assert_eq!(batches((two.0 - 1, two.1)), None);
        assert_eq!(batches((two.0, two.1 - 1)), None);
    }
}
