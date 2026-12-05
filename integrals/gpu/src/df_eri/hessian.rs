//! The Hessian's passes across every GPU: [`EriManager::hessian`], the
//! explicit pass, `Σ Γ d²(mn|P)/dR_x dR_y` at the Γ of a caller's store
//! and Coulomb pairs, the gradient's, and the cross terms over the fit,
//! Gram matrices of `L⁻¹ R^x` (`docs/hessian.md`, "The passes", items 1
//! and 2).

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Status};
use fb_core::{eq, lt};
use fb_core_gpu::budget::{
    DeviceBuf, DeviceScratch, Lease, LockId, ManagerId, PinnedScratch, Span,
};
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, Part, part, part_mut, wwr_blas_diag_type,
    wwr_blas_fill_mode, wwr_blas_operation, wwr_blas_side_mode,
};
use fb_core_gpu::flow::{Held, fan_out};

use super::fragments::{Fragment, broadcast, reduce};
use super::gradient::{
    CoulombPair, Kernel, Plan, Store, copies_of, copy_parts, records, three_center,
};
use super::jk_derivative::{
    CELL_FIELDS, Sizing, atom_blocks, block_sizes, bra_work, derivative_block, kept_pairs,
};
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
/// lease: the records the build's scratch holds (`scratch_layout`), then
/// each Coulomb pair's fitted vector, the accumulators, the Hessian's two
/// terms and the gradient's two, and the cross terms' two Gram matrices,
/// each with its host end, and their Coulomb vectors summed over the GPUs
/// (read on gpu0 alone).
struct HessianScratch {
    base: ScratchLayout,
    dv: Span<f64>,
    h: Span<f64>,
    g: Span<f64>,
    gram: Span<f64>,
    t: Span<f64>,
    h_dv: Span<f64>,
    h_h: Span<f64>,
    h_g: Span<f64>,
    h_gram: Span<f64>,
}

fn hessian_scratch(d: &EriDims, n_atom: usize, pairs: usize) -> HessianScratch {
    let mut base = scratch_layout(d);
    let q = d.n_aux;
    let (hl, gl) = (
        2 * Kernel::Hessian.len(n_atom),
        2 * Kernel::Gradient.len(n_atom),
    );
    let (dv, h, g, gram, t) = (
        base.device.span(pairs * q),
        base.device.span(hl),
        base.device.span(gl),
        base.device.span(hl),
        base.device.span(3 * n_atom * q),
    );
    let (h_dv, h_h, h_g, h_gram) = (
        base.pinned.span(pairs * q),
        base.pinned.span(hl),
        base.pinned.span(gl),
        base.pinned.span(hl),
    );
    HessianScratch {
        base,
        dv,
        h,
        g,
        gram,
        t,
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
    t: DeviceScratch<'s, f64>,
    h_dv: Option<PinnedScratch<'s, f64>>,
    h_h: Option<PinnedScratch<'s, f64>>,
    h_g: Option<PinnedScratch<'s, f64>>,
    h_gram: Option<PinnedScratch<'s, f64>>,
}

impl<'s> OnGpu<'s> {
    /// GPU `g`'s records and scratch, on its stream, in `sl`'s spans of
    /// `scratch`: its accumulators zeroed, and each of `coulomb`'s fitted
    /// vectors in the host end they go up from.
    fn form(
        d: &EriDims,
        bases: (&BasisSet, &BasisSet),
        threshold: f64,
        gpu: &GpuResources,
        scratch: &'s Lease<'_>,
        coulomb: &[CoulombPair<'_>],
    ) -> fb_core::error_handling::Result<Self> {
        let g = gpu.gpu();
        let sl = hessian_scratch(d, bases.0.natoms() as usize, coulomb.len());
        let (bra, (aux_dev, aux_rec, aux_sph)) =
            records(d, bases, threshold, gpu, scratch, sl.base)?;
        let mut h_dv = scratch.pinned(g, sl.h_dv);
        for (to, (from, _)) in h_dv.chunks_mut(d.n_aux).zip(coulomb) {
            to.copy_from_slice(from);
        }
        let mut on = OnGpu {
            bra,
            aux_dev,
            aux_rec,
            aux_sph,
            dv: scratch.device(g, sl.dv),
            h: scratch.device(g, sl.h),
            g: scratch.device(g, sl.g),
            gram: scratch.device(g, sl.gram),
            t: scratch.device(g, sl.t),
            h_dv: Some(h_dv),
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
    /// `(device, pinned)`, for a molecule of `n_atom` atoms and `pairs`
    /// Coulomb pairs: what the caller's `mem_budget` declares on every GPU
    /// of the run, at the start of its region of each kind, and hands
    /// [`Self::hessian`] the lease of. It holds the bra and aux records
    /// (the build's scratch, formed again), each pair's fitted vector, the
    /// accumulators, `2 (3 n_atom)²` and `6 n_atom`, and the cross terms'
    /// Gram matrices, `2 (3 n_atom)²`, each with its host end, and their
    /// Coulomb vectors summed, `3 n_atom n_aux`: nothing that grows with
    /// the store's k columns, whose rows are tenants of the ERI buffer, as
    /// [`Self::three_center_scratch`]'s are.
    #[must_use]
    pub fn hessian_scratch(dims: &EriDims, n_atom: usize, pairs: usize) -> (usize, usize) {
        let s = hessian_scratch(dims, n_atom, pairs);
        (s.base.device.bytes(), s.base.pinned.bytes())
    }

    /// The `(device, pinned)` bytes of [`Self::hessian`]'s cross terms at
    /// `columns` occupied columns a batch, at `n_occ` occupied orbitals,
    /// the atoms of `aux` and every shell pair of `dims` kept: what a plan
    /// that asks for them hands [`Self::new`] as its `least`, so the ERI
    /// buffer and its staging hold them. One column is the least a call
    /// runs with (`n_occ` walks); `n_occ` columns take every block in one
    /// walk. It holds them on any number of GPUs: with room for C and
    /// `M¹`, which a GPU past gpu0 holds copies of.
    #[must_use]
    pub fn hessian_least(
        dims: &EriDims,
        aux: &BasisSet,
        n_occ: usize,
        columns: usize,
    ) -> (usize, usize) {
        let (nb, cells, h_cells) = block_sizes(aux, &Sizing::Plan(dims));
        let n_atom = aux.natoms() as usize;
        let l = cross_layout(dims, (n_occ, n_atom, columns, nb), (cells, h_cells));
        (l.r.bytes(), l.p.bytes())
    }

    /// The explicit pass: the three-center part of the Hessian's explicit
    /// term, the gradient's three-center weight at the second-derivative
    /// integrals (`docs/hessian.md`, "The equations"), over a caller's store
    /// of `n_occ` by `k` orbitals and a list of Coulomb pairs, the Γ
    /// [`Self::three_center`] takes (`docs/mp2_gradient.md`, "The store"),
    ///
    /// ```text
    /// Σ Γ d²(mn|P)/dR_x dR_y,    Γ_P,mn = 2 s Σ_ip S_P,ip L_mi R_np + Σ_pairs d_P D_mn
    /// ```
    ///
    /// `store` is `(S, L, R, s)`: S the host's `n_aux × n_occ × k`,
    /// element `(Q, i, p)` at `Q + n_aux (i + n_occ p)`, fitted by its
    /// caller; L the left factor, `n_ao × n_occ`, and R the right one,
    /// `n_ao × k`, both on gpu0, their columns counted from their lengths;
    /// and the scale s. Each of `coulomb` is a fitted vector d, `n_aux` on
    /// the host, against a density D, `n_ao²` on gpu0 ([`CoulombPair`]).
    /// The DF-RHF Hessian is the case `k = n_occ`, `L = R = C`, S the
    /// fitted occupied pairs [`Self::gradient`] leaves at one factor, s =
    /// −1 and one pair `(d, D)`, `D = 2 C Cᵀ` and `d = 2 Σ_i c_ii`; the MP2
    /// Hessian's is the MP2 gradient's store at `k = n_mo` and its two
    /// pairs. It has no first pass and no fit: it reads the store, not B,
    /// and L only for the cross terms, which read the store as the DF-RHF
    /// pairs and L as C. `scratch` is the caller's lease, whose regions on
    /// every GPU start with [`Self::hessian_scratch`]'s bytes at
    /// `coulomb`'s count. It takes no lock: the GPU guards and the
    /// manager's come in `held`, as for [`Self::build_jk`]; `dims` and
    /// `bases` are the ones the manager was made and built for. It writes
    /// `into` and keeps nothing of the caller's.
    ///
    /// # The pass
    ///
    /// The gradient pass's second pass at the second-derivative kernel,
    /// cut as [`Self::three_center`] cuts it, but at the J/K width: aux
    /// batches of whole aux shells, at most the width the ERI buffer and
    /// its staging hold, never past [`Self::jk_width`], every GPU over its
    /// run of them, the `g`-th of `n` equal runs. A batch of `r` rows takes
    /// what [`Self::three_center`]'s does, `r (n_ao² + n_ao n_occ + n_occ
    /// k)` doubles of the ERI buffer, so [`Self::three_center_least`] and
    /// [`Self::three_center_fits`] at the same store and pairs are its
    /// least and the plan's question.
    ///
    /// 0. **The records**, formed again on every GPU's stream in its
    ///    scratch, the screen with them; gpu0's cut the batches. On
    ///    several GPUs each density and the two factors cross from gpu0
    ///    through the host, as the gradient pass's do; the fitted vectors
    ///    go up to every GPU from its host end.
    /// 1. **Each batch**: its rows of S up, Γ by gemms, spherical as built,
    ///    then `ssd2eri3`, one launch per class and aux momentum, adding
    ///    into the GPU's accumulator, or with `into.exchange` the pairs'
    ///    Γᴶ and the store's Γᴷ each into its own. With `into.gradient`,
    ///    the same again at `ssgeri3`.
    /// 2. **The sums.** Every GPU's accumulators come down and are summed
    ///    on the host in GPU order.
    /// 3. **The cross terms**, with `into.cross` (`docs/hessian.md`, "The
    ///    passes", item 2): Gram matrices of `r^x = L⁻¹ R^x`, each
    ///    `n_aux × n_occ²`, and of `t^x = L⁻¹ g^x = 2 Σ_i r^x_ii`, with
    ///    `R^x_ij = T^x_ij − M^x c_ij` and `T^x_ij = C_iᵀ (∂(mn|P)/∂x) C_j`,
    ///    c the store and C its left factor.
    ///    Exchange's Gram matrix is a sum over the pairs (i, j), and L⁻¹
    ///    and `M^x` act on each pair's column alone, so a **batch** is a
    ///    run of occupied columns j: r for every coordinate x at the pairs
    ///    (i, j) of its j, `3 n_atom n_aux n_occ` doubles a column. A walk
    ///    over the aux atoms builds it: for aux atom B, `ssxeri3`'s block
    ///    `X = (∇_k m n|P)` of B's functions, formed once a batch, and on
    ///    B's rows, for each atom A, with
    ///    `Y_ij = Σ_{m on A, n} C_mi C_nj X_mn,P` and Z the same over every
    ///    m, `T^x_ij = −(Y_ij + Y_ji) + [P on A] (Z_ij + Z_ji)`. After the
    ///    walk `M^x c` is subtracted through `M¹`, one trsm by L covers the
    ///    batch, `−2 rᵀ r` adds into exchange's Gram matrix and the batch's
    ///    diagonal pairs `2 r_jj` into t. A batch is the widest run of
    ///    columns the ERI buffer holds, evened over the walks, so the walks
    ///    are `n_occ` over that width, never fewer than the GPUs (or
    ///    `n_occ`); [`Self::hessian_least`] is the `least` a plan hands
    ///    [`Self::new`] for a width. The batches are independent, so every
    ///    GPU takes its run of them, building against its own L, with C and
    ///    `M¹` crossing from gpu0 through the host on several GPUs. Every
    ///    GPU's Gram matrix and t are summed onto gpu0 (as a J/K pass's
    ///    sums are), Coulomb's Gram matrix `tᵀ t` is formed there, and both
    ///    come down.
    ///
    /// The cross terms read the manager's L, the store and its left factor,
    /// not B; with the three-center term `Σ Γ d²(mn|P)` and the host's
    /// `Σ W d²(P|Q)` at the gradient's W they are the explicit part's
    /// two-electron terms.
    ///
    /// **The screen.** The cells skip the shell pairs B's build dropped
    /// (the records' screen formed again at `[eri] schwarz_threshold`), as
    /// the gradient pass's do.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure. `Unsupported` when no
    /// batch of one aux shell fits the ERI buffer, or with `into.cross`
    /// when it holds no batch of one occupied column: raise `[eri]
    /// mem_per_gpu`.
    /// `Unsupported`, before anything is launched, for an orbital shell past
    /// g or an aux shell past l = 8 ([`Self::derivatives_reach`]).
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
    #[debug_requires(lt!(0, coulomb.len()), "at least one Coulomb pair")]
    #[debug_requires(
        coulomb.iter().all(|(d, density)| {
            d.len() == dims.n_aux && density.len() == dims.n_ao * dims.n_ao
        }),
        "each pair is n_aux against n_ao × n_ao"
    )]
    #[debug_requires(
        [store.1.len(), store.2.len()].iter().all(|len| {
            len % dims.n_ao == 0 && dims.n_ao <= *len && *len <= dims.n_ao * dims.n_ao
        }),
        "each factor is whole columns of n_ao rows, one to n_ao of them"
    )]
    #[debug_requires(
        eq!(store.0.len() * dims.n_ao * dims.n_ao, dims.n_aux * store.1.len() * store.2.len()),
        "the store is n_aux × n_occ × k"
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
    #[debug_requires(
        into.cross.is_none() || (store.1.len() == store.2.len() && coulomb.len() == 1),
        "the cross terms are the DF-RHF store's: k = n_occ and one pair"
    )]
    #[debug_requires(lt!(0, bases.0.natoms()), "a molecule of at least one atom")]
    #[track_caller]
    pub fn hessian(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: &Lease<'_>,
        coulomb: &[CoulombPair<'_>],
        store: (&[f64], Part<'_, f64>, Part<'_, f64>, f64),
        into: HessianInto<'_>,
    ) -> Status {
        let d = dims;
        Self::derivatives_reach(d)?;
        let (slab, left, right, scale) = store;
        let shape = (left.len() / d.n_ao, right.len() / d.n_ao);
        let o = shape.0;
        let n_atom = bases.0.natoms() as usize;
        let (hl, gl) = (Kernel::Hessian.len(n_atom), Kernel::Gradient.len(n_atom));
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();

        // The records on every GPU, the accumulators zeroed and each
        // pair's fitted vector in its host end.
        let threshold = self.threshold;
        let mut ons = fan_out(gpus.iter_mut().collect(), |gpu: &mut &mut GpuResources| {
            OnGpu::form(d, bases, threshold, gpu, scratch, coulomb)
        })?;
        let st0 = &state[GPU0];
        let Some(p) = self.plan(
            d,
            bases,
            &ons[GPU0].bra,
            (shape, coulomb.len(), n_gpus),
            (st0.buf.len(), st0.pinned.len()),
            into.exchange.is_some(),
        ) else {
            return Err(Error::unsupported(
                "[eri] mem_per_gpu: no Hessian batch of one aux shell fits the ERI buffer; \
                 raise it",
            ));
        };

        // Each density and the two factors to the other GPUs through the
        // host, behind the caller's work and the records.
        let srcs: Vec<Part<'_, f64>> = (coulomb.iter().map(|pair| pair.1))
            .chain([left, right])
            .collect();
        copy_parts(&mut state, gpus[GPU0], &p.gl, &srcs)?;

        // The pass, every GPU over its run of the aux batches.
        let gradient_too = into.gradient.is_some();
        let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
            .zip(ons.iter_mut())
            .collect();
        fan_out(work, |((gpu, st), on)| {
            let g = gpu.gpu();
            let run = share(p.batches.len(), g, n_gpus);
            let copies = copies_of(g, st, &p.gl);
            let mine: Vec<Part<'_, f64>> = if copies.is_empty() {
                srcs.clone()
            } else {
                (copies.iter().zip(&srcs))
                    .map(|(copy, src)| part(copy, 0, src.len()))
                    .collect()
            };
            explicit(
                &p,
                run,
                gpu,
                st,
                on,
                &mine,
                (shape, scale),
                slab,
                gradient_too,
            )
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
                (left, o),
                slab,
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

/// The explicit pass on one GPU, over its `run` of the aux batches: the
/// pairs' fitted vectors up from their host end, then [`three_center`] at
/// `ssd2eri3` into `on.h`, and with `gradient_too` at `ssgeri3` into
/// `on.g`, at `mine`, the GPU's densities, one a pair, then its left and
/// right factors, of `shape` columns at `scale`; at the end the
/// accumulators down into their host ends.
#[allow(clippy::too_many_arguments, reason = "a GPU's share of the call")]
fn explicit(
    p: &Plan<'_>,
    run: Range<usize>,
    gpu: &mut GpuResources,
    st: &mut GpuState,
    on: &mut OnGpu<'_>,
    mine: &[Part<'_, f64>],
    (shape, scale): ((usize, usize), f64),
    slab: &[f64],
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
    let q = p.d.n_aux;
    // The fitted vectors up on the ring stream, behind the records.
    {
        let ring: &ForkStream = &st.ring[0];
        ring.fork_from(gpu.stream())?;
        let home = h_dv.take().expect("the fitted vectors' host end is home");
        let d_up = (ring.stream()).upload(&mut *dv, home)?;
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        *h_dv = Some(ring_wait!(d_up)?);
    }
    let records = (&*bra, (&*aux_dev, &aux_rec[..], &aux_sph[..]));
    let (densities, factors) = mine.split_at(mine.len() - 2);
    let coulomb: Vec<_> = (densities.iter().enumerate())
        .map(|(i, &density)| (part(&*dv, q * i, q), density))
        .collect();
    let stores = [Store {
        left: factors[0],
        right: factors[1],
        shape,
        scale,
    }];
    three_center(
        p,
        run.clone(),
        gpu,
        st,
        records,
        (&coulomb, &stores, slab),
        (Kernel::Hessian, h),
    )?;
    if gradient_too {
        three_center(
            p,
            run,
            gpu,
            st,
            records,
            (&coulomb, &stores, slab),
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

/// The ERI buffer and its staging during the cross terms, at `columns`
/// occupied columns a batch with `n_occ` occupied orbitals over `n_atom`
/// atoms, the largest aux atom `nb` functions, the largest launch `cells`
/// cells and a block's cells `h_cells` bytes: a vector of twos (`n_occ`),
/// the batch's fitted pairs c (`n_aux n_occ` a column, as the host's), one
/// aux atom's X (`3 n_ao² nb`), its half-transforms W and V (`n_ao nb` a
/// column each), the cells of the largest launch, then the batch's blocks,
/// r for every coordinate (`3 n_atom n_aux n_occ` a column), the Coulomb
/// vectors t (`3 n_atom n_aux`) and exchange's Gram matrix (`(3 n_atom)²`),
/// both summed over the GPU's batches; on a GPU past gpu0, its copies of C
/// and M¹. Pinned: the twos, one column of the pairs (`n_aux n_occ`), a
/// block's cells, the host end of C and M¹ crossing from gpu0, and of the
/// Gram matrix and t summed onto gpu0.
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
    gram: usize,
    cc: usize,
    m1: usize,
    h_twos: usize,
    h_pairs: usize,
    h_cells: usize,
    h_x: usize,
    h_gram: usize,
    h_t: usize,
}

fn cross_layout(
    d: &EriDims,
    (n_occ, n_atom, columns, nb): (usize, usize, usize, usize),
    (cells, h_cells): (usize, usize),
) -> CrossLayout {
    let (n, q, n3) = (d.n_ao, d.n_aux, 3 * n_atom);
    let (mut r, mut p) = (Regions::default(), Regions::default());
    CrossLayout {
        twos: r.add::<f64>(n_occ),
        cf: r.add::<f64>(q * n_occ * columns),
        x: r.add::<f64>(3 * n * n * nb),
        w: r.add::<f64>(n * nb * columns),
        v: r.add::<f64>(n * nb * columns),
        cells: r.add::<i32>(CELL_FIELDS * cells),
        blocks: r.add::<f64>(n3 * q * n_occ * columns),
        t: r.add::<f64>(n3 * q),
        gram: r.add::<f64>(n3 * n3),
        cc: r.add::<f64>(n * n_occ),
        m1: r.add::<f64>(3 * q * q),
        h_twos: p.add::<f64>(n_occ),
        h_pairs: p.add::<f64>(q * n_occ),
        h_cells: p.add::<u8>(h_cells),
        h_x: p.add::<f64>((n * n_occ).max(3 * q * q)),
        h_gram: p.add::<f64>(n3 * n3),
        h_t: p.add::<f64>(n3 * q),
        r,
        p,
    }
}

/// The occupied columns a batch of the cross terms in an ERI buffer of
/// `room` `(device, pinned)` bytes, at `n_occ` occupied orbitals over
/// `n_atom` atoms and `sizes` ([`block_sizes`]), on `n_gpus` GPUs: the
/// widest that fits, evened over the walks it gives, the walks at least
/// one a GPU (at most `n_occ`); `None` when no column fits, or a BLAS or
/// kernel extent of one passes an i32.
fn cross_batches(
    d: &EriDims,
    (n_occ, n_atom, sizes): (usize, usize, (usize, usize, usize)),
    room: (usize, usize),
    n_gpus: usize,
) -> Option<usize> {
    let (nb, cells, h_cells) = sizes;
    let (q, max) = (d.n_aux, i32::MAX as usize);
    let fits = |columns: usize| {
        let l = cross_layout(d, (n_occ, n_atom, columns, nb), (cells, h_cells));
        [
            q * n_occ * columns,
            3 * n_atom * n_occ * columns,
            3 * d.n_ao * d.n_ao * nb,
            q * (n_occ + 1),
        ]
        .iter()
        .all(|&e| e <= max)
            && l.r.bytes() <= room.0
            && l.p.bytes() <= room.1
    };
    if !fits(1) {
        return None;
    }
    let walks = n_occ
        .div_ceil(widest(1, n_occ, &fits))
        .max(n_gpus.min(n_occ));
    Some(n_occ.div_ceil(walks))
}

/// The cross terms ([`EriManager::hessian`]'s step 3), into `[coulomb,
/// exchange]` on the host: the batches cut from gpu0's ERI buffer, on
/// several GPUs C and M¹ to the others through the host, every GPU over
/// its run of the batches ([`cross_columns`]), then the Gram matrix and t
/// summed onto gpu0, `tᵀ t` there, and both down.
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
    let (n3, n_gpus) = (3 * n_atom, gpus.len());
    let kept = kept_pairs(d, basis, &ons[GPU0].bra);
    let bra_recs = bra_work(&kept);
    let sizes = block_sizes(aux, &Sizing::Kept(&kept, &bra_recs));
    let room = (state[GPU0].buf.len(), state[GPU0].pinned.len());
    let Some(columns) = cross_batches(d, (o, n_atom, sizes), room, n_gpus) else {
        return Err(Error::unsupported(
            "[eri] mem_per_gpu: no batch of one occupied column of the Hessian's cross terms \
             fits the ERI buffer; raise it, and make the manager with EriManager::hessian_least",
        ));
    };
    let l = cross_layout(d, (o, n_atom, columns, sizes.0), (sizes.1, sizes.2));
    if n_gpus > 1 {
        for (gpu, st) in gpus.iter().zip(state.iter()) {
            st.ring[0].fork_from(gpu.stream())?;
        }
        let (n, m) = (d.n_ao * o, 3 * q * q);
        let (to_c, to_m1) = (l.r.span(l.cc, n), l.r.span(l.m1, m));
        broadcast(state, &c, &to_c, &l.p.span(l.h_x, n))?;
        broadcast(state, &m1, &to_m1, &l.p.span(l.h_x, m))?;
    }
    let batches: Vec<Range<usize>> = (0..o)
        .step_by(columns)
        .map(|j0| j0..o.min(j0 + columns))
        .collect();
    let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
        .zip(ls.iter())
        .zip(ons.iter_mut())
        .collect();
    let plan = CrossPlan {
        l: &l,
        columns,
        sizes,
        kept: &kept,
        bra_recs: &bra_recs,
    };
    fan_out(work, |(((gpu, st), l_fac), on)| {
        let mine = &batches[share(batches.len(), gpu.gpu(), n_gpus)];
        cross_columns(
            d,
            (basis, aux),
            (gpu, st, l_fac),
            on,
            (c, o),
            pairs,
            m1,
            &plan,
            mine,
        )
    })?;

    // Exchange's Gram matrix and t summed onto gpu0's scratch, behind
    // every GPU's walks; Coulomb's Gram matrix tᵀ t beside it.
    for (gpu, st) in gpus.iter().zip(state.iter()) {
        st.ring[0].fork_from(gpu.stream())?;
    }
    let hl = n3 * n3;
    let OnGpu {
        gram, t, h_gram, ..
    } = &mut ons[GPU0];
    {
        let (mut exchange_sum, mut t_sum) =
            (part_mut(&mut *gram, 0, hl), part_mut(&mut *t, 0, n3 * q));
        let mut fragments = [
            Fragment::new(
                l.r.span(l.gram, hl),
                l.p.span(l.h_gram, hl),
                &mut exchange_sum,
            ),
            Fragment::new(l.r.span(l.t, n3 * q), l.p.span(l.h_t, n3 * q), &mut t_sum),
        ];
        reduce(gpus, state, &mut fragments)?;
    }
    let (n3i, qi) = (n3 as i32, q as i32);
    let gpu0 = &mut *gpus[GPU0];
    gpu0.gemm(
        OP_T,
        OP_N,
        n3i,
        n3i,
        qi,
        1.0,
        &part(&*t, 0, n3 * q),
        qi,
        &part(&*t, 0, n3 * q),
        qi,
        0.0,
        &mut part_mut(&mut *gram, hl, hl),
        n3i,
    )?;
    let ring: &ForkStream = &state[GPU0].ring[0];
    ring.fork_from(gpu0.stream())?;
    let home = h_gram.take().expect("the Gram matrices' host end is home");
    let down = ring.stream().download(home, &part(&*gram, 0, 2 * hl))?;
    let home = ring_wait!(down)?;
    ring.record_join()?;
    ring.join_into(gpu0.stream())?;
    // Element (x, y) of each, column-major, at x 3 n_atom + y.
    for y in 0..n3 {
        for x in 0..n3 {
            exchange[x * n3 + y] = home[x + n3 * y];
            coulomb[x * n3 + y] = home[hl + x + n3 * y];
        }
    }
    *h_gram = Some(home);
    Ok(())
}

/// What every GPU's share of the cross terms reads of their cut: the
/// layout, the occupied columns a batch, [`block_sizes`], the kept
/// pairs and each class's bra records over them ([`bra_work`]).
struct CrossPlan<'p> {
    l: &'p CrossLayout,
    columns: usize,
    sizes: (usize, usize, usize),
    kept: &'p [Vec<[i32; 4]>],
    bra_recs: &'p [usize],
}

/// One GPU's batches `mine`, each a run of occupied columns j, its C and
/// M¹ gpu0's or its copies: its Gram matrix and t zeroed and the twos up,
/// then for each batch its pairs up, a walk over the aux atoms building
/// `T^x` for every coordinate at the batch's pairs, `− M^x c`, the trsm,
/// and the batch added into t and the Gram matrix.
#[allow(clippy::too_many_arguments, reason = "the cross terms' inputs")]
#[allow(clippy::too_many_lines, reason = "the walk, step for step")]
fn cross_columns(
    d: &EriDims,
    (basis, aux): (&BasisSet, &BasisSet),
    (gpu, st, l_fac): (&mut GpuResources, &mut GpuState, &DeviceBuf<f64>),
    on: &mut OnGpu<'_>,
    (c, o): (Part<'_, f64>, usize),
    pairs: &[f64],
    m1: Part<'_, f64>,
    plan: &CrossPlan<'_>,
    mine: &[Range<usize>],
) -> Status {
    let (n, q) = (d.n_ao, d.n_aux);
    let (n2, n_atom) = (n * n, basis.natoms() as usize);
    let n3 = 3 * n_atom;
    let CrossPlan {
        l,
        columns,
        sizes,
        kept,
        bra_recs,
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
    let mut cf = buf.tenant(&l.r.span::<f64>(l.cf, q * o * columns));
    let mut x = buf.tenant(&l.r.span::<f64>(l.x, 3 * n2 * sizes.0));
    let mut w = buf.tenant(&l.r.span::<f64>(l.w, n * sizes.0 * columns));
    let mut v = buf.tenant(&l.r.span::<f64>(l.v, n * sizes.0 * columns));
    let mut cells_dev = buf.tenant(&l.r.span::<i32>(l.cells, CELL_FIELDS * sizes.1));
    let mut r = buf.tenant(&l.r.span::<f64>(l.blocks, n3 * q * o * columns));
    let mut t = buf.tenant(&l.r.span::<f64>(l.t, n3 * q));
    let mut gram = buf.tenant(&l.r.span::<f64>(l.gram, n3 * n3));
    let (left, lower, non_unit) = (
        wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT,
        wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER,
        wwr_blas_diag_type::WWR_BLAS_DIAG_NON_UNIT,
    );
    let (ni, qi, oi, n3i) = (n as i32, q as i32, o as i32, n3 as i32);
    gpu.stream().zero(&mut t)?;
    gpu.stream().zero(&mut gram)?;

    // The twos up on the ring stream, behind the GPU's work so far.
    ring.fork_from(gpu.stream())?;
    let mut h_twos = pinned.tenant(&l.p.span::<f64>(l.h_twos, o));
    h_twos.fill(2.0);
    drop(ring_wait!(ring.stream().upload(&mut twos, h_twos)?)?);
    ring.record_join()?;
    ring.join_into(gpu.stream())?;

    let blocks = atom_blocks(aux);
    let orbital: Vec<Range<usize>> = atom_blocks(basis).into_iter().map(|(_, f)| f).collect();
    for js in mine {
        let (j0, jb) = (js.start, js.len());
        let (jbi, qoj) = (jb as i32, q * o * jb);
        // A coordinate's block: n_aux × n_occ jb, pair (i, j0 + jl) the
        // column i + n_occ jl.
        let (nbj, qo) = (|nb: usize| (nb * jb) as i64, (q * o) as i64);
        let cj = part(&c, n * j0, n * (o - j0));
        // The batch's pairs up, a column at a time, behind the GPU's work
        // so far (the last batch's reads of them).
        ring.fork_from(gpu.stream())?;
        let mut h_col = pinned.tenant(&l.p.span::<f64>(l.h_pairs, q * o));
        for jl in 0..jb {
            h_col.copy_from_slice(&pairs[q * o * (j0 + jl)..][..q * o]);
            let col_up =
                (ring.stream()).upload(&mut part_mut(&mut cf, q * o * jl, q * o), h_col)?;
            h_col = ring_wait!(col_up)?;
        }
        drop(h_col);
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        gpu.stream().zero(&mut part_mut(&mut r, 0, n3 * qoj))?;

        // T^x over the walk.
        for (block_atom, (shells, funcs)) in blocks.iter().enumerate() {
            let nb = funcs.len();
            if nb == 0 {
                continue;
            }
            let (p0, nbi) = (funcs.start, nb as i32);
            derivative_block(
                gpu,
                ring,
                (d, aux, kept, bra_recs),
                (&on.bra, &on.aux_dev, &on.aux_rec, &on.aux_sph),
                (shells, funcs, 0..d.n_ao),
                (pinned, &l.p, l.h_cells),
                &mut cells_dev,
                &mut x,
            )?;
            for k in 0..3 {
                let xk = part(&x, k * n2 * nb, n2 * nb);
                // W[m](P, jl) = Σ_n X[m][n][P] C_n,j0+jl, at P + nb (jl + jb m).
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    nbi,
                    jbi,
                    ni,
                    1.0,
                    &xk,
                    nbi,
                    (nb * n) as i64,
                    &cj,
                    ni,
                    0,
                    0.0,
                    &mut w,
                    nbi,
                    nbj(nb),
                    ni,
                )?;
                for (a, ma) in orbital.iter().enumerate() {
                    let own = a == block_atom;
                    if ma.is_empty() && !own {
                        continue;
                    }
                    let slab = (3 * a + k) * qoj + p0;
                    let mut out = part_mut(&mut r, slab, qoj - p0);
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
                            &part(&w, nb * jb * m0, nb * jb * (n - m0)),
                            nbi * jbi,
                            nb as i64,
                            &ca,
                            ni,
                            0,
                            1.0,
                            &mut out,
                            qi,
                            qo,
                            jbi,
                        )?;
                        // V[n](P, jl) = −Σ_{m on A} X[m][n][P] C_m,j0+jl.
                        gpu.gemm_strided_batched(
                            OP_N,
                            OP_N,
                            nbi,
                            jbi,
                            wa,
                            -1.0,
                            &part(&xk, nb * n * m0, nb * n * (n - m0)),
                            nbi * ni,
                            nb as i64,
                            &part(&cj, m0, n * jb - m0),
                            ni,
                            0,
                            0.0,
                            &mut v,
                            nbi,
                            nbj(nb),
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
                            nbi * jbi,
                            nb as i64,
                            &c,
                            ni,
                            0,
                            1.0,
                            &mut out,
                            qi,
                            qo,
                            jbi,
                        )?;
                        gpu.gemm_strided_batched(
                            OP_N,
                            OP_N,
                            nbi,
                            jbi,
                            ni,
                            1.0,
                            &xk,
                            nbi * ni,
                            nb as i64,
                            &cj,
                            ni,
                            0,
                            if wa > 0 { 1.0 } else { 0.0 },
                            &mut v,
                            nbi,
                            nbj(nb),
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
                        nbi * jbi,
                        nb as i64,
                        &c,
                        ni,
                        0,
                        1.0,
                        &mut out,
                        qi,
                        qo,
                        jbi,
                    )?;
                }
            }
        }
        // − M^x c: M¹[k]'s rows on A against c, and their transpose
        // against c's rows on A.
        let qoji = qoj as i32;
        for (a, (_, pa)) in blocks.iter().enumerate() {
            if pa.is_empty() {
                continue;
            }
            let qai = pa.len() as i32;
            let cs = part(&cf, pa.start, qoj - pa.start);
            for k in 0..3 {
                let slab = (3 * a + k) * qoj;
                let m1k = part(&m1, k * q * q + pa.start, q * q - pa.start);
                gpu.gemm(
                    OP_N,
                    OP_N,
                    qai,
                    oi * jbi,
                    qi,
                    -1.0,
                    &m1k,
                    qi,
                    &cf,
                    qi,
                    1.0,
                    &mut part_mut(&mut r, slab + pa.start, qoj - pa.start),
                    qi,
                )?;
                gpu.gemm(
                    OP_T,
                    OP_N,
                    qi,
                    oi * jbi,
                    qai,
                    -1.0,
                    &m1k,
                    qi,
                    &cs,
                    qi,
                    1.0,
                    &mut part_mut(&mut r, slab, qoj),
                    qi,
                )?;
            }
        }
        fb_recipes::trsm(
            gpu,
            left,
            lower,
            OP_N,
            non_unit,
            qi,
            n3i * oi * jbi,
            1.0,
            l_fac,
            qi,
            &mut part_mut(&mut r, 0, n3 * qoj),
            qi,
        )?;
        // t^x += 2 Σ_j r^x_jj, pair (j, j) at column j0 + jl (n_occ + 1).
        for xl in 0..n3 {
            gpu.gemv(
                OP_N,
                qi,
                jbi,
                1.0,
                &part(&r, xl * qoj + q * j0, qoj - q * j0),
                qi * (oi + 1),
                &part(&twos, 0, jb),
                1.0,
                &mut part_mut(&mut t, xl * q, q),
            )?;
        }
        // Exchange's Gram matrix += −2 rᵀ r.
        gpu.gemm(
            OP_T,
            OP_N,
            n3i,
            n3i,
            qoji,
            -2.0,
            &part(&r, 0, n3 * qoj),
            qoji,
            &part(&r, 0, n3 * qoj),
            qoji,
            1.0,
            &mut gram,
            n3i,
        )?;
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

    /// [`EriManager::hessian_least`] at one column gives a batch of one
    /// column, at every column one walk, evened over the walks between
    /// (three columns of five fit: two walks, three columns a batch), at
    /// least one walk a GPU, and a byte less than one column, of either
    /// kind, is refused (the call's `Unsupported`).
    #[test]
    fn the_least_holds_one_column_and_a_byte_less_is_refused() {
        let (d, aux) = &water();
        let (o, n_atom) = (5, 3);
        let sizes = block_sizes(aux, &Sizing::Plan(d));
        let least = |columns| EriManager::hessian_least(d, aux, o, columns);
        let batches = |room, n_gpus| cross_batches(d, (o, n_atom, sizes), room, n_gpus);
        let one = least(1);
        assert_eq!(batches(one, 1), Some(1));
        assert_eq!(batches(least(3), 1), Some(3));
        assert_eq!(batches(least(o), 1), Some(o));
        assert_eq!(batches(least(o), 2), Some(3));
        assert_eq!(batches(least(o), 9), Some(1));
        assert_eq!(batches((one.0 - 1, one.1), 1), None);
        assert_eq!(batches((one.0, one.1 - 1), 1), None);
    }
}
