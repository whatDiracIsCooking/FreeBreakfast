//! Holds the derivative J/K's public calls: [`EriManager::jk_derivative`],
//! [`EriManager::jk_derivative_densities`] and
//! [`EriManager::jk_derivative_and_transform`], each a call of the one walk.

use std::ops::Range;

use contracts::{debug_requires, requires};
use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32, le, lt};
use fb_core_gpu::budget::{LockId, ManagerId};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, Part, part_mut};
use fb_core_gpu::flow::Held;

use super::walk::{Call, NoRider};
use crate::df_eri::gradient::ResidentScratch;
use crate::df_eri::transform_derivative::Rider;
use crate::df_eri::{EriDims, EriManager};

impl EriManager {
    /// The two-electron half of the skeleton Fock derivative over the fit,
    /// at a fixed symmetric density given as two factors, `D = 2 L Rᵀ`,
    /// for each nuclear coordinate `x = 3 A + k` of the atoms `atoms`, a
    /// run of them at a time: the derivatives of `J_mn = Σ (mn|ls) D_ls`
    /// and `K_mn = Σ (ml|ns) D_ls` over the fit
    /// `(mn|ls) = Σ (mn|P) M⁻¹_PQ (Q|ls)`, the integrals' and the metric's
    /// (the notes' section rhf-df, `docs/hessian.md`, "The passes"):
    ///
    /// ```text
    /// J^(x) = T^x d + T M⁻¹ (u^x − M^x d)
    /// K^(x) = 2 Σ_j (T^x_Lj c_Rjᵀ + c_Lj T^x_Rjᵀ − c_Lj M^x c_Rjᵀ)
    /// ```
    ///
    /// with `T = (mn|P)`, `M = (P|Q) = L Lᵀ`, `u = Tᵀ vec D`, `d = M⁻¹ u`,
    /// `(T_Lj)_mP = Σ_l (ml|P) L_lj` and the fitted pairs `c_Lj = T_Lj M⁻¹`,
    /// R's alike. `factors` is `(L, R, k)`, each `n_ao × k` column-major on
    /// gpu0, R `None` for `R = L`: the SCF's `D = 2 C Cᵀ` is `(C, None,
    /// n_occ)`, and a symmetric P in the MO basis is `L = C`, `R = ½ C P`
    /// over every orbital.
    ///
    /// **`L Rᵀ` must be symmetric.** The second and third sums are taken as
    /// the first's and the metric term's transposes, only R's pairs meet
    /// the walk's derivative integrals, and the fit reads D's packed pairs,
    /// so a pair whose `L Rᵀ` is not symmetric gives neither J^(x) nor
    /// K^(x) of `D` nor of its symmetric part (off by about their own size
    /// on a skew water). Nothing checks it: it is a property of the
    /// factors on the device. A non-symmetric pair `(X, X̃)`, a rotation's
    /// `(C, C K)` among them, is passed as its symmetric part `D = X X̃ᵀ +
    /// X̃ Xᵀ` at `2 k` columns, `L = ½ [X₊ X₋]` and `R = ½ [X₊ −X₋]` with
    /// `X± = X ± X̃`, which is one call's walk where the polarization
    /// `¼ (G[2 X₊ X₊ᵀ] − G[2 X₋ X₋ᵀ])` of one-factor calls is two.
    /// L's fitted pairs are formed for the metric term alone, so two
    /// factors hold twice the pairs one does (`n_aux n_ao k` each). `m1`
    /// is `M¹`
    /// on gpu0, `3 n_aux²`, `∂(P|Q)/∂A_k` with A the centre of P at
    /// `k n_aux² + P + n_aux Q` (`fb_integrals_host`'s
    /// `metric_derivative_into`). `scratch` holds the call's records on
    /// gpu0, the same as [`Self::transform_derivative`]'s
    /// ([`Self::transform_derivative_scratch`] gives their bytes), formed
    /// by the first call made with it and read by every later one, of
    /// either kind: the other GPUs read their ERI buffers alone. It
    /// takes no lock: the GPU guards and the manager's come in `held`, as
    /// for [`Self::build_jk`]; `dims` and `bases` are the ones the manager
    /// was made and built for.
    ///
    /// **A run at a time.** The atoms of `atoms` are taken in runs of at
    /// most `most` from its first, and of as many as the ERI buffer holds;
    /// a step that walks the molecule a batch of atoms at a time calls it
    /// once a batch, with the batch's atoms. Each run's two stacks,
    /// `3 s` spherical `n_ao²` matrices each of J^(x) and K^(x), coordinate
    /// `3 (A − first) + k` the `n_ao²` slab at that index, live in the ERI
    /// buffer, and `carry` is handed them on gpu0 with the run's atoms:
    /// whatever it keeps of them it carries out before it returns, for the
    /// next run writes them again. Nothing is held for every coordinate.
    /// The ERI buffer holds a run of `s` atoms when the manager was made
    /// with [`Self::jk_derivative_least`] at `s` and the factors' columns
    /// as its `least`.
    ///
    /// **A block of columns at a time.** `D = 2 Σ_j L_j R_jᵀ` and K's sums
    /// run over the factors' columns j, so a run takes them in blocks of
    /// `b` columns of each factor, its K terms added block by block and
    /// its J terms and G in the first; c holds a block's fitted pairs,
    /// `n_aux n_ao b` a factor, not every column's. The widths are the
    /// widest block the buffer holds at a run of one atom, at most `k`,
    /// then the widest run beside it, at most `most`, then the widest aux
    /// batch beside both, so a buffer that holds the factors whole takes
    /// them in one block, fitted once a call, as it did before blocks.
    ///
    /// **Every GPU.** The fit's `γ` and `Rᵀ B_Q` (and `Lᵀ B_Q`), and
    /// `T M⁻¹ (u^x − M^x d)`, are sums over B's rows, so every GPU
    /// contracts its share of them, the J/K call's, its resident rows where
    /// they lie (a GPU's are its own once the host copy is given back) and
    /// the rest from the host copy, and the partial sums are summed onto
    /// gpu0 on the host in GPU order. D and the factors, and each run's G,
    /// cross from gpu0 through the host. The walk over the aux atoms, the
    /// solves and `carry` run on
    /// gpu0, whose scratch holds the records. A run on one GPU is the same
    /// arithmetic, but for the order of the sums over the GPUs.
    ///
    /// **Its stages** are scopes of the caller's step
    /// (`docs/diagnostics.md`, "Scopes"), each ended as a stage: `fit`,
    /// step 1 over every GPU's stream; `walk`, gpu0's alone, a block's
    /// metric terms and its walk over the aux atoms, and each run's trsm;
    /// `sums`, each run's `Σ_Q B_Q G_Q` over every GPU's stream and its sum
    /// onto gpu0. What is left of the call is the slabs' symmetrization and
    /// `carry`.
    ///
    /// # The steps
    ///
    /// 1. **The fit, once a block.** The records formed on gpu0 by the
    ///    scratch's first call (the gradient pass's), `D = 2 L Rᵀ`; then
    ///    every GPU's pass over its share of B's rows, its resident rows
    ///    where they lie (made whole there first on several GPUs if no J/K
    ///    call has: "The host copy", on [`EriManager`]) and the rest from
    ///    the host copy, through the J/K call's gather: `γ_Q = B_Q · D`,
    ///    and `Rᵀ B_Q` and with two factors `Lᵀ B_Q`, transposed into c's
    ///    rows; summed onto gpu0, then `d = L⁻ᵀ γ` and `c = L⁻ᵀ c` (L
    ///    here the metric's factor). γ is fitted in the call's first fit
    ///    alone, and c once a call when the columns are one block, else
    ///    once a block of each run, before that block's walk.
    /// 2. **Each run** walks every aux atom B: `ssxeri3`'s block
    ///    `X = (∇_k m n|P)` for B's functions, and from it, by
    ///    `∂(mn|P)/∂A_k = −[m on A] X_mn − [n on A] X_nm + [P on A] (X_mn +
    ///    X_nm)`, each run atom's terms of `T^x d`, `u^x` and K's
    ///    `T^x_Lj c_Rjᵀ`: `[P on A]` by gemms against B's rows of
    ///    `Z_P,ln = Σ_j L_lj c_RP,jn`, `[m on A]` through A's rows of X times
    ///    L, then against B's rows of R's c, and `[l on A]` against Z over
    ///    A's rows of L. Then `−M^x d` and K's metric term from `M¹` and
    ///    both factors' c,
    ///    `G = L⁻¹ (u^x − M^x d)` by one trsm, and
    ///    `T M⁻¹ (u^x − M^x d) = Σ_Q B_Q G_Q` by every GPU's second pass over
    ///    its rows, summed onto gpu0; each slab is symmetrized.
    ///
    /// **The cost.** A run builds and contracts only what it reads, so the
    /// walk's work summed over the runs is fixed however the atoms are
    /// split. B's whole block, Z in two orders and X transposed are formed
    /// once, in the run that holds B's atom (`[P on A]`, about
    /// `12 n_ao³ n_aux + 4 n_ao² k n_aux` flops in all). Each other run
    /// launches B's cells only over the shell pairs with a shell on one of
    /// its atoms, and zeroes only its atoms' rows of X: summed over the
    /// runs that is each pair's cells twice, once for each shell's atom,
    /// and each block's whole once, about three walks' cells at one atom a
    /// run against one at a run of every atom. A launch of a few cells
    /// takes about as long as a full one (one thread a cell, and a heavy
    /// class's thread is the launch's time), so a run's cost is its
    /// launches: the aux atoms outside the run are walked as consecutive
    /// ones joined, as many as one block's room holds (the largest aux
    /// atom's functions, and its launches' cells), each joined block
    /// launched once a class and aux momentum. A run atom A's
    /// `[m on A]` and `[l on A]` K terms contract over A's own rows of X
    /// (`12 n_ao² k n_aux` and about `6 n_ao³ n_aux` flops over every
    /// coordinate). A run also repeats the pass over B's rows for
    /// `Σ_Q B_Q G_Q`, B's rows of c packed for each aux atom, and the
    /// trsm (`docs/measured/hessian.md`, "The atom batch's width"). Columns in `m`
    /// blocks repeat a run's walk, its `ssxeri3` launches and X's
    /// transposes, and the fit over B's rows, `m` times; the K terms'
    /// flops are the same in all.
    ///
    /// **The screen.** The cells skip the shell pairs B's build dropped, as
    /// the gradient pass's do, and the rows of X a run reads are zeroed
    /// before its launches, so a dropped pair is zero in T^x as it is in B.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure. `Unsupported` when
    /// no run of one atom fits the ERI buffer:
    /// raise `[eri] mem_per_gpu`. [`Self::jk_derivative_fits`] asks the
    /// same of a plan. Whatever `carry` returns.
    /// `Unsupported`, before anything is launched, for an orbital shell past
    /// g or an aux shell past l = 8 ([`Self::derivatives_reach`]).
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If another kind of call carved `scratch`.
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        lt!(atoms.start, atoms.end) && le!(atoms.end, bases.0.natoms() as usize),
        "the atoms are a run of at least one of the molecule's"
    )]
    #[debug_requires(
        le!(1, factors.2)
            && le!(factors.2, dims.n_ao)
            && eq!(factors.0.len(), dims.n_ao * factors.2)
            && eq!(
                factors.1.map_or(factors.0.len(), |r| r.len()),
                dims.n_ao * factors.2
            ),
        "L and R are n_ao × k, k at least 1 and at most n_ao"
    )]
    #[debug_requires(eq!(m1.len(), 3 * dims.n_aux * dims.n_aux), "M¹ is 3 n_aux²")]
    #[debug_requires(le!(1, most), "a run holds an atom at the least")]
    #[debug_requires(
        le!(Self::reached(dims, || {
            Self::jk_derivative_least(dims, bases.1, 1 + usize::from(factors.1.is_some()), 1)
        }).0, self.least.0) && le!(Self::reached(dims, || {
            Self::jk_derivative_least(dims, bases.1, 1 + usize::from(factors.1.is_some()), 1)
        }).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn jk_derivative(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        atoms: Range<usize>,
        factors: (Part<'_, f64>, Option<Part<'_, f64>>, usize),
        m1: Part<'_, f64>,
        most: usize,
        mut carry: impl FnMut(&GpuResources, Range<usize>, Part<'_, f64>, Part<'_, f64>) -> Status,
    ) -> Status {
        let alone: Option<&mut NoRider<'_>> = None;
        let call = Call {
            dims,
            basis: bases.0,
            aux: bases.1,
            atoms,
            densities: &[(factors.0, factors.1)],
            k: factors.2,
            m1,
            most,
        };
        self.jk_walk(
            &call,
            held,
            scratch,
            |gpu, run, _, j, k| carry(gpu, run, j, k),
            alone,
        )
    }

    /// [`Self::jk_derivative`] at several densities over one walk: J^(x)
    /// and K^(x) of each `D_i = 2 L_i R_iᵀ`, each with its own fit and its
    /// fit's response, where one call a density walks the derivative
    /// integrals once each. `densities` are the factors `(L_i, R_i)` on
    /// gpu0, each as that call takes them, and `k` their columns: every
    /// density at the same `k`, and every R given or none. Everything else
    /// is that call's.
    ///
    /// **A group at a time.** The densities are taken in groups of as many
    /// as the ERI buffer holds beside a run of one atom at the call's block
    /// of columns, the widths chosen block, group, run, then batch. Each
    /// group is fitted (D, d and c a density, each density's own) and its
    /// runs walked as that call walks them, and `carry` is handed on gpu0 a
    /// run's atoms, the group's densities (indices into `densities`) and
    /// their two stacks side by side: density `i`'s `3 s` slabs after
    /// density `i − 1`'s, coordinate `3 (A − first) + k` of density `i` at
    /// `n_ao² (3 s (i − group start) + 3 (A − first) + k)`. Whatever it
    /// keeps it carries out before it returns, for the next run writes
    /// them again.
    ///
    /// **The cost.** A run builds each aux block's `ssxeri3` X once a block
    /// of columns and contracts it with every density of the group, so the
    /// walk's launches are one density's at a group of any size; the
    /// contractions, the fits and the metric terms are each density's own.
    /// The run's trsm and its pass over B's rows for `Σ_Q B_Q G_Q` take the
    /// group's G side by side, one solve and one gemm a batch over all its
    /// columns. Each density's stacks are one call's but for the order of
    /// the sums where the widths differ (a narrower run or batch beside the
    /// group's room) and the length of the gemm over B's rows.
    ///
    /// The ERI buffer holds a group of one when the manager was made with
    /// [`Self::jk_derivative_least`] at the densities' columns, and a group
    /// of every density with [`Self::jk_derivative_densities_least`] at
    /// their count.
    ///
    /// # Errors
    /// [`Self::jk_derivative`]'s.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If another kind of call carved `scratch`.
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[expect(
        clippy::type_complexity,
        reason = "its callers are outside this file group"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        lt!(atoms.start, atoms.end) && le!(atoms.end, bases.0.natoms() as usize),
        "the atoms are a run of at least one of the molecule's"
    )]
    #[debug_requires(lt!(0, factors.0.len()), "at least one density")]
    #[debug_requires(
        le!(1, factors.1)
            && le!(factors.1, dims.n_ao)
            && factors.0.iter().all(|(l, r)| {
                l.len() == dims.n_ao * factors.1
                    && r.map_or(l.len(), |r| r.len()) == l.len()
                    && r.is_some() == factors.0[0].1.is_some()
            }),
        "each L and R is n_ao × k, k at least 1 and at most n_ao, and every R given or none"
    )]
    #[debug_requires(eq!(m1.len(), 3 * dims.n_aux * dims.n_aux), "M¹ is 3 n_aux²")]
    #[debug_requires(le!(1, most), "a run holds an atom at the least")]
    #[debug_requires(
        le!(Self::reached(dims, || {
            Self::jk_derivative_least(dims, bases.1, 1 + usize::from(factors.0[0].1.is_some()), 1)
        }).0, self.least.0) && le!(Self::reached(dims, || {
            Self::jk_derivative_least(dims, bases.1, 1 + usize::from(factors.0[0].1.is_some()), 1)
        }).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn jk_derivative_densities(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        atoms: Range<usize>,
        factors: (&[(Part<'_, f64>, Option<Part<'_, f64>>)], usize),
        m1: Part<'_, f64>,
        most: usize,
        carry: impl FnMut(
            &GpuResources,
            Range<usize>,
            Range<usize>,
            Part<'_, f64>,
            Part<'_, f64>,
        ) -> Status,
    ) -> Status {
        let alone: Option<&mut NoRider<'_>> = None;
        let call = Call {
            dims,
            basis: bases.0,
            aux: bases.1,
            atoms,
            densities: factors.0,
            k: factors.1,
            m1,
            most,
        };
        self.jk_walk(&call, held, scratch, carry, alone)
    }

    /// [`Self::jk_derivative`] and [`Self::transform_derivative`] over one
    /// walk: the derivative J/K at `factors` and the fitted derivative of
    /// B's block between `left` and `right` for the same atoms, each aux
    /// atom's `ssxeri3` block X built once a run and read by both, where
    /// the two calls build it twice. `b` is the caller's B over the two
    /// blocks on gpu0, laid out as [`Self::transform`]'s slab: the
    /// transform's `c = L⁻ᵀ B` is fitted from it, where
    /// [`Self::transform_derivative`] passes over B's rows for it. What
    /// each writes and hands its carry, `carry` the run's two stacks and
    /// `carry_b` the run's blocks of `slab` (`3 most` blocks of
    /// `n_aux n_left n_right`), is the call's
    /// alone, but for the order of the sums in the transform's walk (X's
    /// blocks are the derivative J/K's, the aux atoms outside a run joined),
    /// and the runs are the derivative J/K's, at most `most` atoms. The
    /// ERI buffer holds a run when the manager was made with
    /// [`Self::jk_derivative_and_transform_least`] as its `least`.
    ///
    /// **Its stages** are the derivative J/K's, and the transform's: each
    /// run's `b fit` (c from `b`, on gpu0, once a run) and `b metric`
    /// first, then in the walk's first block of columns each aux
    /// block's `X` and `W`, and the run's `b solve` and `b carry` after its
    /// `carry`.
    ///
    /// **Memory.** The transform's c and its metric term take the region
    /// past the derivative J/K's D, d and c before the run's own tenants
    /// are carved there, and its W reads X where it lies and takes Z's
    /// region as its scratch: no aux block is held for a second reader,
    /// and the ERI buffer takes the larger of the derivative J/K's run and
    /// the regions through that c.
    ///
    /// # Errors
    /// Either call's.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If another kind of call carved `scratch`.
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[expect(
        clippy::type_complexity,
        reason = "its callers are outside this file group"
    )]
    #[requires(
        le!(1, n_left) && le!(n_left, dims.n_ao) && eq!(left.len(), dims.n_ao * n_left),
        "the left block is n_ao × n_left, n_left at least 1 and at most n_ao"
    )]
    #[requires(
        le!(1, n_right) && le!(n_right, dims.n_ao) && eq!(right.len(), dims.n_ao * n_right),
        "the right block is n_ao × n_right, n_right at least 1 and at most n_ao"
    )]
    #[requires(
        eq!(Some(b.len()), dims.n_aux.checked_mul(n_left * n_right)),
        "B over the blocks is n_aux × n_left × n_right"
    )]
    #[requires(eq!(m1.len(), 3 * dims.n_aux * dims.n_aux), "M¹ is 3 n_aux²")]
    #[requires(
        le!(1, most) && le!(most, bases.0.natoms() as usize),
        "a run is at least one atom and at most every atom"
    )]
    #[requires(
        fits_i32!((3 * most).checked_mul(n_left * n_right)),
        "a run's columns, 3 most n_left n_right, are a 32-bit extent"
    )]
    #[requires(
        eq!(
            Some(slab.len()),
            (3 * most * dims.n_aux).checked_mul(n_left * n_right)
        ),
        "the slab is 3 most blocks of n_aux × n_left × n_right"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        lt!(atoms.start, atoms.end) && le!(atoms.end, bases.0.natoms() as usize),
        "the atoms are a run of at least one of the molecule's"
    )]
    #[debug_requires(
        le!(1, factors.2)
            && le!(factors.2, dims.n_ao)
            && eq!(factors.0.len(), dims.n_ao * factors.2)
            && eq!(
                factors.1.map_or(factors.0.len(), |r| r.len()),
                dims.n_ao * factors.2
            ),
        "L and R are n_ao × k, k at least 1 and at most n_ao"
    )]
    #[debug_requires(
        le!(Self::reached(dims, || {
            Self::jk_derivative_and_transform_least(
                dims,
                bases.1,
                1 + usize::from(factors.1.is_some()),
                (n_left, n_right),
            )
        }).0, self.least.0) && le!(Self::reached(dims, || {
            Self::jk_derivative_and_transform_least(
                dims,
                bases.1,
                1 + usize::from(factors.1.is_some()),
                (n_left, n_right),
            )
        }).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn jk_derivative_and_transform(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        atoms: Range<usize>,
        (factors, m1, most): (
            (Part<'_, f64>, Option<Part<'_, f64>>, usize),
            Part<'_, f64>,
            usize,
        ),
        mut carry: impl FnMut(&GpuResources, Range<usize>, Part<'_, f64>, Part<'_, f64>) -> Status,
        ((left, n_left), (right, n_right)): ((Part<'_, f64>, usize), (Part<'_, f64>, usize)),
        b: Part<'_, f64>,
        slab: &mut impl DeviceSliceMut<f64>,
        carry_b: impl FnMut(&GpuResources, Range<usize>, Part<'_, f64>) -> Status,
    ) -> Status {
        let len = slab.len();
        let mut rider = Rider {
            left: (left, n_left),
            right: (right, n_right),
            b,
            slab: part_mut(slab, 0, len),
            carry: carry_b,
        };
        let call = Call {
            dims,
            basis: bases.0,
            aux: bases.1,
            atoms,
            densities: &[(factors.0, factors.1)],
            k: factors.2,
            m1,
            most,
        };
        self.jk_walk(
            &call,
            held,
            scratch,
            |gpu, run, _, j, k| carry(gpu, run, j, k),
            Some(&mut rider),
        )
    }
}
