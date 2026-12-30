//! The Hessian's response phase: the density phase's first-order change
//! for a batch of perturbations, by occupied block on one GPU, a GPU's
//! share of it on a run over several, the deal of its host ends and the
//! host's add of the densities: [`ResponsePhase`]. Written from the safe
//! wrappers alone.

#![forbid(unsafe_code)]

use std::ops::DerefMut;

use contracts::{debug_requires, requires};
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, fits_i32, le, lt};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, HostSliceMut, OP_N, OP_T, Part, Ring,
    part, part_mut, split_at_mut,
};

use crate::{PairPhase, combine_tiles, density_factors};

/// The response phase of a closed-shell DF-MP2 Hessian on one GPU, cut
/// from the device bytes its caller grants.
///
/// For each of `n_pert`
/// perturbations x, it forms the first-order change of
/// [`DensityPhase`](crate::DensityPhase)'s Γ, P_ij and P_ab
/// (`docs/mp2_hessian.md`, "The first-order response"). A perturbation is
/// a first-order `B̃^x`, laid out as `B_ia`, and the active-occupied and
/// virtual blocks of the first-order Fock matrix F̃^x; the phase knows
/// nothing of what moved, so a nucleus and a field go through it alike.
/// With `t = (ia|jb) / Δ`, `T̃ = 2 t − t` with a ↔ b, and
///
/// ```text
/// (ia|jb)^x = Σ_Q (B̃^x_Q,ia B_Q,jb + B_Q,ia B̃^x_Q,jb)
/// R′_ij^ab  = Σ_k (F_ik t_kj^ab + t_ik^ab F_kj) − Σ_c (F_ac t_ij^cb + t_ij^ac F_cb)
/// t^x = [(ia|jb)^x − R′] / Δ,    T̃^x = 2 t^x − t^x with a ↔ b
/// ```
///
/// at F̃^x's two blocks, the non-canonical first-order amplitudes, it
/// gives
///
/// ```text
/// Γ^x_Q,ia = Σ_jb (T̃^x_ij^ab B_Q,jb + T̃_ij^ab B̃^x_Q,jb)
/// P^x_ij = −2 Σ_kab (t^x_ik^ab T̃_jk^ab + t_ik^ab T̃^x_jk^ab)
/// P^x_ab =  2 Σ_ijc (t^x_ij^ac T̃_ij^bc + t_ij^ac T̃^x_ij^bc)
/// ```
///
/// Γ^x unfitted and laid out as `B_ia`, the derivative of the density
/// phase's Γ along `B̃^x` and F̃^x, so `Σ Γ^x B + Σ Γ B̃^x` is the
/// derivative of `E_corr = Σ Γ B`; the page's `−½ m^x Γ` is the caller's.
/// F̃^x's blocks are symmetric, as F̃^x is: t^x then has the amplitudes'
/// pair symmetry, `t^x_ij^ab = t^x_ji^ba`, which the densities' Gram form
/// below rests on.
///
/// **The walk** is the density phase's, by occupied block I, `width`
/// orbitals a block and the last ragged, over every active orbital, a
/// pass of up to [`pass`](ResponsePhase::pass) perturbations at a time:
/// a task is a pass's block. The amplitudes are formed a row at a time
/// and never stored, each row `ni n_occ` tiles as the density phase lays
/// it out. R′'s first sum is the one term a row cannot form from itself,
/// `Σ_k F_ik t_kj` reading every row k, so a task forms every other
/// block's row of t in turn and adds that block's share,
/// `N^x_I −= t_K F^x_I,Kᵀ` a gemm a perturbation, then its own row last;
/// the pass's perturbations share those rows, so the recomputation is
/// `n_occ / width` times the zeroth-order gemms a pass, not a
/// perturbation. Its own row's column blocks J also take the two gemms
/// of `(ia|jb)^x` into each N^x. Then, all from the one row of t:
///
/// 1. `N^x_i −= t_i F^x_oo`, the row's tiles as the `n_occ` columns of a
///    `n_vir² × n_occ` matrix; `N^x_i += F^x_vv t_ij` in one gemm and
///    `N^x_i += t_ij F^x_vv` a batch of tiles;
/// 2. one launch a perturbation ([`combine_tiles`](crate::combine_tiles))
///    turning N^x into t^x, and the same kernel turning t and each t^x
///    into T̃ and T̃^x;
/// 3. a column block at a time, `Γ^x_i = Σ_J (B_J T̃^x_i,Jᵀ + B̃^x_J T̃_i,Jᵀ)`;
/// 4. [`density_factors`](crate::density_factors) turning T̃ and each T̃^x
///    into X and X^x, and the row's shares of the densities, Gram products
///    of them as the density phase's, symmetrised:
///
/// ```text
/// P^x_jj′ −= 2 Σ_{i ∈ I} Σ_ab (X^x_ij^ab X_ij′^ab + X_ij^ab X^x_ij′^ab)
/// P^x_ab  += 2 Σ_{i ∈ I} Σ_jc (X^x_ij^ac X_ij^bc + X_ij^ac X^x_ij^bc)
/// ```
///
/// Both rest on t and t^x having the pair symmetry; as the density
/// phase's, a block's share of P^x_ab is not a quantity of its own, only
/// the sum over every block is.
///
/// Its device scratch is the results (each perturbation's two shares,
/// `n_occ² + n_vir²`, and Γ^x_I, `n_aux × n_vir × width`), then `B_ia`'s
/// share and each of the pass's `B̃^x`'s, then t's row, another block's
/// row when there is more than one block, and each perturbation's N^x
/// row, `width n_occ n_vir²` doubles each. **Resident** when `B_ia` and
/// the pass's `B̃^x` fit whole beside one orbital's rows and results:
/// `B_ia` goes up once, each pass's `B̃^x` at its first task. **Streamed**
/// otherwise: two blocks of each, uploaded as the walk reads them. Either
/// way through the one pinned staging buffer, a block at a time. **The
/// widths** are the grant's alone: the most perturbations a pass that fit
/// at a width of one, up to `n_pert`, then the widest block at that count,
/// a resident block at most
/// [`PairPhase::RESIDENT_WIDTH`](crate::PairPhase::RESIDENT_WIDTH)
/// orbitals.
///
/// **Over several GPUs** the tasks are dealt in order, pass by pass and
/// block by block within it: task `p` is GPU `p mod n`'s
/// ([`run_share`](ResponsePhase::run_share)), one phase cut from the
/// smallest grant serving them all. Each task's Γ^x_I is written once,
/// and [`add`](ResponsePhase::add) adds the blocks' shares in block
/// order: the result does not depend on the GPU count.
///
/// ```
/// use fb_mp2::ResponsePhase;
///
/// // 480 aux functions, 7 active occupied orbitals, 130 virtuals, and the
/// // nine coordinates of a batch of three atoms.
/// let (q, o, v, k) = (480, 7, 130, 9);
/// // Everything fits: B_ia and the B̃^x resident, one block, one pass.
/// let phase = ResponsePhase::new(q, o, v, k, usize::MAX).unwrap();
/// assert!(phase.resident() && phase.width() == 7 && phase.pass() == 9);
/// assert_eq!(phase.tasks(), 1);
/// // The least it runs at: a width of one and one perturbation, streamed,
/// // with t's row, another block's and one N^x.
/// let least = ResponsePhase::least_bytes(q, o, v);
/// assert_eq!(least, 8 * (o * o + v * v + q * v + 4 * q * v + 3 * o * v * v));
/// let phase = ResponsePhase::new(q, o, v, k, least).unwrap();
/// assert!(!phase.resident() && phase.width() == 1 && phase.pass() == 1);
/// assert_eq!(phase.tasks(), 9 * 7);
/// // A byte under it is refused.
/// assert!(ResponsePhase::new(q, o, v, k, least - 1).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResponsePhase {
    n_aux: usize,
    n_occ: usize,
    n_vir: usize,
    n_pert: usize,
    width: usize,
    pass: usize,
    resident: bool,
}

/// The doubles a phase over `q` aux functions, `o` occupied orbitals and
/// `v` virtuals takes at width `w`, `kp` perturbations a pass, in a
/// regime: the results, `B_ia`'s share and the `B̃^x`'s, and the rows.
/// Saturating, so a dimension past any grant fits none.
fn words(q: u128, o: u128, v: u128, w: u128, kp: u128, resident: bool) -> u128 {
    let b = if resident { q * o * v } else { 2 * q * v * w };
    let rows = 1 + u128::from(w < o) + kp;
    let results = kp.saturating_mul(o * o + v * v + q * v * w);
    let b_all = (1 + kp).saturating_mul(b);
    let rows = rows.saturating_mul(w * o * v * v);
    results.saturating_add(b_all).saturating_add(rows)
}

impl ResponsePhase {
    /// The fewest device bytes the phase runs at, [`ResponsePhase::new`]'s
    /// floor whatever `n_pert`: a width of one and one perturbation a
    /// pass, so the two shares and one orbital's Γ^x, `n_occ² + n_vir² +
    /// n_aux n_vir`, two orbitals' blocks of `B_ia` and two of `B̃^x` (one
    /// each, of a lone orbital, and `B_ia` whole for two), and three rows
    /// of one orbital, `n_occ n_vir²` doubles each (two of a lone
    /// orbital). `usize::MAX` when that is past a `usize`, or a row's
    /// `n_occ n_vir²` past the gemm's 32-bit dimensions, which no grant
    /// holds; 0 with no auxiliary function, occupied orbital or virtual.
    #[must_use]
    pub fn least_bytes(n_aux: usize, n_occ: usize, n_vir: usize) -> usize {
        let (q, o, v) = (n_aux as u128, n_occ as u128, n_vir as u128);
        if q * o * v == 0 {
            return 0;
        }
        if o * v * v > i32::MAX as u128 {
            return usize::MAX;
        }
        let least = words(q, o, v, 1, 1, true).min(words(q, o, v, 1, 1, false));
        usize::try_from(least.saturating_mul(size_of::<f64>() as u128)).unwrap_or(usize::MAX)
    }

    /// The phase over `n_occ` active occupied orbitals, `n_vir` virtuals,
    /// `n_aux` auxiliary functions and `n_pert` perturbations, within
    /// `device_bytes` of device scratch: resident when `B_ia` and one
    /// perturbation's `B̃^x` fit whole at a width of one, streamed
    /// otherwise; in its regime the most perturbations a pass that fit at
    /// a width of one, then the widest block at that count, a resident one
    /// at most [`PairPhase::RESIDENT_WIDTH`] orbitals. With no auxiliary
    /// function, occupied orbital, virtual or perturbation the phase has
    /// no task and takes nothing.
    ///
    /// `None` for a grant under
    /// [`least_bytes`](ResponsePhase::least_bytes), or a row past the
    /// gemm's 32-bit dimensions: the caller, which knows the limit's name,
    /// refuses it.
    #[requires(
        fits_i32!(n_aux) && fits_i32!(n_occ) && fits_i32!(n_vir),
        "the dimensions fit the gemm's 32-bit ones"
    )]
    #[must_use]
    pub fn new(
        n_aux: usize,
        n_occ: usize,
        n_vir: usize,
        n_pert: usize,
        device_bytes: usize,
    ) -> Option<ResponsePhase> {
        let phase = |width: u128, pass: usize, resident| ResponsePhase {
            n_aux,
            n_occ,
            n_vir,
            n_pert,
            // At most n_occ.
            width: width as usize,
            pass,
            resident,
        };
        if n_aux == 0 || n_occ == 0 || n_vir == 0 || n_pert == 0 {
            return Some(phase(0, 0, true));
        }
        // No overflow below: three factors under 2^31, and `words`
        // saturates past them.
        let (q, o, v) = (n_aux as u128, n_occ as u128, n_vir as u128);
        if o * v * v > i32::MAX as u128 {
            return None;
        }
        let avail = (device_bytes / size_of::<f64>()) as u128;
        let fits = |w, kp: usize, resident| words(q, o, v, w, kp as u128, resident) <= avail;
        for resident in [true, false] {
            let top = if resident {
                o.min(PairPhase::RESIDENT_WIDTH as u128)
            } else {
                o
            };
            let Some(pass) = (1..=n_pert).rev().find(|&kp| fits(1, kp, resident)) else {
                continue;
            };
            // Not monotone in w: a single block needs no second row.
            let widest = (1..=top).rev().find(|&w| fits(w, pass, resident));
            return widest.map(|w| phase(w, pass, resident));
        }
        None
    }

    /// The occupied orbitals a block holds; 0 for a phase with no task.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// The most perturbations a pass takes; the last pass is ragged. 0 for
    /// a phase with no task.
    #[must_use]
    pub fn pass(&self) -> usize {
        self.pass
    }

    /// Whether `B_ia` and a pass's `B̃^x` are held whole on the device,
    /// each block a slice of them; otherwise blocks are uploaded in turn.
    #[must_use]
    pub fn resident(&self) -> bool {
        self.resident
    }

    /// The blocks I of the walk: `n_occ` over the width, rounded up; 0 for
    /// a phase with no task.
    #[must_use]
    pub fn blocks(&self) -> usize {
        if self.width == 0 {
            0
        } else {
            self.n_occ.div_ceil(self.width)
        }
    }

    /// The tasks a deal goes by, a pass's block each: the passes, `n_pert`
    /// over the pass rounded up, times the blocks.
    #[must_use]
    pub fn tasks(&self) -> usize {
        if self.width == 0 {
            0
        } else {
            self.n_pert.div_ceil(self.pass) * self.blocks()
        }
    }

    /// The perturbations pass `pass` takes.
    fn pass_len(&self, pass: usize) -> usize {
        self.pass.min(self.n_pert - self.pass * pass)
    }

    /// The doubles of a block's two shares of one perturbation's density,
    /// P^x_ij's `n_occ²` then P^x_ab's `n_vir²`. The host buffer
    /// [`deal`](ResponsePhase::deal) cuts and [`add`](ResponsePhase::add)
    /// reads holds `n_pert` [`blocks`](ResponsePhase::blocks) of them.
    #[must_use]
    pub fn shares_len(&self) -> usize {
        self.n_occ * self.n_occ + self.n_vir * self.n_vir
    }

    /// The doubles of `B_ia`'s part of the scratch, and of each `B̃^x`'s:
    /// whole, or two blocks.
    fn b_len(&self) -> usize {
        let run = self.n_aux * self.n_vir;
        if self.resident {
            run * self.n_occ
        } else {
            2 * run * self.width
        }
    }

    /// The doubles of one row of tiles, a block's against every occupied
    /// orbital.
    fn row_len(&self) -> usize {
        self.width * self.n_occ * self.n_vir * self.n_vir
    }

    /// The device scratch [`run_share`](ResponsePhase::run_share) takes,
    /// in doubles, so eight times it is the bytes the phase uses of its
    /// grant: the results, `B_ia`'s and the pass's `B̃^x`'s shares, then
    /// the rows. 0 for a phase with no task.
    #[must_use]
    pub fn device_len(&self) -> usize {
        if self.width == 0 {
            return 0;
        }
        let rows = 1 + usize::from(self.blocks() > 1) + self.pass;
        self.landing_len() + (1 + self.pass) * self.b_len() + rows * self.row_len()
    }

    /// The pinned staging [`run_share`](ResponsePhase::run_share) takes,
    /// in doubles: one block of `B_ia` or of a `B̃^x`, on its way up.
    #[must_use]
    pub fn staging_len(&self) -> usize {
        self.n_aux * self.n_vir * self.width
    }

    /// The pinned landing [`run_share`](ResponsePhase::run_share) takes,
    /// in doubles: a task's results, each of a pass's perturbations' two
    /// shares then each one's Γ^x_I, on their way down. 0 for a phase with
    /// no task.
    #[must_use]
    pub fn landing_len(&self) -> usize {
        self.pass * (self.shares_len() + self.staging_len())
    }

    /// The host ends of every task, dealt over `n` GPUs: element `k` is
    /// GPU `k`'s, what its [`run_share`](ResponsePhase::run_share) takes,
    /// the tasks `p ≡ k (mod n)` in order. Task `p` is pass `p / blocks`'s
    /// block `p mod blocks`; its host end is a pair of its pass's
    /// perturbations' parts of `gamma`, one each in order, and its part of
    /// `shares`. A GPU past the last task has none.
    ///
    /// `gamma` is the host's Γ^x of every perturbation in turn, each laid
    /// out as `B_ia`, `n_aux × n_occ × n_vir` with `Γ^x_Q,ia` at
    /// `Q + n_aux (a + n_vir i)`, so a block's part is its orbitals'
    /// contiguous run. `shares` holds `n_pert` times
    /// [`blocks`](ResponsePhase::blocks) times
    /// [`shares_len`](ResponsePhase::shares_len) doubles, laid out by task
    /// and within a task by perturbation, with no trace of the deal, for
    /// [`add`](ResponsePhase::add). Neither's contents are read.
    ///
    /// ```
    /// use fb_mp2::ResponsePhase;
    ///
    /// // Three occupied orbitals in blocks of one and one perturbation a
    /// // pass, two perturbations: six tasks, over four GPUs.
    /// let (q, o, v) = (5, 3, 4);
    /// let phase = ResponsePhase::new(q, o, v, 2, ResponsePhase::least_bytes(q, o, v)).unwrap();
    /// assert_eq!((phase.width(), phase.pass(), phase.tasks()), (1, 1, 6));
    /// let mut gamma = [0.0; 2 * 5 * 3 * 4];
    /// let mut shares = [0.0; 2 * 3 * 25];
    /// let mut dealt = phase.deal(4, &mut gamma, &mut shares);
    /// assert_eq!(dealt.iter().map(Vec::len).collect::<Vec<_>>(), [2, 2, 1, 1]);
    /// // GPU 0's second task is task 4: the second perturbation's block 1.
    /// dealt[0][1].0[0].fill(1.0);
    /// dealt[0][1].1.fill(2.0);
    /// assert_eq!((gamma[79], gamma[80], gamma[99], gamma[100]), (0.0, 1.0, 1.0, 0.0));
    /// assert_eq!((shares[99], shares[100], shares[124], shares[125]), (0.0, 2.0, 2.0, 0.0));
    /// ```
    #[debug_requires(lt!(0, n), "a GPU at least")]
    #[debug_requires(
        eq!(gamma.len(), self.n_pert * self.n_aux * self.n_occ * self.n_vir),
        "Γ is n_pert × n_aux × n_occ × n_vir"
    )]
    #[debug_requires(
        eq!(shares.len(), self.n_pert * self.blocks() * self.shares_len()),
        "shares holds every perturbation's blocks' two shares"
    )]
    #[must_use]
    #[expect(
        clippy::type_complexity,
        reason = "a task's host ends, as run_share takes them"
    )]
    pub fn deal<'a>(
        &self,
        n: usize,
        gamma: &'a mut [f64],
        shares: &'a mut [f64],
    ) -> Vec<Vec<(Vec<&'a mut [f64]>, &'a mut [f64])>> {
        let mut dealt: Vec<Vec<_>> = (0..n).map(|_| Vec::new()).collect();
        if self.width == 0 {
            return dealt;
        }
        let blocks = self.blocks();
        let mut rest = shares;
        let mut tasks: Vec<_> = (0..self.tasks())
            .map(|p| {
                let len = self.pass_len(p / blocks) * self.shares_len();
                let (mine, tail) = std::mem::take(&mut rest).split_at_mut(len);
                rest = tail;
                (Vec::new(), mine)
            })
            .collect();
        let each = self.n_aux * self.n_occ * self.n_vir;
        for (x, gamma) in gamma.chunks_mut(each).enumerate() {
            for (block, run) in gamma.chunks_mut(self.staging_len()).enumerate() {
                tasks[x / self.pass * blocks + block].0.push(run);
            }
        }
        for (p, task) in tasks.into_iter().enumerate() {
            dealt[p % n].push(task);
        }
        dealt
    }

    /// Enqueue one GPU's share of the phase on `gpu`'s stream and bring
    /// its results down: `share` is `(k, n)`, GPU `k` of the `n` the phase
    /// is dealt over, its tasks those `p ≡ k (mod n)`, and `tasks` their
    /// host ends in order, as [`deal`](ResponsePhase::deal) cut them. For
    /// each, its pass's rows, launches and gemms, then each perturbation's
    /// Γ^x_I into the task's slices and its shares of P^x_ij and P^x_ab
    /// into its shares, `n_occ × n_occ` then `n_vir × n_vir`, both
    /// column-major, a perturbation after another. A share with no task
    /// does nothing. One GPU's run is the share `(0, 1)`.
    ///
    /// Every argument but `b_ia` and `b_x` is this GPU's own. The shares
    /// are independent, so one may be enqueued beside another, each from
    /// its GPU's thread.
    ///
    /// `b_ia` is laid out as [`DensityPhase::run_share`](crate::DensityPhase::run_share)'s,
    /// `B_Q,ia` at `Q + n_aux (a + n_vir i)`, and `b_x` is every
    /// perturbation's `B̃^x` in turn, each laid out as `b_ia`. `eps_occ`
    /// and `eps_vir` are the active orbitals' energies on the device;
    /// `f_oo` and `f_vv` every perturbation's F̃^x blocks in turn,
    /// `n_occ × n_occ` and `n_vir × n_vir`, column-major and symmetric.
    /// `scratch` is [`device_len`](ResponsePhase::device_len) doubles,
    /// `staging` [`staging_len`](ResponsePhase::staging_len) and `landing`
    /// [`landing_len`](ResponsePhase::landing_len); none's contents on
    /// entry are read, and both pinned buffers are handed back, staging
    /// first.
    ///
    /// The pinned buffers are rings of one on `ring`, as
    /// [`DensityPhase::run_share`](crate::DensityPhase::run_share)'s: a
    /// block goes up forked from the GPU's stream and joined back, and a
    /// task's results come down behind its last gemm, the host waiting on
    /// that copy once the next task is enqueued, never on the GPU's stream
    /// (`docs/gpu_layer.md`, "The runtime").
    ///
    /// # Errors
    /// `Unsupported` for a block's `n_occ` rows of tiles past the launch's
    /// `i32`. An enqueue's failure, or a fault a wait on a pinned buffer's
    /// copy surfaces; the buffer is then leaked, since a copy of it may
    /// still run.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(b_ia.len(), self.n_aux * self.n_occ * self.n_vir)
            && eq!(b_x.len(), self.n_pert * b_ia.len()),
        "B_ia is n_aux × n_occ × n_vir, and B̃^x as many a perturbation"
    )]
    #[debug_requires(
        eq!(eps_occ.len(), self.n_occ) && eq!(eps_vir.len(), self.n_vir),
        "an energy an active orbital"
    )]
    #[debug_requires(
        eq!(f_oo.len(), self.n_pert * self.n_occ * self.n_occ)
            && eq!(f_vv.len(), self.n_pert * self.n_vir * self.n_vir),
        "two Fock blocks a perturbation"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), staging.len())
            && le!(self.landing_len(), landing.len()),
        "the scratch, the staging and the landing hold what the phase declared"
    )]
    #[debug_requires(
        eq!(tasks.len(), (self.tasks() + share.1 - 1 - share.0) / share.1),
        "tasks holds the share's tasks, as deal cut them"
    )]
    #[expect(clippy::too_many_arguments, reason = "the phase's inputs and buffers")]
    #[expect(clippy::too_many_lines, reason = "one task's walk, in its order")]
    pub fn run_share<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: H,
        landing: H,
        b_ia: &[f64],
        b_x: &[f64],
        eps_occ: &impl DeviceSlice<f64>,
        eps_vir: &impl DeviceSlice<f64>,
        f_oo: &impl DeviceSlice<f64>,
        f_vv: &impl DeviceSlice<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
        tasks: &mut [(Vec<&mut [f64]>, &mut [f64])],
    ) -> Result<(H, H)> {
        let (q, o, v, w, kp) = (self.n_aux, self.n_occ, self.n_vir, self.width, self.pass);
        let (k, n_gpus) = share;
        if w == 0 || tasks.is_empty() {
            return Ok((staging, landing));
        }
        // One occupied orbital's B_i and Γ_i; a tile; an orbital's row of
        // tiles; a block's row; the two shares; B_ia's part.
        let (run, tile) = (q * v, v * v);
        let slab = o * tile;
        let row_len = self.row_len();
        let shares = self.shares_len();
        let (b_len, blocks, whole) = (self.b_len(), self.blocks(), q * o * v);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "ResponsePhase::new's contract, and its refusal of a row's n_occ n_vir² past i32"
        )]
        let (qi, oi, vi, tile_i, slab_i) = (q as i32, o as i32, v as i32, tile as i32, slab as i32);
        let tile_l = i64::from(tile_i);
        // The energies as one slice type, for the launch's one parameter.
        let (eps_occ, eps_vir) = (part(eps_occ, 0, o), part(eps_vir, 0, v));
        let energies = Some((&eps_occ, &eps_vir));
        let unit: Option<(&Part<'_, f64>, &Part<'_, f64>)> = None;
        let (mut results, mut rest) = split_at_mut(scratch, self.landing_len());
        let (mut b, mut rest) = split_at_mut(&mut rest, b_len);
        let (mut bx, mut rest) = split_at_mut(&mut rest, kp * b_len);
        let (mut t_row, mut rest) = split_at_mut(&mut rest, row_len);
        let other_len = if blocks > 1 { row_len } else { 0 };
        let (mut other, mut n_rows) = split_at_mut(&mut rest, other_len);
        // Resident, B_ia whole ahead of the first task, the first copy
        // forked behind what the caller enqueued on the scratch.
        let mut staging = if self.resident {
            let len = run * o;
            Ring::upload_chunked(
                gpu.stream(),
                ring,
                staging,
                &b_ia[..len],
                &mut part_mut(&mut b, 0, len),
                true,
            )?
        } else {
            Ring::Home(staging)
        };
        let mut landing = Ring::<H, false>::Home(landing);
        // Where blocks I and J of B_ia, or of a B̃^x, lie in their part:
        // slices of it, or the two streamed blocks, the diagonal's both I's.
        let at = |i0: usize, j0: usize| match (self.resident, j0 == i0) {
            (true, _) => (run * i0, run * j0),
            (false, true) => (0, 0),
            (false, false) => (0, run * w),
        };
        let mut loaded = None;
        for at_task in 0..tasks.len() {
            let p = k + n_gpus * at_task;
            let (pass, block) = (p / blocks, p % blocks);
            let (x0, kx) = (pass * kp, self.pass_len(pass));
            let (i0, ni) = (w * block, w.min(o - w * block));
            // Resident, the pass's B̃^x whole at its first task here, forked
            // behind the tasks before, which read the last pass's.
            if self.resident && loaded != Some(pass) {
                for xl in 0..kx {
                    let dst = &mut part_mut(&mut bx, b_len * xl, run * o);
                    let src = &b_x[whole * (x0 + xl)..][..run * o];
                    staging = Ring::upload_chunked(
                        gpu.stream(),
                        ring,
                        staging.home()?,
                        src,
                        dst,
                        xl == 0,
                    )?;
                }
                loaded = Some(pass);
            }
            gpu.stream()
                .zero(&mut part_mut(&mut n_rows, 0, kx * row_len))?;
            // Every other block's row of t, then I's own, which stays in
            // t_row: each block's share of Σ_k F_ik t_kj into the N^x.
            for kb in (0..blocks).filter(|&kb| kb != block).chain([block]) {
                let own = kb == block;
                let (k0, nk) = (w * kb, w.min(o - w * kb));
                if !self.resident {
                    let dst = &mut part_mut(&mut b, 0, run * nk);
                    staging = Ring::upload(
                        gpu.stream(),
                        ring,
                        staging.fill(&b_ia[run * k0..][..run * nk])?,
                        dst,
                        true,
                    )?;
                    for xl in (0..kx).filter(|_| own) {
                        let dst = &mut part_mut(&mut bx, b_len * xl, run * nk);
                        let src = &b_x[whole * (x0 + xl) + run * k0..][..run * nk];
                        staging = Ring::upload(gpu.stream(), ring, staging.fill(src)?, dst, true)?;
                    }
                }
                let mut row = part_mut(if own { &mut t_row } else { &mut other }, 0, nk * slab);
                for j0 in (0..o).step_by(w) {
                    let nj = w.min(o - j0);
                    if !self.resident && j0 != k0 {
                        let dst = &mut part_mut(&mut b, run * w, run * nj);
                        staging = Ring::upload(
                            gpu.stream(),
                            ring,
                            staging.fill(&b_ia[run * j0..][..run * nj])?,
                            dst,
                            true,
                        )?;
                        for xl in (0..kx).filter(|_| own) {
                            let dst = &mut part_mut(&mut bx, b_len * xl + run * w, run * nj);
                            let src = &b_x[whole * (x0 + xl) + run * j0..][..run * nj];
                            staging =
                                Ring::upload(gpu.stream(), ring, staging.fill(src)?, dst, true)?;
                        }
                    }
                    let (at_k, at_j) = at(k0, j0);
                    let b_j = part(&b, at_j, run * nj);
                    #[expect(
                        clippy::cast_possible_truncation,
                        clippy::cast_possible_wrap,
                        reason = "ResponsePhase::new's contract and refusal: at most a row's n_occ n_vir²"
                    )]
                    let cols = (nj * v) as i32;
                    // (ka|jb) for an orbital k of the block against J.
                    for kl in 0..nk {
                        let b_k = part(&b, at_k + run * kl, run);
                        let out = &mut part_mut(&mut row, slab * kl + tile * j0, tile * nj);
                        gpu.gemm(
                            OP_T, OP_N, vi, cols, qi, 1.0, &b_k, qi, &b_j, qi, 0.0, out, vi,
                        )?;
                    }
                    #[expect(
                        clippy::cast_possible_truncation,
                        clippy::cast_possible_wrap,
                        reason = "ResponsePhase::new's contract and refusal: a block lies in the occupied orbitals"
                    )]
                    let (block_k, block_j) = ((k0 as i32, nk as i32), (j0 as i32, nj as i32));
                    combine_tiles(
                        gpu,
                        oi,
                        vi,
                        block_k,
                        block_j,
                        (1.0, 0.0),
                        energies,
                        &mut row,
                    )?;
                    // The own row's (ia|jb)^x, B̃^x_iᵀ B_J + B_iᵀ B̃^x_J.
                    for xl in (0..kx).filter(|_| own) {
                        let bx_j = part(&bx, b_len * xl + at_j, run * nj);
                        for il in 0..nk {
                            let b_i = part(&b, at_k + run * il, run);
                            let bx_i = part(&bx, b_len * xl + at_k + run * il, run);
                            let at_out = row_len * xl + slab * il + tile * j0;
                            let out = &mut part_mut(&mut n_rows, at_out, tile * nj);
                            gpu.gemm(
                                OP_T, OP_N, vi, cols, qi, 1.0, &bx_i, qi, &b_j, qi, 1.0, out, vi,
                            )?;
                            gpu.gemm(
                                OP_T, OP_N, vi, cols, qi, 1.0, &b_i, qi, &bx_j, qi, 1.0, out, vi,
                            )?;
                        }
                    }
                }
                // N^x_I −= t_K F^x_I,Kᵀ: the row as a (n_occ n_vir²) × nk
                // matrix against F^x's rows I and columns K.
                for xl in 0..kx {
                    let f = part(f_oo, o * o * (x0 + xl) + i0 + o * k0, o * (nk - 1) + ni);
                    let out = &mut part_mut(&mut n_rows, row_len * xl, ni * slab);
                    #[expect(
                        clippy::cast_possible_truncation,
                        clippy::cast_possible_wrap,
                        reason = "ResponsePhase::new's contract and refusal: each is at most n_occ"
                    )]
                    let (nii, nki) = (ni as i32, nk as i32);
                    gpu.gemm(
                        OP_N, OP_T, slab_i, nii, nki, -1.0, &row, slab_i, &f, oi, 1.0, out, slab_i,
                    )?;
                }
            }
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_possible_wrap,
                reason = "ResponsePhase::new's contract and refusal: a block lies in the occupied orbitals"
            )]
            let block_i = (i0 as i32, ni as i32);
            let every = (0, oi);
            for xl in 0..kx {
                let f_o = part(f_oo, o * o * (x0 + xl), o * o);
                let f_v = part(f_vv, v * v * (x0 + xl), v * v);
                for il in 0..ni {
                    let t_i = part(&t_row, slab * il, slab);
                    let out = &mut part_mut(&mut n_rows, row_len * xl + slab * il, slab);
                    // − t_i F_oo, + F_vv t_ij, + t_ij F_vv.
                    gpu.gemm(
                        OP_N, OP_N, tile_i, oi, oi, -1.0, &t_i, tile_i, &f_o, oi, 1.0, out, tile_i,
                    )?;
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        vi,
                        oi * vi,
                        vi,
                        1.0,
                        &f_v,
                        vi,
                        &t_i,
                        vi,
                        1.0,
                        out,
                        vi,
                    )?;
                    gpu.gemm_strided_batched(
                        OP_N, OP_N, vi, vi, vi, 1.0, &t_i, vi, tile_l, &f_v, vi, 0, 1.0, out, vi,
                        tile_l, oi,
                    )?;
                }
                let n_x = &mut part_mut(&mut n_rows, row_len * xl, ni * slab);
                combine_tiles(gpu, oi, vi, block_i, every, (1.0, 0.0), energies, n_x)?;
                combine_tiles(gpu, oi, vi, block_i, every, (2.0, -1.0), unit, n_x)?;
            }
            let t_i = &mut part_mut(&mut t_row, 0, ni * slab);
            combine_tiles(gpu, oi, vi, block_i, every, (2.0, -1.0), unit, t_i)?;
            // Γ^x_i = Σ_J (B_J T̃^x_i,Jᵀ + B̃^x_J T̃_i,Jᵀ), the first column
            // block's overwriting what the task before left. Streamed, B_I
            // and the B̃^x_I are in their first slots from the row above.
            for j0 in (0..o).step_by(w) {
                let nj = w.min(o - j0);
                if !self.resident && j0 != i0 {
                    let dst = &mut part_mut(&mut b, run * w, run * nj);
                    staging = Ring::upload(
                        gpu.stream(),
                        ring,
                        staging.fill(&b_ia[run * j0..][..run * nj])?,
                        dst,
                        true,
                    )?;
                    for xl in 0..kx {
                        let dst = &mut part_mut(&mut bx, b_len * xl + run * w, run * nj);
                        let src = &b_x[whole * (x0 + xl) + run * j0..][..run * nj];
                        staging = Ring::upload(gpu.stream(), ring, staging.fill(src)?, dst, true)?;
                    }
                }
                let (_, at_j) = at(i0, j0);
                let b_j = part(&b, at_j, run * nj);
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_possible_wrap,
                    reason = "ResponsePhase::new's contract and refusal: at most a row's n_occ n_vir²"
                )]
                let cols = (nj * v) as i32;
                let beta = if j0 == 0 { 0.0 } else { 1.0 };
                for xl in 0..kx {
                    let bx_j = part(&bx, b_len * xl + at_j, run * nj);
                    for il in 0..ni {
                        let at_tiles = slab * il + tile * j0;
                        let tt_x = part(&n_rows, row_len * xl + at_tiles, tile * nj);
                        let tt = part(&t_row, at_tiles, tile * nj);
                        let at_gamma = kp * shares + w * run * xl + run * il;
                        let out = &mut part_mut(&mut results, at_gamma, run);
                        gpu.gemm(
                            OP_N, OP_T, qi, vi, cols, 1.0, &b_j, qi, &tt_x, vi, beta, out, qi,
                        )?;
                        gpu.gemm(
                            OP_N, OP_T, qi, vi, cols, 1.0, &bx_j, qi, &tt, vi, 1.0, out, qi,
                        )?;
                    }
                }
            }
            // T̃ to X, and each T̃^x to X^x; the shares are then Gram
            // products of the two.
            let tiles_i = i32::try_from(ni * o).map_err(|_| {
                Error::unsupported(format!(
                    "the MP2 response: a block's {ni} × {o} tiles are past the launch's i32"
                ))
            })?;
            density_factors(gpu, vi, tiles_i, &mut part_mut(&mut t_row, 0, ni * slab))?;
            for xl in 0..kx {
                let n_x = &mut part_mut(&mut n_rows, row_len * xl, ni * slab);
                density_factors(gpu, vi, tiles_i, n_x)?;
                for il in 0..ni {
                    let x_i = part(&t_row, slab * il, slab);
                    let xx_i = part(&n_rows, row_len * xl + slab * il, slab);
                    let beta = if il == 0 { 0.0 } else { 1.0 };
                    let p_ij = &mut part_mut(&mut results, shares * xl, o * o);
                    for (l, r, beta) in [(&xx_i, &x_i, beta), (&x_i, &xx_i, 1.0)] {
                        gpu.gemm(
                            OP_T, OP_N, oi, oi, tile_i, -2.0, l, tile_i, r, tile_i, beta, p_ij, oi,
                        )?;
                    }
                    let p_ab = &mut part_mut(&mut results, shares * xl + o * o, tile);
                    for (l, r, beta) in [(&xx_i, &x_i, beta), (&x_i, &xx_i, 1.0)] {
                        gpu.gemm(
                            OP_N,
                            OP_T,
                            vi,
                            vi,
                            oi * vi,
                            2.0,
                            l,
                            vi,
                            r,
                            vi,
                            beta,
                            p_ab,
                            vi,
                        )?;
                    }
                }
            }
            // The task before's results, landed while this one was
            // enqueued: out of the landing buffer before it is rewritten.
            let host = match landing {
                Ring::Home(host) => host,
                copy => self.land(copy.home()?, &mut tasks[at_task - 1]),
            };
            let down = part(&results, 0, kp * shares + w * run * kx);
            landing = Ring::download(gpu.stream(), ring, host, &down)?;
        }
        let staging = staging.home()?;
        // The last task's results; a share with a task has enqueued one.
        let last = tasks.len() - 1;
        let landing = match landing {
            Ring::Home(host) => host,
            copy => self.land(copy.home()?, &mut tasks[last]),
        };
        Ok((staging, landing))
    }

    /// A task's results out of the landing buffer into its host ends: the
    /// pass's perturbations' shares from its head, then each one's Γ^x_I
    /// from its slot; the buffer, to be rewritten.
    fn land<H: DerefMut<Target = [f64]>>(
        &self,
        host: H,
        task: &mut (Vec<&mut [f64]>, &mut [f64]),
    ) -> H {
        let (gamma, shares) = task;
        shares.copy_from_slice(&host[..shares.len()]);
        let slots = self.pass * self.shares_len();
        for (xl, gamma) in gamma.iter_mut().enumerate() {
            let len = gamma.len();
            gamma.copy_from_slice(&host[slots + self.staging_len() * xl..][..len]);
        }
        host
    }

    /// P^x_ij and P^x_ab of every perturbation in turn, from every task's
    /// shares: `shares` as [`deal`](ResponsePhase::deal) cut it and every
    /// GPU's [`run_share`](ResponsePhase::run_share) filled it, each
    /// perturbation's blocks added in block order from zero, whatever the
    /// GPU count and the deal. `p_ij` is `n_pert` matrices of
    /// `n_occ × n_occ` and `p_ab` of `n_vir × n_vir`; with no task both
    /// are zeroed.
    ///
    /// ```
    /// use fb_mp2::ResponsePhase;
    ///
    /// // One occupied orbital, two virtuals, two perturbations in one
    /// // pass: one task, perturbation 0's shares then 1's.
    /// let phase = ResponsePhase::new(3, 1, 2, 2, usize::MAX).unwrap();
    /// assert_eq!(phase.tasks(), 1);
    /// let shares = [-3.0, 1.0, 0.5, 0.5, 2.0, -1.0, 4.0, 0.0, 0.0, 5.0];
    /// let (mut p_ij, mut p_ab) = ([f64::NAN; 2], [f64::NAN; 8]);
    /// phase.add(&shares, &mut p_ij, &mut p_ab);
    /// assert_eq!(p_ij, [-3.0, -1.0]);
    /// assert_eq!(p_ab, [1.0, 0.5, 0.5, 2.0, 4.0, 0.0, 0.0, 5.0]);
    /// ```
    #[debug_requires(
        eq!(shares.len(), self.n_pert * self.blocks() * self.shares_len()),
        "shares holds every perturbation's blocks' two shares"
    )]
    #[debug_requires(
        eq!(p_ij.len(), self.n_pert * self.n_occ * self.n_occ)
            && eq!(p_ab.len(), self.n_pert * self.n_vir * self.n_vir),
        "P^x_ij is n_occ × n_occ and P^x_ab n_vir × n_vir, n_pert of each"
    )]
    pub fn add(&self, shares: &[f64], p_ij: &mut [f64], p_ab: &mut [f64]) {
        p_ij.fill(0.0);
        p_ab.fill(0.0);
        if self.width == 0 {
            return;
        }
        let (oo, vv, each) = (
            self.n_occ * self.n_occ,
            self.n_vir * self.n_vir,
            self.shares_len(),
        );
        let blocks = self.blocks();
        for x in 0..self.n_pert {
            let (pass, xl) = (x / self.pass, x % self.pass);
            let kx = self.pass_len(pass);
            let (p_ij, p_ab) = (&mut p_ij[oo * x..][..oo], &mut p_ab[vv * x..][..vv]);
            for block in 0..blocks {
                let at = each * (pass * self.pass * blocks + block * kx + xl);
                let (s_ij, s_ab) = shares[at..][..each].split_at(oo);
                p_ij.iter_mut().zip(s_ij).for_each(|(sum, s)| *sum += s);
                p_ab.iter_mut().zip(s_ab).for_each(|(sum, s)| *sum += s);
            }
        }
    }
}
