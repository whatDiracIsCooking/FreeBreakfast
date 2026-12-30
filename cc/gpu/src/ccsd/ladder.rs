//! The ladder phase of the CCSD residual, dealt by virtual block pair over
//! every GPU.
//!
//! It is the particle-particle term `Ω^lad_ij^ab = Σ_cd x_ij^cd (ac|bd)~`
//! over the dressed virtual-virtual block, dealt by virtual block pair over
//! every GPU, and the host's layout of what the tasks leave: [`LadderPhase`]
//! (`docs/ccsd.md`, "The phases"); and the same walk over the EOM-CCSD right
//! sigma's mixed tile of two slabs (`docs/eom_ccsd.md`, "The right sigma").
//! Written from the safe wrappers alone.

#![forbid(unsafe_code)]

use std::ops::{Deref, DerefMut};

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, fits_i32, le, lt};
use fb_core_gpu::budget::HeapBuf;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T,
    Part, PartMut, Ring, part, part_mut, split_at_mut,
};
use fb_core_gpu::scope;
use fb_recipes::einsum::{Block, contract, permute};

use crate::ccsd::Vv;

/// The contraction of a task's tile with the amplitudes: the tile is
/// `[a, c, b, d]` as its gemm leaves it, the slice `[i, j, a, b]`.
const SPEC: &str = "ijcd,acbd->ijab";

/// The ladder phase of a closed-shell DF-CCSD residual, cut from the
/// device bytes its caller grants: the virtual block width and which of
/// two regimes it runs in.
///
/// For an amplitude-shaped tensor `x`, `n_occ × n_occ × n_vir × n_vir`
/// with the pair symmetry `x_ij^cd = x_ji^dc` (`t2`, or Λ's and the
/// densities' tensors in its place), the phase forms
///
/// ```text
/// Ω^lad_ij^ab = Σ_cd x_ij^cd (ac|bd)~        (ac|bd)~ = Σ_Q B̃_Q,ac B̃_Q,bd
/// ```
///
/// over the dressed virtual-virtual block `B̃_vv`. A task is
/// a virtual block pair `(A, B)`, `A ≥ B`, of `width` virtuals a block
/// and the last one ragged, in the walk's order, A ascending and B
/// ascending within it. It forms its tile `(Ac|Bd)~`, `|A| |B| n_vir²`
/// doubles, by one gemm over blocks A and B of `B̃_vv`, contracts it with
/// `x` into the slice `Ω^lad[:, :, A, B]`, and for `A > B` lays out the
/// mirror `Ω^lad[:, :, B, A]` from the same slice: `Ω^lad_ij^ba =
/// Ω^lad_ji^ab` by `x`'s pair symmetry and `(ac|bd)~ = (bd|ac)~`. Each
/// slice is one task's. No `(ac|bd)~` is held past one task's tile.
///
/// A block is at most `n_occ` virtuals wide, so a tile is never larger
/// than `x`: the bound is the rule that no four-index tensor past
/// `o² v²` is held (`docs/ccsd.md`, "The decisions"), not a tuned width,
/// and it holds on any card. Under it the phase takes the widest block
/// its grant holds: the tile's flops, `n_aux n_vir⁴ / 2` and
/// `n_occ² n_vir⁴` over the walk, do not depend on the width, and a wider
/// block is fewer, larger gemms.
///
/// Its device scratch is `B̃_vv`'s share, the tile, the tile laid out for
/// the contraction's gemm (none at a width of one, where it already lies
/// so), and the slice and its mirror, `2 n_occ² width²` doubles.
/// **Resident**, when `B̃_vv` fits whole beside the rest at a width of
/// one: `B̃_vv` goes up once, each block ahead of the first task that
/// reads it, and each block is a slice of it. **Streamed** otherwise: the
/// scratch holds two blocks, A's uploaded once a row of block pairs and
/// B's once an off-diagonal block pair. Either way `B̃_vv` goes up from
/// its host slab ([`Vv::Host`]) through one pinned staging buffer a block
/// at a time. **In place** ([`in_place`](LadderPhase::in_place)), the
/// caller holds `B̃_vv` on the device ([`Vv::Device`]) and the scratch
/// none of it: nothing goes up, and each block is a slice of the
/// caller's. Each task's slices come down through one pinned landing
/// buffer, or stay on the device
/// ([`run_share_into`](LadderPhase::run_share_into)).
///
/// **Over several GPUs** the block pairs are independent tasks, dealt in
/// the walk's order, block pair `p` GPU `p mod n`'s
/// ([`run_share`](LadderPhase::run_share)), as
/// `fb_mp2::PairPhase::run_share` deals its block pairs. One phase serves
/// them all: the caller cuts it from the smallest grant any GPU has, so
/// the width, the regime and so the tasks are the same on every GPU.
/// Each GPU holds `x` itself; nothing crosses between GPUs.
/// [`deal`](LadderPhase::deal) hands each GPU the host ends of its own
/// tasks, parts of one buffer laid out by task, which
/// [`gather`](LadderPhase::gather) lays out as `Ω^lad`: the result holds
/// no trace of the deal, so it is the same on any GPU count.
///
/// **Over two slabs** ([`run_mixed_share`](LadderPhase::run_mixed_share)),
/// the EOM-CCSD right sigma's mixed tile `(Ac|Bd)ˣ` of `B̃ˣ_vv` and
/// `B̃_vv` (`docs/eom_ccsd.md`, "The right sigma"): the same walk, deal and
/// slices, the phase cut for the two slabs' rows together; and the right
/// sigma's whole ladder term, R2's tile and then the mixed one into each
/// slice ([`run_sigma_share`](LadderPhase::run_sigma_share),
/// [`run_sigma_share_into`](LadderPhase::run_sigma_share_into)).
///
/// ```
/// use fb_cc::ccsd::ladder::LadderPhase;
///
/// // 80 aux functions, 4 active occupied orbitals, 10 virtuals.
/// let (q, o, v) = (80, 4, 10);
/// // Everything fits: B_vv resident, blocks as wide as the occupied count.
/// let phase = LadderPhase::new(q, o, v, usize::MAX).unwrap();
/// assert!(phase.resident() && phase.width() == 4 && phase.tasks() == 6);
/// // B_vv, the tile and its laid-out copy, the slice and its mirror.
/// let tile = 4 * 4 * v * v;
/// assert_eq!(phase.device_len(), q * v * v + 2 * tile + 2 * o * o * 4 * 4);
/// // The least it runs at: two virtuals' rows of B_vv, a tile of one
/// // pair of virtuals, which needs no laying out, and two slices.
/// let least = LadderPhase::least_bytes(q, o, v);
/// assert_eq!(least, 8 * (2 * q * v + v * v + 2 * o * o));
/// let phase = LadderPhase::new(q, o, v, least).unwrap();
/// assert!(!phase.resident() && phase.width() == 1 && phase.tasks() == 55);
/// // A byte under it is refused, naming both.
/// let refused = LadderPhase::new(q, o, v, least - 1).unwrap_err();
/// assert!(refused.to_string().contains(&format!("{} bytes", least - 1)));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LadderPhase {
    n_aux: usize,
    n_occ: usize,
    n_vir: usize,
    width: usize,
    resident: bool,
    in_place: bool,
}

/// Where a share's slices go: down through the landing into each task's
/// host end, or into `Ω^lad` on the device.
enum Lands<'t, 'u, 'o, L> {
    Host(L, &'t mut [&'u mut [f64]]),
    Device(&'t mut PartMut<'o, f64>),
}

impl LadderPhase {
    /// The fewest device bytes the phase runs at, [`LadderPhase::new`]'s
    /// floor: a width of one, so two virtuals' `n_aux × n_vir` rows of
    /// `B̃_vv` (one, of a lone virtual), a tile of `n_vir²` and a slice and
    /// its mirror, `2 n_occ²` doubles. `usize::MAX` when that is past a
    /// `usize`, or `n_occ²` or `n_vir²` past the contraction's 32-bit gemm
    /// extents, which no grant holds; 0 with no auxiliary function,
    /// occupied orbital or virtual.
    #[must_use]
    pub fn least_bytes(n_aux: usize, n_occ: usize, n_vir: usize) -> usize {
        let (q, o, v) = (n_aux as u128, n_occ as u128, n_vir as u128);
        if q * o * v == 0 {
            return 0;
        }
        if o * o > i32::MAX as u128 || v * v > i32::MAX as u128 {
            return usize::MAX;
        }
        let words = v.min(2) * q * v + v * v + 2 * o * o;
        usize::try_from(words.saturating_mul(size_of::<f64>() as u128)).unwrap_or(usize::MAX)
    }

    /// The phase over `n_occ` active occupied orbitals, `n_vir` virtuals
    /// and `n_aux` auxiliary functions, within `device_bytes` of device
    /// scratch: resident at the widest block that fits when `B̃_vv` fits
    /// whole beside a width of one's tile and slices, streamed at the
    /// widest block that fits otherwise; a block at most `n_occ` virtuals
    /// wide. With no auxiliary function, occupied orbital or virtual the
    /// phase has no task and takes nothing.
    ///
    /// # Errors
    /// [`ErrorKind::InvalidConfig`](fb_core::error_handling::ErrorKind)
    /// for a grant under [`least_bytes`](LadderPhase::least_bytes),
    /// naming both: the caller adds the name of the limit it cut the grant
    /// from.
    #[debug_requires(
        fits_i32!(n_aux) && fits_i32!(n_occ) && fits_i32!(n_vir),
        "the dimensions fit the gemm's 32-bit ones"
    )]
    pub fn new(
        n_aux: usize,
        n_occ: usize,
        n_vir: usize,
        device_bytes: usize,
    ) -> Result<LadderPhase> {
        let phase = |width: u128, resident| LadderPhase {
            n_aux,
            n_occ,
            n_vir,
            // At most n_occ.
            width: width as usize,
            resident,
            in_place: false,
        };
        let least = LadderPhase::least_bytes(n_aux, n_occ, n_vir);
        if device_bytes < least {
            return Err(Error::config(format!(
                "the CCSD ladder phase's grant is {device_bytes} bytes, under the {least} it runs at"
            )));
        }
        if least == 0 {
            return Ok(phase(0, true));
        }
        // No overflow below: v² and o² are under 2^31 (`least_bytes`), the
        // width at most o, and every term at most three factors under 2^31.
        let (q, o, v) = (n_aux as u128, n_occ as u128, n_vir as u128);
        let words = (device_bytes / size_of::<f64>()) as u128;
        let rest = |w: u128| Self::rest(o, v, w).0;
        let streamed = |w: u128| q * v * w * if v > w { 2 } else { 1 };
        let widest = |b_vv: &dyn Fn(u128) -> u128| {
            (1..=o.min(v).min(i32::MAX as u128 / v))
                .rev()
                .find(|&w| b_vv(w) + rest(w) <= words)
        };
        // A grant at the least holds width one streamed, by construction.
        let cut = (widest(&|_| q * v * v).map(|w| phase(w, true)))
            .or_else(|| widest(&streamed).map(|w| phase(w, false)))
            .unwrap_or(phase(1, false));
        Ok(cut)
    }

    /// The phase that reads the caller's `B̃_vv` on the device in place
    /// ([`Vv::Device`]), within `device_bytes` of device scratch beside
    /// it: the widest block that fits its tile, the tile laid out and the
    /// slices, at most `n_occ` virtuals wide. Its least is a width of
    /// one's, `n_vir² + 2 n_occ²` doubles. With no auxiliary function,
    /// occupied orbital or virtual the phase has no task and takes
    /// nothing.
    ///
    /// ```
    /// use fb_cc::ccsd::ladder::LadderPhase;
    ///
    /// let (q, o, v) = (80, 4, 10);
    /// let least = 8 * (v * v + 2 * o * o);
    /// let phase = LadderPhase::in_place(q, o, v, least).unwrap();
    /// assert!(phase.resident() && phase.width() == 1 && 8 * phase.device_len() == least);
    /// assert!(LadderPhase::in_place(q, o, v, least - 1).is_err());
    /// // Wide: the resident phase's blocks, none of B̃_vv in the scratch.
    /// let wide = LadderPhase::in_place(q, o, v, usize::MAX).unwrap();
    /// let resident = LadderPhase::new(q, o, v, usize::MAX).unwrap();
    /// assert_eq!(wide.width(), resident.width());
    /// assert_eq!(wide.device_len() + q * v * v, resident.device_len());
    /// ```
    ///
    /// # Errors
    /// [`ErrorKind::InvalidConfig`](fb_core::error_handling::ErrorKind)
    /// for a grant under that least, naming both.
    #[debug_requires(
        fits_i32!(n_aux) && fits_i32!(n_occ) && fits_i32!(n_vir),
        "the dimensions fit the gemm's 32-bit ones"
    )]
    pub fn in_place(
        n_aux: usize,
        n_occ: usize,
        n_vir: usize,
        device_bytes: usize,
    ) -> Result<LadderPhase> {
        let phase = |width: u128| LadderPhase {
            n_aux,
            n_occ,
            n_vir,
            // At most n_occ.
            width: width as usize,
            resident: true,
            in_place: true,
        };
        let (q, o, v) = (n_aux as u128, n_occ as u128, n_vir as u128);
        if q * o * v == 0 {
            return Ok(phase(0));
        }
        let words = (device_bytes / size_of::<f64>()) as u128;
        let (least, _) = Self::rest(o, v, 1);
        let widest = (1..=o.min(v).min(i32::MAX as u128 / v))
            .rev()
            .find(|&w| Self::rest(o, v, w).0 <= words);
        widest.map(phase).ok_or_else(|| {
            Error::config(format!(
                "the CCSD ladder phase's grant is {device_bytes} bytes, under the {} it runs at \
                 beside B_vv",
                least.saturating_mul(size_of::<f64>() as u128)
            ))
        })
    }

    /// The doubles beside `B̃_vv` at a width of `w`: the tile, its copy
    /// laid out where `w > 1`, and the slice and its mirror; and the
    /// tile's alone.
    fn rest(o: u128, v: u128, w: u128) -> (u128, u128) {
        let tile = w * w * v * v;
        (
            tile + if w > 1 { tile } else { 0 } + 2 * o * o * w * w,
            tile,
        )
    }

    /// The virtuals a block holds; 0 for a phase with no task.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Whether `B̃_vv` is held whole on the device, in the scratch or
    /// [in place](LadderPhase::in_place), each block a slice of it;
    /// otherwise blocks A and B are uploaded in turn.
    #[must_use]
    pub fn resident(&self) -> bool {
        self.resident
    }

    /// The block pairs of the walk, the tasks a deal goes by; 0 for a
    /// phase with no task.
    #[must_use]
    pub fn tasks(&self) -> usize {
        self.block_pairs().count()
    }

    /// The doubles of `B̃_vv`'s part of the scratch: none in place,
    /// `B̃_vv` whole, or two blocks of it (one, when a block is every
    /// virtual).
    fn b_len(&self) -> usize {
        let (run, w) = (self.n_aux * self.n_vir, self.width);
        if self.in_place {
            0
        } else if self.resident {
            run * self.n_vir
        } else {
            run * w * if self.n_vir > w { 2 } else { 1 }
        }
    }

    /// The doubles of a tile, and of its copy laid out for the
    /// contraction's gemm, which a width of one does not take: its tile,
    /// `[1, c, 1, d]`, already lies as the gemm reads it.
    fn tile_len(&self) -> (usize, usize) {
        let tile = self.width * self.width * self.n_vir * self.n_vir;
        (tile, if self.width > 1 { tile } else { 0 })
    }

    /// The device scratch [`run_share`](LadderPhase::run_share) takes, in
    /// doubles, so eight times it is the bytes the phase uses of its
    /// grant: `B̃_vv` whole or two blocks of it, the tile, its laid-out
    /// copy, then the slice and its mirror. 0 for a phase with no task.
    #[must_use]
    pub fn device_len(&self) -> usize {
        if self.width == 0 {
            return 0;
        }
        let (tile, laid) = self.tile_len();
        self.b_len() + tile + laid + self.landing_len()
    }

    /// The pinned staging [`run_share`](LadderPhase::run_share) takes, in
    /// doubles: one block of `B̃_vv`, on its way up; none in place.
    #[must_use]
    pub fn staging_len(&self) -> usize {
        if self.in_place {
            0
        } else {
            self.n_aux * self.n_vir * self.width
        }
    }

    /// The pinned landing [`run_share`](LadderPhase::run_share) takes, in
    /// doubles: a task's slice and its mirror, `2 n_occ² width²`, on their
    /// way down.
    #[must_use]
    pub fn landing_len(&self) -> usize {
        2 * self.n_occ * self.n_occ * self.width * self.width
    }

    /// The doubles of the host buffer [`deal`](LadderPhase::deal) cuts
    /// and [`gather`](LadderPhase::gather) reads: every task's slice,
    /// `n_occ² |A| |B|`, and for `A > B` its mirror, in the walk's order.
    #[must_use]
    pub fn slices_len(&self) -> usize {
        self.block_pairs()
            .map(|(_, a, b)| self.task_len(a, b))
            .sum()
    }

    /// The doubles a task of blocks `a` and `b`, each a first virtual and
    /// a width, leaves on the host: its slice, and its mirror off the
    /// diagonal.
    fn task_len(&self, a: (usize, usize), b: (usize, usize)) -> usize {
        let slice = self.n_occ * self.n_occ * a.1 * b.1;
        if a.0 == b.0 { slice } else { 2 * slice }
    }

    /// The block pairs `A ≥ B` in the walk's order, A ascending and B
    /// ascending within it, each with its index in that order, the one a
    /// deal goes by, and its two blocks' first virtuals and widths: one
    /// walk for [`deal`](LadderPhase::deal),
    /// [`run_share`](LadderPhase::run_share) and
    /// [`gather`](LadderPhase::gather), so what a GPU writes is what the
    /// host takes from it. None for a phase with no task.
    fn block_pairs(&self) -> impl Iterator<Item = (usize, (usize, usize), (usize, usize))> {
        let (v, w) = (self.n_vir, self.width.max(1));
        let end = if self.width == 0 { 0 } else { v };
        (0..end)
            .step_by(w)
            .flat_map(move |a0| {
                (0..=a0)
                    .step_by(w)
                    .map(move |b0| ((a0, w.min(v - a0)), (b0, w.min(v - b0))))
            })
            .enumerate()
            .map(|(p, (a, b))| (p, a, b))
    }

    /// The host ends of every task, dealt over `n` GPUs: element `k` is
    /// GPU `k`'s, what its [`run_share`](LadderPhase::run_share) takes,
    /// the tasks `p ≡ k (mod n)` in the walk's order, each its part of
    /// `slices`. A GPU past the last task has none.
    ///
    /// `slices` holds [`slices_len`](LadderPhase::slices_len) doubles,
    /// laid out by task with no trace of the deal, for
    /// [`gather`](LadderPhase::gather). Its contents are not read.
    ///
    /// ```
    /// use fb_cc::ccsd::ladder::LadderPhase;
    ///
    /// // Three virtuals in blocks of one: six block pairs, (0,0), (1,0),
    /// // (1,1), (2,0), (2,1), (2,2), over two GPUs.
    /// let (q, o, v) = (5, 1, 3);
    /// let phase = LadderPhase::new(q, o, v, LadderPhase::least_bytes(q, o, v)).unwrap();
    /// assert_eq!((phase.width(), phase.tasks(), phase.slices_len()), (1, 6, 9));
    /// let mut slices = [0.0; 9];
    /// let dealt = phase.deal(2, &mut slices);
    /// // GPU 0 has (0,0), (1,1), (2,1); GPU 1 (1,0), (2,0), (2,2).
    /// let lens = |k: usize| dealt[k].iter().map(|s| s.len()).collect::<Vec<_>>();
    /// assert_eq!((lens(0), lens(1)), (vec![1, 1, 2], vec![2, 2, 1]));
    /// ```
    #[debug_requires(lt!(0, n), "a GPU at least")]
    #[debug_requires(
        eq!(slices.len(), self.slices_len()),
        "slices holds every task's slice and mirror"
    )]
    #[must_use]
    pub fn deal<'a>(&self, n: usize, slices: &'a mut [f64]) -> Vec<Vec<&'a mut [f64]>> {
        let mut dealt: Vec<Vec<_>> = (0..n).map(|_| Vec::new()).collect();
        let mut rest = slices;
        for (p, a, b) in self.block_pairs() {
            let (task, tail) = rest.split_at_mut(self.task_len(a, b));
            dealt[p % n].push(task);
            rest = tail;
        }
        dealt
    }

    /// Enqueue one GPU's share of the phase on `gpu`'s stream and bring
    /// its slices down: `share` is `(k, n)`, GPU `k` of the `n` the phase
    /// is dealt over, its tasks those `p ≡ k (mod n)`, and `tasks` their
    /// host ends in order, as [`deal`](LadderPhase::deal) cut them. Each
    /// task's slice `Ω^lad[:, :, A, B]`, `n_occ × n_occ × |A| × |B|`
    /// row-major, goes into the head of its host end, and for `A > B` its
    /// mirror `Ω^lad[:, :, B, A]`, `n_occ × n_occ × |B| × |A|`, after it.
    /// A share with no task does nothing. One GPU's run is the share
    /// `(0, 1)`.
    ///
    /// Every argument but a host `b_vv` is this GPU's own. The shares are
    /// independent, so one may be enqueued beside another, each from its
    /// GPU's thread.
    ///
    /// `b_vv` is `B̃_vv` ([`Vv`]), `n_aux × n_vir × n_vir` with
    /// `B̃_Q,ac` at `Q + n_aux (c + n_vir a)`, so a block of virtual rows
    /// a is one contiguous run: on the device for a phase cut
    /// [`in_place`](LadderPhase::in_place), on the host otherwise. `x` is the amplitude-shaped tensor on the
    /// device, `n_occ × n_occ × n_vir × n_vir` row-major, `x_ij^cd` at
    /// `d + n_vir (c + n_vir (j + n_occ i))`, with the pair symmetry
    /// `x_ij^cd = x_ji^dc`, on which the mirrors rest and which is not
    /// checked. `scratch` is [`device_len`](LadderPhase::device_len)
    /// doubles, `staging` [`staging_len`](LadderPhase::staging_len) and
    /// `landing` [`landing_len`](LadderPhase::landing_len); none's
    /// contents on entry are read, and both pinned buffers are handed
    /// back, staging first.
    ///
    /// Both pinned buffers are rings of one on `ring`, a stream of its
    /// own. A block of a host `b_vv` is copied into the staging and uploaded on
    /// `ring`, forked from the GPU's stream behind the gemm that last read
    /// the block's device end and joined back into it before the next. A
    /// resident block's device end is written once and read only after,
    /// so only the first is forked, behind what the caller enqueued on the
    /// scratch, and the rest go up beside the tasks before them. A task's
    /// slices come down on `ring` forked from the GPU's stream behind the
    /// task's last write of them and joined back into it, so the next
    /// task's contraction waits for the copy; the host waits on that copy,
    /// once the next task is enqueued, before it reads the landing buffer
    /// and hands it to the next download, and never on the GPU's stream
    /// (`docs/gpu_layer.md`, "The runtime").
    ///
    /// # Errors
    /// An enqueue's failure, or a fault a wait on a pinned buffer's copy
    /// surfaces; the buffer is then leaked, since a copy of it may still
    /// run.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(b_vv.len(), self.n_aux * self.n_vir * self.n_vir)
            && eq!(b_vv.on_device(), self.in_place),
        "B_vv is n_aux × n_vir × n_vir, on the device for a phase cut in place"
    )]
    #[debug_requires(
        eq!(x.len(), self.n_occ * self.n_occ * self.n_vir * self.n_vir),
        "x is n_occ × n_occ × n_vir × n_vir"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&staging))
            && le!(self.landing_len(), HostSlice::len(&landing)),
        "the scratch, the staging and the landing hold what the phase declared"
    )]
    #[debug_requires(
        eq!(tasks.len(), self.block_pairs().filter(|(p, ..)| p % share.1 == share.0).count()),
        "tasks holds the share's tasks, as deal cut them"
    )]
    #[expect(clippy::too_many_arguments, reason = "the phase's inputs and buffers")]
    pub fn run_share<S, L>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: S,
        landing: L,
        b_vv: Vv<'_>,
        x: &impl DeviceSlice<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
        tasks: &mut [&mut [f64]],
    ) -> Result<(S, L)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        let to = Lands::Host(landing, tasks);
        let (staging, landing) =
            self.run(share, gpu, ring, staging, &[b_vv], (x, None), scratch, to)?;
        let landing = landing.ok_or_else(|| Error::config("the ladder's landing is held"))?;
        Ok((staging, landing))
    }

    /// [`run_share`](LadderPhase::run_share) over the mixed tile: the
    /// ladder's R1 term of the EOM-CCSD right sigma (`docs/eom_ccsd.md`,
    /// "The right sigma"),
    ///
    /// ```text
    /// σ_ij^ab = Σ_cd x_ij^cd (ac|bd)ˣ      (ac|bd)ˣ = Σ_Q (B̃ˣ_Q,ac B̃_Q,bd + B̃_Q,ac B̃ˣ_Q,bd)
    /// ```
    ///
    /// with `x` the amplitudes `t2`, each task's tile `(Ac|Bd)ˣ` the sum of
    /// two gemms over the two slabs' blocks. The tile is symmetric under
    /// `(a, c) ↔ (b, d)` as `(ac|bd)~` is, so the walk's pairs `A ≥ B` and
    /// their mirrors, the deal, the slices' layout and
    /// [`gather`](LadderPhase::gather) are the phase's own. The ladder's
    /// R2 term is [`run_share`](LadderPhase::run_share) with R2 as `x`.
    ///
    /// `slabs` is `B̃ˣ_vv` and `B̃_vv` in either order (the tile is
    /// symmetric in them), each laid out as `b_vv` is with `n_aux / 2`
    /// rows, both on the host or, for a phase cut
    /// [`in_place`](LadderPhase::in_place), both on this GPU. The phase is
    /// cut for `n_aux` the two slabs' rows together, so its
    /// [`least_bytes`](LadderPhase::least_bytes), widths,
    /// [`device_len`](LadderPhase::device_len) and
    /// [`staging_len`](LadderPhase::staging_len) count both slabs; every
    /// other argument, the pinned buffers' rings and the order of what is
    /// enqueued are [`run_share`](LadderPhase::run_share)'s, each block
    /// uploaded slab by slab through the one staging.
    ///
    /// ```
    /// use fb_cc::ccsd::ladder::LadderPhase;
    ///
    /// // A slab of 80 aux functions, 4 active occupied orbitals, 10 virtuals.
    /// let (q, o, v) = (80, 4, 10);
    /// // The mixed walk's least: two virtuals' rows of each slab.
    /// let least = LadderPhase::least_bytes(2 * q, o, v);
    /// assert_eq!(least, 8 * (2 * 2 * q * v + v * v + 2 * o * o));
    /// let phase = LadderPhase::new(2 * q, o, v, least).unwrap();
    /// assert!(!phase.resident() && phase.width() == 1);
    /// // Resident, both slabs whole.
    /// let phase = LadderPhase::new(2 * q, o, v, usize::MAX).unwrap();
    /// let tile = 4 * 4 * v * v;
    /// assert_eq!(phase.device_len(), 2 * q * v * v + 2 * tile + 2 * o * o * 4 * 4);
    /// ```
    ///
    /// # Errors
    /// [`run_share`](LadderPhase::run_share)'s.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(self.n_aux % 2, 0)
            && eq!(2 * slabs[0].len(), self.n_aux * self.n_vir * self.n_vir)
            && eq!(slabs[1].len(), slabs[0].len()),
        "the phase is cut for both slabs' rows, each slab n_aux / 2 × n_vir × n_vir"
    )]
    #[debug_requires(
        eq!(slabs[0].on_device(), self.in_place) && eq!(slabs[1].on_device(), self.in_place),
        "both slabs are on the device for a phase cut in place, on the host otherwise"
    )]
    #[debug_requires(
        eq!(x.len(), self.n_occ * self.n_occ * self.n_vir * self.n_vir),
        "x is n_occ × n_occ × n_vir × n_vir"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&staging))
            && le!(self.landing_len(), HostSlice::len(&landing)),
        "the scratch, the staging and the landing hold what the phase declared"
    )]
    #[debug_requires(
        eq!(tasks.len(), self.block_pairs().filter(|(p, ..)| p % share.1 == share.0).count()),
        "tasks holds the share's tasks, as deal cut them"
    )]
    #[expect(clippy::too_many_arguments, reason = "the phase's inputs and buffers")]
    pub fn run_mixed_share<S, L>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: S,
        landing: L,
        slabs: [Vv<'_>; 2],
        x: &impl DeviceSlice<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
        tasks: &mut [&mut [f64]],
    ) -> Result<(S, L)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        let to = Lands::Host(landing, tasks);
        let (staging, landing) =
            self.run(share, gpu, ring, staging, &slabs, (x, None), scratch, to)?;
        let landing = landing.ok_or_else(|| Error::config("the ladder's landing is held"))?;
        Ok((staging, landing))
    }

    /// [`run_mixed_share`](LadderPhase::run_mixed_share) with the ladder's
    /// R2 term before it in each task: the ladder's whole share of the
    /// EOM-CCSD right sigma (`docs/eom_ccsd.md`, "The right sigma"),
    ///
    /// ```text
    /// σ^lad_ij^ab = Σ_cd R_ij^cd (ac|bd)~ + Σ_cd t_ij^cd (ac|bd)ˣ
    /// ```
    ///
    /// `slabs` is `[B̃ˣ_vv, B̃_vv]`, in that order, and `(r2, t2)` the two
    /// amplitude-shaped tensors on this GPU, each with the pair symmetry.
    /// Each task forms the tile `(Ac|Bd)~` of `B̃_vv`'s blocks and
    /// contracts it with R2 into its slice, then the mixed tile `(Ac|Bd)ˣ`
    /// and adds its contraction with t2 into the same slice, so the slice
    /// is written once a task and the walk, the deal, the slices' layout
    /// and [`gather`](LadderPhase::gather) are the phase's own. The phase
    /// is cut for both slabs' rows, as for
    /// [`run_mixed_share`](LadderPhase::run_mixed_share), whose arguments
    /// and rings these are.
    ///
    /// # Errors
    /// [`run_share`](LadderPhase::run_share)'s.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(self.n_aux % 2, 0)
            && eq!(2 * slabs[0].len(), self.n_aux * self.n_vir * self.n_vir)
            && eq!(slabs[1].len(), slabs[0].len()),
        "the phase is cut for both slabs' rows, each slab n_aux / 2 × n_vir × n_vir"
    )]
    #[debug_requires(
        eq!(slabs[0].on_device(), self.in_place) && eq!(slabs[1].on_device(), self.in_place),
        "both slabs are on the device for a phase cut in place, on the host otherwise"
    )]
    #[debug_requires(
        eq!(r2.len(), self.n_occ * self.n_occ * self.n_vir * self.n_vir) && eq!(t2.len(), r2.len()),
        "R2 and t2 are n_occ × n_occ × n_vir × n_vir"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&staging))
            && le!(self.landing_len(), HostSlice::len(&landing)),
        "the scratch, the staging and the landing hold what the phase declared"
    )]
    #[debug_requires(
        eq!(tasks.len(), self.block_pairs().filter(|(p, ..)| p % share.1 == share.0).count()),
        "tasks holds the share's tasks, as deal cut them"
    )]
    #[expect(clippy::too_many_arguments, reason = "the phase's inputs and buffers")]
    pub fn run_sigma_share<S, L>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: S,
        landing: L,
        slabs: [Vv<'_>; 2],
        (r2, t2): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        scratch: &mut impl DeviceSliceMut<f64>,
        tasks: &mut [&mut [f64]],
    ) -> Result<(S, L)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        let to = Lands::Host(landing, tasks);
        let r2 = part(r2, 0, r2.len());
        let x = (t2, Some(&r2));
        let (staging, landing) = self.run(share, gpu, ring, staging, &slabs, x, scratch, to)?;
        let landing = landing.ok_or_else(|| Error::config("the ladder's landing is held"))?;
        Ok((staging, landing))
    }

    /// [`run_sigma_share`](LadderPhase::run_sigma_share) with nothing
    /// down: each task's slice and its mirror go into `omega`, `σ^lad` on
    /// this GPU, as [`run_share_into`](LadderPhase::run_share_into) places
    /// them, every other element left; the staging is handed back.
    ///
    /// # Errors
    /// [`run_share_into`](LadderPhase::run_share_into)'s.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(self.n_aux % 2, 0)
            && eq!(2 * slabs[0].len(), self.n_aux * self.n_vir * self.n_vir)
            && eq!(slabs[1].len(), slabs[0].len()),
        "the phase is cut for both slabs' rows, each slab n_aux / 2 × n_vir × n_vir"
    )]
    #[debug_requires(
        eq!(slabs[0].on_device(), self.in_place) && eq!(slabs[1].on_device(), self.in_place),
        "both slabs are on the device for a phase cut in place, on the host otherwise"
    )]
    #[debug_requires(
        eq!(r2.len(), self.n_occ * self.n_occ * self.n_vir * self.n_vir)
            && eq!(t2.len(), r2.len())
            && eq!(omega.len(), r2.len()),
        "R2, t2 and σ^lad are n_occ × n_occ × n_vir × n_vir"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len()) && le!(self.staging_len(), HostSlice::len(&staging)),
        "the scratch and the staging hold what the phase declared"
    )]
    #[expect(clippy::too_many_arguments, reason = "the phase's inputs and buffers")]
    pub fn run_sigma_share_into<S>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: S,
        slabs: [Vv<'_>; 2],
        (r2, t2): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        scratch: &mut impl DeviceSliceMut<f64>,
        omega: &mut impl DeviceSliceMut<f64>,
    ) -> Result<S>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
    {
        let len = omega.len();
        let to = Lands::<HeapBuf<f64>>::Device(&mut part_mut(omega, 0, len));
        let r2 = part(r2, 0, r2.len());
        let x = (t2, Some(&r2));
        let (staging, _) = self.run(share, gpu, ring, staging, &slabs, x, scratch, to)?;
        Ok(staging)
    }

    /// [`run_share`](LadderPhase::run_share) with nothing down: each
    /// task's slice and its mirror go into `omega`, `Ω^lad` on this GPU,
    /// `n_occ × n_occ × n_vir × n_vir` row-major as `x` is, each element
    /// of the share's tasks written once and every other element left;
    /// the staging is handed back. With every GPU's share on one device,
    /// or the rest placed by [`gather_rest`](LadderPhase::gather_rest),
    /// every element of `Ω^lad` is written by the one task that holds it,
    /// so the result does not depend on the deal.
    ///
    /// # Errors
    /// An enqueue's failure, or a fault a wait on the staging's copy
    /// surfaces; the staging is then leaked.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(b_vv.len(), self.n_aux * self.n_vir * self.n_vir)
            && eq!(b_vv.on_device(), self.in_place),
        "B_vv is n_aux × n_vir × n_vir, on the device for a phase cut in place"
    )]
    #[debug_requires(
        eq!(x.len(), self.n_occ * self.n_occ * self.n_vir * self.n_vir)
            && eq!(omega.len(), x.len()),
        "x and Ω are n_occ × n_occ × n_vir × n_vir"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len()) && le!(self.staging_len(), HostSlice::len(&staging)),
        "the scratch and the staging hold what the phase declared"
    )]
    #[expect(clippy::too_many_arguments, reason = "the phase's inputs and buffers")]
    pub fn run_share_into<S>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: S,
        b_vv: Vv<'_>,
        x: &impl DeviceSlice<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
        omega: &mut impl DeviceSliceMut<f64>,
    ) -> Result<S>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
    {
        let len = omega.len();
        let to = Lands::<HeapBuf<f64>>::Device(&mut part_mut(omega, 0, len));
        let (staging, _) = self.run(share, gpu, ring, staging, &[b_vv], (x, None), scratch, to)?;
        Ok(staging)
    }

    /// The tasks of every GPU but gpu0 of a deal over `n` into `omega`,
    /// `Ω^lad` on gpu0 as [`run_share_into`](LadderPhase::run_share_into)
    /// places its share's, from `slices` on the device, laid out by task
    /// as [`deal`](LadderPhase::deal) cut the host buffer that every other
    /// GPU's [`run_share`](LadderPhase::run_share) filled: each task's
    /// slice and mirror from its slice, in the walk's order. With
    /// gpu0's share run into the same `omega`, every element is written.
    /// Enqueue-only; one GPU's deal places nothing.
    ///
    /// # Errors
    /// A permute's failure.
    #[debug_requires(lt!(0, n), "a GPU at least")]
    #[debug_requires(
        eq!(slices.len(), self.slices_len())
            && eq!(omega.len(), self.n_occ * self.n_occ * self.n_vir * self.n_vir),
        "slices holds every task's slice and mirror, and Ω is n_occ × n_occ × n_vir × n_vir"
    )]
    pub fn gather_rest(
        &self,
        gpu: &GpuResources,
        n: usize,
        slices: &impl DeviceSlice<f64>,
        omega: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let mut from = 0;
        for (p, a, b) in self.block_pairs() {
            let len = self.task_len(a, b);
            if p % n != 0 {
                self.place(gpu, a, b, &part(slices, from, len), omega)?;
            }
            from += len;
        }
        Ok(())
    }

    /// A task's slice `Ω^lad[:, :, A, B]`, the head of `slice`, into its
    /// block of `omega`, and for `A > B` its mirror `Ω^lad[:, :, B, A]`
    /// from the same slice with i ↔ j and a ↔ b.
    fn place(
        &self,
        gpu: &GpuResources,
        (a0, na): (usize, usize),
        (b0, nb): (usize, usize),
        slice: &impl DeviceSlice<f64>,
        omega: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (o, v) = (self.n_occ, self.n_vir);
        let (all, whole) = ([o, o, v, v], Block::whole(&[o, o, na, nb]));
        let to = Block::of(&all, &[0, 0, a0, b0], &[o, o, na, nb]);
        permute(gpu, 1.0, (slice, &whole), 0.0, (omega, &to))?;
        if a0 != b0 {
            let to = Block::of(&all, &[0, 0, b0, a0], &[o, o, nb, na]);
            let from = whole.permuted(&[1, 0, 3, 2]);
            permute(gpu, 1.0, (slice, &from), 0.0, (omega, &to))?;
        }
        Ok(())
    }

    /// The one body of [`run_share`](LadderPhase::run_share),
    /// [`run_share_into`](LadderPhase::run_share_into),
    /// [`run_mixed_share`](LadderPhase::run_mixed_share) and
    /// [`run_sigma_share`](LadderPhase::run_sigma_share): `slabs` is
    /// `B̃_vv` alone, the phase's `n_aux` its rows, or the two slabs of the
    /// mixed tile, `n_aux / 2` rows each; `x` is the tensor the tile is
    /// contracted with and, for the right sigma, R2, which the tile of
    /// slab 1 with itself is contracted with first, the mixed tile's
    /// contraction with `x` then added into the same slice; `to` is where
    /// the slices go, and the landing comes back with a host one.
    ///
    /// The scratch holds the slabs' rows as one slab of `n_aux` rows would
    /// lie, slab by slab: resident, slab `s` whole from `s q v²`, `q` a
    /// slab's rows; streamed, block A's rows of slab `s` from `s q v w` and
    /// block B's from `(n + s) q v w`, `n` the slabs.
    #[expect(clippy::too_many_arguments, reason = "the phase's inputs and buffers")]
    #[expect(
        clippy::too_many_lines,
        reason = "one walk over the slabs whose resident and streamed arms share every slot and offset"
    )]
    fn run<S, L>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: S,
        slabs: &[Vv<'_>],
        (x, r2): (&impl DeviceSlice<f64>, Option<&Part<'_, f64>>),
        scratch: &mut impl DeviceSliceMut<f64>,
        to: Lands<'_, '_, '_, L>,
    ) -> Result<(S, Option<L>)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        let (n_slabs, o, v, w) = (slabs.len(), self.n_occ, self.n_vir, self.width);
        // A slab's rows; the callers hold n_aux to a multiple of the slabs.
        let q = self.n_aux / n_slabs;
        let (k, n_gpus) = share;
        let (mut landing, tasks, mut omega) = match to {
            Lands::Host(landing, tasks) => (Some(Ring::<L, false>::Home(landing)), tasks, None),
            Lands::Device(omega) => (None, &mut [][..], Some(omega)),
        };
        let none = self.block_pairs().all(|(p, ..)| p % n_gpus != k);
        if w == 0 || none {
            return Ok((staging, landing.map(Ring::home).transpose()?));
        }
        // One virtual row of a slab, from the host or read in place.
        let run = q * v;
        let host = |s: usize| match slabs[s] {
            Vv::Host(host) => host,
            Vv::Device(_) => &[],
        };
        // In range: `new`'s contract holds the dimensions to i32, and it
        // cut the width so a block's rows fit one.
        let qi = q as i32;
        let (tile_len, laid_len) = self.tile_len();
        let (mut b, mut rest) = split_at_mut(scratch, self.b_len());
        let (mut tile, mut rest) = split_at_mut(&mut rest, tile_len);
        let (mut laid, mut slices) = split_at_mut(&mut rest, laid_len);
        let mut staging = Ring::Home(staging);
        // Resident, the virtuals of every slab already up: the blocks
        // under it.
        let mut up = 0;
        // Streamed, the block A the scratch's first slots hold.
        let mut held_a = None;
        // Where slab s's rows of the block from virtual x0 lie in the
        // scratch, in slot A or slot B when streamed.
        let at = |s: usize, x0: usize, slot_b: bool| match (self.resident, slot_b) {
            (true, _) => s * run * v + run * x0,
            (false, false) => s * run * w,
            (false, true) => (n_slabs + s) * run * w,
        };
        let mine = self.block_pairs().filter(|&(p, ..)| p % n_gpus == k);
        for (at_task, (_, (a0, na), (b0, nb))) in mine.enumerate() {
            // Each stage ends over the GPU's stream, which every copy on
            // the ring is joined back into (`docs/diagnostics.md`,
            // "Scopes").
            let stage = scope!(trace, "rows");
            if self.resident && !self.in_place && up < a0 + na {
                let len = run * (a0 + na - up);
                for s in 0..n_slabs {
                    let dst = &mut part_mut(&mut b, at(s, up, false), len);
                    let src = &host(s)[run * up..][..len];
                    let fork = up == 0;
                    staging =
                        Ring::upload_chunked(gpu.stream(), ring, staging.home()?, src, dst, fork)?;
                }
                up = a0 + na;
            }
            if !self.resident && held_a != Some(a0) {
                for s in 0..n_slabs {
                    let dst = &mut part_mut(&mut b, at(s, a0, false), run * na);
                    let src = &host(s)[run * a0..][..run * na];
                    staging = Ring::upload(gpu.stream(), ring, staging.fill(src)?, dst, true)?;
                }
                held_a = Some(a0);
            }
            if !self.resident && b0 != a0 {
                for s in 0..n_slabs {
                    let dst = &mut part_mut(&mut b, at(s, b0, true), run * nb);
                    let src = &host(s)[run * b0..][..run * nb];
                    staging = Ring::upload(gpu.stream(), ring, staging.fill(src)?, dst, true)?;
                }
            }
            stage.end([gpu.stream()])?;
            // Slab s's rows of the block from virtual x0, x of them:
            // a slice of the caller's slab or of the scratch, a streamed
            // diagonal pair's B in slot A.
            let rows = |s: usize, x0: usize, x: usize, slot_b: bool| match &slabs[s] {
                Vv::Device(held) => part(held, run * x0, run * x),
                Vv::Host(_) => part(&b, at(s, x0, slot_b && b0 != a0), run * x),
            };
            // The tile (Ac|Bd)~ = B̃_Aᵀ B̃_B, column-major with the rows
            // (d, b) and the columns (c, a): row-major [a, c, b, d]. Over
            // two slabs, (Ac|Bd)ˣ, the sum of the two products each pairing
            // one slab's block A with the other's block B. For the right
            // sigma, first slab 1's tile with itself, contracted with R2,
            // then the mixed tile's contraction with x added to it.
            let len = na * nb * v * v;
            let ld = (nb * v) as i32;
            let slice = o * o * na * nb;
            let whole = Block::whole(&[o, o, na, nb]);
            let (mut head, mut mirror) = split_at_mut(&mut slices, slice);
            let terms: &[&[(usize, usize)]] = match (n_slabs, r2.is_some()) {
                (1, _) => &[&[(0, 0)]],
                (_, false) => &[&[(1, 0), (0, 1)]],
                (_, true) => &[&[(1, 1)], &[(1, 0), (0, 1)]],
            };
            for (at_term, pairs) in terms.iter().enumerate() {
                let stage = scope!(trace, "tile");
                for (term, &(s_b, s_a)) in pairs.iter().enumerate() {
                    gpu.gemm(
                        OP_T,
                        OP_N,
                        ld,
                        (na * v) as i32,
                        qi,
                        1.0,
                        &rows(s_b, b0, nb, true),
                        qi,
                        &rows(s_a, a0, na, false),
                        qi,
                        if term == 0 { 0.0 } else { 1.0 },
                        &mut part_mut(&mut tile, 0, len),
                        ld,
                    )?;
                }
                stage.end([gpu.stream()])?;
                let stage = scope!(trace, "ladder");
                let tiled = (&part(&tile, 0, len), &Block::whole(&[na, v, nb, v]));
                let all = Block::whole(&[o, o, v, v]);
                let out = (&mut head, &whole);
                match (r2, at_term) {
                    (Some(r2), 0) => {
                        contract(gpu, 1.0, SPEC, (r2, &all), tiled, 0.0, out, &mut laid)?
                    }
                    (_, at) => {
                        let beta = if at == 0 { 0.0 } else { 1.0 };
                        contract(gpu, 1.0, SPEC, (x, &all), tiled, beta, out, &mut laid)?;
                    }
                }
                stage.end([gpu.stream()])?;
            }
            let stage = scope!(trace, "ladder");
            if let Some(omega) = omega.as_deref_mut() {
                self.place(gpu, (a0, na), (b0, nb), &head, omega)?;
                stage.end([gpu.stream()])?;
                continue;
            }
            if a0 != b0 {
                // Ω^lad_ij^ba = Ω^lad_ji^ab: the slice with i ↔ j and
                // a ↔ b.
                permute(
                    gpu,
                    1.0,
                    (&head, &whole.permuted(&[1, 0, 3, 2])),
                    0.0,
                    (&mut mirror, &Block::whole(&[o, o, nb, na])),
                )?;
            }
            stage.end([gpu.stream()])?;
            // The task before's slices, landed while this one was
            // enqueued: out of the landing buffer before it is rewritten.
            let stage = scope!(trace, "download");
            let host = match landing.take() {
                Some(Ring::Home(host)) => host,
                Some(copy) => copy.land(tasks[at_task - 1])?,
                None => return Err(Error::config("the ladder's landing is held")),
            };
            let down = part(&slices, 0, tasks[at_task].len());
            landing = Some(Ring::download(gpu.stream(), ring, host, &down)?);
            stage.end([gpu.stream()])?;
        }
        let stage = scope!(trace, "download");
        let staging = staging.home()?;
        // The last task's slices; a share with a task has enqueued one.
        let landing = match (landing, tasks.last_mut()) {
            (Some(copy), Some(last)) => Some(copy.land(last)?),
            (landing, _) => landing.map(Ring::home).transpose()?,
        };
        drop(stage);
        Ok((staging, landing))
    }

    /// `Ω^lad` into `omega`, `n_occ × n_occ × n_vir × n_vir` row-major on
    /// the host as `x` is, from every task's slices: `slices` as
    /// [`deal`](LadderPhase::deal) cut it and every GPU's
    /// [`run_share`](LadderPhase::run_share) filled it. Every element is
    /// written, each from the one task whose slice or mirror holds it, so
    /// the result is the same whatever the GPU count and the deal; with no
    /// task, `omega` is zeroed.
    ///
    /// ```
    /// use fb_cc::ccsd::ladder::LadderPhase;
    ///
    /// // One occupied orbital, two virtuals in blocks of one: (0,0) holds
    /// // Ω_00^00, (1,0) Ω_00^10 then its mirror Ω_00^01, (1,1) Ω_00^11.
    /// let phase = LadderPhase::new(3, 1, 2, LadderPhase::least_bytes(3, 1, 2)).unwrap();
    /// let mut omega = [f64::NAN; 4];
    /// phase.gather(&[1.0, 2.0, 3.0, 4.0], &mut omega);
    /// assert_eq!(omega, [1.0, 3.0, 2.0, 4.0]);
    /// ```
    #[debug_requires(
        eq!(slices.len(), self.slices_len()),
        "slices holds every task's slice and mirror"
    )]
    #[debug_requires(
        eq!(omega.len(), self.n_occ * self.n_occ * self.n_vir * self.n_vir),
        "Ω is n_occ × n_occ × n_vir × n_vir"
    )]
    pub fn gather(&self, slices: &[f64], omega: &mut [f64]) {
        let (o, v) = (self.n_occ, self.n_vir);
        if self.width == 0 {
            omega.fill(0.0);
            return;
        }
        let mut from = 0;
        for (_, (a0, na), (b0, nb)) in self.block_pairs() {
            let (slice, mirror) = slices[from..].split_at(o * o * na * nb);
            for ij in 0..o * o {
                for a in 0..na {
                    for b in 0..nb {
                        let at = (ij * na + a) * nb + b;
                        omega[(ij * v + a0 + a) * v + b0 + b] = slice[at];
                        if a0 != b0 {
                            let at = (ij * nb + b) * na + a;
                            omega[(ij * v + b0 + b) * v + a0 + a] = mirror[at];
                        }
                    }
                }
            }
            from += self.task_len((a0, na), (b0, nb));
        }
    }
}
