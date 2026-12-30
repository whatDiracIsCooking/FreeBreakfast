//! Holds the ladder phase of the CCSD residual.
//!
//! It is the particle-particle term `Ω^lad_ij^ab = Σ_cd x_ij^cd (ac|bd)~`
//! over the dressed virtual-virtual block, dealt by virtual block pair over
//! every GPU, and the host's layout of what the tasks leave: [`LadderPhase`]
//! (`docs/ccsd.md`, "The phases"); and the same walk over the EOM-CCSD right
//! sigma's mixed tile of two slabs (`docs/eom_ccsd.md`, "The right sigma").
//! Written from the safe wrappers alone.

#![forbid(unsafe_code)]

mod run;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, fits_i32, lt};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, part};
use fb_recipes::einsum::{Block, permute};

pub use self::run::RightDoubles;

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
///
/// [`Vv::Host`]: crate::ccsd::Vv::Host
/// [`Vv::Device`]: crate::ccsd::Vv::Device
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LadderPhase {
    n_aux: usize,
    n_occ: usize,
    n_vir: usize,
    width: usize,
    resident: bool,
    in_place: bool,
}

/// A block of virtuals.
#[derive(Clone, Copy)]
struct Virtuals {
    /// Its first virtual.
    first: usize,
    /// How many virtuals it holds.
    count: usize,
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
    pub fn new(n_aux: usize, n_occ: usize, n_vir: usize, device_bytes: usize) -> Result<Self> {
        let phase = |width: u128, resident| Self {
            n_aux,
            n_occ,
            n_vir,
            // At most n_occ.
            width: width as usize,
            resident,
            in_place: false,
        };
        let least = Self::least_bytes(n_aux, n_occ, n_vir);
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
    pub fn in_place(n_aux: usize, n_occ: usize, n_vir: usize, device_bytes: usize) -> Result<Self> {
        let phase = |width: u128| Self {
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
    fn task_len(&self, a: Virtuals, b: Virtuals) -> usize {
        let slice = self.n_occ * self.n_occ * a.count * b.count;
        if a.first == b.first { slice } else { 2 * slice }
    }

    /// The block pairs `A ≥ B` in the walk's order, A ascending and B
    /// ascending within it, each with its index in that order, the one a
    /// deal goes by, and its two blocks' first virtuals and widths: one
    /// walk for [`deal`](LadderPhase::deal),
    /// [`run_share`](LadderPhase::run_share) and
    /// [`gather`](LadderPhase::gather), so what a GPU writes is what the
    /// host takes from it. None for a phase with no task.
    fn block_pairs(&self) -> impl Iterator<Item = (usize, Virtuals, Virtuals)> {
        let (v, w) = (self.n_vir, self.width.max(1));
        let end = if self.width == 0 { 0 } else { v };
        (0..end)
            .step_by(w)
            .flat_map(move |a0| {
                (0..=a0).step_by(w).map(move |b0| {
                    let a = Virtuals {
                        first: a0,
                        count: w.min(v - a0),
                    };
                    let b = Virtuals {
                        first: b0,
                        count: w.min(v - b0),
                    };
                    (a, b)
                })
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
        a: Virtuals,
        b: Virtuals,
        slice: &impl DeviceSlice<f64>,
        omega: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (a0, na, b0, nb) = (a.first, a.count, b.first, b.count);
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
        for (_, block_a, block_b) in self.block_pairs() {
            let (a0, na) = (block_a.first, block_a.count);
            let (b0, nb) = (block_b.first, block_b.count);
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
            from += self.task_len(block_a, block_b);
        }
    }
}
