//! The pair phase's block walk on one GPU, a GPU's share of it on a run
//! over several, and the host's sum of what they leave: [`PairPhase`] and
//! [`sum`]. Written from the safe wrappers alone.

#![forbid(unsafe_code)]

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::Result;
use fb_core::{eq, fits_i32, le, lt};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, HostSlice, PartMut, Pending, part,
    part_mut, split_at_mut, wwr_blas_operation,
};
use fb_core_gpu::scope;

use crate::pair_energies;

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

/// The pair phase of a closed-shell DF-MP2 energy on one GPU, cut from the
/// device bytes its caller grants: the occupied block width and which of
/// two regimes it runs in.
///
/// The phase walks the block pairs `I ≥ J` of the occupied orbitals,
/// `width` of them a block and the last one ragged. An off-diagonal block
/// pair is one gemm, `V = B_Iᵀ B_J`, every `(ia|jb)` of it, `(n_I n_vir) ×
/// (n_J n_vir)`. A diagonal one is a gemm an orbital `j` of the block,
/// `B_i` for the block's `i ≥ j` against `B_j`, into the tiles of V's
/// column `j` from the diagonal down: no tile above the diagonal is
/// computed, so a wide block costs no gemm work a narrow one saves, and
/// there is no syrk. One kernel launch a block pair
/// ([`pair_energies`](crate::pair_energies)) then reduces V to the block
/// pair's pair energies; a diagonal block's reduces its whole square, the
/// tiles above the diagonal from whatever V last held, into elements
/// [`sum`] never reads.
///
/// Its device scratch is `B_ia`'s share, then V, `(width n_vir)²`
/// doubles. **Resident**, when `B_ia` fits whole beside one orbital's V:
/// `B_ia` goes up once, each block ahead of the first row of block pairs
/// that reads it and beside the rows before, and each block is a slice of
/// it, at the widest block the grant holds up to
/// [`RESIDENT_WIDTH`](PairPhase::RESIDENT_WIDTH), a bound past which
/// very wide blocks lose and a larger grant is left unused. **Streamed**
/// otherwise: the scratch holds two
/// blocks, I's uploaded once a row of block pairs and J's once a block
/// pair, at the widest block the grant holds. Either way `B_ia` goes up
/// through the one pinned staging buffer, a block at a time.
///
/// **Over several GPUs** the block pairs are independent tasks, dealt in
/// the walk's order: block pair `p` is GPU `p mod n`'s, of a run's `n`
/// ([`run_share`](PairPhase::run_share)). One phase serves them all, so
/// the caller cuts it from the smallest grant any GPU has: the width, the
/// regime and so the block pairs are the same on every GPU, and each
/// takes [`device_len`](PairPhase::device_len) doubles of scratch, its
/// own V and its own `B_ia` or two blocks of it, a
/// [`staging_len`](PairPhase::staging_len) staging buffer and an
/// `n_occ × n_occ × 2` pair-energy buffer of its own. Nothing crosses
/// between GPUs: each buffer comes down from its GPU, and
/// [`gather`](PairPhase::gather) takes every pair's energy from the GPU
/// that ran its block pair into one host buffer, which [`sum`] adds in
/// its one order, whatever the GPU count and the deal.
///
/// ```
/// use fb_mp2::PairPhase;
///
/// // 140 aux functions, 7 active occupied orbitals, 130 virtuals.
/// let (q, o, v) = (140, 7, 130);
/// // Everything fits: B_ia resident, one block pair.
/// let phase = PairPhase::new(q, o, v, usize::MAX).unwrap();
/// assert!(phase.resident() && phase.width() == 7);
/// assert_eq!(phase.device_len(), q * o * v + (7 * v) * (7 * v));
/// // Of 40 orbitals a resident block holds 32, whatever the grant.
/// let phase = PairPhase::new(q, 40, v, usize::MAX).unwrap();
/// assert!(phase.resident() && phase.width() == PairPhase::RESIDENT_WIDTH);
/// // The least it runs at: two orbitals' B_i and one pair's V, streamed.
/// let least = PairPhase::least_bytes(q, o, v);
/// assert_eq!(least, 8 * (2 * q * v + v * v));
/// let phase = PairPhase::new(q, o, v, least).unwrap();
/// assert!(!phase.resident() && phase.width() == 1);
/// // A byte under it is refused.
/// assert!(PairPhase::new(q, o, v, least - 1).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairPhase {
    n_aux: usize,
    n_occ: usize,
    n_vir: usize,
    width: usize,
    resident: bool,
}

/// The staging buffer's host end: home, or held by the copy that last
/// read it.
pub(crate) enum Staging<'s, H, const UPLOAD: bool = true> {
    Home(H),
    Copy(Pending<'s, H, UPLOAD>),
}

impl PairPhase {
    /// The widest block of a resident phase, in occupied orbitals: a
    /// bound, not an optimum. Very wide resident blocks were slower on
    /// the A100, and the grant they take is the SCF's resident rows of B;
    /// on cards without a full fp64 rate the width moves the phase by a
    /// few percent and no width wins everywhere, so no width under the
    /// bound is preferred (`docs/mp2.md`, "The block's width"). A
    /// streamed phase is not held to it: its regime keeps the width under
    /// `√(n_aux n_occ / n_vir)`, and a narrower streamed block uploads
    /// more of `B_ia`.
    pub const RESIDENT_WIDTH: usize = 32;

    /// The fewest device bytes the phase runs at, [`PairPhase::new`]'s
    /// floor: a width of one, so two orbitals' `n_aux × n_vir` blocks of
    /// `B_ia` (one, of a lone orbital) and one pair's V, `n_vir²` doubles;
    /// `usize::MAX` when that is past a `usize`, and 0 with no auxiliary
    /// function, occupied orbital or virtual.
    #[must_use]
    pub fn least_bytes(n_aux: usize, n_occ: usize, n_vir: usize) -> usize {
        let (q, o, v) = (n_aux as u128, n_occ as u128, n_vir as u128);
        let words = o.min(2) * q * v + if q * o == 0 { 0 } else { v * v };
        usize::try_from(words.saturating_mul(size_of::<f64>() as u128)).unwrap_or(usize::MAX)
    }

    /// The phase over `n_occ` active occupied orbitals, `n_vir` virtuals
    /// and `n_aux` auxiliary functions, within `device_bytes` of device
    /// scratch: resident at the widest block that fits, up to
    /// [`RESIDENT_WIDTH`](PairPhase::RESIDENT_WIDTH), when `B_ia` fits
    /// beside one orbital's V, streamed at the widest block that fits
    /// otherwise. A block is at most `i32::MAX / n_vir` orbitals wide, the
    /// gemm's 32-bit dimensions. With no auxiliary function, occupied
    /// orbital or virtual the phase has no block and takes nothing.
    ///
    /// `None` for a grant under [`least_bytes`](PairPhase::least_bytes):
    /// the caller, which knows the limit's name, refuses it.
    #[debug_requires(
        fits_i32!(n_aux) && fits_i32!(n_occ) && fits_i32!(n_vir),
        "the dimensions fit the gemm's 32-bit ones"
    )]
    #[must_use]
    pub fn new(n_aux: usize, n_occ: usize, n_vir: usize, device_bytes: usize) -> Option<PairPhase> {
        let phase = |width: u128, resident| PairPhase {
            n_aux,
            n_occ,
            n_vir,
            // At most n_occ.
            width: width as usize,
            resident,
        };
        if n_aux == 0 || n_occ == 0 || n_vir == 0 {
            return Some(phase(0, true));
        }
        // No overflow below: three factors under 2^31 and a square of one
        // under 2^31.
        let (q, o, v) = (n_aux as u128, n_occ as u128, n_vir as u128);
        let words = (device_bytes / size_of::<f64>()) as u128;
        let top = o.min(i32::MAX as u128 / v);
        let widest = |top: u128, b_ia: &dyn Fn(u128) -> u128| {
            (1..=top)
                .rev()
                .find(|&w| b_ia(w) + (w * v) * (w * v) <= words)
        };
        (widest(top.min(Self::RESIDENT_WIDTH as u128), &|_| q * o * v).map(|w| phase(w, true)))
            .or_else(|| widest(top, &|w| 2 * q * w * v).map(|w| phase(w, false)))
    }

    /// The occupied orbitals a block holds; 0 for a phase with no block.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Whether `B_ia` is held whole on the device, each block a slice of
    /// it; otherwise blocks I and J are uploaded in turn.
    #[must_use]
    pub fn resident(&self) -> bool {
        self.resident
    }

    /// The device scratch [`run`](PairPhase::run) takes, in doubles, so
    /// eight times it is the bytes the phase uses of its grant: `B_ia`
    /// whole or two blocks of it, then V.
    #[must_use]
    pub fn device_len(&self) -> usize {
        let (run, w) = (self.n_aux * self.n_vir, self.width);
        let b_ia = if self.resident {
            run * self.n_occ
        } else {
            2 * run * w
        };
        b_ia + (w * self.n_vir) * (w * self.n_vir)
    }

    /// The pinned staging [`run`](PairPhase::run) takes, in doubles: one
    /// block of `B_ia`.
    #[must_use]
    pub fn staging_len(&self) -> usize {
        self.n_aux * self.n_vir * self.width
    }

    /// The block pairs `I ≥ J` in the walk's order, I ascending and J
    /// ascending within it, each with its index in that order, the one a
    /// deal goes by, and its two blocks' first orbitals and widths: one
    /// walk for [`run_share`](PairPhase::run_share) and
    /// [`gather`](PairPhase::gather), so what a GPU writes is what the host
    /// takes from it. None for a phase with no block.
    fn block_pairs(&self) -> impl Iterator<Item = (usize, (usize, usize), (usize, usize))> {
        let (o, w) = (self.n_occ, self.width.max(1));
        let end = if self.width == 0 { 0 } else { o };
        (0..end)
            .step_by(w)
            .flat_map(move |i0| {
                (0..=i0)
                    .step_by(w)
                    .map(move |j0| ((i0, w.min(o - i0)), (j0, w.min(o - j0))))
            })
            .enumerate()
            .map(|(p, (block_i, block_j))| (p, block_i, block_j))
    }

    /// Enqueue the whole phase on `gpu`'s stream, a run on one GPU:
    /// [`run_share`](PairPhase::run_share) at share 0 of 1, every block
    /// pair's gemm and its pair energies, so `pairs` holds every `i ≥ j`
    /// and the caller downloads it and [`sum`]s it.
    ///
    /// # Errors
    /// [`run_share`](PairPhase::run_share)'s.
    #[allow(clippy::too_many_arguments, reason = "the phase's inputs and buffers")]
    pub fn run<H: HostSlice<f64> + DerefMut<Target = [f64]>>(
        &self,
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: H,
        b_ia: &[f64],
        eps_occ: &impl DeviceSlice<f64>,
        eps_vir: &impl DeviceSlice<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
        pairs: &mut impl DeviceSliceMut<f64>,
    ) -> Result<H> {
        self.run_share(
            (0, 1),
            gpu,
            ring,
            staging,
            b_ia,
            eps_occ,
            eps_vir,
            scratch,
            pairs,
        )
    }

    /// Enqueue one GPU's share of the phase on `gpu`'s stream: `share` is
    /// `(k, n)`, GPU `k` of the `n` the phase is dealt over, and its block
    /// pairs are those whose index in the walk's order is `k mod n`. Each
    /// one's gemm and its pair energies go into `pairs`,
    /// `n_occ × n_occ × 2`: `e_os(i, j)` at `i + n_occ j` and `e_ss(i, j)`
    /// at `n_occ² + i + n_occ j`, unweighted, for every `i ≥ j` of the
    /// share's block pairs. What `pairs` holds elsewhere is not specified:
    /// a diagonal block writes its own elements above the diagonal, no
    /// other is written, and a share with no block pair writes nothing.
    /// Nothing comes down: the caller downloads each GPU's `pairs`,
    /// [`gather`](PairPhase::gather)s them and [`sum`]s the result.
    ///
    /// Every argument but `b_ia` is this GPU's own: its orbital energies,
    /// its scratch, its staging and its `pairs`. The shares are
    /// independent, so one may be enqueued beside another, each from its
    /// GPU's thread. Resident, a share takes the blocks of `B_ia` up to
    /// its last block pair's I, whole if that is the last row; streamed, it uploads block I once a row it has a block pair
    /// in, and block J once an off-diagonal block pair.
    ///
    /// `b_ia` is `n_aux × n_occ × n_vir`, each occupied orbital's
    /// `n_aux × n_vir` matrix contiguous: `B_Q,ia` at
    /// `Q + n_aux (a + n_vir i)`. `eps_occ` and `eps_vir` are the active
    /// orbitals' energies on the device. `scratch` is
    /// [`device_len`](PairPhase::device_len) doubles and `staging`
    /// [`staging_len`](PairPhase::staging_len); neither's contents on
    /// entry are read.
    ///
    /// `staging` is a ring of one buffer on `ring`, a stream of its own:
    /// each block of `b_ia` is copied into it and uploaded on `ring`,
    /// forked from the GPU's stream behind the gemm that last read the
    /// block's device end and joined back into it before the next. A
    /// resident block's device end is written once and read only after,
    /// so only the first is forked, behind what the caller enqueued on
    /// the scratch, and the rest go up beside the block pairs before
    /// them. The
    /// host waits on that one copy before it rewrites the buffer, and on
    /// the last before it returns the buffer, never on the GPU's stream
    /// (`docs/gpu_layer.md`, "The runtime"). With no block, `pairs` is
    /// zeroed, on every share.
    ///
    /// # Errors
    /// An enqueue's failure, or a fault a wait on the staging's copy
    /// surfaces; the staging is then leaked, since a copy of it may still
    /// run.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(b_ia.len(), self.n_aux * self.n_occ * self.n_vir),
        "B_ia is n_aux × n_occ × n_vir"
    )]
    #[debug_requires(
        eq!(eps_occ.len(), self.n_occ) && eq!(eps_vir.len(), self.n_vir),
        "an energy an active orbital"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&staging))
            && le!(2 * self.n_occ * self.n_occ, pairs.len()),
        "the scratch, the staging and the pair energies hold what the phase declared"
    )]
    #[allow(clippy::too_many_arguments, reason = "the phase's inputs and buffers")]
    pub fn run_share<H: HostSlice<f64> + DerefMut<Target = [f64]>>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: H,
        b_ia: &[f64],
        eps_occ: &impl DeviceSlice<f64>,
        eps_vir: &impl DeviceSlice<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
        pairs: &mut impl DeviceSliceMut<f64>,
    ) -> Result<H> {
        let (q, o, v, w) = (self.n_aux, self.n_occ, self.n_vir, self.width);
        let (k, n_gpus) = share;
        let mine = move |p: usize| p % n_gpus == k;
        if w == 0 {
            if o > 0 {
                gpu.stream().zero(&mut part_mut(pairs, 0, 2 * o * o))?;
            }
            return Ok(staging);
        }
        // One occupied orbital's B_i.
        let run = q * v;
        // In range: `new`'s contract holds the dimensions to i32, and it
        // cut the width so a block's side fits one.
        let (qi, oi, vi) = (q as i32, o as i32, v as i32);
        let b_len = self.device_len() - (w * v) * (w * v);
        let (mut b, mut v_buf) = split_at_mut(scratch, b_len);
        let mut staging = Staging::Home(staging);
        // Resident, the orbitals of B_ia already up: the blocks under it.
        let mut up = 0;
        // Streamed, the block I the scratch's first slot holds.
        let mut held_i = None;
        for (_, (i0, ni), (j0, nj)) in self.block_pairs().filter(|&(p, ..)| mine(p)) {
            // Resident, every block up to I that is not up yet: J is at
            // most I. Only the first copy is forked from the GPU's stream,
            // behind what the caller enqueued on the scratch; no later one
            // writes what this run has read, so each runs beside the block
            // pairs before it. Each stage ends over the GPU's stream, which
            // every copy on the ring is joined back into
            // (`docs/diagnostics.md`, "Scopes").
            let stage = scope!(trace, "rows");
            while self.resident && up < i0 + ni {
                let len = run * w.min(o - up);
                let dst = &mut part_mut(&mut b, run * up, len);
                let src = &b_ia[run * up..][..len];
                staging = upload(gpu, ring, staging, src, dst, up == 0)?;
                up += w;
            }
            if !self.resident && held_i != Some(i0) {
                let dst = &mut part_mut(&mut b, 0, run * ni);
                let src = &b_ia[run * i0..][..run * ni];
                staging = upload(gpu, ring, staging, src, dst, true)?;
                held_i = Some(i0);
            }
            if !self.resident && j0 != i0 {
                let dst = &mut part_mut(&mut b, run * w, run * nj);
                let src = &b_ia[run * j0..][..run * nj];
                staging = upload(gpu, ring, staging, src, dst, true)?;
            }
            stage.end([gpu.stream()])?;
            // Where blocks I and J lie in the scratch: slices of B_ia,
            // or the two streamed blocks, a diagonal pair's both I's.
            let (at_i, at_j) = match (self.resident, j0 == i0) {
                (true, _) => (run * i0, run * j0),
                (false, true) => (0, 0),
                (false, false) => (0, run * w),
            };
            // V's leading dimension: block I's rows.
            let ld = ni * v;
            let mut v_ij = part_mut(&mut v_buf, 0, ld * nj * v);
            // An off-diagonal block pair is one gemm. A diagonal one is a
            // gemm an orbital j, B_i for the block's i ≥ j against B_j,
            // into the tiles of V's column j from the diagonal down.
            let columns = if j0 == i0 { ni } else { 1 };
            let stage = scope!(trace, "pairs");
            for jl in 0..columns {
                let (rows, cols) = if j0 == i0 { (ni - jl, 1) } else { (ni, nj) };
                let (m, n) = (rows * v, cols * v);
                gpu.gemm(
                    OP_T,
                    OP_N,
                    m as i32,
                    n as i32,
                    qi,
                    1.0,
                    &part(&b, at_i + run * jl, run * rows),
                    qi,
                    &part(&b, at_j + run * jl, run * cols),
                    qi,
                    0.0,
                    &mut part_mut(&mut v_ij, jl * v * (ld + 1), ld * (n - 1) + m),
                    ld as i32,
                )?;
            }
            stage.end([gpu.stream()])?;
            let stage = scope!(trace, "energies");
            let (block_i, block_j) = ((i0 as i32, ni as i32), (j0 as i32, nj as i32));
            pair_energies(
                gpu, oi, vi, block_i, block_j, &v_ij, eps_occ, eps_vir, pairs,
            )?;
            stage.end([gpu.stream()])?;
        }
        match staging {
            Staging::Home(host) => Ok(host),
            Staging::Copy(copy) => wait(copy),
        }
    }

    /// Every pair energy `i ≥ j` into `pairs`, `n_occ × n_occ × 2` on the
    /// host, each from the buffer of the GPU that ran its block pair:
    /// `shares[k]` is what GPU `k`'s [`run_share`](PairPhase::run_share)
    /// left in its `pairs`, read back, of a phase dealt over
    /// `shares.len()` GPUs. The elements above the diagonal are not
    /// written; with no block, `pairs` is zeroed.
    ///
    /// The result is laid out by pair and holds no trace of the deal, so
    /// [`sum`] adds it in the same order on any GPU count.
    ///
    /// ```
    /// use fb_mp2::PairPhase;
    ///
    /// // Three occupied orbitals in blocks of one: six block pairs, in the
    /// // walk's order (0,0), (1,0), (1,1), (2,0), (2,1), (2,2), dealt to
    /// // two GPUs in turn.
    /// let (q, o, v) = (5, 3, 4);
    /// let phase = PairPhase::new(q, o, v, PairPhase::least_bytes(q, o, v)).unwrap();
    /// assert_eq!(phase.width(), 1);
    /// // Each GPU's buffer holds its own number wherever it could write.
    /// let shares = [[0.0; 18], [1.0; 18]];
    /// let mut pairs = [f64::NAN; 18];
    /// phase.gather(&shares, &mut pairs);
    /// // e_os(i, j) at i + 3 j: the column j = 0, then j = 1, then j = 2.
    /// assert_eq!(pairs[0..3], [0.0, 1.0, 1.0]);
    /// assert_eq!(pairs[4..6], [0.0, 0.0]);
    /// assert_eq!(pairs[8], 1.0);
    /// // Above the diagonal nothing is written.
    /// assert!(pairs[3].is_nan() && pairs[6].is_nan() && pairs[7].is_nan());
    /// ```
    #[debug_requires(lt!(0, shares.len()), "a GPU's share at least")]
    #[debug_requires(
        eq!(pairs.len(), 2 * self.n_occ * self.n_occ)
            && shares.iter().all(|s| s.as_ref().len() == pairs.len()),
        "pairs and every share are n_occ × n_occ × 2"
    )]
    pub fn gather<S: AsRef<[f64]>>(&self, shares: &[S], pairs: &mut [f64]) {
        let o = self.n_occ;
        if self.width == 0 {
            pairs.fill(0.0);
        }
        for (p, (i0, ni), (j0, nj)) in self.block_pairs() {
            let from = shares[p % shares.len()].as_ref();
            for spin in [0, o * o] {
                for j in j0..j0 + nj {
                    for i in (i0..i0 + ni).filter(|&i| i >= j) {
                        let at = spin + i + o * j;
                        pairs[at] = from[at];
                    }
                }
            }
        }
    }
}

/// `src`, a block of `B_ia`, into device `dst` through the staging: the
/// staging's last copy waited for, `src` copied into its host end, and
/// that uploaded on `ring` and joined back into the GPU's stream, so the
/// next gemm waits for it. With `fork` the ring is first forked from the
/// GPU's stream, behind whatever last read or wrote `dst`; without, the
/// copy runs beside what the GPU's stream holds, which must not touch
/// `dst`.
pub(crate) fn upload<'s, H: HostSlice<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    ring: &'s ForkStream,
    staging: Staging<'s, H>,
    src: &[f64],
    dst: &mut PartMut<'_, f64>,
    fork: bool,
) -> Result<Staging<'s, H>> {
    let mut host = match staging {
        Staging::Home(host) => host,
        Staging::Copy(copy) => wait(copy)?,
    };
    host[..src.len()].copy_from_slice(src);
    if fork {
        ring.fork_from(gpu.stream())?;
    }
    let copy = ring.stream().upload(dst, host)?;
    ring.record_join()?;
    ring.join_into(gpu.stream())?;
    Ok(Staging::Copy(copy))
}

/// The staging's host end, once the copy that read it has run.
pub(crate) fn wait<H, const UPLOAD: bool>(copy: Pending<'_, H, UPLOAD>) -> Result<H> {
    #[allow(
        clippy::disallowed_methods,
        reason = "a ring waits on one ring buffer's copy before it rewrites that ring buffer's host end, on the buffer's own stream (docs/gpu_layer.md, \"The runtime\")"
    )]
    let host = copy.sync();
    host
}

/// `E_os` and `E_ss`, in that order, hartree, from the pair energies
/// [`PairPhase::run`] left, read back to the host, or every GPU's as
/// [`PairPhase::gather`] laid them out: `pairs` is
/// `n_occ × n_occ × 2`, and each spin part is added over `i ≥ j` in one
/// fixed order, j ascending and i ascending within it, an off-diagonal
/// pair counted twice. The elements above the diagonal are not read.
///
/// ```
/// // Two occupied orbitals: e(0,0), e(1,0), an unread e(0,1), e(1,1), per spin part.
/// let pairs = [-1.0, -0.25, f64::NAN, -2.0, -0.5, -0.125, f64::NAN, -1.0];
/// assert_eq!(fb_mp2::sum(&pairs, 2), [-3.5, -1.75]);
/// ```
#[debug_requires(eq!(pairs.len(), 2 * n_occ * n_occ), "pairs is n_occ × n_occ × 2")]
#[must_use]
pub fn sum(pairs: &[f64], n_occ: usize) -> [f64; 2] {
    let o = n_occ;
    [0, o * o].map(|spin| {
        let mut e = 0.0;
        for j in 0..o {
            e += pairs[spin + j + o * j];
            for i in j + 1..o {
                e += 2.0 * pairs[spin + i + o * j];
            }
        }
        e
    })
}
