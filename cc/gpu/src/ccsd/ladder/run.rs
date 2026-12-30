//! Runs one GPU's share of the ladder phase (`docs/ccsd.md`, "The phases").
//!
//! [`LadderPhase::run_share`] and its ends on the device, over the mixed
//! tile and for the right sigma (`docs/eom_ccsd.md`, "The right sigma"),
//! each over the one walk of the virtual block pairs.

use std::ops::{Deref, DerefMut};

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::HeapBuf;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T,
    Part, PartMut, Ring, blas_extent, part, part_mut, split_at_mut,
};
use fb_core_gpu::scope;
use fb_recipes::einsum::{Block, contract, permute};

use super::{LadderPhase, SPEC};
use crate::ccsd::Vv;

impl LadderPhase {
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
        let qi = blas_extent("q", q)?;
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
            let ld = blas_extent("nb v", nb * v)?;
            let columns = blas_extent("na v", na * v)?;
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
                        columns,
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
                        contract(gpu, 1.0, SPEC, (r2, &all), tiled, 0.0, out, &mut laid)?;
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
}

/// Where a share's slices go: down through the landing into each task's
/// host end, or into `Ω^lad` on the device.
enum Lands<'t, 'u, 'o, L> {
    Host(L, &'t mut [&'u mut [f64]]),
    Device(&'t mut PartMut<'o, f64>),
}
