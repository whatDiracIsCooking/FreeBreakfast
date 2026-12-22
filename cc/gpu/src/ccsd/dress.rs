//! The dress phase (`docs/ccsd.md`, "The phases"): the MO store's blocks
//! carried through the similarity transform by `exp(T1)` a batch of aux
//! rows at a time, `B̃_Q = (1 − t) B_Q (1 + t)` ("The dressing"), into the
//! host slabs the ladder and residual phases read, or `B̃_vv` into the
//! caller's device copy, and each batch's share of `G̃ − 𝒯(G)` for the
//! dressed Fock matrix ("The dressed Fock matrix"): [`DressPhase`] and its
//! host's ends, [`Dressed`] and [`DressPhase::fock`]; the same batches
//! carried to the first-order dress along a singles vector
//! (`docs/eom_ccsd.md`, "The first-order dress"), `B̃ˣ_Q = [B̃_Q, x]` and
//! F̃ˣ ([`DressPhase::run_first_order_share`],
//! [`DressPhase::first_order_fock`]), the body the Hessian's first-order
//! dress at a first-order B shares
//! ([`FirstOrderDress`](super::hessian::dress::FirstOrderDress)); and
//! `B̃_vv`'s host slab up to a device copy ([`DressPhase::upload_vv`]).
//! Written from the safe wrappers alone.

use std::ops::DerefMut;
use std::sync::{Mutex, PoisonError};

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, lt};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, HostSlice, HostSliceMut, PartMut, Ring,
    part, part_mut, split_at_mut,
};

use fb_recipes::einsum::{Block, contract, permute};

use crate::{dress, unpack};

/// The dress phase of a closed-shell DF-CCSD turn on one GPU, cut from the
/// device bytes its caller grants: the batch width, in aux rows.
///
/// A task is a batch of aux rows of the MO store: the batch's rows of the
/// three blocks go up packed as the store holds them and are unpacked on
/// the device ([`unpack`]) into dense `n_mo × n_mo`
/// matrices `B_Q`, in the order frozen, active occupied, virtual; the
/// batch is dressed by "The dressing"'s blocks ([`dress`]),
/// `Σ_b B_Q,pb t_j^b` into the active occupied columns and then
/// `Σ_k t_k^a X_Q,kq` out of the virtual rows, each sum on one thread in
/// ascending order, so a row's arithmetic is the same at any batch width
/// and on any GPU; the
/// batch's rows of the four slabs the later
/// phases read are laid out aux-fastest by the permute and come down; and
/// the batch's share of `G̃ − 𝒯(G)`, `n_mo²`, is formed by contractions
/// over the batch's rows and comes down beside them. `t1 = 0` is the same
/// call: `1 ± t` is the identity, and the slabs are the store's blocks
/// unpacked.
///
/// **Over several GPUs** the batches are independent tasks, dealt in aux
/// order: batch `p` is GPU `p mod n`'s, of a run's `n`
/// ([`run_share`](DressPhase::run_share)). One phase serves them all, cut
/// from the smallest grant any GPU has. Each batch's rows of the slabs and
/// its share are written by it alone, and [`fock`](DressPhase::fock) adds
/// the shares in batch order, so the slabs do not depend on the width or
/// the GPU count and F̃ does not depend on the GPU count.
///
/// ```
/// use fb_cc::ccsd::dress::DressPhase;
///
/// // 116 aux functions; one frozen, 4 active occupied and 19 virtual orbitals.
/// let (q, orbitals) = (116, (1, 4, 19));
/// let phase = DressPhase::new(q, orbitals, usize::MAX).unwrap();
/// assert_eq!((phase.width(), phase.batches()), (116, 1));
/// // The least: one aux row.
/// let least = DressPhase::least_bytes(q, orbitals);
/// let phase = DressPhase::new(q, orbitals, least).unwrap();
/// assert_eq!((phase.width(), phase.batches()), (1, 116));
/// assert_eq!(8 * phase.device_len(), least);
/// // A byte under it is refused, naming the bytes.
/// let refused = DressPhase::new(q, orbitals, least - 1).unwrap_err();
/// assert!(refused.to_string().contains(&least.to_string()));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DressPhase {
    n_aux: usize,
    n_frz: usize,
    n_act: usize,
    n_vir: usize,
    width: usize,
    /// The batch's `n_mo²` stacks of rows: two, or three for the
    /// Hessian's first-order dress at a first-order B
    /// ([`FirstOrderDress`](super::hessian::dress::FirstOrderDress)).
    stacks: usize,
}

/// The host's ends of a dress phase, written by every GPU's
/// [`run_share`](DressPhase::run_share), each batch's elements by its task
/// alone: the four slabs of `docs/ccsd.md`, "The phases", aux-fastest over
/// the active occupied orbitals (`o`) and the virtuals (`v`), and every
/// batch's share of `G̃ − 𝒯(G)`. `vv` is not written by a share that
/// writes `B̃_vv` on its device instead. The first-order dress
/// ([`run_first_order_share`](DressPhase::run_first_order_share)) writes
/// `B̃ˣ`'s blocks into `oo`, `vo` and `vv` in the same layouts and its
/// shares into `shares`, and leaves `ov` alone.
#[derive(Debug)]
pub struct Dressed<'a> {
    /// `B̃_Q,ki` at `Q + n_aux (k + o i)`.
    pub oo: &'a mut [f64],
    /// `B̃_Q,ai` at `Q + n_aux (a + v i)`.
    pub vo: &'a mut [f64],
    /// `B_Q,ia`, undressed, at `Q + n_aux (a + v i)`.
    pub ov: &'a mut [f64],
    /// `B̃_Q,ac` at `Q + n_aux (c + v a)`.
    pub vv: &'a mut [f64],
    /// Batch `p`'s share of `G̃ − 𝒯(G)` at `p n_mo²`, row-major
    /// `n_mo × n_mo`.
    pub shares: &'a mut [f64],
}

impl DressPhase {
    /// The fewest device bytes the phase runs at, [`DressPhase::new`]'s
    /// floor: [`device_len`](DressPhase::device_len) at a batch of one aux
    /// row, a few `n_mo²`; `usize::MAX` past a `usize`.
    #[must_use]
    pub fn least_bytes(n_aux: usize, orbitals: (usize, usize, usize)) -> usize {
        Self::least(n_aux, orbitals, 2)
    }

    /// [`least_bytes`](DressPhase::least_bytes) at `stacks` stacks of a
    /// batch's rows.
    pub(crate) fn least(n_aux: usize, orbitals: (usize, usize, usize), stacks: usize) -> usize {
        let (n_frz, n_act, n_vir) = orbitals;
        Self::doubles(
            1,
            n_frz + n_act,
            n_act + n_vir,
            n_frz + n_act + n_vir,
            stacks,
        )
        .and_then(|w| w.checked_mul(size_of::<f64>()))
        .filter(|_| n_aux > 0)
        .unwrap_or(if n_aux == 0 { 0 } else { usize::MAX })
    }

    /// The phase over `n_aux` aux rows and `orbitals`, `(n_frz, n_act,
    /// n_vir)` frozen, active occupied and virtual, within `device_bytes`
    /// of device scratch: the widest batch that fits, up to every aux row.
    ///
    /// # Errors
    /// [`ErrorKind::InvalidConfig`](fb_core::error_handling::ErrorKind)
    /// for a grant under [`least_bytes`](DressPhase::least_bytes), naming
    /// both bytes.
    pub fn new(
        n_aux: usize,
        orbitals: (usize, usize, usize),
        device_bytes: usize,
    ) -> Result<DressPhase> {
        Self::cut(n_aux, orbitals, device_bytes, 2)
    }

    /// [`new`](DressPhase::new) at `stacks` stacks of a batch's rows.
    pub(crate) fn cut(
        n_aux: usize,
        orbitals: (usize, usize, usize),
        device_bytes: usize,
        stacks: usize,
    ) -> Result<DressPhase> {
        let (n_frz, n_act, n_vir) = orbitals;
        let (n_occ, n) = (n_frz + n_act, n_frz + n_act + n_vir);
        let words = device_bytes / size_of::<f64>();
        let fits = |w: usize| {
            Self::doubles(w, n_occ, n_act + n_vir, n, stacks).is_some_and(|d| d <= words)
        };
        let least = Self::least(n_aux, orbitals, stacks);
        if device_bytes < least {
            return Err(Error::config(format!(
                "the dress phase's grant of {device_bytes} bytes is under its least, {least} \
                 bytes: one aux row of {n} orbitals"
            )));
        }
        // The widest fitting width: the doubles grow with it.
        let (mut lo, mut hi) = (n_aux.min(1), n_aux);
        while lo < hi {
            let mid = hi - (hi - lo) / 2;
            if fits(mid) { lo = mid } else { hi = mid - 1 }
        }
        Ok(DressPhase {
            n_aux,
            n_frz,
            n_act,
            n_vir,
            width: lo,
            stacks,
        })
    }

    /// The doubles of device scratch at a batch of `w` rows over `n`
    /// orbitals, `n_occ` occupied and `active = n_act + n_vir`: `1 + t`,
    /// `1 − t` and the occupied projector; the batch undressed and
    /// dressed, the dressed rows first holding the batch packed as it
    /// comes up, and with three `stacks` the first-order B's rows dressed;
    /// two `n²` temporaries; the batch's Coulomb sums; its slabs'
    /// rows and share as they come down; and the exchange's two laid-out
    /// operands.
    fn doubles(w: usize, n_occ: usize, active: usize, n: usize, stacks: usize) -> Option<usize> {
        let sq = n.checked_mul(n)?;
        let rows = w.checked_mul(sq)?;
        let slabs = w.checked_mul(active.checked_mul(active)?)?;
        let exchange = 2usize.checked_mul(w)?.checked_mul(n)?.checked_mul(n_occ)?;
        sq.checked_mul(6)?
            .checked_add(rows.checked_mul(stacks)?)?
            .checked_add(w)?
            .checked_add(slabs)?
            .checked_add(exchange)
    }

    /// The aux rows, as [`new`](DressPhase::new) took them.
    pub(crate) fn n_aux(&self) -> usize {
        self.n_aux
    }

    /// `(n_frz, n_act, n_vir)`, as [`new`](DressPhase::new) took them.
    pub(crate) fn orbitals(&self) -> (usize, usize, usize) {
        (self.n_frz, self.n_act, self.n_vir)
    }

    fn n_occ(&self) -> usize {
        self.n_frz + self.n_act
    }

    pub(crate) fn n_mo(&self) -> usize {
        self.n_occ() + self.n_vir
    }

    /// The aux rows a batch holds; 0 with no aux row.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// The batches, `⌈n_aux / width⌉`, the last one ragged.
    #[must_use]
    pub fn batches(&self) -> usize {
        if self.width == 0 {
            0
        } else {
            self.n_aux.div_ceil(self.width)
        }
    }

    /// The device scratch [`run_share`](DressPhase::run_share) takes, in
    /// doubles.
    #[must_use]
    pub fn device_len(&self) -> usize {
        Self::doubles(
            self.width,
            self.n_occ(),
            self.n_act + self.n_vir,
            self.n_mo(),
            self.stacks,
        )
        .unwrap_or(usize::MAX)
    }

    /// The pinned staging [`run_share`](DressPhase::run_share) takes, in
    /// doubles: the three `n_mo²` constants, a batch's rows packed as the
    /// store holds them, `n_mo (n_mo + 1) / 2` a row, or a batch's slabs
    /// and share coming down, whichever is largest.
    #[must_use]
    pub fn staging_len(&self) -> usize {
        let (n, active) = (self.n_mo(), self.n_act + self.n_vir);
        (3 * n * n)
            .max(self.width * (n * (n + 1) / 2))
            .max(self.width * active * active + n * n)
    }

    /// The lengths of [`Dressed`]'s five slices, in doubles: `oo`, `vo`,
    /// `ov`, `vv` and `shares`.
    #[must_use]
    pub fn host_lens(&self) -> [usize; 5] {
        let (q, o, v, n) = (self.n_aux, self.n_act, self.n_vir, self.n_mo());
        [
            q * o * o,
            q * v * o,
            q * o * v,
            q * v * v,
            self.batches() * n * n,
        ]
    }

    /// Enqueue one GPU's share of the phase on `gpu`'s stream and bring
    /// its results down into `out`: `share` is `(k, n)`, GPU `k` of the
    /// `n` the phase is dealt over, its batches those `p ≡ k (mod n)`. One
    /// GPU's run is the share `(0, 1)`. The shares are independent, each
    /// enqueued from its GPU's thread; `out` is locked only while a
    /// batch's results are copied into it.
    ///
    /// `store` is the MO store's three blocks (`docs/memory.md`, "The MO
    /// store"), `(ij|Q)`, `(ai|Q)` and `(ab|Q)` over every occupied and
    /// every virtual orbital, row `Q` of each contiguous: the triangles'
    /// `(p, q)`, `p ≥ q`, at `p (p + 1) / 2 + q` and `(ai|Q)`'s at
    /// `a + n_vir i`. `t1` is `t_i^a` at `a + n_vir i` over the active
    /// occupied orbitals. `scratch` is [`device_len`](DressPhase::device_len)
    /// doubles and `staging` [`staging_len`](DressPhase::staging_len);
    /// neither's contents on entry are read, and the staging is handed
    /// back. `out`'s slices are [`host_lens`](DressPhase::host_lens) long,
    /// and only the share's batches' elements of them are written. With
    /// `vv`, the caller's `B̃_vv` on this GPU in `out.vv`'s layout, the
    /// share's rows of `B̃_vv` are written there instead and stay on the
    /// device: `out.vv` is not read or written, and may be empty.
    ///
    /// The staging is a ring of one on `ring`, a stream of its own, forked
    /// from the GPU's stream behind what last read the device end and
    /// joined back into it; the host waits on that one copy, never on the
    /// GPU's stream (`docs/gpu_layer.md`, "The runtime"), before it
    /// rewrites the buffer or reads what came down.
    ///
    /// # Errors
    /// An enqueue's or a contraction's failure, or a fault a wait on the
    /// staging's copy surfaces; the staging is then leaked, since a copy of
    /// it may still run.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(store[0].len(), self.n_aux * self.n_occ() * (self.n_occ() + 1) / 2)
            && eq!(store[1].len(), self.n_aux * self.n_vir * self.n_occ())
            && eq!(store[2].len(), self.n_aux * self.n_vir * (self.n_vir + 1) / 2),
        "the store's blocks are n_aux rows of the occupied triangle, the vir-occ block and the virtual triangle"
    )]
    #[debug_requires(eq!(t1.len(), self.n_act * self.n_vir), "t1 is n_act × n_vir")]
    #[debug_requires(
        eq!(self.device_len(), scratch.len()) && eq!(self.staging_len(), staging.len()),
        "the scratch and the staging are what the phase declared"
    )]
    #[debug_requires(
        vv.as_ref().is_none_or(|vv| vv.len() == self.host_lens()[3]),
        "a device B_vv is n_aux × n_vir × n_vir"
    )]
    #[allow(clippy::too_many_arguments, reason = "the phase's inputs and buffers")]
    pub fn run_share<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: H,
        store: [&[f64]; 3],
        t1: &[f64],
        scratch: &mut impl DeviceSliceMut<f64>,
        out: &Mutex<Dressed<'_>>,
        vv: Option<PartMut<'_, f64>>,
    ) -> Result<H> {
        self.run(
            share,
            gpu,
            ring,
            staging,
            (store, None),
            (t1, None),
            scratch,
            out,
            vv,
        )
    }

    /// Enqueue one GPU's share of the first-order dress along the singles
    /// vector `r1` (`docs/eom_ccsd.md`, "The first-order dress") and bring
    /// its results down into `out`: [`run_share`](DressPhase::run_share)'s
    /// batches, deal, scratch, staging and ring, each batch dressed at
    /// `t1` as there and then carried to `B̃ˣ_Q = [B̃_Q, x]`, `x` the
    /// `n_mo × n_mo` matrix whose one block is `x_ai = R_i^a`. `r1` is
    /// `R_i^a` at `a + n_vir i` over the active occupied orbitals, as `t1`.
    ///
    /// `out.oo`, `out.vo` and `out.vv` take `B̃ˣ`'s blocks in
    /// [`Dressed`]'s layouts; `B_ov` has none, and `out.ov` is not read or
    /// written, and may be empty. `out.shares` takes each batch's share of
    /// `Σ_Q (2 J̃ˣ_Q B̃_Q − B̃_Q x B̃_Q)`, `J̃ˣ_Q = Σ_kc B_Q,kc R_k^c`, which
    /// [`first_order_fock`](DressPhase::first_order_fock) adds to
    /// `[F̃, x]`. With `vv`, the share's rows of `B̃ˣ_vv` are written there
    /// instead, as `run_share`'s of `B̃_vv` are.
    ///
    /// A batch's arithmetic: `Y_Q = B̃_Q x` over every row and the active
    /// columns, one gemm; `B̃ˣ_oo` is `Y`'s active rows and `B̃ˣ_vo` its
    /// virtual ones less `Σ_k R_k^a B̃_Q,ki`; `B̃ˣ_vv = −Σ_k R_k^a
    /// B_Q,kb`; the share's exchange is `Σ_Q Y_Q B̃_Q` over the active
    /// occupied orbitals. Every batch is one task's, so the slabs and the
    /// shares do not depend on the GPU count; the gemms' shapes follow the
    /// batch's width, so a different grant may round them otherwise.
    ///
    /// ```
    /// use fb_cc::ccsd::dress::DressPhase;
    ///
    /// // B_ov has no first-order block: oo, vo and vv come down.
    /// let phase = DressPhase::new(116, (1, 4, 19), usize::MAX).unwrap();
    /// let [oo, vo, _, vv, shares] = phase.host_lens();
    /// assert_eq!((oo, vo, vv, shares), (116 * 16, 116 * 76, 116 * 361, 576));
    /// ```
    ///
    /// # Errors
    /// [`run_share`](DressPhase::run_share)'s.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(store[0].len(), self.n_aux * self.n_occ() * (self.n_occ() + 1) / 2)
            && eq!(store[1].len(), self.n_aux * self.n_vir * self.n_occ())
            && eq!(store[2].len(), self.n_aux * self.n_vir * (self.n_vir + 1) / 2),
        "the store's blocks are n_aux rows of the occupied triangle, the vir-occ block and the virtual triangle"
    )]
    #[debug_requires(
        eq!(t1.len(), self.n_act * self.n_vir) && eq!(r1.len(), self.n_act * self.n_vir),
        "t1 and r1 are n_act × n_vir"
    )]
    #[debug_requires(
        eq!(self.device_len(), scratch.len()) && eq!(self.staging_len(), staging.len()),
        "the scratch and the staging are what the phase declared"
    )]
    #[debug_requires(
        vv.as_ref().is_none_or(|vv| vv.len() == self.host_lens()[3]),
        "a device B_vv is n_aux × n_vir × n_vir"
    )]
    #[allow(clippy::too_many_arguments, reason = "the phase's inputs and buffers")]
    pub fn run_first_order_share<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: H,
        store: [&[f64]; 3],
        (t1, r1): (&[f64], &[f64]),
        scratch: &mut impl DeviceSliceMut<f64>,
        out: &Mutex<Dressed<'_>>,
        vv: Option<PartMut<'_, f64>>,
    ) -> Result<H> {
        self.run(
            share,
            gpu,
            ring,
            staging,
            (store, None),
            (t1, Some(r1)),
            scratch,
            out,
            vv,
        )
    }

    /// The body of [`run_share`](DressPhase::run_share); along `r1`, of
    /// [`run_first_order_share`](DressPhase::run_first_order_share); and
    /// along a first-order store `first`, with or without `r1`, of
    /// [`FirstOrderDress::run_share`](super::hessian::dress::FirstOrderDress::run_share),
    /// whose phase holds three stacks.
    #[allow(clippy::too_many_arguments, reason = "the phase's inputs and buffers")]
    #[allow(clippy::too_many_lines, reason = "one batch's walk, three ends")]
    pub(crate) fn run<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: H,
        (store, first): ([&[f64]; 3], Option<[&[f64]; 3]>),
        (t1, r1): (&[f64], Option<&[f64]>),
        scratch: &mut impl DeviceSliceMut<f64>,
        out: &Mutex<Dressed<'_>>,
        mut vv: Option<PartMut<'_, f64>>,
    ) -> Result<H> {
        // INVARIANT: only FirstOrderDress passes a first-order store, and
        // its phase is cut at three stacks.
        debug_assert!(first.is_none() || self.stacks == 3);
        let (k, n_gpus) = share;
        let (q, w) = (self.n_aux, self.width);
        let (f, o, v, n_occ, n) = (
            self.n_frz,
            self.n_act,
            self.n_vir,
            self.n_occ(),
            self.n_mo(),
        );
        let sq = n * n;
        if (k..self.batches()).step_by(n_gpus).next().is_none() {
            return Ok(staging);
        }
        let (mut consts, rest) = split_at_mut(scratch, 3 * sq);
        let mut rest = rest;
        let (mut b, rest) = split_at_mut(&mut rest, w * sq);
        let mut rest = rest;
        let (mut bt, rest) = split_at_mut(&mut rest, w * sq);
        let mut rest = rest;
        let (mut btx, rest) = split_at_mut(&mut rest, (self.stacks - 2) * w * sq);
        let mut rest = rest;
        let (mut x, rest) = split_at_mut(&mut rest, sq);
        let mut rest = rest;
        let (mut g, rest) = split_at_mut(&mut rest, sq);
        let mut rest = rest;
        let (mut j, rest) = split_at_mut(&mut rest, w);
        let mut rest = rest;
        let active = o + v;
        let (mut down, mut laid) = split_at_mut(&mut rest, w * active * active + sq);

        // 1 + t, row-major n × n; then 1 − t and the occupied projector;
        // or, at first order, along r1 R at r1's layout, o × v, and x's
        // active columns, n × o, whose virtual rows are Rᵀ, and the
        // occupied projector.
        let mut host = staging;
        host[..3 * sq].fill(0.0);
        for p in 0..n {
            host[p * n + p] = 1.0;
        }
        for i in 0..o {
            for a in 0..v {
                host[(n_occ + a) * n + f + i] = t1[a + v * i];
            }
        }
        match (r1, first) {
            (None, None) => {
                for p in 0..n {
                    host[sq + p * n + p] = 1.0;
                }
                for i in 0..o {
                    for a in 0..v {
                        host[sq + (n_occ + a) * n + f + i] = -t1[a + v * i];
                    }
                }
                for p in 0..n_occ {
                    host[2 * sq + p * n + p] = 1.0;
                }
            }
            (r1, _) => {
                if let Some(r1) = r1 {
                    host[sq..][..o * v].copy_from_slice(r1);
                    for i in 0..o {
                        for a in 0..v {
                            host[sq + o * v + (n_occ + a) * o + i] = r1[a + v * i];
                        }
                    }
                }
                for p in 0..n_occ {
                    host[2 * sq + p * n + p] = 1.0;
                }
            }
        }
        let mut staging = Ring::upload(gpu.stream(), ring, host, &mut consts, true)?;
        let square = Block::whole(&[n, n]);

        for p in (k..self.batches()).step_by(n_gpus) {
            let (q0, m) = (p * w, w.min(q - p * w));
            // The batch's rows of the store, packed as it holds them, up
            // into the head of the dressed rows' scratch, then unpacked
            // into B_Q,pq at r n² + p n + q and dressed beside it.
            let mut host = staging.home()?;
            let packed = self.pack(store, q0, m, &mut host);
            let staging_up = Ring::upload(
                gpu.stream(),
                ring,
                host,
                &mut part_mut(&mut bt, 0, packed),
                true,
            )?;
            self.unpack_batch(gpu, m, &part(&bt, 0, packed), &mut b)?;
            // B̃ by "The dressing"'s blocks, t_j^b read from 1 + t's
            // virtual-by-active block.
            let t = part(&consts, n_occ * n + f, (v.max(1) - 1) * n + o);
            dress(gpu, m, (f, o, v), (&t, n), &b, &mut bt)?;
            // Along a first-order store, its batch's rows up behind B's
            // into the head of their dressed rows' room, unpacked into the
            // undressed rows' and dressed by the same blocks.
            let staging_up = match first {
                None => staging_up,
                Some(first) => {
                    let mut host = staging_up.home()?;
                    let packed = self.pack(first, q0, m, &mut host);
                    let up = Ring::upload(
                        gpu.stream(),
                        ring,
                        host,
                        &mut part_mut(&mut btx, 0, packed),
                        true,
                    )?;
                    self.unpack_batch(gpu, m, &part(&btx, 0, packed), &mut b)?;
                    dress(gpu, m, (f, o, v), (&t, n), &b, &mut btx)?;
                    up
                }
            };
            let batch = [m, n, n];
            // The slabs that come down, each its index in Dressed's
            // [oo, vo, ov, vv] and its pairs, none for a slab that does
            // not, laid in `down` in turn, and the share after them.
            let (slabs, at) = match (r1, first) {
                (None, None) => {
                    // The four slabs' rows of the batch, aux-fastest: oo
                    // (i, k, Q), vo (i, a, Q), ov (i, a, Q) undressed, vv
                    // (a, c, Q).
                    let lay = [
                        (
                            &bt,
                            Block::of(&batch, &[0, f, f], &[m, o, o]).permuted(&[2, 1, 0]),
                            o * o,
                        ),
                        (
                            &bt,
                            Block::of(&batch, &[0, n_occ, f], &[m, v, o]).permuted(&[2, 1, 0]),
                            v * o,
                        ),
                        (
                            &b,
                            Block::of(&batch, &[0, f, n_occ], &[m, o, v]).permuted(&[1, 2, 0]),
                            o * v,
                        ),
                        (
                            &bt,
                            Block::of(&batch, &[0, n_occ, n_occ], &[m, v, v]).permuted(&[1, 2, 0]),
                            v * v,
                        ),
                    ];
                    // B̃_vv's rows into the caller's device copy, where
                    // given: the three host slabs alone come down.
                    let mut slabs = [(0, o * o), (1, v * o), (2, o * v), (3, v * v)];
                    if let Some(vv) = vv.as_mut() {
                        let (from, block, _) = &lay[3];
                        let to = Block::of(&[v, v, q], &[0, 0, q0], &[v, v, m]);
                        permute(gpu, 1.0, (*from, block), 0.0, (vv, &to))?;
                        slabs[3].1 = 0;
                    }
                    let mut at = 0;
                    for (from, block, pairs) in &lay[..if vv.is_some() { 3 } else { 4 }] {
                        let to = Block::whole(block.dims());
                        permute(
                            gpu,
                            1.0,
                            (*from, block),
                            0.0,
                            (&mut part_mut(&mut down, at, pairs * m), &to),
                        )?;
                        at += pairs * m;
                    }
                    let mut share_out = part_mut(&mut down, at, sq);
                    // The share: −𝒯(G) over B, then G̃ over B̃ added.
                    let one_plus = part(&consts, 0, sq);
                    let one_minus = part(&consts, sq, sq);
                    let projector = part(&consts, 2 * sq, sq);
                    fock_part(gpu, self, m, &b, (&projector, &mut j), &mut g, &mut laid)?;
                    contract(
                        gpu,
                        1.0,
                        "pr,rs->ps",
                        (&g, &square),
                        (&one_plus, &square),
                        0.0,
                        (&mut x, &square),
                        &mut part_mut(&mut laid, 0, 0),
                    )?;
                    contract(
                        gpu,
                        -1.0,
                        "pr,rs->ps",
                        (&one_minus, &square),
                        (&x, &square),
                        0.0,
                        (&mut share_out, &square),
                        &mut part_mut(&mut laid, 0, 0),
                    )?;
                    // G̃ apart, then added: at t1 = 0 it is 𝒯(G) bitwise,
                    // and the share is zero.
                    fock_part(gpu, self, m, &bt, (&projector, &mut j), &mut x, &mut laid)?;
                    permute(gpu, 1.0, (&x, &square), 1.0, (&mut share_out, &square))?;
                    (slabs, at)
                }
                _ => {
                    let projector = part(&consts, 2 * sq, sq);
                    let (oo, vo) = (m * o * o, m * v * o);
                    let ov = if first.is_some() { m * o * v } else { 0 };
                    // The slabs in `down`: oo, vo, ov along B^x alone, vv
                    // where it comes down, then the share; a device vv
                    // past the share, up into the caller's copy at the end.
                    let on_device = vv.is_some();
                    let at = oo + vo + ov + if on_device { 0 } else { m * v * v };
                    let vv_at = if on_device { at + sq } else { oo + vo + ov };
                    let slabs = [
                        (0, o * o),
                        (1, v * o),
                        (2, if first.is_some() { o * v } else { 0 }),
                        (3, if on_device { 0 } else { v * v }),
                    ];
                    let into = Block::whole(&[v, v, m]);
                    let whole = Block::whole(&batch);
                    let sums = Block::whole(&[m]);
                    // Along t1^x, onto what B^x wrote, or in its place.
                    let beta = if first.is_some() { 1.0 } else { 0.0 };
                    if first.is_some() {
                        // 𝒯(B^x)'s four blocks, its ov block undressed, as
                        // run_share lays B̃'s.
                        for (from, at, len) in [
                            (
                                Block::of(&batch, &[0, f, f], &[m, o, o]).permuted(&[2, 1, 0]),
                                0,
                                oo,
                            ),
                            (
                                Block::of(&batch, &[0, n_occ, f], &[m, v, o]).permuted(&[2, 1, 0]),
                                oo,
                                vo,
                            ),
                            (
                                Block::of(&batch, &[0, f, n_occ], &[m, o, v]).permuted(&[1, 2, 0]),
                                oo + vo,
                                ov,
                            ),
                            (
                                Block::of(&batch, &[0, n_occ, n_occ], &[m, v, v])
                                    .permuted(&[1, 2, 0]),
                                vv_at,
                                m * v * v,
                            ),
                        ] {
                            let to = Block::whole(from.dims());
                            permute(
                                gpu,
                                1.0,
                                (&btx, &from),
                                0.0,
                                (&mut part_mut(&mut down, at, len), &to),
                            )?;
                        }
                        // The share along B^x: 2 Σ_Q (J̃_Q 𝒯(B^x)_Q +
                        // J̃^x_Q B̃_Q) − Σ_Q (𝒯(B^x)_Q O B̃_Q + B̃_Q O
                        // 𝒯(B^x)_Q).
                        let mut share_out = part_mut(&mut down, at, sq);
                        for (traced, scaled, beta) in [(&bt, &btx, 0.0), (&btx, &bt, 1.0)] {
                            contract(
                                gpu,
                                1.0,
                                "Qrs,rs->Q",
                                (traced, &whole),
                                (&projector, &square),
                                0.0,
                                (&mut j, &sums),
                                &mut part_mut(&mut laid, 0, 0),
                            )?;
                            contract(
                                gpu,
                                2.0,
                                "Q,Qpq->pq",
                                (&j, &sums),
                                (scaled, &whole),
                                beta,
                                (&mut share_out, &square),
                                &mut part_mut(&mut laid, 0, 0),
                            )?;
                        }
                        let left = Block::of(&batch, &[0, 0, 0], &[m, n, n_occ]);
                        let right = Block::of(&batch, &[0, 0, 0], &[m, n_occ, n]);
                        for (a, c) in [(&btx, &bt), (&bt, &btx)] {
                            contract(
                                gpu,
                                -1.0,
                                "Qpo,Qoq->pq",
                                (a, &left),
                                (c, &right),
                                1.0,
                                (&mut share_out, &square),
                                &mut laid,
                            )?;
                        }
                    }
                    if r1.is_some() {
                        let r = part(&consts, sq, o * v);
                        let columns = part(&consts, sq + o * v, n * o);
                        let rows = Block::whole(&[m, n, o]);
                        // Y_Q,pj = Σ_b B̃_Q,pb R_j^b over every row p, into
                        // the undressed rows' room, which no more is read.
                        contract(
                            gpu,
                            1.0,
                            "Qpr,rj->Qpj",
                            (&bt, &whole),
                            (&columns, &Block::whole(&[n, o])),
                            0.0,
                            (&mut b, &rows),
                            &mut part_mut(&mut laid, 0, 0),
                        )?;
                        // B̃ˣ_oo = Y's active rows; B̃ˣ_vo = Y's virtual
                        // rows less Σ_k R_k^a B̃_Q,ki.
                        for (at, len, from) in [
                            (0, oo, Block::of(&[m, n, o], &[0, f, 0], &[m, o, o])),
                            (oo, vo, Block::of(&[m, n, o], &[0, n_occ, 0], &[m, v, o])),
                        ] {
                            let from = from.permuted(&[2, 1, 0]);
                            let to = Block::whole(from.dims());
                            permute(
                                gpu,
                                1.0,
                                (&b, &from),
                                beta,
                                (&mut part_mut(&mut down, at, len), &to),
                            )?;
                        }
                        contract(
                            gpu,
                            -1.0,
                            "ka,Qki->iaQ",
                            (&r, &Block::whole(&[o, v])),
                            (&bt, &Block::of(&batch, &[0, f, f], &[m, o, o])),
                            1.0,
                            (&mut part_mut(&mut down, oo, vo), &Block::whole(&[o, v, m])),
                            &mut laid,
                        )?;
                        // B̃ˣ_vv = −Σ_k R_k^a B_Q,kb, B_ov undressed in B̃.
                        contract(
                            gpu,
                            -1.0,
                            "ak,kbQ->abQ",
                            (&columns, &Block::of(&[n, o], &[n_occ, 0], &[v, o])),
                            (
                                &bt,
                                &Block::of(&batch, &[0, f, n_occ], &[m, o, v]).permuted(&[1, 2, 0]),
                            ),
                            beta,
                            (&mut part_mut(&mut down, vv_at, m * v * v), &into),
                            &mut laid,
                        )?;
                        // The share: 2 Σ_Q J̃ˣ_Q B̃_Q, J̃ˣ_Q = Σ_kc B_Q,kc
                        // R_k^c, less Σ_Q Σ_j Y_Q,pj B̃_Q,jq.
                        let mut share_out = part_mut(&mut down, at, sq);
                        contract(
                            gpu,
                            1.0,
                            "Qkc,kc->Q",
                            (&bt, &Block::of(&batch, &[0, f, n_occ], &[m, o, v])),
                            (&r, &Block::whole(&[o, v])),
                            0.0,
                            (&mut j, &sums),
                            &mut laid,
                        )?;
                        contract(
                            gpu,
                            2.0,
                            "Q,Qpq->pq",
                            (&j, &sums),
                            (&bt, &whole),
                            beta,
                            (&mut share_out, &square),
                            &mut part_mut(&mut laid, 0, 0),
                        )?;
                        contract(
                            gpu,
                            -1.0,
                            "Qpj,Qjq->pq",
                            (&b, &rows),
                            (&bt, &Block::of(&batch, &[0, f, 0], &[m, o, n])),
                            1.0,
                            (&mut share_out, &square),
                            &mut laid,
                        )?;
                    }
                    if let Some(vv) = vv.as_mut() {
                        let to = Block::of(&[v, v, q], &[0, 0, q0], &[v, v, m]);
                        permute(
                            gpu,
                            1.0,
                            (&part(&down, vv_at, m * v * v), &into),
                            0.0,
                            (vv, &to),
                        )?;
                    }
                    (slabs, at)
                }
            };
            // Down, then into the host's ends.
            let host = staging_up.home()?;
            let copy = Ring::download(gpu.stream(), ring, host, &part(&down, 0, at + sq))?;
            let host = copy.home()?;
            {
                let mut out = out.lock().unwrap_or_else(PoisonError::into_inner);
                let Dressed {
                    oo,
                    vo,
                    ov,
                    vv,
                    shares,
                } = &mut *out;
                let ends = [&mut **oo, &mut **vo, &mut **ov, &mut **vv];
                let mut from = 0;
                for (slab, pairs) in slabs {
                    for pair in 0..pairs {
                        ends[slab][q0 + q * pair..][..m]
                            .copy_from_slice(&host[from + m * pair..][..m]);
                    }
                    from += pairs * m;
                }
                shares[p * sq..][..sq].copy_from_slice(&host[from..][..sq]);
            }
            staging = Ring::Home(host);
        }
        staging.home()
    }

    /// `B̃_vv`'s host slab, [`Dressed::vv`] as every GPU's
    /// [`run_share`](DressPhase::run_share) left it, up into `to`, this
    /// GPU's device copy in the same layout, through `staging` a run of
    /// its length at a time: the copy over several GPUs, whose shares
    /// each wrote their batches' rows of the slab alone.
    ///
    /// The staging is a ring of one on `ring`, as
    /// [`run_share`](DressPhase::run_share)'s is: the first run's upload is
    /// forked from the GPU's stream behind what last read `to`, the rest
    /// go up behind it on `ring`, each joined back into the GPU's stream,
    /// and the host waits on one copy before it rewrites the buffer and
    /// on the last before it hands the buffer back (`docs/gpu_layer.md`,
    /// "The runtime").
    ///
    /// # Errors
    /// An enqueue's failure, or a fault a wait on the staging's copy
    /// surfaces; the staging is then leaked.
    #[debug_requires(
        eq!(vv.len(), self.host_lens()[3]) && eq!(to.len(), vv.len()),
        "B_vv and its device copy are n_aux × n_vir × n_vir"
    )]
    #[debug_requires(lt!(0, HostSlice::len(&staging)), "the staging holds a double")]
    pub fn upload_vv<H: HostSlice<f64> + DerefMut<Target = [f64]>>(
        &self,
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: H,
        vv: &[f64],
        to: &mut impl DeviceSliceMut<f64>,
    ) -> Result<H> {
        let len = HostSlice::len(&staging);
        let mut staging = Ring::Home(staging);
        for (p, run) in vv.chunks(len).enumerate() {
            let dst = &mut part_mut(to, p * len, run.len());
            staging = Ring::upload(gpu.stream(), ring, staging.fill(run)?, dst, p == 0)?;
        }
        staging.home()
    }

    /// The batch's `m` rows from aux row `q0` of the store's three blocks
    /// into `host`'s head, packed as the store holds them, one block after
    /// another: `m` rows of `(ij|Q)`'s triangle, of `(ai|Q)` and of
    /// `(ab|Q)`'s triangle. Returns the doubles written, `m n_mo (n_mo +
    /// 1) / 2`.
    fn pack(&self, store: [&[f64]; 3], q0: usize, m: usize, host: &mut [f64]) -> usize {
        let mut at = 0;
        for (block, row) in store.into_iter().zip(self.packed_rows()) {
            host[at..][..m * row].copy_from_slice(&block[q0 * row..][..m * row]);
            at += m * row;
        }
        at
    }

    /// A row's doubles in each of the store's three blocks: the occupied
    /// triangle, the vir-occ block and the virtual triangle.
    pub(crate) fn packed_rows(&self) -> [usize; 3] {
        let (n_occ, v) = (self.n_occ(), self.n_vir);
        [n_occ * (n_occ + 1) / 2, v * n_occ, v * (v + 1) / 2]
    }

    /// The batch's `m` packed rows, as [`pack`](DressPhase::pack) laid
    /// them, into `b`'s head, `B_Q,pq` dense at `r n² + p n + q`: the two
    /// triangles by the unpack, `(ai|Q)` into both of its blocks by the
    /// permute. A copy, every element one of the store's.
    fn unpack_batch(
        &self,
        gpu: &GpuResources,
        m: usize,
        packed: &impl DeviceSlice<f64>,
        b: &mut impl DeviceSliceMut<f64>,
    ) -> Result<()> {
        let (n_occ, v, n) = (self.n_occ(), self.n_vir, self.n_mo());
        let [t_occ, vo, t_vir] = self.packed_rows();
        let batch = [m, n, n];
        let (occ, rest) = (m * t_occ, m * (t_occ + vo));
        unpack(
            gpu,
            &part(packed, 0, occ),
            (b, &Block::of(&batch, &[0, 0, 0], &[m, n_occ, n_occ])),
        )?;
        unpack(
            gpu,
            &part(packed, rest, m * t_vir),
            (b, &Block::of(&batch, &[0, n_occ, n_occ], &[m, v, v])),
        )?;
        // (ai|Q) at a + v i: B_Q,ia as it lies, and B_Q,ai transposed.
        let mixed = part(packed, occ, m * vo);
        let from = Block::whole(&[m, n_occ, v]);
        permute(
            gpu,
            1.0,
            (&mixed, &from),
            0.0,
            (b, &Block::of(&batch, &[0, 0, n_occ], &[m, n_occ, v])),
        )?;
        let into = Block::of(&batch, &[0, n_occ, 0], &[m, v, n_occ]).permuted(&[0, 2, 1]);
        permute(gpu, 1.0, (&mixed, &from), 0.0, (b, &into))
    }

    /// F̃, the dressed Fock matrix, `n_mo × n_mo` row-major into `fock`:
    /// `𝒯(ε) = diag(ε)` with `(ε_a − ε_i) t_i^a` at `(a, i)`, then every
    /// batch's share of `G̃ − 𝒯(G)` added in batch order, whatever the GPU
    /// count and the deal. `eps` is every orbital's energy, `t1` and
    /// `shares` as [`run_share`](DressPhase::run_share) takes and leaves
    /// them.
    ///
    /// ```
    /// use fb_cc::ccsd::dress::DressPhase;
    ///
    /// // One active occupied orbital and one virtual, one aux row.
    /// let phase = DressPhase::new(1, (0, 1, 1), usize::MAX).unwrap();
    /// let mut fock = [f64::NAN; 4];
    /// phase.fock(&[-1.0, 0.5], &[0.25], &[0.0, 1.0, 2.0, 3.0], &mut fock);
    /// assert_eq!(fock, [-1.0, 1.0, 2.0 + 1.5 * 0.25, 3.5]);
    /// ```
    #[debug_requires(
        eq!(eps.len(), self.n_mo())
            && eq!(t1.len(), self.n_act * self.n_vir)
            && eq!(shares.len(), self.host_lens()[4])
            && eq!(fock.len(), self.n_mo() * self.n_mo()),
        "an energy an orbital, t1 n_act × n_vir, every batch's share and F̃ n_mo × n_mo"
    )]
    pub fn fock(&self, eps: &[f64], t1: &[f64], shares: &[f64], fock: &mut [f64]) {
        let (n, f, o, v) = (self.n_mo(), self.n_frz, self.n_act, self.n_vir);
        let n_occ = self.n_occ();
        fock.fill(0.0);
        for p in 0..n {
            fock[p * n + p] = eps[p];
        }
        for i in 0..o {
            for a in 0..v {
                fock[(n_occ + a) * n + f + i] = (eps[n_occ + a] - eps[f + i]) * t1[a + v * i];
            }
        }
        for share in shares.chunks_exact(n * n) {
            for (x, s) in fock.iter_mut().zip(share) {
                *x += s;
            }
        }
    }

    /// F̃ˣ, F̃'s derivative along the singles vector `r1`, `n_mo × n_mo`
    /// row-major into `out` (`docs/eom_ccsd.md`, "The first-order
    /// dress"): the commutator `[F̃, x] = F̃ x − x F̃`, then every batch's
    /// share of `Σ_Q (2 J̃ˣ_Q B̃_Q − B̃_Q x B̃_Q)` added in batch order,
    /// whatever the GPU count and the deal. `fock` is F̃ as
    /// [`fock`](DressPhase::fock) leaves it, `r1` and `shares` as
    /// [`run_first_order_share`](DressPhase::run_first_order_share) takes
    /// and leaves them.
    ///
    /// ```
    /// use fb_cc::ccsd::dress::DressPhase;
    ///
    /// // One active occupied orbital and one virtual, one aux row:
    /// // x = [[0, 0], [r, 0]], [F̃, x] = [[F̃_01 r, 0], [(F̃_11 − F̃_00) r, −r F̃_01]].
    /// let phase = DressPhase::new(1, (0, 1, 1), usize::MAX).unwrap();
    /// let mut out = [f64::NAN; 4];
    /// let fock = [-1.0, 0.5, 0.25, 2.0];
    /// phase.first_order_fock(&fock, &[0.5], &[0.0, 1.0, 2.0, 3.0], &mut out);
    /// assert_eq!(out, [0.25, 1.0, 3.5, 2.75]);
    /// ```
    #[debug_requires(
        eq!(fock.len(), self.n_mo() * self.n_mo())
            && eq!(r1.len(), self.n_act * self.n_vir)
            && eq!(shares.len(), self.host_lens()[4])
            && eq!(out.len(), self.n_mo() * self.n_mo()),
        "F̃ n_mo × n_mo, r1 n_act × n_vir, every batch's share and F̃ˣ n_mo × n_mo"
    )]
    pub fn first_order_fock(&self, fock: &[f64], r1: &[f64], shares: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        self.add_commutator(fock, r1, out);
        self.add_shares(shares, out);
    }

    /// `[F̃, x] = F̃ x − x F̃` added into `out`, `x` along `r1` as
    /// [`first_order_fock`](DressPhase::first_order_fock)'s.
    pub(crate) fn add_commutator(&self, fock: &[f64], r1: &[f64], out: &mut [f64]) {
        let (n, f, o, v) = (self.n_mo(), self.n_frz, self.n_act, self.n_vir);
        let n_occ = self.n_occ();
        // F̃ x: x's columns are the active occupied ones.
        for p in 0..n {
            for i in 0..o {
                out[p * n + f + i] += (0..v)
                    .map(|a| fock[p * n + n_occ + a] * r1[a + v * i])
                    .sum::<f64>();
            }
        }
        // − x F̃: x's rows are the virtual ones.
        for a in 0..v {
            for q in 0..n {
                out[(n_occ + a) * n + q] -= (0..o)
                    .map(|k| r1[a + v * k] * fock[(f + k) * n + q])
                    .sum::<f64>();
            }
        }
    }

    /// Every batch's share added into `out` in batch order.
    pub(crate) fn add_shares(&self, shares: &[f64], out: &mut [f64]) {
        let n = self.n_mo();
        for share in shares.chunks_exact(n * n) {
            for (x, s) in out.iter_mut().zip(share) {
                *x += s;
            }
        }
    }
}

/// `G = Σ_Q [2 B_Q J_Q − B_Q,po′ B_Q,o′q]` over the batch's `m` rows of
/// `rows` into `out`, `J_Q = Σ_o′ B_Q,o′o′` by the occupied projector.
#[allow(
    clippy::too_many_arguments,
    reason = "the batch, its sums and their scratch"
)]
fn fock_part(
    gpu: &GpuResources,
    phase: &DressPhase,
    m: usize,
    rows: &impl fb_core_gpu::device::DeviceSlice<f64>,
    (projector, j): (
        &impl fb_core_gpu::device::DeviceSlice<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    out: &mut impl DeviceSliceMut<f64>,
    laid: &mut impl DeviceSliceMut<f64>,
) -> Result<()> {
    let (n, n_occ) = (phase.n_mo(), phase.n_occ());
    let (batch, square) = (Block::whole(&[m, n, n]), Block::whole(&[n, n]));
    let sums = Block::whole(&[m]);
    let none = &mut part_mut(laid, 0, 0);
    contract(
        gpu,
        1.0,
        "Qrs,rs->Q",
        (rows, &batch),
        (projector, &square),
        0.0,
        (&mut *j, &sums),
        none,
    )?;
    contract(
        gpu,
        2.0,
        "Q,Qpq->pq",
        (&*j, &sums),
        (rows, &batch),
        0.0,
        (&mut *out, &square),
        none,
    )?;
    let left = Block::of(&[m, n, n], &[0, 0, 0], &[m, n, n_occ]);
    let right = Block::of(&[m, n, n], &[0, 0, 0], &[m, n_occ, n]);
    contract(
        gpu,
        -1.0,
        "Qpo,Qoq->pq",
        (rows, &left),
        (rows, &right),
        1.0,
        (out, &square),
        laid,
    )
}

#[cfg(test)]
mod tests {
    //! The phase's cut (host arithmetic, no device).

    use super::*;
    use fb_core::error_handling::ErrorKind;

    /// `docs/rules/cc.md`, "The DF-CCSD energy": a grant one byte under the
    /// least is refused as `InvalidConfig` naming the bytes; the least
    /// holds a batch of one row, and every aux row fits a large grant.
    #[test]
    fn a_grant_a_byte_under_the_least_is_refused_naming_the_bytes() {
        let (q, orbitals) = (23, (1, 3, 7));
        let least = DressPhase::least_bytes(q, orbitals);
        let refused = DressPhase::new(q, orbitals, least - 1).unwrap_err();
        assert_eq!(refused.kind, ErrorKind::InvalidConfig);
        let message = refused.to_string();
        assert!(
            message.contains(&least.to_string()) && message.contains(&(least - 1).to_string()),
            "{message}"
        );
        assert_eq!(DressPhase::new(q, orbitals, least).unwrap().width(), 1);
        let phase = DressPhase::new(q, orbitals, 8 * (least / 8 + 1000)).unwrap();
        assert!(phase.width() > 1 && 8 * phase.device_len() <= 8 * (least / 8 + 1000));
        assert_eq!(
            DressPhase::new(q, orbitals, usize::MAX).unwrap().batches(),
            1
        );
    }
}
