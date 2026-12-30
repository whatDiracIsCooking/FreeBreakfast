//! Holds the dress phase (`docs/ccsd.md`, "The phases").
//!
//! It carries the MO store's blocks through the similarity transform by
//! `exp(T1)` a batch of aux rows at a time, `B̃_Q = (1 − t) B_Q (1 + t)`
//! ("The dressing"), into the host slabs the ladder and residual phases read,
//! or `B̃_vv` into the caller's device copy, and each batch's share of `G̃ −
//! 𝒯(G)` for the dressed Fock matrix ("The dressed Fock matrix"):
//! [`DressPhase`] and its host's ends, [`Dressed`] and [`DressPhase::fock`];
//! the same batches carried to the first-order dress along a singles vector
//! (`docs/eom_ccsd.md`, "The first-order dress"), `B̃ˣ_Q = [B̃_Q, x]` and F̃ˣ
//! ([`DressPhase::run_first_order_share`], [`DressPhase::first_order_fock`]),
//! the body the Hessian's first-order dress at a first-order B shares
//! ([`FirstOrderDress`](super::hessian::dress::FirstOrderDress)); and
//! `B̃_vv`'s host slab up to a device copy ([`DressPhase::upload_vv`]).
//! Written from the safe wrappers alone.

mod run;

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::primitives::triangle_len;
use fb_core::{eq, lt};
use fb_core_gpu::budget::widest_in;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, HostSlice, Ring, part,
};
use fb_core_gpu::launch::unpack_lower_batch;
use fb_recipes::einsum::{Block, permute};

pub use self::run::{Ends, Undressed};
use super::OrbitalCounts;

/// The dress phase of a closed-shell DF-CCSD turn on one GPU, cut from the
/// device bytes its caller grants: the batch width, in aux rows.
///
/// A task is a batch of aux rows of the MO store: the batch's rows of the
/// three blocks go up packed as the store holds them and are unpacked on
/// the device ([`unpack_lower_batch`]) into dense `n_mo × n_mo`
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
/// use fb_cc::ccsd::OrbitalCounts;
/// use fb_cc::ccsd::dress::DressPhase;
///
/// // 116 aux functions; one frozen, 4 active occupied and 19 virtual orbitals.
/// let orbitals = OrbitalCounts {
///     n_frz: 1,
///     n_act: 4,
///     n_vir: 19,
/// };
/// let q = 116;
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
///
/// [`dress`]: crate::dress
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

/// Holds the host's ends of a dress phase.
///
/// They are written by every GPU's [`run_share`](DressPhase::run_share), each
/// batch's elements by its task alone: the four slabs of `docs/ccsd.md`, "The
/// phases", aux-fastest over the active occupied orbitals (`o`) and the
/// virtuals (`v`), and every batch's share of `G̃ − 𝒯(G)`. `vv` is not
/// written by a share that writes `B̃_vv` on its device instead. The
/// first-order dress
/// ([`run_first_order_share`](DressPhase::run_first_order_share)) writes
/// `B̃ˣ`'s blocks into `oo`, `vo` and `vv` in the same layouts and its shares
/// into `shares`, and leaves `ov` alone.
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
    pub fn least_bytes(n_aux: usize, orbitals: OrbitalCounts) -> usize {
        Self::least(n_aux, orbitals, 2)
    }

    /// [`least_bytes`](DressPhase::least_bytes) at `stacks` stacks of a
    /// batch's rows.
    pub(crate) fn least(n_aux: usize, orbitals: OrbitalCounts, stacks: usize) -> usize {
        let OrbitalCounts {
            n_frz,
            n_act,
            n_vir,
        } = orbitals;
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

    /// The phase over `n_aux` aux rows and `orbitals`, the frozen, active
    /// occupied and virtual ones, within `device_bytes` of device scratch:
    /// the widest batch that fits, up to every aux row.
    ///
    /// # Errors
    /// [`ErrorKind::InvalidConfig`](fb_core::error_handling::ErrorKind)
    /// for a grant under [`least_bytes`](DressPhase::least_bytes), naming
    /// both bytes.
    pub fn new(n_aux: usize, orbitals: OrbitalCounts, device_bytes: usize) -> Result<Self> {
        Self::cut(n_aux, orbitals, device_bytes, 2)
    }

    /// [`new`](DressPhase::new) at `stacks` stacks of a batch's rows.
    pub(crate) fn cut(
        n_aux: usize,
        orbitals: OrbitalCounts,
        device_bytes: usize,
        stacks: usize,
    ) -> Result<Self> {
        let OrbitalCounts {
            n_frz,
            n_act,
            n_vir,
        } = orbitals;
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
        let least = n_aux.min(1);
        Ok(Self {
            n_aux,
            n_frz,
            n_act,
            n_vir,
            width: widest_in(least, n_aux, fits).unwrap_or(least),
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

    /// The orbitals, as [`new`](DressPhase::new) took them.
    pub(crate) fn orbitals(&self) -> OrbitalCounts {
        OrbitalCounts {
            n_frz: self.n_frz,
            n_act: self.n_act,
            n_vir: self.n_vir,
        }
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
            .max(self.width * triangle_len(n))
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
        Ring::upload_chunked(gpu.stream(), ring, staging, vv, to, true)?.home()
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
        [triangle_len(n_occ), v * n_occ, triangle_len(v)]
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
        let rows = [n * n, n, 1];
        let stream = gpu.stream();
        unpack_lower_batch(stream, &part(packed, 0, occ), b, (m, n_occ), rows, 0)?;
        let virtual_block = n_occ * n + n_occ;
        unpack_lower_batch(
            stream,
            &part(packed, rest, m * t_vir),
            b,
            (m, v),
            rows,
            virtual_block,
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
    /// use fb_cc::ccsd::OrbitalCounts;
    /// use fb_cc::ccsd::dress::DressPhase;
    ///
    /// // One active occupied orbital and one virtual, one aux row.
    /// let orbitals = OrbitalCounts {
    ///     n_frz: 0,
    ///     n_act: 1,
    ///     n_vir: 1,
    /// };
    /// let phase = DressPhase::new(1, orbitals, usize::MAX).unwrap();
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
    /// use fb_cc::ccsd::OrbitalCounts;
    /// use fb_cc::ccsd::dress::DressPhase;
    ///
    /// // One active occupied orbital and one virtual, one aux row:
    /// // x = [[0, 0], [r, 0]], [F̃, x] = [[F̃_01 r, 0], [(F̃_11 − F̃_00) r, −r F̃_01]].
    /// let orbitals = OrbitalCounts {
    ///     n_frz: 0,
    ///     n_act: 1,
    ///     n_vir: 1,
    /// };
    /// let phase = DressPhase::new(1, orbitals, usize::MAX).unwrap();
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

#[cfg(test)]
mod tests {
    //! The phase's cut (host arithmetic, no device).

    use fb_core::error_handling::ErrorKind;

    use super::*;

    /// `docs/rules/cc.md`, "The DF-CCSD energy": a grant one byte under the
    /// least is refused as `InvalidConfig` naming the bytes; the least
    /// holds a batch of one row, and every aux row fits a large grant.
    #[test]
    fn a_grant_a_byte_under_the_least_is_refused_naming_the_bytes() {
        let orbitals = OrbitalCounts {
            n_frz: 1,
            n_act: 3,
            n_vir: 7,
        };
        let q = 23;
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
