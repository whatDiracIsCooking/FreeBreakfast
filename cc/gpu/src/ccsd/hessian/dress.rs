//! Holds the Hessian's first-order dress (`docs/ccsd_hessian.md`, "The
//! first-order quantities").
//!
//! It is the dressing's total derivative along a first-order store `B^x` on
//! every block and a first-order singles vector `t1^x`, either or both,
//! `𝒯(B^x) + [B̃, x(t1^x)]` with the undressed `B^x_ov`, and the first-order
//! dressed Fock matrix `F̃^(x)` beside it ([`FirstOrderDress`]). The dress
//! phase's batches, deal and host layouts ([`DressPhase`]), cut for one more
//! stack of a batch's rows. Written from the safe wrappers alone.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::Result;
use fb_core::{eq, lt};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, HostSliceMut};

use crate::ccsd::dress::{DressPhase, Ends, Undressed};
use crate::ccsd::{OrbitalCounts, Share};

/// What a first-order dress is taken along, either or both.
#[derive(Clone, Copy, Debug)]
pub struct Direction<'a> {
    /// The first-order store `B^x`, in the store's three blocks.
    pub store: Option<[&'a [f64]; 3]>,
    /// The first-order singles `t1^x`, `n_act × n_vir`.
    pub t1: Option<&'a [f64]>,
}

/// Holds the dress phase as it is cut for the first-order dress at a
/// first-order store.
///
/// Its batches also hold the first-order store's rows, undressed and then
/// dressed, so its least and its bytes are a stack of `n_mo²` a row over the
/// dress phase's, and a grant holds a narrower batch.
///
/// A batch's arithmetic is [`DressPhase::run_share`]'s on the batch's rows
/// of `B^x`, `𝒯(B^x)` by the same blocks, and along `t1^x`
/// [`DressPhase::run_first_order_share`]'s added to it; its share of
/// `F̃^(x)` the Fock build's first-order terms in each. Every batch is one
/// task's, so the slabs and the shares do not depend on the GPU count.
///
/// ```
/// use fb_cc::ccsd::OrbitalCounts;
/// use fb_cc::ccsd::dress::DressPhase;
/// use fb_cc::ccsd::hessian::dress::FirstOrderDress;
///
/// // 116 aux functions; one frozen, 4 active occupied and 19 virtual orbitals.
/// let q = 116;
/// let orbitals = OrbitalCounts {
///     n_frz: 1,
///     n_act: 4,
///     n_vir: 19,
/// };
/// let least = FirstOrderDress::least_bytes(q, orbitals);
/// assert_eq!(least - DressPhase::least_bytes(q, orbitals), 8 * 24 * 24);
/// let dress = FirstOrderDress::new(q, orbitals, least).unwrap();
/// assert_eq!((dress.phase().width(), 8 * dress.phase().device_len()), (1, least));
/// // A byte under it is refused, naming the bytes.
/// let refused = FirstOrderDress::new(q, orbitals, least - 1).unwrap_err();
/// assert!(refused.to_string().contains(&least.to_string()));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FirstOrderDress(DressPhase);

impl FirstOrderDress {
    /// The fewest device bytes the dress runs at, a batch of one aux row:
    /// [`DressPhase::least_bytes`] and one `n_mo²` more.
    #[must_use]
    pub fn least_bytes(n_aux: usize, orbitals: OrbitalCounts) -> usize {
        DressPhase::least(n_aux, orbitals, 3)
    }

    /// The dress over `n_aux` aux rows and `orbitals` within
    /// `device_bytes`, as [`DressPhase::new`]: the widest batch that fits.
    ///
    /// # Errors
    /// [`ErrorKind::InvalidConfig`](fb_core::error_handling::ErrorKind)
    /// for a grant under [`least_bytes`](FirstOrderDress::least_bytes),
    /// naming both bytes.
    pub fn new(n_aux: usize, orbitals: OrbitalCounts, device_bytes: usize) -> Result<Self> {
        DressPhase::cut(n_aux, orbitals, device_bytes, 3).map(FirstOrderDress)
    }

    /// Its phase: the batch width, the batches, and the scratch, staging
    /// and host lengths [`run_share`](FirstOrderDress::run_share) takes.
    #[must_use]
    pub fn phase(&self) -> &DressPhase {
        &self.0
    }

    /// Enqueue one GPU's share of the first-order dress and bring its
    /// results down into `to.host`, the share, scratch and staging of
    /// [`DressPhase::run_share`], at `from.t1` along `along.store`, the
    /// first-order store in `from.store`'s layout, and `along.t1` in
    /// `from.t1`'s.
    ///
    /// The host's `oo`, `vo` and `vv` take the first-order blocks
    /// `𝒯(B^x) + [B̃, x]` in [`Dressed`](crate::ccsd::dress::Dressed)'s
    /// layouts, and its `ov` the undressed `B^x_ov`; without
    /// `along.store`, `ov` is not read or written, and may be empty, as
    /// for [`DressPhase::run_first_order_share`]. Its `shares` takes each
    /// batch's share of `F̃^(x)`'s two-electron part,
    /// `Σ_Q [2 J̃_Q 𝒯(B^x)_Q + 2 J̃^x_Q B̃_Q − 𝒯(B^x)_Q O B̃_Q − B̃_Q O
    /// 𝒯(B^x)_Q]` and along `along.t1`
    /// [`DressPhase::run_first_order_share`]'s, which
    /// [`fock`](FirstOrderDress::fock) adds. With `to.vv`, the share's
    /// rows of the first-order `vv` block are written there instead.
    ///
    /// # Errors
    /// [`DressPhase::run_share`]'s.
    #[debug_requires(lt!(share.k, share.n_gpus), "the share is GPU k of n, k under n")]
    #[debug_requires(
        along.store.is_some() || along.t1.is_some(),
        "the dress is along a first-order store, a first-order t1 or both"
    )]
    #[debug_requires(
        [Some(from.store), along.store].into_iter().flatten().all(|s| {
            s.iter().zip(self.0.packed_rows()).all(|(b, row)| b.len() == self.0.n_aux() * row)
        }),
        "each store's blocks are n_aux rows of the occupied triangle, the vir-occ block and the virtual triangle"
    )]
    #[debug_requires(
        eq!(from.t1.len(), self.0.orbitals().n_act * self.0.orbitals().n_vir)
            && along.t1.is_none_or(|t1_x| t1_x.len() == from.t1.len()),
        "t1 and t1_x are n_act × n_vir"
    )]
    #[debug_requires(
        eq!(self.0.device_len(), scratch.len()) && eq!(self.0.staging_len(), staging.len()),
        "the scratch and the staging are what the phase declared"
    )]
    #[debug_requires(
        to.vv.as_ref().is_none_or(|vv| vv.len() == self.0.host_lens()[3]),
        "a device vv block is n_aux × n_vir × n_vir"
    )]
    pub fn run_share<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        share: Share<'_>,
        staging: H,
        from: Undressed<'_>,
        along: Direction<'_>,
        scratch: &mut impl DeviceSliceMut<f64>,
        to: Ends<'_, '_, '_>,
    ) -> Result<H> {
        let Share {
            k,
            n_gpus,
            gpu,
            ring,
        } = share;
        let mut walk = DressPhase::walk(k, n_gpus, gpu, ring, from.store, from.t1);
        walk.first = along.store;
        walk.r1 = along.t1;
        self.0.run(&walk, staging, scratch, to.host, to.vv)
    }

    /// `F̃^(x)`, `n_mo × n_mo` row-major into `out`: `𝒯(h_x)`, along `t1_x`
    /// the commutator `[F̃, x]` at `fock`, F̃ as [`DressPhase::fock`] leaves
    /// it, then every batch's share added in batch order, whatever the GPU
    /// count and the deal. `h_x` is the first-order one-electron matrix in
    /// the MO basis, `n_mo × n_mo` row-major; `t1`, `t1_x` and `shares` as
    /// [`run_share`](FirstOrderDress::run_share) takes and leaves them.
    ///
    /// ```
    /// use fb_cc::ccsd::OrbitalCounts;
    /// use fb_cc::ccsd::hessian::dress::FirstOrderDress;
    ///
    /// // One active occupied orbital and one virtual, one aux row, t1 = 0
    /// // and no t1_x: h_x and the share.
    /// let orbitals = OrbitalCounts {
    ///     n_frz: 0,
    ///     n_act: 1,
    ///     n_vir: 1,
    /// };
    /// let dress = FirstOrderDress::new(1, orbitals, usize::MAX).unwrap();
    /// let mut out = [f64::NAN; 4];
    /// let (h_x, shares) = ([1.0, 2.0, 2.0, 4.0], [0.5; 4]);
    /// dress.fock(&[0.0; 4], &h_x, &[0.0], None, &shares, &mut out);
    /// assert_eq!(out, [1.5, 2.5, 2.5, 4.5]);
    /// ```
    #[debug_requires(
        eq!(fock.len(), self.0.n_mo() * self.0.n_mo())
            && eq!(h_x.len(), fock.len())
            && eq!(t1.len(), self.0.orbitals().n_act * self.0.orbitals().n_vir)
            && eq!(shares.len(), self.0.host_lens()[4])
            && eq!(out.len(), fock.len()),
        "F̃ and h_x n_mo × n_mo, t1 n_act × n_vir, every batch's share and F̃^(x) n_mo × n_mo"
    )]
    #[debug_requires(
        t1_x.is_none_or(|t1_x| t1_x.len() == t1.len()),
        "t1_x is n_act × n_vir"
    )]
    pub fn fock(
        &self,
        fock: &[f64],
        h_x: &[f64],
        t1: &[f64],
        t1_x: Option<&[f64]>,
        shares: &[f64],
        out: &mut [f64],
    ) {
        let OrbitalCounts {
            n_frz: f,
            n_act: o,
            n_vir: v,
        } = self.0.orbitals();
        let n = self.0.n_mo();
        let n_occ = f + o;
        // 𝒯(h_x) = (1 − t) h_x (1 + t) in place: h_x (1 + t) adds into
        // the active occupied columns from the virtual ones, then (1 − t)
        // takes from the virtual rows the active occupied ones.
        out.copy_from_slice(h_x);
        for p in 0..n {
            for i in 0..o {
                out[p * n + f + i] += (0..v)
                    .map(|a| out[p * n + n_occ + a] * t1[a + v * i])
                    .sum::<f64>();
            }
        }
        for a in 0..v {
            for q in 0..n {
                out[(n_occ + a) * n + q] -= (0..o)
                    .map(|k| t1[a + v * k] * out[(f + k) * n + q])
                    .sum::<f64>();
            }
        }
        if let Some(t1_x) = t1_x {
            self.0.add_commutator(fock, t1_x, out);
        }
        self.0.add_shares(shares, out);
    }
}
