//! Forms the generalized Fock matrix and the electronic energy by aux batch.
//!
//! Its list and scratch, the deal and the gather of its shares, and the
//! run of one GPU's share ([`DensityPhase::run_fock_share`]), over any D
//! and Γ3 of the phase's shapes.

use std::ops::{Deref, DerefMut};

use contracts::debug_requires;
use fb_core::error_handling::Result;
use fb_core::{eq, le, lt};
use fb_core_gpu::device::{DeviceSliceMut, HostSlice, HostSliceMut, Ring, part_mut, split_at_mut};
use fb_core_gpu::scope;
use fb_recipes::einsum::Block;

use super::DensityPhase;
use super::ops::{At, Op, download, exec, scratch_len, slot};
use crate::ccsd::{Pinned, Share};

/// What a share of the generalized Fock matrix contracts, on the host.
#[derive(Clone, Copy)]
pub struct FockSources<'a> {
    /// The MO store's blocks as [`run_share`](DensityPhase::run_share)
    /// reads them.
    pub store: [&'a [f64]; 3],
    /// Any h, `n_mo × n_mo` row-major.
    pub h: &'a [f64],
    /// Any D, `n_mo × n_mo` row-major.
    pub d: &'a [f64],
    /// Any Γ3, in [`deal_batches`](DensityPhase::deal_batches)'s layout.
    pub g3: &'a [f64],
}

impl DensityPhase {
    /// A batch of `nr` rows' list, slot 0 its rows of B then of Γ3, then on
    /// the first batch h and D: the energy share into slot 1's head and
    /// `F^g`'s after it. The last two are the first batch's alone.
    fn fock_ops(&self, nr: usize) -> [Op; 4] {
        let n = self.n_mo();
        let (nn, rows, one) = (
            Block::whole(&[n, n]),
            Block::whole(&[nr, n, n]),
            Block::whole(&[]),
        );
        let (b, g3) = (At::Slot(0, 0), At::Slot(0, nr * n * n));
        let (h, d) = (
            At::Slot(0, 2 * nr * n * n),
            At::Slot(0, 2 * nr * n * n + n * n),
        );
        [
            Op::Contract(1.0, "Qpr,Qqr->pq", (b, rows), (g3, rows), 0.0, (1, 1, nn)),
            Op::Contract(0.5, "Qpq,Qpq->", (b, rows), (g3, rows), 0.0, (1, 0, one)),
            Op::Contract(1.0, "pr,rq->pq", (h, nn), (d, nn), 1.0, (1, 1, nn)),
            Op::Contract(1.0, "pq,pq->", (h, nn), (d, nn), 1.0, (1, 0, one)),
        ]
    }

    /// The generalized Fock matrix's family's scratch at a batch of `nb`
    /// rows, in doubles: the batch's rows of B and Γ3 with h and D, the
    /// energy and the share, and the contractions' scratch.
    pub(super) fn fock_len(&self, nb: usize) -> usize {
        let n = self.n_mo();
        match scratch_len(&self.fock_ops(nb)) {
            Some(scratch) => 2 * nb * n * n + 2 * n * n + n * n + 1 + scratch,
            None => usize::MAX,
        }
    }

    /// The host ends of the generalized Fock matrix's shares, dealt over
    /// `n` GPUs: element `k` is GPU `k`'s, the batches `p ≡ k (mod n)` in
    /// order, each `n_mo² + 1` doubles of `shares`, which holds
    /// [`fock_shares_len`](DensityPhase::fock_shares_len) and is not read.
    #[debug_requires(lt!(0, n), "a GPU at least")]
    #[debug_requires(eq!(shares.len(), self.fock_shares_len()), "shares holds every batch's")]
    #[must_use]
    pub fn deal_fock<'a>(&self, n: usize, shares: &'a mut [f64]) -> Vec<Vec<&'a mut [f64]>> {
        let len = self.n_mo() * self.n_mo() + 1;
        Self::deal_by(n, shares, self.batches().map(|_| len))
    }

    /// Enqueue `share` of the generalized Fock matrix on its GPU's stream
    /// and bring its shares down.
    ///
    /// `share` and `tasks` are as [`run_share`](DensityPhase::run_share)'s,
    /// cut by [`deal_fock`](DensityPhase::deal_fock). Each task's host end gets
    /// its batch's `½ Σ_Q Σ_pq Γ3_Q,pq B_Q,pq` then
    /// `Σ_Q Σ_r B_Q,pr Γ3_Q,qr`, `n_mo × n_mo` row-major; the first batch's
    /// with `Σ h D` and `h D`.
    ///
    /// The buffers are as [`run_ladder_share`](DensityPhase::run_ladder_share)'s.
    ///
    /// # Errors
    /// As [`run_ladder_share`](DensityPhase::run_ladder_share)'s.
    #[debug_requires(lt!(share.k, share.n_gpus), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(from.h.len(), self.n_mo() * self.n_mo())
            && eq!(from.d.len(), from.h.len())
            && eq!(from.g3.len(), self.n_aux * from.h.len()),
        "h and D are n_mo × n_mo, Γ3 n_aux × n_mo × n_mo"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&pinned.staging))
            && le!(self.landing_len(), HostSlice::len(&pinned.landing)),
        "the scratch, the staging and the landing hold what the phase declared"
    )]
    pub fn run_fock_share<S, L>(
        &self,
        share: Share<'_>,
        pinned: Pinned<S, L>,
        from: FockSources<'_>,
        scratch: &mut impl DeviceSliceMut<f64>,
        tasks: &mut [&mut [f64]],
    ) -> Result<(S, L)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        let Share {
            k,
            n_gpus,
            gpu,
            ring,
        } = share;
        let Pinned { staging, landing } = pinned;
        let FockSources { store, h, d, g3 } = from;
        if tasks.is_empty() {
            return Ok((staging, landing));
        }
        let n = self.n_mo();
        let nb = self.batch;
        let mut whole = part_mut(scratch, 0, self.device_len());
        let (input, mut rest) = split_at_mut(&mut whole, 2 * nb * n * n + 2 * n * n);
        let (fe, cs) = split_at_mut(&mut rest, n * n + 1);
        let mut slots = [Some(input), Some(fe), Some(cs)];
        let mut staging = Ring::Home(staging);
        let mut landing = Ring::<L, false>::Home(landing);
        let mine = self.batches().enumerate().filter(|(p, _)| p % n_gpus == k);
        for (at, (p, (q0, nr))) in mine.enumerate() {
            let stage = scope!(trace, "rows");
            let mut host = staging.home()?;
            let rows = nr * n * n;
            for r in 0..nr {
                self.unpack(store, q0 + r, &mut host[r * n * n..][..n * n]);
            }
            host[rows..2 * rows].copy_from_slice(&g3[q0 * n * n..][..rows]);
            let mut len = 2 * rows;
            if p == 0 {
                host[len..len + n * n].copy_from_slice(h);
                host[len + n * n..len + 2 * n * n].copy_from_slice(d);
                len += 2 * n * n;
            }
            let dst = &mut part_mut(slot(&mut slots, 0)?, 0, len);
            staging = Ring::upload(gpu.stream(), ring, host, dst, true)?;
            stage.end([gpu.stream()])?;
            let stage = scope!(trace, "fock");
            let ops = self.fock_ops(nr);
            exec(gpu, &ops[..if p == 0 { 4 } else { 2 }], &mut slots, &[], 2)?;
            stage.end([gpu.stream()])?;
            landing = download(
                gpu,
                ring,
                landing,
                slots[1].as_ref(),
                n * n + 1,
                at.checked_sub(1).map(|p| &mut *tasks[p]),
            )?;
        }
        let staging = staging.home()?;
        let last = tasks.len() - 1;
        let landing = landing.land(tasks[last])?;
        Ok((staging, landing))
    }

    /// `F^g` into `fg`, `n_mo × n_mo` row-major, from every batch's share as
    /// [`deal_fock`](DensityPhase::deal_fock) cut them and
    /// [`run_fock_share`](DensityPhase::run_fock_share) filled them, added
    /// in batch order; and the electronic energy `Σ h D + ½ Σ Γ3 · B`, the
    /// same sum. The result is the same whatever the GPU count.
    #[debug_requires(eq!(shares.len(), self.fock_shares_len()), "shares holds every batch's")]
    #[debug_requires(eq!(fg.len(), self.n_mo() * self.n_mo()), "F^g is n_mo × n_mo")]
    pub fn gather_fock(&self, shares: &[f64], fg: &mut [f64]) -> f64 {
        fg.fill(0.0);
        let mut energy = 0.0;
        for share in shares.chunks_exact(fg.len() + 1) {
            energy += share[0];
            fg.iter_mut().zip(&share[1..]).for_each(|(f, s)| *f += s);
        }
        energy
    }
}
