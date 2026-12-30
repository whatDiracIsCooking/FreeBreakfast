//! Forms the ladder's part of Γ̃3 by virtual row block.
//!
//! Its two contractions and their scratch, the deal of its host ends, and
//! the run of one GPU's share, at the amplitudes
//! ([`DensityPhase::run_ladder_share`]) and to first order
//! ([`DensityPhase::run_ladder_x_share`]).

use std::ops::{Deref, DerefMut};

use contracts::debug_requires;
use fb_core::error_handling::Result;
use fb_core::{eq, le, lt};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, HostSlice, HostSliceMut, Part, Ring,
    part, part_mut, split_at_mut,
};
use fb_core_gpu::scope;
use fb_recipes::einsum::Block;

use super::DensityPhase;
use super::ops::{At, L2, Op, Pinned, Share, Span, T2, download, exec, scratch_len, slot};

/// One term of the ladder's share: a host `B̃_vv` and the device `t2` its M
/// contracts.
#[derive(Clone, Copy)]
struct Term<'a> {
    b_vv: &'a [f64],
    t2: Part<'a, f64>,
}

impl DensityPhase {
    /// The ladder's two contractions at row blocks `rows` and `cols` of
    /// virtuals, `B̃_vv`'s block B at `b_at` of slot 0: `M` into slot 1, and its
    /// product with the block into slot 2, written over at the rows' first
    /// product and added to after it.
    fn ladder_ops(&self, rows: Span, cols: Span, b_at: usize, first: bool) -> [Op; 2] {
        let (a0, wa) = (rows.first, rows.count);
        let (b0, wb) = (cols.first, cols.count);
        let (q, o, v) = (self.n_aux, self.n_act, self.n_vir);
        let beta = if first { 0.0 } else { 1.0 };
        [
            Op::Contract(
                1.0,
                "ijab,ijcd->abcd",
                (
                    L2,
                    Block::of(&[o, o, v, v], &[0, 0, a0, b0], &[o, o, wa, wb]),
                ),
                (T2, Block::whole(&[o, o, v, v])),
                0.0,
                (1, 0, Block::whole(&[wa, wb, v, v])),
            ),
            Op::Contract(
                2.0,
                "abcd,bdQ->acQ",
                (At::Slot(1, 0), Block::whole(&[wa, wb, v, v])),
                (At::Slot(0, b_at), Block::whole(&[wb, v, q])),
                beta,
                (2, 0, Block::whole(&[wa, v, q])),
            ),
        ]
    }

    /// The ladder family's scratch at width `w`, in doubles: `B̃_vv` whole
    /// or a block, `M`'s block, the rows' product and the contractions'
    /// scratch.
    pub(super) fn ladder_len(&self, w: usize, resident: bool) -> usize {
        let (q, v) = (self.n_aux, self.n_vir);
        let b_len = if resident { q * v * v } else { q * v * w };
        let block = Span { first: 0, count: w };
        let ops = self.ladder_ops(block, block, 0, true);
        let Some(scratch) = scratch_len(&ops) else {
            return usize::MAX;
        };
        b_len + w * w * v * v + w * v * q + scratch
    }

    /// The host ends of the ladder's part, dealt over `n` GPUs: element
    /// `k` is GPU `k`'s, what its
    /// [`run_ladder_share`](DensityPhase::run_ladder_share) takes, the row
    /// blocks `p ≡ k (mod n)` in order, each its part of `lad`.
    ///
    /// `lad` is the ladder's part of `Γ̃3_vv`, `n_vir × n_vir × n_aux` with
    /// `Γ̃3_Q,ac` at `Q + n_aux (c + n_vir a)`, `B̃_vv`'s layout, so a row
    /// block is one run. Its contents are not read.
    #[debug_requires(lt!(0, n), "a GPU at least")]
    #[debug_requires(
        eq!(lad.len(), self.n_aux * self.n_vir * self.n_vir),
        "lad is n_vir × n_vir × n_aux"
    )]
    #[must_use]
    pub fn deal_ladder<'a>(&self, n: usize, lad: &'a mut [f64]) -> Vec<Vec<&'a mut [f64]>> {
        let run = self.n_vir * self.n_aux;
        Self::deal_by(n, lad, self.row_blocks().map(|block| block.count * run))
    }

    /// Enqueue one GPU's share of the ladder's part on `gpu`'s stream and
    /// bring its rows down: `share` is `(k, n)`, GPU `k` of `n`, its tasks
    /// the row blocks `p ≡ k (mod n)`, and `tasks` their host ends as
    /// [`deal_ladder`](DensityPhase::deal_ladder) cut them. A share with no
    /// task does nothing.
    ///
    /// `b_vv` is `B̃_vv` on the host in its layout, `B̃_Q,ac` at
    /// `Q + n_aux (c + n_vir a)` ([`LadderPhase::run_share`]'s); `t2` and
    /// `l2` are `t2` and λ2 on the device, `n_act × n_act × n_vir × n_vir`
    /// row-major. `scratch` is [`device_len`](DensityPhase::device_len)
    /// doubles, `staging` and `landing`
    /// [`staging_len`](DensityPhase::staging_len) and
    /// [`landing_len`](DensityPhase::landing_len); none's contents are
    /// read, and both pinned buffers are handed back, staging first. The
    /// rings are [`LadderPhase::run_share`]'s, on `ring`.
    ///
    /// [`LadderPhase::run_share`]: crate::ccsd::ladder::LadderPhase::run_share
    ///
    /// # Errors
    /// An enqueue's failure, or a fault a wait on a pinned buffer's copy
    /// surfaces; the buffer is then leaked, since a copy of it may still
    /// run.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(b_vv.len(), self.n_aux * self.n_vir * self.n_vir),
        "B_vv is n_aux × n_vir × n_vir"
    )]
    #[debug_requires(
        eq!(t2.len(), self.n_act * self.n_act * self.n_vir * self.n_vir)
            && eq!(l2.len(), t2.len()),
        "t2 and λ2 are n_act × n_act × n_vir × n_vir"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&staging))
            && le!(self.landing_len(), HostSlice::len(&landing)),
        "the scratch, the staging and the landing hold what the phase declared"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    pub fn run_ladder_share<S, L>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: S,
        landing: L,
        b_vv: &[f64],
        t2: &impl DeviceSlice<f64>,
        l2: &impl DeviceSlice<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
        tasks: &mut [&mut [f64]],
    ) -> Result<(S, L)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        let terms = [Term {
            b_vv,
            t2: part(t2, 0, t2.len()),
        }];
        let l2 = part(l2, 0, l2.len());
        let share = Share {
            k: share.0,
            n_gpus: share.1,
            gpu,
            ring,
        };
        self.ladder_terms(
            share,
            Pinned { staging, landing },
            &terms,
            l2,
            scratch,
            tasks,
        )
    }

    /// Enqueue one GPU's share of the ladder's first-order part on `gpu`'s
    /// stream and bring its rows down into `tasks`, cut as
    /// [`deal_ladder`](DensityPhase::deal_ladder) cuts the ladder's part:
    ///
    /// ```text
    /// Γ̃3^(x)_Q,ac = 2 Σ_bd M^(x)_abcd B̃_Q,bd + 2 Σ_bd M_abcd B̃^(x)_Q,bd        M^(x)_abcd = Σ_ij λ_ij^ab t^x_ij^cd
    /// ```
    ///
    /// `b_vv_x` is the first-order `B̃^(x)_vv` and `tangent` the first
    /// term's `B̃_vv` and `t2^x` on the device, both in
    /// [`run_ladder_share`](DensityPhase::run_ladder_share)'s layouts, the
    /// rest its. With `tangent` none the part is the second term alone, M
    /// against a first-order vv block at `t2^x = 0`. A row block's terms
    /// add in order, the first's blocks B ascending, then the second's,
    /// each block streamed through the staging; with `tangent` none the
    /// run is [`run_ladder_share`](DensityPhase::run_ladder_share)'s at
    /// `b_vv_x`.
    ///
    /// # Errors
    /// [`run_ladder_share`](DensityPhase::run_ladder_share)'s.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(b_vv_x.len(), self.n_aux * self.n_vir * self.n_vir),
        "B̃^(x)_vv is n_aux × n_vir × n_vir"
    )]
    #[debug_requires(
        tangent.is_none_or(|(b_vv, t2x)| {
            b_vv.len() == self.n_aux * self.n_vir * self.n_vir && t2x.len() == t2.len()
        }),
        "B̃_vv is n_aux × n_vir × n_vir and t2^x t2's length"
    )]
    #[debug_requires(
        eq!(t2.len(), self.n_act * self.n_act * self.n_vir * self.n_vir)
            && eq!(l2.len(), t2.len()),
        "t2 and λ2 are n_act × n_act × n_vir × n_vir"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&staging))
            && le!(self.landing_len(), HostSlice::len(&landing)),
        "the scratch, the staging and the landing hold what the phase declared"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    pub fn run_ladder_x_share<S, L>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: S,
        landing: L,
        b_vv_x: &[f64],
        tangent: Option<(&[f64], Part<'_, f64>)>,
        t2: &impl DeviceSlice<f64>,
        l2: &impl DeviceSlice<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
        tasks: &mut [&mut [f64]],
    ) -> Result<(S, L)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        let second = Term {
            b_vv: b_vv_x,
            t2: part(t2, 0, t2.len()),
        };
        let l2 = part(l2, 0, l2.len());
        let buffers = Pinned { staging, landing };
        let share = Share {
            k: share.0,
            n_gpus: share.1,
            gpu,
            ring,
        };
        match tangent {
            Some((b_vv, t2)) => {
                let terms = [Term { b_vv, t2 }, second];
                self.ladder_terms(share, buffers, &terms, l2, scratch, tasks)
            }
            None => self.ladder_terms(share, buffers, &[second], l2, scratch, tasks),
        }
    }

    /// The ladder's share over `terms`, each a host `B̃_vv` and the device
    /// `t2` its M contracts: each row block's sum of every term's products
    /// in order. `B̃_vv` is held whole only for one term in the resident
    /// regime, and streamed a block at a time otherwise.
    fn ladder_terms<S, L>(
        &self,
        share: Share<'_>,
        pinned: Pinned<S, L>,
        terms: &[Term<'_>],
        l2: Part<'_, f64>,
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
        let (q, v, w) = (self.n_aux, self.n_vir, self.width);
        if tasks.is_empty() {
            return Ok((staging, landing));
        }
        let run = q * v;
        let b_len = if self.resident { run * v } else { run * w };
        let resident = self.resident && terms.len() == 1;
        let mut whole = part_mut(scratch, 0, self.device_len());
        let (b, mut rest) = split_at_mut(&mut whole, b_len);
        let (m, mut rest) = split_at_mut(&mut rest, w * w * v * v);
        let (out, cs) = split_at_mut(&mut rest, w * v * q);
        let mut slots = [Some(b), Some(m), Some(out), Some(cs)];
        let mut staging = Ring::Home(staging);
        let mut landing = Ring::<L, false>::Home(landing);
        let mut up = false;
        let mine = self
            .row_blocks()
            .enumerate()
            .filter(|(p, _)| p % n_gpus == k);
        for (at, (_, rows)) in mine.enumerate() {
            for (term, &Term { b_vv, t2 }) in terms.iter().enumerate() {
                let inputs = [part(&t2, 0, 0), t2, part(&l2, 0, 0), l2];
                for cols in self.row_blocks() {
                    let (b0, wb) = (cols.first, cols.count);
                    let stage = scope!(trace, "rows");
                    if resident && !up {
                        // B_vv whole, a block at a time through the staging,
                        // the first behind what the caller enqueued.
                        let (src, dst) = (&b_vv[..run * v], slot(&mut slots, 0)?);
                        staging = Ring::upload_chunked(
                            gpu.stream(),
                            ring,
                            staging.home()?,
                            src,
                            dst,
                            true,
                        )?;
                        up = true;
                    }
                    if !resident {
                        let len = run * wb;
                        let mut host = staging.home()?;
                        host[..len].copy_from_slice(&b_vv[run * b0..][..len]);
                        let dst = &mut part_mut(slot(&mut slots, 0)?, 0, len);
                        staging = Ring::upload(gpu.stream(), ring, host, dst, true)?;
                    }
                    stage.end([gpu.stream()])?;
                    let stage = scope!(trace, "ladder");
                    let b_at = if resident { run * b0 } else { 0 };
                    let first = term == 0 && b0 == 0;
                    let ops = self.ladder_ops(rows, cols, b_at, first);
                    exec(gpu, &ops, &mut slots, &inputs, 3)?;
                    stage.end([gpu.stream()])?;
                }
            }
            let len = tasks[at].len();
            landing = download(
                gpu,
                ring,
                landing,
                slots[2].as_ref(),
                len,
                at.checked_sub(1).map(|p| &mut *tasks[p]),
            )?;
        }
        let staging = staging.home()?;
        let last = tasks.len() - 1;
        let landing = landing.land(tasks[last])?;
        Ok((staging, landing))
    }
}
