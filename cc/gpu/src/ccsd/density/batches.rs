//! Runs the densities by aux batch: D once a GPU, and each batch's rows of Γ3.
//!
//! The deal of Γ3's host ends, the run of one GPU's share
//! ([`DensityPhase::run_share`]), and the body it shares with Λ1's
//! residual and its tangent in the integrals, which make a share of g1 of
//! each batch in place of its rows ([`Batch`]).

use std::ops::{Deref, DerefMut};

use contracts::debug_requires;
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::triangle_len;
use fb_core::{eq, le, lt};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, HostSlice, HostSliceMut, Part, Ring, part_mut, split_at_mut,
};
use fb_core_gpu::scope;
use fb_recipes::einsum::Block;
use fb_recipes::identity;

use super::DensityPhase;
use super::lists::{
    BLOCKS, BT, Commutator, FB, G, H, IN, JQ, OB, OS, PQ, SLOTS, U, V, VB, WB, XB, XM, YB, YM, Z,
    ZB,
};
use super::ops::{At, Op, Run, download, exec, slot};
use crate::ccsd::{Pinned, Share};

/// What [`DensityPhase::densities`] makes of each batch: its rows of Γ3;
/// its share of g1, h's term on the first batch; or its share of g1's
/// tangent at the first-order dressed rows `rows`, in Γ3's layout, the
/// ladder's first-order part `lad_x`, in `lad`'s, and the first-order
/// dressed core Hamiltonian `h_x`.
#[derive(Clone, Copy)]
pub(super) enum Batch<'a> {
    Gamma,
    Lambda(&'a [f64]),
    Tangent(FirstOrder<'a>),
}

/// The first-order inputs of g1's tangent in the integrals, on the host.
#[derive(Clone, Copy)]
pub struct FirstOrder<'a> {
    /// The first-order dressed rows `B̃ˣ`, in Γ3's layout
    /// ([`deal_batches`](DensityPhase::deal_batches)).
    pub rows: &'a [f64],
    /// The ladder's part at `B̃ˣ_vv`, in the ladder's part's layout.
    pub lad_x: &'a [f64],
    /// The first-order dressed core Hamiltonian 𝒯(h)ˣ, `n_mo × n_mo`
    /// row-major.
    pub h_x: &'a [f64],
}

/// What a share of the densities reads: the MO store and the ladder's part
/// on the host, the amplitudes and the multipliers on the device.
#[derive(Clone, Copy)]
pub struct Sources<'a> {
    /// The MO store's three blocks, every occupied orbital's, in aux rows:
    /// `(ij|Q)` the occupied triangle `i ≥ j` at `i (i + 1) / 2 + j`,
    /// `(ai|Q)` `n_vir × n_occ` column-major, `(ab|Q)` the virtual triangle
    /// (`docs/memory.md`, "The MO store").
    pub store: [&'a [f64]; 3],
    /// The ladder's part, as
    /// [`run_ladder_share`](DensityPhase::run_ladder_share) left it.
    pub lad: &'a [f64],
    /// `t1`, `n_act × n_vir` row-major.
    pub t1: Part<'a, f64>,
    /// `t2`, `n_act × n_act × n_vir × n_vir` row-major, with the pair
    /// symmetry.
    pub t2: Part<'a, f64>,
    /// λ1, in `t1`'s layout.
    pub l1: Part<'a, f64>,
    /// λ2, in `t2`'s layout, with the pair symmetry.
    pub l2: Part<'a, f64>,
}

/// What [`DensityPhase::densities`] reads: a share's [`Sources`], the
/// amplitude inputs in the lists' order, and what each batch makes.
pub(super) struct Batched<'a> {
    pub(super) store: [&'a [f64]; 3],
    pub(super) lad: &'a [f64],
    pub(super) batch: Batch<'a>,
    pub(super) amplitudes: [Part<'a, f64>; 4],
}

impl<'a> Batched<'a> {
    /// `from` with what each batch makes.
    pub(super) fn of(from: Sources<'a>, batch: Batch<'a>) -> Self {
        Self {
            store: from.store,
            lad: from.lad,
            batch,
            amplitudes: [from.t1, from.t2, from.l1, from.l2],
        }
    }
}

/// A batch of a share: its place in the family's order, its first aux row
/// and its row count.
#[derive(Clone, Copy)]
pub(super) struct Task {
    pub(super) p: usize,
    pub(super) q0: usize,
    pub(super) nr: usize,
}

impl DensityPhase {
    /// The host ends of Γ3, dealt over `n` GPUs: element `k` is GPU `k`'s,
    /// what its [`run_share`](DensityPhase::run_share) takes, the batches
    /// `p ≡ k (mod n)` in order, each its rows of `g3`.
    ///
    /// `g3` is Γ3, `n_aux × n_mo × n_mo` in aux rows, `Γ3_Q,pq` at
    /// `q + n_mo (p + n_mo Q)`, as the MO store's rows are; its contents
    /// are not read.
    #[debug_requires(lt!(0, n), "a GPU at least")]
    #[debug_requires(
        eq!(g3.len(), self.n_aux * self.n_mo() * self.n_mo()),
        "Γ3 is n_aux × n_mo × n_mo"
    )]
    #[must_use]
    pub fn deal_batches<'a>(&self, n: usize, g3: &'a mut [f64]) -> Vec<Vec<&'a mut [f64]>> {
        let row = self.n_mo() * self.n_mo();
        Self::deal_by(n, g3, self.batches().map(|(_, nr)| nr * row))
    }

    /// Enqueue `share` of the densities on its GPU's stream and bring its
    /// rows of Γ3 down, and D where asked.
    ///
    /// Its tasks are the batches `p ≡ share.k (mod share.n_gpus)`, and
    /// `tasks` their host ends as
    /// [`deal_batches`](DensityPhase::deal_batches) cut them.
    /// The intermediates are formed once, first, when the share has a task
    /// or `d` is given; D, `n_mo × n_mo` row-major, then goes into `d`.
    ///
    /// `from.lad` is read by every GPU. The buffers are as
    /// [`run_ladder_share`](DensityPhase::run_ladder_share)'s.
    ///
    /// # Errors
    /// As [`run_ladder_share`](DensityPhase::run_ladder_share)'s.
    #[debug_requires(lt!(share.k, share.n_gpus), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(from.store[0].len(), self.n_aux * triangle_len(self.n_occ()))
            && eq!(from.store[1].len(), self.n_aux * self.n_vir * self.n_occ())
            && eq!(from.store[2].len(), self.n_aux * triangle_len(self.n_vir)),
        "the MO store's three blocks, every occupied orbital's"
    )]
    #[debug_requires(
        eq!(from.lad.len(), self.n_aux * self.n_vir * self.n_vir),
        "lad is n_vir × n_vir × n_aux"
    )]
    #[debug_requires(
        eq!(from.t1.len(), self.n_act * self.n_vir)
            && eq!(from.l1.len(), from.t1.len())
            && eq!(from.t2.len(), self.n_act * self.n_act * self.n_vir * self.n_vir)
            && eq!(from.l2.len(), from.t2.len()),
        "t1 and λ1 are n_act × n_vir, t2 and λ2 n_act × n_act × n_vir × n_vir"
    )]
    #[debug_requires(
        d.as_ref().is_none_or(|d| d.len() == self.n_mo() * self.n_mo()),
        "D is n_mo × n_mo"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&pinned.staging))
            && le!(self.landing_len(), HostSlice::len(&pinned.landing)),
        "the scratch, the staging and the landing hold what the phase declared"
    )]
    pub fn run_share<S, L>(
        &self,
        share: Share<'_>,
        pinned: Pinned<S, L>,
        from: Sources<'_>,
        scratch: &mut impl DeviceSliceMut<f64>,
        d: Option<&mut [f64]>,
        tasks: &mut [&mut [f64]],
    ) -> Result<(S, L)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        let from = Batched::of(from, Batch::Gamma);
        self.densities(share, pinned, from, scratch, d, tasks)
    }

    /// [`run_share`](DensityPhase::run_share)'s body, and by `from.batch`
    /// [`run_lambda_share`](DensityPhase::run_lambda_share)'s and
    /// [`run_lambda_x_share`](DensityPhase::run_lambda_x_share)'s: each
    /// batch's g1 share, or its tangent's, in place of its rows of Γ3.
    pub(super) fn densities<S, L>(
        &self,
        share: Share<'_>,
        pinned: Pinned<S, L>,
        from: Batched<'_>,
        scratch: &mut impl DeviceSliceMut<f64>,
        d: Option<&mut [f64]>,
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
        if tasks.is_empty() && d.is_none() {
            return Ok((staging, landing));
        }
        let n = self.n_mo();
        let lens = self.batch_slots(self.batch);
        let mut whole = part_mut(scratch, 0, self.device_len());
        // The slots in order, each cut from the rest; the contractions'
        // scratch last.
        let mut rest = split_at_mut(&mut whole, 0).1;
        macro_rules! cut {
            ($($name:ident = $s:expr),+; $last:ident) => {
                $(
                    let ($name, tail) = split_at_mut(&mut rest, lens[$s]);
                    #[expect(
                        clippy::allow_attributes,
                        reason = "fires only in the expansion's last cut"
                    )]
                    #[allow(unused_mut, reason = "the last cut's rest is the contractions' scratch, taken as it is")]
                    let mut rest = tail;
                )+
                let $last = rest;
            };
        }
        cut!(
            s0 = IN, s1 = BT, s2 = G, s3 = H, s4 = ZB, s5 = VB, s6 = Z, s7 = V, s8 = JQ,
            s9 = PQ, s10 = U, s11 = XB, s12 = YB, s13 = OB, s14 = OS, s15 = WB, s16 = FB,
            s17 = XM, s18 = YM; s19
        );
        let mut slots = [
            s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15, s16, s17, s18,
            s19,
        ]
        .map(Some);
        let mut staging = Ring::Home(staging);
        let mut landing = Ring::<L, false>::Home(landing);
        let mut run = Run {
            gpu,
            ring,
            slots: &mut slots,
            inputs: &from.amplitudes,
        };
        self.intermediates(&mut run, d.is_some())?;
        if let Some(d) = d {
            let stage = scope!(trace, "download");
            landing = download(gpu, ring, landing, run.slots[H].as_ref(), n * n, None)?;
            landing = Ring::Home(landing.land(d)?);
            drop(stage);
        }
        let mine = self.batches().enumerate().filter(|(p, _)| p % n_gpus == k);
        for (at, (p, (q0, nr))) in mine.enumerate() {
            let task = Task { p, q0, nr };
            staging = self.upload_rows(&mut run, staging, &from, task)?;
            let stage = scope!(trace, "densities");
            let ops = self.batch_ops(nr);
            let result = match from.batch {
                Batch::Lambda(h) => {
                    staging = self.lambda_batch(&mut run, staging, &ops, task, h)?;
                    Z
                }
                Batch::Tangent(first) => {
                    staging = self.tangent_batch(&mut run, staging, &ops, task, first)?;
                    OB
                }
                Batch::Gamma => {
                    exec(gpu, &ops, run.slots, run.inputs, SLOTS)?;
                    G
                }
            };
            stage.end([gpu.stream()])?;
            let len = tasks[at].len();
            landing = download(
                gpu,
                ring,
                landing,
                run.slots[result].as_ref(),
                len,
                at.checked_sub(1).map(|p| &mut *tasks[p]),
            )?;
        }
        let staging = staging.home()?;
        let landing = match tasks.last_mut() {
            Some(last) => landing.land(last)?,
            None => landing.home()?,
        };
        Ok((staging, landing))
    }

    /// The intermediates every GPU forms once, from the unit matrix in
    /// `XM`, and with `d` D after them, in `H`'s head.
    fn intermediates(&self, run: &mut Run<'_, '_, '_>, d: bool) -> Status {
        let (gpu, n) = (run.gpu, self.n_mo());
        // The intermediates, from the unit matrix in XM.
        let stage = scope!(trace, "intermediates");
        identity(gpu, n, &mut part_mut(slot(run.slots, XM)?, 0, n * n))?;
        exec(gpu, &self.setup_ops(), run.slots, run.inputs, SLOTS)?;
        if d {
            exec(gpu, &self.d_ops(), run.slots, run.inputs, SLOTS)?;
        }
        stage.end([gpu.stream()])?;
        Ok(())
    }

    /// Uploads a batch's rows of the MO store, unpacked, and its rows of the
    /// ladder's part behind them, into `IN`.
    ///
    /// It waits for the staging's last copy, fills the host end and hands
    /// the ring back with the upload pending.
    fn upload_rows<'s, S>(
        &self,
        run: &mut Run<'_, 's, '_>,
        staging: Ring<'s, S>,
        from: &Batched<'_>,
        task: Task,
    ) -> Result<Ring<'s, S>>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
    {
        let (gpu, ring) = (run.gpu, run.ring);
        let (n, v, q) = (self.n_mo(), self.n_vir, self.n_aux);
        let Task { q0, nr, .. } = task;
        let stage = scope!(trace, "rows");
        let mut host = staging.home()?;
        for r in 0..nr {
            self.unpack(from.store, q0 + r, &mut host[r * n * n..][..n * n]);
        }
        let ladder = &mut host[nr * n * n..][..nr * v * v];
        for (r, row) in ladder.chunks_exact_mut(v * v).enumerate() {
            for (ac, x) in row.iter_mut().enumerate() {
                *x = from.lad[q0 + r + q * ac];
            }
        }
        let len = nr * (n * n + v * v);
        let dst = &mut part_mut(slot(run.slots, IN)?, 0, len);
        let staging = Ring::upload(gpu.stream(), ring, host, dst, true)?;
        stage.end([gpu.stream()])?;
        Ok(staging)
    }

    /// Enqueues a batch's share of g1 into `Z`, from its list `ops` and `h`.
    ///
    /// On the first batch it waits for the staging's last copy, stages `h`
    /// and hands the ring back with that upload pending.
    fn lambda_batch<'s, S>(
        &self,
        run: &mut Run<'_, 's, '_>,
        mut staging: Ring<'s, S>,
        ops: &[Op],
        task: Task,
        h: &[f64],
    ) -> Result<Ring<'s, S>>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
    {
        let (gpu, ring, n) = (run.gpu, run.ring, self.n_mo());
        let Task { p, nr, .. } = task;
        // Γ̃3 by blocks, its commutator with B̃ into Z; on the first
        // batch, h's after it from h in IN, once the batch's ops
        // have read its rows.
        exec(gpu, &ops[..BLOCKS], run.slots, run.inputs, SLOTS)?;
        let commutator = self.commutator(
            nr,
            Commutator {
                b: BT,
                g: G,
                to: Z,
                beta: 0.0,
            },
        );
        exec(gpu, &commutator, run.slots, run.inputs, SLOTS)?;
        if p == 0 {
            let mut host = staging.home()?;
            host[..n * n].copy_from_slice(h);
            let dst = &mut part_mut(slot(run.slots, IN)?, 0, n * n);
            staging = Ring::upload(gpu.stream(), ring, host, dst, true)?;
            exec(gpu, &self.one_electron(Z), run.slots, run.inputs, SLOTS)?;
        }
        Ok(staging)
    }

    /// Enqueues a batch's share of g1's tangent in the integrals into `OB`,
    /// from its list `ops` and the first-order inputs `first`.
    ///
    /// It waits for the staging's last copy before it stages the
    /// first-order rows, and on the first batch again before `h_x`, and
    /// hands the ring back with its last upload pending.
    fn tangent_batch<'s, S>(
        &self,
        run: &mut Run<'_, 's, '_>,
        mut staging: Ring<'s, S>,
        ops: &[Op],
        task: Task,
        first: FirstOrder<'_>,
    ) -> Result<Ring<'s, S>>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
    {
        let (gpu, ring) = (run.gpu, run.ring);
        let (n, v, q) = (self.n_mo(), self.n_vir, self.n_aux);
        let Task { p, q0, nr } = task;
        let FirstOrder { rows, lad_x, h_x } = first;
        let len = nr * (n * n + v * v);
        // Γ̃3 and B̃ by blocks; the first-order rows into IN, their
        // commutator with Γ̃3 into OB; B̃ kept in H while Γ̃3[B̃ˣ]
        // is the same ops over the first-order rows; its
        // commutator with B̃ added; on the first batch, 𝒯(h)ˣ's
        // term from IN through BT.
        exec(gpu, &ops[..BLOCKS], run.slots, run.inputs, SLOTS)?;
        let mut host = staging.home()?;
        host[..nr * n * n].copy_from_slice(&rows[q0 * n * n..][..nr * n * n]);
        let ladder = &mut host[nr * n * n..][..nr * v * v];
        for (r, row) in ladder.chunks_exact_mut(v * v).enumerate() {
            for (ac, x) in row.iter_mut().enumerate() {
                *x = lad_x[q0 + r + q * ac];
            }
        }
        let dst = &mut part_mut(slot(run.slots, IN)?, 0, len);
        staging = Ring::upload(gpu.stream(), ring, host, dst, true)?;
        let block = Block::whole(&[nr, n, n]);
        let at = |b, beta| Commutator {
            b,
            g: G,
            to: OB,
            beta,
        };
        let first = self.commutator(nr, at(IN, 0.0));
        let moves = [
            Op::Permute(1.0, (At::Slot(BT, 0), block), 0.0, (H, 0, block)),
            Op::Permute(1.0, (At::Slot(IN, 0), block), 0.0, (BT, 0, block)),
        ];
        exec(gpu, &first, run.slots, run.inputs, SLOTS)?;
        exec(gpu, &moves, run.slots, run.inputs, SLOTS)?;
        exec(gpu, &ops[2..BLOCKS], run.slots, run.inputs, SLOTS)?;
        let second = self.commutator(nr, at(H, 1.0));
        exec(gpu, &second, run.slots, run.inputs, SLOTS)?;
        if p == 0 {
            let mut host = staging.home()?;
            host[..n * n].copy_from_slice(h_x);
            let dst = &mut part_mut(slot(run.slots, IN)?, 0, n * n);
            staging = Ring::upload(gpu.stream(), ring, host, dst, true)?;
            let nn = Block::whole(&[n, n]);
            let dressed = [Op::Permute(1.0, (At::Slot(IN, 0), nn), 0.0, (BT, 0, nn))];
            exec(gpu, &dressed, run.slots, run.inputs, SLOTS)?;
            exec(
                gpu,
                &self.one_electron(OB)[2..],
                run.slots,
                run.inputs,
                SLOTS,
            )?;
        }
        Ok(staging)
    }
}
