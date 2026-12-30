//! Runs the densities by aux batch: D once a GPU, and each batch's rows of Γ3.
//!
//! The deal of Γ3's host ends, the run of one GPU's share
//! ([`DensityPhase::run_share`]), and the body it shares with Λ1's
//! residual and its tangent in the integrals, which make a share of g1 of
//! each batch in place of its rows ([`Batch`]).

use std::ops::{Deref, DerefMut};

use contracts::debug_requires;
use fb_core::error_handling::Result;
use fb_core::primitives::triangle_len;
use fb_core::{eq, le, lt};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, HostSlice, HostSliceMut, Part, Ring,
    part, part_mut, split_at_mut,
};
use fb_core_gpu::scope;
use fb_recipes::einsum::Block;
use fb_recipes::identity;

use super::DensityPhase;
use super::lists::{
    BLOCKS, BT, FB, G, H, IN, JQ, OB, OS, PQ, SLOTS, U, V, VB, WB, XB, XM, YB, YM, Z, ZB,
};
use super::ops::{At, Op, download, exec, slot};

/// What [`DensityPhase::densities`] makes of each batch: its rows of Γ3;
/// its share of g1, h's term on the first batch; or its share of g1's
/// tangent at the first-order dressed rows `rows`, in Γ3's layout, the
/// ladder's first-order part `lad_x`, in `lad`'s, and the first-order
/// dressed core Hamiltonian `h_x`.
#[derive(Clone, Copy)]
pub(super) enum Batch<'a> {
    Gamma,
    Lambda(&'a [f64]),
    Tangent {
        rows: &'a [f64],
        lad_x: &'a [f64],
        h_x: &'a [f64],
    },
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

    /// Enqueue one GPU's share of the densities on `gpu`'s stream and bring
    /// its rows of Γ3 down, and D where asked: `share` is `(k, n)`, GPU `k`
    /// of `n`, its tasks the batches `p ≡ k (mod n)`, and `tasks` their
    /// host ends as [`deal_batches`](DensityPhase::deal_batches) cut them.
    /// The intermediates are formed once, first, when the share has a task
    /// or `d` is given; D, `n_mo × n_mo` row-major, then goes into `d`.
    ///
    /// `store` is the MO store's three blocks on the host
    /// (`docs/memory.md`, "The MO store"), every occupied orbital's, in aux
    /// rows: `(ij|Q)` the occupied triangle `i ≥ j` at `i (i + 1) / 2 + j`,
    /// `(ai|Q)` `n_vir × n_occ` column-major, `(ab|Q)` the virtual triangle.
    /// `lad` is the ladder's part as
    /// [`run_ladder_share`](DensityPhase::run_ladder_share) left it, read by
    /// every GPU. `t1` and `l1` are `t1` and λ1, `n_act × n_vir`, and `t2`
    /// and `l2` `t2` and λ2, `n_act × n_act × n_vir × n_vir`, row-major on
    /// the device, `t2` and λ2 with the pair symmetry. The buffers are as
    /// [`run_ladder_share`](DensityPhase::run_ladder_share)'s.
    ///
    /// # Errors
    /// As [`run_ladder_share`](DensityPhase::run_ladder_share)'s.
    #[debug_requires(lt!(share.0, share.1), "the share is GPU k of n, k under n")]
    #[debug_requires(
        eq!(store[0].len(), self.n_aux * triangle_len(self.n_occ()))
            && eq!(store[1].len(), self.n_aux * self.n_vir * self.n_occ())
            && eq!(store[2].len(), self.n_aux * triangle_len(self.n_vir)),
        "the MO store's three blocks, every occupied orbital's"
    )]
    #[debug_requires(
        eq!(lad.len(), self.n_aux * self.n_vir * self.n_vir),
        "lad is n_vir × n_vir × n_aux"
    )]
    #[debug_requires(
        eq!(t1.len(), self.n_act * self.n_vir)
            && eq!(l1.len(), t1.len())
            && eq!(t2.len(), self.n_act * self.n_act * self.n_vir * self.n_vir)
            && eq!(l2.len(), t2.len()),
        "t1 and λ1 are n_act × n_vir, t2 and λ2 n_act × n_act × n_vir × n_vir"
    )]
    #[debug_requires(
        d.as_ref().is_none_or(|d| d.len() == self.n_mo() * self.n_mo()),
        "D is n_mo × n_mo"
    )]
    #[debug_requires(
        le!(self.device_len(), scratch.len())
            && le!(self.staging_len(), HostSlice::len(&staging))
            && le!(self.landing_len(), HostSlice::len(&landing)),
        "the scratch, the staging and the landing hold what the phase declared"
    )]
    #[expect(clippy::too_many_arguments, reason = "the phase's inputs and buffers")]
    pub fn run_share<S, L>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: S,
        landing: L,
        store: [&[f64]; 3],
        lad: &[f64],
        t1: &impl DeviceSlice<f64>,
        t2: &impl DeviceSlice<f64>,
        l1: &impl DeviceSlice<f64>,
        l2: &impl DeviceSlice<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
        d: Option<&mut [f64]>,
        tasks: &mut [&mut [f64]],
    ) -> Result<(S, L)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        let amplitudes = [
            part(t1, 0, t1.len()),
            part(t2, 0, t2.len()),
            part(l1, 0, l1.len()),
            part(l2, 0, l2.len()),
        ];
        self.densities(
            share,
            gpu,
            ring,
            staging,
            landing,
            store,
            lad,
            Batch::Gamma,
            amplitudes,
            scratch,
            d,
            tasks,
        )
    }

    /// [`run_share`](DensityPhase::run_share)'s body, and by `batch`
    /// [`run_lambda_share`](DensityPhase::run_lambda_share)'s and
    /// [`run_lambda_x_share`](DensityPhase::run_lambda_x_share)'s: each
    /// batch's g1 share, or its tangent's, in place of its rows of Γ3.
    #[expect(clippy::too_many_arguments, reason = "the phase's inputs and buffers")]
    #[expect(
        clippy::too_many_lines,
        reason = "the slots are cut from one another in order, and every batch's list names them all"
    )]
    pub(super) fn densities<S, L>(
        &self,
        share: (usize, usize),
        gpu: &GpuResources,
        ring: &ForkStream,
        staging: S,
        landing: L,
        store: [&[f64]; 3],
        lad: &[f64],
        batch: Batch<'_>,
        inputs: [Part<'_, f64>; 4],
        scratch: &mut impl DeviceSliceMut<f64>,
        d: Option<&mut [f64]>,
        tasks: &mut [&mut [f64]],
    ) -> Result<(S, L)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        let (k, n_gpus) = share;
        if tasks.is_empty() && d.is_none() {
            return Ok((staging, landing));
        }
        let (n, v, q) = (self.n_mo(), self.n_vir, self.n_aux);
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
        // The intermediates, from the unit matrix in XM.
        let stage = scope!(trace, "intermediates");
        identity(gpu, n, &mut part_mut(slot(&mut slots, XM)?, 0, n * n))?;
        exec(gpu, &self.setup_ops(), &mut slots, &inputs, SLOTS)?;
        if d.is_some() {
            exec(gpu, &self.d_ops(), &mut slots, &inputs, SLOTS)?;
        }
        stage.end([gpu.stream()])?;
        if let Some(d) = d {
            let stage = scope!(trace, "download");
            landing = download(gpu, ring, landing, slots[H].as_ref(), n * n, None)?;
            landing = Ring::Home(landing.land(d)?);
            drop(stage);
        }
        let mine = self.batches().enumerate().filter(|(p, _)| p % n_gpus == k);
        for (at, (p, (q0, nr))) in mine.enumerate() {
            let stage = scope!(trace, "rows");
            let mut host = staging.home()?;
            for r in 0..nr {
                self.unpack(store, q0 + r, &mut host[r * n * n..][..n * n]);
            }
            let ladder = &mut host[nr * n * n..][..nr * v * v];
            for (r, row) in ladder.chunks_exact_mut(v * v).enumerate() {
                for (ac, x) in row.iter_mut().enumerate() {
                    *x = lad[q0 + r + q * ac];
                }
            }
            let len = nr * (n * n + v * v);
            let dst = &mut part_mut(slot(&mut slots, IN)?, 0, len);
            staging = Ring::upload(gpu.stream(), ring, host, dst, true)?;
            stage.end([gpu.stream()])?;
            let stage = scope!(trace, "densities");
            let ops = self.batch_ops(nr);
            let result = match batch {
                // Γ̃3 by blocks, its commutator with B̃ into Z; on the first
                // batch, h's after it from h in IN, once the batch's ops
                // have read its rows.
                Batch::Lambda(h) => {
                    exec(gpu, &ops[..BLOCKS], &mut slots, &inputs, SLOTS)?;
                    let commutator = self.commutator(nr, (BT, G), (Z, 0.0));
                    exec(gpu, &commutator, &mut slots, &inputs, SLOTS)?;
                    if p == 0 {
                        let mut host = staging.home()?;
                        host[..n * n].copy_from_slice(h);
                        let dst = &mut part_mut(slot(&mut slots, IN)?, 0, n * n);
                        staging = Ring::upload(gpu.stream(), ring, host, dst, true)?;
                        exec(gpu, &self.one_electron(Z), &mut slots, &inputs, SLOTS)?;
                    }
                    Z
                }
                // Γ̃3 and B̃ by blocks; the first-order rows into IN, their
                // commutator with Γ̃3 into OB; B̃ kept in H while Γ̃3[B̃ˣ]
                // is the same ops over the first-order rows; its
                // commutator with B̃ added; on the first batch, 𝒯(h)ˣ's
                // term from IN through BT.
                Batch::Tangent { rows, lad_x, h_x } => {
                    exec(gpu, &ops[..BLOCKS], &mut slots, &inputs, SLOTS)?;
                    let mut host = staging.home()?;
                    host[..nr * n * n].copy_from_slice(&rows[q0 * n * n..][..nr * n * n]);
                    let ladder = &mut host[nr * n * n..][..nr * v * v];
                    for (r, row) in ladder.chunks_exact_mut(v * v).enumerate() {
                        for (ac, x) in row.iter_mut().enumerate() {
                            *x = lad_x[q0 + r + q * ac];
                        }
                    }
                    let dst = &mut part_mut(slot(&mut slots, IN)?, 0, len);
                    staging = Ring::upload(gpu.stream(), ring, host, dst, true)?;
                    let block = Block::whole(&[nr, n, n]);
                    let first = self.commutator(nr, (IN, G), (OB, 0.0));
                    let moves = [
                        Op::Permute(1.0, (At::Slot(BT, 0), block), 0.0, (H, 0, block)),
                        Op::Permute(1.0, (At::Slot(IN, 0), block), 0.0, (BT, 0, block)),
                    ];
                    exec(gpu, &first, &mut slots, &inputs, SLOTS)?;
                    exec(gpu, &moves, &mut slots, &inputs, SLOTS)?;
                    exec(gpu, &ops[2..BLOCKS], &mut slots, &inputs, SLOTS)?;
                    let second = self.commutator(nr, (H, G), (OB, 1.0));
                    exec(gpu, &second, &mut slots, &inputs, SLOTS)?;
                    if p == 0 {
                        let mut host = staging.home()?;
                        host[..n * n].copy_from_slice(h_x);
                        let dst = &mut part_mut(slot(&mut slots, IN)?, 0, n * n);
                        staging = Ring::upload(gpu.stream(), ring, host, dst, true)?;
                        let nn = Block::whole(&[n, n]);
                        let dressed = [Op::Permute(1.0, (At::Slot(IN, 0), nn), 0.0, (BT, 0, nn))];
                        exec(gpu, &dressed, &mut slots, &inputs, SLOTS)?;
                        exec(gpu, &self.one_electron(OB)[2..], &mut slots, &inputs, SLOTS)?;
                    }
                    OB
                }
                Batch::Gamma => {
                    exec(gpu, &ops, &mut slots, &inputs, SLOTS)?;
                    G
                }
            };
            stage.end([gpu.stream()])?;
            let len = tasks[at].len();
            landing = download(
                gpu,
                ring,
                landing,
                slots[result].as_ref(),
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
}
