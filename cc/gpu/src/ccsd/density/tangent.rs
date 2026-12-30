//! The densities' tangent in t at fixed B and λ: each family list's
//! forward-mode derivative, every op with its twin over the slots' twins,
//! and the run that enqueues it a batch at a time
//! (`fb_cc::ccsd::hessian::density`'s body), of Γ3 or of g1
//! ([`DensityPhase::run_lambda_t_share`]'s body).

use std::ops::{Deref, DerefMut};

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::widest_in;
use fb_core_gpu::device::{
    DeviceSliceMut, HostSlice, HostSliceMut, Part, Ring, part_mut, split_at_mut,
};
use fb_core_gpu::scope;
use fb_recipes::identity;

use super::DensityPhase;
use super::batches::Task;
use super::lists::{BLOCKS, BT, Commutator, G, H, IN, SLOTS, XM, Z};
use super::ops::{At, Op, Run, download, exec, scratch_len, slot};
use crate::ccsd::{Pinned, Share};

/// Slot `s`'s twin, its tangent, is slot `s + TWIN`; the contractions'
/// scratch is slot `2 TWIN`.
const TWIN: usize = SLOTS;

/// The contractions' scratch slot, behind the slots and their twins.
const CS: usize = 2 * SLOTS;

/// `t1^x` and `t2^x`, the inputs after `t1`, `t2`, `λ1` and `λ2`.
const T1X: At = At::In(4);
const T2X: At = At::In(5);

/// What a share of the tangent reads: the MO store's three blocks, the
/// ladder's part `lad` and its first-order part `lad_x` on the host, the
/// dressed core Hamiltonian `h` where the share is g1's tangent's, and
/// `t1`, `t2`, `λ1`, `λ2`, `t1^x` and `t2^x` on the device.
pub(crate) struct TangentSources<'a> {
    pub(crate) store: [&'a [f64]; 3],
    pub(crate) lad: &'a [f64],
    pub(crate) lad_x: &'a [f64],
    pub(crate) h: Option<&'a [f64]>,
    pub(crate) inputs: [Part<'a, f64>; 6],
}

/// Which slots' twins may hold a nonzero tangent; a slot not marked has a
/// twin of zeros.
type Live = [bool; SLOTS];

/// `at`'s tangent, `None` when it is zero: `t1^x` and `t2^x` for t1 and
/// t2, nothing for λ and for B's rows at `IN`'s head, the ladder's
/// first-order rows at the head of `IN`'s twin for the ladder's rows
/// behind them, and a live slot's twin.
fn dot(at: At, live: &Live) -> Option<At> {
    match at {
        At::In(0) => Some(T1X),
        At::In(1) => Some(T2X),
        At::In(_) | At::Slot(IN, 0) => None,
        At::Slot(IN, _) => Some(At::Slot(IN + TWIN, 0)),
        At::Slot(s, off) => live[s].then_some(At::Slot(s + TWIN, off)),
    }
}

/// `ops` with each op's derivative behind it, `live` carried through: a
/// permute's of its operand's tangent, a contraction's the product rule,
/// the first term at the op's β and the second added, a zero's its twin's.
///
/// # Errors
/// [`ErrorKind::InvalidConfig`](fb_core::error_handling::ErrorKind) when an
/// op overwrites a live slot from operands with no tangent, whose twin's
/// block this form cannot zero.
#[expect(
    clippy::disallowed_methods,
    reason = "a list of at most three times a family's few dozen ops, small host scratch"
)]
fn tangent(ops: &[Op], live: &mut Live) -> Result<Vec<Op>> {
    let untouched = |beta: f64, s: usize, live: &Live| {
        if beta == 0.0 && live[s] {
            Err(Error::config(format!(
                "the density phase's tangent overwrites slot {s} with no tangent"
            )))
        } else {
            Ok(())
        }
    };
    let mut out = Vec::with_capacity(3 * ops.len());
    for &op in ops {
        out.push(op);
        match op {
            Op::Zero(s) => {
                out.push(Op::Zero(s + TWIN));
                live[s] = false;
            }
            Op::Permute(alpha, (at, from), beta, (s, off, to)) => match dot(at, live) {
                Some(d) => {
                    out.push(Op::Permute(alpha, (d, from), beta, (s + TWIN, off, to)));
                    live[s] = true;
                }
                None => untouched(beta, s, live)?,
            },
            Op::Contract(alpha, spec, (a, ba), (b, bb), beta, (s, off, to)) => {
                let terms = [
                    dot(a, live).map(|d| ((d, ba), (b, bb))),
                    dot(b, live).map(|d| ((a, ba), (d, bb))),
                ];
                let mut first = beta;
                let mut any = false;
                for (x, y) in terms.into_iter().flatten() {
                    out.push(Op::Contract(alpha, spec, x, y, first, (s + TWIN, off, to)));
                    (first, any) = (1.0, true);
                }
                if any {
                    live[s] = true;
                } else {
                    untouched(beta, s, live)?;
                }
            }
        }
    }
    Ok(out)
}

impl DensityPhase {
    /// `n_aux`, `n_frz`, `n_act` and `n_vir`.
    pub(crate) fn extents(&self) -> [usize; 4] {
        [self.n_aux, self.n_frz, self.n_act, self.n_vir]
    }

    /// The tangent's three lists at a batch of `nr` rows: the setup's and
    /// D's from no slot live, and the batch's from every slot that may be
    /// live when a batch begins, whatever ran before it, a fixed point.
    fn tangent_lists(&self, nr: usize) -> Result<[Vec<Op>; 3]> {
        let mut live = [false; SLOTS];
        let setup = tangent(&self.setup_ops(), &mut live)?;
        let mut start = live;
        let d = tangent(&self.d_ops(), &mut live)?;
        let union = |a: Live, b: Live| std::array::from_fn(|s| a[s] || b[s]);
        start = union(start, live);
        loop {
            let mut end = start;
            let batch = tangent(&self.batch_ops(nr), &mut end)?;
            let next = union(start, end);
            if next == start {
                return Ok([setup, d, batch]);
            }
            start = next;
        }
    }

    /// The doubles of each slot and its twin at a batch of `nb` rows, the
    /// slots first: `IN`'s twin holds the ladder's first-order rows alone.
    fn tangent_slots(&self, nb: usize) -> [usize; 2 * SLOTS] {
        let lens = self.batch_slots(nb);
        let mut both = [0; 2 * SLOTS];
        both[..SLOTS].copy_from_slice(&lens);
        both[SLOTS..].copy_from_slice(&lens);
        both[IN + TWIN] = nb * self.n_vir * self.n_vir;
        both
    }

    /// g1's tangent's three lists at a batch of `nr` rows, each from every
    /// slot that may be live where it begins: the setup's from none, the
    /// batch's blocks and commutator, and the one-electron term the first
    /// batch adds after them.
    fn lambda_lists(&self, nr: usize) -> Result<[Vec<Op>; 3]> {
        let mut live = [false; SLOTS];
        let setup = tangent(&self.setup_ops(), &mut live)?;
        let ops = self.batch_ops(nr);
        let at = Commutator {
            b: BT,
            g: G,
            to: Z,
            beta: 0.0,
        };
        let commutator = self.commutator(nr, at);
        let batch: Vec<Op> = ops[..BLOCKS].iter().chain(&commutator).copied().collect();
        let one = self.one_electron(Z);
        let union = |a: Live, b: Live| std::array::from_fn(|s| a[s] || b[s]);
        let mut start = live;
        loop {
            let mut end = start;
            let rows = tangent(&batch, &mut end)?;
            let mut after = end;
            let first = tangent(&one, &mut after)?;
            let next = union(start, after);
            if next == start {
                return Ok([setup, rows, first]);
            }
            start = next;
        }
    }

    /// The twins' scratch at a batch of `nb` rows over `lists`, in doubles;
    /// `usize::MAX` when a contraction's extents pass its gemm's.
    fn twins_len(&self, nb: usize, lists: Result<[Vec<Op>; 3]>) -> usize {
        let Ok(lists) = lists else {
            return usize::MAX;
        };
        let scratch = lists
            .iter()
            .try_fold(0, |most, ops| Some(most.max(scratch_len(ops)?)));
        match scratch {
            Some(scratch) => self.tangent_slots(nb).iter().sum::<usize>() + scratch,
            None => usize::MAX,
        }
    }

    /// The tangent's scratch at a batch of `nb` rows, in doubles; `usize::MAX`
    /// when a contraction's extents pass its gemm's.
    pub(crate) fn tangent_len(&self, nb: usize) -> usize {
        self.twins_len(nb, self.tangent_lists(nb))
    }

    /// g1's tangent's scratch at a batch of `nb` rows, as
    /// [`tangent_len`](DensityPhase::tangent_len).
    pub(super) fn lambda_tangent_len(&self, nb: usize) -> usize {
        self.twins_len(nb, self.lambda_lists(nb))
    }

    /// The phase over the dimensions at the widest batch the tangent's
    /// scratch fits `device_bytes` at, the plain phase's widths otherwise
    /// unused; `None` under a batch of one.
    pub(crate) fn tangent_cut(
        n_aux: usize,
        n_frz: usize,
        n_act: usize,
        n_vir: usize,
        device_bytes: usize,
    ) -> Option<Self> {
        let mut phase = Self {
            n_aux,
            n_frz,
            n_act,
            n_vir,
            width: 1,
            resident: false,
            batch: 1,
            homogeneous: false,
        };
        let words = device_bytes / size_of::<f64>();
        let fits = |nb: usize| phase.tangent_len(nb) <= words;
        phase.batch = widest_in(1, n_aux.max(1), fits)?;
        Some(phase)
    }

    /// One GPU's share of the tangent: as [`densities`](DensityPhase::densities)
    /// without `h`, over `from`'s `t1`, `t2`, `λ1`, `λ2`, `t1^x` and `t2^x`,
    /// each batch's ladder rows from `lad` and its first-order ones from
    /// `lad_x`, D's tangent into `d` and each batch's rows of Γ3's into
    /// its task. The twins are zeroed once, first.
    #[debug_requires(from.h.is_none(), "Γ3's tangent takes no h")]
    pub(crate) fn tangent_share<S, L>(
        &self,
        share: Share<'_>,
        pinned: Pinned<S, L>,
        from: TangentSources<'_>,
        scratch: &mut impl DeviceSliceMut<f64>,
        d: Option<&mut [f64]>,
        tasks: &mut [&mut [f64]],
    ) -> Result<(S, L)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
        L: HostSliceMut<f64> + Deref<Target = [f64]>,
    {
        self.twins(share, pinned, from, scratch, d, tasks)
    }

    /// [`tangent_share`](DensityPhase::tangent_share)'s body, and with
    /// `from.h` g1's tangent's: each batch's share of it into its task, as
    /// [`densities`](DensityPhase::densities)' with `h`, `d` none.
    pub(super) fn twins<S, L>(
        &self,
        share: Share<'_>,
        pinned: Pinned<S, L>,
        from: TangentSources<'_>,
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
        let lens = self.tangent_slots(self.batch);
        let len = match from.h {
            Some(_) => self.lambda_tangent_len(self.batch),
            None => self.tangent_len(self.batch),
        };
        let mut whole = part_mut(scratch, 0, len);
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
        // The slots, then their twins, in order; the contractions' scratch
        // last.
        cut!(
            s0 = 0, s1 = 1, s2 = 2, s3 = 3, s4 = 4, s5 = 5, s6 = 6, s7 = 7, s8 = 8, s9 = 9, s10 = 10, s11 = 11, s12 = 12, s13 = 13, s14 = 14, s15 = 15, s16 = 16, s17 = 17, s18 = 18, d0 = 19, d1 = 20, d2 = 21, d3 = 22, d4 = 23, d5 = 24, d6 = 25, d7 = 26, d8 = 27, d9 = 28, d10 = 29, d11 = 30, d12 = 31, d13 = 32, d14 = 33, d15 = 34, d16 = 35, d17 = 36, d18 = 37;
            cs
        );
        let mut slots = [
            s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15, s16, s17, s18,
            d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15, d16, d17, d18,
            cs,
        ]
        .map(Some);
        let [setup, d_ops, _] = match from.h {
            Some(_) => self.lambda_lists(self.batch)?,
            None => self.tangent_lists(self.batch)?,
        };
        let mut staging = Ring::Home(staging);
        let mut landing = Ring::<L, false>::Home(landing);
        let mut run = Run {
            gpu,
            ring,
            slots: &mut slots,
            inputs: &from.inputs,
        };
        let d_ops = (d.is_some() && from.h.is_none()).then_some(&d_ops[..]);
        self.twin_intermediates(&mut run, &setup, d_ops)?;
        if let Some(d) = d {
            let stage = scope!(trace, "download");
            let twin = run.slots[H + TWIN].as_ref();
            landing = download(gpu, ring, landing, twin, n * n, None)?;
            landing = Ring::Home(landing.land(d)?);
            drop(stage);
        }
        let mine = self.batches().enumerate().filter(|(p, _)| p % n_gpus == k);
        for (at, (p, (q0, nr))) in mine.enumerate() {
            let task = Task { p, q0, nr };
            staging = self.upload_twin_rows(&mut run, staging, &from, task)?;
            let result;
            (staging, result) = self.twin_batch(&mut run, staging, task, from.h)?;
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

    /// The twins zeroed, then the intermediates and their tangents from
    /// the unit matrix in `XM`, by `setup`, and D and its tangent after
    /// them by `d_ops` where given.
    fn twin_intermediates(
        &self,
        run: &mut Run<'_, '_, '_>,
        setup: &[Op],
        d_ops: Option<&[Op]>,
    ) -> Status {
        let (gpu, n) = (run.gpu, self.n_mo());
        let stage = scope!(trace, "intermediates");
        for s in TWIN..2 * TWIN {
            gpu.stream().zero(slot(run.slots, s)?)?;
        }
        identity(gpu, n, &mut part_mut(slot(run.slots, XM)?, 0, n * n))?;
        exec(gpu, setup, run.slots, run.inputs, CS)?;
        if let Some(d_ops) = d_ops {
            exec(gpu, d_ops, run.slots, run.inputs, CS)?;
        }
        stage.end([gpu.stream()])?;
        Ok(())
    }

    /// Uploads a batch's rows of the MO store, unpacked, and its rows of the
    /// ladder's part behind them, into `IN`, then its rows of the ladder's
    /// first-order part into `IN`'s twin.
    ///
    /// It waits for the staging's last copy before each fill of the host
    /// end and hands the ring back with the second upload pending.
    fn upload_twin_rows<'s, S>(
        &self,
        run: &mut Run<'_, 's, '_>,
        staging: Ring<'s, S>,
        from: &TangentSources<'_>,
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
        let rows = |host: &mut [f64], from: &[f64]| {
            for (r, row) in host.chunks_exact_mut(v * v).enumerate() {
                for (ac, x) in row.iter_mut().enumerate() {
                    *x = from[q0 + r + q * ac];
                }
            }
        };
        rows(&mut host[nr * n * n..][..nr * v * v], from.lad);
        let len = nr * (n * n + v * v);
        let dst = &mut part_mut(slot(run.slots, IN)?, 0, len);
        let staging = Ring::upload(gpu.stream(), ring, host, dst, true)?;
        let mut host = staging.home()?;
        rows(&mut host[..nr * v * v], from.lad_x);
        let dst = &mut part_mut(slot(run.slots, IN + TWIN)?, 0, nr * v * v);
        let staging = Ring::upload(gpu.stream(), ring, host, dst, true)?;
        stage.end([gpu.stream()])?;
        Ok(staging)
    }

    /// Enqueues a batch's tangent and names the slot it is left in: its
    /// rows of Γ3's in `G`'s twin, or with `h` its share of g1's in `Z`'s.
    ///
    /// With `h`, on the first batch, it waits for the staging's last copy,
    /// stages `h` and hands the ring back with that upload pending.
    fn twin_batch<'s, S>(
        &self,
        run: &mut Run<'_, 's, '_>,
        mut staging: Ring<'s, S>,
        task: Task,
        h: Option<&[f64]>,
    ) -> Result<(Ring<'s, S>, usize)>
    where
        S: HostSlice<f64> + DerefMut<Target = [f64]>,
    {
        let (gpu, ring, n) = (run.gpu, run.ring, self.n_mo());
        let Task { p, nr, .. } = task;
        let stage = scope!(trace, "tangent");
        let result = if let Some(h) = h {
            // The blocks' and the commutator's tangents into Z's twin;
            // on the first batch, h's term's after them from h in IN,
            // once the batch's ops have read its rows.
            let [_, ops, one] = self.lambda_lists(nr)?;
            exec(gpu, &ops, run.slots, run.inputs, CS)?;
            if p == 0 {
                let mut host = staging.home()?;
                host[..n * n].copy_from_slice(h);
                let dst = &mut part_mut(slot(run.slots, IN)?, 0, n * n);
                staging = Ring::upload(gpu.stream(), ring, host, dst, true)?;
                exec(gpu, &one, run.slots, run.inputs, CS)?;
            }
            Z + TWIN
        } else {
            let [_, _, ops] = self.tangent_lists(nr)?;
            exec(gpu, &ops, run.slots, run.inputs, CS)?;
            G + TWIN
        };
        stage.end([gpu.stream()])?;
        Ok((staging, result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every list's tangent forms, and a twin of every slot the batch
    /// writes from t is live after it: the transform refuses none of the
    /// phase's ops.
    #[test]
    fn every_list_has_a_tangent() {
        let phase = DensityPhase::new(14, 1, 3, 5, usize::MAX).unwrap();
        let [setup, d, batch] = phase.tangent_lists(phase.batch()).unwrap();
        assert!(setup.len() > phase.setup_ops().len());
        assert!(d.len() > phase.d_ops().len());
        assert!(batch.len() > phase.batch_ops(phase.batch()).len());
        let [_, rows, one] = phase.lambda_lists(phase.batch()).unwrap();
        assert!(rows.len() > BLOCKS + 2 && one.len() > 6);
    }
}
