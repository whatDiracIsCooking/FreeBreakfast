//! Runs the reverse pass over built arrays: the walk with its hand-off,
//! then each seed's builders backwards onto h̄, Λ and ȳ.

use std::cell::Cell;
use std::ops::DerefMut;

use fb_ci::rdm::{Parity, rdm3_adjoint, rdm3_adjoint_scratch_len, trans_rdm3_adjoint};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_core_gpu::scope;
use fb_mcscf::cut;
use fb_recipes::einsum::{Block, permute};

use super::super::sc_adjoint::{EnergyBars, transition_len};
use super::adjoint::{
    BPieces, Field, Functional, LambdaAt, WalkOnto, builders_backward, frame_bars, frame_streamed,
    lent, other_target, read, source, tile_of, whole,
};
use super::body::{Out, SeedsBack};
use super::dm3_traces::traces_adjoint;
use super::entries::SeedHandoff;
use super::forward::QdBuilt;
use super::reversal::reverse_dm3_onto;
use super::sizes::{OWN_RUNS, handoff_tile};
use crate::integrals::{MoBlocks, Streamed};

/// `onto += from`, both `from.len()` long.
pub(super) fn add(
    gpu: &GpuResources,
    from: &impl DeviceSlice<f64>,
    onto: &mut impl DeviceSliceMut<f64>,
) -> Status {
    fb_recipes::axpy(gpu, 1.0, from, &mut part_mut(onto, 0, from.len()))
}

/// What the reverse pass reads throughout.
pub(super) struct Reverse<'r, 'a, 'd, V> {
    pub(super) gpu: &'r GpuResources,
    pub(super) f: &'r Functional,
    pub(super) weights: &'r [f64],
    pub(super) strings: (&'r DeviceStringSet<'d>, &'r DeviceStringSet<'d>),
    pub(super) n_det: usize,
    /// The roots' swap parity, as `rdm3` was given it.
    pub(super) parity: Parity,
    pub(super) qd: &'r QdBuilt<'a>,
    /// The roots' vectors, root r at `[r n_det, (r + 1) n_det)`.
    pub(super) vectors: &'r V,
    /// The hand-off's front of the scratch through the walk.
    pub(super) handoff: usize,
}

/// A streamed reverse's stage: four device slots, the two pinned ends, and
/// B's pinned host end, B over every orbital from its head, which the
/// walk's fetches hand to their copies by value, with its resident pieces.
pub(super) type Stage<'s, 'p, H> = (
    &'s mut PartMut<'p, f64>,
    [&'s mut Option<H>; 2],
    BPieces<'s, 's, H>,
);

/// A transition pair a walk handed over, of seed `seed`.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Held {
    seed: usize,
    bra: usize,
    ket: usize,
}

/// A streamed seed's Λ target before its bar sub-slots are carved: its
/// B_aa, B_ca and B_va bars and its Λ.
struct StreamedSeed<'s, 'p, 'o> {
    resident: [&'s mut PartMut<'p, f64>; 3],
    lambda: &'s mut LambdaAt<'o>,
}

/// Every seed's side of the walk: its bar sets, its ȳ and its Λ target,
/// streamed, whole on gpu0 (with the frozen count) or by the block bars.
struct Seeds<'s, 'p, 'o> {
    sets: Vec<Vec<EnergyBars<'s>>>,
    ys: Vec<&'s mut PartMut<'o, f64>>,
    streamed_at: Vec<StreamedSeed<'s, 'p, 'o>>,
    blocks_of: Vec<MoBlocks<PartMut<'s, f64>>>,
    wholes: Vec<(PartMut<'s, f64>, usize)>,
}

/// One seed's bars after the walk: its shared arrays', its roots' own and
/// the orbital energies'.
struct SeedBars<'s, 'p> {
    shared: &'s mut [PartMut<'p, f64>; 27],
    own: &'s mut [PartMut<'p, f64>],
    e_core: Vec<f64>,
    e_virt: Vec<f64>,
}

/// One seed's bar sets, one a root: the first takes the shared fields'
/// bars `first` and the orbital energies', each later one its own five
/// and none.
fn seed_sets<'s>(
    first: [PartMut<'s, f64>; 5],
    own: &'s mut [PartMut<'_, f64>],
    e_core: &'s mut [f64],
    e_virt: &'s mut [f64],
) -> Result<Vec<EnergyBars<'s>>> {
    let mut first = Some(first);
    let mut energies = Some((e_core, e_virt));
    own.chunks_mut(OWN_RUNS)
        .map(|chunk| {
            let [dm1, dm2, dm3, f3ca, f3ac, x1, x2, x3, x4, x5] =
                <&mut [PartMut<'_, f64>; OWN_RUNS]>::try_from(chunk).map_err(|_| {
                    Error::config("nevpt2 QD adjoint: a root's bars are not laid out")
                })?;
            let [h1e, h2e, h1e_v_sr, h1e_v_si, h1e_v_sir] = first
                .take()
                .unwrap_or_else(|| [x1, x2, x3, x4, x5].map(|b| whole(b)));
            let (e_core, e_virt): (&mut [f64], &mut [f64]) =
                energies.take().unwrap_or((&mut [], &mut []));
            Ok(EnergyBars {
                h1e,
                h2e,
                h1e_v_sr,
                h1e_v_si,
                h1e_v_sir,
                dm1: whole(dm1),
                dm2: whole(dm2),
                dm3: whole(dm3),
                f3ca: whole(f3ca),
                f3ac: whole(f3ac),
                e_core,
                e_virt,
            })
        })
        .collect()
}

/// The hand-off through a walk: each transition pair's bars folded onto
/// its seed's ȳ_bra and ȳ_ket as it comes, or, streamed, held in `pass`
/// as handed over and folded after the walk.
struct Handed<'h, 'r, 'a, 'd, 'o, V> {
    at: &'h Reverse<'r, 'a, 'd, V>,
    streamed: bool,
    /// The hand-off's front of the scratch.
    pass: PartMut<'h, f64>,
    /// Each seed's ȳ.
    ys: Vec<&'h mut PartMut<'o, f64>>,
    /// `trans_rdm3_adjoint`'s tile.
    tile_len: usize,
    /// Streamed, each seed's pairs as handed over, in order.
    held: Vec<Held>,
}

impl<V: DeviceSlice<f64>> Handed<'_, '_, '_, '_, '_, V> {
    /// The walk's hand-off of `(bra, ket)`'s dm1, dm2 and dm3 bars at
    /// seed `seed`: streamed, copied into the pair's slot of `pass`; else
    /// dm2's and dm3's copied, traced and folded onto the seed's ȳ.
    fn hand_over(
        &mut self,
        seed: usize,
        bra: usize,
        ket: usize,
        got: [Part<'_, f64>; 3],
    ) -> Status {
        let Handed {
            at,
            streamed,
            pass,
            ys,
            tile_len,
            held,
        } = self;
        let gpu = at.gpu;
        let a = at.qd.built.shape.a;
        let (n2, n4, n6) = (a * a, a.pow(4), a.pow(6));
        let pair = Held { seed, bra, ket };
        let handoff = scope!("hand-off");
        let [dm1_b, dm2_b, dm3_b] = got;
        if *streamed {
            let plen = transition_len(a);
            let k = held.len();
            if (k + 1) * plen > pass.len() {
                return Err(Error::config(format!(
                    "nevpt2 QD adjoint: the walk hands over pair {k}, past the {} its roots' \
                     ordered pairs hold",
                    pass.len() / plen.max(1)
                )));
            }
            let mut slot = part_mut(pass, k * plen, plen);
            let (mut t1, mut rest) = split_at_mut(&mut slot, n2);
            let (mut t2, mut t3) = split_at_mut(&mut rest, n4);
            gpu.stream().copy_device(&mut t1, &dm1_b)?;
            gpu.stream().copy_device(&mut t2, &dm2_b)?;
            gpu.stream().copy_device(&mut t3, &dm3_b)?;
            held.push(pair);
            return handoff.end([gpu.stream()]);
        }
        let (mut t2, mut rest) = split_at_mut(pass, n4);
        let (mut t3, mut room) = split_at_mut(&mut rest, n6);
        gpu.stream().copy_device(&mut t2, &dm2_b)?;
        gpu.stream().copy_device(&mut t3, &dm3_b)?;
        at.traced(*tile_len, pair, dm1_b, &mut t2, &mut t3, &mut room)?;
        at.folded(*tile_len, ys, pair, &t3, &mut room)?;
        handoff.end([gpu.stream()])
    }

    /// Streamed, the held pairs folded in the walk's room `work`, in
    /// order: each pair's traces, then (J, I)'s dm3 bar reversed onto
    /// (I, J)'s where the room holds the reversal's a⁶, so the two take
    /// one `trans_rdm3_adjoint` ([`super::reversal::reversed`]).
    fn fold_held(&mut self, work: &mut PartMut<'_, f64>) -> Status {
        let Handed {
            at,
            pass,
            ys,
            tile_len,
            held,
            ..
        } = self;
        let (at, tile_len) = (*at, *tile_len);
        let gpu = at.gpu;
        let a = at.qd.built.shape.a;
        let (n2, n4, n6) = (a * a, a.pow(4), a.pow(6));
        let plen = transition_len(a);
        let fold = scope!("hand-off");
        let merge = work.len() >= n6;
        for (i, &pair) in held.iter().enumerate() {
            let other = Held {
                seed: pair.seed,
                bra: pair.ket,
                ket: pair.bra,
            };
            let partner = held.iter().position(|&p| p == other).filter(|_| merge);
            if pair.bra > pair.ket && partner.is_some() {
                continue;
            }
            let Some(j) = partner else {
                let mut slot = part_mut(pass, i * plen, plen);
                let (t1, mut rest) = split_at_mut(&mut slot, n2);
                let (mut t2, mut t3) = split_at_mut(&mut rest, n4);
                at.traced(tile_len, pair, part(&t1, 0, n2), &mut t2, &mut t3, work)?;
                at.folded(tile_len, ys, pair, &t3, work)?;
                continue;
            };
            // The two slots apart, (I, J)'s and (J, I)'s.
            let (lo, hi) = (i.min(j), i.max(j));
            let (mut front, mut back) = split_at_mut(pass, hi * plen);
            let mut lo_slot = part_mut(&mut front, lo * plen, plen);
            let mut hi_slot = part_mut(&mut back, 0, plen);
            let (mine, theirs) = match i == lo {
                true => (&mut lo_slot, &mut hi_slot),
                false => (&mut hi_slot, &mut lo_slot),
            };
            let (m1, mut m_rest) = split_at_mut(mine, n2);
            let (mut m2, mut m3) = split_at_mut(&mut m_rest, n4);
            at.traced(tile_len, pair, part(&m1, 0, n2), &mut m2, &mut m3, work)?;
            let (o1, mut o_rest) = split_at_mut(theirs, n2);
            let (mut o2, mut o3) = split_at_mut(&mut o_rest, n4);
            at.traced(tile_len, other, part(&o1, 0, n2), &mut o2, &mut o3, work)?;
            let mut tmp = part_mut(work, 0, n6);
            reverse_dm3_onto(gpu, a, &mut o3, &mut tmp, &mut m3)?;
            at.folded(tile_len, ys, pair, &m3, work)?;
        }
        fold.end([gpu.stream()])
    }
}

impl<V: DeviceSlice<f64>> Reverse<'_, '_, '_, V> {
    /// The walk over every seed, then each seed's builders backwards, over
    /// `runs`: each seed's shared arrays' bars, then each root's
    /// [`OWN_RUNS`], a seed after another; `outs` each seed's h̄, Λ and ȳ.
    /// Streamed, seed i's B_cv and B_vc bars take sub-slot i of each of the
    /// stage's two bar slots, a k-th of it. It returns the walk's result
    /// and each seed's γ̄_SA and ⟨γ̄_SA, γ_r⟩ a root.
    pub(super) fn reverse<H, T>(
        &self,
        walk: impl FnOnce(
            &QdBuilt<'_>,
            Option<&Streamed<'_, H>>,
            &mut [&mut [EnergyBars<'_>]],
            Vec<WalkOnto<'_, '_, H>>,
            &mut SeedHandoff<'_>,
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        runs: &mut [PartMut<'_, f64>],
        outs: &mut [Out<'_>],
        host: &mut Option<H>,
        mut stage: Option<Stage<'_, '_, H>>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<SeedsBack<T>>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let Reverse {
            gpu, f, n_det, qd, ..
        } = *self;
        let s = qd.built.shape;
        let streamed = stage.is_some();
        let k = outs.len();
        let per = runs.len() / k.max(1);
        if k == 0 || per * k != runs.len() {
            return Err(Error::config(format!(
                "nevpt2 QD adjoint: {k} seeds over {} runs of bars",
                runs.len()
            )));
        }

        // The walk backwards onto each seed's bars, each transition pair
        // handed over onto that seed's ȳ_bra and ȳ_ket.
        #[expect(
            clippy::disallowed_macros,
            reason = "the orbital energies' bars, a double an orbital"
        )]
        let mut energies: Vec<(Vec<f64>, Vec<f64>)> =
            (0..k).map(|_| (vec![0.0; s.c], vec![0.0; s.v])).collect();
        let walked = {
            let Seeds {
                mut sets,
                ys,
                streamed_at,
                mut blocks_of,
                mut wholes,
            } = self.seeds(streamed, per, runs, outs, &mut energies)?;
            let (pass, mut work) = split_at_mut(scratch, self.handoff);
            let mut handed = Handed {
                at: self,
                streamed,
                pass,
                ys,
                tile_len: handoff_tile(f, n_det)?,
                held: Vec::new(),
            };
            let mut transition =
                |seed: usize, bra: usize, ket: usize, got: [Part<'_, f64>; 3]| -> Status {
                    handed.hand_over(seed, bra, ket, got)
                };
            let walk_scope = scope!("qd walk backwards");
            let mut sets: Vec<&mut [EnergyBars<'_>]> =
                sets.iter_mut().map(Vec::as_mut_slice).collect();
            let run = |source: Option<&Streamed<'_, H>>, ontos: Vec<WalkOnto<'_, '_, H>>| {
                walk(
                    qd,
                    source,
                    &mut sets,
                    ontos,
                    &mut transition,
                    host,
                    &mut work,
                )
            };
            let got = if let Some(stage) = &mut stage {
                self.walk_streamed(run, stage, streamed_at)?
            } else {
                let mut ontos: Vec<WalkOnto<'_, '_, H>> = Vec::new();
                ontos.extend(
                    wholes
                        .iter_mut()
                        .map(|(l, frozen)| WalkOnto::Whole(l, *frozen)),
                );
                ontos.extend(blocks_of.iter_mut().map(WalkOnto::Bars));
                if ontos.len() != k {
                    return Err(other_target());
                }
                run(None, ontos)?
            };
            walk_scope.end([gpu.stream()])?;
            handed.fold_held(&mut work)?;
            got
        };

        // Each seed's builders backwards, in turn (B2 shares
        // `rdm3_adjoint`'s gathers), B home again from the walk's fetches.
        let b_len = f.counts.aux * f.n_mo() * f.n_mo();
        let b_host = match &stage {
            Some((_, _, b)) => Some(lent(b.end, b_len)?),
            None => None,
        };
        let mut got = Vec::new();
        for ((chunk, out), (e_core, e_virt)) in
            runs.chunks_mut(per).zip(outs.iter_mut()).zip(energies)
        {
            let (shared, own) = chunk.split_at_mut(Field::ALL.len());
            let shared: &mut [PartMut<'_, f64>; 27] = shared.try_into().map_err(|_| {
                Error::config("nevpt2 QD adjoint: the shared bars are not laid out")
            })?;
            let bars = SeedBars {
                shared,
                own,
                e_core,
                e_virt,
            };
            got.push(self.back(bars, out, b_host, host, scratch)?);
        }
        Ok((walked, got))
    }

    /// Every seed's side of the walk over `runs`, `per` a seed, and
    /// `outs`: its bar sets over its shared and own bars and `energies`,
    /// its ȳ, and its Λ target by its kind.
    fn seeds<'s, 'p, 'o>(
        &self,
        streamed: bool,
        per: usize,
        runs: &'s mut [PartMut<'p, f64>],
        outs: &'s mut [Out<'o>],
        energies: &'s mut [(Vec<f64>, Vec<f64>)],
    ) -> Result<Seeds<'s, 'p, 'o>> {
        let s = self.qd.built.shape;
        let mut sets: Vec<Vec<EnergyBars<'_>>> = Vec::new();
        let mut ys: Vec<&mut PartMut<'_, f64>> = Vec::new();
        // Streamed, each seed's B_aa, B_ca and B_va bars and Λ.
        let mut streamed_at = Vec::new();
        let mut blocks_of: Vec<MoBlocks<PartMut<'_, f64>>> = Vec::new();
        let mut wholes: Vec<(PartMut<'_, f64>, usize)> = Vec::new();
        for ((chunk, out), (e_core, e_virt)) in runs
            .chunks_mut(per)
            .zip(outs.iter_mut())
            .zip(energies.iter_mut())
        {
            let (shared, own) = chunk.split_at_mut(Field::ALL.len());
            let shared: &mut [PartMut<'_, f64>; 27] = shared.try_into().map_err(|_| {
                Error::config("nevpt2 QD adjoint: the shared bars are not laid out")
            })?;
            let [
                aa_b,
                ca_b,
                va_b,
                cv_b,
                vc_b,
                ..,
                h2e_b,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                h1e_b,
                sr_b,
                _,
                _,
                _,
                _,
                si_b,
                sir_b,
            ] = shared;
            let first = [h1e_b, h2e_b, sr_b, si_b, sir_b].map(|b| whole(b));
            sets.push(seed_sets(first, own, e_core, e_virt)?);
            let (_, lambda, y) = out;
            ys.push(y);
            match lambda {
                _ if streamed => streamed_at.push(StreamedSeed {
                    resident: [aa_b, ca_b, va_b],
                    lambda,
                }),
                LambdaAt::Device(lambda) => {
                    let len = lambda.len();
                    wholes.push((part_mut(lambda, 0, len), self.f.frozen));
                }
                LambdaAt::Rows(_) => {
                    blocks_of.push(frame_bars(&s, [aa_b, ca_b, va_b, cv_b, vc_b]));
                }
            }
        }
        Ok(Seeds {
            sets,
            ys,
            streamed_at,
            blocks_of,
            wholes,
        })
    }

    /// The streamed walk: each of the stage's two bar slots carved into a
    /// sub-slot a seed, seed i's the i-th of each, the source's runs
    /// capped at one, `run` over the source and the seeds' targets, then
    /// each target's bars flushed.
    fn walk_streamed<H, T>(
        &self,
        run: impl FnOnce(Option<&Streamed<'_, H>>, Vec<WalkOnto<'_, '_, H>>) -> Result<T>,
        stage: &mut Stage<'_, '_, H>,
        seeds: Vec<StreamedSeed<'_, '_, '_>>,
    ) -> Result<T>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let Reverse { gpu, qd, .. } = *self;
        let s = qd.built.shape;
        let k = seeds.len();
        let (slots, [end, bars_end], b) = stage;
        let slot = slots.len() / 4;
        let sub = slot / k;
        let (mut from, onto) = split_at_mut(*slots, 2 * slot);
        let source = source(&s, &qd.built, b.reborrow(), &mut from, end).runs_within(sub);
        let bars_end = Cell::from_mut(&mut **bars_end);
        let lens: Vec<usize> = std::iter::repeat_n(sub, k)
            .chain(std::iter::once(slot - k * sub))
            .chain(std::iter::repeat_n(sub, k))
            .collect();
        cut(
            onto,
            &lens,
            Vec::new(),
            |subs: &mut [PartMut<'_, f64>]| {
                let (cvs, vcs) = subs.split_at_mut(k);
                let mut targets = Vec::new();
                for (seed, (cv, vc)) in seeds
                    .into_iter()
                    .zip(cvs.iter_mut().zip(vcs[1..].iter_mut()))
                {
                    let LambdaAt::Rows(lambda) = seed.lambda else {
                        return Err(other_target());
                    };
                    targets.push(frame_streamed(
                        &s,
                        seed.resident,
                        [whole(cv), whole(vc)],
                        lambda.reborrow(),
                        bars_end,
                    ));
                }
                let got = run(
                    Some(&source),
                    targets.iter_mut().map(WalkOnto::Streamed).collect(),
                )?;
                let _flush = scope!("bars flush");
                for target in &mut targets {
                    target.flush(gpu)?;
                }
                Ok(got)
            },
        )
    }

    /// `pair`'s dm1 and dm2 bars into its dm3's (`t2`, `t3`, copies), over
    /// `room`'s tile of `tile_len` past its two vectors.
    fn traced(
        &self,
        tile_len: usize,
        pair: Held,
        dm1_b: Part<'_, f64>,
        t2: &mut PartMut<'_, f64>,
        t3: &mut PartMut<'_, f64>,
        room: &mut PartMut<'_, f64>,
    ) -> Status {
        let Reverse {
            gpu, f, n_det, qd, ..
        } = *self;
        let a = qd.built.shape.a;
        let per_electron = 1.0 / f.electrons as f64;
        let delta = qd.built.get(Field::DeltaA);
        let [_, dm2, dm3] = qd.pair(pair.bra, pair.ket);
        let mut tile = part_mut(room, 2 * n_det, tile_len);
        traces_adjoint(
            gpu,
            (a, per_electron),
            delta,
            (dm2, dm3),
            dm1_b,
            t2,
            t3,
            &mut tile,
        )
    }

    /// `pair`'s dm3 bar `t3` by `trans_rdm3_adjoint` onto its seed's
    /// ȳ_bra and ȳ_ket in `ys`, over `room`'s two vectors and one tile.
    fn folded(
        &self,
        tile_len: usize,
        ys: &mut [&mut PartMut<'_, f64>],
        pair: Held,
        t3: &PartMut<'_, f64>,
        room: &mut PartMut<'_, f64>,
    ) -> Status {
        let Reverse {
            gpu,
            strings,
            n_det,
            parity,
            vectors,
            ..
        } = *self;
        let vector = |r: usize| part(vectors, r * n_det, n_det);
        let Held { seed, bra, ket } = pair;
        let (mut bra_bar, mut rest) = split_at_mut(room, n_det);
        let (mut ket_bar, mut rest) = split_at_mut(&mut rest, n_det);
        let mut tile = part_mut(&mut rest, 0, tile_len);
        trans_rdm3_adjoint(
            gpu,
            strings,
            (&vector(bra), &vector(ket)),
            (parity, parity),
            t3,
            (&mut bra_bar, &mut ket_bar),
            &mut tile,
        )?;
        let y = &mut *ys[seed];
        add(gpu, &bra_bar, &mut part_mut(y, bra * n_det, n_det))?;
        add(gpu, &ket_bar, &mut part_mut(y, ket * n_det, n_det))
    }

    /// One seed's builders backwards after the walk, over its `bars`, onto
    /// its h̄, Λ and ȳ `out`: γ̄_SA and ⟨γ̄_SA, γ_r⟩ a root.
    fn back<H, S>(
        &self,
        bars: SeedBars<'_, '_>,
        out: &mut Out<'_>,
        b_host: Option<&[f64]>,
        host: &mut Option<H>,
        scratch: &mut S,
    ) -> Result<(Vec<f64>, Vec<f64>)>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        S: DeviceSliceMut<f64>,
    {
        let Reverse {
            gpu,
            f,
            weights,
            strings,
            n_det,
            parity,
            qd,
            vectors,
            ..
        } = *self;
        let SeedBars {
            shared,
            own,
            e_core,
            e_virt,
        } = bars;
        let (h_bar, lambda, y) = out;
        let a = qd.built.shape.a;
        let (n2, n4, n6) = (a * a, a.pow(4), a.pow(6));
        let per_electron = 1.0 / f.electrons as f64;
        let vector = |r: usize| part(vectors, r * n_det, n_det);
        let delta = qd.built.get(Field::DeltaA);
        let _builders = scope!("builders backwards");
        // The traces are each root's own: γ̄_SA collects in the shared dm1
        // bar, and the roots' own take it.
        let rdms = |shared: &mut [PartMut<'_, f64>; 27],
                    host: &mut Option<H>,
                    scratch: &mut S|
         -> Result<(Vec<f64>, Vec<f64>)> {
            // γ̄_SA down, and ⟨γ̄_SA, γ_r⟩ a root.
            let gamma_bar = {
                let run = &shared[Field::Dm1 as usize];
                read(gpu, host, &part(run, 0, n2))?
            };
            let weight_bars = (0..weights.len())
                .map(|r| {
                    let gamma = read(gpu, host, &qd.own(r, 0))?;
                    Ok(gamma.iter().zip(&gamma_bar).map(|(g, b)| g * b).sum())
                })
                .collect::<Result<Vec<f64>>>()?;

            // Each root's own: w_r γ̄_SA onto its dm1 bar, the traces
            // backwards, and its RDMs' bars onto ȳ_r and (tu|vw)'s bar.
            let square = Block::whole(&[a, a]);
            let own_scope = scope!("own rdms backwards");
            for (r, chunk) in own.chunks_mut(OWN_RUNS).enumerate() {
                let [dm1_b, dm2_b, dm3_b, f3ca_b, f3ac_b, ..] =
                    <&mut [PartMut<'_, f64>; OWN_RUNS]>::try_from(chunk).map_err(|_| {
                        Error::config("nevpt2 QD adjoint: a root's bars are not laid out")
                    })?;
                {
                    let gamma = &shared[Field::Dm1 as usize];
                    let gamma = part(gamma, 0, n2);
                    permute(gpu, weights[r], (&gamma, &square), 1.0, (dm1_b, &square))?;
                }
                traces_adjoint(
                    gpu,
                    (a, per_electron),
                    delta,
                    (qd.own(r, 1), qd.own(r, 2)),
                    part(dm1_b, 0, n2),
                    dm2_b,
                    dm3_b,
                    scratch,
                )?;
                let (mut y_r, mut rest) = split_at_mut(scratch, n_det);
                let (mut eri_r, mut tile) = split_at_mut(&mut rest, n4);
                rdm3_adjoint(
                    gpu,
                    strings,
                    (&vector(r), parity),
                    &qd.built.get(Field::Eri),
                    &part(dm3_b, 0, n6),
                    // The root's own dm3, the forward's: read, not summed again.
                    Some((part(f3ca_b, 0, n6), part(f3ac_b, 0, n6), Some(qd.own(r, 2)))),
                    &mut y_r,
                    &mut eri_r,
                    &mut tile_of(f.tile_bytes, &mut tile, n_det, |w| {
                        rdm3_adjoint_scratch_len(a, n_det, w, parity, true)
                    }),
                )?;
                add(gpu, &y_r, &mut part_mut(y, r * n_det, n_det))?;
                add(gpu, &eri_r, &mut shared[Field::Eri as usize])?;
            }
            own_scope.end([gpu.stream()])?;
            Ok((gamma_bar, weight_bars))
        };
        builders_backward(
            gpu,
            f,
            (&qd.built, b_host),
            shared,
            (e_core, e_virt),
            (&[Field::Dm1, Field::Dm2], rdms),
            (h_bar, lambda.reborrow()),
            host,
            scratch,
        )
    }
}
