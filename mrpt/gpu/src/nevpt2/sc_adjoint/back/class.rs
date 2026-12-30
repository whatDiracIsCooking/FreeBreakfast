//! Walks any class but Sijrs backwards from its seeds.
//!
//! The mathematics is the parent's "The walk backwards". The entry is
//! [`Back::class`], over what every stage reads ([`Walk`]), the class's
//! tenants of its scratch ([`Room`]) and, a step of its batch axis, what
//! the step's terms read ([`Step`]) and write ([`Sink`]).

use std::ops::{DerefMut, Range};

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_core_gpu::scope;
use fb_recipes::einsum::{Block, permute};

use super::super::bars::EnergyBars;
use super::super::einsum_bars::term_adjoint;
use super::super::finish::{Finish, Seed, Tables, takes_one_function};
use super::super::helpers::{dispatch, earlier, missing, offsets, whole_mut};
use super::super::sc::{
    ClassEnergy, EnergyInputs, NUMERICAL_ZERO, Src, Term, builds, extent, h_terms, h1e_v_dims,
    norm_builds, norm_terms, one_function, reads_state, slab_dims, slabs, table_count, whole_count,
    without_overlap,
};
use super::super::sweep::builds_adjoint;
use super::{Back, Seeded, Walked};
use crate::class::Class;
use crate::integrals::{BlockSource, Counts, LambdaTarget, slab, slab_adjoint};
use crate::intermediates::{Intermediate, make, quadratic};

/// What every stage of one class's walk reads.
struct Walk<'w, 'a, B> {
    gpu: &'w GpuResources,
    counts: &'w Counts,
    blocks: &'w B,
    inputs: EnergyInputs<'a>,
    class: Class,
    /// The intermediates the walk builds, their lengths and offsets.
    built: &'static [Intermediate],
    lens: Vec<usize>,
    offsets: Vec<usize>,
    made_len: usize,
    /// Srsi's whole tables' perturbers; no other class's.
    whole: usize,
    norm_terms: Vec<Term>,
    h_terms: &'static [Term],
    /// The active extent, six times: an RDM's or an intermediate's shape.
    all: [usize; 6],
    /// The intermediates, built.
    made: Part<'w, f64>,
}

/// The class's tenants of its scratch behind the intermediates, in the
/// carve's order.
struct Room<'s> {
    /// Each seed's intermediates' bars.
    made_bars: PartMut<'s, f64>,
    /// Srsi's whole tables, and each seed's whole multipliers.
    tables_whole: PartMut<'s, f64>,
    mult_whole: PartMut<'s, f64>,
    /// What a step carves, and the intermediates' scratch.
    region: PartMut<'s, f64>,
}

/// What a step adds onto, a seed each: its finish, its bars and its Λ.
struct PerSeed<'r, 's, 'o, 'e, L> {
    outs: &'r mut [Finish<'s, 'o>],
    bars: &'r mut [EnergyBars<'e>],
    lambdas: &'r mut [L],
}

/// One step of the walk's batch axis: what its terms read.
struct Step<'r, 'w, 'a, B> {
    walk: &'r Walk<'w, 'a, B>,
    b0: usize,
    b1: usize,
    /// Each slab's extents.
    dims: Vec<[usize; 4]>,
    /// The step's slabs, the second empty for a class of one.
    slabs: [Part<'r, f64>; 2],
    /// The batch's `h1e_v`, as the forward reads it, and its extents.
    h1e_v: Part<'r, f64>,
    h1e_dims: [usize; 2],
    /// Si's batch of columns of `h1e_v_si`, over the core.
    si_block: Option<Block>,
    /// The step's tables' perturbers.
    count: usize,
}

/// What a step's terms backwards write: the slabs' bars, Si's dense
/// `h1e_v` bar, every seed's intermediates' bars and the terms' scratch.
struct Sink<'r> {
    xb: PartMut<'r, f64>,
    yb: PartMut<'r, f64>,
    h1e_bar: PartMut<'r, f64>,
    made_bars: PartMut<'r, f64>,
    work: PartMut<'r, f64>,
}

impl<B: BlockSource> Walk<'_, '_, B> {
    /// The built intermediate `which`.
    fn get(&self, which: Intermediate) -> Part<'_, f64> {
        let at: usize = self
            .built
            .iter()
            .zip(&self.lens)
            .take_while(|(b, _)| **b != which)
            .map(|(_, len)| len)
            .sum();
        part(&self.made, at, which.len(self.counts.act))
    }

    /// Where `which` lies among the built intermediates.
    fn index(&self, which: Intermediate) -> Option<usize> {
        self.built.iter().position(|&b| b == which)
    }

    /// The batch's `h1e_v`, as the forward reads it: Si's columns laid
    /// dense in `h1e_copy`, the others' rows.
    #[track_caller]
    fn h1e_v<'c>(
        &'c self,
        b0: usize,
        nb: usize,
        si_block: Option<&Block>,
        h1e_copy: &'c mut PartMut<'_, f64>,
    ) -> Result<Part<'c, f64>> {
        let (gpu, class, inputs) = (self.gpu, self.class, &self.inputs);
        let (n, nc) = (self.counts.act, self.counts.core);
        let copy = h1e_copy.len();
        let laid = Block::whole(&[n, nb]);
        Ok(match si_block {
            Some(block) => {
                let from = (&inputs.h1e_v_si, block);
                permute(gpu, 1.0, from, 0.0, (&mut *h1e_copy, &laid))?;
                part(h1e_copy, 0, copy)
            }
            None if class == Class::Sr => part(&inputs.h1e_v_sr, b0 * n, nb * n),
            None if class == Class::Sir => part(&inputs.h1e_v_sir, b0 * nc, nb * nc),
            None => part(h1e_copy, 0, 0),
        })
    }

    /// One seed's η bar onto its blocks, then its intermediates backwards
    /// from `made_bar` and its finish's orbital-energy bars onto `bars`.
    #[track_caller]
    fn sweep(
        &self,
        eta: Option<(f64, f64)>,
        out: Finish<'_, '_>,
        mut made_bar: PartMut<'_, f64>,
        region: &mut PartMut<'_, f64>,
        bars: &mut EnergyBars<'_>,
    ) -> Result<Walked> {
        let (gpu, class, n) = (self.gpu, self.class, self.counts.act);
        let (lens, offsets) = (&self.lens, &self.offsets);
        if let (Some((metric, dyall)), Some((eta, yy))) = (one_function(class), eta) {
            let (m, d) = (self.index(metric), self.index(dyall));
            let (Some(m), Some(d)) = (m, d) else {
                return Err(missing(class, metric));
            };
            let (scale, b) = if let Seed::Fixed { eta: (a, b), .. } = out.seed {
                (a, b)
            } else {
                let scale = out.eta_bar / yy;
                (scale, -2.0 * eta * scale)
            };
            let whole4 = Block::whole(&[n; 4]);
            // Srs's Y is rm2 read `pqba`.
            let y_view = if class == Class::Srs {
                whole4.permuted(&[0, 1, 3, 2])
            } else {
                whole4
            };
            permute(
                gpu,
                scale,
                (&self.get(metric), &y_view),
                1.0,
                (&mut part_mut(&mut made_bar, offsets[d], lens[d]), &whole4),
            )?;
            permute(
                gpu,
                scale,
                (&self.get(dyall), &y_view),
                1.0,
                (&mut part_mut(&mut made_bar, offsets[m], lens[m]), &whole4),
            )?;
            permute(
                gpu,
                b,
                (&self.get(metric), &whole4),
                1.0,
                (&mut part_mut(&mut made_bar, offsets[m], lens[m]), &whole4),
            )?;
        }
        builds_adjoint(
            gpu,
            n,
            &self.inputs,
            self.built,
            self.made,
            lens,
            &mut made_bar,
            bars,
            region,
        )?;
        for (to, v) in bars.e_core.iter_mut().zip(&out.core_bar) {
            *to += v;
        }
        for (to, v) in bars.e_virt.iter_mut().zip(&out.virt_bar) {
            *to += v;
        }
        Ok(Walked {
            energy: ClassEnergy {
                norm: out.sums.0,
                energy: out.sums.1,
                amplitudes: Vec::new(),
            },
            eta: out.read_eta,
        })
    }
}

impl<B: BlockSource> Step<'_, '_, '_, B> {
    /// What a term's operand `src` is at this step, and its extents.
    fn resolve(&self, src: Src) -> (Part<'_, f64>, &[usize]) {
        let walk = self.walk;
        match src {
            Src::Slab(k) => (self.slabs[k], &self.dims[k][..]),
            Src::Made(i) => (walk.get(i), &walk.all[..i.rank()]),
            Src::Dm1 => (walk.inputs.dm1, &walk.all[..2]),
            Src::Dm2 => (walk.inputs.dm2, &walk.all[..4]),
            Src::Dm3 => (walk.inputs.dm3, &walk.all[..6]),
            Src::H1eV => (self.h1e_v, &self.h1e_dims[..]),
        }
    }

    /// The step's norm and H tables: Srsi's rows of its whole ones in
    /// `tables_whole`, any other class's in `tables_step`, zeroed first.
    #[track_caller]
    fn form_tables(
        &self,
        tables_whole: &mut PartMut<'_, f64>,
        tables_step: &mut PartMut<'_, f64>,
        work: &mut PartMut<'_, f64>,
    ) -> Status {
        let walk = self.walk;
        let (gpu, whole, count) = (walk.gpu, walk.whole, self.count);
        let row = self.b0 * walk.counts.virt * walk.counts.core;
        // The step's tables: Srsi's rows of its whole ones.
        let (norm_at, h_at, mut tab) = if whole > 0 {
            (row, whole + row, part_mut(tables_whole, 0, 2 * whole))
        } else {
            gpu.stream().zero(&mut *tables_step)?;
            (0, count, part_mut(tables_step, 0, 2 * count))
        };
        let _tables = scope!(trace, "tables");
        let (_, mut from) = split_at_mut(&mut tab, norm_at);
        let (mut t_norm, mut t_h) = split_at_mut(&mut from, h_at - norm_at);
        for (terms, table) in [
            (&walk.norm_terms[..], &mut t_norm),
            (walk.h_terms, &mut t_h),
        ] {
            for &(spec, alpha, srcs) in terms {
                let operands: Vec<(Part<'_, f64>, &[usize])> =
                    srcs.iter().map(|&s| self.resolve(s)).collect();
                quadratic(
                    gpu,
                    spec,
                    &operands,
                    walk.inputs.delta,
                    alpha,
                    table,
                    &mut *work,
                )?;
            }
        }
        Ok(())
    }

    /// Seed `s`'s multipliers on the norm table and on H's: the step's,
    /// or Srsi's rows of the seed's whole.
    fn rows<'m>(
        &self,
        s: usize,
        mult_whole: &'m PartMut<'_, f64>,
        mult_step: &'m PartMut<'_, f64>,
    ) -> (Part<'m, f64>, Part<'m, f64>) {
        let (whole, count) = (self.walk.whole, self.count);
        let (nc, nv) = (self.walk.counts.core, self.walk.counts.virt);
        let (row, nb) = (self.b0 * nv * nc, self.b1 - self.b0);
        if whole > 0 {
            let (rows, base) = (nb * nv * nc, 2 * s * whole);
            (
                part(mult_whole, base + row, rows),
                part(mult_whole, base + whole + row, rows),
            )
        } else {
            (part(mult_step, 0, count), part(mult_step, count, count))
        }
    }

    /// Every norm term's adjoint against `p` and every H term's against
    /// `q`, onto the step's bars zeroed first, seed `s`'s intermediates'
    /// bars and `bars`.
    #[track_caller]
    fn terms_backwards(
        &self,
        s: usize,
        p: Part<'_, f64>,
        q: Part<'_, f64>,
        sink: &mut Sink<'_>,
        bars: &mut EnergyBars<'_>,
    ) -> Status {
        let walk = self.walk;
        let (gpu, class) = (walk.gpu, walk.class);
        let (n, nc) = (walk.counts.act, walk.counts.core);
        let (b0, nb) = (self.b0, self.b1 - self.b0);
        gpu.stream().zero(&mut sink.xb)?;
        gpu.stream().zero(&mut sink.yb)?;
        gpu.stream().zero(&mut sink.h1e_bar)?;
        for (terms, bar) in [(&walk.norm_terms[..], p), (walk.h_terms, q)] {
            for &(spec, alpha, srcs) in terms {
                let operands: Vec<(Part<'_, f64>, &[usize])> =
                    srcs.iter().map(|&s| self.resolve(s)).collect();
                for (k, &src) in srcs.iter().enumerate() {
                    let mut to = match src {
                        Src::Slab(0) => whole_mut(&mut sink.xb),
                        Src::Slab(_) => whole_mut(&mut sink.yb),
                        Src::Made(i) => {
                            let j = walk.index(i).ok_or_else(|| missing(class, i))?;
                            let at = s * walk.made_len + walk.offsets[j];
                            part_mut(&mut sink.made_bars, at, walk.lens[j])
                        }
                        Src::Dm1 => whole_mut(&mut bars.dm1),
                        Src::Dm2 => whole_mut(&mut bars.dm2),
                        Src::Dm3 => whole_mut(&mut bars.dm3),
                        // Si's onto its dense copy's bar, laid
                        // back after the step's terms.
                        Src::H1eV => match class {
                            Class::Sr => part_mut(&mut bars.h1e_v_sr, b0 * n, nb * n),
                            Class::Sir => part_mut(&mut bars.h1e_v_sir, b0 * nc, nb * nc),
                            _ => whole_mut(&mut sink.h1e_bar),
                        },
                    };
                    term_adjoint(
                        gpu,
                        spec,
                        &operands,
                        k,
                        &mut to,
                        (bar, walk.inputs.delta),
                        alpha,
                        &mut sink.work,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Si's dense `h1e_v` bar laid back into `bars`' strided block, then
    /// each slab's bar onto `lambda`.
    #[track_caller]
    fn slab_bars<L: LambdaTarget>(
        &self,
        sink: &mut Sink<'_>,
        bars: &mut EnergyBars<'_>,
        lambda: &mut L,
    ) -> Status {
        let walk = self.walk;
        let (gpu, counts, class) = (walk.gpu, walk.counts, walk.class);
        let (b0, b1) = (self.b0, self.b1);
        if let Some(block) = &self.si_block {
            let laid = Block::whole(&[counts.act, b1 - b0]);
            let copy = sink.h1e_bar.len();
            let from = (&part(&sink.h1e_bar, 0, copy), &laid);
            permute(gpu, 1.0, from, 1.0, (&mut bars.h1e_v_si, block))?;
        }
        for (slab_at, &block) in slabs(class).iter().enumerate() {
            let bar = if slab_at == 0 {
                part(&sink.xb, 0, sink.xb.len())
            } else {
                part(&sink.yb, 0, sink.yb.len())
            };
            slab_adjoint(
                gpu,
                counts,
                walk.blocks,
                block,
                b0..b1,
                &bar,
                &mut *lambda,
                &mut sink.work,
            )?;
        }
        Ok(())
    }
}

/// Each seed's finish: the first's writes the walk's amplitudes, every
/// seed's the same, and what a fixed seed read.
fn finishes<'s, 'o>(
    counts: &Counts,
    seeds: &[Seed<'s>],
    amplitudes: &'o mut [f64],
    read: [&'o mut [f64]; 3],
    eta: Option<(f64, f64)>,
) -> Vec<Finish<'s, 'o>> {
    let mut first_rows = Some((amplitudes, read));
    seeds
        .iter()
        .map(|&seed| {
            let (amplitudes, read) = first_rows.take().unwrap_or_default();
            let mut out = Finish::new(counts, seed, amplitudes, read);
            out.eta = eta.map(|(e, _)| e);
            out.read_eta = eta.map(|(e, s)| (e * s, s));
            out
        })
        .collect()
}

impl<B: BlockSource, H: HostSliceMut<f64> + DerefMut<Target = [f64]>> Back<'_, '_, B, H> {
    /// Any class but Sijrs backwards from `seeded`'s seeds, all of one
    /// kind: its intermediates, the walk and each seed's finish backwards,
    /// then each seed's intermediates backwards.
    ///
    /// A transition entry's builds its norm intermediates alone, less
    /// their rows that read δ alone, and walks its norm terms that read
    /// the state (`super::super::sc`'s "A transition entry"). The intermediates,
    /// the slabs and the tables are formed once; each seed's multipliers,
    /// terms backwards and slab bars onto its Λ are taken in turn over the
    /// one walk's room, its intermediates' bars and Srsi's whole
    /// multipliers its own.
    #[track_caller]
    pub(in crate::nevpt2::sc_adjoint) fn class<L: LambdaTarget>(
        &mut self,
        class: Class,
        step: usize,
        seeded: Seeded<'_, '_, '_>,
        bars: &mut [EnergyBars<'_>],
        lambdas: &mut [L],
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Vec<Walked>> {
        let Seeded {
            seeds,
            amplitudes,
            read,
        } = seeded;
        let (gpu, counts) = (self.gpu, self.counts);
        let n = counts.act;
        let inputs = *self.inputs;
        // The state's own entry, at its own multipliers or fixed ones;
        // every seed is of the first's kind (`run`'s check).
        let own = !matches!(seeds.first(), Some(Seed::Transition(_)));
        let built = if own {
            builds(class)
        } else {
            norm_builds(class)
        };
        let lens: Vec<usize> = built.iter().map(|b| b.len(n)).collect();
        let made_len: usize = lens.iter().sum();
        let whole = whole_count(class, counts);
        let (mut made, mut rest) = split_at_mut(scratch, made_len);
        let (made_bars, mut rest) = split_at_mut(&mut rest, seeds.len() * made_len);
        let (tables_whole, mut rest) = split_at_mut(&mut rest, 2 * whole);
        let (mult_whole, region) = split_at_mut(&mut rest, 2 * seeds.len() * whole);
        let mut room = Room {
            made_bars,
            tables_whole,
            mult_whole,
            region,
        };

        // The intermediates, as the forward builds them.
        self.intermediates(own, built, &lens, &mut made, &mut room.region)?;
        gpu.stream().zero(&mut room.made_bars)?;
        // A transition entry's terms: the norm's that read the state.
        let norm_terms: Vec<Term> = norm_terms(class)
            .iter()
            .filter(|t| own || reads_state(t.2))
            .copied()
            .collect();
        let walk = Walk {
            gpu,
            counts,
            blocks: self.blocks,
            inputs,
            class,
            built,
            offsets: offsets(&lens),
            lens,
            made_len,
            whole,
            norm_terms,
            h_terms: if own { h_terms(class) } else { &[] },
            all: [n; 6],
            made: part(&made, 0, made_len),
        };
        let eta = match one_function(class) {
            Some((metric, dyall)) if own => {
                let one = match seeds.first() {
                    Some(&Seed::Fixed { one, .. }) => one,
                    _ => None,
                };
                let (metric, dyall) = (walk.get(metric), walk.get(dyall));
                self.eta(class, one, metric, dyall, &mut room.region)?
            }
            _ => None,
        };
        if whole > 0 {
            gpu.stream().zero(&mut room.tables_whole)?;
        }

        let mut outs = finishes(counts, seeds, amplitudes, read, eta);
        let extent = extent(class, counts);
        // Srsi walks twice: its tables first, then the reverse.
        let passes: &[bool] = if whole > 0 { &[false, true] } else { &[true] };
        for &reverse in passes {
            let mut b0 = 0;
            while b0 < extent {
                let b1 = (b0 + step).min(extent);
                let mut per = PerSeed {
                    outs: &mut outs,
                    bars: &mut *bars,
                    lambdas: &mut *lambdas,
                };
                self.step(&walk, reverse, b0..b1, &mut room, &mut per)?;
                b0 = b1;
            }
            if whole > 0 && !reverse {
                self.whole_multipliers(&walk, &mut room, &mut outs)?;
            }
        }

        // Each seed's η bar onto its blocks, then its intermediates
        // backwards.
        let _backwards = scope!(trace, "intermediates backwards");
        let mut done = Vec::new();
        for (s, (out, bars)) in outs.into_iter().zip(bars.iter_mut()).enumerate() {
            let made_bar = part_mut(&mut room.made_bars, s * made_len, made_len);
            done.push(walk.sweep(eta, out, made_bar, &mut room.region, bars)?);
        }
        Ok(done)
    }

    /// The intermediates `built` into `made`, as the forward builds them;
    /// a transition entry's less their rows that read δ alone.
    #[track_caller]
    fn intermediates(
        &self,
        own: bool,
        built: &[Intermediate],
        lens: &[usize],
        made: &mut PartMut<'_, f64>,
        region: &mut PartMut<'_, f64>,
    ) -> Status {
        let (gpu, n, inputs) = (self.gpu, self.counts.act, *self.inputs);
        let _intermediates = scope!(trace, "intermediates");
        let mut at = 0;
        for (k, &which) in built.iter().enumerate() {
            let (done, mut tail) = split_at_mut(made, at);
            let earlier = earlier(&built[..k], lens, &done);
            let mut out = part_mut(&mut tail, 0, lens[k]);
            make(gpu, which, n, &inputs, &earlier, &mut out, &mut *region)?;
            if !own {
                without_overlap(gpu, which, n, inputs.delta, &mut out, &mut *region)?;
            }
            at += lens[k];
        }
        Ok(())
    }

    /// One step of a pass over `batch`: its slabs and `h1e_v`, its tables
    /// read back, and in the reverse pass each seed's multipliers, terms
    /// backwards and slab bars onto its Λ.
    #[track_caller]
    fn step<L: LambdaTarget>(
        &mut self,
        walk: &Walk<'_, '_, B>,
        reverse: bool,
        batch: Range<usize>,
        room: &mut Room<'_>,
        per: &mut PerSeed<'_, '_, '_, '_, L>,
    ) -> Status {
        let (gpu, counts, class, whole) = (walk.gpu, walk.counts, walk.class, walk.whole);
        let (n, nc) = (counts.act, counts.core);
        let (b0, b1) = (batch.start, batch.end);
        let nb = b1 - b0;
        let dims: Vec<[usize; 4]> = slabs(class)
            .iter()
            .map(|&b| slab_dims(b, counts, nb))
            .collect();
        let slens: Vec<usize> = dims.iter().map(|d| d.iter().product()).collect();
        let second = slens.get(1).copied().unwrap_or(0);
        let (mut x, mut rest) = split_at_mut(&mut room.region, slens[0]);
        let (mut y, mut rest) = split_at_mut(&mut rest, second);
        let (xb, mut rest) = split_at_mut(&mut rest, slens[0]);
        let (yb, mut rest) = split_at_mut(&mut rest, second);
        let (h1e_dims, copy) = h1e_v_dims(class, counts, nb);
        let (mut h1e_copy, mut rest) = split_at_mut(&mut rest, copy);
        let (h1e_bar, mut rest) = split_at_mut(&mut rest, copy);
        let count = table_count(class, counts, nb);
        let (mut tables_step, mut rest) = split_at_mut(&mut rest, 2 * count);
        let (mut mult_step, mut work) = split_at_mut(&mut rest, 2 * count);
        let first = slabs(class)[0];
        slab(gpu, counts, walk.blocks, first, b0..b1, &mut x, &mut work)?;
        if let Some(&s) = slabs(class).get(1) {
            slab(gpu, counts, walk.blocks, s, b0..b1, &mut y, &mut work)?;
        }
        // Si's batch of columns, over the core.
        let si_block = (class == Class::Si).then(|| Block::of(&[n, nc], &[0, b0], &[n, nb]));
        let h1e_v = walk.h1e_v(b0, nb, si_block.as_ref(), &mut h1e_copy)?;
        let at = Step {
            walk,
            b0,
            b1,
            dims,
            slabs: [part(&x, 0, slens[0]), part(&y, 0, second)],
            h1e_v,
            h1e_dims,
            si_block,
            count,
        };
        let mut sink = Sink {
            xb,
            yb,
            h1e_bar,
            made_bars: whole_mut(&mut room.made_bars),
            work,
        };
        if !reverse || whole == 0 {
            at.form_tables(&mut room.tables_whole, &mut tables_step, &mut sink.work)?;
        }
        // The step's tables, behind the multipliers in the host end.
        if whole == 0 {
            self.tables(&part(&tables_step, 0, 2 * count))?;
        }
        if !reverse {
            return Ok(());
        }
        for (s, (out, (bars, lambda))) in per
            .outs
            .iter_mut()
            .zip(per.bars.iter_mut().zip(per.lambdas.iter_mut()))
            .enumerate()
        {
            // The multipliers: the step's, or Srsi's rows of the
            // seed's whole.
            if whole == 0 {
                let mut to = part_mut(&mut mult_step, 0, 2 * count);
                self.multipliers(&mut to, |tables, p, q| {
                    let (norm, h) = tables.split_at(count);
                    out.walk(class, &walk.inputs, b0, b1, Tables { norm, h, p, q });
                })?;
            }
            let (p, q) = at.rows(s, &room.mult_whole, &mult_step);
            let _terms = scope!(trace, "terms backwards");
            at.terms_backwards(s, p, q, &mut sink, bars)?;
            at.slab_bars(&mut sink, bars, lambda)?;
        }
        Ok(())
    }

    /// Srsi's whole tables read back, and each seed's whole multipliers
    /// from its finish over them.
    #[track_caller]
    fn whole_multipliers(
        &mut self,
        walk: &Walk<'_, '_, B>,
        room: &mut Room<'_>,
        outs: &mut [Finish<'_, '_>],
    ) -> Status {
        let (class, whole, nv) = (walk.class, walk.whole, walk.counts.virt);
        self.tables(&part(&room.tables_whole, 0, 2 * whole))?;
        for (s, out) in outs.iter_mut().enumerate() {
            let mut to = part_mut(&mut room.mult_whole, 2 * s * whole, 2 * whole);
            self.multipliers(&mut to, |tables, p, q| {
                let (norm, h) = tables.split_at(whole);
                out.walk(class, &walk.inputs, 0, nv, Tables { norm, h, p, q });
            })?;
        }
        Ok(())
    }

    /// A one-function class's η and ⟨Y, Y⟩, or none: the forward's test,
    /// or `one` where a seed holds the form, and its dots ([`super::super::sc`],
    /// "The walk").
    #[track_caller]
    fn eta(
        &mut self,
        class: Class,
        one: Option<bool>,
        metric: Part<'_, f64>,
        dyall: Part<'_, f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Option<(f64, f64)>> {
        let gpu = self.gpu;
        let n = self.counts.act;
        let one = match one {
            Some(one) => one,
            None => takes_one_function(gpu, class, self.counts, self.inputs, self.host)?,
        };
        if !one {
            return Ok(None);
        }
        let n4 = n.pow(4);
        let k = dispatch("n_act⁴", n4)?;
        let (mut laid, mut acc) = split_at_mut(scratch, n4);
        let y = if class == Class::Srs {
            let whole = Block::whole(&[n, n, n, n]);
            let from = (&metric, &whole.permuted(&[0, 1, 3, 2]));
            permute(gpu, 1.0, from, 0.0, (&mut laid, &whole))?;
            part(&laid, 0, n4)
        } else {
            metric
        };
        let mut acc = part_mut(&mut acc, 0, 2);
        gpu.stream().zero(&mut acc)?;
        for (at, x) in [(0, dyall), (1, y)] {
            let mut to = part_mut(&mut acc, at, 1);
            gpu.gemm(OP_N, OP_N, 1, 1, k, 1.0, &x, 1, &y, k, 1.0, &mut to, 1)?;
        }
        let dots = self.read(&part(&acc, 0, 2))?;
        let (xy, yy) = (dots[0], dots[1]);
        Ok((yy > NUMERICAL_ZERO).then(|| (xy / yy, yy)))
    }
}
