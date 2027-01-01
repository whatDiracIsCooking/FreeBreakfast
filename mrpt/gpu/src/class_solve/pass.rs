//! Walks a class's slabs once against a ket: each batch's `y`, and what its finish sums.

use std::ops::{DerefMut, Range};

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, HostSliceMut, PartMut, part, part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::entry::{intermediate, transition_matrices};
use super::{ClassEnergy, Modes, Poles, Sides, Solved, Walk, couple, finish_over, matrices};
use crate::class::{
    Class, n1, one_body, shares, sizes, slab_dims, t_dims, t1_dims, tuples, walked, y_dims,
};
use crate::integrals::{BlockSource, Counts, slab};
use crate::intermediates::{Intermediate, einsum};

/// A batch's `h1e_v`'s extents at a batch of `nb`, and the doubles of
/// Si's dense copy of its columns.
pub(crate) fn h1e_v_dims(class: Class, c: &Counts, nb: usize) -> ([usize; 2], usize) {
    match class {
        Class::Sr => ([nb, c.act], 0),
        Class::Si => ([c.act, nb], c.act * nb),
        _ => ([nb, c.core], 0),
    }
}

/// The ket a walk contracts against: a state's own solve, or of a
/// transition entry the ket state's [`ClassEnergy`] and its kept modes.
pub(crate) enum Ket<'k> {
    Own(Solved),
    Of(&'k ClassEnergy, usize),
}

/// What a state's own walk does with its amplitudes `g_tk` as its finish
/// forms them.
pub(crate) enum Amplitudes<'e> {
    /// Held whole, the class's [`ClassEnergy::g`].
    Held,
    /// Dropped with their batch.
    Dropped,
    /// Handed over, `(U, t, k, g_tk)`, and dropped.
    #[expect(clippy::type_complexity, reason = "U and one amplitude")]
    Each(&'e mut dyn FnMut(&[f64], usize, usize, f64)),
}

/// A walk's tenants of its scratch, in order.
pub(crate) struct Spans<'r> {
    /// The class's intermediates, then a bra's in its turn.
    pub(crate) made: PartMut<'r, f64>,
    /// The ket's T and t1.
    pub(crate) t: PartMut<'r, f64>,
    pub(crate) t1: PartMut<'r, f64>,
    /// A bra's T and t1, empty with no bra.
    pub(crate) bt: PartMut<'r, f64>,
    pub(crate) bt1: PartMut<'r, f64>,
    /// The builds' and the solve's scratch, then each batch's `y`, slabs and work.
    pub(crate) region: PartMut<'r, f64>,
}

/// What every batch of one pass reads.
pub(crate) struct Pass<'p, 'k> {
    pub(crate) class: Class,
    /// The ket and its kept modes.
    pub(crate) ket: &'p Ket<'k>,
    pub(crate) m: usize,
    /// A state's own U, for a caller that takes each amplitude.
    pub(crate) u: &'p [f64],
    /// Whether a bra's T and t1 are contracted beside the state's own.
    pub(crate) bra: bool,
    /// Whether the pass is the first, whose energy, poles and amplitudes are the state's.
    pub(crate) first: bool,
}

/// What a pass's finishes sum.
pub(crate) struct Totals {
    pub(crate) energy: f64,
    pub(crate) poles: Poles,
    /// The amplitudes, where held whole.
    pub(crate) g: Vec<f64>,
}

/// Returns the class's answer from its ket and its first pass's totals.
///
/// A state's own is refused at a pole; a transition entry's energy is its
/// coupling, its nearest pole infinite.
pub(crate) fn answer(
    class: Class,
    d: usize,
    ket: Ket<'_>,
    totals: Totals,
    couplings: Vec<f64>,
) -> Result<(ClassEnergy, f64, Vec<f64>)> {
    let Totals { energy, poles, g } = totals;
    match ket {
        Ket::Own(solved) => {
            poles.check(class, d)?;
            let energy = ClassEnergy {
                energy,
                dropped: solved.dropped,
                cut: solved.cut,
                kept: solved.kept,
                u: solved.u,
                g,
            };
            Ok((energy, poles.nearest(), couplings))
        }
        Ket::Of(ket, _) => {
            let energy = ClassEnergy {
                energy,
                u: Vec::new(),
                g: Vec::new(),
                ..*ket
            };
            Ok((energy, f64::INFINITY, couplings))
        }
    }
}

impl<H, I> Walk<'_, '_, H, I>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    /// Returns the ket the walk contracts against, its T and t1 laid.
    ///
    /// A state's own is its solve at `floor`, U read to the host with
    /// `host_u`; a transition entry's is `ket`'s U against the entry's S.
    #[track_caller]
    pub(crate) fn ket<'k>(
        &mut self,
        class: Class,
        floor: f64,
        ket: Option<&'k ClassEnergy>,
        host_u: bool,
        spans: &mut Spans<'_>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Result<Ket<'k>> {
        let n = self.counts.act;
        let d = sizes(class, self.counts).0;
        let built = if ket.is_none() {
            matrices(class)
        } else {
            transition_matrices(class)
        };
        let made_len: usize = built.iter().map(|b| b.len(n)).sum();
        let made = part(&spans.made, 0, made_len);
        let get = |which: Intermediate| intermediate(built, n, &made, which);
        Ok(match ket {
            None => Ket::Own(self.solve_class(
                class,
                &get,
                d,
                floor,
                (&mut spans.t, &mut spans.t1),
                &mut spans.region,
                host_u,
                info,
            )?),
            Some(ket) => {
                let m = ket.u.len() / d;
                let sides = Sides {
                    t: &mut spans.t,
                    t1: &mut spans.t1,
                };
                self.transition(
                    class,
                    &get,
                    Modes { d, m },
                    &ket.u,
                    sides,
                    &mut spans.region,
                )?;
                Ket::Of(ket, m)
            }
        })
    }

    /// Walks the class's batches once and returns the pass's bra's coupling, 0 with none.
    ///
    /// The first pass's energy, poles and amplitudes go to `totals`; a later
    /// one's are dropped.
    #[track_caller]
    pub(crate) fn pass(
        &mut self,
        of: &Pass<'_, '_>,
        blocks: &impl BlockSource,
        step: usize,
        totals: &mut Totals,
        amplitudes: &mut Amplitudes<'_>,
        spans: &mut Spans<'_>,
    ) -> Result<f64> {
        let extent = sizes(of.class, self.counts).1;
        let mut skipped = Totals {
            energy: 0.0,
            poles: Poles::new(),
            g: Vec::new(),
        };
        let into = if of.first { totals } else { &mut skipped };
        let mut coupled = 0.0;
        let mut b0 = 0;
        while b0 < extent {
            let b1 = (b0 + step).min(extent);
            self.contract(of, blocks, b0..b1, spans)?;
            self.finish_batch(of, b0..b1, into, amplitudes, &mut coupled, &spans.region)?;
            b0 = b1;
        }
        Ok(coupled)
    }

    /// Contracts the batch `rows` into `y`, the head of the region.
    ///
    /// Its slabs go against T and its rows of `h1e_v` against t1, the
    /// state's own shares first, then a bra's.
    #[track_caller]
    fn contract(
        &self,
        of: &Pass<'_, '_>,
        blocks: &impl BlockSource,
        rows: Range<usize>,
        spans: &mut Spans<'_>,
    ) -> Status {
        let (gpu, counts, inputs) = (self.gpu, self.counts, self.inputs);
        let (class, m) = (of.class, of.m);
        let (n, nc) = (counts.act, counts.core);
        let d = sizes(class, counts).0;
        let n1 = n1(class, n);
        let own = matches!(of.ket, Ket::Own(_));
        let (b0, b1) = (rows.start, rows.end);
        let nb = b1 - b0;
        let td = t_dims(class, n, m);
        let t1d = t1_dims(class, n, m);
        let (sh, by) = (shares(class), usize::from(of.bra));
        let count = tuples(class, counts, nb) * m;
        let out = y_dims(class, counts, nb, m);
        // The state's own shares, then the bra's.
        let (mut y, mut rest) = split_at_mut(&mut spans.region, (sh + by) * count);
        gpu.stream().zero(&mut y)?;
        for &(block, spec, share, tb) in walked(class).iter().filter(|w| own || w.2 == 0) {
            let dims = slab_dims(block, counts, nb);
            let len = dims.iter().product();
            let (mut x, mut work) = split_at_mut(&mut rest, len);
            slab(gpu, counts, blocks, block, b0..b1, &mut x, &mut work)?;
            let x = part(&x, 0, len);
            let (t_at, t_len) = (tb * (d / 2) * m, td.iter().product());
            let ops = [(x, &dims[..]), (part(&spans.t, t_at, t_len), &td[..])];
            let mut ys = part_mut(&mut y, share * count, count);
            einsum(gpu, spec, &ops, None, 1.0, (&mut ys, &out), &mut work)?;
            if by == 1 && share == 0 {
                let ops = [(x, &dims[..]), (part(&spans.bt, t_at, t_len), &td[..])];
                let mut ys = part_mut(&mut y, sh * count, count);
                einsum(gpu, spec, &ops, None, 1.0, (&mut ys, &out), &mut work)?;
            }
        }
        if let Some(spec) = one_body(class) {
            let (h1e_dims, copy) = h1e_v_dims(class, counts, nb);
            let (mut h1e_copy, mut work) = split_at_mut(&mut rest, copy);
            // The batch's h1e_v: Si's columns laid dense, the
            // others' rows.
            let h1e_v = match class {
                Class::Si => {
                    let from = Block::of(&[n, nc], &[0, b0], &[n, nb]);
                    let to = Block::whole(&[n, nb]);
                    permute(
                        gpu,
                        1.0,
                        (&inputs.h1e_v_si, &from),
                        0.0,
                        (&mut h1e_copy, &to),
                    )?;
                    part(&h1e_copy, 0, copy)
                }
                Class::Sr => part(&inputs.h1e_v_sr, b0 * n, nb * n),
                _ => part(&inputs.h1e_v_sir, b0 * nc, nb * nc),
            };
            for (side, at) in [(&spans.t1, 0)]
                .into_iter()
                .chain((by == 1).then_some((&spans.bt1, sh)))
            {
                let ops = [(h1e_v, &h1e_dims[..]), (part(side, 0, n1 * m), &t1d[..])];
                let mut ys = part_mut(&mut y, at * count, count);
                einsum(gpu, spec, &ops, None, 1.0, (&mut ys, &out), &mut work)?;
            }
        }
        Ok(())
    }

    /// Finishes the batch `rows` from its `y`, read back from the head of `region`.
    ///
    /// A state's own adds its energy, poles and amplitudes to `into` and a
    /// bra's coupling to `coupled`; a transition entry's adds its coupling
    /// to the energy.
    #[track_caller]
    fn finish_batch(
        &mut self,
        of: &Pass<'_, '_>,
        rows: Range<usize>,
        into: &mut Totals,
        amplitudes: &mut Amplitudes<'_>,
        coupled: &mut f64,
        region: &impl DeviceSlice<f64>,
    ) -> Status {
        let (class, m, u, first) = (of.class, of.m, of.u, of.first);
        let counts = self.counts;
        let (b0, b1) = (rows.start, rows.end);
        let count = tuples(class, counts, b1 - b0) * m;
        let (sh, by) = (shares(class), usize::from(of.bra));
        let inputs = self.inputs;
        let ket = of.ket;
        let Totals { energy, poles, g } = into;
        self.read(&part(region, 0, (sh + by) * count), |y| match ket {
            Ket::Own(solved) => {
                let (yo, yb) = y.split_at(sh * count);
                let bra = (by == 1).then_some((yb, coupled));
                let base = tuples(class, counts, b0);
                let at = (b0, b1);
                let energies = (inputs.e_core, inputs.e_virt);
                let lambda = &solved.lambda[..];
                match amplitudes {
                    Amplitudes::Held if first => {
                        let mut push = |_: usize, _: usize, v: f64| g.push(v);
                        finish_over(
                            counts,
                            energies,
                            class,
                            at,
                            yo,
                            lambda,
                            energy,
                            Some(&mut push),
                            bra,
                            poles,
                        );
                    }
                    Amplitudes::Each(each) if first => {
                        let mut hand = |t: usize, k: usize, v: f64| each(u, base + t, k, v);
                        finish_over(
                            counts,
                            energies,
                            class,
                            at,
                            yo,
                            lambda,
                            energy,
                            Some(&mut hand),
                            bra,
                            poles,
                        );
                    }
                    _ => finish_over(
                        counts, energies, class, at, yo, lambda, energy, None, bra, poles,
                    ),
                }
            }
            Ket::Of(ket, m) => *energy += couple(counts, class, (b0, b1), y, *m, &ket.g),
        })
    }
}
