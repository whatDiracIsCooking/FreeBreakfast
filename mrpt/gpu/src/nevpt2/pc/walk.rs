//! Runs one class's walk: its intermediates, its solve or its ket's, its batches and its finish.

use std::ops::{DerefMut, Range};

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_core_gpu::{scope, turn_read};
use fb_recipes::einsum::{Block, permute};

use super::super::sc::without_overlap;
use super::energy::Amplitudes;
use super::finish::{couple, finish_over};
use super::poles::Poles;
use super::solve::{Modes, Sides};
use super::{ClassEnergy, h1e_v_dims, matrices, transition_matrices};
use crate::class::{
    Class, n1, one_body, shares, sizes, slab_dims, t_dims, t1_dims, tuples, walked, y_dims,
};
use crate::inputs::EnergyInputs;
use crate::integrals::{BlockSource, Counts, slab};
use crate::intermediates::{Intermediate, einsum, make};

/// Where [`Walk::solve_class`] leaves U in its region, `d × m`
/// column-major: past its six `d²` matrices.
pub(in crate::nevpt2) const fn u_at(d: usize) -> usize {
    6 * d * d
}

/// A class's solve, on the host: λ, the cut, and U (empty where the solve
/// left it on the device alone).
pub(crate) struct Solved {
    /// K′'s eigenvalues, ascending, `m` of them.
    pub(crate) lambda: Vec<f64>,
    pub(crate) dropped: usize,
    pub(crate) cut: f64,
    pub(crate) kept: f64,
    /// U, `d × m` column-major.
    pub(crate) u: Vec<f64>,
}

/// `built`'s intermediates of `inputs` into the head of `made`, each
/// after those it reads, a transition entry's (`transition`) without the
/// terms that read no RDM; `region` their scratch.
#[track_caller]
fn make_all(
    gpu: &GpuResources,
    n: usize,
    built: &[Intermediate],
    inputs: &EnergyInputs<'_>,
    transition: bool,
    made: &mut impl DeviceSliceMut<f64>,
    region: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let mut at = 0;
    for (k, &which) in built.iter().enumerate() {
        let (done, mut tail) = split_at_mut(made, at);
        let earlier: Vec<(Intermediate, Part<'_, f64>)> = built[..k]
            .iter()
            .scan(0, |offset, &b| {
                *offset += b.len(n);
                Some((b, part(&done, *offset - b.len(n), b.len(n))))
            })
            .collect();
        let mut out = part_mut(&mut tail, 0, which.len(n));
        make(gpu, which, n, inputs, &earlier, &mut out, region)?;
        if transition {
            without_overlap(gpu, which, n, inputs.delta, &mut out, region)?;
        }
        at += which.len(n);
    }
    Ok(())
}

/// `which` of `built`'s intermediates, laid in order at the head of
/// `made` ([`make_all`]'s).
pub(in crate::nevpt2) fn intermediate<'m>(
    built: &[Intermediate],
    n: usize,
    made: &'m impl DeviceSlice<f64>,
    which: Intermediate,
) -> Part<'m, f64> {
    let at: usize = built
        .iter()
        .take_while(|b| **b != which)
        .map(|b| b.len(n))
        .sum();
    part(made, at, which.len(n))
}

/// The ket a walk contracts against: a state's own solve, or of a
/// transition entry the ket state's [`ClassEnergy`] and its kept modes.
enum Ket<'k> {
    Own(Solved),
    Of(&'k ClassEnergy, usize),
}

/// What every step of a walk reads.
pub(crate) struct Walk<'w, 'a, H, I> {
    pub(crate) gpu: &'w GpuResources,
    pub(crate) counts: &'w Counts,
    pub(crate) inputs: &'w EnergyInputs<'a>,
    pub(crate) host: &'w mut Option<H>,
    pub(crate) host_info: &'w mut Option<I>,
}

/// What a class's walk is entered with beside its class, its blocks and its step.
pub(super) struct Entry<'e> {
    /// The floor of a state's own cut.
    pub(super) floor: f64,
    /// A transition entry's ket; none is a state's own walk.
    pub(super) ket: Option<&'e ClassEnergy>,
    /// Where a state's own U is read; none is the heap.
    pub(super) span: Option<&'e mut [f64]>,
    /// The bras a state's own walk couples, one pass each.
    pub(super) bras: &'e [&'e EnergyInputs<'e>],
    /// What takes the state's amplitudes.
    pub(super) amplitudes: Amplitudes<'e>,
}

/// A walk's tenants of its scratch, in order.
struct Spans<'r> {
    /// The class's intermediates, then a bra's in its turn.
    made: PartMut<'r, f64>,
    /// The ket's T and t1.
    t: PartMut<'r, f64>,
    t1: PartMut<'r, f64>,
    /// A bra's T and t1, empty with no bra.
    bt: PartMut<'r, f64>,
    bt1: PartMut<'r, f64>,
    /// The builds' and the solve's scratch, then each batch's `y`, slabs and work.
    region: PartMut<'r, f64>,
}

/// What every batch of one pass reads.
struct Pass<'p, 'k> {
    class: Class,
    /// The ket and its kept modes.
    ket: &'p Ket<'k>,
    m: usize,
    /// A state's own U, for a caller that takes each amplitude.
    u: &'p [f64],
    /// Whether a bra's T and t1 are contracted beside the state's own.
    bra: bool,
    /// Whether the pass is the first, whose energy, poles and amplitudes are the state's.
    first: bool,
}

/// What a pass's finishes sum.
struct Totals {
    energy: f64,
    poles: Poles,
    /// The amplitudes, where held whole.
    g: Vec<f64>,
}

/// Returns the class's answer from its ket and its first pass's totals.
///
/// A state's own is refused at a pole; a transition entry's energy is its
/// coupling, its nearest pole infinite.
fn answer(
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
    /// `f` of `src` read back through the host end.
    #[track_caller]
    pub(crate) fn read<R>(
        &mut self,
        src: &impl DeviceSlice<f64>,
        f: impl FnOnce(&[f64]) -> R,
    ) -> Result<R> {
        let end = fb_mcscf::home(self.host, "nevpt2 PC's");
        let end = turn_read!(self.gpu.stream().download(end, src)?)?;
        let out = f(&end[..src.len()]);
        *self.host = Some(end);
        Ok(out)
    }

    /// An eigensolve's values `src` read back with its flag `info`, a
    /// failed one `Numerical` naming the class and `what` it solved.
    #[track_caller]
    pub(crate) fn eigen(
        &mut self,
        class: Class,
        what: &str,
        src: &impl DeviceSlice<f64>,
        info: &impl DeviceSlice<i32>,
    ) -> Result<Vec<f64>> {
        let end = fb_mcscf::home(self.host, "nevpt2 PC's");
        let flag = fb_mcscf::home(self.host_info, "nevpt2 PC's flag");
        let on = self.gpu.stream();
        let read = on
            .download(end, src)?
            .join(on.download(flag, &part(info, 0, 1))?)?;
        let (end, flag) = turn_read!(read)?;
        let (values, failed) = (end[..src.len()].to_vec(), flag[0]);
        *self.host = Some(end);
        *self.host_info = Some(flag);
        if failed != 0 {
            return Err(Error::numerical(format!(
                "nevpt2 PC {class:?}: the syevd of its {what} returned flag {failed}"
            )));
        }
        Ok(values)
    }

    /// `values`, `dst.len()` of them, up into `dst` through the host end.
    #[track_caller]
    pub(crate) fn put(
        &mut self,
        dst: &mut impl DeviceSliceMut<f64>,
        values: impl Iterator<Item = f64>,
    ) -> Status {
        let mut end = fb_mcscf::home(self.host, "nevpt2 PC's");
        for (to, v) in end[..dst.len()].iter_mut().zip(values) {
            *to = v;
        }
        *self.host = Some(turn_read!(self.gpu.stream().upload(dst, end)?)?);
        Ok(())
    }

    /// The class: its intermediates, its solve (or, of a transition
    /// entry, the ket's), then its walk and its poles (of a transition
    /// entry, its coupling); beside it the poles' [`Poles::nearest`],
    /// infinite of a transition entry, and each bra's coupling against a
    /// state's own solve. A state's own walk runs once a bra, once with
    /// none, each bra's T and t1 built in turn from its own inputs and its
    /// `y` contracted from the walk's slabs beside the state's own; its
    /// energy, poles and amplitudes are the first pass's. A state's own U
    /// is read into the head of `span` when one is given (its `u` then
    /// empty), else onto the heap.
    #[track_caller]
    pub(super) fn class(
        &mut self,
        class: Class,
        blocks: &impl BlockSource,
        step: usize,
        entry: Entry<'_>,
        scratch: &mut impl DeviceSliceMut<f64>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Result<(ClassEnergy, f64, Vec<f64>)> {
        let Entry {
            floor,
            ket,
            span,
            bras,
            mut amplitudes,
        } = entry;
        let gpu = self.gpu;
        let counts = self.counts;
        let n = counts.act;
        let (d, extent) = sizes(class, counts);
        let n1 = n1(class, n);
        let own = ket.is_none();
        let built = if own {
            matrices(class)
        } else {
            transition_matrices(class)
        };
        let made_len: usize = built.iter().map(|b| b.len(n)).sum();
        // A bra's T and t1 at a time.
        let slots = usize::from(!bras.is_empty());
        let (made, mut rest) = split_at_mut(scratch, made_len);
        let (t, mut rest) = split_at_mut(&mut rest, d * d);
        let (t1, mut rest) = split_at_mut(&mut rest, d * n1);
        let (bt, mut rest) = split_at_mut(&mut rest, slots * d * d);
        let (bt1, region) = split_at_mut(&mut rest, slots * d * n1);
        let mut spans = Spans {
            made,
            t,
            t1,
            bt,
            bt1,
            region,
        };

        let inputs = self.inputs;
        make_all(
            gpu,
            n,
            built,
            inputs,
            !own,
            &mut spans.made,
            &mut spans.region,
        )?;
        let solve = scope!(info, "solve");
        let ket = self.ket(class, floor, ket, span.is_none(), &mut spans, info)?;
        let m = match &ket {
            Ket::Own(solved) => solved.lambda.len(),
            Ket::Of(_, m) => *m,
        };
        // A state's own U, the caller's span's head or the heap's.
        let u = self.own_u(class, d * m, &ket, span, &spans.region)?;
        solve.end([gpu.stream()])?;

        // The ket's amplitudes held whole only where asked, reserved at
        // their exact length: grown push by push, the capacity doubles up
        // to twice it.
        #[expect(
            clippy::disallowed_methods,
            reason = "a ket's amplitudes, held whole only by a lone state's walk whose caller reads them; sized once, not doubled"
        )]
        let g = match (&ket, &amplitudes) {
            (Ket::Own(_), Amplitudes::Held) => {
                Vec::with_capacity(tuples(class, counts, extent) * m)
            }
            _ => Vec::new(),
        };
        let mut totals = Totals {
            energy: 0.0,
            poles: Poles::new(),
            g,
        };
        let mut couplings = Vec::new();
        // The walk; a transition entry's, and a bra's, reads no exchange
        // rows.
        for pass in 0..bras.len().max(1) {
            let bra = bras.get(pass).copied();
            let of = Pass {
                class,
                ket: &ket,
                m,
                u,
                bra: bra.is_some(),
                first: pass == 0,
            };
            if let Some(bra) = bra {
                self.bra_sides(&of, bra, &mut spans)?;
            }
            let coupled = self.pass(&of, blocks, step, &mut totals, &mut amplitudes, &mut spans)?;
            if bra.is_some() {
                couplings.push(coupled);
            }
        }
        answer(class, d, ket, totals, couplings)
    }

    /// Returns the ket the walk contracts against, its T and t1 laid.
    ///
    /// A state's own is its solve at `floor`, U read to the host with
    /// `host_u`; a transition entry's is `ket`'s U against the entry's S.
    #[track_caller]
    fn ket<'k>(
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

    /// Returns a state's own U, `len` doubles: the head of `span`, read there, or the heap's.
    ///
    /// A transition entry's is empty.
    #[track_caller]
    fn own_u<'u>(
        &mut self,
        class: Class,
        len: usize,
        ket: &'u Ket<'_>,
        span: Option<&'u mut [f64]>,
        region: &impl DeviceSlice<f64>,
    ) -> Result<&'u [f64]> {
        let d = sizes(class, self.counts).0;
        Ok(match (ket, span) {
            (Ket::Own(_), Some(span)) => {
                let held = span.len();
                let Some(to) = span.get_mut(..len) else {
                    return Err(Error::config(format!(
                        "nevpt2 PC {class:?}: its span is {held} doubles, under the {len} of its U"
                    )));
                };
                self.read(&part(region, u_at(d), len), |u| to.copy_from_slice(u))?;
                to
            }
            (Ket::Own(solved), None) => &solved.u,
            (Ket::Of(..), _) => &[],
        })
    }

    /// Lays `bra`'s T and t1 against the state's own U in the bra's slots.
    #[track_caller]
    fn bra_sides(
        &mut self,
        of: &Pass<'_, '_>,
        bra: &EnergyInputs<'_>,
        spans: &mut Spans<'_>,
    ) -> Status {
        let (gpu, counts) = (self.gpu, self.counts);
        let (class, m, u) = (of.class, of.m, of.u);
        let n = counts.act;
        let d = sizes(class, counts).0;
        let Ket::Own(_) = of.ket else {
            return Err(Error::config(format!(
                "nevpt2 PC {class:?}: a transition entry's walk takes no bra"
            )));
        };
        let of = transition_matrices(class);
        let of_len: usize = of.iter().map(|b| b.len(n)).sum();
        make_all(gpu, n, of, bra, true, &mut spans.made, &mut spans.region)?;
        let made = part(&spans.made, 0, of_len);
        let get = |which: Intermediate| intermediate(of, n, &made, which);
        let mut of_bra = Walk {
            gpu,
            counts,
            inputs: bra,
            host: &mut *self.host,
            host_info: &mut *self.host_info,
        };
        let sides = Sides {
            t: &mut spans.bt,
            t1: &mut spans.bt1,
        };
        of_bra.transition(class, &get, Modes { d, m }, u, sides, &mut spans.region)
    }

    /// Walks the class's batches once and returns the pass's bra's coupling, 0 with none.
    ///
    /// The first pass's energy, poles and amplitudes go to `totals`; a later
    /// one's are dropped.
    #[track_caller]
    fn pass(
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
