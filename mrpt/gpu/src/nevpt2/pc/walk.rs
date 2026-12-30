//! Runs one class's walk: its intermediates, its solve or its ket's, its batches and its finish.

use std::ops::DerefMut;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, part, part_mut, split_at_mut,
};
use fb_core_gpu::{scope, turn_read};
use fb_recipes::einsum::{Block, permute};

use super::super::sc::{EnergyInputs, without_overlap};
use super::energy::Amplitudes;
use super::finish::{couple, finish_over};
use super::poles::Poles;
use super::{ClassEnergy, h1e_v_dims, matrices, transition_matrices};
use crate::class::{
    Class, n1, one_body, shares, sizes, slab_dims, t_dims, t1_dims, tuples, walked, y_dims,
};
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
    #[expect(
        clippy::too_many_arguments,
        reason = "the class, its walk, its floor or its ket, its bras, and its tenants"
    )]
    #[track_caller]
    #[expect(
        clippy::too_many_lines,
        reason = "one class's intermediates, solve and walk, whose spans depend on the entry's kind"
    )]
    pub(super) fn class(
        &mut self,
        class: Class,
        blocks: &impl BlockSource,
        step: usize,
        floor: f64,
        (ket, span): (Option<&ClassEnergy>, Option<&mut [f64]>),
        (bras, mut amplitudes): (&[&EnergyInputs<'_>], Amplitudes<'_>),
        scratch: &mut impl DeviceSliceMut<f64>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Result<(ClassEnergy, f64, Vec<f64>)> {
        let gpu = self.gpu;
        let counts = self.counts;
        let (n, nc) = (counts.act, counts.core);
        let (d, extent) = sizes(class, counts);
        let n1 = n1(class, n);
        let inputs = *self.inputs;
        let own = ket.is_none();
        let built = if own {
            matrices(class)
        } else {
            transition_matrices(class)
        };
        let made_len: usize = built.iter().map(|b| b.len(n)).sum();
        // A bra's T and t1 at a time.
        let slots = usize::from(!bras.is_empty());
        let (mut made, mut rest) = split_at_mut(scratch, made_len);
        let (mut t, mut rest) = split_at_mut(&mut rest, d * d);
        let (mut t1, mut rest) = split_at_mut(&mut rest, d * n1);
        let (mut bt, mut rest) = split_at_mut(&mut rest, slots * d * d);
        let (mut bt1, mut region) = split_at_mut(&mut rest, slots * d * n1);

        make_all(gpu, n, built, &inputs, !own, &mut made, &mut region)?;
        let solve = scope!(info, "solve");
        let ket = {
            let made = part(&made, 0, made_len);
            let get = |which: Intermediate| intermediate(built, n, &made, which);
            match ket {
                None => Ket::Own(self.solve_class(
                    class,
                    &get,
                    d,
                    floor,
                    (&mut t, &mut t1),
                    &mut region,
                    span.is_none(),
                    info,
                )?),
                Some(ket) => {
                    let m = ket.u.len() / d;
                    self.transition(class, &get, (d, m), &ket.u, (&mut t, &mut t1), &mut region)?;
                    Ket::Of(ket, m)
                }
            }
        };
        let m = match &ket {
            Ket::Own(solved) => solved.lambda.len(),
            Ket::Of(_, m) => *m,
        };
        // A state's own U, the caller's span's head or the heap's.
        let u: &[f64] = match (&ket, span) {
            (Ket::Own(_), Some(span)) => {
                let len = d * m;
                let Some(to) = span.get_mut(..len) else {
                    return Err(Error::config(format!(
                        "nevpt2 PC {class:?}: its span is {} doubles, under the {len} of its U",
                        span.len()
                    )));
                };
                self.read(&part(&region, u_at(d), len), |u| to.copy_from_slice(u))?;
                to
            }
            (Ket::Own(solved), None) => &solved.u,
            (Ket::Of(..), _) => &[],
        };
        solve.end([gpu.stream()])?;

        // The walk; a transition entry's, and a bra's, reads no exchange
        // rows.
        let td = t_dims(class, n, m);
        let t1d = t1_dims(class, n, m);
        let sh = shares(class);
        // The ket's amplitudes held whole only where asked, reserved at
        // their exact length: grown push by push, the capacity doubles up
        // to twice it.
        #[expect(
            clippy::disallowed_methods,
            reason = "a ket's amplitudes, held whole only by a lone state's walk whose caller reads them; sized once, not doubled"
        )]
        let mut g = match (&ket, &amplitudes) {
            (Ket::Own(_), Amplitudes::Held) => {
                Vec::with_capacity(tuples(class, counts, extent) * m)
            }
            _ => Vec::new(),
        };
        let mut energy = 0.0;
        let mut poles = Poles::new();
        let mut couplings = Vec::new();
        for pass in 0..bras.len().max(1) {
            let bra = bras.get(pass).copied();
            if let Some(bra) = bra {
                let Ket::Own(_) = &ket else {
                    return Err(Error::config(format!(
                        "nevpt2 PC {class:?}: a transition entry's walk takes no bra"
                    )));
                };
                let of = transition_matrices(class);
                let of_len: usize = of.iter().map(|b| b.len(n)).sum();
                make_all(gpu, n, of, bra, true, &mut made, &mut region)?;
                let made = part(&made, 0, of_len);
                let get = |which: Intermediate| intermediate(of, n, &made, which);
                let mut of_bra = Walk {
                    gpu,
                    counts,
                    inputs: bra,
                    host: &mut *self.host,
                    host_info: &mut *self.host_info,
                };
                of_bra.transition(class, &get, (d, m), u, (&mut bt, &mut bt1), &mut region)?;
            }
            let by = usize::from(bra.is_some());
            let first = pass == 0;
            let (mut skip_energy, mut skip_poles) = (0.0, Poles::new());
            let mut coupled = 0.0;
            let mut b0 = 0;
            while b0 < extent {
                let b1 = (b0 + step).min(extent);
                let nb = b1 - b0;
                let count = tuples(class, counts, nb) * m;
                let out = y_dims(class, counts, nb, m);
                // The state's own shares, then the bra's.
                let (mut y, mut rest) = split_at_mut(&mut region, (sh + by) * count);
                gpu.stream().zero(&mut y)?;
                for &(block, spec, share, tb) in walked(class).iter().filter(|w| own || w.2 == 0) {
                    let dims = slab_dims(block, counts, nb);
                    let len = dims.iter().product();
                    let (mut x, mut work) = split_at_mut(&mut rest, len);
                    slab(gpu, counts, blocks, block, b0..b1, &mut x, &mut work)?;
                    let x = part(&x, 0, len);
                    let (t_at, t_len) = (tb * (d / 2) * m, td.iter().product());
                    let ops = [(x, &dims[..]), (part(&t, t_at, t_len), &td[..])];
                    let mut ys = part_mut(&mut y, share * count, count);
                    einsum(gpu, spec, &ops, None, 1.0, (&mut ys, &out), &mut work)?;
                    if by == 1 && share == 0 {
                        let ops = [(x, &dims[..]), (part(&bt, t_at, t_len), &td[..])];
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
                    for (of, at) in [(&t1, 0)]
                        .into_iter()
                        .chain((by == 1).then_some((&bt1, sh)))
                    {
                        let ops = [(h1e_v, &h1e_dims[..]), (part(of, 0, n1 * m), &t1d[..])];
                        let mut ys = part_mut(&mut y, at * count, count);
                        einsum(gpu, spec, &ops, None, 1.0, (&mut ys, &out), &mut work)?;
                    }
                }
                let inputs = self.inputs;
                let ket = &ket;
                let amplitudes = &mut amplitudes;
                let (energy, poles, g) = match first {
                    true => (&mut energy, &mut poles, &mut g),
                    false => (&mut skip_energy, &mut skip_poles, &mut Vec::new()),
                };
                let coupled = &mut coupled;
                self.read(&part(&y, 0, (sh + by) * count), |y| match ket {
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
                })?;
                b0 = b1;
            }
            if bra.is_some() {
                couplings.push(coupled);
            }
        }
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
}
