//! The minimisation's host side: the line search's decision, and the
//! L-BFGS step gpu0 forms from the coefficients found here.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, blas_extent, part, part_mut};
use fb_core_gpu::turn_read;

use super::rotation::{Rotation, Transported, constants, preconditioner, rotate, transport};
use super::{
    GdmHost, GdmTenants, HISTORY, MAX_BACKTRACKS, MAX_ROTATION, SLOTS, dot, rise_bar, shortened,
};
use crate::{DENOMINATOR_FLOOR, GPU0, LEFT, OP_N};

/// The minimisation's host side: its pinned ends and the line search's state.
///
/// The history's authoritative copy is gpu0's: ring `current` the reference's, the other the
/// trial's, carried into its frame with its new pair; the host's copies are read with the turn and
/// drive the coefficients of the step, which gpu0 forms from its own vectors.
pub struct Minimiser<'p> {
    n: usize,
    o: usize,
    /// The reference's ring on gpu0, 0 or 1.
    current: usize,
    /// The host's copy of the reference's ring: the trial's step, the
    /// reference's gradient, the steps and the gradient differences.
    ring: PinnedScratch<'p, f64>,
    /// The trial's ring, read each turn.
    moved: PinnedScratch<'p, f64>,
    gradient: PinnedScratch<'p, f64>,
    epsilon: PinnedScratch<'p, f64>,
    info: PinnedScratch<'p, i32>,
    epsilon_ref: PinnedScratch<'p, f64>,
    vectors: PinnedScratch<'p, f64>,
    /// The reference's energy, once a GDM turn has been accepted.
    reference: Option<f64>,
    /// The ring's oldest pair and the pairs held.
    oldest: usize,
    held: usize,
    /// Rejected trials since the last accepted one.
    backtracks: usize,
    /// The accepted turns.
    pub accepted: usize,
    /// The rejected turns.
    pub rejected: usize,
    /// The largest rise of an accepted turn over its reference's energy.
    pub largest_rise: f64,
}

/// What the host decided of a GDM turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    /// The trial is the new reference.
    Accepted,
    /// The trial's energy rose: the step is shortened.
    Rejected,
}

/// `Numerical` naming the first of GDM's three syevd flags `info` that
/// failed, in `who`'s turn.
fn flagged(info: &[i32], who: &str) -> Status {
    match info.iter().position(|&i| i != 0) {
        Some(at) => {
            let which = [
                "the rotation's κᵀκ",
                "F's occupied block",
                "F's virtual block",
            ][at];
            Err(Error::numerical(format!(
                "scf: {who}'s syevd of {which}: info = {}",
                info[at]
            )))
        }
        None => Ok(()),
    }
}

impl<'p> Minimiser<'p> {
    /// The host side at `n` AOs and `o` occupied orbitals, its spans
    /// carved from `scratch`, the constants uploaded into `g` (once a run,
    /// the copy's host end a tenant nothing writes again) and its flags
    /// zeroed on `gpu`'s stream.
    ///
    /// # Errors
    /// The enqueues' failure.
    pub fn new(
        gpu: &GpuResources,
        g: &mut GdmTenants<'_>,
        scratch: &'p Lease<'_>,
        host: GdmHost,
        (n, o): (usize, usize),
    ) -> Result<Self> {
        let pin = |span| scratch.pinned(GPU0, span);
        let mut h_constants = pin(host.constants);
        constants(n, &mut h_constants);
        drop(gpu.stream().upload(&mut g.constants, h_constants)?);
        // The rotation's flag before the first rotation: none failed.
        gpu.stream().zero(&mut g.info)?;
        let mut ring = pin(host.ring);
        ring.fill(0.0);
        Ok(Minimiser {
            n,
            o,
            current: 0,
            ring,
            moved: pin(host.moved),
            gradient: pin(host.gradient),
            epsilon: pin(host.epsilon),
            info: scratch.pinned(GPU0, host.info),
            epsilon_ref: pin(host.epsilon_ref),
            vectors: pin(host.vectors),
            reference: None,
            oldest: 0,
            held: 0,
            backtracks: 0,
            accepted: 0,
            rejected: 0,
            largest_rise: 0.0,
        })
    }

    /// The reference's energy, once a GDM turn has been accepted.
    pub fn reference(&self) -> Option<f64> {
        self.reference
    }

    /// A fresh minimisation in the same tenants, after `[scf]
    /// follow_instability` moved the orbitals: no reference and no
    /// history, so the next turn starts from the orbitals as they are; the
    /// counts and the largest rise kept, the run's.
    pub fn restart(&mut self) {
        (self.reference, self.oldest, self.held, self.backtracks) = (None, 0, 0, 0);
    }

    /// The pair slot the next accepted turn fills: the next free one, or
    /// the oldest once the ring is full.
    fn next_slot(&self) -> usize {
        if self.held < HISTORY {
            (self.oldest + self.held) % HISTORY
        } else {
            self.oldest
        }
    }

    /// The turn's start on `gpu`'s stream: about an accepted reference,
    /// the trial's orbitals `C_ref exp(K)` into `c` from the step in the
    /// reference's ring's first slot (`rotate`), with `w`, two
    /// `n × n_occ` products, and syevd's `work`; before the first, `c` is
    /// the orbitals the DIIS phase left.
    ///
    /// # Errors
    /// An enqueue's failure.
    pub fn start<'a>(
        &self,
        gpu: &GpuResources,
        g: &mut GdmTenants<'a>,
        c: &mut impl DeviceSliceMut<f64>,
        work: &mut DeviceScratch<'a, f64>,
        w: [&mut DeviceScratch<'a, f64>; 2],
    ) -> Status {
        if self.reference.is_none() {
            return Ok(());
        }
        let (n, o) = (self.n, self.o);
        let vo = (n - o) * o;
        let GdmTenants {
            c_ref,
            rings,
            gram,
            lambda,
            constants,
            values: [v0, v1],
            functions: [f0, f1, f2],
            scaled,
            product,
            info,
            ..
        } = g;
        let [w1, w2] = w;
        rotate(
            gpu,
            n,
            o,
            &*c_ref,
            &part(&rings[self.current], 0, vo),
            Rotation {
                gram,
                lambda,
                constants: &*constants,
                values: [v0, v1],
                functions: [f0, f1, f2],
                scaled,
                kb: product,
                w: [w1, w2],
                work,
                info: &mut part_mut(info, 0, 1),
            },
            c,
        )
    }

    /// The turn after its J/K call and its Fock matrix `f` at the trial's
    /// orbitals `c`, on `gpu`'s stream: the pseudo-canonical orbitals and
    /// gradient (`pseudo_canonical`, through `fc`, `n × n`, and syevd's
    /// `work`); about an accepted reference, the history carried into
    /// their frame (`transport`) as the trial's ring, given the pair the
    /// trial would add in the slot it would take: the step, carried, and
    /// `4 F_ai` less the reference's gradient, carried.
    ///
    /// # Errors
    /// An enqueue's failure.
    pub fn after_pass<'a>(
        &self,
        gpu: &GpuResources,
        g: &mut GdmTenants<'a>,
        (f, c): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        fc: &mut DeviceScratch<'a, f64>,
        work: &mut DeviceScratch<'a, f64>,
    ) -> Status {
        let (n, o) = (self.n, self.o);
        let vo = (n - o) * o;
        g.canonical(gpu, (n, o), (f, c), fc, work)?;
        if self.reference.is_none() {
            return Ok(());
        }
        let [r0, r1] = &mut g.rings;
        let (from, into) = if self.current == 0 {
            (r0, r1)
        } else {
            (r1, r0)
        };
        let moved = Transported {
            u_v: &g.u_v,
            u_o: &g.u_o,
            from: &*from,
            into: &mut *into,
            product: &mut g.ring_product,
        };
        transport(gpu, n - o, o, SLOTS, moved)?;
        let slot = self.next_slot();
        let voi = blas_extent("vo", vo)?;
        let on = gpu.stream();
        on.copy_device(&mut g.product, &part(&*into, 0, vo))?;
        on.copy_device(&mut part_mut(into, (2 + slot) * vo, vo), &g.product)?;
        gpu.geam(
            OP_N,
            OP_N,
            voi,
            1,
            4.0,
            &g.gradient,
            voi,
            -1.0,
            &part(&*into, vo, vo),
            voi,
            &mut g.product,
            voi,
        )?;
        gpu.stream().copy_device(
            &mut part_mut(into, (2 + HISTORY + slot) * vo, vo),
            &g.product,
        )
    }

    /// The turn's one read, after its last enqueue: the loop's `scalars`
    /// into `h_scalars`, E and `‖e‖²`, and GDM's flags, gradient, orbital
    /// energies and the trial's ring into their pinned ends, every copy
    /// joined, one wait. The host side and `h_scalars`, handed back.
    ///
    /// # Errors
    /// An enqueue's or the read's failure; `Numerical` for a failed
    /// eigensolve.
    pub fn read<'q>(
        mut self,
        gpu: &GpuResources,
        g: &GdmTenants<'_>,
        (h_scalars, scalars): (PinnedScratch<'q, f64>, &impl DeviceSlice<f64>),
    ) -> Result<(Self, PinnedScratch<'q, f64>)> {
        let on = gpu.stream();
        let read = on
            .download(h_scalars, scalars)?
            .join(on.download(self.info, &g.info)?)?
            .join(on.download(self.gradient, &g.gradient)?)?
            .join(on.download(self.epsilon, &g.epsilon)?)?
            .join(on.download(self.moved, &g.rings[1 - self.current])?)?;
        let ((((h_scalars, info), gradient), epsilon), moved) = turn_read!(read)?;
        let failed = flagged(&info, "GDM");
        (self.info, self.gradient, self.epsilon, self.moved) = (info, gradient, epsilon, moved);
        failed?;
        Ok((self, h_scalars))
    }

    /// The turn's one read of a loop that takes its own steps in GDM's
    /// frame, TRAH's, after its last enqueue: the loop's `scalars` into
    /// `h_scalars`, E and `‖e‖²`, and GDM's flags, joined, one wait. The
    /// host side and `h_scalars`, handed back.
    ///
    /// # Errors
    /// An enqueue's or the read's failure; `Numerical` for a failed
    /// eigensolve.
    pub fn read_flags<'q>(
        mut self,
        gpu: &GpuResources,
        g: &GdmTenants<'_>,
        (h_scalars, scalars): (PinnedScratch<'q, f64>, &impl DeviceSlice<f64>),
    ) -> Result<(Self, PinnedScratch<'q, f64>)> {
        let on = gpu.stream();
        let read = on
            .download(h_scalars, scalars)?
            .join(on.download(self.info, &g.info)?)?;
        let (h_scalars, info) = turn_read!(read)?;
        let failed = flagged(&info, "TRAH");
        self.info = info;
        failed?;
        Ok((self, h_scalars))
    }

    /// The line search's decision on the turn just read, its `energy`
    /// (electronic or total, as the reference's): a trial no more than
    /// [`rise_bar`] above its reference's energy, or the first, is
    /// accepted: its pseudo-canonical orbitals copied into the reference,
    /// its ring the reference's, its gradient and preconditioner kept, and
    /// the next step the L-BFGS one, capped; any other is rejected and its
    /// step [`shortened`]. The host decides and finds the step's
    /// coefficients on its copies; gpu0 forms the step from its own, on
    /// `gpu`'s stream.
    ///
    /// # Errors
    /// An enqueue's failure; `Numerical` when [`MAX_BACKTRACKS`] trials
    /// from a step with no history all rise.
    pub fn decide(
        &mut self,
        gpu: &GpuResources,
        g: &mut GdmTenants<'_>,
        energy: f64,
    ) -> Result<Decision> {
        let (n, o) = (self.n, self.o);
        let v = n - o;
        let vo = v * o;
        if let Some(reference) = self.reference {
            let rise = energy - reference;
            if rise > rise_bar(n, reference) {
                self.rejected += 1;
                self.backtracks += 1;
                if self.backtracks >= MAX_BACKTRACKS {
                    if self.held == 0 {
                        return Err(Error::numerical(format!(
                            "scf: GDM's line search found no energy under {reference:.12} in \
                             {MAX_BACKTRACKS} trials along the preconditioned gradient"
                        )));
                    }
                    log::info!(
                        "scf: GDM: {MAX_BACKTRACKS} trials rose; the history dropped, the \
                         preconditioned gradient's step"
                    );
                    (self.held, self.oldest, self.backtracks) = (0, 0, 0);
                    self.step(gpu, g)?;
                } else {
                    let (kappa, rest) = self.ring.split_at_mut(vo);
                    let slope = dot(kappa, &rest[..vo]);
                    let t = shortened(rise, slope);
                    log::debug!(
                        "scf: GDM: the trial rose {rise:.3e} against a slope {slope:.3e}; the \
                         step shortened by {t:.3}"
                    );
                    kappa.iter_mut().for_each(|k| *k *= t);
                    let voi = blas_extent("vo", vo)?;
                    let ring = &mut g.rings[self.current];
                    gpu.geam(
                        OP_N,
                        OP_N,
                        voi,
                        1,
                        t,
                        &part(&*ring, 0, vo),
                        voi,
                        0.0,
                        &part(&*ring, 0, vo),
                        voi,
                        &mut g.product,
                        voi,
                    )?;
                    gpu.stream()
                        .copy_device(&mut part_mut(ring, 0, vo), &g.product)?;
                }
                return Ok(Decision::Rejected);
            }
            self.largest_rise = self.largest_rise.max(rise);
            // The trial's ring, with the new pair in the slot it took, is
            // the reference's.
            std::mem::swap(&mut self.ring, &mut self.moved);
            self.current = 1 - self.current;
            let slot = self.next_slot();
            let s = &self.ring[(2 + slot) * vo..(3 + slot) * vo];
            let y = &self.ring[(2 + HISTORY + slot) * vo..(3 + HISTORY + slot) * vo];
            // Curvature: a pair with sᵀy ≤ 0 would make the inverse
            // Hessian indefinite; the history starts again from it.
            if dot(s, y) <= 0.0 {
                log::debug!("scf: GDM: a pair of non-positive curvature; the history dropped");
                (self.held, self.oldest) = (0, 0);
            } else if self.held < HISTORY {
                self.held += 1;
            } else {
                self.oldest = (self.oldest + 1) % HISTORY;
            }
        }
        // The reference's gradient, 4 F_ai, and preconditioner, both sides.
        for (g_ref, &g_new) in self.ring[vo..2 * vo].iter_mut().zip(self.gradient.iter()) {
            *g_ref = 4.0 * g_new;
        }
        self.epsilon_ref.copy_from_slice(&self.epsilon);
        let voi = blas_extent("vo", vo)?;
        let ring = &mut g.rings[self.current];
        gpu.geam(
            OP_N,
            OP_N,
            voi,
            1,
            4.0,
            &g.gradient,
            voi,
            0.0,
            &g.gradient,
            voi,
            &mut part_mut(ring, vo, vo),
            voi,
        )?;
        preconditioner(
            gpu,
            (v, o),
            (&g.epsilon, &g.constants),
            &mut g.precondition,
            &mut g.product,
        )?;
        gpu.stream().copy_device(&mut g.c_ref, &g.c_pc)?;
        self.step(gpu, g)?;
        (self.reference, self.backtracks) = (Some(energy), 0);
        self.accepted += 1;
        Ok(Decision::Accepted)
    }

    /// The next step into the reference's ring's first slot, both sides:
    /// the L-BFGS step `−H g` of the held pairs, capped at
    /// [`MAX_ROTATION`]. The host runs the two-loop recursion over its copy
    /// ([`direction`]), which gives the step as a combination of the
    /// preconditioned gradient and differences and the steps, and caps it
    /// ([`cap`]); gpu0 forms the same combination of its own vectors, each
    /// coefficient a host scalar of a `geam`, through the gradient and
    /// product tenants.
    ///
    /// # Errors
    /// An enqueue's failure.
    fn step(&mut self, gpu: &GpuResources, g: &mut GdmTenants<'_>) -> Status {
        let (v, o) = (self.n - self.o, self.o);
        let vo = v * o;
        let voi = blas_extent("vo", vo)?;
        let (alpha, beta) = direction(
            &mut self.ring,
            v,
            o,
            self.oldest,
            self.held,
            &self.epsilon_ref,
        );
        let t = cap(&mut self.ring, v, o, &mut self.vectors);
        let slot = |j: usize| (self.oldest + j) % HISTORY;
        let GdmTenants {
            rings,
            gradient,
            product,
            precondition,
            ..
        } = g;
        let ring = &mut rings[self.current];
        // q = g − Σ α_j y_j, newest first, between the two tenants.
        let (mut a, mut b) = (gradient, product);
        gpu.stream().copy_device(&mut *a, &part(&*ring, vo, vo))?;
        for j in (0..self.held).rev() {
            let y = part(&*ring, (2 + HISTORY + slot(j)) * vo, vo);
            gpu.geam(
                OP_N, OP_N, voi, 1, 1.0, &*a, voi, -alpha[j], &y, voi, &mut *b, voi,
            )?;
            std::mem::swap(&mut a, &mut b);
        }
        // r = P q, then r + Σ (α_j − β_j) s_j, oldest first.
        gpu.dgmm(LEFT, voi, 1, &*a, voi, &*precondition, &mut *b, voi)?;
        std::mem::swap(&mut a, &mut b);
        for j in 0..self.held {
            let s = part(&*ring, (2 + slot(j)) * vo, vo);
            let c = alpha[j] - beta[j];
            gpu.geam(OP_N, OP_N, voi, 1, 1.0, &*a, voi, c, &s, voi, &mut *b, voi)?;
            std::mem::swap(&mut a, &mut b);
        }
        // κ = −t r.
        gpu.geam(
            OP_N,
            OP_N,
            voi,
            1,
            -t,
            &*a,
            voi,
            0.0,
            &*a,
            voi,
            &mut part_mut(ring, 0, vo),
            voi,
        )
    }
}

/// The L-BFGS step `−H g` into the ring's first slot, `v × o`, from the
/// reference's gradient in its second and the `held` pairs from `oldest`
/// (Nocedal's two-loop recursion), the initial inverse Hessian the
/// diagonal `1 / 4(ε_a − ε_i)` of the reference's orbital energies
/// `epsilon`, 0 at a pair at or under [`DENOMINATOR_FLOOR`], as
/// [`preconditioner`]'s. The recursion's coefficients, `α_j` and `β_j` by
/// pair from the oldest: the step is
/// `−(P (g − Σ α_j y_j) + Σ (α_j − β_j) s_j)`.
pub(super) fn direction(
    ring: &mut [f64],
    v: usize,
    o: usize,
    oldest: usize,
    held: usize,
    epsilon: &[f64],
) -> ([f64; HISTORY], [f64; HISTORY]) {
    let vo = v * o;
    let (head, pairs) = ring.split_at_mut(2 * vo);
    let (q, gradient) = head.split_at_mut(vo);
    let (steps, differences) = pairs.split_at(HISTORY * vo);
    let pair = |j: usize| {
        let slot = (oldest + j) % HISTORY;
        (
            &steps[slot * vo..(slot + 1) * vo],
            &differences[slot * vo..(slot + 1) * vo],
        )
    };
    q.copy_from_slice(gradient);
    let (mut alpha, mut beta) = ([0.0; HISTORY], [0.0; HISTORY]);
    for j in (0..held).rev() {
        let (s, y) = pair(j);
        alpha[j] = dot(s, q) / dot(y, s);
        q.iter_mut().zip(y).for_each(|(q, y)| *q -= alpha[j] * y);
    }
    for i in 0..o {
        for a in 0..v {
            let gap = epsilon[o + a] - epsilon[i];
            q[a + v * i] = if gap > DENOMINATOR_FLOOR {
                q[a + v * i] / (4.0 * gap)
            } else {
                0.0
            };
        }
    }
    for j in 0..held {
        let (s, y) = pair(j);
        beta[j] = dot(y, q) / dot(y, s);
        let c = alpha[j] - beta[j];
        q.iter_mut().zip(s).for_each(|(q, s)| *q += c * s);
    }
    q.iter_mut().for_each(|q| *q = -*q);
    (alpha, beta)
}

/// The ring's first slot, a `v × o` step, scaled to a largest singular
/// value of at most [`MAX_ROTATION`], the value found by a power iteration
/// on κᵀκ through `vectors`, at least `v + o` long. The scale, at most 1.
pub(super) fn cap(ring: &mut [f64], v: usize, o: usize, vectors: &mut [f64]) -> f64 {
    let kappa = &mut ring[..v * o];
    let (x, rest) = vectors.split_at_mut(o);
    let y = &mut rest[..v];
    x.fill(1.0 / (o as f64).sqrt());
    let mut sigma2 = 0.0;
    for _ in 0..100 {
        for (a, y) in y.iter_mut().enumerate() {
            *y = (0..o).map(|i| kappa[a + v * i] * x[i]).sum();
        }
        for (i, x) in x.iter_mut().enumerate() {
            *x = dot(&kappa[v * i..v * (i + 1)], y);
        }
        let norm = dot(x, x).sqrt();
        if norm == 0.0 {
            return 1.0;
        }
        x.iter_mut().for_each(|x| *x /= norm);
        let converged = (norm - sigma2).abs() <= 1e-10 * norm;
        sigma2 = norm;
        if converged {
            break;
        }
    }
    let sigma = sigma2.sqrt();
    if sigma > MAX_ROTATION {
        let t = MAX_ROTATION / sigma;
        kappa.iter_mut().for_each(|k| *k *= t);
        t
    } else {
        1.0
    }
}
