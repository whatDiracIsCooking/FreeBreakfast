//! `fb_mrpt::caspt2::adjoint`'s `xms_adjoint` and `xdw_adjoint` on GPU 0
//! (tier 4; `docs/caspt2_gradient.md`, "The multistate functional", "XMS",
//! "XDW and RMS"), over the multistate goldens' `(h, B)`, the core and the
//! virtuals turned off the canonical point, and seeded orthonormal roots of
//! their roots' spin.
//!
//! - **The bars are E\[W\]'s derivative.** Along a seeded direction of unit
//!   norm in h, in B, in the roots and in the weights, ⟨bars, direction⟩
//!   with Φ's own at z = f̄ added (`nevpt2::zc::adjoint`) is the five-point
//!   difference of the forward within 1e-7 of the largest term
//!   (`docs/caspt2_gradient.md`, "The bars"), at a seeded symmetric W of
//!   trace 1 and at one of trace 0. The reference block's derivative at V
//!   held is the caller's, so the difference is that of
//!   `E[W] − Σ_IJ V_IJ R_IJ`, R each point's own. Unshifted, at a real
//!   shift over three roots, and at an imaginary one with the O 1s frozen;
//!   the gate runs the last two at the first W, along the four directions
//!   at once.
//! - **p_r = ⟨𝒲, γ_r⟩ alone is XMS's derivative in w_r**, 𝒲 Φ's at z = f̄,
//!   each weight by itself, within 1e-8 of the largest: no γ̄_SA beside it
//!   (`docs/caspt2_gradient.md`, "Dynamic weights").
//! - **XDW at ζ = 50 and RMS too**, each state's Φ_I at z = f̄_I added in
//!   its frame, the frames those canonical at the base, held.
//! - **At ζ = 0 and equal weights, in the orbitals as they are, XDW's are
//!   XMS's**, 1e-10 relative.
//! - **The kept spans turn**, XMS's and XDW's: the metrics' cut raised to
//!   [`FLOOR`], where every class but Sijrs drops functions that are not
//!   zero, well clear of the cut on both sides, so s̄ turns with its bases.
//! - **They are linear in W**, 1e-10 relative.
//! - **One root through it is `energy_adjoint`'s**, 1e-12 relative.
//!
//! The roots move as orthonormal vectors of one spin: along `D = D_⊥ + C A`,
//! D_⊥ spin-free operators' image off their span and A antisymmetric, then
//! orthonormalized, whose derivative at the base is D. The step and the
//! solves' stop are `caspt2_energy_adjoint_device`'s, for its reasons. U's
//! columns are signed at each point as the base's.

#![expect(clippy::disallowed_macros, reason = "a test's host arrays")]

use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::StringSet;
use fb_core::primitives::triangle_len;
use fb_core::stencil::FIRST_5;
use fb_core::testing::{Seeded, fast_tests, max_abs_diff, relative_diff};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout as Scratch};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut};
use fb_mrpt::caspt2::adjoint::{
    AverageBars, AverageForward, AverageReversed, AverageWork, Dynamic, DynamicForward, Ends,
    EnergyBars, Forward, Frames, Functional, Point, Seed, XmsEnergy, energy, energy_adjoint,
    xdw_adjoint, xdw_energy, xms_adjoint, xms_energy,
};
use fb_mrpt::caspt2::{Options, Shift};
use fb_mrpt::class::Class;
use fb_mrpt::integrals::TILE_BYTES;
use fb_mrpt::nevpt2::adjoint::Functional as Orbitals;
use fb_mrpt::nevpt2::zc;

use crate::caspt2_adjoint_device::at_raw;
use crate::caspt2_fixture::{Raw, core_and_virtual_turn, device, ledger, manifest_of, read, runs};
use crate::caspt2_sigma_ta_device::{dot, norm};
use crate::common::caspt2_stationarity::conjugated;
use crate::nevpt2_pc_lift_device::excited;

/// The bars against the difference, of the largest term.
const DIFFERENCE: f64 = 1e-7;
/// p_r against the difference in w_r, of the largest p.
const EXPLICIT: f64 = 1e-8;
/// Every solve's stop.
const RESIDUAL: f64 = 1e-13;
/// The step along a direction of unit norm.
const STEP: f64 = 1.0 / 4096.0;
/// The goldens' manifest.
const MULTISTATE: &str = "caspt2_multistate.json";
/// Along h, B, the roots and the weights, each alone.
const EACH: [&[usize]; 4] = [&[0], &[1], &[2], &[3]];
/// Along the four at once.
const TOGETHER: [&[usize]; 1] = [&[0, 1, 2, 3]];
/// The seed of the roots, the directions and the W's.
const SEED: u64 = 7259;

/// The metrics' cut where it drops functions that are not zero, relative to
/// each one's largest eigenvalue.
const FLOOR: f64 = 0.168;

/// Every solve's options, at the metrics' `floor`.
fn options(floor: f64) -> Options {
    Options {
        tolerance: RESIDUAL,
        floor,
        ..Options::default()
    }
}

/// Whose E\[W\].
#[derive(Clone)]
enum Form {
    Xms,
    /// XDW's at ζ, RMS's at infinity, over these frames, one a state
    /// column-major, or each state's canonical one with none.
    Dynamic(f64, Option<Vec<f64>>),
}

/// Where E\[W\] is evaluated.
struct At {
    form: Form,
    raw: Raw,
    weights: Vec<f64>,
    /// The floor of the metrics' cut.
    floor: f64,
}

impl At {
    fn roots(&self) -> usize {
        self.weights.len()
    }

    fn sets(&self) -> [StringSet; 2] {
        let (alpha, beta) = self.raw.electrons;
        [alpha, beta].map(|k| StringSet::new(self.raw.space.counts.act, k).unwrap())
    }

    /// Golden `name`'s `(h, B)` in turned core and virtual orbitals, with
    /// seeded roots of its roots' spin and unequal weights.
    fn seeded(name: &str, form: Form) -> Self {
        let raw = Raw::multistate(MULTISTATE, name);
        let mut raw = raw.turned(&core_and_virtual_turn(&raw.space, SEED));
        let n = raw.energies.len();
        let mut seeded = Seeded::splitmix64(SEED);
        let mut at = Self {
            form,
            weights: vec![0.0; n],
            floor: 0.0,
            raw: raw.root(0),
        };
        let moved = at.excited(&mut seeded, &raw.ci, n);
        raw.ci.iter_mut().zip(&moved).for_each(|(c, d)| *c += d);
        orthonormalize(&mut raw.ci, n);
        at.raw = raw;
        let total = triangle_len(n) as f64;
        at.weights = (0..n).map(|r| (n - r) as f64 / total).collect();
        at
    }

    /// p_r = ⟨𝒲, γ_r⟩ a root, `w_act` [`Held::phi`]'s 𝒲.
    fn explicit(&self, w_act: &[f64]) -> Vec<f64> {
        let (sets, a) = (self.sets(), self.raw.space.counts.act);
        (self.raw.ci.chunks(self.raw.ci.len() / self.roots()))
            .map(|c| dot(c, &excited((&sets[0], &sets[1]), a, w_act, c)))
            .collect()
    }

    /// `(K₁ K₂ + K₃) c` of each of the `n` vectors of `c`, a seeded
    /// spin-free K each.
    fn excited(&self, seeded: &mut Seeded, c: &[f64], n: usize) -> Vec<f64> {
        let (sets, a) = (self.sets(), self.raw.space.counts.act);
        let mut apply = |c: &[f64]| {
            let x: Vec<f64> = seeded.uniform(a * a).iter().map(|x| x - 0.5).collect();
            excited((&sets[0], &sets[1]), a, &x, c)
        };
        (c.chunks(c.len() / n))
            .flat_map(|c| {
                let once = apply(c);
                let mut out = apply(&once);
                out.iter_mut().zip(apply(c)).for_each(|(x, y)| *x += y);
                out
            })
            .collect()
    }

    /// Moved by `t` along `d`'s h (0), B (1), roots (2) and weights (3), those of
    /// `which`.
    fn moved(&self, d: &[Vec<f64>; 4], which: &[usize], t: f64) -> Self {
        let mut to = Self {
            form: self.form.clone(),
            raw: Raw {
                h: self.raw.h.clone(),
                b: self.raw.b.clone(),
                ci: self.raw.ci.clone(),
                energies: self.raw.energies.clone(),
                ..self.raw
            },
            weights: self.weights.clone(),
            floor: self.floor,
        };
        let n = to.roots();
        let onto = [
            &mut to.raw.h,
            &mut to.raw.b,
            &mut to.raw.ci,
            &mut to.weights,
        ];
        for (k, x) in onto
            .into_iter()
            .enumerate()
            .filter(|(k, _)| which.contains(k))
        {
            x.iter_mut().zip(&d[k]).for_each(|(x, d)| *x += t * d);
        }
        orthonormalize(&mut to.raw.ci, n);
        to
    }

    /// A direction of unit norm in h, B, the roots (the module's D) and the
    /// weights each.
    fn directions(&self) -> [Vec<f64>; 4] {
        let (raw, n) = (&self.raw, self.roots());
        let (m, q) = (raw.space.n_mo(), raw.space.counts.aux);
        let mut seeded = Seeded::splitmix64(SEED + 1);
        let h = seeded.symmetric(m);
        let mut b = vec![0.0; raw.b.len()];
        for at in 0..q {
            for (k, x) in seeded.symmetric(m).into_iter().enumerate() {
                b[k * q + at] = x;
            }
        }
        let rows = raw.ci.len() / n;
        let mut c = self.excited(&mut seeded, &raw.ci, n);
        let a = seeded.antisymmetric(n);
        for (s, d) in c.chunks_mut(rows).enumerate() {
            for (r, root) in raw.ci.chunks(rows).enumerate() {
                let share = a[r * n + s] - dot(root, d);
                d.iter_mut().zip(root).for_each(|(d, c)| *d += share * c);
            }
        }
        let w = seeded.uniform(n);
        [h, b, c, w].map(|x| {
            let size = norm(&x);
            x.iter().map(|x| x / size).collect()
        })
    }
}

/// The `n` vectors of `c` orthonormalized, each against those before it.
fn orthonormalize(c: &mut [f64], n: usize) {
    let rows = c.len() / n;
    for r in 0..n {
        let (done, rest) = c.split_at_mut(r * rows);
        let own = &mut rest[..rows];
        for before in done.chunks(rows) {
            let share = dot(before, own);
            (own.iter_mut().zip(before)).for_each(|(x, y)| *x -= share * y);
        }
        let size = norm(own);
        own.iter_mut().for_each(|x| *x /= size);
    }
}

/// A seeded symmetric W, `n²`, of trace `trace`.
fn weighting(seeded: &mut Seeded, n: usize, trace: f64) -> Vec<f64> {
    let mut w = seeded.symmetric(n);
    let own: f64 = w.iter().step_by(n + 1).sum();
    let shift = (trace - own) / n as f64;
    w.iter_mut().step_by(n + 1).for_each(|x| *x += shift);
    w
}

/// E\[W\] at `at`, with ω, none XMS's, and the arrays on the card, handed
/// to `then`.
fn forward<T>(
    gpu: &GpuResources,
    at: &At,
    shift: Shift,
    then: impl FnOnce(&Budget<'_>, &Functional, &Point<'_>, (&Forwarded, &mut DeviceBuf<f64>)) -> T,
) -> T {
    let ledger = ledger();
    let budget = &ledger.budget("t");
    at_raw(budget, gpu, &at.raw, shift, |f, point| {
        let n = at.roots();
        let n_det = point.vectors.len() / n;
        // XDW's cover XMS's.
        let (len, pinned) = (f.xdw_scratch(n, n_det, n_det, |k| gpu.syevd_lwork(k))).unwrap();
        let mut arrays = budget.device::<f64>(0, f.xdw_arrays_len(n, n_det));
        let ends = Ends {
            host: &mut Some(budget.pinned::<f64>(0, pinned)),
            host_info: &mut Some(budget.pinned::<i32>(0, 2)),
            scratch: &mut budget.device::<f64>(0, len),
            info: &mut budget.device::<i32>(0, 2),
        };
        let (w, options) = (&at.weights, options(at.floor));
        let (omega, energy) = match &at.form {
            Form::Xms => {
                let got = xms_energy(gpu, f, point, w, &options, &mut arrays, ends);
                (Vec::new(), got.unwrap())
            }
            Form::Dynamic(zeta, frames) => {
                let given = (frames.as_ref()).map(|r| device(budget, gpu.stream(), r));
                let form = Dynamic {
                    weights: w,
                    zeta: *zeta,
                    frames: (given.as_ref())
                        .map_or(Frames::Canonical, |r| Frames::Fixed(part(r, 0, r.len()))),
                };
                xdw_energy(gpu, f, point, form, &options, &mut arrays, ends).unwrap()
            }
        };
        then(
            budget,
            f,
            point,
            (&Forwarded { omega, energy }, &mut arrays),
        )
    })
}

/// What the forward returned.
struct Forwarded {
    omega: Vec<f64>,
    energy: XmsEnergy,
}

/// E\[W\]'s bars on h, B and the roots, its f̄ and what the reverse
/// reports.
struct Got {
    bars: [Vec<f64>; 3],
    fock: Vec<f64>,
    of: AverageReversed,
}

/// Where the bars are taken, and the sigma they are taken over.
struct Held<'a, 'b> {
    budget: &'a Budget<'a>,
    gpu: &'a GpuResources,
    f: &'a Functional,
    at: &'a Point<'a>,
    weights: &'a [f64],
    floor: f64,
    sigma: Sigma<'b>,
    form: &'a Form,
    /// The reverse's device and pinned doubles.
    adjoint: (usize, usize),
    /// Φ's shape, and its adjoint's device, pinned and host doubles.
    phi: (Orbitals, (usize, usize, usize)),
}

impl Held<'_, '_> {
    fn zeros(&self, len: usize) -> DeviceBuf<f64> {
        device(self.budget, self.gpu.stream(), &vec![0.0; len])
    }

    fn read(&self, x: &impl DeviceSlice<f64>) -> Vec<f64> {
        read(self.budget, self.gpu.stream(), x)
    }

    /// The reverse's at `w`, with XDW's and RMS's Φ_I at z = f̄_I.
    fn bars(&mut self, got: &Forwarded, arrays: &mut DeviceBuf<f64>, w: &[f64]) -> Got {
        let at = self.at;
        let (mm, all, ci) = (at.h.len(), at.b.len(), at.vectors.len());
        let [mut h, mut lambda, mut fock, mut vectors] = [mm, all, mm, ci].map(|k| self.zeros(k));
        let (len, pinned) = self.adjoint;
        let mut onto = AverageBars {
            h: part_mut(&mut h, 0, mm),
            lambda: part_mut(&mut lambda, 0, all),
            fock: part_mut(&mut fock, 0, mm),
            vectors: part_mut(&mut vectors, 0, ci),
        };
        let work = AverageWork {
            arrays,
            sigma: &mut self.sigma,
            host: &mut Some(self.budget.pinned::<f64>(0, pinned)),
            scratch: &mut self.budget.device::<f64>(0, len),
        };
        let (gpu, functional, energy) = (self.gpu, self.f, &got.energy);
        let options = options(self.floor);
        let of = match self.form {
            Form::Xms => {
                let state = AverageForward { at, energy };
                xms_adjoint(gpu, functional, &state, w, &options, &mut onto, work)
            }
            Form::Dynamic(zeta, _) => {
                let state = DynamicForward {
                    functional,
                    at,
                    zeta: *zeta,
                    omega: &got.omega,
                    energy,
                };
                let (budget, (orbitals, (.., work_len))) = (self.budget, self.phi);
                xdw_adjoint(gpu, &state, w, &options, &mut onto, work, |mut of| {
                    let len = functional.space.counts.act.pow(2);
                    let mut w_act = device(budget, gpu.stream(), &vec![0.0; len]);
                    zc::adjoint(
                        gpu,
                        &orbitals,
                        (of.at.h, of.at.b),
                        (of.sigma, (of.at.alpha, of.at.beta)),
                        (of.weights, of.at.vectors),
                        part(&of.bars.fock, 0, of.bars.fock.len()),
                        (
                            &mut of.bars.h,
                            &mut of.bars.lambda,
                            &mut of.bars.vectors,
                            &mut w_act,
                        ),
                        (of.host, &mut vec![0.0; work_len]),
                        &mut of.scratch,
                    )?;
                    Ok(read(budget, gpu.stream(), &w_act))
                })
            }
        }
        .unwrap();
        Got {
            bars: [&h, &lambda, &vectors].map(|x| self.read(x)),
            fock: self.read(&fock),
            of,
        }
    }

    /// Φ's bars at z = `fock` and the average's γ, added to `bars`'; and
    /// its 𝒲.
    fn phi(&mut self, fock: &[f64], bars: &mut [Vec<f64>; 3]) -> Vec<f64> {
        let (at, space) = (self.at, self.f.space);
        let (orbitals, (len, pinned, work)) = self.phi;
        let z = device(self.budget, self.gpu.stream(), fock);
        let lens = [at.h.len(), at.b.len(), at.vectors.len()];
        let [mut h, mut lambda, mut vectors] = lens.map(|k| self.zeros(k));
        let mut w_act = self.zeros(space.counts.act.pow(2));
        zc::adjoint(
            self.gpu,
            &orbitals,
            (at.h, at.b),
            (&mut self.sigma, (at.alpha, at.beta)),
            (self.weights, at.vectors),
            part(&z, 0, z.len()),
            (&mut h, &mut lambda, &mut vectors, &mut w_act),
            (
                &mut Some(self.budget.pinned::<f64>(0, pinned)),
                &mut vec![0.0; work],
            ),
            &mut self.budget.device::<f64>(0, len),
        )
        .unwrap();
        for (bar, share) in bars.iter_mut().zip([&h, &lambda, &vectors]) {
            (bar.iter_mut().zip(self.read(share))).for_each(|(x, y)| *x += y);
        }
        self.read(&w_act)
    }
}

/// `call` where the forward stands at `at`.
fn over<T>(
    gpu: &GpuResources,
    at: &At,
    shift: Shift,
    call: impl FnOnce(&mut Held<'_, '_>, &Forwarded, &mut DeviceBuf<f64>) -> T,
) -> T {
    let sets = at.sets();
    let mut tables = Scratch::new();
    let spans = SigmaSpans::new(&mut tables, &sets[0], &sets[1]).unwrap();
    let (space, n) = (at.raw.space, at.roots());
    let n_det = at.raw.ci.len() / n;
    let f = Functional { space, shift };
    let orbitals = Orbitals {
        counts: space.counts,
        frozen: space.frozen,
        electrons: at.raw.electrons.0 + at.raw.electrons.1,
        tile_bytes: TILE_BYTES,
    };
    let phi = (orbitals, zc::adjoint_scratch(&orbitals, n, &spans));
    let own = [phi.1.0, phi.1.1];
    let adjoint = match at.form {
        Form::Xms => f.xms_adjoint_scratch(n, n_det, n_det, &spans),
        Form::Dynamic(..) => f.xdw_adjoint_scratch(n, n_det, n_det, &spans, own),
    }
    .unwrap();
    let held = ledger();
    held.budget("tables")
        .scratch(0, Kind::Device, tables.bytes());
    held.finish(&["tables"], &[vec![]]).unwrap();
    let lease = held.lease("tables");
    let sigma = spans.carve(&lease, 0);
    forward(gpu, at, shift, |budget, f, point, (got, arrays)| {
        let mut held = Held {
            budget,
            gpu,
            f,
            at: point,
            weights: &at.weights,
            form: &at.form,
            floor: at.floor,
            sigma,
            adjoint,
            phi,
        };
        call(&mut held, got, arrays)
    })
}

/// E\[W\] − Σ V R at `at` for each `(W, V)` of `of`, W's signs carried from
/// the base's U, `u`.
///
/// It is `Σ W C + Σ (U W Uᵀ − V) R`, and R's mean, taken off, is no part of
/// it, U W Uᵀ − V being of trace 0: so no digit goes to the reference's own
/// energy.
fn values<const N: usize>(
    gpu: &GpuResources,
    at: &At,
    shift: Shift,
    u: &[f64],
    of: [(&[f64], &[f64]); N],
) -> [f64; N] {
    forward(gpu, at, shift, |_, _, _, (Forwarded { energy, .. }, _)| {
        let n = at.roots();
        let sign = |i: usize| -> f64 {
            let along: f64 = (0..n)
                .map(|j| u[j * n + i] * energy.rotation[j * n + i])
                .sum();
            assert!(along.abs() > 0.9, "U's column {i} moved by a step");
            along.signum()
        };
        let mut r = conjugated(&energy.rotation, &energy.heff.reference);
        let mean = r.iter().step_by(n + 1).sum::<f64>() / n as f64;
        r.iter_mut().step_by(n + 1).for_each(|x| *x -= mean);
        of.map(|(w, v)| {
            let w: Vec<f64> = (0..n * n)
                .map(|ij| sign(ij / n) * w[ij] * sign(ij % n))
                .collect();
            let c = (energy.unsymmetrized.iter()).zip(&energy.heff.reference);
            let couplings: f64 = w.iter().zip(c).map(|(w, (h, r))| w * (h - r)).sum();
            let there = conjugated(&energy.rotation, &w);
            let turned: f64 = (there.iter().zip(v).zip(&r))
                .map(|((t, v), r)| (t - v) * r)
                .sum();
            couplings + turned
        })
    })
}

/// The bars at golden `name`'s seeded point and the shift `key` against
/// the difference, at a seeded W of each of `traces`, along the
/// sums `along` of the directions in h, B, the roots and the weights.
fn are_the_derivative<const N: usize>(
    form: Form,
    name: &str,
    key: &str,
    traces: [f64; N],
    along: &[&[usize]],
) {
    hold_at(At::seeded(name, form), name, key, traces, along);
}

/// [`are_the_derivative`] at `at`, a point of golden `name`.
fn hold_at<const N: usize>(
    mut at: At,
    name: &str,
    key: &str,
    traces: [f64; N],
    along: &[&[usize]],
) {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    fb_ci::check_library().unwrap();
    let floor = at.floor;
    let (n, frozen, m) = (at.roots(), at.raw.space.frozen, at.raw.space.n_mo());
    let record = &manifest_of(MULTISTATE)["cases"][name];
    let (_, shift, _) = (runs(record).into_iter())
        .find(|(k, ..)| *k == key)
        .unwrap();
    let mut seeded = Seeded::splitmix64(SEED + 2);
    let ws = traces.map(|trace| weighting(&mut seeded, n, trace));
    let d = at.directions();

    let (u, frames, got) = over(&gpu, &at, shift, |held, forwarded, arrays| {
        let Forwarded { omega, energy } = forwarded;
        println!(
            "{name} {key}: phi {:?}, U {:?}, omega {omega:?}",
            energy.model, energy.rotation
        );
        // The states' frames, which the displaced points hold.
        let frames = part(
            arrays,
            held.f.xms_arrays_len(n, at.raw.ci.len() / n),
            n * m * m,
        );
        let frames = held.read(&frames);
        let mut clear = true;
        for s in energy.states.iter().flat_map(|s| &s.classes) {
            let turns = floor > 0.0 && s.class != Class::Sijrs;
            assert_eq!(s.span.is_some(), turns, "{:?}: a mode is dropped", s.class);
            let Some(span) = &s.span else { continue };
            let (below, above) = span.sigma.split_at(span.dropped);
            let gap = [below[below.len() - 1], above[0]].map(|x| x / above[above.len() - 1]);
            println!(
                "{:?}: {:.4} below the cut, {:.4} above",
                s.class, gap[0], gap[1]
            );
            // Some 40 steps, a metric moving by a few of them at the most.
            clear &= gap[0] < floor - 0.01 && gap[1] > floor + 0.01;
        }
        assert!(clear, "every eigenvalue is clear of the cut");
        let got = ws.each_ref().map(|w| {
            let mut got = held.bars(forwarded, arrays, w);
            for (pq, x) in got.fock.iter().enumerate() {
                let (p, q) = (pq / m, pq % m);
                assert!(p.min(q) >= frozen || *x == 0.0, "{name}: f̄'s frozen rows");
                assert_eq!(*x, got.fock[q * m + p], "{name}: f̄ is symmetric");
            }
            // H̄ is in V where ω moves, and has no trace.
            let mix = max_abs_diff(&got.of.mix, &conjugated(&energy.rotation, w));
            let moves = matches!(at.form, Form::Dynamic(zeta, _) if zeta.is_finite());
            println!("{name} {key}: V is off U W Uᵀ by {mix:.1e}");
            assert!(moves || mix <= 1e-14, "{name}: V is U W Uᵀ, off by {mix:e}");
            assert!(!moves || mix > 1e-6, "{name}: H̄ is of no size, {mix:e}");
            let [own, want] = [&got.of.mix, w].map(|x| x.iter().step_by(n + 1).sum::<f64>());
            assert!(
                (own - want).abs() <= 1e-12,
                "{name}: tr V is {own}, not {want}"
            );
            let phi = held.phi(&got.fock, &mut got.bars);
            let p = at.explicit(&phi);
            let of = [0, 1, 2].map(|k| dot(&got.bars[k], &d[k]));
            ([of[0], of[1], of[2], dot(&p, &d[3])], got.of)
        });
        (energy.rotation.clone(), frames, got)
    });
    if let Form::Dynamic(_, held) = &mut at.form {
        *held = Some(frames);
    }
    let of = std::array::from_fn::<_, N, _>(|k| (ws[k].as_slice(), got[k].1.mix.as_slice()));
    for which in along {
        let want = FIRST_5.accumulate(STEP, |k| {
            values(
                &gpu,
                &at.moved(&d, which, f64::from(k) * STEP),
                shift,
                &u,
                of,
            )
        });
        for (trace, ((terms, _), want)) in traces.iter().zip(got.iter().zip(want)) {
            let largest = terms.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
            let got: f64 = which.iter().map(|&k| terms[k]).sum();
            let miss = (got - want).abs() / largest;
            let what: Vec<&str> = (which.iter())
                .map(|&k| ["h", "B", "the roots", "the weights"][k])
                .collect();
            println!(
                "{name} {key}, tr W = {trace}: along {what:?} {got:.6e} of {largest:.1e}, {miss:.1e}"
            );
            assert!(
                miss <= DIFFERENCE,
                "{name} {key}, tr W = {trace}: along {what:?} {got} is off the difference {want} \
                 by {miss:e}"
            );
        }
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_bars_and_phi_are_the_derivative_over_three_roots() {
    are_the_derivative(Form::Xms, "lih_631g_cas22_sa3", "real", [1.0], &TOGETHER);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_bars_and_phi_are_the_derivative_frozen() {
    are_the_derivative(
        Form::Xms,
        "h2o_skew_631g_cas44_sa2_fc",
        "imaginary",
        [1.0],
        &TOGETHER,
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_bar_and_phi_are_the_derivative_unshifted() {
    if fast_tests() {
        return;
    }
    are_the_derivative(
        Form::Xms,
        "h2o_skew_631g_cas44_sa2",
        "none",
        [1.0, 0.0],
        &EACH,
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_bar_and_phi_are_the_derivative_over_three_roots() {
    if fast_tests() {
        return;
    }
    are_the_derivative(Form::Xms, "lih_631g_cas22_sa3", "real", [1.0, 0.0], &EACH);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_bar_and_phi_are_the_derivative_frozen() {
    if fast_tests() {
        return;
    }
    are_the_derivative(
        Form::Xms,
        "h2o_skew_631g_cas44_sa2_fc",
        "imaginary",
        [1.0, 0.0],
        &EACH,
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn xdws_bars_and_phis_are_the_derivative() {
    are_the_derivative(
        Form::Dynamic(50.0, None),
        "lih_631g_cas22_sa3",
        "real",
        [1.0],
        &TOGETHER,
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn rms_bars_and_phis_are_the_derivative() {
    are_the_derivative(
        Form::Dynamic(f64::INFINITY, None),
        "lih_631g_cas22_sa3",
        "none",
        [1.0],
        &TOGETHER,
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_xdw_bar_and_phi_are_the_derivative() {
    if fast_tests() {
        return;
    }
    are_the_derivative(
        Form::Dynamic(50.0, None),
        "lih_631g_cas22_sa3",
        "real",
        [1.0, 0.0],
        &EACH,
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_xdw_bar_and_phi_are_the_derivative_frozen() {
    if fast_tests() {
        return;
    }
    are_the_derivative(
        Form::Dynamic(50.0, None),
        "h2o_skew_631g_cas44_sa2_fc",
        "imaginary",
        [1.0, 0.0],
        &EACH,
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_rms_bar_and_phi_are_the_derivative() {
    if fast_tests() {
        return;
    }
    are_the_derivative(
        Form::Dynamic(f64::INFINITY, None),
        "lih_631g_cas22_sa3",
        "none",
        [1.0, 0.0],
        &EACH,
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_rms_bar_and_phi_are_the_derivative_frozen() {
    if fast_tests() {
        return;
    }
    are_the_derivative(
        Form::Dynamic(f64::INFINITY, None),
        "h2o_skew_631g_cas44_sa2_fc",
        "imaginary",
        [1.0, 0.0],
        &EACH,
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_zeta_zero_and_equal_weights_xdws_bars_are_xmss() {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    fb_ci::check_library().unwrap();
    let mut at = At::seeded("lih_631g_cas22_sa3", Form::Xms);
    let (n, m) = (at.roots(), at.raw.space.n_mo());
    at.weights = vec![1.0 / n as f64; n];
    let w = weighting(&mut Seeded::splitmix64(SEED + 4), n, 1.0);
    let shift = Shift::new(0.0, 0.2).unwrap();
    let identity: Vec<f64> = (0..n * m * m)
        .map(|k| f64::from(u8::from(k % (m * m) % (m + 1) == 0)))
        .collect();
    let [want, got] = [Form::Xms, Form::Dynamic(0.0, Some(identity))].map(|form| {
        at.form = form;
        over(&gpu, &at, shift, |held, forwarded, arrays| {
            let mut got = held.bars(forwarded, arrays, &w);
            held.phi(&got.fock, &mut got.bars);
            let [h, lambda, vectors] = got.bars;
            [h, lambda, vectors, got.of.mix]
        })
    });
    for (k, what) in ["h", "B", "the roots", "V"].into_iter().enumerate() {
        let miss = relative_diff(&got[k], &want[k]);
        println!("{what}: {miss:.1e}");
        assert!(miss <= 1e-10, "{what}'s bar is off XMS's by {miss:e}");
    }
}

/// The bars of `form` at [`FLOOR`] against the difference, along the four
/// directions at once.
fn hold_at_the_floor(form: Form) {
    let name = "h2o_skew_631g_cas44_sa2_fc";
    let at = At {
        floor: FLOOR,
        ..At::seeded(name, form)
    };
    hold_at(at, name, "imaginary", [1.0], &TOGETHER);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_kept_spans_turn_is_in_the_bars() {
    hold_at_the_floor(Form::Xms);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_kept_spans_turn_is_in_xdws_bars() {
    hold_at_the_floor(Form::Dynamic(50.0, None));
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_explicit_derivative_in_each_weight_is_w_over_gamma_r_alone() {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    fb_ci::check_library().unwrap();
    let at = At::seeded("lih_631g_cas22_sa3", Form::Xms);
    let n = at.roots();
    let w = weighting(&mut Seeded::splitmix64(SEED + 5), n, 1.0);
    let shift = Shift::new(0.0, 0.2).unwrap();
    let (u, v, p) = over(&gpu, &at, shift, |held, forwarded, arrays| {
        let mut got = held.bars(forwarded, arrays, &w);
        let w_act = held.phi(&got.fock, &mut got.bars);
        let p = at.explicit(&w_act);
        (forwarded.energy.rotation.clone(), got.of.mix, p)
    });
    let largest = p.iter().fold(0.0_f64, |most, p| most.max(p.abs()));
    for (r, p) in p.iter().enumerate() {
        let mut alone = vec![0.0; n];
        alone[r] = 1.0;
        let d = [Vec::new(), Vec::new(), Vec::new(), alone];
        let want = FIRST_5.accumulate(STEP, |k| {
            let moved = at.moved(&d, &[3], f64::from(k) * STEP);
            values(&gpu, &moved, shift, &u, [(&w, &v)])
        })[0];
        let miss = (p - want).abs() / largest;
        println!("root {r}: p {p:.9e} against {want:.9e}, {miss:.1e} of {largest:.1e}");
        assert!(
            miss <= EXPLICIT,
            "root {r}: p is {p}, off the difference {want} by {miss:e} of the largest"
        );
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_bars_are_linear_in_w() {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    fb_ci::check_library().unwrap();
    let at = At::seeded("lih_631g_cas22_sa3", Form::Xms);
    let mut seeded = Seeded::splitmix64(SEED + 3);
    let [one, two] = [1.0, 0.0].map(|trace| weighting(&mut seeded, at.roots(), trace));
    let sum: Vec<f64> = one.iter().zip(&two).map(|(x, y)| x + y).collect();
    let shift = Shift::new(0.0, 0.2).unwrap();
    let got = over(&gpu, &at, shift, |held, energy, arrays| {
        [&one, &two, &sum].map(|w| {
            let got = held.bars(energy, arrays, w);
            let [h, lambda, vectors] = got.bars;
            [h, lambda, vectors, got.fock, got.of.mix]
        })
    });
    for (k, what) in ["h", "B", "the roots", "f", "V"].into_iter().enumerate() {
        let want: Vec<f64> = (got[0][k].iter().zip(&got[1][k]))
            .map(|(x, y)| x + y)
            .collect();
        let miss = relative_diff(&got[2][k], &want);
        println!("{what}: {miss:.1e}");
        assert!(miss <= 1e-10, "{what}'s bar is not linear in W, {miss:e}");
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn one_root_through_it_is_energy_adjoints() {
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    fb_ci::check_library().unwrap();
    let seeded = At::seeded("lih_631g_cas22_sa3", Form::Xms);
    let at = At {
        form: Form::Xms,
        raw: seeded.raw.root(0),
        weights: vec![1.0],
        floor: 0.0,
    };
    let shift = Shift::new(0.0, 0.2).unwrap();
    let [got, want] = over(&gpu, &at, shift, |held, energy, arrays| {
        let got = held.bars(energy, arrays, &[1.0]);
        let [h, lambda, vectors] = got.bars;
        [[h, lambda, vectors, got.fock], alone(held)]
    });
    for (k, what) in ["h", "B", "the root", "f"].into_iter().enumerate() {
        let miss = relative_diff(&got[k], &want[k]);
        println!("{what}: {miss:.1e}");
        assert!(
            miss <= 1e-12,
            "{what}'s bar is off energy_adjoint's by {miss:e}"
        );
    }
}

/// `energy_adjoint`'s bars on h, B, c and f of E2 at `held`'s one root.
fn alone(held: &Held<'_, '_>) -> [Vec<f64>; 4] {
    let (budget, gpu, f, at) = (held.budget, held.gpu, held.f, held.at);
    let n_det = at.vectors.len();
    let (len, pinned) = (f.energy_scratch(n_det, n_det, |k| gpu.syevd_lwork(k))).unwrap();
    let mut arrays = budget.device::<f64>(0, f.arrays_len());
    let ends = Ends {
        host: &mut Some(budget.pinned::<f64>(0, pinned)),
        host_info: &mut Some(budget.pinned::<i32>(0, 1)),
        scratch: &mut budget.device::<f64>(0, len),
        info: &mut budget.device::<i32>(0, 1),
    };
    let (solution, built) = energy(gpu, f, at, &options(held.floor), &mut arrays, ends).unwrap();
    let (mm, all) = (at.h.len(), at.b.len());
    let [mut h, mut lambda, mut fock, mut vector] = [mm, all, mm, n_det].map(|k| held.zeros(k));
    let (len, pinned) = f.energy_adjoint_scratch(n_det, n_det).unwrap();
    energy_adjoint(
        gpu,
        &Forward {
            at,
            built: &built,
            solution: &solution,
        },
        &Seed::default(),
        &options(held.floor),
        &mut EnergyBars {
            h: part_mut(&mut h, 0, mm),
            lambda: part_mut(&mut lambda, 0, all),
            fock: part_mut(&mut fock, 0, mm),
            vector: part_mut(&mut vector, 0, n_det),
        },
        &mut Some(budget.pinned::<f64>(0, pinned)),
        &mut budget.device::<f64>(0, len),
    )
    .unwrap();
    [&h, &lambda, &vector, &fock].map(|x| held.read(x))
}
