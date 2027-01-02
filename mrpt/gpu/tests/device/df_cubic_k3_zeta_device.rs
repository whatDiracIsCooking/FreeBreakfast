//! `fb_mcscf::df_cubic::k3_average` with ζ (tier 4;
//! `docs/nevpt2_cubic.md`, "A QD state", "The bars"): the skeleton step's
//! k = 3 at a QD Lagrangian's relaxed density at equal weights, where ζ's
//! T = Σ ζ_sr ⟨c_s|H|c_r⟩ is part of it, at the harness's equal-weight
//! point, SC and PC.
//!
//! - **The committed rows**: `k3_averaged` at ρ = diag W^P's density and
//!   `k3_average`'s z and ζ, along the straight set's five triples,
//!   against `qd_equal_skeleton_relaxed_<sc|pc>` within each row's bar,
//!   as `the_librarys_k3_at_ns_adjoint_is_the_committed_rows_at_both_qd_points`
//!   holds N's. The control, ζ left out, misses its worst row by more
//!   than ten bars.
//! - **A seeded ζ of order 1**: the transition's γ, Γ and F\[I^(x)\]
//!   against `z_c`'s own at weights no two of them equal, with Θ_sr =
//!   ζ_sr / 2 (w_r − w_s) and every other multiplier zero, where the Θ
//!   term is T: the same densities by another path, within 1e-11 of the
//!   largest element.
//!
//! ρ's own densities and F\[I^(x)\] are `k3_average`'s at ρ in the
//! weights' place, z zero.
//!
//! Slow (`docs/testing.md`, "Slow cases").

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use common::nevpt2_cubic::qd::body_functional::contract;
use common::nevpt2_cubic::qd::point::{Point, UNEQUAL};
use common::nevpt2_cubic::qd::skeleton::TRIPLES;
use common::nevpt2_cubic::qd::straight::directions;
use common::nevpt2_cubic::read_in;
use common::nevpt2_cubic::total::Reference;
use common::nevpt2_water::{self as water, Contraction, EriS, Run, Shared};
use common::pass::upload;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::max_abs;
use fb_core::testing::{Seeded, max_abs_diff};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::df_cubic::{
    K3Average, K3AverageInputs, K3AverageInto, K3AverageSpans, K3Inputs, K3Spans, k3_average,
    k3_averaged, k3_least,
};
use fb_mcscf::df_hessian::FirstDerivatives;
use fb_mcscf::zvector::rotating_pairs;

use crate::common;

/// The transition's agreement between its two paths, of its largest
/// element: a few hundred terms' rounding of order-1 vectors.
const SAME: f64 = 1e-11;

/// What a plan takes: C and the roots, ρ, the weights and the
/// multipliers.
#[derive(Clone)]
struct Extra {
    c: Vec<f64>,
    roots: Vec<f64>,
    rho: Vec<f64>,
    weights: Vec<f64>,
    z: Vec<f64>,
    zeta: Vec<f64>,
    pool: Arc<HostPool>,
}

/// The two string sets' device spans.
type Sets = (Span<u64>, Span<u64>);

/// One `k3_average`'s host ends.
struct Form {
    average: (Vec<f64>, Vec<f64>),
    transition: [Vec<f64>; 3],
    fock_x: (Vec<f64>, Vec<f64>),
}

struct ProbeOutput {
    spans: Option<([K3AverageSpans; 2], K3Spans, Sets)>,
    /// C, h_AO, the metric and the roots, and K.
    inputs: [DeviceBuf<f64>; 4],
    kappa: DeviceBuf<f64>,
    staging: Option<PinnedBuf<f64>>,
    strings: Option<PinnedBuf<u64>>,
    transition: [Vec<f64>; 3],
    phi: Vec<f64>,
}

/// The host's first derivatives over every atom.
struct Built<'a>(&'a Shared<Extra>);

impl FirstDerivatives for Built<'_> {
    fn metric_and_overlap(&self, m1: &mut [f64], s_x: &mut [f64]) {
        let atoms = 0..self.0.water.molecule.natoms() as usize;
        metric_derivative_into(&self.0.aux, m1);
        overlap_derivative_into(&self.0.basis, atoms, s_x);
    }

    fn core(&self, atoms: &Range<usize>, hx: &mut [f64], vx: &mut [f64]) {
        let s = self.0;
        kinetic_derivative_into(&s.basis, atoms.clone(), hx);
        let charges = point_charges(&s.water.molecule);
        potential_en_derivative_into(&s.basis, &charges, atoms.clone(), vx);
        hx.iter_mut().zip(vx.iter()).for_each(|(t, v)| *t += v);
    }
}

/// `k3_average` at ρ and at the weights, then `k3_averaged`.
#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Extra>> for Probe {
    const NAME: &'static str = "k3_zeta";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Extra>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Extra>) -> Placement {
        Placement::AllGpus
    }

    fn demands(
        s: &Shared<Extra>,
        gpus: usize,
        on: &mut Demands<'_, Run<ProbeOutput, Extra>, Self>,
    ) {
        let w = &s.water;
        let (device, pinned) = k3_least(&s.dims, &s.aux, (w.n_mo, w.n_core, w.n_act), gpus.max(1));
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Extra>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (w, e) = (&s.water, &s.extra);
        let (n, q, m) = (s.dims.n_ao, s.dims.n_aux, w.n_mo);
        let (a, n_atom) = (w.n_act, w.molecule.natoms() as usize);
        let orbitals = (m, w.n_core, a);
        let sets = (s.alpha.clone(), s.beta.clone());
        let at = (&s.dims, n_atom);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let k3 = K3Spans::averaged((&mut device, &mut pinned), at, orbitals, &sets, n_atom)?;
        let mut average = |weights: &[f64]| {
            K3AverageSpans::new(
                (&mut device, &mut pinned),
                at,
                orbitals,
                &sets,
                weights,
                n_atom,
            )
        };
        let forms = [average(&e.rho)?, average(&e.weights)?];
        let strings = (
            device.span(DeviceStringSet::staging_len(&sets.0)),
            device.span(DeviceStringSet::staging_len(&sets.1)),
        );
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let (device, pinned) = k3.others();
        for gpu in 1..budget.gpus() {
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        common::lock_eri_and_every_gpu(budget);
        let sizes = [n * m, n * n, q * q, e.roots.len()];
        let staging =
            DeviceStringSet::staging_len(&sets.0).max(DeviceStringSet::staging_len(&sets.1));
        Ok(ProbeOutput {
            spans: Some((forms, k3, strings)),
            inputs: sizes.map(|l| budget.device(0, l)),
            kappa: budget.device(0, m * m),
            staging: Some(budget.pinned(0, sizes.into_iter().fold(0, usize::max))),
            strings: Some(budget.pinned(0, staging)),
            transition: [const { Vec::new() }; 3],
            phi: vec![0.0; (3 * n_atom).pow(3)],
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the probe's calls of each form in the order its buffers are written"
    )]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Extra>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let (w, e) = (&s.water, &s.extra);
        let (n, q, m, a) = (s.dims.n_ao, s.dims.n_aux, w.n_mo, w.n_act);
        let n3 = 3 * w.molecule.natoms() as usize;
        for (from, to) in [&e.c, &w.h, &s.metric, &e.roots]
            .into_iter()
            .zip(&mut out.inputs)
        {
            upload(held, &mut out.staging, from, to)?;
        }
        let (forms, k3, sets) = out.spans.take().expect("laid out once");
        let mut on = (
            DeviceStringSet::new(lease.device(0, sets.0), &s.alpha),
            DeviceStringSet::new(lease.device(0, sets.1), &s.beta),
        );
        let mut strings = out.strings.take().expect("the staging is home");
        for (device, set) in [(&mut on.0, &s.alpha), (&mut on.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings = Some(strings);
        let [c, h, metric, roots] = &out.inputs;
        let h_c = (part(h, 0, n * n), part(c, 0, n * m));
        let zeros = {
            let rows = rotating_pairs(&e.rho).filter(|&p| p).count();
            vec![0.0; s.count() + e.roots.len() + rows]
        };
        let [at_rho, own] = forms;
        let mut formed = Vec::new();
        for (spans, weights, z, zeta) in [
            (at_rho, &e.rho, &zeros, &[][..]),
            (own, &e.weights, &e.z, &e.zeta[..]),
        ] {
            let pair = || (vec![0.0; a * a], vec![0.0; a.pow(4)]);
            let stack = || vec![0.0; n3 * m * m];
            let (mut root, mut average) = (pair(), pair());
            let mut transition = [vec![0.0; a * a], vec![0.0; a.pow(4)], stack()];
            let mut fock_x = (stack(), stack());
            let [gamma, gamma2, fock] = &mut transition;
            k3_average(
                manager,
                &s.dims,
                held,
                (spans, lease),
                (&e.pool, &Built(s)),
                &K3AverageInputs {
                    basis: (&s.basis, &s.aux),
                    h_c,
                    e_nuc: w.e_nuc,
                    sets: (&on.0, &on.1),
                    roots: part(roots, 0, e.roots.len()),
                    weights,
                    root: 0,
                    z,
                    zeta,
                },
                K3AverageInto {
                    root: (&mut root.0, &mut root.1),
                    transition: (gamma, gamma2),
                    fock_x_transition: fock,
                    average: (&mut average.0, &mut average.1),
                    fock_x: (&mut fock_x.0, &mut fock_x.1),
                    kappa: part_mut(&mut out.kappa, 0, m * m),
                },
            )?;
            formed.push(Form {
                average,
                transition,
                fock_x,
            });
        }
        let [rho, own] = &formed[..] else {
            unreachable!("two calls");
        };
        k3_averaged(
            manager,
            &s.dims,
            held,
            (k3, lease),
            (&e.pool, &Built(s)),
            &K3Inputs {
                basis: (&s.basis, &s.aux),
                molecule: &w.molecule,
                h_c,
                metric: part(metric, 0, q * q),
                rdms: (&rho.average.0, &rho.average.1, 1.0),
                store: (&[], &[]),
                w_pq: &[],
                densities: &[],
                fock_x: &rho.fock_x.0,
            },
            &K3Average {
                transition: (&own.transition[0], &own.transition[1]),
                fock_x_transition: &own.transition[2],
                rdms: (&own.average.0, &own.average.1),
                kappa: part(&out.kappa, 0, m * m),
                fock_x: (&own.fock_x.0, &own.fock_x.1),
            },
            0..n3,
            &mut out.phi,
        )?;
        out.transition = own.transition.clone();
        Ok(())
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, Extra>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, Extra>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The plan at `extra`: the transition's three arrays and k = 3.
fn ran(p: &Point, extra: Extra) -> ([Vec<f64>; 3], Vec<f64>) {
    let start = Instant::now();
    let water = p.water_at(&vec![0.0; p.coordinates()], p.water.c.clone());
    let plan = water::run_on(water, p.case.bases, Probe, extra);
    let got = plan.output(Probe);
    println!("a plan: {:.1} s", start.elapsed().as_secs_f64());
    (got.transition.clone(), got.phi.clone())
}

/// The module's two checks.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn k3_at_the_relaxed_density_holds_zeta_at_the_equal_qd_point() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let p = Point::equal();
    let pool = Arc::new(HostPool::new(4).expect("a pool"));
    let r = p.weights.len();
    let mut past = Vec::new();
    for qd in &p.qd {
        let t = match qd.contraction {
            Contraction::Sc => "sc",
            Contraction::Pc => "pc",
        };
        let extra = Extra {
            c: p.water.c.clone(),
            roots: p.roots.clone(),
            rho: (0..r).map(|s| qd.w[s + r * s]).collect(),
            weights: p.weights.clone(),
            z: [&qd.z_o[..], &qd.z_c, &qd.theta].concat(),
            zeta: qd.zeta.clone(),
            pool: Arc::clone(&pool),
        };
        let without = Extra {
            zeta: Vec::new(),
            ..extra.clone()
        };
        let (with, without) = (ran(&p, extra).1, ran(&p, without).1);
        let [a, b, c] = directions(&p);
        let v = Reference::read_case("qd_equal_", qd.contraction).direction;
        let dirs = [a, b, c, v];
        let set = "qd_equal_skeleton";
        let (shape, rows) = read_in(set, &format!("{set}_relaxed_{t}.npy"));
        assert_eq!(shape, [5, TRIPLES.len()], "{set}_relaxed_{t}'s rows");
        let mut worst = 0.0_f64;
        for (row, triple) in TRIPLES.iter().enumerate() {
            let d = triple.map(|i| &dirs[i][..]);
            let (want, bar) = (rows[row], rows[TRIPLES.len() + row]);
            let off = contract(&with, d) - want;
            let left_out = contract(&without, d) - want;
            println!(
                "{t} {triple:?}: k = 3 against {want:+.10e}, off {off:+.3e}, {:.3} of its bar \
                 {bar:.3e}; without ζ {left_out:+.3e}, {:.1} bars",
                off.abs() / bar,
                left_out.abs() / bar
            );
            worst = worst.max(left_out.abs() / bar);
            if off.abs() > bar {
                past.push(format!("{t} {triple:?}: off {off:e}, past {bar:e}"));
            }
        }
        if worst <= 10.0 {
            past.push(format!(
                "{t}: without ζ the worst row is off {worst:.2} bars"
            ));
        }
    }

    // A ζ of order 1, against Θ's path at unequal weights.
    let mut seeded = Seeded::splitmix64(5252);
    let zeta: Vec<f64> = seeded.uniform(r * (r - 1) / 2);
    let own = p.qd[0].z_o.len() + p.roots.len();
    let every = (0..r).flat_map(|low| (low + 1..r).map(move |high| (low, high)));
    let theta = (every.zip(&zeta)).map(|((l, h), z)| z / (2.0 * (UNEQUAL[l] - UNEQUAL[h])));
    let at = |weights: &[f64], z: Vec<f64>, zeta: Vec<f64>| Extra {
        c: p.water.c.clone(),
        roots: p.roots.clone(),
        rho: UNEQUAL.to_vec(),
        weights: weights.to_vec(),
        z,
        zeta,
        pool: Arc::clone(&pool),
    };
    let as_theta = at(
        &UNEQUAL,
        std::iter::repeat_n(0.0, own).chain(theta).collect(),
        Vec::new(),
    );
    let ((mine, _), (theirs, _)) = (
        ran(&p, at(&p.weights, vec![0.0; own], zeta.clone())),
        ran(&p, as_theta),
    );
    for ((name, x), y) in ["γ", "Γ", "F[I^(x)]"].iter().zip(&mine).zip(&theirs) {
        let (off, largest) = (max_abs_diff(x, y), max_abs(y));
        println!("ζ {zeta:.3?}: {name} off Θ's path by {off:.3e} of {largest:.3e}");
        if off > SAME * largest || largest < 1e-3 {
            past.push(format!("{name}: off {off:e} of {largest:e}"));
        }
    }
    assert!(past.is_empty(), "past their bars: {past:#?}");
}
