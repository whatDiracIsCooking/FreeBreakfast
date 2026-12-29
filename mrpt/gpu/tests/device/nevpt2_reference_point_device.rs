//! `common::reference_point` (tier 4; `docs/nevpt2_hessian.md`,
//! "The parameter response and the tangent", "The bars"): the carried
//! golden `nh3_cs_sto3g`'s reference point and the physical total tangent
//! t of each of its symmetry-adapted coordinates (the golden's
//! `coordinates.vectors`), all-electron, at its `active` [3, 5].
//!
//! - **The point** (`the_reference_points_tangents_hold`): the one-root
//!   DF-CASSCF converged in the test from the committed start
//!   (`tests/data/nevpt2_point_nh3_cs_sto3g_c.npy`,
//!   `tools/emit/nevpt2_reference_point.py`) against the golden's
//!   `energies.casscf` within its `tolerances.analytic`, 1e-8 hartree; every
//!   CP column's unreduced residual under the response tolerance 1e-10.
//! - **t is linear in the coordinate**: t along each symmetry-adapted row
//!   Q against Σ_x Q_x t_x from the Cartesian columns, both in this run,
//!   ḣ, Ḃ, κ and ċ each within 1e-12 of its largest element. κ_oo's
//!   division is the only step past the combination, and it is linear in
//!   f^(x), so the two differ by rounding alone.
//! - **f's off-diagonal inactive blocks stay zero to first order along
//!   each physical t**: the committed five-point difference of f's
//!   core–core and virtual–virtual pairs (p > q, symmetrized) over
//!   (h + s ḣ, B + s Ḃ, c + s ċ)
//!   (`tests/data/nevpt2_reference_point_device_fd.json`, the generator
//!   below) at or under 1e-7 of ‖f^(x)‖, the Frobenius norm over those
//!   pairs of the change along everything but κ_oo, read off κ_oo and ε as
//!   −κ_oo,pq (ε_p − ε_q). f is a polynomial of degree four in s, so the
//!   stencil is exact in arithmetic at any step; h = 2⁻⁶. The point is in
//!   the helper's gauge, so the reference holds on every card. The guard
//!   is f's two blocks at the point and each coordinate's ḣ, Ḃ and κ
//!   against fixed random weights within 1e-7: the CP columns are solved
//!   to 1e-10 of a residual, and the projections are O(10²).

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use fb_core::error_handling::{Result, Status};
use fb_core::primitives::max_abs;
use fb_core::stencil::FIRST_5;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease};
use fb_core_gpu::device::{part, part_mut, split_at_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_mrpt::nevpt2::tangent::builders_tangent;

use crate::common;
use crate::common::nevpt2_water::Shape as _;

use common::fd;
use common::nevpt2_reference_point::{
    self as reference_point, GAUGE, Golden, Inputs, Physical, Tangent,
};
use common::water::{self, EriS, Run, Sa, Shared};
use fb_core_gpu::device::OP_N;

const TEST: &str = "nevpt2_reference_point_device";
/// The golden.
const CASE: &str = "nh3_cs_sto3g";
/// The step, and the guard weights' seeds.
const TAKEN: fd::Taken = fd::Taken {
    h: 0.015_625,
    seed: 0,
    directions: [40_312, 40_313],
};
/// Every CP column's unreduced residual.
const RESIDUAL: f64 = 1e-10;
/// t along a row against the rows' combination, of each stack's largest.
const LINEAR: f64 = 1e-12;
/// The difference against ‖f^(x)‖.
const STATIONARY: f64 = 1e-7;
/// The guard, absolute.
const GUARD: f64 = 1e-7;

/// The bus's extra: the golden, and whether to take the difference.
struct Extra {
    golden: Golden,
    write: bool,
}

/// What the probe saw.
#[derive(Default)]
struct Got {
    energy: f64,
    inputs: Inputs,
    /// The Cartesian columns' t and the symmetry-adapted rows'.
    cartesian: Tangent,
    adapted: Tangent,
    f_core: Vec<f64>,
    f_virt: Vec<f64>,
    /// Under the generator, each row's difference of f's off-diagonal
    /// pairs.
    difference: Vec<Vec<f64>>,
}

struct ProbeOutput {
    sa: Sa,
    physical: Physical,
    /// A displaced point: h, B and c.
    displaced: [DeviceBuf<f64>; 3],
    got: Got,
}

#[derive(Clone, Copy)]
struct Probe;

/// f's inactive off-diagonal pairs, p > q, symmetrized: the core's, then
/// the virtuals'.
fn off_diagonal(core: &[f64], virt: &[f64], (nc, nv): (usize, usize)) -> Vec<f64> {
    let mut out = Vec::new();
    for (block, w) in [(core, nc), (virt, nv)] {
        for p in 1..w {
            for q in 0..p {
                out.push(0.5 * (block[q + w * p] + block[p + w * q]));
            }
        }
    }
    out
}

impl Step<Run<ProbeOutput, Extra>> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Extra>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Extra>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<Extra>, _: usize, on: &mut Demands<'_, Run<ProbeOutput, Extra>, Self>) {
        let (device, pinned) = reference_point::least(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Extra>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let f = s.functional();
        let (m, q, dim) = (f.n_mo(), f.counts.aux, s.dim());
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &[1.0])?
            .started_at(s.water.c.clone())
            .gauged(GAUGE);
        let physical = Physical::new(s, budget, (&mut device, &mut pinned))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        crate::common::lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            sa,
            physical,
            displaced: [m * m, q * m * m, dim].map(|len| budget.device(0, len)),
            got: Got::default(),
        })
    }

    #[expect(clippy::too_many_lines, reason = "the probe, step by step")]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Extra>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let f = s.functional();
        let (m, q, dim) = (f.n_mo(), f.counts.aux, s.dim());
        let (m2, qm2) = (m * m, q * m * m);
        let (nc, nv) = (f.counts.core, f.counts.virt);
        let n3 = 3 * s.water.molecule.natoms() as usize;
        let ProbeOutput {
            sa,
            physical,
            displaced,
            got,
        } = out;
        let mut scratch = lease.device(0, physical.scratch());
        sa.run(s, manager, held, lease, |held, mut p| {
            got.energy = p.energies[0];
            got.inputs = physical.run(s, manager, held, lease, &mut p)?;
            let identity: Vec<Vec<f64>> = (0..n3)
                .map(|x| (0..n3).map(|y| f64::from(u8::from(x == y))).collect())
                .collect();
            got.cartesian = physical.along(s, held, &p, &got.inputs, &identity, &mut scratch)?;
            let rows = &s.extra.golden.coordinates;
            got.adapted = physical.along(s, held, &p, &got.inputs, rows, &mut scratch)?;

            // f's blocks at (h + s ḣ_j, B + s Ḃ_j, c + s ċ_j): the
            // builders' tangent along no direction, ḣ and Ḃ the adapted
            // rows' as `along` left them on gpu0.
            let t = &got.adapted;
            let [h_s, b_s, c_s] = displaced;
            let c0 = {
                let end = physical.host.take().expect("the host end is home");
                let end = held
                    .gpu(0)
                    .stream()
                    .download(end, &part(&p.roots, 0, dim))?
                    .sync()?;
                let c0 = end[..dim].to_vec();
                physical.host = Some(end);
                c0
            };
            let mut f_at =
                |held: &mut Held<'_>, j: usize, step: f64| -> Result<(Vec<f64>, Vec<f64>)> {
                    let gpu = held.gpu(0);
                    let (mi, qmi) = (m as i32, (q * m) as i32);
                    gpu.geam(
                        OP_N,
                        OP_N,
                        mi,
                        mi,
                        1.0,
                        &p.h_mo,
                        mi,
                        step,
                        &part(&physical.h_dot, j * m2, m2),
                        mi,
                        h_s,
                        mi,
                    )?;
                    gpu.geam(
                        OP_N,
                        OP_N,
                        qmi,
                        mi,
                        1.0,
                        &p.b_mo,
                        qmi,
                        step,
                        &part(&physical.b_dot, j * qm2, qm2),
                        qmi,
                        b_s,
                        qmi,
                    )?;
                    let mut c_host = physical.host.take().expect("the host end is home");
                    for (i, x) in c_host[..dim].iter_mut().enumerate() {
                        *x = c0[i] + step * t.c_dot[j * dim + i];
                    }
                    c_host = gpu
                        .stream()
                        .upload(&mut part_mut(c_s, 0, dim), c_host)?
                        .sync()?;
                    physical.host = Some(c_host);
                    let len = f.outputs_len();
                    let (mut value, mut rest) = split_at_mut(&mut scratch, len);
                    let (mut none, mut work) = split_at_mut(&mut rest, 0);
                    let (at, _) = builders_tangent(
                        gpu,
                        &f,
                        (part(h_s, 0, m2), part(b_s, 0, qm2)),
                        p.sets,
                        &part(c_s, 0, dim),
                        (part(h_s, 0, 0), part(b_s, 0, 0), part(c_s, 0, 0)),
                        (&mut value, &mut none),
                        &mut physical.host,
                        &mut work,
                    )?;
                    let mut read = |from: &fb_core_gpu::device::Part<'_, f64>, len: usize| {
                        let end = physical.host.take().expect("the host end is home");
                        let end = gpu.stream().download(end, &part(from, 0, len))?.sync()?;
                        let v = end[..len].to_vec();
                        physical.host = Some(end);
                        Result::Ok(v)
                    };
                    Ok((read(&at.f_core, nc * nc)?, read(&at.f_virt, nv * nv)?))
                };
            (got.f_core, got.f_virt) = f_at(held, 0, 0.0)?;
            if s.extra.write {
                let h = TAKEN.h;
                for j in 0..rows.len() {
                    let mut d = vec![0.0; off_diagonal(&got.f_core, &got.f_virt, (nc, nv)).len()];
                    // Each term over W h as it lands, not accumulate's one division.
                    for &(o, weight) in FIRST_5.points() {
                        let (o, weight) = (f64::from(o), f64::from(weight));
                        let (core, virt) = f_at(held, j, o * h)?;
                        for (d, x) in d.iter_mut().zip(off_diagonal(&core, &virt, (nc, nv))) {
                            *d += weight * x / (f64::from(FIRST_5.denominator()) * h);
                        }
                    }
                    got.difference.push(d);
                }
            }
            Ok(())
        })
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
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The point and its tangents, with the difference under `write`.
fn run(write: bool) -> fb_core_gpu::flow::Plan<Run<ProbeOutput, Extra>> {
    let (golden, point) = Golden::load(CASE);
    let basis = golden.basis.clone();
    water::run_on(
        point,
        (&basis, "cc-pvdz-jkfit"),
        Probe,
        Extra { golden, write },
    )
}

/// The guard's quantity: f's blocks at the point, then each adapted
/// row's ḣ, Ḃ and κ against fixed random weights.
fn guard_value(got: &Got, rows: usize) -> Vec<f64> {
    let mut v = got.f_core.clone();
    v.extend(&got.f_virt);
    let t = &got.adapted;
    for (seed, of) in [
        (TAKEN.directions[0], &t.h_dot),
        (TAKEN.directions[1], &t.b_dot),
        (TAKEN.directions[0] + 1, &t.kappa),
    ] {
        let len = of.len() / rows;
        let weight = fd::direction(seed, len);
        for j in 0..rows {
            v.push(
                of[j * len..(j + 1) * len]
                    .iter()
                    .zip(&weight)
                    .map(|(a, b)| a * b)
                    .sum(),
            );
        }
    }
    v
}

/// Every check, over one run (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_reference_points_tangents_hold() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let plan = run(false);
    let s = &plan.bus().shared;
    let got = &plan.output(Probe).got;
    let golden = &s.extra.golden;
    let f = s.functional();
    let (m, nc, nv) = (f.n_mo(), f.counts.core, f.counts.virt);
    let v0 = nc + f.counts.act;
    let m2 = m * m;
    let rows = &golden.coordinates;

    // The point.
    let off = (got.energy - golden.energy).abs();
    println!(
        "{}: E {:.12} against the golden's {:.12}, off {off:.1e} (bar {:e})",
        golden.name, got.energy, golden.energy, golden.bar
    );
    assert!(
        off <= golden.bar,
        "the CASSCF energy is {off:e} off the golden's"
    );
    let worst = max_abs(&got.inputs.residuals);
    println!(
        "the CP columns: residuals at most {worst:.1e}, products {:?}",
        got.inputs.products
    );
    assert!(worst <= RESIDUAL, "a CP column's residual is {worst:e}");
    assert_eq!(
        (got.cartesian.recorded, got.adapted.recorded),
        (0, 0),
        "SC records no pair"
    );

    // t along a row against the rows' combination of the Cartesian t.
    let combine = |from: &[f64], per: usize| -> Vec<f64> {
        let mut out = vec![0.0; rows.len() * per];
        for (j, row) in rows.iter().enumerate() {
            for (x, w) in row.iter().enumerate() {
                for (o, v) in out[j * per..(j + 1) * per].iter_mut().zip(&from[x * per..]) {
                    *o += w * v;
                }
            }
        }
        out
    };
    let q = f.counts.aux;
    let (c, a) = (&got.cartesian, &got.adapted);
    for (name, cart, adapted, per) in [
        ("ḣ", &c.h_dot, &a.h_dot, m2),
        ("Ḃ", &c.b_dot, &a.b_dot, q * m2),
        ("κ", &c.kappa, &a.kappa, m2),
        ("ċ", &c.c_dot, &a.c_dot, s.dim()),
    ] {
        let want = combine(cart, per);
        let off = want
            .iter()
            .zip(adapted)
            .fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()))
            / max_abs(&want);
        println!("{name}: the rows' t {off:.1e} off the Cartesian columns' combination");
        assert!(off <= LINEAR, "{name}: {off:e} past {LINEAR:e}");
    }

    // The committed difference against ‖f^(x)‖.
    let reference = fd::read(TEST, &TAKEN, CASE);
    let moved = fd::guard(TEST, &reference, &guard_value(got, rows.len()), GUARD);
    println!("the guard moved by {moved:.1e} since the reference");
    assert_eq!(reference.difference.len(), rows.len(), "a difference a row");
    let mut eps = vec![0.0; m];
    for (block, first, w) in [(&got.f_core, 0, nc), (&got.f_virt, v0, nv)] {
        for (at, e) in eps[first..first + w].iter_mut().enumerate() {
            *e = block[at * (w + 1)];
        }
    }
    for (j, difference) in reference.difference.iter().enumerate() {
        let kappa = &a.kappa[j * m2..(j + 1) * m2];
        let mut f_x = 0.0;
        for (first, w) in [(0, nc), (v0, nv)] {
            for p in first + 1..first + w {
                for r in first..p {
                    f_x += (kappa[p + m * r] * (eps[p] - eps[r])).powi(2);
                }
            }
        }
        let f_x = f_x.sqrt();
        let worst = max_abs(difference);
        println!(
            "{} ({}): f's off-diagonal pairs move by {worst:.2e} along t, ‖f^(x)‖ {f_x:.3e} (bar \
             {:.2e})",
            golden.labels[j],
            golden.irreps[j],
            STATIONARY * f_x
        );
        assert!(
            worst <= STATIONARY * f_x.max(f64::MIN_POSITIVE),
            "{}: f moves by {worst:e} along t",
            golden.labels[j]
        );
    }
}

/// The generator: the five-point difference of f's off-diagonal pairs
/// along each row's t, and the guard's quantity.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let plan = run(true);
    let got = &plan.output(Probe).got;
    let rows = plan.bus().shared.extra.golden.coordinates.len();
    let mut cases = BTreeMap::new();
    cases.insert(
        CASE.to_owned(),
        fd::Case {
            value: guard_value(got, rows),
            difference: got.difference.clone(),
        },
    );
    fd::write(TEST, &TAKEN, &cases);
}
