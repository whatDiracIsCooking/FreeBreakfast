//! SC's empty perturbers along `nh3_cs_sto3g`'s symmetry-adapted
//! coordinates (tier 4; `docs/nevpt2_hessian.md`, "SC"): the
//! one-root DF-CASSCF at the golden's `active` [3, 5], all-electron,
//! converged in the test by `common::reference_point` from its committed
//! start, in its gauge, and the physical total tangent t of each of the
//! golden's twelve `coordinates.vectors` (7 A′, 5 A″). The product is
//! `hessian_product::sc_hessian_product`'s at z = 0, so E_corr's alone: Φ
//! has no empty perturber, and the populations, the scores and the
//! refusals are the class walk's.
//!
//! - **The populations** (`the_a2_coordinates_populate_the_goldens_empty_perturbers`):
//!   every coordinate's `EmptyReport` from one product over the twelve,
//!   no partner. No A′ coordinate populates an empty perturber, its
//!   population under `POPULATED` = 1e-10 of the largest population scale
//!   over the coordinates; each A″ coordinate breaks the symmetry, so
//!   `hessian::breaking_pairs` is the ten A″ × A″ pairs; and the A″
//!   coordinates together populate, in Sijr, Srsi and Sir, as many
//!   perturbers as the golden counts empty (`classes[].sc_empty_perturbers`:
//!   10, 5 and 4), and none in the other classes: Sij and Srs are
//!   one-function classes at CAS(2,2), every perturber kept with no guard
//!   (`docs/nevpt2.md`, "SC and PC"; the golden's 6 and 2 are PySCF's guard's),
//!   Sr's and Si's rows the RDMs annihilate along every direction, and
//!   Sijrs has no finish.
//! - **The refused pairs**: every breaking pair taken again as each
//!   other's partners by `hessian::PartneredPairs`, a direction and its
//!   partner a call, is refused in one `Numerical` error
//!   (`cpp-final:src/hessian/README.md`'s
//!   `RefusesTheSymmetricFixturesKinkBlock`): the pairs it names (a) hold
//!   each of the golden's `sc.failing_pairs`, (7, 8), (8, 10) and (8, 11),
//!   and (b) all lie in the A″ × A″ off-diagonal block. The block is SC's
//!   kink at the symmetric geometry, its empty perturbers' energy t²
//!   Q(direction) along a breaking direction, a second derivative along
//!   every line but no bilinear form, so every A″ pair is refused (on Sir's
//!   perturber 2 among others), and the failing and passing pairs' defects
//!   overlap: no threshold gives the golden's three alone. Sir's perturber
//!   2's ρ_τ and weighted defect in each pair against the C++ table within
//!   2%.
//! - **A pair the walk takes**: `RAY`'s t as its own partner, both of whose
//!   elements are then ⟨t, product(t)⟩ of the run over the twelve, the mean
//!   η its own, within 1e-10 of it and with a defect of round-off.
//! - **The ray's limit** along coordinate `RAY` (H1 y, A″, in every
//!   failing pair): ½ ⟨t, product(t)⟩ against half the committed
//!   seven-point second difference of E_corr at (h + s ḣ, B + s Ḃ, ĉ), ĉ =
//!   (c + s ċ) / |c + s ċ| (`tests/data/nevpt2_sc_empty_nh3_device_fd.json`,
//!   the generator below), within 1e-7 of the largest class energy. The
//!   class walk reports no energy per perturber, so the line holds the
//!   whole of E_corr, of which the empty perturbers' share is the ray's
//!   limit and the rest the populated perturbers' second order, which
//!   `nevpt2_hessian_product_device.rs` holds alone. The truncation is `h⁶
//!   E⁽⁸⁾ / 560` and the rounding `~ 2.7 σ_E / h²`; the generator prints
//!   the difference at `h` and at `h / 2`, whose change measures the
//!   first. The point is in the helper's gauge and the root's sign fixed
//!   there, so the reference holds on every card. The guard is the class
//!   energies at the point and `RAY`'s ḣ, Ḃ and ċ against fixed random
//!   weights, within 1e-7, `nevpt2_reference_point_device.rs`'s: the CP
//!   columns are solved to a 1e-10 residual.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::BTreeMap;

use common::fd;
use common::nevpt2_reference_point::{self as reference_point, GAUGE, Golden, Physical, Tangent};
use common::nevpt2_water::{self as water, BATCH, EriS, Run, Sa, Shared};
use fb_ci::rdm::Parity;
use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_core_gpu::testing::{download_at, upload_at};
use fb_mrpt::class::Class;
use fb_mrpt::nevpt2::adjoint::sc_energy;
use fb_mrpt::nevpt2::hessian::{self, PartneredPairs, ScPoint, ScRun, breaking_pairs};
use fb_mrpt::nevpt2::hessian_product::{
    product_len, sc_hessian_product, sc_hessian_product_scratch,
};
use fb_mrpt::nevpt2::sc::ClassEnergies;
use fb_mrpt::nevpt2::sc_hvp::{EmptyReport, POPULATED};

use crate::common;
use crate::common::nevpt2_water::Shape as _;

const TEST: &str = "nevpt2_sc_empty_nh3_device";
/// The golden.
const CASE: &str = "nh3_cs_sto3g";
/// The second difference's step, and the guard weights' seeds.
const TAKEN: fd::Taken = fd::Taken {
    h: 0.000_244_140_625,
    seed: 0,
    directions: [39_871, 39_872],
};
/// The coordinate the ray's limit is held along: H1 y, A″.
const RAY: usize = 8;
/// ½ ⟨t, product(t)⟩ against the second difference, of the largest class
/// energy.
const SECOND: f64 = 1e-7;
/// The guard, absolute.
const GUARD: f64 = 1e-7;
/// A pair of one coordinate with itself against its own product, relative.
const SELF: f64 = 1e-10;
/// The classes whose empty perturbers the A″ coordinates populate, as
/// many as the golden counts. The rest populate none: Sij and Srs are
/// one-function classes at CAS(2,2), kept with no guard
/// (`docs/nevpt2.md`, "SC and PC"), Sr's and Si's rows the RDMs annihilate along
/// every direction, and Sijrs has no finish.
const POPULATED_CLASSES: [Class; 3] = [Class::Sijr, Class::Srsi, Class::Sir];

/// `cpp-final:src/hessian/README.md`'s
/// `RefusesTheSymmetricFixturesKinkBlock`'s table: each A″ pair, Sir's
/// perturber 2's raw ρ_τ and weighted defect, measured on the RTX 3080.
const KINK: [((usize, usize), f64, f64); 10] = [
    ((7, 8), 1.440e-2, 2.111e-4),
    ((8, 10), 4.597e-2, 2.797e-4),
    ((8, 11), 1.107e-2, 8.309e-5),
    ((7, 9), 3.497e-3, 4.285e-5),
    ((7, 10), 3.158e-2, 1.811e-4),
    ((10, 11), 3.491e-2, 1.025e-4),
    ((8, 9), 1.789e-2, 2.326e-4),
    ((9, 10), 2.808e-2, 1.428e-4),
    ((7, 11), 3.331e-3, 2.357e-5),
    ((9, 11), 6.828e-3, 4.284e-5),
];
/// The defects against the C++ table, relative: its four digits and the
/// two trees' different solves of the same point.
const KINK_MATCH: f64 = 0.02;

/// The bus's extra: the golden, and whether to take the difference.
struct Extra {
    golden: Golden,
    write: bool,
}

/// What the probe saw.
#[derive(Default)]
struct Got {
    tangent: Tangent,
    energies: Option<ClassEnergies>,
    reports: Vec<EmptyReport>,
    /// ½ ⟨t_RAY, product(t_RAY)⟩.
    half: f64,
    /// `RAY`'s two elements as its own partner, and the defect.
    own: Option<([f64; 2], f64)>,
    /// The breaking pairs' defect, or the error naming the refused ones.
    terms: Option<std::result::Result<f64, String>>,
    /// Under the generator, half the second difference at `TAKEN.h` and
    /// at half of it.
    difference: Vec<f64>,
}

struct Bufs {
    c_dot: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    product: DeviceBuf<f64>,
    arrays: DeviceBuf<f64>,
    /// A displaced point: h, B and ĉ.
    displaced: [DeviceBuf<f64>; 3],
    work: Vec<f64>,
    host: Option<PinnedBuf<f64>>,
}

struct ProbeOutput {
    sa: Sa,
    physical: Physical,
    walk: Option<Span<f64>>,
    bufs: Bufs,
    got: Got,
}

#[derive(Clone, Copy)]
struct Probe;

fn download(
    held: &mut Held<'_>,
    from: &impl DeviceSlice<f64>,
    (at, len): (usize, usize),
    end: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<f64>> {
    let e = end.take().expect("the host end is home");
    let (got, e) = download_at(held.gpu(0).stream(), from, (at, len), e)?;
    *end = Some(e);
    Ok(got)
}

fn upload(
    held: &mut Held<'_>,
    from: &[f64],
    to: &mut DeviceBuf<f64>,
    end: &mut Option<PinnedBuf<f64>>,
) -> Status {
    let e = end.take().expect("the host end is home");
    *end = Some(upload_at(held.gpu(0).stream(), from, to, 0, e)?);
    Ok(())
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
        let k = s.extra.golden.coordinates.len();
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &[1.0])?
            .started_at(s.water.c.clone())
            .gauged(GAUGE);
        let physical = Physical::new(s, budget, (&mut device, &mut pinned))?;
        let spans = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let product = sc_hessian_product_scratch(&f, &spans, k, BATCH)?;
        let energy = f.sc_energy_scratch(dim, BATCH)?;
        let walk = device.span(product.0.max(energy.0));
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        common::lock_eri_and_every_gpu(budget);
        let len = product_len(&f, dim);
        let host = [product.1, energy.1, k * len, q * m * m, k * dim]
            .into_iter()
            .fold(0, usize::max);
        Ok(ProbeOutput {
            sa,
            physical,
            walk: Some(walk),
            bufs: Bufs {
                c_dot: budget.device(0, k * dim),
                z: budget.device(0, m * m),
                product: budget.device(0, k * len),
                arrays: budget.device(0, f.arrays_len()),
                displaced: [m * m, q * m * m, dim].map(|len| budget.device(0, len)),
                work: vec![0.0; product.2],
                host: Some(budget.pinned(0, host)),
            },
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
        let rows = &s.extra.golden.coordinates;
        let k = rows.len();
        let ProbeOutput {
            sa,
            physical,
            walk,
            bufs,
            got,
        } = out;
        let mut scratch = lease.device(0, physical.scratch());
        let mut walk = lease.device(0, walk.take().expect("laid out once"));
        sa.run(s, manager, held, lease, |held, p| {
            let mut p = p;
            let inputs = physical.run(s, manager, held, lease, &mut p)?;
            got.tangent = physical.along(s, held, &p, &inputs, rows, &mut scratch)?;
            let t = &got.tangent;
            upload(held, &t.c_dot, &mut bufs.c_dot, &mut bufs.host)?;
            upload(held, &vec![0.0; m2], &mut bufs.z, &mut bufs.host)?;
            let len = product_len(&f, dim);
            let stacks = || {
                (
                    part(&physical.h_dot, 0, k * m2),
                    part(&physical.b_dot, 0, k * qm2),
                    part(&bufs.c_dot, 0, k * dim),
                )
            };
            let none = part(&bufs.z, 0, 0);

            // Every coordinate's product and report, no partner.
            let result = sc_hessian_product(
                held.gpu(0),
                &f,
                (p.h_mo, p.b_mo),
                (&mut *p.spare, p.sets),
                part(&p.roots, 0, dim),
                part(&bufs.z, 0, m2),
                BATCH,
                stacks(),
                (none, none, none),
                (&mut part_mut(&mut bufs.product, 0, k * len), false),
                (&mut bufs.host, &mut bufs.work),
                &mut walk,
            )?;
            got.energies = Some(result.energies);
            got.reports = result.reports;
            let fields = [
                (RAY * m2, &t.h_dot, m2),
                (k * m2 + RAY * qm2, &t.b_dot, qm2),
                (k * (m2 + qm2) + RAY * dim, &t.c_dot, dim),
            ];
            let mut quad = 0.0;
            for (at, of, per) in fields {
                let bar = download(held, &bufs.product, (at, per), &mut bufs.host)?;
                quad += of[RAY * per..(RAY + 1) * per]
                    .iter()
                    .zip(&bar)
                    .map(|(a, b)| a * b)
                    .sum::<f64>();
            }
            got.half = 0.5 * quad;

            // The breaking pairs as each other's partners.
            let point = ScPoint {
                f: &f,
                h_mo: p.h_mo,
                b_mo: p.b_mo,
                vector: part(&p.roots, 0, dim),
                strings: p.sets,
                z: part(&bufs.z, 0, m2),
                batch: BATCH,
            };
            let (h_dot, b_dot, c_dot) = stacks();
            let tangent = |c: usize| hessian::Tangent {
                h_dot: part(&h_dot, c * m2, m2),
                b_dot: part(&b_dot, c * qm2, qm2),
                c_dot: part(&c_dot, c * dim, dim),
            };
            let mut through = ScRun {
                sigma: &mut *p.spare,
                host: &mut bufs.host,
                work: &mut bufs.work,
                product: &mut bufs.product,
                scratch: &mut walk,
            };
            let mut own = PartneredPairs::default();
            let twice = [tangent(RAY), tangent(RAY)];
            let elements = own.take(held.gpu(0), &point, [RAY, RAY], twice, &mut through)?;
            got.own = Some((elements.expect("a pair of one t is taken"), own.defect()?));
            let mut pairs = PartneredPairs::default();
            for (i, j) in breaking_pairs(&got.reports) {
                let two = [tangent(i), tangent(j)];
                let _ = pairs.take(held.gpu(0), &point, [i, j], two, &mut through)?;
            }
            got.terms = Some(match pairs.defect() {
                Ok(defect) => Ok(defect),
                Err(e) if e.kind == fb_core::error_handling::ErrorKind::Numerical => {
                    Err(e.to_string())
                }
                Err(e) => return Err(e),
            });
            if !s.extra.write {
                return Ok(());
            }

            // The generator: E_corr at (h + o ḣ, B + o Ḃ, (c + o ċ) / |c + o ċ|).
            let h0 = download(held, &p.h_mo, (0, m2), &mut bufs.host)?;
            let b0 = download(held, &p.b_mo, (0, qm2), &mut bufs.host)?;
            let c0 = download(held, &p.roots, (0, dim), &mut bufs.host)?;
            let [h_s, b_s, c_s] = &mut bufs.displaced;
            let mut at = |held: &mut Held<'_>, o: f64| -> Result<f64> {
                let line = |x: &[f64], d: &[f64], per: usize| -> Vec<f64> {
                    x.iter()
                        .zip(&d[RAY * per..(RAY + 1) * per])
                        .map(|(x, d)| x + o * d)
                        .collect()
                };
                let cs = line(&c0, &t.c_dot, dim);
                let norm = cs.iter().map(|x| x * x).sum::<f64>().sqrt();
                let unit: Vec<f64> = cs.iter().map(|x| x / norm).collect();
                upload(held, &line(&h0, &t.h_dot, m2), h_s, &mut bufs.host)?;
                upload(held, &line(&b0, &t.b_dot, qm2), b_s, &mut bufs.host)?;
                upload(held, &unit, c_s, &mut bufs.host)?;
                let e = sc_energy(
                    held.gpu(0),
                    &f,
                    (part(h_s, 0, m2), part(b_s, 0, qm2)),
                    p.sets,
                    (&part(c_s, 0, dim), Parity::None),
                    BATCH,
                    &mut bufs.arrays,
                    &mut bufs.host,
                    &mut walk,
                )?;
                Ok(e.total)
            };
            let start = std::time::Instant::now();
            let e0 = at(held, 0.0)?;
            println!(
                "one evaluation: {:.3} s; twelve to come",
                start.elapsed().as_secs_f64()
            );
            for step in [TAKEN.h, TAKEN.h / 2.0] {
                let mut second = -490.0 * e0;
                for (o, w) in [(1.0, 270.0), (2.0, -27.0), (3.0, 2.0)] {
                    second += w * (at(held, o * step)? + at(held, -o * step)?);
                }
                got.difference.push(0.5 * second / (180.0 * step * step));
            }
            println!(
                "half the second difference at h {:.15e}, at h / 2 {:.15e}",
                got.difference[0], got.difference[1]
            );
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
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The point, its tangents and the products, with the difference under
/// `write`.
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

/// The guard's quantity: the class energies at the point, then `RAY`'s
/// ḣ, Ḃ and ċ against fixed random weights.
fn guard_value(got: &Got, k: usize) -> Vec<f64> {
    let energies = got.energies.as_ref().expect("the product ran");
    let mut v: Vec<f64> = energies.classes.iter().map(|c| c.energy).collect();
    let t = &got.tangent;
    for (seed, of) in [
        (TAKEN.directions[0], &t.h_dot),
        (TAKEN.directions[1], &t.b_dot),
        (TAKEN.directions[0] + 1, &t.c_dot),
    ] {
        let len = of.len() / k;
        let weight = fd::direction(seed, len);
        v.push(
            of[RAY * len..(RAY + 1) * len]
                .iter()
                .zip(&weight)
                .map(|(a, b)| a * b)
                .sum(),
        );
    }
    v
}

/// The pairs `(i, j)` a `PartneredPairs` refusal names, in its order,
/// each with its part of the message.
fn named_pairs(message: &str) -> Vec<((usize, usize), &str)> {
    message
        .split("; (")
        .skip(1)
        .filter_map(|piece| {
            let (pair, rest) = piece.split_once("):")?;
            let (i, j) = pair.split_once(", ")?;
            Some(((i.trim().parse().ok()?, j.trim().parse().ok()?), rest))
        })
        .collect()
}

/// Sir's perturber 2's raw ρ_τ and weighted defect in a pair's part of the
/// refusal.
fn sir_two(part: &str) -> Option<(f64, f64)> {
    let (_, rest) = part.split_once("Sir perturber 2: rho_tau ")?;
    let (rho, rest) = rest.split_once(", weighted ")?;
    let weighted = rest.split(|c: char| c == ';' || c.is_whitespace()).next()?;
    Some((rho.parse().ok()?, weighted.parse().ok()?))
}

/// Every check, over one run (the module's doc).
///
/// Slow: `nevpt2_sc_hvp_empty_device.rs`'s
/// `the_rays_limit_matches_the_second_difference` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "every check over the one run, which is the case's whole cost"
)]
fn the_a2_coordinates_populate_the_goldens_empty_perturbers() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let plan = run(false);
    let s = &plan.bus().shared;
    let got = &plan.output(Probe).got;
    let golden = &s.extra.golden;
    let k = golden.coordinates.len();
    let a2: Vec<usize> = (0..k).filter(|&j| golden.irreps[j] == "A''").collect();
    assert_eq!(got.reports.len(), k, "a report a coordinate");

    // The populations.
    let scale = got.reports.iter().fold(0.0_f64, |l, r| l.max(r.scale));
    for (j, report) in got.reports.iter().enumerate() {
        let counts: Vec<usize> = report.populated.iter().map(Vec::len).collect();
        println!(
            "{} ({}): population {:.3e}, scale {:.3e}, populated per class {counts:?}",
            golden.labels[j], golden.irreps[j], report.population, report.scale
        );
        if golden.irreps[j] == "A'" {
            assert!(
                report.population <= POPULATED * scale,
                "{} (A′) populates an empty perturber: {:e} of the largest scale {scale:e}",
                golden.labels[j],
                report.population
            );
        }
    }
    let pairs = breaking_pairs(&got.reports);
    let want: Vec<(usize, usize)> = (0..a2.len())
        .flat_map(|b| (0..b).map(move |a| (a, b)))
        .map(|(a, b)| (a2[a], a2[b]))
        .collect();
    println!("the breaking pairs: {pairs:?}");
    assert_eq!(pairs, want, "the breaking pairs are the A″ × A″ pairs");
    let classes = golden.doc["classes"].as_array().expect("the classes");
    for (c, class) in Class::ALL.iter().enumerate() {
        let mut union: Vec<usize> = a2
            .iter()
            .flat_map(|&j| got.reports[j].populated[c].clone())
            .collect();
        union.sort_unstable();
        union.dedup();
        let name = format!("{class:?}");
        let entry = classes
            .iter()
            .find(|e| e["name"] == name.as_str())
            .expect("the class in the golden");
        let empty = entry["sc_empty_perturbers"].as_u64().expect("a count") as usize;
        println!(
            "{name}: the A″ coordinates populate {} perturbers, the golden counts {empty} empty",
            union.len()
        );
        let want = match POPULATED_CLASSES.contains(class) {
            true => empty,
            false => 0,
        };
        assert_eq!(
            union.len(),
            want,
            "{name}: the A″ coordinates populate {union:?}, the golden counts {empty} empty"
        );
    }

    // The ray's limit.
    let reference = fd::read(TEST, &TAKEN, CASE);
    let moved = fd::guard(TEST, &reference, &guard_value(got, k), GUARD);
    println!("the guard moved by {moved:.1e} since the reference");
    let energies = got.energies.as_ref().expect("the product ran");
    let largest = energies
        .classes
        .iter()
        .fold(0.0_f64, |l, c| l.max(c.energy.abs()));
    let difference = reference.difference[0][0];
    let off = (got.half - difference).abs();
    println!(
        "{}: ½ ⟨t, Ht⟩ {:.12e}, half the second difference {difference:.12e}, off {off:.1e} \
         (bar {:.1e}); its largest empty population {:.3e}",
        golden.labels[RAY],
        got.half,
        SECOND * largest,
        got.reports[RAY].population
    );
    assert!(
        off <= SECOND * largest,
        "the ray's limit along {} is {off:e} off the second difference",
        golden.labels[RAY]
    );
    // `RAY` as its own partner.
    let (own, defect) = got.own.as_ref().expect("the pair ran");
    println!("as its own partner: {own:?}, defect {defect:.1e}");
    for element in own {
        assert!(
            (element - 2.0 * got.half).abs() <= SELF * (2.0 * got.half).abs(),
            "{element:e} as its own partner, {:e} alone",
            2.0 * got.half
        );
    }
    assert!(*defect <= SELF, "its defect is {defect:e}");
    // The refused pairs.
    let message = got
        .terms
        .as_ref()
        .expect("the pairs ran")
        .as_ref()
        .expect_err("the failing pairs are refused");
    println!("the refusal: {message}");
    let failing = &golden.doc["sc"]["failing_pairs"];
    let failing: Vec<(usize, usize)> = (failing.as_array().expect("the failing pairs").iter())
        .map(|p| {
            let at = |i: usize| p[i].as_u64().expect("an index") as usize;
            (at(0), at(1))
        })
        .collect();
    // The call is `Numerical`: the probe keeps no other error. (a) and (b)
    // of the C++ tree's acceptance (`cpp-final:src/hessian/README.md`'s
    // `RefusesTheSymmetricFixturesKinkBlock`): the block is SC's
    // kink at the symmetric geometry, and refusing all of it is the output.
    let named = named_pairs(message);
    let pairs: Vec<(usize, usize)> = named.iter().map(|(p, _)| *p).collect();
    for pair in &failing {
        assert!(
            pairs.contains(pair),
            "the refusal names the golden's failing pair {pair:?}: {pairs:?}"
        );
    }
    for &(i, j) in &pairs {
        assert!(
            i != j && golden.irreps[i] == "A''" && golden.irreps[j] == "A''",
            "the refused pair ({i}, {j}) is outside the A″ × A″ off-diagonal block"
        );
    }
    // Sir's perturber 2 against the C++ table, measured on the RTX 3080.
    for ((pair, part), (rho, weighted)) in named.iter().map(|(p, part)| {
        let want = KINK
            .iter()
            .find(|k| k.0 == *p)
            .map(|k| (k.1, k.2))
            .expect("the pair in the C++ table");
        ((p, part), want)
    }) {
        let (got_rho, got_weighted) = sir_two(part).expect("Sir's perturber 2 is refused");
        println!(
            "{pair:?}: Sir perturber 2 rho_tau {got_rho:.3e} (C++ {rho:.3e}), weighted \
             {got_weighted:.3e} (C++ {weighted:.3e})"
        );
        for (what, got, want) in [
            ("rho_tau", got_rho, rho),
            ("weighted", got_weighted, weighted),
        ] {
            assert!(
                (got - want).abs() <= KINK_MATCH * want,
                "{pair:?}: Sir perturber 2's {what} {got:e} is off the C++ table's {want:e}"
            );
        }
    }
    assert_eq!(pairs.len(), KINK.len(), "every A″ pair is refused");
}

/// The generator: half the seven-point second difference of E_corr along
/// `RAY`'s t, and the guard's quantity.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    let plan = run(true);
    let got = &plan.output(Probe).got;
    let k = plan.bus().shared.extra.golden.coordinates.len();
    let mut cases = BTreeMap::new();
    cases.insert(
        CASE.to_owned(),
        fd::Case {
            value: guard_value(got, k),
            difference: vec![vec![got.difference[0]]],
        },
    );
    fd::write(TEST, &TAKEN, &cases);
}
