//! `fb_mcscf::nevpt2::cubic::qd_body::casscf` (tier 4;
//! `docs/nevpt2_cubic.md`, "A QD state", "The κ_oo rows at third order",
//! "One root, assembled", "The bars"), SC and PC, at the harness's
//! unequal-weight QD point (`qd::point::Point::unequal`), every pair
//! rotating, both contractions' W in one plan there.
//!
//! **Check (a)**, along the straight set's seeded triples (its `SEEDS`
//! and `TRIPLES`, full directions: the skew H₂CO is C₁): the six parts,
//! E_ρ's k = 2, 1 and 0 at ρ = diag W^P, `z_terms`, `koo_rows` and
//! `multiplier_z`, symmetrized and contracted along the triple, plus the
//! k = 3 of the relaxed functional (`qd_unequal_skeleton_relaxed_<sc|pc>`,
//! its moved term taken out as `df_cubic`'s k = 3 leaves it), against
//! `qd_unequal_third_<sc|pc>`'s e_rho, orbital, ci and pairs rows plus
//! `qd_unequal_multiplier_<sc|pc>`'s g_cas share (`cas`). The bar: twice
//! the rows' recorded bars and `cas_error` summed, plus the k = 3 row's
//! bar, plus S = ‖A⁻¹‖ τ of the larger of the multiplier term's two sides
//! (‖A⁻¹‖ `qd_unequal_responses.json`'s), under PC plus ε / kept of the
//! largest summand (`directional.json`'s `qd_unequal_pc` kept span).
//! Each part's share is printed, not held: the κ_oo rows span the third
//! terms and the multiplier term, so the side is checked as a sum.
//!
//! **Inputs**, plain stacks along the fixtures' own: the CP columns x^A
//! and the tangents' κ, the point's; the Lagrangian's (Z, {z_r}, Θ), X_N
//! and W^P, each contraction's `Qd`; (Z, {z_r}, Θ)^C,
//! `qd_unequal_responses_zx_<sc|pc>.npy`; and b^A's E_ρ, Z and pairs
//! shares, `qd_unequal_b_shares_<sc|pc>.npy`'s orbital rows. Each root's
//! one-hot inputs are its RDMs and Fock at its one-hot weights, built in
//! the plan.
//!
//! Slow: the point's plan and this one.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::Mutex;
use std::time::Instant;

use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::ActiveSpaceInto;
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative::Point as DerivativePoint;
use fb_mcscf::df_cubic::{self, K2Inputs};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian_response::Columns;
use fb_mcscf::nevpt2::cubic::qd_body::casscf::{self, Spans};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::{exy, hessian_explicit, sa_terms};

use crate::common;

use common::nevpt2_cubic::Manifest;
use common::nevpt2_cubic::qd::point::{CONTRACTIONS, Point};
use common::nevpt2_cubic::total::Reference;
use common::pass::{download, upload};
use common::reference_point::{self, GAUGE};
use common::water::{self, Cas, Contraction, EriS, Run, SA_POINT_TOL_GRAD, Sa, Shared};

use super::nevpt2_cubic_qd_unequal_straight_device::directions;
use common::nevpt2_cubic::assembly::split;
use common::nevpt2_cubic::read_in;
use common::nevpt2_cubic::straight::TRIPLES;

/// The parts `casscf` returns, in its order.
const NAMES: [&str; 6] = [
    "e_rho_2",
    "e_rho_1",
    "e_rho_0",
    "z_terms",
    "koo_rows",
    "multiplier_z",
];
/// `qd_unequal_third`'s rows the parts are: e_rho, orbital, ci and pairs,
/// of its seven terms, each value then its bar.
const ROWS: [usize; 4] = [1, 3, 4, 5];
const TERMS: usize = 7;
const COLUMNS: usize = 6;
/// `qd_unequal_multiplier`'s row: its g_cas share, that share's bar, and
/// the row's length.
const CAS: (usize, usize, usize) = (3, 4, 11);
/// The response's residual τ, every column's (the one-root
/// `nevpt2_cubic_multiplier_z_device`'s).
const TAU: f64 = 1e-10;

/// One contraction's W and multipliers: W^P (`n_roots²`), the
/// Lagrangian's (Z, {z_r}, Θ) packed, (Z, {z_r}, Θ)^C, b^A's shares and
/// X_N.
struct Side {
    w: Vec<f64>,
    z: Vec<f64>,
    lambdas: Vec<f64>,
    shares: Vec<f64>,
    x_n: Vec<f64>,
}

/// What the probe takes, every stack a column a coordinate: C₀, the
/// weights, the CP columns apart and packed, (κ_nr, κ_oo), and each of
/// [`CONTRACTIONS`]' sides.
struct Extra {
    c: Vec<f64>,
    weights: Vec<f64>,
    columns: [Vec<f64>; 3],
    lambda: Vec<f64>,
    kappa: (Vec<f64>, Vec<f64>),
    sides: [Side; 2],
}

/// What the probe saw: the roots, and each contraction's six parts.
#[derive(Default)]
struct Got {
    roots: Vec<f64>,
    parts: [[Vec<f64>; 6]; 2],
}

/// gpu0's buffers: the metric and M¹, the active space's four, each
/// root's Fock matrices and RDMs at its one-hot weights with their
/// scratch, and the host staging.
struct Bufs {
    metric: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    active: [DeviceBuf<f64>; 4],
    matrices: Vec<[DeviceBuf<f64>; 4]>,
    rdms: Vec<[DeviceBuf<f64>; 2]>,
    fock_scratch: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    host: Option<PinnedBuf<f64>>,
}

struct ProbeOutput {
    sa: Sa,
    spans: Option<Spans>,
    bufs: Bufs,
    got: Mutex<Option<Got>>,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Extra>> for Probe {
    const NAME: &'static str = "qd_body_casscf";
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
        let w = &s.water;
        let calls = [
            reference_point::least(s),
            Cas::demands(s),
            df_cubic::response_least(&s.dims, &s.aux, (w.n_mo, w.n_core, w.n_act), 1),
            sa_terms::least(&s.dims, &s.aux, w.n_mo),
            hessian_explicit::least(&s.dims, &s.aux, (w.n_core, w.n_act), 1),
            exy::least(&s.dims, w.n_mo),
        ];
        let (device, pinned) =
            (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Extra>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let w = &s.water;
        let (n, m, a, q) = (s.dims.n_ao, w.n_mo, w.n_act, s.dims.n_aux);
        let weights = &s.extra.weights;
        let (r, n_atom) = (weights.len(), w.molecule.natoms() as usize);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), weights)?
            .started_at(s.extra.c.clone())
            .converged_to(SA_POINT_TOL_GRAD)
            .gauged(GAUGE);
        let sets = (s.alpha.clone(), s.beta.clone());
        let spans = Spans::new(
            (&mut device, &mut pinned),
            (&s.dims, n_atom),
            (m, w.n_core, a),
            &sets,
            weights,
            n_atom,
        )?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let host = [3 * q * q, a.pow(4), r * s.dim(), n * m, n * n]
            .into_iter()
            .fold(0, usize::max);
        let dev = |len: usize| budget.device(0, len.max(1));
        Ok(ProbeOutput {
            sa,
            spans: Some(spans),
            bufs: Bufs {
                metric: dev(q * q),
                m1: dev(3 * q * q),
                active: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
                matrices: (0..r)
                    .map(|_| [m * m, m * m, m * m, s.count()].map(dev))
                    .collect(),
                rdms: (0..r).map(|_| [a * a, a.pow(4)].map(dev)).collect(),
                fock_scratch: dev(fock::scratch_len(n, m, a)),
                rdm_scratch: dev(rdm::scratch_len(a, s.dim())),
                host: Some(budget.pinned(0, host)),
            },
            got: Mutex::new(None),
        })
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the point, each root's, then the calls"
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
        let e = &s.extra;
        let w = &s.water;
        let (m, nc, a, q) = (w.n_mo, w.n_core, w.n_act, s.dims.n_aux);
        let (r, count) = (e.weights.len(), s.count());
        let lr = r * s.dim();
        let x = 3 * w.molecule.natoms() as usize;
        let ProbeOutput {
            sa,
            spans,
            bufs,
            got,
        } = out;
        let (s_x, h_x) = reference_point::one_electron(s);
        let mut m1 = vec![0.0; 3 * q * q];
        metric_derivative_into(&s.aux, &mut m1);
        let charges = point_charges(&w.molecule);
        let seen = sa.run(s, manager, held, lease, |held, p| {
            let roots = download_head(held, &mut bufs.host, &p.roots, lr)?;
            let gamma2_sa = download_head(held, &mut bufs.host, &p.rdms.1, a.pow(4))?;
            upload(held, &mut bufs.host, &s.metric, &mut bufs.metric)?;
            upload(held, &mut bufs.host, &m1, &mut bufs.m1)?;
            let fit = (part(&bufs.metric, 0, q * q), part(&bufs.m1, 0, 3 * q * q));
            let mut into = {
                let [h_eff, eri, ppaa, papa] = &mut bufs.active;
                ActiveSpaceInto {
                    h_eff: part_mut(h_eff, 0, a * a),
                    eri: part_mut(eri, 0, a.pow(4)),
                    ppaa: part_mut(ppaa, 0, m * m * a * a),
                    papa: part_mut(papa, 0, m * m * a * a),
                }
            };
            let e_core = manager.active_space(
                &s.dims,
                &s.basis,
                held,
                (p.h_ao, p.c, m),
                (nc, a),
                w.e_nuc,
                (&mut *p.work, &mut *p.slab),
                &mut into,
            )?;
            // Each root's RDMs and Fock at its one-hot weights.
            let one_hot: Vec<Vec<f64>> = (0..r)
                .map(|root| (0..r).map(|k| f64::from(u8::from(k == root))).collect())
                .collect();
            let (mut built, mut host_rdms) = (Vec::new(), Vec::new());
            for ((weights, matrices), [gamma, gamma2]) in
                one_hot.iter().zip(&mut bufs.matrices).zip(&mut bufs.rdms)
            {
                rdm::rdm12(
                    held.gpu(0),
                    p.sets,
                    CiLayout::Full,
                    weights,
                    &part(&p.roots, 0, lr),
                    &mut part_mut(gamma, 0, a * a),
                    &mut part_mut(gamma2, 0, a.pow(4)),
                    &mut bufs.rdm_scratch,
                )?;
                let [inactive, active, generalized, gradient] = matrices;
                let mut fock_at = Matrices {
                    inactive: part_mut(inactive, 0, m * m),
                    active: part_mut(active, 0, m * m),
                    generalized: part_mut(generalized, 0, m * m),
                    gradient: part_mut(gradient, 0, count),
                };
                let staging = bufs.host.take().expect("the staging is home");
                let (_, staging) = fock::build(
                    manager,
                    (&s.dims, &s.basis),
                    held,
                    (p.h_ao, p.c, m),
                    (nc, a),
                    (e_core, &into),
                    (part(gamma, 0, a * a), part(gamma2, 0, a.pow(4))),
                    (&mut bufs.fock_scratch, staging),
                    &mut fock_at,
                )?;
                bufs.host = Some(staging);
                let g1 = download(held, &mut bufs.host, gamma, a * a)?;
                let g2 = download(held, &mut bufs.host, gamma2, a.pow(4))?;
                host_rdms.push((g1, g2));
                built.push((fock_at, (part(gamma, 0, a * a), part(gamma2, 0, a.pow(4)))));
            }
            let points: Vec<DerivativePoint<'_>> = (built.iter().zip(&one_hot))
                .map(|(built, weights)| DerivativePoint {
                    c: p.c,
                    h: p.h_ao,
                    fock: &built.0,
                    integrals: p.ppaa_papa,
                    rdms: built.1,
                    roots: part(&p.roots, 0, lr),
                    weights,
                })
                .collect();
            macro_rules! inputs {
                ($point:expr, $rdms:expr) => {
                    K2Inputs {
                        basis: (&s.basis, &s.aux),
                        charges: &charges,
                        point: $point,
                        active: (e_core, &into),
                        rdms: $rdms,
                        fit,
                        first: (&s_x, &h_x),
                        lambda: &e.lambda,
                    }
                };
            }
            let each: Vec<K2Inputs<'_>> = (points.iter().zip(&host_rdms))
                .map(|(point, (g1, g2))| inputs!(point, (g1, g2)))
                .collect();
            let average_point = DerivativePoint {
                c: p.c,
                h: p.h_ao,
                fock: p.fock,
                integrals: p.ppaa_papa,
                rdms: p.rdms,
                roots: part(&p.roots, 0, lr),
                weights: &e.weights,
            };
            let average = inputs!(&average_point, (&p.gamma_sa, &gamma2_sa));
            let [o, c, t] = &e.columns;
            let columns = Columns::new((o, c, t), (count, lr), x);
            let mut tenants = spans.take().expect("laid out once").carve(lease);
            let mut parts: [[Vec<f64>; 6]; 2] =
                std::array::from_fn(|_| std::array::from_fn(|_| vec![0.0; x.pow(3)]));
            for (side, parts) in e.sides.iter().zip(&mut parts) {
                let start = Instant::now();
                let [e2, e1, e0, z_terms, koo, mz] = parts;
                casscf::casscf(
                    manager,
                    &s.dims,
                    held,
                    (&mut tenants, &mut *p.relaxed, p.sets),
                    (&average, &each, &columns),
                    (&side.w, &side.z),
                    (
                        &side.lambdas,
                        (&e.kappa.0, &e.kappa.1),
                        &side.shares,
                        &side.x_n,
                    ),
                    [e2, e1, e0, z_terms, koo, mz],
                )?;
                println!("one call: {:.1} s", start.elapsed().as_secs_f64());
            }
            Ok(Got { roots, parts })
        })?;
        *got.get_mut().expect("unpoisoned") = Some(seen);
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
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The head `len` of a device part, down through `staging`.
fn download_head(
    held: &mut Held<'_>,
    staging: &mut Option<PinnedBuf<f64>>,
    from: &fb_core_gpu::device::Part<'_, f64>,
    len: usize,
) -> Result<Vec<f64>> {
    let end = staging.take().expect("the staging is home");
    let end = held
        .gpu(0)
        .stream()
        .download(end, &part(from, 0, len))?
        .sync()?;
    let got = end[..len].to_vec();
    *staging = Some(end);
    Ok(got)
}

fn tag(c: Contraction) -> &'static str {
    match c {
        Contraction::Sc => "sc",
        Contraction::Pc => "pc",
    }
}

/// The probe's plan at the point `p` (the module's "Inputs").
fn probe_at(p: &Point) -> Got {
    let w = &p.water;
    let (m, nc, a) = (w.n_mo, w.n_core, w.n_act);
    let pairs = Pairs::new(m, nc, a).expect("the pairs");
    let (n, count, lr) = (p.coordinates(), pairs.count(), p.roots.len());
    let r = &p.responses;
    let columns = Columns::new((&r.z_o, &r.z_c, &r.theta), (count, lr), n);
    let size = columns.size();
    let mut lambda = vec![0.0; n * size];
    for (i, column) in lambda.chunks_mut(size).enumerate() {
        columns.pack(i, column);
    }
    let sides = [0, 1].map(|k| {
        let qd = &p.qd[k];
        let t = tag(qd.contraction);
        let (_, zx) = read_in(
            "qd_unequal_responses",
            &format!("qd_unequal_responses_zx_{t}.npy"),
        );
        let (shape, b) = read_in(
            "qd_unequal_b_shares",
            &format!("qd_unequal_b_shares_{t}.npy"),
        );
        let n_param = shape[1];
        assert_eq!(
            shape,
            [4, n_param, n],
            "qd_unequal_b_shares_{t}.npy's shape"
        );
        let mut shares = vec![0.0; n * count];
        for c in 0..n {
            for at in 0..count {
                // E_ρ's, Z's and the pairs' parts (`qd::b_shares::PARTS`).
                shares[c * count + at] = (1..4).map(|k| b[(k * n_param + at) * n + c]).sum();
            }
        }
        Side {
            w: qd.w.clone(),
            z: [&qd.z_o[..], &qd.z_c[..], &qd.theta[..]].concat(),
            lambdas: zx[..n * size].to_vec(),
            shares,
            x_n: qd.x.clone(),
        }
    });
    let extra = Extra {
        c: w.c.clone(),
        weights: p.weights.clone(),
        columns: [r.z_o.clone(), r.z_c.clone(), r.theta.clone()],
        lambda,
        kappa: split(&p.tangents.kappa, &pairs, m),
        sides,
    };
    let water = p.water_at(&vec![0.0; n], w.c.clone());
    let plan = water::run_on(water, p.case.bases, Probe, extra);
    let got = plan.output(Probe).got.lock().expect("unpoisoned").take();
    got.expect("the probe ran")
}

/// `t` `n³` at `(A n + B) n + C` along (a, b, c), averaged over the six
/// orderings: the symmetrized tensor's.
fn along(t: &[f64], [a, b, c]: [&[f64]; 3]) -> f64 {
    let n = a.len();
    let once = |[a, b, c]: [&[f64]; 3]| -> f64 {
        let mut sum = 0.0;
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    sum += t[(i * n + j) * n + k] * a[i] * b[j] * c[k];
                }
            }
        }
        sum
    };
    [
        [a, b, c],
        [a, c, b],
        [b, a, c],
        [b, c, a],
        [c, a, b],
        [c, b, a],
    ]
    .into_iter()
    .map(once)
    .sum::<f64>()
        / 6.0
}

/// Check (a) (the module's doc), SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(
    clippy::too_many_lines,
    reason = "the fixtures, then each triple's sum"
)]
fn the_qd_casscf_side_is_the_whole_paths_at_unequal_weights_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = Instant::now();
    let p = Point::unequal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    let got = probe_at(&p);
    println!("the probe: {:.1} s", start.elapsed().as_secs_f64());
    let dim = p.roots.len() / p.weights.len();
    for (k, (mine, theirs)) in got.roots.chunks(dim).zip(p.roots.chunks(dim)).enumerate() {
        let overlap: f64 = mine.iter().zip(theirs).map(|(u, v)| u * v).sum();
        assert!(
            (overlap - 1.0).abs() < 1e-8,
            "root {k}: the plan's is not the point's, overlap {overlap}"
        );
    }
    let inverse_norm =
        Manifest::read("qd_unequal_responses").doc["record"]["operator"]["inverse_norm"]
            .as_f64()
            .expect("‖A⁻¹‖");
    let dirs = directions(&p);
    for (k, contraction) in CONTRACTIONS.into_iter().enumerate() {
        let t = tag(contraction);
        let (_, third) = read_in("qd_unequal_third", &format!("qd_unequal_third_{t}.npy"));
        let (_, multiplier) = read_in(
            "qd_unequal_multiplier",
            &format!("qd_unequal_multiplier_{t}.npy"),
        );
        let skeleton = |array: &str| {
            let (shape, v) = read_in(
                "qd_unequal_skeleton",
                &format!("qd_unequal_skeleton_{array}_{t}.npy"),
            );
            assert_eq!(shape[0], 5, "the skeleton set's columns");
            (shape[1], v)
        };
        let (rows, relaxed) = skeleton("relaxed");
        let (_, moved) = skeleton("relaxed_moved");
        let least_kept = match contraction {
            Contraction::Sc => None,
            Contraction::Pc => Reference::read_case("qd_unequal_", contraction).least_kept,
        };
        for (row, triple) in TRIPLES.iter().enumerate() {
            let d = triple.map(|i| &dirs[i][..]);
            let parts: Vec<f64> = got.parts[k].iter().map(|part| along(part, d)).collect();
            let (k3, k3_bar) = (relaxed[row], relaxed[rows + row]);
            let at = |term: usize, column: usize| third[(row * TERMS + term) * COLUMNS + column];
            let (cas, cas_error) = (
                multiplier[row * CAS.2 + CAS.0],
                multiplier[row * CAS.2 + CAS.1],
            );
            let want = ROWS.iter().map(|&t| at(t, 0)).sum::<f64>() + cas;
            let analytic = k3 + parts.iter().sum::<f64>();
            let summands = (parts.iter().chain([&k3]))
                .chain(ROWS.iter().map(|&t| &third[(row * TERMS + t) * COLUMNS]))
                .fold(cas.abs(), |l, v| l.max(v.abs()));
            let s = inverse_norm * TAU * parts[5].abs().max(cas.abs());
            let kept = least_kept.map_or(0.0, |kept| f64::EPSILON / kept * summands);
            let bar =
                2.0 * (ROWS.iter().map(|&t| at(t, 1)).sum::<f64>() + cas_error) + k3_bar + s + kept;
            let miss = (analytic - want).abs();
            println!(
                "{contraction:?} {triple:?}: k3 {k3:+.8e} (its moved term {:+.3e}), {}; sum \
                 {analytic:+.10e} against {want:+.10e} (e_rho {:+.6e}, orbital {:+.6e}, ci \
                 {:+.6e}, pairs {:+.6e}, cas {cas:+.6e}); miss {miss:.3e}, {:.3} of the bar \
                 {bar:.3e} (S {s:.1e}, kept {kept:.1e})",
                moved[row],
                (NAMES.iter().zip(&parts))
                    .map(|(name, v)| format!("{name} {v:+.6e}"))
                    .collect::<Vec<_>>()
                    .join(", "),
                at(1, 0),
                at(3, 0),
                at(4, 0),
                at(5, 0),
                miss / bar
            );
            assert!(
                miss <= bar,
                "{contraction:?} {triple:?}: the CASSCF side {analytic:e} against {want:e}, off \
                 {miss:e}, past {bar:e}"
            );
        }
    }
    println!("done in {:.1} s", start.elapsed().as_secs_f64());
}
