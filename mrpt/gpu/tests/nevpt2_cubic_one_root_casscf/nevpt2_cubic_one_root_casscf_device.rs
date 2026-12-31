//! `fb_mrpt::nevpt2::cubic::one_root::casscf` (tier 4;
//! `docs/nevpt2_cubic.md`, "One root, assembled", "The bars"), SC and PC,
//! at the harness's one-root point, in one plan there.
//!
//! **The reordering identity**: the four parts, `cas`, `z_terms`,
//! `koo_rows` and `multiplier_z`, against
//! `common::nevpt2_cubic::assembly::assembly_parts`' (`cas_probe`'s plan
//! and `z_probe`'s two, the plans those four come from), within
//! 1e-10 of the part's largest element, under PC plus ε / kept of it: the
//! same terms in another order through the device's reductions, and the
//! kept span's repeatability across plans. Its inputs are the assembly's:
//! the CP columns, the Lagrangian's (Z, z), the committed (Z, z)^C
//! (`responses_zx_<scheme>.npy`), the tangents' κ and b^A's E_cas and Z
//! shares (`b_shares_<scheme>.npy`). Under SC each stack is projected
//! into the molecule's plane a column at a time (`total::in_plane`), and
//! the parts on every index, as the assembly projects its own: the parts'
//! integral derivatives are over the unit Cartesians. Agreement with the
//! directional reference is the assembly's check (a).
//!
//! **`z_terms`' bar** is ε (N + κ(M)) Σ|summands| at the largest: two
//! evaluations, each within half of it, compared at one (Z, z) and one set
//! of columns. The summands are its three groups' magnitudes and k = 2's
//! stencil's, Σ_k |w_k / h| |V_k| (`df_cubic::k2_z_magnitude`), all from
//! this plan, under SC through |P| on every index: the group's
//! second-order values are a central difference at step h, whose points
//! cancel at about h⁻¹ times the share. The two factors:
//! - **N, the reductions'**, `n_ao² n_aux`: the longest, a value's over the
//!   AO pairs and the aux functions, N u of its terms' magnitudes in any
//!   order (u = ε / 2).
//! - **κ(M), the fit's**: every point V_k solves against the aux metric's
//!   factor again, and a solve moves each fitted coefficient by about
//!   ε κ(M) of itself (`fb-mcscf`'s `cubic_explicit_fit_device.rs`, "One
//!   evaluation's rounding"; `sa_terms_transition_device.rs` takes the same
//!   stencil's bar from it). κ(M) is computed here from the metric.
//!
//! Each plan solves its CASSCF point again, to `SA_POINT_TOL_GRAD`. That
//! moves every stencil point alike, so the share by first order in the
//! tolerance, not h⁻¹ times it, and the bar leaves it out.
//!
//! Slow: the assembly's three plans and this one.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::Mutex;
use std::time::Instant;

use common::nevpt2_cubic::assembly::{assembly_parts, in_plane_stack, projected, split};
use common::nevpt2_cubic::point::{self, Point};
use common::nevpt2_cubic::read;
use common::nevpt2_cubic::total::{self, Reference};
use common::nevpt2_reference_point::{self as reference_point, GAUGE};
use common::nevpt2_water::{
    self as water, Cas, Contraction, EriS, Run, SA_POINT_TOL_GRAD, Sa, Shared,
};
use common::pass::{download_part, upload};
use fb_core::dense::jacobi;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::ActiveSpaceInto;
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative::Point as DerivativePoint;
use fb_mcscf::df_cubic::{
    self, K2Average, K2Inputs, K2Spans, K10Inputs, K10Spans, k0_z, k1_z, k2_z, k2_z_magnitude,
};
use fb_mcscf::hessian_response::Columns;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::{exy, hessian_explicit, sa_terms};
use fb_mrpt::nevpt2::cubic::cas_parts;
use fb_mrpt::nevpt2::cubic::one_root::casscf::{self, Spans};

use crate::common;

/// The one root's weight.
const WEIGHTS: [f64; 1] = [1.0];
/// The parts `casscf` returns, in its order, by the assembly's names.
const NAMES: [&str; 4] = ["cas", "z_terms", "koo_rows", "multiplier_z"];
/// The bar, of each part's largest element: the same terms summed in
/// another order.
const SAME: f64 = 1e-10;

/// What the probe takes, every stack a column a coordinate: C₀; the CP
/// columns, apart and packed; the Lagrangian's (Z, z), packed; (Z, z)^C;
/// (κ_nr, κ_oo); b^A's E_cas and Z shares summed; X_N.
struct Extra {
    c: Vec<f64>,
    columns: (Vec<f64>, Vec<f64>),
    lambda: Vec<f64>,
    z: Vec<f64>,
    lambdas: Vec<f64>,
    kappa: (Vec<f64>, Vec<f64>),
    shares: Vec<f64>,
    x_n: Vec<f64>,
}

/// What the probe saw: the root, the four parts, and `z_terms`' three
/// groups (k = 2, 1, 0) apart, each from its own accumulator, k = 2's
/// stencil's magnitudes (`k2_z_magnitude`), and the aux metric's
/// condition number κ(M).
#[derive(Default)]
struct Got {
    root: Vec<f64>,
    parts: [Vec<f64>; 4],
    groups: [Vec<f64>; 3],
    stencil: Vec<f64>,
    condition: f64,
}

/// gpu0's buffers: the metric and M¹, the active space's four, and the
/// host staging.
struct Bufs {
    metric: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    active: [DeviceBuf<f64>; 4],
    host: Option<PinnedBuf<f64>>,
}

struct ProbeOutput {
    sa: Sa,
    spans: Option<Spans>,
    groups: Option<(K2Spans, K10Spans)>,
    bufs: Bufs,
    got: Mutex<Option<Got>>,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Extra>> for Probe {
    const NAME: &'static str = "one_root_casscf";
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
        let (m, a, q) = (w.n_mo, w.n_act, s.dims.n_aux);
        let n_atom = w.molecule.natoms() as usize;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &WEIGHTS)?
            .started_at(s.extra.c.clone())
            .converged_to(SA_POINT_TOL_GRAD)
            .gauged(GAUGE);
        let sets = (s.alpha.clone(), s.beta.clone());
        let spans = Spans::new(
            (&mut device, &mut pinned),
            (&s.dims, n_atom),
            (m, w.n_core, a),
            &sets,
            n_atom,
        )?;
        let groups = cas_parts::spans(
            (&mut device, &mut pinned),
            (&s.dims, n_atom),
            (m, w.n_core, a),
            &sets,
            &[1.0],
            n_atom,
        )?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        common::lock_eri_and_every_gpu(budget);
        let host = [3 * q * q, a.pow(4), s.dim()]
            .into_iter()
            .fold(0, usize::max);
        let dev = |len: usize| budget.device(0, len.max(1));
        Ok(ProbeOutput {
            sa,
            spans: Some(spans),
            groups: Some(groups),
            bufs: Bufs {
                metric: dev(q * q),
                m1: dev(3 * q * q),
                active: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(dev),
                host: Some(budget.pinned(0, host)),
            },
            got: Mutex::new(None),
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the probe's response and its body in the order its buffers are written"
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
        let (dim, count) = (s.dim(), s.count());
        let x = 3 * w.molecule.natoms() as usize;
        let ProbeOutput {
            sa,
            spans,
            groups,
            bufs,
            got,
        } = out;
        let (s_x, h_x) = reference_point::one_electron(s);
        let mut m1 = vec![0.0; 3 * q * q];
        metric_derivative_into(&s.aux, &mut m1);
        let charges = point_charges(&w.molecule);
        let seen = sa.run(s, manager, held, lease, |held, p| {
            let root = download_part(held, &mut bufs.host, &p.roots, dim)?;
            let gamma = download_part(held, &mut bufs.host, &p.rdms.0, a * a)?;
            let gamma2 = download_part(held, &mut bufs.host, &p.rdms.1, a.pow(4))?;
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
            let point = DerivativePoint {
                c: p.c,
                h: p.h_ao,
                fock: p.fock,
                integrals: p.ppaa_papa,
                rdms: p.rdms,
                roots: part(&p.roots, 0, dim),
                weights: &WEIGHTS,
            };
            let input = K2Inputs {
                basis: (&s.basis, &s.aux),
                charges: &charges,
                point: &point,
                active: (e_core, &into),
                rdms: (&gamma, &gamma2),
                fit,
                first: (&s_x, &h_x),
                lambda: &e.lambda,
            };
            let columns = Columns::new((&e.columns.0, &e.columns.1, &[]), (count, dim), x);
            let mut tenants = spans.take().expect("laid out once").carve(lease);
            let mut parts: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; x.pow(3)]);
            let [cas, z_terms, koo, multiplier_z] = &mut parts;
            casscf::casscf(
                manager,
                &s.dims,
                held,
                (&mut tenants, &mut *p.relaxed, p.sets),
                (&input, &columns),
                &e.z,
                (&e.lambdas, (&e.kappa.0, &e.kappa.1), &e.shares, &e.x_n),
                [cas, z_terms, koo, multiplier_z],
            )?;
            // z_terms' groups apart, as `cas_parts::groups` calls them.
            let zero = vec![0.0; e.lambda.len()];
            let (k2, k10) = groups.take().expect("laid out once");
            let (mut k2, mut k10) = (k2.carve(lease), k10.carve(lease));
            let average = K2Average {
                point: &point,
                rdms: (&gamma, &gamma2),
                z: &e.z,
                zx: &zero,
            };
            let operators = K10Inputs {
                basis: input.basis,
                h_c: (point.h, point.c),
                roots: point.roots,
                first: input.first,
                m1: fit.1,
                lambda: &e.lambda,
                z: Some((&e.z, &zero)),
            };
            let mut groups: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; x.pow(3)]);
            let [two, one, none] = &mut groups;
            k2_z(
                manager,
                &s.dims,
                held,
                (&mut k2, &mut *p.spare, p.sets),
                &input,
                &average,
                0..x,
                two,
            )?;
            k1_z(manager, &s.dims, held, (&mut k10, p.sets), &operators, one)?;
            k0_z(manager, &s.dims, held, (&mut k10, p.sets), &operators, none)?;
            let mut stencil = vec![0.0; x.pow(3)];
            k2_z_magnitude(
                manager,
                &s.dims,
                held,
                (&mut k2, &mut *p.spare, p.sets),
                &input,
                &average,
                0..x,
                &mut stencil,
            )?;
            Ok(Got {
                root,
                parts,
                groups,
                stencil,
                condition: condition(&s.metric, q),
            })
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

/// The condition number of the symmetric positive `n × n` `a`.
fn condition(a: &[f64], n: usize) -> f64 {
    let (mut d, mut vectors) = (a.to_vec(), vec![0.0; n * n]);
    jacobi(&mut d, &mut vectors, n);
    let spectrum = d.iter().step_by(n + 1);
    let largest = spectrum.clone().fold(0.0_f64, |l, v| l.max(*v));
    largest / spectrum.fold(f64::INFINITY, |l, v| l.min(*v))
}

/// The probe's plan at the point `p` (the module's inputs).
fn probe_at(p: &Point) -> Got {
    let tag = match p.contraction {
        Contraction::Sc => "sc",
        Contraction::Pc => "pc",
    };
    let w = &p.water;
    let (m, nc, a) = (w.n_mo, w.n_core, w.n_act);
    let pairs = Pairs::new(m, nc, a).expect("the pairs");
    let (n, count, dim) = (p.coordinates(), pairs.count(), p.root.len());
    let size = count + dim;

    let r = &p.responses;
    let (z_o, z_c) = (
        in_plane_stack(p, &r.z_o, count),
        in_plane_stack(p, &r.z_c, dim),
    );
    let columns = Columns::new((&z_o, &z_c, &[]), (count, dim), n);
    let mut lambda = vec![0.0; n * size];
    for (i, column) in lambda.chunks_mut(size).enumerate() {
        columns.pack(i, column);
    }
    let (_, zx) = read(&format!("responses_zx_{tag}.npy"));
    let (nr, oo) = split(&p.tangents.kappa, &pairs, m);
    let (shape, b) = read(&format!("b_shares_{tag}.npy"));
    let n_param = shape[1];
    assert_eq!(shape, [3, n_param, n], "b_shares_{tag}.npy's shape");
    let mut shares = vec![0.0; n * count];
    for c in 0..n {
        for at in 0..count {
            shares[c * count + at] = b[(n_param + at) * n + c] + b[(2 * n_param + at) * n + c];
        }
    }
    let extra = Extra {
        c: p.water.c.clone(),
        lambda,
        columns: (z_o, z_c),
        z: [&p.multipliers.z_o[..], &p.multipliers.z_c[..]].concat(),
        lambdas: in_plane_stack(p, &zx[..n * size], size),
        kappa: (in_plane_stack(p, &nr, m * m), in_plane_stack(p, &oo, m * m)),
        shares: in_plane_stack(p, &shares, count),
        x_n: p.multipliers.x.clone(),
    };
    let water = p.water_at(&vec![0.0; n], p.water.c.clone());
    let plan = water::run_on(water, point::BASES, Probe, extra);
    let got = plan.output(Probe).got.lock().expect("unpoisoned").take();
    got.expect("the probe ran")
}

/// The reordering identity (the module's doc), SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_one_plans_casscf_parts_are_the_assemblys_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for contraction in [Contraction::Sc, Contraction::Pc] {
        let start = Instant::now();
        let p = Point::build(contraction);
        let n = p.coordinates();
        let mut got = probe_at(p);
        let overlap: f64 = got.root.iter().zip(&p.root).map(|(u, v)| u * v).sum();
        println!(
            "{contraction:?}: the point and the plan, {:.1} s; the roots' overlap {overlap}",
            start.elapsed().as_secs_f64()
        );
        assert!(
            (overlap - 1.0).abs() < 1e-8,
            "{contraction:?}: the plan's root is not the point's, overlap {overlap}"
        );
        // z_terms' summands: its three groups' magnitudes and k = 2's
        // stencil's, elementwise.
        let stencil_largest = got.stencil.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        let mut summands = got.stencil.clone();
        for group in &got.groups {
            summands
                .iter_mut()
                .zip(group)
                .for_each(|(t, g)| *t += g.abs());
        }
        if contraction == Contraction::Sc {
            let mut proj = vec![0.0; n * n];
            for x in 0..n {
                let mut e = vec![0.0; n];
                e[x] = 1.0;
                for (y, v) in total::in_plane(p, &e).into_iter().enumerate() {
                    proj[y * n + x] = v;
                }
            }
            for part in &mut got.parts {
                *part = projected(part, &proj, n);
            }
            // |P| on every index bounds the projected sum's magnitudes.
            let abs: Vec<f64> = proj.iter().map(|x| x.abs()).collect();
            summands = projected(&summands, &abs, n);
        }
        // ε (N + κ(M)) Σ|summands| (the module's doc), at the largest.
        let w = &p.water;
        let (n_ao, n_aux) = (w.c.len() / w.n_mo, p.b_mo.len() / (w.n_mo * w.n_mo));
        let reduction = (n_ao * n_ao * n_aux) as f64;
        let largest_summand = summands.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        let z_bar = f64::EPSILON * (reduction + got.condition) * largest_summand;
        let want = assembly_parts(p, &NAMES);
        println!(
            "{contraction:?}: the assembly, {:.1} s",
            start.elapsed().as_secs_f64()
        );
        let kept = match contraction {
            Contraction::Sc => 0.0,
            Contraction::Pc => {
                (Reference::read(contraction).least_kept).map_or(0.0, |k| f64::EPSILON / k)
            }
        };
        for ((name, part), reference) in NAMES.iter().zip(&got.parts).zip(&want) {
            let largest = reference.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
            let miss = (part.iter().zip(reference)).fold(0.0_f64, |l, (u, v)| l.max((u - v).abs()));
            let bar = match *name {
                "z_terms" => z_bar + kept * largest,
                _ => (SAME + kept) * largest,
            };
            if *name == "z_terms" {
                println!(
                    "{contraction:?} z_terms: Σ|summands| at its largest {largest_summand:.3e} \
                     (k = 2's stencil's {stencil_largest:.3e}), N = n_ao² n_aux = {reduction:.0}, \
                     κ(M) = {:.3e}, the miss {:.3e} ε Σ|summands|",
                    got.condition,
                    miss / (f64::EPSILON * largest_summand)
                );
            }
            println!(
                "{contraction:?} {name}: |casscf − the assembly's| {miss:.3e} of the largest \
                 {largest:.3e}, {:.3} of the bar {bar:.3e}",
                miss / bar
            );
            assert!(
                largest > 0.0 && miss <= bar,
                "{contraction:?} {name}: off by {miss:e}, past {bar:e} of {largest:e}"
            );
        }
        println!(
            "{contraction:?}: done in {:.1} s",
            start.elapsed().as_secs_f64()
        );
    }
}
