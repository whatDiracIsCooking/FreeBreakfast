//! `fb_mcscf::nevpt2::cubic::multiplier_z` over
//! `sa_terms::Tenants::z_terms` (tier 4; `docs/nevpt2_cubic.md`, "The
//! 2n+1 form", "The κ_oo rows at third order"; `docs/nevpt2_hessian.md`,
//! "The Z terms"), SC and PC, at the harness's one-root point, in one plan
//! there laid out as `nevpt2_cubic_multiplier_gcas_device`'s.
//!
//! - **Check (a)**: at the committed first-order multipliers (Z, z)^C
//!   (`responses_zx_<scheme>.npy`), every C one run, the tensor contracted
//!   along the straight set's triples, plus eq. koo3's κ_oo product of each
//!   split, −½ ⟨Ĝ_λ^w, [κ_nr^u, κ_oo^v] + [κ_nr^v, κ_oo^u]⟩ at λ^w = Σ_C
//!   w_C λ^C (the harness's path carries κ_oo, D^nr does not; Ĝ_λ as
//!   `nevpt2_cubic_multiplier_gcas_device` builds it), against the
//!   multiplier set's g_cas share (`multiplier_<scheme>.npy`'s `cas`),
//!   within twice its recorded bar (`cas_error`, the multipliers' bars
//!   through it) plus ‖A⁻¹‖ τ of the largest of the share, the tensor's and
//!   the product's. Both sides take the same committed multipliers, so the
//!   miss is printed against the sum's own difference bar too.
//! - **Check (b)**: at seeded multipliers over a run of two coordinates,
//!   the tensor against the Hessian's Z terms one multiplier at a time
//!   (`lxy`, `lxl` against the columns in both orders and `apply`, as
//!   `nevpt2_cubic_multiplier_gcas_device` takes them), summed over the
//!   splits here: the same arithmetic, within [`SAME`] of the largest.
//!
//! Slow: `nevpt2_cubic_multiplier_device`'s fast case is the harness's.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::ops::Range;
use std::sync::Mutex;

use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::ActiveSpaceInto;
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative::{self, Point as DerivativePoint};
use fb_mcscf::hessian_response::Columns;
use fb_mcscf::nevpt2::cubic::multiplier_z;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::third_derivative::{self, Rotations, ThirdDerivative};
use fb_mcscf::{exy, hessian_explicit, sa_terms};

use crate::common;

use common::fd;
use common::nevpt2_cubic;
use common::nevpt2_cubic::point::{self, Point};
use common::pass::{download, upload};
use common::reference_point::{self, GAUGE};
use common::water::{self, Cas, Contraction, EriS, Run, SA_POINT_TOL_GRAD, Sa, Shared};

use super::nevpt2_cubic_multiplier_device::read;
use super::nevpt2_cubic_multiplier_gcas_device::{bilinear, commutator, download_part, inner};
use super::nevpt2_cubic_straight_device::{TRIPLES, directions};

/// The one root's weight.
const WEIGHTS: [f64; 1] = [1.0];
/// Check (b)'s run of coordinates and its multipliers' seeds.
const RUN: Range<usize> = 2..4;
const SEEDS: [u64; 2] = [52_360, 52_361];
/// The response's residual τ, every column's.
const TAU: f64 = 1e-10;
/// Check (b)'s bar, of the largest element: the same terms summed in
/// another order.
const SAME: f64 = 1e-10;
/// The multiplier set's row: its g_cas share, that share's bar, and the
/// row's length; the sum's own difference bar, without the multipliers'.
const CAS: (usize, usize, usize) = (3, 4, 11);
const DIFFERENCE: usize = 2;

/// What the probe takes: C₀, the CP columns, the committed λ^C (each in
/// the operator's layout) and check (b)'s seeded multipliers.
struct Extra {
    c: Vec<f64>,
    z_o: Vec<f64>,
    z_c: Vec<f64>,
    lambdas: Vec<Vec<f64>>,
    seeded: Vec<Vec<f64>>,
}

/// What the probe saw: the root; check (a)'s tensor and each λ^C's Ĝ
/// (`n_mo²` column-major); check (b)'s tensor and its multipliers' Z terms
/// one at a time (L_AB, I^x Z in both orders, x^xᵀ T x^y).
#[derive(Default)]
pub(crate) struct Got {
    root: Vec<f64>,
    pub(crate) a: Vec<f64>,
    pub(crate) hats: Vec<Vec<f64>>,
    b: Vec<f64>,
    one: Vec<[Vec<f64>; 3]>,
}

struct Spans {
    explicit: Option<hessian_explicit::Spans>,
    walk: Option<derivative::Spans>,
    op: Option<third_derivative::Spans>,
    connection: Option<exy::Spans>,
    terms: Option<sa_terms::Spans>,
}

/// gpu0's buffers: the metric and M¹, a multiplier in the operator's
/// layout, the columns and their Y, the active space's four, a coupled
/// product's column and rows, γ and the RDM's scratch.
struct Bufs {
    metric: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    v: DeviceBuf<f64>,
    y: DeviceBuf<f64>,
    active: [DeviceBuf<f64>; 4],
    coupled: [DeviceBuf<f64>; 4],
    gamma: DeviceBuf<f64>,
    scratch: DeviceBuf<f64>,
    host: Option<PinnedBuf<f64>>,
}

struct ProbeOutput {
    sa: Sa,
    spans: Spans,
    bufs: Bufs,
    got: Mutex<Option<Got>>,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Extra>> for Probe {
    const NAME: &'static str = "multiplier_z";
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
        let (m, nc, a, q) = (w.n_mo, w.n_core, w.n_act, s.dims.n_aux);
        let (dim, count) = (s.dim(), s.count());
        let n_atom = w.molecule.natoms() as usize;
        let x = 3 * n_atom;
        let orbitals = (m, nc, a);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The explicit pass's tenants at the region's start, laid first.
        let explicit = hessian_explicit::Spans::new(&s.dims, n_atom, orbitals, 1).with_rotation();
        let _: Span<u8> = device.span(explicit.gpu0().0);
        let _: Span<u8> = pinned.span(explicit.gpu0().1);
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &WEIGHTS)?
            .started_at(s.extra.c.clone())
            .converged_to(SA_POINT_TOL_GRAD)
            .gauged(GAUGE);
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let walk = derivative::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            &sizing,
            orbitals,
            (1, 1),
        )
        .with_rotation((&mut device, &mut pinned));
        let op = third_derivative::Spans::new(
            (&mut device, &mut pinned),
            &s.dims,
            (&s.alpha, &s.beta),
            orbitals,
            1,
        )?;
        let connection = exy::Spans::new((&mut device, &mut pinned), &s.dims, n_atom, orbitals, 1)
            .with_rotation(&mut device);
        let terms = sa_terms::Spans::with_rotations(
            (&mut device, &mut pinned),
            &s.dims,
            orbitals,
            (dim, &WEIGHTS),
            (1, 1),
            Rotations::Unequal,
        )?
        .with_terms((&mut device, &mut pinned), n_atom);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        water::lock_eri_and_every_gpu(budget);
        let (m2, size) = (m * m, count + dim);
        let host = [3 * q * q, x * size, a * a, dim]
            .into_iter()
            .fold(0, usize::max);
        let dev = |len: usize| budget.device(0, len.max(1));
        Ok(ProbeOutput {
            sa,
            spans: Spans {
                explicit: Some(explicit),
                walk: Some(walk),
                op: Some(op),
                connection: Some(connection),
                terms: Some(terms),
            },
            bufs: Bufs {
                metric: dev(q * q),
                m1: dev(3 * q * q),
                z: dev(size),
                v: dev(x * size),
                y: dev(x * size),
                active: [a * a, a.pow(4), m2 * a * a, m2 * a * a].map(dev),
                coupled: [count, dim, count, dim].map(dev),
                gamma: dev(a * a),
                scratch: dev(rdm::scratch_len(a, dim)),
                host: Some(budget.pinned(0, host)),
            },
            got: Mutex::new(None),
        })
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the two checks' runs and the Ĝ, in order"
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
        let (m2, size) = (m * m, count + dim);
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
        let pairs = Pairs::new(m, nc, a)?;
        let seen = sa.run(s, manager, held, lease, |held, p| {
            let mut seen = Got {
                root: download_part(held, &mut bufs.host, &p.roots, dim)?,
                ..Got::default()
            };
            upload(held, &mut bufs.host, &s.metric, &mut bufs.metric)?;
            upload(held, &mut bufs.host, &m1, &mut bufs.m1)?;
            let fit = (part(&bufs.metric, 0, q * q), part(&bufs.m1, 0, 3 * q * q));

            // Ĝ_λ at each λ^C (`nevpt2_cubic_multiplier_gcas_device`'s).
            for column in &e.lambdas {
                let host = &mut bufs.host;
                let [x_o, x_c, y_o, y_c] = &mut bufs.coupled;
                upload(held, host, &column[..count], x_o)?;
                upload(held, host, &column[count..], x_c)?;
                p.relaxed.apply_coupled(
                    held,
                    1,
                    (&part(x_o, 0, count), &part(x_c, 0, dim), &[]),
                    (
                        &mut part_mut(y_o, 0, count),
                        &mut part_mut(y_c, 0, dim),
                        &mut [],
                    ),
                )?;
                rdm::trans_rdm1(
                    held.gpu(0),
                    p.sets,
                    CiLayout::Full,
                    &part(y_c, 0, dim),
                    &part(&p.roots, 0, dim),
                    &mut part_mut(&mut bufs.gamma, 0, a * a),
                    &mut bufs.scratch,
                )?;
                let rows = download(held, host, y_o, count)?;
                let gamma = download(held, host, &bufs.gamma, a * a)?;
                let mut hat = vec![0.0; m2];
                for qq in 0..m {
                    for pp in qq + 1..m {
                        if let Some(at) = pairs.position(pp, qq) {
                            hat[pp + m * qq] = rows[at];
                            hat[qq + m * pp] = -rows[at];
                        }
                    }
                }
                for t in 0..a {
                    for u in 0..a {
                        hat[nc + t + m * (nc + u)] = 2.0 * (gamma[t * a + u] - gamma[u * a + t]);
                    }
                }
                seen.hats.push(hat);
            }

            let columns = Columns::new((&e.z_o, &e.z_c, &[]), (count, dim), x);
            let mut walk = spans.walk.take().expect("laid out once").carve(lease);
            let mut op_tenants = spans.op.take().expect("laid out once").carve(lease);
            let mut terms = spans.terms.take().expect("laid out once").carve(lease);
            let mut connection = spans.connection.take().expect("laid out once").carve(lease);
            let mut explicit = spans.explicit.take().expect("laid out once").carve(lease);
            let mut into = {
                let [h_eff, eri, ppaa, papa] = &mut bufs.active;
                ActiveSpaceInto {
                    h_eff: part_mut(h_eff, 0, a * a),
                    eri: part_mut(eri, 0, a.pow(4)),
                    ppaa: part_mut(ppaa, 0, m2 * a * a),
                    papa: part_mut(papa, 0, m2 * a * a),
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
            let bases = (&s.dims, (&s.basis, &s.aux));

            // The two runs through `multiplier_z`.
            let mut block = vec![0.0; x * x];
            for (run, tensor) in [(0..x, &mut seen.a), (RUN, &mut seen.b)] {
                *tensor = vec![0.0; x * x * x];
                let start = run.start;
                let lambdas = match start {
                    0 => &e.lambdas,
                    _ => &e.seeded,
                };
                multiplier_z(
                    run,
                    &mut block,
                    |c, block| {
                        let lambda = &lambdas[c - start];
                        upload(held, &mut bufs.host, lambda, &mut bufs.z)?;
                        let mut op = ThirdDerivative::with_rotations(
                            manager,
                            (&s.dims, &s.basis),
                            held,
                            (p.c, p.h_ao),
                            p.sets,
                            (part(&p.roots, 0, dim), &WEIGHTS),
                            part(&bufs.z, 0, size),
                            &mut op_tenants,
                            Rotations::Unequal,
                        )?;
                        terms.z_terms(
                            manager,
                            bases,
                            held,
                            (&mut walk, &mut *p.spare, p.sets),
                            (&mut connection, &mut explicit),
                            &mut op,
                            (&s_x, &h_x, &charges),
                            fit,
                            &point,
                            (e_core, &into),
                            (&columns, lambda),
                            block,
                        )
                    },
                    tensor,
                )?;
            }

            // Check (b)'s multipliers' Z terms one at a time.
            for lambda in &e.seeded {
                let host = &mut bufs.host;
                upload(held, host, lambda, &mut bufs.z)?;
                let mut op = ThirdDerivative::with_rotations(
                    manager,
                    (&s.dims, &s.basis),
                    held,
                    (p.c, p.h_ao),
                    p.sets,
                    (part(&p.roots, 0, dim), &WEIGHTS),
                    part(&bufs.z, 0, size),
                    &mut op_tenants,
                    Rotations::Unequal,
                )?;
                let mut lxl = vec![0.0; x * size];
                terms.lxl(
                    manager,
                    bases,
                    held,
                    (&mut walk, &mut op),
                    (&s_x, &h_x),
                    fit.1,
                    p.c,
                    None,
                    &mut lxl,
                )?;
                let mut packed = vec![0.0; x * size];
                for i in 0..x {
                    columns.pack(i, &mut packed[i * size..(i + 1) * size]);
                }
                upload(held, host, &packed, &mut bufs.v)?;
                op.apply(
                    held,
                    x,
                    &part(&bufs.v, 0, x * size),
                    &mut part_mut(&mut bufs.y, 0, x * size),
                )?;
                let y = download(held, host, &bufs.y, x * size)?;
                let (mut z_lx, mut z_third) = (vec![0.0; x * x], vec![0.0; x * x]);
                for i in 0..x {
                    for j in 0..x {
                        let (lxl_i, lxl_j) = (&lxl[i * size..][..size], &lxl[j * size..][..size]);
                        z_lx[i * x + j] = columns.dot(j, lxl_i) + columns.dot(i, lxl_j);
                        z_third[i * x + j] = columns.dot(i, &y[j * size..][..size]);
                    }
                }
                let mut l_ab = vec![0.0; x * x];
                terms.lxy(
                    manager,
                    bases,
                    held,
                    (&mut walk, &mut *p.spare, p.sets),
                    (&mut connection, &mut explicit),
                    (&s_x, &h_x, &charges),
                    fit,
                    &point,
                    (e_core, &into),
                    lambda,
                    &mut l_ab,
                )?;
                seen.one.push([l_ab, z_lx, z_third]);
            }
            Ok(seen)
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

/// The probe's plan at the point `p`, at the committed (Z, z)^C `zx`
/// (`[2][3 n_atom][count + dim]`, value then bar).
pub(crate) fn probe_at(p: &Point, zx: &[f64]) -> Got {
    let r = &p.responses;
    let (x, size) = (
        p.coordinates(),
        p.multipliers.z_o.len() + p.multipliers.z_c.len(),
    );
    let extra = Extra {
        c: p.water.c.clone(),
        z_o: r.z_o.clone(),
        z_c: r.z_c.clone(),
        lambdas: zx[..x * size].chunks(size).map(<[f64]>::to_vec).collect(),
        seeded: SEEDS.map(|seed| fd::direction(seed, size)).to_vec(),
    };
    let water = p.water_at(&vec![0.0; p.coordinates()], p.water.c.clone());
    let plan = water::run_on(water, point::BASES, Probe, extra);
    let got = plan.output(Probe).got.lock().expect("unpoisoned").take();
    got.expect("the probe ran")
}

/// Σ_(AB|C) of the one-coordinate blocks `blocks` over `run`, `n³`.
fn splits(blocks: &[Vec<f64>], run: Range<usize>, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n * n];
    for (block, c) in blocks.iter().zip(run) {
        for a in 0..n {
            for b in 0..n {
                let v = block[a * n + b];
                out[(a * n + b) * n + c] += v;
                out[(c * n + a) * n + b] += v;
                out[(a * n + c) * n + b] += v;
            }
        }
    }
    out
}

/// Checks (a) and (b) (the module's doc), SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_multiplier_z_terms_are_the_fixtures_share_and_the_hessians_z_terms_sc_and_pc() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let record = &nevpt2_cubic::Manifest::read("responses").doc["record"];
    for (contraction, tag) in [(Contraction::Sc, "sc"), (Contraction::Pc, "pc")] {
        let start = std::time::Instant::now();
        let p = Point::build(contraction);
        let (_, zx) = read(&format!("responses_zx_{tag}.npy"));
        let got = probe_at(&p, &zx);
        let n = p.coordinates();
        let w = &p.water;
        let (m, nc, a) = (w.n_mo, w.n_core, w.n_act);
        let pairs = Pairs::new(m, nc, a).expect("the pairs");
        let overlap: f64 = got.root.iter().zip(&p.root).map(|(u, v)| u * v).sum();
        println!(
            "{contraction:?}: the point and the probe, {:.1} s; the roots' overlap {overlap}",
            start.elapsed().as_secs_f64()
        );
        assert!(
            (overlap - 1.0).abs() < 1e-8,
            "{contraction:?}: the plan's root is not the point's, overlap {overlap}"
        );

        // Check (b).
        let blocks: Vec<Vec<f64>> = (got.one.iter())
            .map(|[l, x, t]| (0..n * n).map(|i| l[i] + x[i] + t[i]).collect())
            .collect();
        let want = splits(&blocks, RUN, n);
        let largest = want.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        let miss = (got.b.iter().zip(&want)).fold(0.0_f64, |l, (u, v)| l.max((u - v).abs()));
        println!(
            "{contraction:?} (b): |multiplier_z − the Z terms one at a time| {miss:.3e} of the \
             largest {largest:.3e}"
        );
        assert!(
            largest > 0.0 && miss <= SAME * largest,
            "{contraction:?} (b): off by {miss:e}, past {SAME:e} of {largest:e}"
        );

        // Check (a).
        let inverse_norm = record[tag]["inverse_norm"].as_f64().expect("‖A⁻¹‖");
        let (shape, rows) = read(&format!("multiplier_{tag}.npy"));
        assert_eq!(shape, [TRIPLES.len(), CAS.2], "{tag}'s multiplier rows");
        let split = |kappa: &[f64]| -> (Vec<f64>, Vec<f64>) {
            let (mut nr, mut oo) = (kappa.to_vec(), kappa.to_vec());
            for qq in 0..m {
                for pp in 0..m {
                    let at = pp + m * qq;
                    match pp != qq && pairs.position(pp.max(qq), pp.min(qq)).is_some() {
                        true => oo[at] = 0.0,
                        false => nr[at] = 0.0,
                    }
                }
            }
            (nr, oo)
        };
        let dirs = directions(&p);
        let kappas: Vec<(Vec<f64>, Vec<f64>)> =
            dirs.iter().map(|d| split(&p.along(d).kappa)).collect();
        let hat = |d: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0; m * m];
            for (h, wc) in got.hats.iter().zip(d) {
                out.iter_mut().zip(h).for_each(|(o, v)| *o += wc * v);
            }
            out
        };
        for (row, [i, j, k]) in TRIPLES.iter().enumerate() {
            let (cas, bar) = (rows[row * CAS.2 + CAS.0], rows[row * CAS.2 + CAS.1]);
            let own = rows[row * CAS.2 + DIFFERENCE];
            let (da, db, dc) = (&dirs[*i], &dirs[*j], &dirs[*k]);
            let mut tensor = 0.0;
            for (c, wc) in dc.iter().enumerate() {
                let slice: Vec<f64> = (0..n * n).map(|ab| got.a[ab * n + c]).collect();
                tensor += wc * bilinear(&slice, (da, db));
            }
            let mut koo = 0.0;
            for (u, v, single) in [(*i, *j, *k), (*j, *k, *i), (*i, *k, *j)] {
                let ((pu, qu), (pv, qv)) = (&kappas[u], &kappas[v]);
                let mut pq = commutator(pu, qv, m);
                pq.iter_mut()
                    .zip(commutator(pv, qu, m))
                    .for_each(|(x, y)| *x += y);
                koo += -0.5 * inner(&hat(&dirs[single]), &pq, m);
            }
            let largest = [cas, tensor, koo]
                .iter()
                .fold(0.0_f64, |l, v| l.max(v.abs()));
            let allowance = 2.0 * bar + inverse_norm * TAU * largest;
            let miss = (tensor + koo - cas).abs();
            println!(
                "{contraction:?} (a) ({i}, {j}, {k}): share {cas:.10e} ± {bar:.2e}; tensor \
                 {tensor:.6e}, the κ_oo product {koo:.6e}; miss {miss:.3e}, {:.3} of the \
                 allowance {allowance:.3e}; without the product {:.3e} allowances; the miss \
                 {:.3e} of the sum's own difference bar {own:.2e}",
                miss / allowance,
                (tensor - cas).abs() / allowance,
                miss / own
            );
            assert!(
                miss <= allowance,
                "{contraction:?} (a) ({i}, {j}, {k}): the tensor plus the κ_oo product \
                 {:e} against the share {cas:e}, past {allowance:e}",
                tensor + koo
            );
        }
        println!(
            "{contraction:?}: done in {:.1} s",
            start.elapsed().as_secs_f64()
        );
    }
}
