//! `common::nevpt2_cubic::multiplier`'s g_cas share against the NEVPT2
//! Hessian's Z terms (tier 4; `docs/nevpt2_cubic.md`, "The 2n+1 form",
//! "The bars"; `docs/nevpt2_hessian.md`, "The Z terms"), SC and PC, at the
//! harness's point and its own multipliers (Z, z).
//!
//! - **The term**: Z·D_ab g_cas along two pairs of the straight set's
//!   directions (`nevpt2_cubic_straight_device`'s; under SC in the
//!   molecule's plane, so no κ has an a′–a″ part), the Richardson value
//!   of `multiplier::multiplier_term`'s g_cas share at the multiplier
//!   set's step, and its bar.
//! - **The Hessian's Z terms** at the same (Z, z), in one plan at the
//!   point (a one-root `water::Sa` started there, the explicit pass's
//!   tenants at the region's start, as `nevpt2_sc_nh3_rows_device`'s rest
//!   lays them out): L_AB by `sa_terms::Tenants::lxy`, I^x Z by
//!   `sa_terms::Tenants::lxl` over `ThirdDerivative::with_rotations`
//!   against the CP columns x^A in both orders, and x^aᵀ T(·, ·, Z) x^b
//!   by `ThirdDerivative::apply`, each contracted along the pair.
//! - **The κ_oo product** (eq. koo3: the constraint's second derivative
//!   along the whole path is the one along (κ_nr, c) less ∂g [P, Q]): the
//!   term's path carries κ_oo, the Hessian's columns do not, so the term is
//!   the Z terms plus −½ ⟨Ĝ_λ, [κ_nr^a, κ_oo^b] + [κ_nr^b, κ_oo^a]⟩,
//!   Ĝ_λ = E″_cas(λ, ·) as `z_share` builds it: its packed entries the
//!   coupled operator's orbital rows at λ, its active–active block
//!   2 (γ_tu − γ_ut) of the transition 1-RDM of the operator's CI rows with
//!   the root. The own frame adds nothing along the path: g's derivative
//!   along it is zero in every block.
//! - **Check (a)**: the Z terms plus the κ_oo product against the term,
//!   within twice the term's bar plus [`RELATIVE`] of the largest of the
//!   term and the parts, each pair, SC and PC; the Z terms alone miss it
//!   by more than ten times that, so the product is seen.
//!
//! Slow: `nevpt2_cubic_multiplier_device`'s fast case is the harness's.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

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
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::third_derivative::{self, Rotations, ThirdDerivative};
use fb_mcscf::{exy, hessian_explicit, sa_terms};

use crate::common;

use common::nevpt2_cubic::multiplier;
use common::nevpt2_cubic::point::{self, Point};
use common::pass::{download, upload};
use common::reference_point::{self, GAUGE};
use common::water::{
    self, Cas, Contraction, EriS, Multipliers, Run, SA_POINT_TOL_GRAD, Sa, Shared,
};

use super::nevpt2_cubic_multiplier_device::step;
use super::nevpt2_cubic_straight_device::directions;

/// The one root's weight.
const WEIGHTS: [f64; 1] = [1.0];
/// The pairs, as indices into the straight set's directions.
pub(crate) const PAIRS: [(usize, usize); 2] = [(0, 1), (1, 2)];
/// The analytic side's share of the bar, of the largest term or part:
/// the CP columns' and the Z-vector's 1e-10 residuals through the parts.
const RELATIVE: f64 = 1e-7;

/// What the probe takes from the point: C₀, (Z, z) in the operator's
/// layout, and the CP columns x^A over every coordinate.
struct Extra {
    c: Vec<f64>,
    z: Vec<f64>,
    z_o: Vec<f64>,
    z_c: Vec<f64>,
}

/// What the probe saw: E_cas and the root; L_AB, I^x Z against x^y in
/// both orders and x^xᵀ T(·, ·, Z) x^y (`3 n_atom × 3 n_atom` at
/// `x 3 n_atom + y`); Ĝ_λ (`n_mo²` column-major).
#[derive(Default)]
struct Got {
    energy: f64,
    root: Vec<f64>,
    z: [Vec<f64>; 3],
    hat: Vec<f64>,
}

struct Spans {
    explicit: Option<hessian_explicit::Spans>,
    walk: Option<derivative::Spans>,
    op: Option<third_derivative::Spans>,
    connection: Option<exy::Spans>,
    terms: Option<sa_terms::Spans>,
}

/// gpu0's buffers: the metric and M¹, Z in the operator's layout, the
/// columns and their Y, the active space's four, a coupled product's
/// column and rows, γ and the RDM's scratch.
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
    const NAME: &'static str = "z_terms";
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
        .with_lxy((&mut device, &mut pinned), n_atom);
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

    #[allow(clippy::too_many_lines, reason = "the Z terms and the Ĝ, in order")]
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
                energy: p.energies[0],
                root: download_part(held, &mut bufs.host, &p.roots, dim)?,
                ..Got::default()
            };
            let host = &mut bufs.host;
            upload(held, host, &s.metric, &mut bufs.metric)?;
            upload(held, host, &m1, &mut bufs.m1)?;
            let fit = (part(&bufs.metric, 0, q * q), part(&bufs.m1, 0, 3 * q * q));

            // Ĝ_λ (the module's "The κ_oo product").
            let columns = Columns::new((&e.z_o, &e.z_c, &[]), (count, dim), x);
            {
                let column = &e.z;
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
                seen.hat = hat;
            }

            // The Z terms at (Z, z).
            upload(held, host, &e.z, &mut bufs.z)?;
            let mut walk = spans.walk.take().expect("laid out once").carve(lease);
            let mut op_tenants = spans.op.take().expect("laid out once").carve(lease);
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
            let mut terms = spans.terms.take().expect("laid out once").carve(lease);
            let mut lxl = vec![0.0; x * size];
            terms.lxl(
                manager,
                (&s.dims, (&s.basis, &s.aux)),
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
            let mut connection = spans.connection.take().expect("laid out once").carve(lease);
            let mut explicit = spans.explicit.take().expect("laid out once").carve(lease);
            let mut l_ab = vec![0.0; x * x];
            terms.lxy(
                manager,
                (&s.dims, (&s.basis, &s.aux)),
                held,
                (&mut walk, &mut *p.spare, p.sets),
                (&mut connection, &mut explicit),
                (&s_x, &h_x, &charges),
                fit,
                &point,
                (e_core, &into),
                &e.z,
                &mut l_ab,
            )?;
            seen.z = [l_ab, z_lx, z_third];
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

/// The head `len` of a device part down through `staging`.
pub(crate) fn download_part(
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

/// The probe's plan at the point `p`.
fn z_terms_at(p: &Point) -> Got {
    let (r, l) = (&p.responses, &p.multipliers);
    let extra = Extra {
        c: p.water.c.clone(),
        z: l.z_o.iter().chain(&l.z_c).copied().collect(),
        z_o: r.z_o.clone(),
        z_c: r.z_c.clone(),
    };
    let water = p.water_at(&vec![0.0; p.coordinates()], p.water.c.clone());
    let plan = water::run_on(water, point::BASES, Probe, extra);
    let got = plan.output(Probe).got.lock().expect("unpoisoned").take();
    got.expect("the probe ran")
}

/// `u`ᵀ `matrix` `v` over the `n × n` row-major `matrix`.
pub(crate) fn bilinear(matrix: &[f64], (u, v): (&[f64], &[f64])) -> f64 {
    let n = u.len();
    (0..n)
        .map(|i| u[i] * (0..n).map(|j| matrix[i * n + j] * v[j]).sum::<f64>())
        .sum()
}

/// Σ_{p>q} A_pq B_pq over two antisymmetric `m × m` matrices.
pub(crate) fn inner(a: &[f64], b: &[f64], m: usize) -> f64 {
    let mut v = 0.0;
    for q in 0..m {
        for p in q + 1..m {
            v += a[p + m * q] * b[p + m * q];
        }
    }
    v
}

/// x y − y x over `m × m` column-major matrices.
pub(crate) fn commutator(x: &[f64], y: &[f64], m: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * m];
    for j in 0..m {
        for i in 0..m {
            out[i + m * j] = (0..m)
                .map(|r| x[i + m * r] * y[r + m * j] - y[i + m * r] * x[r + m * j])
                .sum();
        }
    }
    out
}

/// Check (a) (the module's doc), SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_g_cas_share_is_the_hessians_z_terms_plus_the_koo_product_sc_and_pc() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for contraction in [Contraction::Sc, Contraction::Pc] {
        let start = std::time::Instant::now();
        let p = Point::build(contraction);
        let got = z_terms_at(&p);
        let w = &p.water;
        let (m, nc, a) = (w.n_mo, w.n_core, w.n_act);
        let pairs = Pairs::new(m, nc, a).expect("the pairs");
        let overlap: f64 = got.root.iter().zip(&p.root).map(|(u, v)| u * v).sum();
        println!(
            "{contraction:?}: the point and the Z terms, {:.1} s; E_cas {} against the point's {}, \
             the roots' overlap {overlap}",
            start.elapsed().as_secs_f64(),
            got.energy,
            p.e_cas
        );
        assert!(
            (overlap - 1.0).abs() < 1e-8,
            "{contraction:?}: the plan's root is not the point's, overlap {overlap}"
        );
        let l = &p.multipliers;
        let own = Multipliers {
            z_o: &l.z_o,
            z_c: &l.z_c,
            zc: &l.zc,
        };
        // κ_nr, then κ_oo.
        let split = |kappa: &[f64]| -> (Vec<f64>, Vec<f64>) {
            let (mut nr, mut oo) = (kappa.to_vec(), kappa.to_vec());
            for q in 0..m {
                for pp in 0..m {
                    let at = pp + m * q;
                    match pp != q && pairs.position(pp.max(q), pp.min(q)).is_some() {
                        true => oo[at] = 0.0,
                        false => nr[at] = 0.0,
                    }
                }
            }
            (nr, oo)
        };
        let dirs = directions(&p);
        let h = step(contraction);
        let mut rows = Vec::new();
        for (i, j) in PAIRS {
            let (da, db) = (&dirs[i], &dirs[j]);
            let (value, bar) = multiplier::multiplier_term(&p, (da, db), &own, h).richardson(0);
            let [l_ab, z_lx, z_third] = got.z.each_ref().map(|z| bilinear(z, (da, db)));
            let (pa, qa) = split(&p.along(da).kappa);
            let (pb, qb) = split(&p.along(db).kappa);
            let mut pq = commutator(&pa, &qb, m);
            pq.iter_mut()
                .zip(commutator(&pb, &qa, m))
                .for_each(|(u, v)| *u += v);
            let koo = -0.5 * inner(&got.hat, &pq, m);
            let parts = [l_ab, z_lx, z_third, koo];
            println!(
                "{contraction:?} ({i}, {j}): term {value:.10e} ± {bar:.2e}; L_AB {l_ab:.6e}, \
                 I^x Z {z_lx:.6e}, T {z_third:.6e}, the κ_oo product {koo:.6e}"
            );
            rows.push((i, j, value, bar, parts));
        }
        let largest = (rows.iter())
            .flat_map(|(_, _, value, _, parts)| std::iter::once(*value).chain(*parts))
            .fold(0.0_f64, |l, v| l.max(v.abs()));
        for (i, j, value, bar, parts) in rows {
            let sum: f64 = parts.iter().sum();
            let allowance = 2.0 * bar + RELATIVE * largest;
            let (miss, without) = ((sum - value).abs(), (sum - parts[3] - value).abs());
            println!(
                "{contraction:?} ({i}, {j}): |Z terms + κ_oo product − term| {miss:.3e}, {:.3} of \
                 the allowance {allowance:.3e}; the Z terms alone miss by {:.3e} allowances",
                miss / allowance,
                without / allowance
            );
            assert!(
                miss <= allowance,
                "{contraction:?} ({i}, {j}): the Z terms plus the κ_oo product {sum:e} against \
                 the term {value:e}, past {allowance:e}"
            );
            assert!(
                without > 10.0 * allowance,
                "{contraction:?} ({i}, {j}): the Z terms alone are within {without:e} of the term"
            );
        }
    }
}
