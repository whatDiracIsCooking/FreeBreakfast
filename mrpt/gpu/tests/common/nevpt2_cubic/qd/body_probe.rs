//! The probe of `fb_mrpt::nevpt2::cubic::qd_body::casscf` at a QD point
//! (`docs/nevpt2_cubic.md`, "A QD state", "The κ_oo rows at third
//! order"): one plan at R₀ that builds the active space, each root's RDMs
//! and Fock at its one-hot weights, the Fock matrices of RDMs a caller
//! asks for, and then runs `casscf` once a call, every stack a column a
//! coordinate in the point's order. The inputs are the fixtures' own:
//! the CP columns x^A, Θ at every pair (`share::columns`) and the
//! tangents' κ, the point's; each contraction's W^P, (Z, {z_r}, Θ) and
//! X_N, its `Qd`; (Z, {z_r}, Θ)^C, `<point>_responses_zx_<sc|pc>.npy`;
//! ζ^C, `qd_equal_responses_zetax_<sc|pc>.npy` at equal weights and zero
//! where every pair rotates; and b^A's shares,
//! `<point>_b_shares_<sc|pc>.npy`'s orbital rows.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::Mutex;
use std::time::Instant;

use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_core_gpu::testing::download_at;
use fb_integrals::df_eri::ActiveSpaceInto;
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative::Point as DerivativePoint;
use fb_mcscf::df_cubic::{self, K2Inputs};
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian_response::Columns;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::rotating_pairs;
use fb_mcscf::{exy, hessian_explicit, sa_terms};
use fb_mrpt::nevpt2::cubic::dynamic::Roots;
use fb_mrpt::nevpt2::cubic::qd_body::casscf::{self, Spans};
use fb_mrpt::nevpt2::cubic::qd_dynamic;

use super::super::super::nevpt2_reference_point::{self as reference_point, GAUGE};
use super::super::super::nevpt2_water::{
    self as water, Cas, Contraction, EriS, Run, SA_POINT_TOL_GRAD, Sa, Shared,
};
use super::super::super::pass::{download, upload};
use super::super::assembly::split;
use super::super::read_in;
use super::point::Point;
use super::share;

/// One `casscf` call's W and multipliers: W^P (`n_roots²`), the
/// Lagrangian's (Z, {z_r}, Θ) packed, (Z, {z_r}, Θ)^C, ζ^C, b^A's shares
/// (a packed-pairs column a coordinate) and X_N.
#[derive(Clone)]
pub(crate) struct Side {
    pub w: Vec<f64>,
    pub z: Vec<f64>,
    pub lambdas: Vec<f64>,
    pub zetas: Vec<f64>,
    pub shares: Vec<f64>,
    pub x_n: Vec<f64>,
    /// At dynamic weights: the call is `qd_dynamic::casscf`'s.
    pub rates: Option<Rates>,
}

/// `fb_mrpt::nevpt2::cubic::qd_dynamic::Rates`' stacks, in its layouts:
/// ṗ^A and D_A a_r as one, `p_dot` −μ^A and `a_dot` zero.
#[derive(Clone)]
pub(crate) struct Rates {
    pub weights: DynamicWeights,
    pub energies: Vec<f64>,
    pub total: Vec<f64>,
    pub second: Vec<f64>,
    pub b: Vec<f64>,
    pub a_second: Vec<f64>,
    pub p_dot: Vec<f64>,
    pub a_dot: Vec<f64>,
    pub gradients: Vec<f64>,
    pub moved: Vec<f64>,
}

impl Rates {
    /// The library's, over these.
    pub(crate) fn library(&self) -> qd_dynamic::Rates<'_> {
        qd_dynamic::Rates {
            weights: self.weights,
            roots: Roots {
                energies: &self.energies,
                total: &self.total,
                second: &self.second,
                b: &self.b,
                a_second: &self.a_second,
                p_dot: &self.p_dot,
                a_dot: &self.a_dot,
            },
            gradients: &self.gradients,
            moved: &self.moved,
        }
    }
}

/// What the probe takes, every stack a column a coordinate: C₀, the
/// weights, the CP columns apart at the weights and packed at every
/// pair's rotation, (κ_nr, κ_oo), the calls, and the RDMs (γ, Γ) whose
/// Fock matrices it also builds.
struct Extra {
    c: Vec<f64>,
    weights: Vec<f64>,
    columns: [Vec<f64>; 3],
    every: Vec<f64>,
    kappa: (Vec<f64>, Vec<f64>),
    calls: Vec<Side>,
    rdms: Vec<(Vec<f64>, Vec<f64>)>,
}

/// What the probe saw, each matrix `n_mo²` column-major: the roots, each
/// root's generalized Fock at its one-hot weights, each of the asked RDMs'
/// generalized Fock and F^I, and each call's seven parts (`casscf`'s
/// order), `(3 n_atom)³` each, with the cross terms and `dynamic_third`,
/// zero at fixed weights.
#[derive(Default)]
pub(crate) struct Got {
    pub roots: Vec<f64>,
    pub focks: Vec<Vec<f64>>,
    pub rdm_focks: Vec<[Vec<f64>; 2]>,
    pub parts: Vec<[Vec<f64>; 7]>,
    pub dynamic: Vec<[Vec<f64>; 2]>,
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
    asked: ([DeviceBuf<f64>; 4], [DeviceBuf<f64>; 2]),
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
        crate::common::lock_eri_and_every_gpu(budget);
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
                asked: (
                    [m * m, m * m, m * m, s.count()].map(dev),
                    [a * a, a.pow(4)].map(dev),
                ),
                fock_scratch: dev(fock::scratch_len(n, m, a)),
                rdm_scratch: dev(rdm::scratch_len(a, s.dim())),
                host: Some(budget.pinned(0, host)),
            },
            got: Mutex::new(None),
        })
    }

    #[expect(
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
            // The asked RDMs' Fock matrices.
            let mut rdm_focks = Vec::new();
            for (g1, g2) in &e.rdms {
                let ([inactive, active, generalized, gradient], [gamma, gamma2]) = &mut bufs.asked;
                upload(held, &mut bufs.host, g1, gamma)?;
                upload(held, &mut bufs.host, g2, gamma2)?;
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
                rdm_focks.push([
                    download(held, &mut bufs.host, generalized, m * m)?,
                    download(held, &mut bufs.host, inactive, m * m)?,
                ]);
            }
            // Each root's RDMs and Fock at its one-hot weights.
            let one_hot: Vec<Vec<f64>> = (0..r)
                .map(|root| (0..r).map(|k| f64::from(u8::from(k == root))).collect())
                .collect();
            let (mut built, mut host_rdms, mut focks) = (Vec::new(), Vec::new(), Vec::new());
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
                let staging = bufs.host.take().expect("the staging is home");
                let (fock_r, staging) = download_at(
                    held.gpu(0).stream(),
                    &fock_at.generalized,
                    (0, m * m),
                    staging,
                )?;
                bufs.host = Some(staging);
                focks.push(fock_r);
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
                ($point:expr, $rdms:expr, $lambda:expr) => {
                    K2Inputs {
                        basis: (&s.basis, &s.aux),
                        charges: &charges,
                        point: $point,
                        active: (e_core, &into),
                        rdms: $rdms,
                        fit,
                        first: (&s_x, &h_x),
                        lambda: $lambda,
                    }
                };
            }
            let each: Vec<K2Inputs<'_>> = (points.iter().zip(&host_rdms))
                .map(|(point, (g1, g2))| inputs!(point, (g1, g2), &e.every))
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
            let average = inputs!(&average_point, (&p.gamma_sa, &gamma2_sa), &e.every);
            let [o, c, t] = &e.columns;
            let columns = Columns::new((o, c, t), (count, lr), x);
            let mut tenants = spans.take().expect("laid out once").carve(lease);
            let mut parts: Vec<[Vec<f64>; 7]> = (e.calls.iter())
                .map(|_| std::array::from_fn(|_| vec![0.0; x.pow(3)]))
                .collect();
            let mut dynamic: Vec<[Vec<f64>; 2]> = (e.calls.iter())
                .map(|_| std::array::from_fn(|_| vec![0.0; x.pow(3)]))
                .collect();
            for ((side, parts), dynamic) in e.calls.iter().zip(&mut parts).zip(&mut dynamic) {
                let start = Instant::now();
                let [e2, e1, e0, z_terms, koo, mz, zeta] = parts;
                if let Some(rates) = &side.rates {
                    let [cross, third] = dynamic;
                    qd_dynamic::casscf(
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
                        &rates.library(),
                        [e2, e1, e0, z_terms, koo, mz, cross, third],
                    )?;
                    println!("one dynamic call: {:.1} s", start.elapsed().as_secs_f64());
                    continue;
                }
                casscf::casscf(
                    manager,
                    &s.dims,
                    held,
                    (&mut tenants, &mut *p.relaxed, p.sets),
                    (&average, &each, &columns),
                    (&side.w, &side.z),
                    (
                        &side.lambdas,
                        &side.zetas,
                        (&e.kappa.0, &e.kappa.1),
                        &side.shares,
                        &side.x_n,
                    ),
                    [e2, e1, e0, z_terms, koo, mz, zeta],
                )?;
                println!("one call: {:.1} s", start.elapsed().as_secs_f64());
            }
            Ok(Got {
                roots,
                focks,
                rdm_focks,
                parts,
                dynamic,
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
        _: &WriteScratch<'_>,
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
    let (got, end) = download_at(held.gpu(0).stream(), from, (0, len), end)?;
    *staging = Some(end);
    Ok(got)
}

/// `c`'s tag in a fixture's name.
pub(crate) fn tag(c: Contraction) -> &'static str {
    match c {
        Contraction::Sc => "sc",
        Contraction::Pc => "pc",
    }
}

/// Each contraction's call at the point `p`, its fixtures' prefix `at`
/// (`<qd_unequal|qd_equal>`, the module's "Inputs"): b^A's shares E_ρ's,
/// Z's and the pairs' summed.
pub(crate) fn sides(p: &Point, at: &str) -> [Side; 2] {
    let w = &p.water;
    let (m, nc, a) = (w.n_mo, w.n_core, w.n_act);
    let pairs = Pairs::new(m, nc, a).expect("the pairs");
    let (n, count, lr) = (p.coordinates(), pairs.count(), p.roots.len());
    let r = &p.responses;
    let columns = Columns::new((&r.z_o, &r.z_c, &r.theta), (count, lr), n);
    let size = columns.size();
    let x = share::columns(p);
    let every = Columns::new((&x.orbital, &x.ci, &x.theta), (count, lr), n);
    let n_pairs = every.pairs;
    [0, 1].map(|k| {
        let qd = &p.qd[k];
        let t = tag(qd.contraction);
        let responses = format!("{at}_responses");
        let (_, zx) = read_in(&responses, &format!("{responses}_zx_{t}.npy"));
        let zetas = match rotating_pairs(&p.weights).all(|rotates| rotates) {
            true => vec![0.0; n * n_pairs],
            false => {
                read_in(&responses, &format!("{responses}_zetax_{t}.npy")).1[..n * n_pairs].to_vec()
            }
        };
        // At dynamic weights the weights' share too (`PARTS_DYNAMIC`).
        let n_parts = if p.dynamic.is_some() { 5 } else { 4 };
        let b_shares = format!("{at}_b_shares");
        let (shape, b) = read_in(&b_shares, &format!("{b_shares}_{t}.npy"));
        let n_param = shape[1];
        assert_eq!(shape, [n_parts, n_param, n], "{b_shares}_{t}.npy's shape");
        let mut shares = vec![0.0; n * count];
        for c in 0..n {
            for at in 0..count {
                // E_ρ's, Z's and the pairs' parts (`qd::b_shares::PARTS`).
                shares[c * count + at] = (1..n_parts).map(|k| b[(k * n_param + at) * n + c]).sum();
            }
        }
        Side {
            w: qd.w.clone(),
            z: [&qd.z_o[..], &qd.z_c[..], &qd.theta[..]].concat(),
            lambdas: zx[..n * size].to_vec(),
            zetas,
            shares,
            x_n: qd.x.clone(),
            rates: None,
        }
    })
}

/// The probe's plan at the point `p` over `calls`, the Fock matrices of
/// `rdms` built beside each root's (the module's doc).
pub(crate) fn run(p: &Point, calls: Vec<Side>, rdms: Vec<(Vec<f64>, Vec<f64>)>) -> Got {
    let w = &p.water;
    let (m, nc, a) = (w.n_mo, w.n_core, w.n_act);
    let pairs = Pairs::new(m, nc, a).expect("the pairs");
    let (n, count, lr) = (p.coordinates(), pairs.count(), p.roots.len());
    let r = &p.responses;
    let x = share::columns(p);
    let every = Columns::new((&x.orbital, &x.ci, &x.theta), (count, lr), n);
    let mut packed = vec![0.0; n * every.size()];
    for (i, column) in packed.chunks_mut(every.size()).enumerate() {
        every.pack(i, column);
    }
    let extra = Extra {
        c: w.c.clone(),
        weights: p.weights.clone(),
        columns: [r.z_o.clone(), r.z_c.clone(), r.theta.clone()],
        every: packed,
        kappa: split(&p.tangents.kappa, &pairs, m),
        calls,
        rdms,
    };
    let water = p.water_at(&vec![0.0; n], w.c.clone());
    let plan = water::run_on(water, p.case.bases, Probe, extra);
    let got = plan.output(Probe).got.lock().expect("unpoisoned").take();
    got.expect("the probe ran")
}

/// `t` `n³` at `(A n + B) n + C` along (a, b, c), averaged over the six
/// orderings: the symmetrized tensor's.
pub(crate) fn along(t: &[f64], [a, b, c]: [&[f64]; 3]) -> f64 {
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
