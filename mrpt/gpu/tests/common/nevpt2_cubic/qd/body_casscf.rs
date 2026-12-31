//! What the cases of `fb_mrpt::nevpt2::cubic::qd_body::casscf`'s parts
//! share (`docs/nevpt2_cubic.md`, "A QD state", "The κ_oo rows at third
//! order"), each a device binary's or more: the probe ([`probe_at`],
//! [`probe_of`]), one plan at a QD point that runs `casscf` and
//! `zeta_third` at each contraction's inputs and again at each [`Bare`]
//! asked for; ζ^C along a direction and the CI chart's shift of it
//! ([`zeta_along`], [`shifted`], [`combined`], [`zeta_shifts`],
//! [`chart_inputs`]); E_ρ's X_ρ ([`x_rho`]); a third's recorded
//! visibility ([`third_seen`], [`seen_in`]); and the committed k = 3 along
//! the unequal total's rows ([`k3_along_totals`]).
//!
//! **Inputs**, plain stacks along the fixtures' own at each point
//! (`<qd_unequal|qd_equal>`): the CP columns x^A, Θ at every pair
//! (`share::columns`), and the tangents' κ, the point's; the
//! Lagrangian's (Z, {z_r}, Θ) and its ζ (zero at unequal), X_N and W^P, each contraction's `Qd`; (Z,
//! {z_r}, Θ)^C, `<point>_responses_zx_<sc|pc>.npy`; ζ^C,
//! `qd_equal_responses_zetax_<sc|pc>.npy` at equal weights and zero at
//! unequal; and b^A's E_ρ, Z and pairs shares,
//! `<point>_b_shares_<sc|pc>.npy`'s orbital rows. Each root's one-hot
//! inputs are its RDMs and Fock at its one-hot weights, built in the
//! plan.

#![expect(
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
use fb_core_gpu::testing::download_at;
use fb_integrals::df_eri::{ActiveSpaceInto, EriManager};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative::Point as DerivativePoint;
use fb_mcscf::df_cubic::{self, K2Inputs, K2Spans, K10Spans};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian_response::Columns;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::rotating_pairs;
use fb_mcscf::{exy, hessian_explicit, sa_terms};
use fb_mrpt::nevpt2::cubic::cas_parts;
use fb_mrpt::nevpt2::cubic::qd_body::casscf::{self, Spans};

use super::super::super::nevpt2_reference_point::{self as reference_point, GAUGE};
use super::super::super::nevpt2_water::{
    self as water, Cas, EriS, Run, SA_POINT_TOL_GRAD, Sa, Shared,
};
use super::super::super::pass::{download, upload};
use super::super::assembly::split;
use super::super::multiplier::Along;
use super::super::straight::PAIRS;
use super::super::{Manifest, read_in};
use super::body_probe::tag;
use super::point::Point;
use super::{share, skeleton};

/// One contraction's W and multipliers: W^P (`n_roots²`), the
/// Lagrangian's (Z, {z_r}, Θ) packed and its ζ, (Z, {z_r}, Θ)^C, ζ^C
/// and the CI chart's shift of it, b^A's shares and X_N.
struct Side {
    w: Vec<f64>,
    z: Vec<f64>,
    zeta: Vec<f64>,
    lambdas: Vec<f64>,
    zetas: Vec<f64>,
    shifts: Vec<f64>,
    shares: Vec<f64>,
    x_n: Vec<f64>,
}

/// What the probe takes, every stack a column a coordinate: C₀, the
/// weights, the CP columns apart at the weights and packed at every
/// pair's rotation, (κ_nr, κ_oo), each of [`CONTRACTIONS`]' sides and
/// those to run.
struct Extra {
    c: Vec<f64>,
    weights: Vec<f64>,
    columns: [Vec<f64>; 3],
    every: Vec<f64>,
    kappa: (Vec<f64>, Vec<f64>),
    sides: [Side; 2],
    run: Vec<usize>,
    bare: Vec<Bare>,
}

/// A further call at one contraction's inputs, `casscf`'s but
/// [`Bare::Still`]'s.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Bare {
    /// (Z, {z_r}, Θ)^C zero and ζ^C less `cas_parts::zeta_shifts`, so that
    /// `zeta_hessian` is at ζ^C itself.
    Zeta,
    /// (Z, {z_r}, Θ)^C and ζ^C zero: what the Lagrangian's multipliers
    /// leave.
    Lagrangian,
    /// `z_terms` alone, by `cas_parts::groups` as `casscf` calls it, with
    /// every equal pair's θ^x zero in the CP columns; the other parts zero.
    Still,
}

/// What the probe saw: the roots, each contraction's eight parts, each
/// root's generalized Fock at its one-hot weights, and each contraction's
/// parts at each [`Bare`] asked for, in its order.
#[derive(Default)]
pub(crate) struct Got {
    pub roots: Vec<f64>,
    pub parts: [[Vec<f64>; 8]; 2],
    pub focks: Vec<Vec<f64>>,
    pub bare: [Vec<[Vec<f64>; 8]>; 2],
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
    /// [`Bare::Still`]'s own, where it is asked for.
    groups: Option<(K2Spans, K10Spans)>,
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
            hessian_explicit::rotated_least(&s.dims, &s.aux, (w.n_mo, w.n_core, w.n_act), 1),
            EriManager::transform_least(&s.dims, (w.n_mo, w.n_mo)),
            EriManager::transform_derivative_least(&s.dims, &s.aux, (w.n_mo, w.n_mo)),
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
        let before = device.bytes();
        let groups = (s.extra.bare.contains(&Bare::Still))
            .then(|| {
                cas_parts::spans(
                    (&mut device, &mut pinned),
                    (&s.dims, n_atom),
                    (m, w.n_core, a),
                    &sets,
                    weights,
                    n_atom,
                )
            })
            .transpose()?;
        println!(
            "the probe's scratch on gpu0: {:.1} MiB, {:.1} MiB of it z_terms' own",
            device.bytes() as f64 / f64::from(1 << 20),
            (device.bytes() - before) as f64 / f64::from(1 << 20)
        );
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
            groups,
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
            groups,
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
                let g1 = download(held, &mut bufs.host, gamma, a * a)?;
                let g2 = download(held, &mut bufs.host, gamma2, a.pow(4))?;
                host_rdms.push((g1, g2));
                let f = part(&fock_at.generalized, 0, m * m);
                focks.push(download_head(held, &mut bufs.host, &f, m * m)?);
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
            let mut parts: [[Vec<f64>; 8]; 2] =
                std::array::from_fn(|_| std::array::from_fn(|_| vec![0.0; x.pow(3)]));
            for &k in &e.run {
                let (side, parts) = (&e.sides[k], &mut parts[k]);
                let start = Instant::now();
                let [e2, e1, e0, z_terms, koo, mz, zeta, third] = parts;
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
                casscf::zeta_third(
                    manager,
                    &s.dims,
                    held,
                    (&mut tenants, p.sets),
                    &average,
                    &side.zeta,
                    third,
                )?;
                println!("one call: {:.1} s", start.elapsed().as_secs_f64());
            }
            // The equal pairs' θ^x out of the columns, for `Bare::Still`.
            let wide = e.every.len() / x;
            let mut still = e.every.clone();
            for column in still.chunks_mut(wide) {
                for (t, rotates) in
                    (column[count + lr..].iter_mut()).zip(rotating_pairs(&e.weights))
                {
                    *t *= f64::from(u8::from(rotates));
                }
            }
            let average_still = inputs!(&average_point, (&p.gamma_sa, &gamma2_sa), &still);
            let zero = vec![0.0; still.len()];
            let mut groups = (groups.take()).map(|(k2, k10)| (k2.carve(lease), k10.carve(lease)));
            let mut bare: [Vec<[Vec<f64>; 8]>; 2] = Default::default();
            for &k in &e.run {
                let (side, bare) = (&e.sides[k], &mut bare[k]);
                for &call in &e.bare {
                    let start = Instant::now();
                    let mut parts: [Vec<f64>; 8] = std::array::from_fn(|_| vec![0.0; x.pow(3)]);
                    let [e2, e1, e0, z_terms, koo, mz, zeta, _] = &mut parts;
                    if call == Bare::Still {
                        let (k2, k10) = groups.as_mut().expect("laid out for it");
                        // z at every pair's rotation, Θ zero at an equal pair.
                        let (head, theta) = side.z.split_at(count + lr);
                        let mut theta = theta.iter();
                        let padded: Vec<f64> = (head.iter().copied())
                            .chain(rotating_pairs(&e.weights).map(|rotates| match rotates {
                                true => *theta.next().expect("a Θ a rotating pair"),
                                false => 0.0,
                            }))
                            .collect();
                        cas_parts::groups(
                            manager,
                            &s.dims,
                            held,
                            (k2, k10, &mut *p.spare, p.sets),
                            &average_still,
                            (&padded, &zero),
                            [e2, z_terms],
                        )?;
                        println!("z_terms alone: {:.1} s", start.elapsed().as_secs_f64());
                        bare.push(parts);
                        continue;
                    }
                    let lambdas = vec![0.0; side.lambdas.len()];
                    let mut zetas = vec![0.0; side.zetas.len()];
                    if call == Bare::Zeta {
                        let given = side.zetas.iter().zip(&side.shifts);
                        zetas
                            .iter_mut()
                            .zip(given)
                            .for_each(|(t, (z, s))| *t = z - s);
                    }
                    casscf::casscf(
                        manager,
                        &s.dims,
                        held,
                        (&mut tenants, &mut *p.relaxed, p.sets),
                        (&average, &each, &columns),
                        (&side.w, &side.z),
                        (
                            &lambdas,
                            &zetas,
                            (&e.kappa.0, &e.kappa.1),
                            &side.shares,
                            &side.x_n,
                        ),
                        [e2, e1, e0, z_terms, koo, mz, zeta],
                    )?;
                    println!("one bare call: {:.1} s", start.elapsed().as_secs_f64());
                    bare.push(parts);
                }
            }
            Ok(Got {
                roots,
                parts,
                focks,
                bare,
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

/// The probe's plan at the point `p`, its fixtures' prefix `at` (the
/// module's "Inputs"), with [`Got`]'s `bare` calls.
pub(crate) fn probe_at(p: &Point, at: &str, bare: &[Bare]) -> Got {
    probe_of(p, at, &[0, 1], bare)
}

/// [`probe_at`] of the contractions `run` alone, the others' parts zero.
pub(crate) fn probe_of(p: &Point, at: &str, run: &[usize], bare: &[Bare]) -> Got {
    let w = &p.water;
    let (m, nc, a) = (w.n_mo, w.n_core, w.n_act);
    let pairs = Pairs::new(m, nc, a).expect("the pairs");
    let (n, count, lr) = (p.coordinates(), pairs.count(), p.roots.len());
    let r = &p.responses;
    let columns = Columns::new((&r.z_o, &r.z_c, &r.theta), (count, lr), n);
    let size = columns.size();
    let x = share::columns(p);
    let every = Columns::new((&x.orbital, &x.ci, &x.theta), (count, lr), n);
    let mut packed = vec![0.0; n * every.size()];
    for (i, column) in packed.chunks_mut(every.size()).enumerate() {
        every.pack(i, column);
    }
    let n_pairs = every.pairs;
    let sides = [0, 1].map(|k| {
        let qd = &p.qd[k];
        let t = tag(qd.contraction);
        let responses = format!("{at}_responses");
        let (_, zx) = read_in(&responses, &format!("{responses}_zx_{t}.npy"));
        let (zeta, zetas) = match rotating_pairs(&p.weights).all(|rotates| rotates) {
            true => (vec![0.0; n_pairs], vec![0.0; n * n_pairs]),
            false => (
                qd.zeta.clone(),
                read_in(&responses, &format!("{responses}_zetax_{t}.npy")).1[..n * n_pairs]
                    .to_vec(),
            ),
        };
        let b_shares = format!("{at}_b_shares");
        let (shape, b) = read_in(&b_shares, &format!("{b_shares}_{t}.npy"));
        let n_param = shape[1];
        assert_eq!(shape, [4, n_param, n], "{b_shares}_{t}.npy's shape");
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
            zeta,
            lambdas: zx[..n * size].to_vec(),
            zetas,
            shifts: zeta_shifts(p, k),
            shares,
            x_n: qd.x.clone(),
        }
    });
    let extra = Extra {
        c: w.c.clone(),
        weights: p.weights.clone(),
        columns: [r.z_o.clone(), r.z_c.clone(), r.theta.clone()],
        every: packed,
        kappa: split(&p.tangents.kappa, &pairs, m),
        sides,
        run: run.to_vec(),
        bare: bare.to_vec(),
    };
    let water = p.water_at(&vec![0.0; n], w.c.clone());
    let plan = water::run_on(water, p.case.bases, Probe, extra);
    let got = plan.output(Probe).got.lock().expect("unpoisoned").take();
    got.expect("the probe ran")
}

/// λ^d's pairs' rows alone along `d`: ζ^d = Σ_C d_C ζ^C and its bar Σ_C
/// |d_C| bar^C from `zetax` (`[2][3 n_atom][pairs]`, value then bar), every
/// other row zero.
pub(crate) fn zeta_along(p: &Point, zetax: &[f64], d: &[f64]) -> Along {
    let (n3, pairs) = (p.coordinates(), p.qd[0].zeta.len());
    let count = p.responses.z_o.len() / n3;
    // The CI rows zero, then the pairs'.
    let combine = |half: usize, abs: bool| -> Vec<f64> {
        let mut out = vec![0.0; p.roots.len() + pairs];
        for (x, w) in d.iter().enumerate() {
            let w = if abs { w.abs() } else { *w };
            let at = (half * n3 + x) * pairs;
            (out[p.roots.len()..].iter_mut())
                .zip(&zetax[at..at + pairs])
                .for_each(|(o, v)| *o += w * v);
        }
        out
    };
    let zeros = |len: usize| vec![0.0; len];
    Along {
        z_o: zeros(count),
        z_c: combine(0, false),
        zc: zeros(p.h_mo.len()),
        bar: [zeros(count), combine(1, true), zeros(p.h_mo.len())],
    }
}

/// `zeta` with `by` times `shift` added on its pairs' rows.
pub(crate) fn shifted(mut zeta: Along, by: f64, shift: &[f64]) -> Along {
    let at = zeta.z_c.len() - shift.len();
    for (v, s) in zeta.z_c[at..].iter_mut().zip(shift) {
        *v += by * s;
    }
    zeta
}

/// Σ_C d_C v^C over `columns`, one a coordinate.
pub(crate) fn combined(columns: &[f64], d: &[f64]) -> Vec<f64> {
    let rows = columns.len() / d.len();
    let mut out = vec![0.0; rows];
    for (column, d) in columns.chunks(rows).zip(d) {
        out.iter_mut().zip(column).for_each(|(o, v)| *o += d * v);
    }
    out
}

/// The CP columns at every pair's rotation and the Lagrangian's (Z, {z_r},
/// Θ) of contraction `k` there, Θ zero (every pair an equal one), with the
/// packed pairs' and the CI rows' counts.
pub(crate) fn chart_inputs(p: &Point, k: usize) -> ((usize, usize), Vec<f64>, Vec<f64>) {
    let w = &p.water;
    let count = Pairs::new(w.n_mo, w.n_core, w.n_act)
        .expect("the pairs")
        .count();
    let (lr, x) = (p.roots.len(), share::columns(p));
    let every = Columns::new((&x.orbital, &x.ci, &x.theta), (count, lr), p.coordinates());
    let mut columns = vec![0.0; p.coordinates() * every.size()];
    for (i, column) in columns.chunks_mut(every.size()).enumerate() {
        every.pack(i, column);
    }
    let mut z = [&p.qd[k].z_o[..], &p.qd[k].z_c[..]].concat();
    z.resize(every.size(), 0.0);
    ((count, lr), columns, z)
}

/// `cas_parts::zeta_shifts` at the equal-weight point `p` for contraction
/// `k`.
pub(crate) fn zeta_shifts(p: &Point, k: usize) -> Vec<f64> {
    let (extents, columns, z) = chart_inputs(p, k);
    cas_parts::zeta_shifts(extents, &columns, &z, &p.weights)
}

/// X_ρ = 2 Σ_s ρ_s F_s, ρ = diag W, F_s root s's generalized Fock at its
/// one-hot weights (`nevpt2_cubic_qd_body_casscf_parts_device`'s "G_ρ's
/// sign").
pub(crate) fn x_rho(focks: &[Vec<f64>], w: &[f64]) -> Vec<f64> {
    let r = focks.len();
    let mut x = vec![0.0; focks[0].len()];
    for (s, f) in focks.iter().enumerate() {
        let rho = w[s * r + s];
        for (x, f) in x.iter_mut().zip(f) {
            *x += 2.0 * rho * f;
        }
    }
    x
}

/// The third's recorded |value| over its error of `term` along `triple`
/// under `t`, `qd_unequal_third.json`'s.
pub(crate) fn third_seen(t: &str, term: &str, triple: [usize; 3]) -> f64 {
    seen_in("qd_unequal_third", t, term, triple)
}

/// [`third_seen`] of the third's set `set`.
pub(crate) fn seen_in(set: &str, t: &str, term: &str, triple: [usize; 3]) -> f64 {
    let doc = Manifest::read(set).doc;
    (doc["record"]["visibility"][t].as_array())
        .expect("the third's visibility")
        .iter()
        .find(|v| v["triple"] == serde_json::json!(triple) && v["term"] == term)
        .and_then(|v| v["over_error"].as_f64())
        .unwrap_or(0.0)
}

/// `array`'s k = 3 under `t` along `qd_unequal_total`'s rows, (a, b, v)
/// over `straight::PAIRS`, each its R(h) and bar: `qd_unequal_skeleton`'s
/// own rows with v (`skeleton::TRIPLES`).
pub(crate) fn k3_along_totals(array: &str, t: &str) -> [(f64, f64); PAIRS.len()] {
    let (shape, v) = read_in(
        "qd_unequal_skeleton",
        &format!("qd_unequal_skeleton_{array}_{t}.npy"),
    );
    let rows = skeleton::TRIPLES.len();
    assert_eq!(shape, [5, rows], "the skeleton set's layout");
    PAIRS.map(|(i, j)| {
        let row = (skeleton::TRIPLES.iter())
            .position(|triple| *triple == [i, j, 3])
            .expect("a row a pair, with v");
        (v[row], v[rows + row])
    })
}
