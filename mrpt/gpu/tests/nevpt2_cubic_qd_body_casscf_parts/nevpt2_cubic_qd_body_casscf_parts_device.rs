//! `fb_mrpt::nevpt2::cubic::qd_body::casscf`'s parts in three groups and
//! whole (tier 4; `docs/nevpt2_cubic.md`, "A QD state", "The κ_oo rows at
//! third order", "The bars"), SC and PC, at the harness's unequal-weight QD
//! point (`qd::point::Point::unequal`), along the straight set's `TRIPLES`,
//! and E_ρ's and the Lagrangian's groups along `qd_unequal_total`'s rows
//! too: `qd::body_casscf`'s inputs, with each root's generalized Fock F_s
//! read back.
//!
//! **E_ρ alone.** E_ρ is invariant under κ_oo as E_cas is, so eq. koo3
//! holds for it on its own, at its own G_ρ = ∇_K E_ρ over every block
//! (the active–active one too: E_ρ is not stationary there, so the
//! Lagrangian's G = −½ (X_N − X_Nᵀ) is no help) and with no multiplier.
//! Its W^A is b^A's E_ρ share plus [M_A, G_ρ]. So e_rho's row of
//! `qd_unequal_third_<sc|pc>` is E_ρ's k = 2, 1 and 0 (the parts at
//! ρ = diag W^P) plus E_ρ's k = 3 (`qd_unequal_skeleton_root_<sc|pc>`)
//! plus `cas_parts::rows(−X_ρ, κ, (b^A_ρ, 0))`.
//!
//! **G_ρ's sign.** C → C e^K moves h_MO by O(h, K) = Kᵀ h + h K and
//! (pq|rs) alike, so dE_s = ⟨K, X(E_s)⟩ with X(E_s) = 2 F_s, F_s the
//! generalized Fock at root s's one-hot RDMs (`docs/nevpt2_hessian.md`,
//! "Conventions", X(M) at h̄ = γ_s and Λ = Γ_s's: F_pq = Σ_r h_pr γ_rq
//! and its two-electron term, `fock`'s, column q for orbital q). Over
//! antisymmetric K, ⟨K, X⟩ = ⟨K, ½ (X − Xᵀ)⟩, so ∇_K E_ρ = ½ (X_ρ − X_ρᵀ) with
//! X_ρ = 2 Σ_s ρ_s F_s. `fock`'s packed g_pq = 2 (F_pq − F_qp) is the
//! same derivative at K_pq = −K_qp = κ, twice the matrix's entry. `rows`
//! takes G = −½ (x − xᵀ), the Lagrangian's ∇_K Ψ = −∇_K N at x = X_N
//! (dN = ⟨K, X_N⟩), so E_ρ's x is −X_ρ. The other sign is printed beside
//! it and not held.
//!
//! **The rest splits at (Z, {z_r}, Θ)^C.** Every other part is linear in
//! the response λ^C, so the probe runs `casscf` twice, at λ^C and at
//! none. What λ^C moves, `koo_rows`' share (the operator's rows at λ^A)
//! and `multiplier_z`'s, is the multiplier term, against
//! `qd_unequal_multiplier`'s g_cas share. What is left is the
//! Lagrangian's multipliers' group: `z_terms`, `koo_rows` at no λ^C less
//! E_ρ's (`rows` is linear in (x, shares, gamma) together, so that is
//! x = X_N + X_ρ over b^A's Z and pairs shares), `multiplier_z` at the
//! frame's and the CI chart's multipliers alone (eq. frame), and the
//! relaxed functional's k = 3 less the root's, against the orbital, ci
//! and pairs rows.
//!
//! **The whole side**, the seven parts at λ^C (`zeta_hessian` zero, every
//! ζ^C zero) and the relaxed functional's k = 3, against the e_rho,
//! orbital, ci and pairs rows and the g_cas share, the multiplier row at
//! its `difference_error`: the parts take the same committed multipliers.
//! A contraction with no visible triple fails.
//!
//! **Along the total's rows**, (a, b, v) over `PAIRS`: E_ρ's group and the
//! Lagrangian's against `qd_unequal_total.json`'s ladders, k = 3
//! `qd_unequal_skeleton`'s rows with v, every row held. Under PC ε / kept
//! is of the parts' largest through ‖a‖₁ ‖b‖₁ ‖v‖₁, in both.
//!
//! **The bars**, each group's from its differences: twice its rows'
//! recorded bars, plus its k = 3 rows' bars, plus its b^A shares' bars
//! through `rows` (`qd::rows_bar`); the multiplier term's twice its g_cas
//! share's bar plus S = ‖A⁻¹‖ τ of its larger side; under PC ε / kept of
//! the largest summand. A group whose compared row the fixtures record
//! within its own error (visibility at most 1) is reported and not held.
//!
//! Slow: the point's plan and this one.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::Mutex;
use std::time::Instant;

use common::nevpt2_cubic::assembly::split;
use common::nevpt2_cubic::qd::body_casscf::{k3_along_totals, third_seen, x_rho};
use common::nevpt2_cubic::qd::point::{CONTRACTIONS, Point};
use common::nevpt2_cubic::qd::rows_bar::rows_bar;
use common::nevpt2_cubic::qd::straight::directions;
use common::nevpt2_cubic::qd::{b_shares, share};
use common::nevpt2_cubic::skeleton::Ladder;
use common::nevpt2_cubic::straight::{PAIRS, TRIPLES};
use common::nevpt2_cubic::total::Reference;
use common::nevpt2_cubic::{Manifest, read_in};
use common::nevpt2_reference_point::{self as reference_point, GAUGE};
use common::nevpt2_water::{
    self as water, Cas, Contraction, EriS, Run, SA_POINT_TOL_GRAD, Sa, Shared,
};
use common::pass::{download, download_part, upload};
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_integrals::df_eri::ActiveSpaceInto;
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative::Point as DerivativePoint;
use fb_mcscf::df_cubic::{self, K2Inputs};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian_response::Columns;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::{exy, hessian_explicit, sa_terms};
use fb_mrpt::nevpt2::cubic::cas_parts;
use fb_mrpt::nevpt2::cubic::qd_body::casscf::{self, Spans};

use crate::common;

/// `qd_unequal_third`'s e_rho row, and the rows the rest of the parts
/// are: orbital, ci and pairs, of its seven terms.
const E_RHO: usize = 1;
const REST: [usize; 3] = [3, 4, 5];
const TERMS: usize = 7;
const COLUMNS: usize = 6;
/// `qd_unequal_multiplier`'s row: its g_cas share, that share's bar, and
/// the row's length.
const CAS: (usize, usize, usize) = (3, 4, 11);
/// That row's `difference_error`.
const DIFFERENCE: usize = 2;
/// The b^A shares' set, and E_ρ's part (`b_shares::PARTS`' index).
const SHARES: &str = "qd_unequal_b_shares";
const RHO: usize = 1;
/// `casscf`'s calls a contraction: at λ^C, then at none.
const CALLS: usize = 2;
/// The response's residual τ, every column's (the one-root
/// `nevpt2_cubic_multiplier_z_device`'s).
const TAU: f64 = 1e-10;

/// One contraction's W and multipliers: W^P (`n_roots²`), the
/// Lagrangian's (Z, {z_r}, Θ) packed, (Z, {z_r}, Θ)^C, b^A's E_ρ, Z and
/// pairs shares summed, and X_N.
struct Side {
    w: Vec<f64>,
    z: Vec<f64>,
    lambdas: Vec<f64>,
    zetas: Vec<f64>,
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

/// What the probe saw: the roots, each root's generalized Fock F_s at its
/// one-hot weights (`n_mo²`, column q for orbital q), and each
/// contraction's seven parts ([`CALLS`] a contraction).
#[derive(Default)]
struct Got {
    roots: Vec<f64>,
    focks: Vec<Vec<f64>>,
    parts: Vec<[Vec<f64>; 7]>,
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
        common::lock_eri_and_every_gpu(budget);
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
            let roots = download_part(held, &mut bufs.host, &p.roots, lr)?;
            let gamma2_sa = download_part(held, &mut bufs.host, &p.rdms.1, a.pow(4))?;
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
                focks.push(download_part(
                    held,
                    &mut bufs.host,
                    &part(&fock_at.generalized, 0, m * m),
                    m * m,
                )?);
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
            let calls: Vec<(&Side, Vec<f64>)> = (e.sides.iter())
                .flat_map(|side| {
                    [side.lambdas.clone(), vec![0.0; side.lambdas.len()]].map(|l| (side, l))
                })
                .collect();
            let mut parts: Vec<[Vec<f64>; 7]> = (0..calls.len())
                .map(|_| std::array::from_fn(|_| vec![0.0; x.pow(3)]))
                .collect();
            for ((side, lambdas), parts) in calls.iter().zip(&mut parts) {
                let start = Instant::now();
                let [e2, e1, e0, z_terms, koo, mz, zeta] = parts;
                casscf::casscf(
                    manager,
                    &s.dims,
                    held,
                    (&mut tenants, &mut *p.relaxed, p.sets),
                    (&average, &each, &columns),
                    (&side.w, &side.z),
                    (
                        lambdas,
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
                parts,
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
    // Every pair rotates at unequal weights: the operator's columns at
    // every pair are the weights', and ζ^C is zero.
    let x = share::columns(p);
    let every = Columns::new((&x.orbital, &x.ci, &x.theta), (count, lr), n);
    let mut lambda = vec![0.0; n * every.size()];
    for (i, column) in lambda.chunks_mut(every.size()).enumerate() {
        every.pack(i, column);
    }
    let n_pairs = every.pairs;
    let sides = [0, 1].map(|k| {
        let qd = &p.qd[k];
        let t = tag(qd.contraction);
        let (_, zx) = read_in(
            "qd_unequal_responses",
            &format!("qd_unequal_responses_zx_{t}.npy"),
        );
        let b = b_shares::read(SHARES, qd.contraction);
        assert_eq!(b.shape[1], n, "{SHARES}: a column a coordinate");
        let mut shares = vec![0.0; n * count];
        for c in 0..n {
            for at in 0..count {
                // E_ρ's, Z's and the pairs' parts.
                shares[c * count + at] = (RHO..4).map(|q| b.value[q][at * n + c]).sum();
            }
        }
        Side {
            w: qd.w.clone(),
            z: [&qd.z_o[..], &qd.z_c[..], &qd.theta[..]].concat(),
            lambdas: zx[..n * size].to_vec(),
            zetas: vec![0.0; n * n_pairs],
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

/// The harness's term `name` along the total's row `row` of `of`, a
/// contraction's record of `qd_unequal_total`: R(h) and its bar.
fn total_term(of: &serde_json::Value, row: usize, name: &str) -> (f64, f64) {
    let ladder = (of["rows"][row]["ladders"].as_array())
        .expect("the row's ladders")
        .iter()
        .find(|l| l["term"] == name)
        .unwrap_or_else(|| panic!("row {row}: no {name} ladder"));
    let number = |v: &serde_json::Value| v.as_f64().expect("a number");
    let (r, e) = Ladder {
        h: number(&ladder["h"]),
        d: [0, 1, 2].map(|k| vec![number(&ladder["d"][k])]),
        sigma: number(&ladder["sigma"]),
    }
    .richardson();
    (r[0], e[0])
}

/// The three groups and the whole side (the module's doc), SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "the fixtures, then each triple's groups and sum, then the total's rows"
)]
fn each_group_of_the_casscf_side_closes_at_unequal_weights_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = Instant::now();
    let p = Point::unequal();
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
    let w = &p.water;
    let m = w.n_mo;
    let pairs = Pairs::new(m, w.n_core, w.n_act).expect("the pairs");
    let kappa = split(&p.tangents.kappa, &pairs, m);
    let zero = vec![0.0; p.coordinates() * pairs.count()];
    let inverse_norm =
        Manifest::read("qd_unequal_responses").doc["record"]["operator"]["inverse_norm"]
            .as_f64()
            .expect("‖A⁻¹‖");
    let multiplier_doc = Manifest::read("qd_unequal_multiplier").doc["record"].clone();
    let dirs = directions(&p);
    let totals = Manifest::read("qd_unequal_total").doc["record"].clone();
    let v = Reference::read_case("qd_unequal_", Contraction::Sc).direction;
    let mut past = Vec::new();
    for (k, contraction) in CONTRACTIONS.into_iter().enumerate() {
        let t = tag(contraction);
        let qd = &p.qd[k];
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
        let (_, root) = skeleton("root");
        let least_kept = match contraction {
            Contraction::Sc => None,
            Contraction::Pc => Reference::read_case("qd_unequal_", contraction).least_kept,
        };
        let shares = b_shares::read(SHARES, contraction);
        let n = p.coordinates();
        let mut rho_share = vec![0.0; n * pairs.count()];
        for c in 0..n {
            for at in 0..pairs.count() {
                rho_share[c * pairs.count() + at] = shares.value[RHO][at * n + c];
            }
        }
        let x = x_rho(&got.focks, &qd.w);
        let minus: Vec<f64> = x.iter().map(|v| -v).collect();
        let rho_rows =
            |x: &[f64]| cas_parts::rows(&pairs, m, x, (&kappa.0, &kappa.1), (&rho_share, &zero));
        let (rho_minus, rho_plus) = (rho_rows(&minus), rho_rows(&x));
        let rho_bar = rows_bar(SHARES, &p, k, RHO..RHO + 1);
        let rest_bar = rows_bar(SHARES, &p, k, RHO + 1..4);
        let calls = &got.parts[CALLS * k..CALLS * (k + 1)];
        let (whole, bare) = (&calls[0], &calls[1]);
        let mut counted = 0;
        for (row, triple) in TRIPLES.iter().enumerate() {
            let d = triple.map(|i| &dirs[i][..]);
            let abs_d = triple.map(|i| dirs[i].iter().map(|v| v.abs()).collect::<Vec<f64>>());
            let abs_d = [&abs_d[0][..], &abs_d[1][..], &abs_d[2][..]];
            let [e2, e1, e0, z_terms, koo, mz] = std::array::from_fn(|i| along(&whole[i], d));
            let [koo_bare, mz_bare] = [4, 5].map(|i| along(&bare[i], d));
            let at = |term: usize, column: usize| third[(row * TERMS + term) * COLUMNS + column];
            let (k3, k3_bar) = (relaxed[row], relaxed[rows + row]);
            let (r3, r3_bar) = (root[row], root[rows + row]);
            let mut hold = |group: &str, (analytic, want, bar): (f64, f64, f64), seen: f64| {
                let miss = (analytic - want).abs();
                println!(
                    "{contraction:?} {triple:?}: {group}: {analytic:+.10e} against {want:+.10e}, \
                     off {:+.3e}, {:.3} of the bar {bar:.3e}; visibility {seen:.1}",
                    analytic - want,
                    miss / bar
                );
                if seen > 1.0 && miss > bar {
                    past.push(format!(
                        "{contraction:?} {triple:?} {group}: {miss:e} past {bar:e}"
                    ));
                }
            };
            // E_ρ.
            let (koo_minus, koo_plus) = (along(&rho_minus, d), along(&rho_plus, d));
            let e_parts = e2 + e1 + e0 + r3;
            let want = at(E_RHO, 0);
            let bar = 2.0 * (at(E_RHO, 1) + r3_bar) + along(&rho_bar, abs_d);
            println!(
                "{contraction:?} {triple:?}: E_ρ: k = 2, 1, 0 {e2:+.6e} {e1:+.6e} {e0:+.6e}, \
                 root k3 {r3:+.6e}, κ_oo rows {koo_minus:+.6e}; at +X_ρ off {:+.3e}",
                e_parts + koo_plus - want
            );
            hold(
                "E_ρ",
                (e_parts + koo_minus, want, bar),
                third_seen(t, "e_rho", *triple),
            );
            // The multiplier term: what (Z, {z_r}, Θ)^C moves.
            let cas = multiplier[row * CAS.2 + CAS.0];
            let cas_error = multiplier[row * CAS.2 + CAS.1];
            let (koo_c, mz_c) = (koo - koo_bare, mz - mz_bare);
            let s = inverse_norm * TAU * mz_c.abs().max(cas.abs());
            println!(
                "{contraction:?} {triple:?}: the multiplier term: κ_oo rows {koo_c:+.6e}, \
                 multiplier_z {mz_c:+.6e}"
            );
            hold(
                "the multiplier term",
                (koo_c + mz_c, cas, 2.0 * cas_error + s),
                (multiplier_doc[t]["visibility"][row][0].as_f64()).unwrap_or(0.0),
            );
            // The Lagrangian's multipliers.
            let koo_l = koo_bare - koo_minus;
            let analytic = z_terms + koo_l + mz_bare + (k3 - r3);
            let want = REST.iter().map(|&t| at(t, 0)).sum::<f64>();
            let summands = [z_terms, koo_l, mz_bare, k3, r3]
                .into_iter()
                .chain(REST.iter().map(|&t| at(t, 0)))
                .fold(0.0_f64, |l, v| l.max(v.abs()));
            let kept = least_kept.map_or(0.0, |kept| f64::EPSILON / kept * summands);
            let bar = 2.0 * REST.iter().map(|&t| at(t, 1)).sum::<f64>()
                + k3_bar
                + r3_bar
                + along(&rest_bar, abs_d)
                + kept;
            println!(
                "{contraction:?} {triple:?}: the Lagrangian's multipliers: z_terms \
                 {z_terms:+.6e}, κ_oo rows {koo_l:+.6e}, multiplier_z {mz_bare:+.6e}, k3 \
                 {:+.6e} (orbital {:+.6e}, ci {:+.6e}, pairs {:+.6e})",
                k3 - r3,
                at(3, 0),
                at(4, 0),
                at(5, 0)
            );
            let seen = ["orbital", "ci", "pairs"]
                .map(|term| third_seen(t, term, *triple))
                .into_iter()
                .fold(f64::INFINITY, f64::min);
            hold("the Lagrangian's multipliers", (analytic, want, bar), seen);
            // The whole side.
            let parts: Vec<f64> = whole.iter().map(|part| along(part, d)).collect();
            let side = k3 + parts.iter().sum::<f64>();
            let rows_error = at(E_RHO, 1) + REST.iter().map(|&t| at(t, 1)).sum::<f64>();
            let difference_error = multiplier[row * CAS.2 + DIFFERENCE];
            let summands = (parts.iter().copied())
                .chain([k3, at(E_RHO, 0), cas])
                .chain(REST.iter().map(|&t| at(t, 0)))
                .fold(0.0_f64, |l, v| l.max(v.abs()));
            let bar = 2.0 * (rows_error + difference_error)
                + k3_bar
                + along(&rho_bar, abs_d)
                + along(&rest_bar, abs_d)
                + inverse_norm * TAU * mz.abs().max(cas.abs())
                + least_kept.map_or(0.0, |kept| f64::EPSILON / kept * summands);
            let seen = (multiplier_doc[t]["visibility"][row][0].as_f64())
                .into_iter()
                .chain([seen, third_seen(t, "e_rho", *triple)])
                .fold(f64::INFINITY, f64::min);
            hold(
                "the whole side",
                (side, want + at(E_RHO, 0) + cas, bar),
                seen,
            );
            counted += usize::from(seen > 1.0);
        }
        assert!(counted > 0, "{contraction:?}: no triple is visible");
        // Along the total's rows.
        let (relaxed, root) = (k3_along_totals("relaxed", t), k3_along_totals("root", t));
        let kept = least_kept.map_or(0.0, |least| {
            let largest = |t: &[f64]| t.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
            f64::EPSILON / least * whole.iter().map(|t| largest(t)).sum::<f64>()
        });
        for (row, &(i, j)) in PAIRS.iter().enumerate() {
            let d = [&dirs[i][..], &dirs[j][..], &v[..]];
            let abs_d = d.map(|x| x.iter().map(|v| v.abs()).collect::<Vec<f64>>());
            let through: f64 = abs_d.iter().map(|x| x.iter().sum::<f64>()).product();
            let abs_d = [&abs_d[0][..], &abs_d[1][..], &abs_d[2][..]];
            let [e2, e1, e0, z_terms] = std::array::from_fn(|i| along(&whole[i], d));
            let [koo_bare, mz_bare] = [4, 5].map(|i| along(&bare[i], d));
            let koo_rho = along(&rho_minus, d);
            let ((k3, k3_bar), (r3, r3_bar)) = (relaxed[row], root[row]);
            let term = |name: &str| total_term(&totals[t], row, name);
            let (e_rho, e_rho_bar) = term("e_rho");
            let rest = ["orbital", "ci", "pairs"].map(term);
            for (group, side, want, bar) in [
                (
                    "E_ρ",
                    e2 + e1 + e0 + r3 + koo_rho,
                    e_rho,
                    2.0 * (e_rho_bar + r3_bar) + along(&rho_bar, abs_d) + kept * through,
                ),
                (
                    "the Lagrangian's multipliers",
                    z_terms + (koo_bare - koo_rho) + mz_bare + (k3 - r3),
                    rest.iter().map(|r| r.0).sum::<f64>(),
                    2.0 * rest.iter().map(|r| r.1).sum::<f64>()
                        + k3_bar
                        + r3_bar
                        + along(&rest_bar, abs_d)
                        + kept * through,
                ),
            ] {
                let miss = (side - want).abs();
                println!(
                    "{contraction:?} the total's row {row}: {group}: {side:+.10e} against \
                     {want:+.10e}, off {:+.3e}, {:.3} of the bar {bar:.3e}",
                    side - want,
                    miss / bar
                );
                if miss > bar {
                    past.push(format!(
                        "{contraction:?} the total's row {row} {group}: {miss:e} past {bar:e}"
                    ));
                }
            }
        }
    }
    println!("done in {:.1} s", start.elapsed().as_secs_f64());
    assert!(past.is_empty(), "past their bars: {past:#?}");
}
