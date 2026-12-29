//! `fb_mcscf::nevpt2::cubic::qd_body::casscf` (tier 4;
//! `docs/nevpt2_cubic.md`, "A QD state", "The κ_oo rows at third order",
//! "One root, assembled", "The bars"), SC and PC, at the harness's
//! unequal-weight QD point (`qd::point::Point::unequal`), every pair
//! rotating, and at its equal-weight one (`Point::equal`), every pair an
//! equal one, both contractions' W in one plan at each.
//!
//! **Check (a) at unequal weights**, along the straight set's seeded triples (its `SEEDS`
//! and `TRIPLES`, full directions: the skew H₂CO is C₁): the six parts,
//! E_ρ's k = 2, 1 and 0 at ρ = diag W^P, `z_terms`, `koo_rows` and
//! `multiplier_z`, symmetrized and contracted along the triple, plus the
//! k = 3 of the relaxed functional (`qd_unequal_skeleton_relaxed_<sc|pc>`,
//! its moved term taken out as `df_cubic`'s k = 3 leaves it), against
//! `qd_unequal_third_<sc|pc>`'s e_rho, orbital, ci and pairs rows plus
//! `qd_unequal_multiplier_<sc|pc>`'s g_cas share (`cas`). The bar, the
//! differences' own: twice the rows' recorded bars and the multiplier
//! row's `difference_error` summed (the parts take the same committed
//! multipliers, so their bars are no part of it), plus the k = 3 row's
//! bar, plus b^A's shares' bars through the κ_oo rows (`qd::rows_bar`),
//! plus S = ‖A⁻¹‖ τ of the larger of the multiplier term's two sides
//! (‖A⁻¹‖ `qd_unequal_responses.json`'s), under PC plus ε / kept of the
//! largest summand (`directional.json`'s `qd_unequal_pc` kept span). A
//! triple with a compared term the fixtures record within its own error
//! (visibility at most 1) is reported and not counted.
//! Each part's share is printed, not held: the κ_oo rows span the third
//! terms and the multiplier term, so the side is checked as a sum.
//! `zeta_hessian` is zero there, every ζ^C zero.
//!
//! **Check (a) at equal weights**, along the same triples: `zeta_hessian`
//! contracted along the triple against the harness's multiplier term at
//! λ^C zero but its pairs' rows ζ^C (`qd_equal_responses_zetax_<sc|pc>`):
//! `qd::multiplier::second`'s D_ab g, each pair's row ⟨c_s|H|c_r⟩, by
//! `Second::term` summed over the triple's three pairings, live, at ζ^C
//! with `cas_parts::zeta_shifts`' shift, as the part takes it. Its path
//! is the point's with κ_oo taken out of the tangents: the side's ζ is
//! unturned, so its share is D_AB (ζ^C·T) along (κ_nr, c) alone, and the
//! κ_oo products of T are `koo_rows`' through G. The bar: twice the
//! term's Richardson bar, plus ζ^C's bars through |R_ab g|. A triple
//! whose term is within its bar is printed and not counted.
//!
//! **The whole side at equal weights**, along the same triples: the parts
//! with `zeta_third` (T's moved term and k = 2, 1 and 0 at the
//! Lagrangian's ζ) and
//! `qd_equal_skeleton_relaxed_<sc|pc>`'s k = 3, against
//! `qd_equal_third_<sc|pc>`'s e_rho, orbital, ci and pairs rows (the pairs
//! row ζ's) and `qd_equal_multiplier_<sc|pc>`'s `cas`, at the unequal
//! case's bar over these fixtures, S of `multiplier_z` and `zeta_hessian`
//! together. **The Lagrangian's group** alone: the side at λ^C and ζ^C
//! zero less E_ρ's parts and its κ_oo rows (`qd_equal_skeleton_root`'s
//! k = 3), against the orbital, ci and pairs rows, at the parts file's
//! third group's bar. A triple with a compared row the fixtures record
//! within its error (the multiplier row's within its `difference_error`)
//! is printed and not counted. **The controls**, each from the same calls:
//! - the side less ζ's shares, `zeta_third` and what ζ^C moves of
//!   `zeta_hessian`, misses past the bar, and by more than ten times the
//!   side's own miss, at every counted triple;
//! - the group with `z_terms` at a zero equal pair's θ^x, and that less
//!   the CI chart's multipliers too (`zeta_shifts`' part of `zeta_hessian`,
//!   and `chart_multipliers`' term by `Second::term`), and with those
//!   multipliers alone out: each term is under the bar, so the three are
//!   told from the whole at [`GROUP_FLOOR`]: the group is within it and
//!   each of the three past it, at every counted triple.
//!
//! **Inputs**, plain stacks along the fixtures' own at each point
//! (`<qd_unequal|qd_equal>`): the CP columns x^A, Θ at every pair
//! (`qd::share::columns`), and the tangents' κ, the point's; the
//! Lagrangian's (Z, {z_r}, Θ) and its ζ (zero at unequal), X_N and W^P, each contraction's `Qd`; (Z,
//! {z_r}, Θ)^C, `<point>_responses_zx_<sc|pc>.npy`; ζ^C,
//! `qd_equal_responses_zetax_<sc|pc>.npy` at equal weights and zero at
//! unequal; and b^A's E_ρ, Z and pairs shares,
//! `<point>_b_shares_<sc|pc>.npy`'s orbital rows. Each root's one-hot
//! inputs are its RDMs and Fock at its one-hot weights, built in the
//! plan.
//!
//! Slow: the point's plan and this one.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::HashMap;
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
use fb_mcscf::df_cubic::{self, K2Inputs};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian_response::Columns;
use fb_mcscf::nevpt2::cubic::cas_parts;
use fb_mcscf::nevpt2::cubic::qd_body::casscf::{self, Spans};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::rotating_pairs;
use fb_mcscf::{exy, hessian_explicit, sa_terms};

use crate::common;

use common::nevpt2_cubic::Manifest;
use common::nevpt2_cubic::multiplier::{Second, Term};
use common::nevpt2_cubic::qd::b_shares;
use common::nevpt2_cubic::qd::multiplier as qd_multiplier;
use common::nevpt2_cubic::qd::point::{CONTRACTIONS, Point};
use common::nevpt2_cubic::qd::rows_bar::rows_bar;
use common::nevpt2_cubic::qd::share;
use common::nevpt2_cubic::total::Reference;
use common::nevpt2_reference_point::{self as reference_point, GAUGE};
use common::nevpt2_water::{
    self as water, Cas, Contraction, EriS, Run, SA_POINT_TOL_GRAD, Sa, Shared,
};
use common::pass::{download, upload};

use super::nevpt2_cubic_multiplier_device::{Along, pairs};
use super::nevpt2_cubic_qd_body_casscf_parts_device::{seen_in, third_seen, x_rho};
use super::nevpt2_cubic_qd_unequal_straight_device::directions;
use common::nevpt2_cubic::assembly::split;
use common::nevpt2_cubic::read_in;
use common::nevpt2_cubic::straight::TRIPLES;

/// The parts `casscf` returns, in its order, then `zeta_third`'s.
const NAMES: [&str; 8] = [
    "e_rho_2",
    "e_rho_1",
    "e_rho_0",
    "z_terms",
    "koo_rows",
    "multiplier_z",
    "zeta_hessian",
    "zeta_third",
];
/// `qd_unequal_third`'s rows the parts are: e_rho, orbital, ci and pairs,
/// of its seven terms, each value then its bar.
const ROWS: [usize; 4] = [1, 3, 4, 5];
const TERMS: usize = 7;
const COLUMNS: usize = 6;
/// `qd_unequal_multiplier`'s row: its g_cas share, the difference's own
/// error, and the row's length.
const CAS: (usize, usize, usize) = (3, 2, 11);
/// The response's residual τ, every column's (the one-root
/// `nevpt2_cubic_multiplier_z_device`'s).
const TAU: f64 = 1e-10;
/// What tells the Lagrangian's group from one with a term out at equal
/// weights, hartree/bohr³. The group's own miss is the committed k = 3
/// rows' rounding: `relaxed` less `root` at steps of 0.75 to 2 times
/// their 2⁻⁷ scatters about its even fit in h by up to 1.1e-6 a D(2⁻⁷),
/// 4/3 of it in R, against 1e-7 of `qd_equal_third`'s rows and 1e-10 from
/// run to run. The floor is 2.7 of that; the least term out is 9.6e-6.
const GROUP_FLOOR: f64 = 4e-6;
/// The harness's step at equal weights, bohr: `qd_equal_multiplier`'s,
/// 2⁻⁹.
pub(crate) const H: f64 = 1.0 / 512.0;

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

/// A further call of `casscf` at one contraction's inputs.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Bare {
    /// (Z, {z_r}, Θ)^C zero and ζ^C less `cas_parts::zeta_shifts`, so that
    /// `zeta_hessian` is at ζ^C itself.
    Zeta,
    /// (Z, {z_r}, Θ)^C and ζ^C zero: what the Lagrangian's multipliers
    /// leave.
    Lagrangian,
    /// [`Bare::Lagrangian`] with every equal pair's θ^x zero in the CP
    /// columns.
    Still,
}

/// What the probe saw: the roots, each contraction's eight parts, each
/// root's generalized Fock at its one-hot weights, and each contraction's
/// parts at each [`Bare`] asked for, in its order.
#[derive(Default)]
pub(crate) struct Got {
    pub(crate) roots: Vec<f64>,
    pub(crate) parts: [[Vec<f64>; 8]; 2],
    pub(crate) focks: Vec<Vec<f64>>,
    pub(crate) bare: [Vec<[Vec<f64>; 8]>; 2],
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
            let each_still: Vec<K2Inputs<'_>> = (points.iter().zip(&host_rdms))
                .map(|(point, (g1, g2))| inputs!(point, (g1, g2), &still))
                .collect();
            let average_still = inputs!(&average_point, (&p.gamma_sa, &gamma2_sa), &still);
            let mut bare: [Vec<[Vec<f64>; 8]>; 2] = Default::default();
            for &k in &e.run {
                let (side, bare) = (&e.sides[k], &mut bare[k]);
                for &call in &e.bare {
                    let mut parts: [Vec<f64>; 8] = std::array::from_fn(|_| vec![0.0; x.pow(3)]);
                    let [e2, e1, e0, z_terms, koo, mz, zeta, _] = &mut parts;
                    let lambdas = vec![0.0; side.lambdas.len()];
                    let mut zetas = vec![0.0; side.zetas.len()];
                    if call == Bare::Zeta {
                        let given = side.zetas.iter().zip(&side.shifts);
                        zetas
                            .iter_mut()
                            .zip(given)
                            .for_each(|(t, (z, s))| *t = z - s);
                    }
                    let (average, each) = match call {
                        Bare::Still => (&average_still, &each_still),
                        Bare::Zeta | Bare::Lagrangian => (&average, &each),
                    };
                    casscf::casscf(
                        manager,
                        &s.dims,
                        held,
                        (&mut tenants, &mut *p.relaxed, p.sets),
                        (average, each, &columns),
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

pub(crate) fn tag(c: Contraction) -> &'static str {
    match c {
        Contraction::Sc => "sc",
        Contraction::Pc => "pc",
    }
}

/// The probe's plan at the point `p`, its fixtures' prefix `at` (the
/// module's "Inputs"), with [`Got`]'s `bare` calls.
pub(crate) fn probe_at(p: &Point, at: &str, bare: &[Bare]) -> Got {
    probe_of(p, at, &[0, 1], bare)
}

/// [`probe_at`] of the contractions `run` alone, the others' parts zero.
fn probe_of(p: &Point, at: &str, run: &[usize], bare: &[Bare]) -> Got {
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
    let got = probe_at(&p, "qd_unequal", &[]);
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
    let multiplier_doc = Manifest::read("qd_unequal_multiplier").doc["record"].clone();
    let dirs = directions(&p);
    let mut past = Vec::new();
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
        // b^A's E_ρ, Z and pairs shares (`b_shares::PARTS`).
        let shares_bar = rows_bar("qd_unequal_b_shares", &p, k, 1..4);
        let mut counted = 0;
        let least_kept = match contraction {
            Contraction::Sc => None,
            Contraction::Pc => Reference::read_case("qd_unequal_", contraction).least_kept,
        };
        for (row, triple) in TRIPLES.iter().enumerate() {
            let d = triple.map(|i| &dirs[i][..]);
            let parts: Vec<f64> = got.parts[k].iter().map(|part| along(part, d)).collect();
            let (k3, k3_bar) = (relaxed[row], relaxed[rows + row]);
            let at = |term: usize, column: usize| third[(row * TERMS + term) * COLUMNS + column];
            let (cas, difference_error) = (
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
            let rows_error = ROWS.iter().map(|&t| at(t, 1)).sum::<f64>();
            let abs_d = d.map(|v| v.iter().map(|x| x.abs()).collect::<Vec<f64>>());
            let koo_bar = along(&shares_bar, [&abs_d[0][..], &abs_d[1][..], &abs_d[2][..]]);
            let bar = 2.0 * (rows_error + difference_error) + k3_bar + koo_bar + s + kept;
            let miss = (analytic - want).abs();
            println!(
                "{contraction:?} {triple:?}: k3 {k3:+.8e} (its moved term {:+.3e}), {}; sum \
                 {analytic:+.10e} against {want:+.10e} (e_rho {:+.6e}, orbital {:+.6e}, ci \
                 {:+.6e}, pairs {:+.6e}, cas {cas:+.6e}); miss {miss:.3e}, {:.3} of the bar \
                 {bar:.3e} (rows {rows_error:.1e}, difference_error {difference_error:.1e}, k3 \
                 {k3_bar:.1e}, S {s:.1e}, kept {kept:.1e})",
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
            println!("{contraction:?} {triple:?}: the κ_oo rows' bar {koo_bar:.3e}");
            let seen = (["e_rho", "orbital", "ci", "pairs"].iter())
                .map(|term| third_seen(t, term, *triple))
                .chain(multiplier_doc[t]["visibility"][row][0].as_f64())
                .fold(f64::INFINITY, f64::min);
            if seen <= 1.0 {
                println!("{contraction:?} {triple:?}: visibility {seen:.1}, not counted");
                continue;
            }
            counted += 1;
            if miss > bar {
                past.push(format!(
                    "{contraction:?} {triple:?}: the CASSCF side {analytic:e} against {want:e}, \
                     off {miss:e}, past {bar:e}"
                ));
            }
        }
        assert!(counted > 0, "{contraction:?}: no triple is visible");
    }
    println!("done in {:.1} s", start.elapsed().as_secs_f64());
    assert!(past.is_empty(), "past their bars: {past:#?}");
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
fn chart_inputs(p: &Point, k: usize) -> ((usize, usize), Vec<f64>, Vec<f64>) {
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

/// Check (a) at equal weights (the module's doc), SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_casscf_sides_zeta_hessian_is_the_pairs_multiplier_term_at_equal_weights_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = Instant::now();
    let mut p = Point::equal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    assert!(
        rotating_pairs(&p.weights).all(|rotates| !rotates),
        "every pair is an equal one"
    );
    let got = probe_at(&p, "qd_equal", &[]);
    println!("the probe: {:.1} s", start.elapsed().as_secs_f64());
    let dim = p.roots.len() / p.weights.len();
    for (k, (mine, theirs)) in got.roots.chunks(dim).zip(p.roots.chunks(dim)).enumerate() {
        let overlap: f64 = mine.iter().zip(theirs).map(|(u, v)| u * v).sum();
        assert!(
            (overlap - 1.0).abs() < 1e-8,
            "root {k}: the plan's is not the point's, overlap {overlap}"
        );
    }
    // The reference's path along (κ_nr, c) alone.
    let w = &p.water;
    let orbital_pairs = Pairs::new(w.n_mo, w.n_core, w.n_act).expect("the pairs");
    p.tangents.kappa = split(&p.tangents.kappa, &orbital_pairs, w.n_mo).0;
    let dirs = directions(&p);
    let seconds: HashMap<(usize, usize), Second> = (pairs().into_iter())
        .map(|(i, j)| {
            let begun = Instant::now();
            let second = qd_multiplier::second(&p, (&dirs[i], &dirs[j]), H);
            println!(
                "D_ab g along ({i}, {j}): {:.1} s",
                begun.elapsed().as_secs_f64()
            );
            ((i, j), second)
        })
        .collect();
    let second = |i: usize, j: usize| &seconds[&(i.min(j), i.max(j))];
    for (k, contraction) in CONTRACTIONS.into_iter().enumerate() {
        let t = tag(contraction);
        let (_, zetax) = read_in(
            "qd_equal_responses",
            &format!("qd_equal_responses_zetax_{t}.npy"),
        );
        let shifts = zeta_shifts(&p, k);
        let along_d: Vec<Along> = (dirs.iter())
            .map(|d| shifted(zeta_along(&p, &zetax, d), 1.0, &combined(&shifts, d)))
            .collect();
        let mut counted = 0;
        for triple in TRIPLES {
            let [i, j, l] = triple;
            let term = [(i, j, l), (j, l, i), (i, l, j)]
                .iter()
                .map(|&(a, b, c)| second(a, b).term(&along_d[c].value(), Some(&along_d[c].bar())))
                .fold(Term::default(), |s, t| s.plus(&t));
            let (want, richardson) = term.richardson(2);
            let propagated = term.propagated.iter().sum::<f64>();
            let bar = 2.0 * (richardson - propagated) + propagated;
            let analytic = along(&got.parts[k][6], triple.map(|i| &dirs[i][..]));
            let (miss, visible) = ((analytic - want).abs(), want.abs() > bar);
            println!(
                "{contraction:?} {triple:?}: zeta_hessian {analytic:+.10e} against \
                 {want:+.10e} ± {bar:.3e} (ζ^C's {propagated:.1e}); miss {miss:.3e}, {:.3} of the \
                 bar{}",
                miss / bar,
                if visible {
                    ""
                } else {
                    "; within its bar, not counted"
                }
            );
            if visible {
                counted += 1;
                assert!(
                    miss <= bar,
                    "{contraction:?} {triple:?}: ζ's Hessian share {analytic:e} against \
                     {want:e}, off {miss:e}, past {bar:e}"
                );
            }
        }
        assert!(counted > 0, "{contraction:?}: no triple's term is visible");
    }
    println!("done in {:.1} s", start.elapsed().as_secs_f64());
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_casscf_side_is_the_whole_paths_at_equal_weights_sc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    equal_side(0);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_casscf_side_is_the_whole_paths_at_equal_weights_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    equal_side(1);
}

/// Check (a) of the whole side and of the Lagrangian's group at equal
/// weights, with their controls (the module's doc), under
/// [`CONTRACTIONS`]' `k`.
#[allow(
    clippy::too_many_lines,
    reason = "the fixtures, then each triple's sum, its group and the controls"
)]
fn equal_side(k: usize) {
    let start = Instant::now();
    let mut p = Point::equal();
    assert!(
        rotating_pairs(&p.weights).all(|rotates| !rotates),
        "every pair is an equal one"
    );
    let got = probe_of(&p, "qd_equal", &[k], &[Bare::Lagrangian, Bare::Still]);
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
        Manifest::read("qd_equal_responses").doc["record"]["operator"]["inverse_norm"]
            .as_f64()
            .expect("‖A⁻¹‖");
    let multiplier_doc = Manifest::read("qd_equal_multiplier").doc["record"].clone();
    let dirs = directions(&p);
    let (m, n) = (p.water.n_mo, p.coordinates());
    let orbital_pairs = Pairs::new(m, p.water.n_core, p.water.n_act).expect("the pairs");
    let count = orbital_pairs.count();
    let kappa = split(&p.tangents.kappa, &orbital_pairs, m);
    let bars = [1..4, 2..4].map(|parts| rows_bar("qd_equal_b_shares", &p, k, parts));
    // D_ab g along (κ_nr, c) alone, the path `multiplier_z` takes.
    p.tangents.kappa = kappa.0.clone();
    let seconds: HashMap<(usize, usize), Second> = (pairs().into_iter())
        .map(|(i, j)| ((i, j), qd_multiplier::second(&p, (&dirs[i], &dirs[j]), H)))
        .collect();
    let second = |i: usize, j: usize| &seconds[&(i.min(j), i.max(j))];
    println!("D_ab g: {:.1} s", start.elapsed().as_secs_f64());
    let mut past = Vec::new();
    let contraction = CONTRACTIONS[k];
    let t = tag(contraction);
    let (_, third) = read_in("qd_equal_third", &format!("qd_equal_third_{t}.npy"));
    let (_, multiplier) = read_in(
        "qd_equal_multiplier",
        &format!("qd_equal_multiplier_{t}.npy"),
    );
    let skeleton = |array: &str| {
        let (shape, v) = read_in(
            "qd_equal_skeleton",
            &format!("qd_equal_skeleton_{array}_{t}.npy"),
        );
        assert_eq!(shape[0], 5, "the skeleton set's columns");
        (shape[1], v)
    };
    let (rows, relaxed) = skeleton("relaxed");
    let (_, root) = skeleton("root");
    let least_kept = match contraction {
        Contraction::Sc => None,
        Contraction::Pc => Reference::read_case("qd_equal_", contraction).least_kept,
    };
    // E_ρ's κ_oo rows, at −X_ρ and b^A's E_ρ share alone.
    let shares = b_shares::read("qd_equal_b_shares", contraction);
    let rho_share: Vec<f64> = (0..n * count)
        .map(|e| shares.value[1][(e % count) * n + e / count])
        .collect();
    let minus: Vec<f64> = x_rho(&got.focks, &p.qd[k].w).iter().map(|v| -v).collect();
    let zero = vec![0.0; n * count];
    let rho_rows = cas_parts::rows(
        &orbital_pairs,
        m,
        &minus,
        (&kappa.0, &kappa.1),
        (&rho_share, &zero),
    );
    // The CI chart's rows along each direction.
    let (extents, columns, z) = chart_inputs(&p, k);
    let chart = cas_parts::chart_multipliers(extents, &columns, &z, &p.weights);
    let chart_d: Vec<Along> = (dirs.iter())
        .map(|d| {
            let mut z_o = combined(&chart, d);
            let z_c = z_o.split_off(count);
            let zeros = |v: &[f64]| vec![0.0; v.len()];
            Along {
                bar: [zeros(&z_o), zeros(&z_c), zeros(&p.h_mo)],
                zc: zeros(&p.h_mo),
                z_o,
                z_c,
            }
        })
        .collect();
    let whole = &got.parts[k];
    let [lagrangian, still] = &got.bare[k][..] else {
        panic!("the two bare calls");
    };
    let (mut counted, mut control_least) = (0, f64::INFINITY);
    for (row, triple) in TRIPLES.iter().enumerate() {
        let d = triple.map(|i| &dirs[i][..]);
        let abs_d = triple.map(|i| dirs[i].iter().map(|v| v.abs()).collect::<Vec<f64>>());
        let abs_d = [&abs_d[0][..], &abs_d[1][..], &abs_d[2][..]];
        let at = |term: usize, column: usize| third[(row * TERMS + term) * COLUMNS + column];
        let parts: Vec<f64> = whole.iter().map(|part| along(part, d)).collect();
        let bare: Vec<f64> = lagrangian.iter().map(|part| along(part, d)).collect();
        let (k3, k3_bar) = (relaxed[row], relaxed[rows + row]);
        let (r3, r3_bar) = (root[row], root[rows + row]);
        let (difference_error, cas) = (
            multiplier[row * CAS.2 + CAS.1],
            multiplier[row * CAS.2 + CAS.0],
        );
        println!(
            "{contraction:?} {triple:?}: k3 {k3:+.6e}, root k3 {r3:+.6e}, {}",
            (NAMES.iter().zip(&parts))
                .map(|(name, v)| format!("{name} {v:+.6e}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
        let rounding = |summands: &[f64]| {
            let largest = summands.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
            least_kept.map_or(0.0, |kept| f64::EPSILON / kept * largest)
        };
        // The Lagrangian's group.
        let koo = bare[4] - along(&rho_rows, d);
        let rest = [3, 4, 5];
        let want: f64 = rest.iter().map(|&t| at(t, 0)).sum();
        let group = bare[3] + koo + bare[5] + bare[6] + parts[7] + (k3 - r3);
        let bar = 2.0 * rest.iter().map(|&t| at(t, 1)).sum::<f64>()
            + k3_bar
            + r3_bar
            + along(&bars[1], abs_d)
            + rounding(&[bare[3], koo, bare[5], bare[6], parts[7], k3, r3, want]);
        let still_group = group - bare[3] + along(&still[3], d);
        let [i, j, l] = *triple;
        let (rows_term, _) = [(i, j, l), (j, l, i), (i, l, j)]
            .iter()
            .map(|&(a, b, c)| second(a, b).term(&chart_d[c].value(), None))
            .fold(Term::default(), |s, t| s.plus(&t))
            .richardson(2);
        let neither = still_group - bare[6] - rows_term;
        let unshifted = group - bare[6] - rows_term;
        println!(
            "{contraction:?} {triple:?}: the Lagrangian's group against {want:+.10e} \
             (orbital {:+.4e}, ci {:+.4e}, pairs {:+.4e}), bar {bar:.3e}: off {:+.3e}; with \
             no equal pair's θ in z_terms {:+.3e}; without the chart's terms {:+.3e}; with \
             neither {:+.3e} \
             (chart rows {rows_term:+.4e}, ζ shift {:+.4e})",
            at(3, 0),
            at(4, 0),
            at(5, 0),
            group - want,
            still_group - want,
            unshifted - want,
            neither - want,
            bare[6]
        );
        println!(
            "{contraction:?} {triple:?}: the group's parts: z_terms {:+.6e} (still {:+.6e}), \
             κ_oo rows {koo:+.6e}, multiplier_z {:+.6e}, zeta_hessian {:+.6e}, zeta_third \
             {:+.6e}, k3 {:+.6e}",
            bare[3],
            along(&still[3], d),
            bare[5],
            bare[6],
            parts[7],
            k3 - r3
        );
        // The whole side.
        let side = k3 + parts.iter().sum::<f64>();
        let side_want = want + at(1, 0) + cas;
        let side_bar = 2.0 * (ROWS.iter().map(|&t| at(t, 1)).sum::<f64>() + difference_error)
            + k3_bar
            + along(&bars[0], abs_d)
            + inverse_norm * TAU * (parts[5] + parts[6]).abs().max(cas.abs())
            + rounding(&[&parts[..], &[k3, at(1, 0), want, cas]].concat());
        let miss = (side - side_want).abs();
        let control = (side - parts[7] - (parts[6] - bare[6]) - side_want).abs();
        let seen = (["e_rho", "orbital", "ci", "pairs"].iter())
            .map(|term| seen_in("qd_equal_third", t, term, *triple))
            .chain(multiplier_doc[t]["visibility"][row][1].as_f64())
            .fold(f64::INFINITY, f64::min);
        println!(
            "{contraction:?} {triple:?}: the side {side:+.10e} against {side_want:+.10e}, off \
             {:+.3e}, {:.3} of the bar {side_bar:.3e}; without ζ's shares {control:.3e}, \
             {:.1} of the bar; visibility {seen:.1}",
            side - side_want,
            miss / side_bar,
            control / side_bar
        );
        if seen <= 1.0 {
            println!("{contraction:?} {triple:?}: within a row's error, not counted");
            continue;
        }
        counted += 1;
        control_least = control_least.min(control / side_bar);
        if control <= side_bar || control <= 10.0 * miss {
            past.push(format!(
                "{contraction:?} {triple:?}: without ζ's shares the side misses by only \
                 {control:e}, its bar {side_bar:e} and own miss {miss:e}"
            ));
        }
        let own = (group - want).abs();
        if own > GROUP_FLOOR {
            past.push(format!(
                "{contraction:?} {triple:?}: the Lagrangian's group off {own:e}, past the floor \
                 {GROUP_FLOOR:e} its controls are told from it by"
            ));
        }
        for (what, left) in [
            ("no equal pair's θ in z_terms", still_group),
            ("none of the chart's terms", unshifted),
            ("neither", neither),
        ] {
            let out = (left - want).abs();
            println!(
                "{contraction:?} {triple:?}: with {what} {:.1} floors, its own miss {:.2}",
                out / GROUP_FLOOR,
                own / GROUP_FLOOR
            );
            if out <= GROUP_FLOOR {
                past.push(format!(
                    "{contraction:?} {triple:?}: with {what} the group misses by only {out:e}, \
                     within the floor {GROUP_FLOOR:e}"
                ));
            }
        }
        for (what, miss, bar) in [
            ("the side", miss, side_bar),
            ("the Lagrangian's group", own, bar),
        ] {
            if miss > bar {
                past.push(format!(
                    "{contraction:?} {triple:?}: {what} off {miss:e}, past {bar:e}"
                ));
            }
        }
    }
    println!("{contraction:?}: without ζ's shares at least {control_least:.1} times the bar");
    if counted == 0 {
        past.push(format!("{contraction:?}: no triple is visible"));
    }
    println!("done in {:.1} s", start.elapsed().as_secs_f64());
    assert!(past.is_empty(), "past their bars: {past:#?}");
}
