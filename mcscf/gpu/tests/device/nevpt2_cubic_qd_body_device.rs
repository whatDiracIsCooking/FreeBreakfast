//! `fb_mcscf::nevpt2::cubic::qd_body` (tier 4; `docs/nevpt2_cubic.md`, "A
//! QD state", "One root, assembled", "The bars"): term (i) at the
//! harness's QD points, unequal and equal weights, SC and PC (PC at
//! `point::PC_FLOOR`), in one plan a point and a contraction: the
//! skeleton's tenants at the region's start, the point's, then
//! `qd_body::Spans`.
//!
//! - **The inputs** are the two sides' cases': N's adjoint at W^P, the
//!   first-order adjoints 𝔞^C, the tangents and z^c,C as
//!   `nevpt2_cubic_qd_body_functional_device` builds them; the CP columns,
//!   each root's inputs, the Lagrangian's (Z, {z_r}, Θ) and ζ, their
//!   responses, κ and b^A's shares as `qd::body_probe` does.
//! - **Check (a)**, along `qd_<point>_total`'s rows (a, b, v), (a, b)
//!   `PAIRS` over the straight set's directions and v the directional
//!   reference's: the body's total plus k = 3, `qd_<point>_skeleton`'s
//!   `adjoint` and `relaxed` rows, against aᵀ R(v) b less eq. qd3's terms,
//!   the energies' own R_Pᵀ H_eff^abv R_P. The bar is twice R(v)'s bar and
//!   the pair bound, the k = 3 rows' bars, and the row's S and kept-span
//!   terms (`extra`), under PC plus ε / kept of the total's largest
//!   element. The committed responses' own bars are not in it: the row
//!   prints them (`multiplier_error`) and the harness's own term (i).
//! - **The reordering identity**: the total against the sides' own calls
//!   in the same plan, after the body's on the same tenants, their parts
//!   summed by the same `accumulate`. The product's lines are the
//!   caller's, so the second call is handed the first's, kept on the host.
//!   The bar is the parts' bars added, as `one_root`'s: `z_terms`' the
//!   summation bound 2 N u Σ|summands| at the largest, N = n_ao² n_aux,
//!   its k = 2, 1 and 0 groups' magnitudes and `k2_z`'s stencil's
//!   (`df_cubic::k2_z_magnitude`); each other part's 1e-10 of its largest
//!   element; under PC each part adds ε / kept of it, far over the
//!   summation bound, which the PC cases leave out.
//! - **k = 3 at N's adjoint** ([`Skeleton3`], a case of its own):
//!   `adjoint_xyz` at the state's extra MO adjoint, the skeleton step's
//!   analytic term, along `qd_<point>_skeleton`'s five rows against its
//!   `adjoint` column, the same functional ⟨h̄, h_MO⟩ + ⟨Λ, B_MO⟩ on the
//!   one parametrization with no V_nn, within the rows' bars. Those bars
//!   are most of check (a)'s; the case prints the difference of each row
//!   with v, by which check (a)'s miss moves at the analytic term.
//! - **Printed, not gated**: every part along the rows, the sum's
//!   asymmetry, and its sum over the atoms on each index, k = 3's absent.
//!
//! **At dynamic weights** (`fb_mcscf::nevpt2::cubic::qd_dynamic::body`; the
//! page's "Dynamic weights"), the harness's dynamic point, SC, in one plan:
//!
//! - **The inputs** past the fixed-weight ones: the weight slot ẇ
//!   (`Rates::slot`) in the first-order adjoints and the product's lines,
//!   and the CASSCF side's call as `nevpt2_cubic_qd_dynamic_casscf_device`
//!   builds it. k = 3 is the library's in both sides, N's `adjoint_xyz`
//!   and `k3_averaged` at the mix v, neither with a bar of its own.
//! - **Check (a)** along `qd_dynamic_total`'s three rows, against aᵀ R(v)
//!   b less eq. qd3's terms, within twice R(v)'s bar and the pair bound,
//!   plus S (`energies_bar`). On the third, less the W‴ term
//!   (`qd::total::weight_third`), it misses by more than [`CONTROL`] bars.
//! - **At zero rates** (β = [`STILL`], W′, W″ and W‴ zero to rounding) it
//!   is `qd_body`, elementwise within [`SAME`] of the parts' largest
//!   elements added. Both are handed the first call's lines, kept on the
//!   host, and its first-order adjoints, so neither runs a product.
//!
//! Slow (`docs/testing.md`, "Slow cases"): the harness's fixtures' fast
//! cases are this set's.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::Mutex;
use std::time::Instant;

use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::max_abs;
use fb_core::testing::max_abs_diff;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::testing::download_at;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, EriManager};
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::adjoint_xy::{self, Skeleton};
use fb_mcscf::adjoint_xyz;
use fb_mcscf::derivative::Point as DerivativePoint;
use fb_mcscf::df_cubic::{
    self, K2Average, K2Inputs, K2Spans, K10Inputs, K10Spans, k0_z, k1_z, k2_z, k2_z_magnitude,
};
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::gradient::MoAdjoint;
use fb_mcscf::hessian_response::Columns;
use fb_mcscf::nevpt2::cubic::qd_body::{Spans, casscf, functional, qd_body};
use fb_mcscf::nevpt2::cubic::{accumulate, cas_parts, qd_dynamic};
use fb_mcscf::nevpt2::cubic_product::{
    qd_pc_cubic_product, qd_pc_cubic_product_pool, qd_pc_cubic_product_scratch,
    qd_sc_cubic_product, qd_sc_cubic_product_scratch,
};
use fb_mcscf::nevpt2::hessian_product::{
    pc_hessian_product_pool, product_len, qd_pc_hessian_product, qd_pc_hessian_product_scratch,
    qd_sc_hessian_product, qd_sc_hessian_product_pool, qd_sc_hessian_product_scratch,
};
use fb_mcscf::nevpt2::pc_adjoint::HeldPool;
use fb_mcscf::nevpt2::{pc_adjoint, qd_adjoint, sc_adjoint, zc};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::rotating_pairs;
use fb_mcscf::{exy, hessian_explicit, sa_terms};

use crate::common;
use crate::common::nevpt2_water::Shape as _;
use crate::nevpt2_cubic_qd_body_functional_device::{contract, n_adjoint, stacks};
use crate::nevpt2_cubic_qd_dynamic_casscf_device::dynamic_side;
use crate::nevpt2_cubic_qd_dynamic_couplings_device::unit;
use crate::nevpt2_cubic_qd_dynamic_total_device::{ROWS, energies_bar};
use crate::nevpt2_cubic_qd_unequal_skeleton_device::TRIPLES;
use crate::nevpt2_cubic_qd_unequal_straight_device::directions;

use common::nevpt2_cubic::assembly::split;
use common::nevpt2_cubic::point::PC_FLOOR;
use common::nevpt2_cubic::qd::body_probe::{self, Side};
use common::nevpt2_cubic::qd::point::{Point, Qd};
use common::nevpt2_cubic::qd::{share, total};
use common::nevpt2_cubic::straight::PAIRS;
use common::nevpt2_cubic::total::Reference;
use common::nevpt2_cubic::{Manifest, read_in};
use common::nevpt2_reference_point::{self as reference_point, GAUGE};
use common::nevpt2_water::{
    self as water, BATCH, Cas, Contraction, EriS, Run, SA_POINT_TOL_GRAD, Sa, Shared,
};
use common::pass::{download, download_part, upload};

/// The parts, in `qd_body`'s order.
pub(crate) const NAMES: [&str; 12] = [
    "e_rho_2",
    "e_rho_1",
    "e_rho_0",
    "z_terms",
    "koo_rows",
    "multiplier_z",
    "zeta_hessian",
    "zeta_third",
    "skeleton_second",
    "rotation",
    "product",
    "multiplier_zc",
];
/// The parts at dynamic weights, in `qd_dynamic::body`'s order.
pub(crate) const DYNAMIC_NAMES: [&str; 12] = [
    "e_rho_2",
    "e_rho_1",
    "e_rho_0",
    "z_terms",
    "koo_rows",
    "multiplier_z",
    "cross",
    "dynamic_third",
    "skeleton_second",
    "rotation",
    "product",
    "multiplier_zc",
];
/// The β of zero rates, 1/hartree: W′ is of its square.
const STILL: f64 = 1e-60;
/// What the third row misses by without the W‴ term, in bars.
pub(crate) const CONTROL: f64 = 10.0;
/// `z_terms`' place among them.
const Z_TERMS: usize = 3;
/// A part's bar in the identity, of its largest element: the same terms in
/// another order through the device's reductions.
const SAME: f64 = 1e-10;
/// The directions the QD Hessian product takes at once.
const K: usize = 4;
/// `qd_<point>_total`'s row: the harness's L part and multiplier part, the
/// latter's bar, eq. qd3's terms and the pair bound, aᵀ R(v) b and its bar.
pub(crate) const COLUMNS: usize = 10;
const HARNESS: (usize, usize) = (2, 4);
const MULTIPLIER_ERROR: usize = 5;
pub(crate) const EIGENVALUE: (usize, usize) = (6, 7);
pub(crate) const REFERENCE: (usize, usize) = (8, 9);
/// `qd_<point>_skeleton`'s rows with v, `PAIRS`' (`TRIPLES` of
/// `nevpt2_cubic_qd_unequal_skeleton_device`), of its five.
pub(crate) const SKELETON: (usize, usize) = (3, 5);

/// The plan's extra. The functional side's: the point's h, B, roots and
/// z^c, the stacks (ḣ, Ḃ, raw ċ, κ, κ_nr) and z^c,C. The CASSCF side's:
/// C₀, the CP columns apart at the weights and packed at every pair's
/// rotation, (κ_nr, κ_oo), the state's [`Side`] and the Lagrangian's ζ.
struct Extra {
    contraction: Contraction,
    weights: Vec<f64>,
    h_mo: Vec<f64>,
    b_mo: Vec<f64>,
    roots: Vec<f64>,
    zc: Vec<f64>,
    stacks: [Vec<f64>; 5],
    zcs: Vec<f64>,
    c: Vec<f64>,
    columns: [Vec<f64>; 3],
    every: Vec<f64>,
    kappa: (Vec<f64>, Vec<f64>),
    side: Side,
    zeta: Vec<f64>,
}

/// What the plan saw: the roots, the body's parts, total and returned
/// asymmetries and sum rule, the sides' own parts, and `z_terms`' summands
/// elementwise.
struct Got {
    roots: Vec<f64>,
    parts: [Vec<f64>; 12],
    total: Vec<f64>,
    sums: (f64, f64, f64),
    apart: [Vec<f64>; 12],
    summands: Vec<f64>,
    /// At dynamic weights, the parts and total of the body at zero rates,
    /// then `qd_body`'s.
    still: Vec<([Vec<f64>; 12], Vec<f64>)>,
}

/// gpu0's buffers: the functional side's (C and h_AO, the point's h, B,
/// roots and z^c, the stacks, z^c,C, the first-order adjoints, N's adjoint
/// and the walk's arrays, PC's status), the metric and M¹, the active
/// space's four, each root's Fock matrices and RDMs at its one-hot
/// weights with their scratch; the host ends and work.
struct Bufs {
    c: DeviceBuf<f64>,
    h_ao: DeviceBuf<f64>,
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    stacks: [DeviceBuf<f64>; 5],
    zcs: DeviceBuf<f64>,
    first: DeviceBuf<f64>,
    adjoint: [DeviceBuf<f64>; 3],
    w_act: DeviceBuf<f64>,
    arrays: [DeviceBuf<f64>; 2],
    metric: DeviceBuf<f64>,
    m1: DeviceBuf<f64>,
    active: [DeviceBuf<f64>; 4],
    matrices: Vec<[DeviceBuf<f64>; 4]>,
    rdms: Vec<[DeviceBuf<f64>; 2]>,
    fock_scratch: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    work: Vec<f64>,
    host: Option<PinnedBuf<f64>>,
    line_host: Option<PinnedBuf<f64>>,
    line_end: Option<PinnedBuf<f64>>,
    chunk_host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
    pools: [HeldPool; 2],
}

struct ProbeOutput {
    sa: Sa,
    spans: Option<(Spans, [Span<f64>; 2])>,
    groups: Option<(K2Spans, K10Spans)>,
    bufs: Bufs,
    got: Mutex<Option<Got>>,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, Extra>> for Probe {
    const NAME: &'static str = "qd_body";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Extra>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Extra>) -> Placement {
        Placement::AllGpus
    }

    fn demands(
        s: &Shared<Extra>,
        gpus: usize,
        on: &mut Demands<'_, Run<ProbeOutput, Extra>, Self>,
    ) {
        let w = &s.water;
        let calls = [
            reference_point::least(s),
            Cas::demands(s),
            adjoint_xy::least(&s.dims, &s.aux, w.n_mo, gpus.max(1)),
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

    #[allow(clippy::too_many_lines, reason = "the two sides' tenants and buffers")]
    fn mem_budget(s: &Shared<Extra>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let e = &s.extra;
        let f = s.functional();
        let w = &s.water;
        let (n, m, q, a, r) = (
            s.dims.n_ao,
            f.n_mo(),
            f.counts.aux,
            w.n_act,
            e.weights.len(),
        );
        let (m2, qm2, ny, dim) = (m * m, q * m * m, e.roots.len(), s.dim());
        let n_atom = w.molecule.natoms() as usize;
        let k = 3 * n_atom;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The skeleton's tenants at the region's start, laid first.
        let skeleton = adjoint_xy::Spans::new(&s.dims, n_atom, m, 1);
        let _: Span<u8> = device.span(skeleton.gpu0().0);
        let _: Span<u8> = pinned.span(skeleton.gpu0().1);
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &e.weights)?
            .started_at(e.c.clone())
            .converged_to(SA_POINT_TOL_GRAD)
            .gauged(GAUGE);
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let counts = f.counts;
        let (hessian, cubic) = match e.contraction {
            Contraction::Sc => (
                qd_sc_hessian_product_scratch(&f, &sizing, r, K, BATCH)?,
                qd_sc_cubic_product_scratch(&f, &sizing, r, BATCH)?,
            ),
            Contraction::Pc => (
                qd_pc_hessian_product_scratch(&f, &sizing, r, K, (BATCH, s.lwork))?,
                qd_pc_cubic_product_scratch(&f, &sizing, r, (BATCH, s.lwork))?,
            ),
        };
        let sc_walk = sc_adjoint::sc_effective_hamiltonian_adjoint_scratch(&counts, BATCH)?;
        let pc_walk =
            pc_adjoint::pc_effective_hamiltonian_adjoint_scratch(&counts, r, BATCH, s.lwork)?;
        let walk = qd_adjoint::adjoint_scratch(
            &f,
            dim,
            (sc_walk.0.max(pc_walk.0), sc_walk.1.max(pc_walk.1)),
        )?;
        let phi = zc::adjoint_scratch(&f, r, &sizing);
        let own = [
            device.span(hessian.0.max(walk.0).max(phi.0)),
            device.span(cubic.0),
        ];
        // The body's, past the step's own; every line in one chunk.
        let sets = (s.alpha.clone(), s.beta.clone());
        let spans = Spans::new(
            (&mut device, &mut pinned),
            (&s.dims, n_atom),
            (&f, &sizing, &sets),
            &e.weights,
            (k * k, n_atom),
        )?;
        assert_eq!(
            spans.bytes(),
            (device.bytes(), pinned.bytes()),
            "the body's bytes are its layouts'"
        );
        // The test's own z_terms groups, for its bar.
        let groups = cas_parts::spans(
            (&mut device, &mut pinned),
            (&s.dims, n_atom),
            (m, w.n_core, a),
            &sets,
            &e.weights,
            n_atom,
        )?;
        println!(
            "the step's scratch on gpu0: {:.2} GiB, the body's end at {:.2} GiB",
            device.bytes() as f64 / f64::from(1 << 30),
            spans.bytes().0 as f64 / f64::from(1 << 30)
        );
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        crate::common::lock_eri_and_every_gpu(budget);
        let (host, chunk, work) = spans.host();
        let (first, line) = (k * (product_len(&f, ny) + ny), product_len(&f, ny));
        let host = [
            host,
            hessian.1,
            walk.1,
            phi.1,
            first,
            qm2,
            3 * q * q,
            a.pow(4),
            ny,
            n * m,
            n * n,
        ]
        .into_iter()
        .fold(0, usize::max);
        let dev = |len: usize| budget.device(0, len.max(1));
        let pools = match e.contraction {
            Contraction::Sc => [
                (qd_sc_hessian_product_pool(&counts, r))
                    .map(|len| budget.heap(len))
                    .collect(),
                Vec::new(),
            ],
            Contraction::Pc => [
                (pc_hessian_product_pool(&counts, r))
                    .map(|len| budget.heap(len))
                    .collect(),
                (qd_pc_cubic_product_pool(&counts, r))
                    .map(|len| budget.heap(len))
                    .collect(),
            ],
        };
        let (arrays_len, bars_len) = qd_adjoint::arrays_len(&f, r);
        Ok(ProbeOutput {
            sa,
            spans: Some((spans, own)),
            groups: Some(groups),
            bufs: Bufs {
                c: dev(w.c.len()),
                h_ao: dev(w.h.len()),
                h_mo: dev(m2),
                b_mo: dev(qm2),
                roots: dev(ny),
                z: dev(m2),
                stacks: [k * m2, k * qm2, k * ny, k * m2, k * m2].map(dev),
                zcs: dev(k * m2),
                first: dev(first),
                adjoint: [m2, qm2, ny].map(dev),
                w_act: dev(a * a),
                arrays: [arrays_len, bars_len].map(dev),
                metric: dev(q * q),
                m1: dev(3 * q * q),
                active: [a * a, a.pow(4), m2 * a * a, m2 * a * a].map(dev),
                matrices: (0..r).map(|_| [m2, m2, m2, s.count()].map(dev)).collect(),
                rdms: (0..r).map(|_| [a * a, a.pow(4)].map(dev)).collect(),
                fock_scratch: dev(fock::scratch_len(n, m, a)),
                rdm_scratch: dev(rdm::scratch_len(a, dim)),
                info: budget.device::<i32>(0, 1),
                work: vec![
                    0.0;
                    [hessian.2, cubic.2, phi.2, work]
                        .into_iter()
                        .fold(0, usize::max)
                ],
                host: Some(budget.pinned(0, host)),
                line_host: Some(budget.pinned(0, cubic.1.max(1))),
                line_end: Some(budget.pinned(0, line)),
                chunk_host: Some(budget.pinned(0, chunk)),
                host_info: Some(budget.pinned::<i32>(0, 1)),
                pools: pools.map(HeldPool::new),
            },
            got: Mutex::new(None),
        })
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the two sides' inputs, the body, the sides again, then the bar's groups, in order"
    )]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Extra>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let e = &s.extra;
        let manager = &view.read(EriS).manager;
        let f = s.functional();
        let w = &s.water;
        let (n, m, q) = (s.dims.n_ao, f.n_mo(), f.counts.aux);
        let (nc, a, count) = (w.n_core, w.n_act, s.count());
        let (m2, qm2, ny, r) = (m * m, q * m * m, e.roots.len(), e.weights.len());
        let k = 3 * w.molecule.natoms() as usize;
        let ProbeOutput {
            sa,
            spans,
            groups,
            bufs,
            got,
        } = out;
        let (spans, [own, line]) = spans.take().expect("laid out once");
        let (mut own, mut line) = (lease.device(0, own), lease.device(0, line));
        let mut tenants = spans.carve(lease);
        let (s_x, h_x) = reference_point::one_electron(s);
        let mut m1 = vec![0.0; 3 * q * q];
        metric_derivative_into(&s.aux, &mut m1);
        let charges = point_charges(&w.molecule);
        let bases = (&s.dims, (&s.basis, &s.aux));
        let seen = sa.run(s, manager, held, lease, |held, p| {
            let clock = Instant::now();
            let host = &mut bufs.host;
            let roots_here = download_part(held, host, &p.roots, ny)?;
            let gamma2_sa = download_part(held, host, &p.rdms.1, a.pow(4))?;
            upload(held, host, &w.c, &mut bufs.c)?;
            upload(held, host, &w.h, &mut bufs.h_ao)?;
            upload(held, host, &s.metric, &mut bufs.metric)?;
            upload(held, host, &m1, &mut bufs.m1)?;
            upload(held, host, &e.h_mo, &mut bufs.h_mo)?;
            upload(held, host, &e.b_mo, &mut bufs.b_mo)?;
            upload(held, host, &e.roots, &mut bufs.roots)?;
            upload(held, host, &e.zc, &mut bufs.z)?;
            upload(held, host, &e.zcs, &mut bufs.zcs)?;
            for (from, to) in e.stacks.iter().zip(&mut bufs.stacks) {
                upload(held, host, from, to)?;
            }
            let integrals = (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2));
            let (roots, z) = (part(&bufs.roots, 0, ny), part(&bufs.z, 0, m2));
            let [h_dot, b_dot, c_dot, kappa, kappa_nr] = &bufs.stacks;
            let stacks = (
                part(h_dot, 0, k * m2),
                part(b_dot, 0, k * qm2),
                part(c_dot, 0, k * ny),
                part(kappa, 0, k * m2),
                part(kappa_nr, 0, k * m2),
            );

            // N's adjoint: E^corr[W^P]'s by the QD walk, then Φ^SA's at
            // z^c onto it.
            let gpu = held.gpu(0);
            let (host_info, info) = (&mut bufs.host_info, &mut bufs.info);
            n_adjoint(
                gpu,
                (&f, (e.contraction, &e.weights, &e.side.w)),
                (&mut *p.spare, p.sets),
                ((integrals.0, integrals.1, roots), z),
                &mut bufs.adjoint,
                (&mut bufs.arrays, &mut bufs.w_act),
                (&mut *host, &mut *host_info, &mut bufs.work),
                (&mut own, &mut *info),
            )?;
            let [h_bar, lambda, y] = &bufs.adjoint;
            // 𝔞^C, the QD Hessian product along every t_C at W^P and z^c.
            let (raw_at, len) = (k * product_len(&f, ny), k * (product_len(&f, ny) + ny));
            let slot = e.side.rates.as_ref().map(|rates| rates.library().slot());
            let directions = (stacks.0, stacks.1, stacks.2, slot.as_deref());
            let none = (
                part(&bufs.h_mo, 0, 0),
                part(&bufs.h_mo, 0, 0),
                part(&bufs.h_mo, 0, 0),
            );
            let [hessian_pool, cubic_pool] = &bufs.pools;
            match e.contraction {
                Contraction::Sc => {
                    qd_sc_hessian_product(
                        gpu,
                        &f,
                        integrals,
                        (&mut *p.spare, p.sets),
                        (&e.weights, roots),
                        (&e.side.w, z),
                        BATCH,
                        directions,
                        none,
                        &mut part_mut(&mut bufs.first, 0, len),
                        (&mut *host, &mut bufs.work, hessian_pool),
                        &mut own,
                    )?;
                }
                Contraction::Pc => {
                    qd_pc_hessian_product(
                        gpu,
                        &f,
                        integrals,
                        (&mut *p.spare, p.sets),
                        (&e.weights, roots),
                        (&e.side.w, z),
                        (BATCH, PC_FLOOR, s.lwork),
                        directions,
                        none,
                        &mut part_mut(&mut bufs.first, 0, len),
                        (&mut *host, &mut *host_info, &mut bufs.work, hessian_pool),
                        &mut own,
                        &mut *info,
                    )?;
                }
            }
            let first = (
                part(&bufs.first, 0, k * m2),
                part(&bufs.first, k * m2, k * qm2),
                part(&bufs.first, raw_at, k * ny),
            );
            let adjoint = (part(h_bar, 0, m2), part(lambda, 0, qm2), part(y, 0, ny));

            println!("the adjoints: {:.1} s", clock.elapsed().as_secs_f64());

            // The CASSCF side's point at the plan's roots.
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
                    &part(&p.roots, 0, ny),
                    &mut part_mut(gamma, 0, a * a),
                    &mut part_mut(gamma2, 0, a.pow(4)),
                    &mut bufs.rdm_scratch,
                )?;
                let [inactive, active, generalized, gradient] = matrices;
                let mut fock_at = Matrices {
                    inactive: part_mut(inactive, 0, m2),
                    active: part_mut(active, 0, m2),
                    generalized: part_mut(generalized, 0, m2),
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
                    roots: part(&p.roots, 0, ny),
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
                roots: part(&p.roots, 0, ny),
                weights: &e.weights,
            };
            let average = inputs!(&average_point, (&p.gamma_sa, &gamma2_sa), &e.every);
            let [o, c, t] = &e.columns;
            let columns = Columns::new((o, c, t), (count, ny), k);

            let (mut phi, mut density, mut weight, mut w_pq) = (
                vec![0.0; k * k],
                vec![0.0; n * n],
                vec![0.0; n * n],
                vec![0.0; q * q],
            );
            let zeros = || -> [Vec<f64>; 12] { std::array::from_fn(|_| vec![0.0; k.pow(3)]) };
            let (mut parts, mut apart) = (zeros(), zeros());
            let (mut raw, mut total) = (vec![0.0; k.pow(3)], vec![0.0; k.pow(3)]);
            let sets = p.sets;
            let plen = product_len(&f, ny);
            // The product's lines in the body's order, each with its p̈, for
            // the calls after it.
            let mut lines: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
            let (line_host, line_end, host_info, info) = (
                &mut bufs.line_host,
                &mut bufs.line_end,
                &mut bufs.host_info,
                &mut bufs.info,
            );
            #[allow(clippy::type_complexity, reason = "the line, as functional hands it")]
            let mut cubic = |gpu: &GpuResources,
                             (spare, work): (&mut Sigma<'_>, &mut [f64]),
                             l: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
                             g: &mut PartMut<'_, f64>,
                             p_ddot: &mut [f64]|
             -> Status {
                let got = match e.contraction {
                    Contraction::Sc => {
                        qd_sc_cubic_product(
                            gpu,
                            &f,
                            integrals,
                            (spare, sets),
                            (&e.weights, roots),
                            (&e.side.w, z),
                            BATCH,
                            l,
                            g,
                            (&mut *line_host, work),
                            &mut line,
                        )?
                        .p_ddot
                    }
                    Contraction::Pc => {
                        qd_pc_cubic_product(
                            gpu,
                            &f,
                            integrals,
                            (spare, sets),
                            (&e.weights, roots),
                            (&e.side.w, z),
                            (BATCH, PC_FLOOR),
                            l,
                            g,
                            (&mut *line_host, &mut *host_info, work, cubic_pool),
                            &mut line,
                            &mut *info,
                        )?
                        .p_ddot
                    }
                };
                // None is asked for with no slot.
                let asked = p_ddot.len();
                p_ddot.copy_from_slice(&got[..asked]);
                assert_eq!(g.len(), plen, "a line's product");
                let end = line_end.take().expect("the line's end is home");
                let (g, end) = download_at(gpu.stream(), &*g, (0, plen), end)?;
                *line_end = Some(end);
                lines.push((g, p_ddot.to_vec()));
                Ok(())
            };
            macro_rules! build {
                () => {
                    (
                        (part(&bufs.c, 0, w.c.len()), part(&bufs.h_ao, 0, w.h.len())),
                        fit,
                        ((&s_x[..], &h_x[..]), &charges[..]),
                    )
                };
            }
            macro_rules! pieces {
                () => {
                    Skeleton {
                        phi: &mut phi,
                        density: &mut density,
                        weight: &mut weight,
                        w: &mut w_pq,
                    }
                };
            }
            let point = (integrals.0, integrals.1, roots);
            let host_stacks = (
                &e.side.lambdas[..],
                &e.side.zetas[..],
                (&e.kappa.0[..], &e.kappa.1[..]),
                &e.side.shares[..],
                &e.side.x_n[..],
            );
            let zcs = part(&bufs.zcs, 0, k * m2);
            // A kept line handed again, `at` the next one's place.
            #[allow(
                clippy::type_complexity,
                reason = "the lines and an end, spelled out once"
            )]
            fn again(
                gpu: &GpuResources,
                (lines, at): (&[(Vec<f64>, Vec<f64>)], &mut usize),
                line_end: &mut Option<PinnedBuf<f64>>,
                g: &mut PartMut<'_, f64>,
                p_ddot: &mut [f64],
            ) -> Status {
                let (line, second) = &lines[*at];
                *at += 1;
                p_ddot.copy_from_slice(&second[..p_ddot.len()]);
                let mut end = line_end.take().expect("the line's end is home");
                end[..line.len()].copy_from_slice(line);
                *line_end = Some(turn_read!(gpu.stream().upload(g, end)?)?);
                Ok(())
            }
            if let Some(rates) = &e.side.rates {
                let moving = (host_stacks.0, host_stacks.2, host_stacks.3, host_stacks.4);
                macro_rules! dynamic {
                    ($product:expr, $rates:expr, $parts:expr, $total:expr) => {
                        qd_dynamic::body(
                            &mut tenants,
                            &f,
                            manager,
                            bases,
                            held,
                            build!(),
                            (point, (&e.weights, (&mut *p.spare, sets))),
                            (adjoint, first, stacks, zcs),
                            (&[], $product),
                            (&mut bufs.host, &mut bufs.chunk_host, &mut bufs.work),
                            (pieces!(), &mut raw),
                            &mut *p.relaxed,
                            (&average, &each, &columns),
                            (&e.side.w, &e.side.z),
                            moving,
                            $rates,
                            &[],
                            $parts.each_mut().map(|part| &mut part[..]),
                            $total,
                        )?
                    };
                }
                let clock = Instant::now();
                let sums = dynamic!(&mut cubic, &rates.library(), parts, &mut total);
                println!("the dynamic body: {:.1} s", clock.elapsed().as_secs_f64());

                // Zero rates, then the fixed-weight body.
                let clock = Instant::now();
                let still = body_probe::Rates {
                    weights: DynamicWeights::new(STILL)?,
                    ..rates.clone()
                };
                let empty = || (zeros(), vec![0.0; k.pow(3)]);
                let ((mut held_still, mut its_total), (mut fixed, mut fixed_total)) =
                    (empty(), empty());
                let line_end = &mut bufs.line_end;
                let mut at = 0;
                #[allow(clippy::type_complexity, reason = "the line, as functional hands it")]
                let kept = |gpu: &GpuResources,
                            _: (&mut Sigma<'_>, &mut [f64]),
                            _: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
                            g: &mut PartMut<'_, f64>,
                            p_ddot: &mut [f64]|
                 -> Status {
                    again(gpu, (&lines, &mut at), line_end, g, p_ddot)
                };
                let _ = dynamic!(kept, &still.library(), held_still, &mut its_total);
                let line_end = &mut bufs.line_end;
                let mut at = 0;
                let kept = |gpu: &GpuResources,
                            _: (&mut Sigma<'_>, &mut [f64]),
                            _: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
                            g: &mut PartMut<'_, f64>|
                 -> Status {
                    again(gpu, (&lines, &mut at), line_end, g, &mut [])
                };
                let _ = qd_body(
                    &mut tenants,
                    &f,
                    manager,
                    bases,
                    held,
                    build!(),
                    (point, (&e.weights, (&mut *p.spare, sets))),
                    (adjoint, first, stacks, zcs),
                    (&[], kept),
                    (&mut bufs.host, &mut bufs.chunk_host, &mut bufs.work),
                    (pieces!(), &mut raw),
                    &mut *p.relaxed,
                    (&average, &each, &columns),
                    (&e.side.w, &e.side.z, &e.zeta),
                    host_stacks,
                    &[],
                    fixed.each_mut().map(|part| &mut part[..]),
                    &mut fixed_total,
                )?;
                println!(
                    "zero rates and the fixed: {:.1} s",
                    clock.elapsed().as_secs_f64()
                );
                return Ok(Got {
                    roots: roots_here,
                    parts,
                    total,
                    sums,
                    apart,
                    summands: Vec::new(),
                    still: vec![(held_still, its_total), (fixed, fixed_total)],
                });
            }
            let clock = Instant::now();
            let sums = qd_body(
                &mut tenants,
                &f,
                manager,
                bases,
                held,
                build!(),
                (point, (&e.weights, (&mut *p.spare, sets))),
                (adjoint, first, stacks, zcs),
                (
                    &[],
                    |gpu: &GpuResources,
                     ends: (&mut Sigma<'_>, &mut [f64]),
                     (h, b, c): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
                     g: &mut PartMut<'_, f64>| {
                        cubic(gpu, ends, (h, b, c, None), g, &mut [])
                    },
                ),
                (&mut bufs.host, &mut bufs.chunk_host, &mut bufs.work),
                (pieces!(), &mut raw),
                &mut *p.relaxed,
                (&average, &each, &columns),
                (&e.side.w, &e.side.z, &e.zeta),
                host_stacks,
                &[],
                parts.each_mut().map(|part| &mut part[..]),
                &mut total,
            )?;
            println!("the body: {:.1} s", clock.elapsed().as_secs_f64());

            // The sides' own calls, on the tenants the body left.
            let clock = Instant::now();
            let mut at = 0;
            let line_end = &mut bufs.line_end;
            #[allow(clippy::type_complexity, reason = "the line, as functional hands it")]
            let kept =
                |gpu: &GpuResources,
                 _: (&mut Sigma<'_>, &mut [f64]),
                 _: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
                 g: &mut PartMut<'_, f64>,
                 p_ddot: &mut [f64]|
                 -> Status { again(gpu, (&lines, &mut at), line_end, g, p_ddot) };
            let [
                e2,
                e1,
                e0,
                z_terms,
                koo,
                mz,
                zeta,
                third,
                second,
                turn,
                product,
                mzc,
            ] = &mut apart;
            functional::functional(
                &mut tenants.functional,
                &f,
                manager,
                bases,
                held,
                build!(),
                (point, (&e.weights, (&mut *p.spare, sets))),
                adjoint,
                first,
                (stacks.0, stacks.1, stacks.2, stacks.3, stacks.4, None),
                zcs,
                (&[], kept),
                (&mut bufs.host, &mut bufs.chunk_host, &mut bufs.work),
                pieces!(),
                &mut raw,
                (second, turn, product, mzc),
            )?;
            casscf::casscf(
                manager,
                &s.dims,
                held,
                (&mut tenants.casscf, &mut *p.relaxed, sets),
                (&average, &each, &columns),
                (&e.side.w, &e.side.z),
                host_stacks,
                [e2, e1, e0, z_terms, koo, mz, zeta],
            )?;
            casscf::zeta_third(
                manager,
                &s.dims,
                held,
                (&mut tenants.casscf, sets),
                &average,
                &e.zeta,
                third,
            )?;
            println!("the sides: {:.1} s", clock.elapsed().as_secs_f64());

            // z_terms' summands for its bar: its groups apart, as
            // `cas_parts::groups` calls them, z at every pair's rotation,
            // and k = 2's stencil's. Under PC the bar takes none of it.
            let mut summands = vec![0.0; k.pow(3)];
            if e.contraction == Contraction::Sc {
                let head = count + ny;
                let mut theta = e.side.z[head..].iter();
                let padded: Vec<f64> = (e.side.z[..head].iter().copied())
                    .chain(rotating_pairs(&e.weights).map(|rotates| match rotates {
                        true => *theta.next().expect("a Θ a rotating pair"),
                        false => 0.0,
                    }))
                    .collect();
                let zero = vec![0.0; e.every.len()];
                let (k2, k10) = groups.take().expect("laid out once");
                let (mut k2, mut k10) = (k2.carve(lease), k10.carve(lease));
                let mean = K2Average {
                    point: &average_point,
                    rdms: average.rdms,
                    z: &padded,
                    zx: &zero,
                };
                let operators = K10Inputs {
                    basis: average.basis,
                    h_c: (average_point.h, average_point.c),
                    roots: average_point.roots,
                    first: average.first,
                    m1: fit.1,
                    lambda: &e.every,
                    z: Some((&padded, &zero)),
                };
                let mut groups: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; k.pow(3)]);
                let [two, one, none] = &mut groups;
                k2_z(
                    manager,
                    &s.dims,
                    held,
                    (&mut k2, &mut *p.spare, sets),
                    &average,
                    &mean,
                    0..k,
                    two,
                )?;
                k1_z(manager, &s.dims, held, (&mut k10, sets), &operators, one)?;
                k0_z(manager, &s.dims, held, (&mut k10, sets), &operators, none)?;
                k2_z_magnitude(
                    manager,
                    &s.dims,
                    held,
                    (&mut k2, &mut *p.spare, sets),
                    &average,
                    &mean,
                    0..k,
                    &mut summands,
                )?;
                for group in &groups {
                    summands
                        .iter_mut()
                        .zip(group)
                        .for_each(|(t, g)| *t += g.abs());
                }
            }
            Ok(Got {
                roots: roots_here,
                parts,
                total,
                sums,
                apart,
                summands,
                still: Vec::new(),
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

/// The plan's extra at `p`'s contraction `k` (the module's "The inputs"),
/// its fixtures' prefix `at`.
fn extra(p: &Point, at: &str, k: usize) -> Extra {
    let (w, qd, r) = (&p.water, &p.qd[k], &p.responses);
    let m = w.n_mo;
    let pairs = Pairs::new(m, w.n_core, w.n_act).expect("the pairs");
    let (n, count, lr) = (p.coordinates(), pairs.count(), p.roots.len());
    let (_, zcx) = read_in(
        &format!("{at}_zc"),
        &format!("{at}_zcx_{}.npy", tag(qd.contraction)),
    );
    let x = share::columns(p);
    let every = Columns::new((&x.orbital, &x.ci, &x.theta), (count, lr), n);
    let mut packed = vec![0.0; n * every.size()];
    for (i, column) in packed.chunks_mut(every.size()).enumerate() {
        every.pack(i, column);
    }
    let zeta = match rotating_pairs(&p.weights).all(|rotates| rotates) {
        true => vec![0.0; every.pairs],
        false => qd.zeta.clone(),
    };
    let [sc, pc] = body_probe::sides(p, at);
    Extra {
        contraction: qd.contraction,
        weights: p.weights.clone(),
        h_mo: p.h_mo.clone(),
        b_mo: p.b_mo.clone(),
        roots: p.roots.clone(),
        zc: qd.zc.clone(),
        stacks: stacks(p),
        zcs: zcx[..n * m * m].to_vec(),
        c: w.c.clone(),
        columns: [r.z_o.clone(), r.z_c.clone(), r.theta.clone()],
        every: packed,
        kappa: split(&p.tangents.kappa, &pairs, m),
        side: [sc, pc][k].clone(),
        zeta,
    }
}

fn tag(c: Contraction) -> &'static str {
    match c {
        Contraction::Sc => "sc",
        Contraction::Pc => "pc",
    }
}

/// The k = 3 plan's extra: C, and the state's (h̄, Λ, X).
struct Adjoint {
    c: Vec<f64>,
    h_bar: Vec<f64>,
    lambda: Vec<f64>,
    x: Vec<f64>,
}

/// gpu0's C, h_AO, metric and M¹, the pinned staging, the layout, and Φ.
struct SkeletonOutput {
    inputs: [DeviceBuf<f64>; 4],
    host: Option<PinnedBuf<f64>>,
    spans: Option<adjoint_xyz::Spans>,
    phi: Vec<f64>,
}

/// `adjoint_xyz` at the state's extra MO adjoint.
#[derive(Clone, Copy)]
struct Skeleton3;

impl Step<Run<SkeletonOutput, Adjoint>> for Skeleton3 {
    const NAME: &'static str = "qd_skeleton";
    type Output = SkeletonOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<SkeletonOutput, Adjoint>) -> &Slot<SkeletonOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Adjoint>) -> Placement {
        Placement::AllGpus
    }

    fn demands(
        s: &Shared<Adjoint>,
        gpus: usize,
        on: &mut Demands<'_, Run<SkeletonOutput, Adjoint>, Self>,
    ) {
        let (device, pinned) =
            adjoint_xyz::Spans::least(&s.dims, &s.aux, s.water.n_mo, gpus.max(1));
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Adjoint>, budget: &Budget<'_>) -> Result<SkeletonOutput> {
        let w = &s.water;
        let q = s.dims.n_aux;
        let n_atom = w.molecule.natoms() as usize;
        let spans = adjoint_xyz::Spans::new(&s.dims, n_atom, w.n_mo);
        let (device, pinned) = spans.gpu0();
        budget.scratch(0, Kind::Device, device);
        budget.scratch(0, Kind::Pinned, pinned);
        for gpu in 1..budget.gpus() {
            let (device, pinned) = spans.others();
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        crate::common::lock_eri_and_every_gpu(budget);
        let sizes = [w.c.len(), w.h.len(), q * q, 3 * q * q];
        Ok(SkeletonOutput {
            inputs: sizes.map(|len| budget.device(0, len)),
            host: Some(budget.pinned(0, sizes.into_iter().fold(0, usize::max))),
            spans: Some(spans),
            phi: Vec::new(),
        })
    }

    fn compute(
        out: &mut SkeletonOutput,
        view: &View<'_, Run<SkeletonOutput, Adjoint>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (e, w, q) = (&s.extra, &s.water, s.dims.n_aux);
        let mut m1 = vec![0.0; 3 * q * q];
        metric_derivative_into(&s.aux, &mut m1);
        for (from, to) in [&e.c, &w.h, &s.metric, &m1]
            .into_iter()
            .zip(&mut out.inputs)
        {
            upload(held, &mut out.host, from, to)?;
        }
        let [c, h, metric, m1] = &out.inputs;
        let (s_x, h_x) = reference_point::one_electron(s);
        let spans = out.spans.take().expect("laid out once");
        let mut work = vec![0.0; spans.host()];
        out.phi = vec![0.0; (3 * w.molecule.natoms() as usize).pow(3)];
        spans.carve(lease).build(
            &view.read(EriS).manager,
            (&s.dims, (&s.basis, &s.aux), &w.molecule),
            held,
            part(c, 0, e.c.len()),
            part(h, 0, w.h.len()),
            (part(metric, 0, q * q), part(m1, 0, 3 * q * q)),
            (&s_x, &h_x),
            &MoAdjoint {
                h_bar: &e.h_bar,
                lambda: ([None, None], &e.lambda),
                x: &e.x,
            },
            (&mut out.phi, &mut work),
        )
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<SkeletonOutput, Adjoint>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Self::Output,
        _: &View<'_, Run<SkeletonOutput, Adjoint>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// `adjoint_xyz` at `p` and the state `qd`'s N adjoint, `(3 n_atom)³`, a
/// plan of its own.
///
/// # Panics
/// If the plan fails.
pub(crate) fn k3_at(p: &Point, qd: &Qd) -> Vec<f64> {
    let water = p.water_at(&vec![0.0; p.coordinates()], p.water.c.clone());
    let adjoint = Adjoint {
        c: p.water.c.clone(),
        h_bar: qd.h_bar.clone(),
        lambda: qd.lambda.clone(),
        x: qd.x.clone(),
    };
    let plan = water::run_on(water, p.case.bases, Skeleton3, adjoint);
    plan.output(Skeleton3).phi.clone()
}

/// k = 3 at N's adjoint (the module's doc), both points, SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_librarys_k3_at_ns_adjoint_is_the_committed_rows_at_both_qd_points() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let mut past = Vec::new();
    for (at, p) in [
        ("qd_unequal", Point::unequal()),
        ("qd_equal", Point::equal()),
    ] {
        for qd in &p.qd {
            let start = Instant::now();
            let t = tag(qd.contraction);
            let phi = &k3_at(&p, qd);
            println!("{at} {t}: the plan, {:.1} s", start.elapsed().as_secs_f64());
            let [a, b, c] = directions(&p);
            let v = Reference::read_case(&format!("{at}_"), qd.contraction).direction;
            let dirs = [a, b, c, v];
            let set = format!("{at}_skeleton");
            let (shape, rows) = read_in(&set, &format!("{set}_adjoint_{t}.npy"));
            assert_eq!(shape, [5, TRIPLES.len()], "{set}_adjoint_{t}'s rows");
            for (row, triple) in TRIPLES.iter().enumerate() {
                let mine = contract(phi, triple.map(|i| &dirs[i][..]));
                let (want, bar) = (rows[row], rows[TRIPLES.len() + row]);
                let off = mine - want;
                println!(
                    "{at} {t} {triple:?}: the library's k = 3 {mine:+.10e} against the row's \
                     {want:+.10e}, off {off:+.6e}, {:.3} of its bar {bar:.3e}",
                    off.abs() / bar
                );
                if off.abs() > bar {
                    past.push(format!("{at} {t} {triple:?}: off {off:e}, past {bar:e}"));
                }
            }
        }
    }
    assert!(past.is_empty(), "past their bars: {past:#?}");
}

/// Check (a) and the identity (the module's doc) at `p` under the
/// contraction `k`, its fixtures' prefix `at`.
fn check(p: &Point, at: &str, k: usize) {
    let start = Instant::now();
    let n = p.coordinates();
    let c = p.qd[k].contraction;
    let t = tag(c);
    let water = p.water_at(&vec![0.0; n], p.water.c.clone());
    let plan = water::run_on(water, p.case.bases, Probe, extra(p, at, k));
    let got = plan.output(Probe).got.lock().expect("unpoisoned").take();
    let got = got.expect("the probe ran");
    println!("{at} {t}: the plan, {:.1} s", start.elapsed().as_secs_f64());
    let dim = p.roots.len() / p.weights.len();
    for (r, (mine, theirs)) in got.roots.chunks(dim).zip(p.roots.chunks(dim)).enumerate() {
        let overlap: f64 = mine.iter().zip(theirs).map(|(u, v)| u * v).sum();
        assert!(
            (overlap - 1.0).abs() < 1e-8,
            "root {r}: the plan's is not the point's, overlap {overlap}"
        );
    }
    let reference = Reference::read_case(&format!("{at}_"), c);
    let kept = match c {
        Contraction::Sc => 0.0,
        Contraction::Pc => f64::EPSILON / reference.least_kept.expect("PC's kept span"),
    };
    let largest = |t: &[f64]| t.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
    let mut past = Vec::new();

    // The reordering identity, elementwise.
    let mut apart = vec![0.0; n.pow(3)];
    let (sum_asymmetry, sum_rule) =
        accumulate(&got.apart.each_ref().map(|part| &part[..]), &mut apart, n);
    let (n_ao, n_aux) = (p.water.c.len() / p.water.n_mo, p.b_mo.len() / p.h_mo.len());
    let reduction = (n_ao * n_ao * n_aux) as f64;
    let mut constant = 0.0;
    for (i, name) in NAMES.iter().enumerate() {
        let (part, own) = (&got.parts[i], &got.apart[i]);
        let size = largest(part);
        let bar = if i == Z_TERMS { kept } else { SAME + kept } * size;
        constant += bar;
        let off = (part.iter().zip(own)).fold(0.0_f64, |l, (u, v)| l.max((u - v).abs()));
        println!("{at} {t}: {name} {size:.6e} at its largest, the side's own off by {off:.3e}");
    }
    let bar = |e: usize| reduction * f64::EPSILON * got.summands[e] + constant;
    let worst = (0..n.pow(3))
        .map(|e| ((got.total[e] - apart[e]).abs() / bar(e), e))
        .fold((0.0_f64, 0), |l, x| if x.0 > l.0 { x } else { l });
    let (asymmetry, body_asymmetry, body_rule) = got.sums;
    println!(
        "{at} {t}: |qd_body − its sides' sum| at worst {:.3e}, {:.3} of its bar {:.3e}, the \
         total's largest {:.3e}; the product's raw asymmetry {asymmetry:.3e}, the sum's \
         {body_asymmetry:.3e} (the sides' {sum_asymmetry:.3e}), its sum over the atoms without \
         k = 3 {body_rule:.3e} ({sum_rule:.3e})",
        (got.total[worst.1] - apart[worst.1]).abs(),
        worst.0,
        bar(worst.1),
        largest(&got.total)
    );
    if worst.0 > 1.0 {
        past.push(format!(
            "the identity's element {} is {:.3} of its bar",
            worst.1, worst.0
        ));
    }

    // Check (a), along the total's rows.
    let (dirs, v) = (directions(p), reference.direction);
    let set = format!("{at}_total");
    let (shape, rows) = read_in(&set, &format!("{set}_{t}.npy"));
    assert_eq!(shape, [PAIRS.len(), COLUMNS], "{set}_{t}'s rows");
    let extra = Manifest::read(&set).doc["record"][t]["extra"]
        .as_f64()
        .expect("the rows' S and kept terms");
    let k3 = ["adjoint", "relaxed"].map(|name| {
        let set = format!("{at}_skeleton");
        let (shape, rows) = read_in(&set, &format!("{set}_{name}_{t}.npy"));
        assert_eq!(shape, [5, SKELETON.1], "{set}_{name}_{t}'s rows");
        rows
    });
    let one = |x: &[f64]| x.iter().map(|v| v.abs()).sum::<f64>();
    for (row, (&(i, j), line)) in PAIRS.iter().zip(rows.chunks(COLUMNS)).enumerate() {
        let d = [&dirs[i][..], &dirs[j][..], &v[..]];
        let [adjoint, relaxed] = [0, 1].map(|s| {
            let at = SKELETON.0 + row;
            (k3[s][at], k3[s][SKELETON.1 + at])
        });
        let mine = contract(&got.total, d) + adjoint.0 + relaxed.0;
        let want = line[REFERENCE.0] - line[EIGENVALUE.0];
        let through = one(d[0]) * one(d[1]) * one(d[2]);
        let bar = 2.0 * (line[REFERENCE.1] + line[EIGENVALUE.1])
            + adjoint.1
            + relaxed.1
            + extra
            + kept * largest(&got.total) * through;
        let miss = mine - want;
        // Each part along the row, symmetrized as the total is.
        let table: Vec<String> = (NAMES.iter().zip(&got.parts))
            .map(|(name, part)| format!("{name} {:+.6e}", body_probe::along(part, d)))
            .collect();
        println!(
            "{at} {t} row {row}: {}, k3 adjoint {:+.6e} ± {:.1e}, relaxed {:+.6e} ± {:.1e}",
            table.join(", "),
            adjoint.0,
            adjoint.1,
            relaxed.0,
            relaxed.1
        );
        println!(
            "{at} {t} row {row}: term (i) {mine:+.10e} against the energies' {want:+.10e}, off \
             {miss:+.3e}, {:.3} of the bar {bar:.3e} (R(v) {:.1e}, the pair bound {:.1e}, S and \
             kept {extra:.1e}); the harness's own term (i) off by {:+.3e}, its multipliers' bar \
             {:.1e}",
            miss.abs() / bar,
            line[REFERENCE.1],
            line[EIGENVALUE.1],
            line[HARNESS.0] + line[HARNESS.1] - want,
            line[MULTIPLIER_ERROR]
        );
        if miss.abs() > bar {
            past.push(format!("row {row}: off {miss:e}, past {bar:e}"));
        }
    }
    println!("{at} {t}: done in {:.1} s", start.elapsed().as_secs_f64());
    assert!(past.is_empty(), "{at} {t}, past their bars: {past:#?}");
}

/// The module's checks at the unequal-weight point, SC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_body_is_the_energies_term_i_and_its_sides_sum_at_unequal_weights_sc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(&Point::unequal(), "qd_unequal", 0);
}

/// The module's checks at the unequal-weight point, PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_body_is_the_energies_term_i_and_its_sides_sum_at_unequal_weights_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(&Point::unequal(), "qd_unequal", 1);
}

/// The module's checks at the equal-weight point, SC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_body_is_the_energies_term_i_and_its_sides_sum_at_equal_weights_sc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(&Point::equal(), "qd_equal", 0);
}

/// The module's checks at the equal-weight point, PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_body_is_the_energies_term_i_and_its_sides_sum_at_equal_weights_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(&Point::equal(), "qd_equal", 1);
}

/// The dynamic body's check (a), its W‴ control and zero rates (the
/// module's "At dynamic weights"), SC.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(
    clippy::too_many_lines,
    reason = "the inputs, zero rates, then each row's sum"
)]
fn the_dynamic_body_is_the_energies_term_i_and_at_zero_rates_the_fixed_body_sc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = Instant::now();
    let p = Point::dynamic();
    let (k, at) = (0, "qd_dynamic");
    let (qd, n) = (&p.qd[k], p.coordinates());
    let (side, k3_mix) = dynamic_side(&p, k);
    let k3_n = k3_at(&p, qd);
    let mut extra = extra(&p, at, k);
    extra.side = side;
    let water = p.water_at(&vec![0.0; n], p.water.c.clone());
    let plan = water::run_on(water, p.case.bases, Probe, extra);
    let got = plan.output(Probe).got.lock().expect("unpoisoned").take();
    let got = got.expect("the probe ran");
    println!("the plans: {:.1} s", start.elapsed().as_secs_f64());
    let dim = p.roots.len() / p.weights.len();
    for (r, (mine, theirs)) in got.roots.chunks(dim).zip(p.roots.chunks(dim)).enumerate() {
        let overlap: f64 = mine.iter().zip(theirs).map(|(u, v)| u * v).sum();
        assert!(
            (overlap - 1.0).abs() < 1e-8,
            "root {r}: the plan's is not the point's, overlap {overlap}"
        );
    }
    let mut past = Vec::new();

    // Zero rates against the fixed-weight body.
    let [(still, its_total), (fixed, fixed_total)] = &got.still[..] else {
        panic!("the plan ran both");
    };
    let mut bar = 0.0;
    for (i, (mine, theirs)) in still.iter().zip(fixed).enumerate() {
        let size = max_abs(theirs);
        bar += SAME * size;
        println!(
            "zero rates: {} / {} {size:.6e} at its largest, off by {:.3e}",
            DYNAMIC_NAMES[i],
            NAMES[i],
            max_abs_diff(mine, theirs)
        );
    }
    let off = max_abs_diff(its_total, fixed_total);
    println!(
        "zero rates: the totals off by {off:.3e}, {:.4} of the bar {bar:.3e}, the largest {:.3e}",
        off / bar,
        max_abs(fixed_total)
    );
    if off > bar {
        past.push(format!("zero rates: off {off:e}, past {bar:e}"));
    }

    // Check (a), along the total's rows.
    let [a, b, c] = directions(&p);
    let v = Reference::read_case(&format!("{at}_"), qd.contraction).direction;
    let dirs = [a, b, c, unit(n)];
    let set = format!("{at}_total");
    let (shape, rows) = read_in(&set, &format!("{set}_sc.npy"));
    assert_eq!(shape, [ROWS.len(), COLUMNS], "{set}_sc's rows");
    let rows_extra = Manifest::read(&set).doc["record"]["sc"]["extra"]
        .as_f64()
        .expect("the rows' S");
    let (asymmetry, body_asymmetry, body_rule) = got.sums;
    println!(
        "the product's raw asymmetry {asymmetry:.3e}, the sum's {body_asymmetry:.3e}, its sum \
         over the atoms without k = 3 {body_rule:.3e}"
    );
    for (row, (&(i, j), line)) in ROWS.iter().zip(rows.chunks(COLUMNS)).enumerate() {
        let d = [&dirs[i][..], &dirs[j][..], &v[..]];
        let (n_side, mix) = (contract(&k3_n, d), contract(&k3_mix, d));
        let mine = contract(&got.total, d) + n_side + mix;
        let want = line[REFERENCE.0] - line[EIGENVALUE.0];
        let bar = energies_bar(line, rows_extra);
        let miss = mine - want;
        let third = total::weight_third(
            p.dynamic.expect("dynamic weights"),
            (&p.energies, &p.mu[k], &p.responses.total),
            d,
        );
        let table: Vec<String> = (DYNAMIC_NAMES.iter().zip(&got.parts))
            .map(|(name, part)| format!("{name} {:+.6e}", body_probe::along(part, d)))
            .collect();
        println!(
            "row {row}: {}, k3 of N {n_side:+.6e}, at the mix {mix:+.6e}",
            table.join(", ")
        );
        let without = (miss - third).abs() / bar;
        println!(
            "row {row}: term (i) {mine:+.10e} against the energies' {want:+.10e}, off \
             {miss:+.3e}, {:.4} of the bar {bar:.3e} (R(v) {:.1e}, the pair bound {:.1e}, S \
             {rows_extra:.1e}); without the W‴ term {third:+.3e}, {without:.1} bars; the \
             harness's own term (i) off by {:+.3e}",
            miss.abs() / bar,
            line[REFERENCE.1],
            line[EIGENVALUE.1],
            line[HARNESS.0] + line[HARNESS.1] - want
        );
        if miss.abs() > bar {
            past.push(format!("row {row}: off {miss:e}, past {bar:e}"));
        }
        if row == PAIRS.len() && without <= CONTROL {
            past.push(format!(
                "row {row}: without the W‴ term {without:.1} bars off"
            ));
        }
    }
    println!("done in {:.1} s", start.elapsed().as_secs_f64());
    assert!(past.is_empty(), "past their bars: {past:#?}");
}
