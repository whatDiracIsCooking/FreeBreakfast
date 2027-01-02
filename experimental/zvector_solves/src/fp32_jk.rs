//! The coupled orbital–CI PCG with fp32 J/K in its early sweeps, finished
//! in fp64 (#6024), beside `coupled_carried`'s fp64 solve from the same
//! carried (x, δ), and a bound on an fp32 sigma.
//!
//! **The fp32 product is built here.** `RelaxedHessian::apply_coupled`
//! takes its orbital rows from `Hessian::apply`, whose two J/K passes ask
//! `EriManager::build_jk` for fp64 alone, and `Hessian` has no other entry:
//! no workspace crate lets a caller reach `build_jk`'s fp32 pass inside the
//! coupled product. So the product of an fp32 sweep is put together from
//! public pieces, linear in (x_o, x_c):
//!
//! - `apply_coupled` at x_o = 0: `H_oc x_c` and `(H₀ − E_r) x_c`, with no
//!   J/K call (a block whose x_o is zero takes none);
//! - `H x_o` by [`Orbital`], a copy of `fb_mcscf::hessian`'s product
//!   (`Point::before`, `core_passes`, `Point::after`) over the same Fock
//!   matrices, RDMs and `Cᵀ h C` and `H_act` built here as `Hessian::new`
//!   builds them, its two J/K passes asked in fp32 (the `[eri] fp32_copy`
//!   manager, [`EriFp32S`]);
//! - `H′(x_o) c_r` by [`Derivative`], a copy of `relaxed_hessian`'s step 1
//!   (`Integrals::derivative`) and its sigma over a third `Sigma`, in the
//!   response's layout.
//!
//! Every other term is fp64, the sigmas among them: variant 1 is fp32 J/K
//! and fp64 sigmas. The fp64 products (the restart's and every later one)
//! are `apply_coupled`'s own. [`check_port`] holds the copy to the crate's
//! product in fp64 at every point.
//!
//! **The solve** is `fb_recipes::pcg`'s `Solver::solve` with `fp32` set:
//! fp32 products while `‖r‖ > max(ρ ‖b‖, tolerance)` (ρ = 1e-7), then one
//! fp64 restart from the true residual and fp64 to the stop. Its info line
//! (the residual where the fp32 phase ended and the restart's true one) is
//! caught by this module's logger ([`install_logger`]).
//!
//! **The rows** at x_k (`path`'s points, `coupled_carried`'s columns at
//! 1e-6): at k = 0 the block solve cold (its probe sets ρ), the coupled PCG
//! cold in fp64 and in fp32 J/K; at k ≥ 1 `coupled_carried` (fp64) and
//! the same solve in fp32 J/K, both from λ₀ = transport(λ_{k−1}) of the
//! fp64 row; then the reference at 1e-10.
//!
//! **The fp32 sigma's bound** ([`SigmaBound`]): at k = 0, the sigma's
//! gemm over its chunks of D in fp64 and in fp32 at the space's shapes,
//! and an fp64 sigma, timed; and the bytes its two gathers move in each
//! precision, counted from the lists.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use fb_basis::BasisSet;
use fb_basis::molecule::nuclear_repulsion_energy;
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans, pack, unpack};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, PinnedBuf,
};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, Part, PartMut, part, part_mut, split_at_mut, sync_meter,
    wwr_blas_operation,
};
use fb_core_gpu::flow::{
    Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_integrals::df_eri::{ActiveSpaceInto, Bases, Density, EriDims, EriManager, JkSum, PassSize};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::Hessian;
use fb_mcscf::nac;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::{RelaxedHessian, Response, ResponseCounts};
use fb_mcscf::zvector::{BlockSpans, BlockTenants, Lambda, response_tolerance_for};
use fb_recipes::pcg::{Pcg, Solver};

use crate::coupled;
use crate::coupled_carried::{
    DENOMINATOR_FLOOR, DIAGONAL_FLOOR, STEP_TOLERANCE, System, correction, off_roots, product,
    system,
};
use crate::path::{Along, transport};
use crate::{
    Column, Eri, PROBE_LINES, PointOutput, PointS, RING, Residual, Run, Shared, Solved, TOLERANCE,
    Tables, checked, download, lock_eri_and_every_gpu, norm, unreduced, upload,
};

/// BLAS's untransposed and transposed operands.
const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
/// The fp32 solve's step name, which `fb_recipes::pcg`'s restart line
/// opens with.
const STEP: &str = "the coupled PCG, fp32 J/K";
/// `coupled`'s cap on the PCG's sweeps.
const MAX_SWEEPS: usize = 1000;
/// The port check's seed.
const SEED: u64 = 6024;
/// The port check's bar: the copy runs the crate's gemms and J/K calls in
/// fp64, summed in another order only where `H_oc x_c`, `H x_o` and
/// `H′ c` are added apart, so it stays within a few ε of the product's
/// norm; 1e-12 leaves room for the J/K's own reductions.
pub const PORT_BAR: f64 = 1e-12;
/// The sigma bound's timing repetitions (a microbenchmark's mean, not an
/// acceptance).
const REPS: usize = 20;
/// `fb_ci::sigma`'s chunk of D, in bytes.
const CHUNK_BYTES: usize = 64 << 20;
/// The product timing's calls (a microbenchmark's mean).
const PRODUCT_REPS: usize = 5;

// The logger: the harness's probe lines, and `fb_recipes::pcg`'s fp32
// restart line of this module's solve.

static RESTART_LINES: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Warnings and up to stderr, `fb_mcscf::zvector`'s probe lines into the
/// harness's `PROBE_LINES`, and this module's restart lines.
struct Capture;

impl log::Log for Capture {
    fn enabled(&self, m: &log::Metadata<'_>) -> bool {
        m.level() <= log::Level::Warn
            || m.target() == "fb_mcscf::zvector"
            || (m.target() == "fb_recipes::pcg" && m.level() == log::Level::Info)
    }
    fn log(&self, record: &log::Record<'_>) {
        if record.target() == "fb_mcscf::zvector" {
            let line = record.args().to_string();
            if line.starts_with("H̃'s probe column") {
                PROBE_LINES.lock().unwrap().push(line);
            }
        } else if record.target() == "fb_recipes::pcg" && record.level() == log::Level::Info {
            let line = record.args().to_string();
            if let Some(rest) = line.strip_prefix(STEP) {
                RESTART_LINES
                    .lock()
                    .unwrap()
                    .push(rest.trim_start_matches(": ").to_owned());
            }
        } else if record.level() <= log::Level::Warn {
            eprintln!("{}: {}", record.level(), record.args());
        }
    }
    fn flush(&self) {}
}

/// Install this module's logger, once, first thing, in place of the
/// harness's.
///
/// # Panics
/// If another logger is installed.
pub fn install_logger() {
    log::set_boxed_logger(Box::new(Capture)).expect("one logger");
    log::set_max_level(log::LevelFilter::Debug);
}

/// The harness's `eri` step with `[eri] fp32_copy`: B and its fp32 copy.
#[derive(Clone, Copy)]
struct EriFp32S;

impl Step<Run> for EriFp32S {
    const NAME: &'static str = "eri";
    const STREAMS: usize = 2;
    type Output = Eri;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Eri> {
        &bus.eri
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Eri> {
        let q = s.dims.n_aux;
        let demand = budget.demand();
        let manager = EriManager::new(
            &s.dims,
            1,
            RING,
            None,
            (0.0, true, false),
            (demand.device, demand.pinned),
            budget,
        );
        lock_eri_and_every_gpu(budget);
        let metric = (0..budget.gpus())
            .map(|g| checked("the metric", budget.device(g, q * q), q * q))
            .collect::<Result<_>>()?;
        let staging = budget.pinned(0, q * q);
        if staging.len() < q * q {
            return Err(Error::allocation("the metric's staging: past the cap"));
        }
        Ok(Eri {
            manager,
            metric,
            staging: Some(staging),
        })
    }

    fn compute(
        out: &mut Eri,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let mut staging = out.staging.take().expect("the staging is home");
        staging.copy_from_slice(&s.metric);
        for (g, metric) in out.metric.iter_mut().enumerate() {
            staging = held.gpu(g).stream().upload(metric, staging)?.sync()?;
        }
        out.staging = Some(staging);
        out.manager.build(
            &s.dims,
            Bases::new(&s.basis, &s.aux),
            &out.metric,
            held,
            streams,
            scratch,
        )
    }
    fn load(
        _: &mut Eri,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Eri,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

// The orbital Hessian's product, `fb_mcscf::hessian`'s, its J/K passes in
// either precision.

/// The product's scratch: κ, X₂, W, T, L₃, L′, G₃, G′ and Y.
fn orbital_scratch_len((n, m, nc, a): (usize, usize, usize, usize)) -> usize {
    let no = nc + a;
    (2 * m * m + m * no + a * m + 2 * n * no + 2 * n * n + n * m).max(n * m + a.pow(4))
}

/// `Cᵀ h C` and `H_act` into `own` (`m² (1 + a²)`), as `Hessian::new`
/// builds them, `scratch` holding `n m + a⁴`.
#[allow(clippy::too_many_arguments, reason = "the point's pieces")]
fn build_own(
    gpu: &GpuResources,
    (n, m, a): (usize, usize, usize),
    (h, c, gamma2): (&Part<'_, f64>, &Part<'_, f64>, &Part<'_, f64>),
    (ppaa, papa): (&Part<'_, f64>, &Part<'_, f64>),
    own: &mut DeviceBuf<f64>,
    scratch: &mut DeviceBuf<f64>,
) -> Status {
    let (m2, a2) = (m * m, a * a);
    let (ni, mi, ai) = (n as i32, m as i32, a as i32);
    let mut y = part_mut(scratch, 0, n * m);
    gpu.gemm(OP_N, OP_N, ni, mi, ni, 1.0, h, ni, c, ni, 0.0, &mut y, ni)?;
    let mut h_mo = part_mut(own, 0, m2);
    gpu.gemm(
        OP_T, OP_N, mi, mi, ni, 1.0, c, ni, &y, ni, 0.0, &mut h_mo, mi,
    )?;
    let mut big = part_mut(scratch, n * m, a2 * a2);
    for v in 0..a {
        for x in 0..a {
            let s = part(gamma2, a2 * (x + a * v), a2);
            let at = a * x + a2 * a * v;
            let len = a2 * a2 - at;
            gpu.geam(
                OP_N,
                OP_T,
                ai,
                ai,
                1.0,
                &s,
                ai,
                1.0,
                &s,
                ai,
                &mut part_mut(&mut big, at, len),
                a2 as i32,
            )?;
        }
    }
    let big = part(scratch, n * m, a2 * a2);
    for v in 0..a {
        let mut block = part_mut(own, m2 + m2 * a * v, m2 * a);
        for (integral, rdm, beta) in [
            (ppaa, part(gamma2, a2 * a * v, a2 * a), 0.0),
            (papa, part(&big, a2 * a * v, a2 * a), 1.0),
        ] {
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                mi,
                ai,
                ai * ai,
                1.0,
                integral,
                m2 as i32,
                m as i64,
                &rdm,
                ai * ai,
                0,
                beta,
                &mut block,
                mi,
                (m * a) as i64,
                mi,
            )?;
        }
    }
    Ok(())
}

/// The orbital Hessian at a point: `Hessian`'s fields, read in place.
struct Orbital<'p> {
    n: usize,
    m: usize,
    nc: usize,
    a: usize,
    pairs: &'p Pairs,
    c: Part<'p, f64>,
    gamma: Part<'p, f64>,
    h_mo: Part<'p, f64>,
    h_act: Part<'p, f64>,
    f_i: Part<'p, f64>,
    f_a: Part<'p, f64>,
    f: Part<'p, f64>,
}

impl Orbital<'_> {
    /// `out = H x` for one packed column, `Hessian::product`'s, its two
    /// J/K passes in fp32 when `fp32`; the fp32 passes it ran.
    #[allow(clippy::too_many_lines, reason = "the product, term by term")]
    fn product(
        &self,
        (manager, dims, basis): (&EriManager, &EriDims, &BasisSet),
        held: &mut Held<'_>,
        x: &Part<'_, f64>,
        out: &mut PartMut<'_, f64>,
        scratch: &mut DeviceBuf<f64>,
        fp32: bool,
    ) -> Result<usize> {
        let (n, m, nc, a) = (self.n, self.m, self.nc, self.a);
        let (no, nr, m2) = (nc + a, m - nc, m * m);
        let (ni, mi, ci, ai, oi, ri) = (
            n as i32, m as i32, nc as i32, a as i32, no as i32, nr as i32,
        );
        let (mut kappa, mut rest) = split_at_mut(scratch, m2);
        let (mut x2, mut rest) = split_at_mut(&mut rest, m2);
        let (mut w, mut rest) = split_at_mut(&mut rest, m * no);
        let (mut t, mut rest) = split_at_mut(&mut rest, a * m);
        let (mut l3, mut rest) = split_at_mut(&mut rest, n * no);
        let (mut lp, mut rest) = split_at_mut(&mut rest, n * no);
        let (mut g3, mut rest) = split_at_mut(&mut rest, n * n);
        let (mut gp, mut y) = split_at_mut(&mut rest, n * n);
        let (c, gamma, h_mo, h_act) = (&self.c, &self.gamma, &self.h_mo, &self.h_act);
        let (f_i, f_a, f) = (&self.f_i, &self.f_a, &self.f);

        // `Point::before`.
        {
            let gpu = held.gpu(0);
            self.pairs.unpack(gpu, x, &mut kappa)?;
            let kappa = part(&kappa, 0, m2);
            let k_core_rot = part(&kappa, m * nc, m2 - m * nc);
            let k_act = part(&kappa, nc, m2 - nc);
            gpu.gemm(
                OP_N, OP_N, mi, oi, mi, 1.0, h_mo, mi, &kappa, mi, 0.0, &mut w, mi,
            )?;
            gpu.stream().zero(&mut x2)?;
            if nc > 0 {
                gpu.geam(OP_N, OP_N, mi, ci, 2.0, &w, mi, 0.0, &w, mi, &mut x2, mi)?;
            }
            gpu.gemm(
                OP_N,
                OP_N,
                mi,
                ai,
                ai,
                1.0,
                &part(&w, m * nc, m * a),
                mi,
                gamma,
                ai,
                0.0,
                &mut part_mut(&mut x2, m * nc, m * a),
                mi,
            )?;
            for op in [OP_N, OP_T] {
                gpu.gemm(
                    op, OP_N, mi, mi, mi, -0.5, f, mi, &kappa, mi, 1.0, &mut x2, mi,
                )?;
            }
            if nc > 0 {
                for (matrix, alpha) in [(f_i, 2.0), (f_a, 2.0), (h_mo, -2.0)] {
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        ci,
                        mi,
                        ri,
                        alpha,
                        &k_core_rot,
                        mi,
                        &part(matrix, nc, m2 - nc),
                        mi,
                        1.0,
                        &mut x2,
                        mi,
                    )?;
                }
            }
            gpu.gemm(
                OP_N, OP_N, ai, mi, ai, 1.0, gamma, ai, &k_act, mi, 0.0, &mut t, ai,
            )?;
            {
                let mut rows = part_mut(&mut x2, nc, m2 - nc);
                for (matrix, alpha) in [(f_i, 1.0), (h_mo, -1.0)] {
                    gpu.gemm(
                        OP_N, OP_N, ai, mi, mi, alpha, &t, ai, matrix, mi, 1.0, &mut rows, mi,
                    )?;
                }
            }
            let (ma, mai) = (m * a, (m * a) as i32);
            gpu.gemv(
                OP_N,
                mai,
                mai,
                1.0,
                h_act,
                mai,
                &part(&kappa, m * nc, ma),
                1.0,
                &mut part_mut(&mut x2, m * nc, ma),
            )?;
            if nc > 0 {
                gpu.gemm(
                    OP_N,
                    OP_T,
                    ni,
                    ci,
                    ri,
                    1.0,
                    &part(c, n * nc, n * nr),
                    ni,
                    &k_core_rot,
                    mi,
                    0.0,
                    &mut l3,
                    ni,
                )?;
                gpu.gemm(
                    OP_N,
                    OP_T,
                    ni,
                    ai,
                    mi,
                    1.0,
                    c,
                    ni,
                    &t,
                    ai,
                    0.0,
                    &mut part_mut(&mut lp, n * nc, n * a),
                    ni,
                )?;
            }
        }

        // `core_passes` at one column: D₃ against C_core into G₃, then D₄
        // against C_act into G′, each `2 J − K`.
        let mut fp32_passes = 0;
        if nc > 0 {
            for (at, rank) in [(0, nc), (nc, a)] {
                let right = part(c, n * at, n * rank);
                let (left, into) = if at == 0 {
                    (part(&l3, 0, n * nc), &mut g3)
                } else {
                    (part(&lp, n * nc, n * a), &mut gp)
                };
                let densities = [Density::Shared(left, right, rank)];
                let mut sums = [JkSum {
                    j: &[2.0],
                    k: &[-1.0],
                    into: part_mut(into, 0, n * n),
                }];
                manager.build_jk(dims, basis, held, (&densities, fp32), &mut sums)?;
                fp32_passes += usize::from(fp32);
            }
        }

        // `Point::after`.
        let gpu = held.gpu(0);
        if nc > 0 {
            gpu.gemm(OP_N, OP_N, ni, mi, ni, 1.0, &g3, ni, c, ni, 0.0, &mut y, ni)?;
            gpu.gemm(
                OP_T,
                OP_N,
                ai,
                mi,
                ni,
                1.0,
                &part(c, n * nc, n * a),
                ni,
                &y,
                ni,
                0.0,
                &mut t,
                ai,
            )?;
            gpu.gemm(
                OP_N,
                OP_N,
                ai,
                mi,
                ai,
                1.0,
                gamma,
                ai,
                &t,
                ai,
                1.0,
                &mut part_mut(&mut x2, nc, m2 - nc),
                mi,
            )?;
            let c_rot = part(c, n * nc, n * nr);
            for (g, alpha, beta) in [(&gp, 1.0, 0.0), (&g3, 2.0, 1.0)] {
                gpu.gemm(
                    OP_N, OP_N, ni, ri, ni, alpha, g, ni, &c_rot, ni, beta, &mut y, ni,
                )?;
            }
            gpu.gemm(
                OP_T,
                OP_N,
                ci,
                ri,
                ni,
                1.0,
                c,
                ni,
                &y,
                ni,
                1.0,
                &mut part_mut(&mut x2, m * nc, m * nr),
                mi,
            )?;
        }
        gpu.geam(
            OP_N, OP_T, mi, mi, 2.0, &x2, mi, -2.0, &x2, mi, &mut kappa, mi,
        )?;
        self.pairs.pack(gpu, &kappa, out)?;
        Ok(fp32_passes)
    }
}

// H′(x_o) c, `relaxed_hessian`'s step 1.

/// H′ along κ and its sigma on the roots: the host's F^I, ppaa and papa,
/// a third sigma, and its tenants.
struct Derivative<'s> {
    orbitals: (usize, usize, usize),
    fi: Vec<f64>,
    ppaa: Vec<f64>,
    papa: Vec<f64>,
    sigma: Sigma<'s>,
    layout: CiLayout,
    /// The α set's strings, the symmetric layout's m.
    strings: usize,
    roots: usize,
    /// A vector's length in the layout, and in the full layout.
    length: usize,
    full: usize,
    bufs: Buffers,
    kappa: Vec<f64>,
    h1: Vec<f64>,
    eri1: Vec<f64>,
    xs: Vec<f64>,
}

impl Derivative<'_> {
    fn pq_uv(&self, p: usize, q: usize, u: usize, v: usize) -> f64 {
        let (m, _, a) = self.orbitals;
        self.ppaa[p + m * (q + m * (u + a * v))]
    }

    fn pu_qv(&self, p: usize, q: usize, u: usize, v: usize) -> f64 {
        let (m, _, a) = self.orbitals;
        self.papa[p + m * (q + m * (u + a * v))]
    }

    /// `Integrals::derivative`: h_eff′ into `h1` and (tu|vw)′ into `eri1`
    /// along `self.kappa`.
    fn derivative(&mut self) {
        let (m, nc, n) = self.orbitals;
        let at = |t: usize, u: usize, v: usize, w: usize| ((t * n + u) * n + v) * n + w;
        for t in 0..n {
            for u in 0..n {
                for v in 0..n {
                    for w in 0..n {
                        self.xs[at(t, u, v, w)] = (0..m)
                            .map(|p| self.kappa[p + m * (nc + t)] * self.pq_uv(p, nc + u, v, w))
                            .sum();
                    }
                }
            }
        }
        for t in 0..n {
            for u in 0..n {
                for v in 0..n {
                    for w in 0..n {
                        self.eri1[at(t, u, v, w)] = self.xs[at(t, u, v, w)]
                            + self.xs[at(u, t, v, w)]
                            + self.xs[at(v, w, t, u)]
                            + self.xs[at(w, v, t, u)];
                    }
                }
                let mut sum = 0.0;
                for p in 0..m {
                    sum += self.kappa[p + m * (nc + t)] * self.fi[p + m * (nc + u)]
                        + self.kappa[p + m * (nc + u)] * self.fi[nc + t + m * p];
                    for i in 0..nc {
                        sum += self.kappa[p + m * i]
                            * (4.0 * self.pq_uv(p, i, t, u)
                                - self.pu_qv(p, i, t, u)
                                - self.pu_qv(p, i, u, t));
                    }
                }
                self.h1[t * n + u] = sum;
            }
        }
    }

    /// `y_c += H′(x_o) c_r` a root, in the full layout, x_o on the host.
    fn apply(
        &mut self,
        held: &mut Held<'_>,
        (pairs, sets): (&Pairs, (&DeviceStringSet<'_>, &DeviceStringSet<'_>)),
        x_o: &[f64],
        y_c: &mut PartMut<'_, f64>,
    ) -> Status {
        if x_o.iter().all(|v| *v == 0.0) {
            return Ok(());
        }
        let m = self.orbitals.0;
        self.kappa.fill(0.0);
        for q in 0..m {
            for p in q + 1..m {
                if let Some(at) = pairs.position(p, q) {
                    self.kappa[p + m * q] = x_o[at];
                    self.kappa[q + m * p] = -x_o[at];
                }
            }
        }
        self.derivative();
        let gpu = held.gpu(0);
        let staging = self.bufs.staging.take().expect("the staging is home");
        let back = self
            .sigma
            .set_integrals(gpu.stream(), 0.0, &self.h1, &self.eri1, staging)?
            .sync()?;
        self.bufs.staging = Some(back);
        let (l, r, full) = (self.length, self.roots, self.full);
        let b = &mut self.bufs;
        self.sigma.apply(
            gpu,
            sets.0,
            sets.1,
            self.layout,
            &part(&b.c_layout, 0, l * r),
            &mut part_mut(&mut b.plus_minus, 0, l * r),
            &mut b.sigma_scratch,
        )?;
        let added = match self.layout {
            CiLayout::Symmetric => {
                unpack(
                    gpu,
                    self.strings,
                    r,
                    &part(&b.plus_minus, 0, l * r),
                    &mut part_mut(&mut b.unpacked, 0, full * r),
                )?;
                part(&b.unpacked, 0, full * r)
            }
            CiLayout::Full => part(&b.plus_minus, 0, full * r),
        };
        let fr = (full * r) as i32;
        gpu.gemm(
            OP_N, OP_N, fr, 1, 1, 1.0, &added, fr, &b.ones, 1, 1.0, y_c, fr,
        )
    }
}

/// This module's device buffers past `coupled_carried`'s [`System`],
/// made in `mem_budget`.
struct Buffers {
    /// `Cᵀ h C`, then `H_act`: taken out before the rest is handed over.
    own: Option<DeviceBuf<f64>>,
    orbital_scratch: DeviceBuf<f64>,
    /// A zero x_o, H x_o's column, and a one.
    zero_o: DeviceBuf<f64>,
    h_o: DeviceBuf<f64>,
    ones: DeviceBuf<f64>,
    /// The roots in the response's layout, H′ c in it, and unpacked.
    c_layout: DeviceBuf<f64>,
    plus_minus: DeviceBuf<f64>,
    unpacked: DeviceBuf<f64>,
    sigma_scratch: DeviceBuf<f64>,
    /// The sigma bound's D chunk, G and contraction in both precisions.
    d64: DeviceBuf<f64>,
    g64: DeviceBuf<f64>,
    k64: DeviceBuf<f64>,
    d32: DeviceBuf<f32>,
    g32: DeviceBuf<f32>,
    k32: DeviceBuf<f32>,
    staging: Option<PinnedBuf<f64>>,
}

/// The response's layout over the point's sets: `Response::new`'s rule.
fn layout_of(s: &Shared) -> CiLayout {
    if s.alpha.n_electrons() == s.beta.n_electrons() {
        CiLayout::Symmetric
    } else {
        CiLayout::Full
    }
}

/// `n (n + 1) / 2`, the sigma's packed pairs.
fn pairs_of(n: usize) -> usize {
    n * (n + 1) / 2
}

/// The rows of the sigma's G and D in `layout`.
fn sigma_rows(s: &Shared, layout: CiLayout) -> usize {
    let (ma, mb) = (s.alpha.count(), s.beta.count());
    match layout {
        CiLayout::Full => ma * mb,
        CiLayout::Symmetric => ma * (ma + 1) / 2,
    }
}

/// The rows of one chunk of D, `fb_ci::sigma`'s.
fn chunk_rows(n: usize, rows: usize) -> usize {
    (CHUNK_BYTES / (8 * pairs_of(n))).clamp(1, rows.max(1))
}

/// `coupled_carried::laid`'s layout, then this module's third sigma's
/// table: its spans, and the bytes the sigma's table adds (device).
fn laid(s: &Shared) -> Result<(Pcg, SigmaSpans, usize)> {
    let (m, nc, a) = s.point.space;
    let count = Pairs::new(m, nc, a)?.count();
    let dim = s.alpha.count() * s.beta.count();
    let roots = s.point.weights.len();
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let tables = Tables::new(&mut device, s)?;
    let _ = Response::new(
        &mut device,
        &mut pinned,
        &tables.sigmas.0,
        (&s.alpha, &s.beta),
        (m, nc, a),
        (roots, 1),
    )
    .deflating(&mut device, &mut pinned);
    let _ = BlockSpans::new(&mut device, &mut pinned, (count, roots, dim), 1);
    let pcg = Pcg::new(&mut device, &mut pinned, count + dim * roots, 1);
    let base = device.bytes();
    let spans = SigmaSpans::new(&mut device, &s.alpha, &s.beta)?;
    Ok((pcg, spans, device.bytes() - base))
}

fn buffers(s: &Shared, budget: &Budget<'_>) -> Result<Buffers> {
    let (_, spans, extra) = laid(s)?;
    budget.scratch(0, Kind::Device, extra);
    let (m, nc, a) = s.point.space;
    let n = s.dims.n_ao;
    let count = Pairs::new(m, nc, a)?.count();
    let roots = s.point.weights.len();
    let layout = layout_of(s);
    let (length, full) = (spans.dim(layout), spans.dim(CiLayout::Full));
    let rows = sigma_rows(s, layout);
    let p = pairs_of(a);
    let chunk = chunk_rows(a, rows);
    let dev = |what: &str, len: usize| checked(what, budget.device(0, len), len);
    let dev32 = |what: &str, len: usize| {
        let buf: DeviceBuf<f32> = budget.device(0, len);
        if buf.len() < len {
            return Err(Error::allocation(format!("{what}: past the cap")));
        }
        Ok(buf)
    };
    let staging_len = [count, spans.staging_len(), m * m, 1 << 20]
        .into_iter()
        .max()
        .unwrap_or(0);
    let staging = budget.pinned(0, staging_len);
    if staging.len() < staging_len {
        return Err(Error::allocation("fp32_jk's staging: past the cap"));
    }
    Ok(Buffers {
        own: Some(dev("Cᵀ h C and H_act", m * m * (1 + a * a))?),
        orbital_scratch: dev("H's scratch", orbital_scratch_len((n, m, nc, a)))?,
        zero_o: dev("a zero x_o", count)?,
        h_o: dev("H x_o", count)?,
        ones: dev("a one", 1)?,
        c_layout: dev("the roots in the layout", length * roots)?,
        plus_minus: dev("H′ c", length * roots)?,
        unpacked: dev("H′ c unpacked", full * roots)?,
        sigma_scratch: dev("the sigma's scratch", spans.scratch_len(layout))?,
        d64: dev("D", chunk * p)?,
        g64: dev("G", rows * (p + 1))?,
        k64: dev("the contraction", p * (p + 1))?,
        d32: dev32("D, fp32", chunk * p)?,
        g32: dev32("G, fp32", rows * (p + 1))?,
        k32: dev32("the contraction, fp32", p * (p + 1))?,
        staging: Some(staging),
    })
}

/// `len` doubles of `device` to the host through `staging`, a staging's
/// length at a time.
fn download_chunked(
    held: &mut Held<'_>,
    device: &impl DeviceSlice<f64>,
    len: usize,
    mut staging: PinnedBuf<f64>,
) -> Result<(Vec<f64>, PinnedBuf<f64>)> {
    let step = staging.len();
    let mut host = Vec::with_capacity(len);
    let mut at = 0;
    while at < len {
        let take = step.min(len - at);
        staging = held
            .gpu(0)
            .stream()
            .download(staging, &part(device, at, take))?
            .sync()?;
        host.extend_from_slice(&staging[..take]);
        at += take;
    }
    Ok((host, staging))
}

/// `x ← x − C (Cᵀ x)`, `coupled`'s.
fn project(
    gpu: &GpuResources,
    c: &DeviceBuf<f64>,
    (l, r, vectors): (usize, usize, usize),
    x: &mut PartMut<'_, f64>,
    overlap: &mut DeviceBuf<f64>,
) -> Status {
    let (li, ri, vi) = (l as i32, r as i32, vectors as i32);
    let c = part(c, 0, l * r);
    let mut o = part_mut(overlap, 0, r * vectors);
    gpu.gemm(
        OP_T, OP_N, ri, vi, li, 1.0, &c, li, &*x, li, 0.0, &mut o, ri,
    )?;
    gpu.gemm(OP_N, OP_N, li, vi, ri, -1.0, &c, li, &o, ri, 1.0, x, li)
}

/// What the fp32 product reads: H, H′ and the manager.
struct Fp32<'p, 's> {
    orbital: Orbital<'p>,
    derivative: Derivative<'s>,
    manager: (&'p EriManager, &'p EriDims, &'p BasisSet),
    pairs: &'p Pairs,
    /// J/K passes it asked in fp32.
    fp32_passes: usize,
}

impl Fp32<'_, '_> {
    /// The coupled product at (x_o, x_c) into (y_o, y_c), `apply_coupled`'s
    /// rows with no rotation, H's J/K passes in fp32 when `fp32` (the
    /// module's doc), but for H′ c's part along the roots in y_c, which
    /// `apply_coupled` takes off and the solve's operator takes off after.
    #[allow(clippy::too_many_arguments, reason = "the product's rows")]
    fn apply(
        &mut self,
        held: &mut Held<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        sets: (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
        (x_o, x_c): (&Part<'_, f64>, &Part<'_, f64>),
        (y_o, y_c): (&mut PartMut<'_, f64>, &mut PartMut<'_, f64>),
        fp32: bool,
    ) -> Status {
        let count = x_o.len();
        // H_oc x_c and (H₀ − E_r) x_c: no J/K call at x_o = 0.
        relaxed.apply_coupled(
            held,
            1,
            (&part(&self.derivative.bufs.zero_o, 0, count), x_c, &[]),
            (&mut *y_o, &mut *y_c, &mut []),
        )?;
        // H x_o, onto y_o.
        let bufs = &mut self.derivative.bufs;
        let mut h_o = part_mut(&mut bufs.h_o, 0, count);
        self.fp32_passes += self.orbital.product(
            self.manager,
            held,
            x_o,
            &mut h_o,
            &mut bufs.orbital_scratch,
            fp32,
        )?;
        let ci = count as i32;
        held.gpu(0).gemm(
            OP_N,
            OP_N,
            ci,
            1,
            1,
            1.0,
            &part(&bufs.h_o, 0, count),
            ci,
            &bufs.ones,
            1,
            1.0,
            &mut *y_o,
            ci,
        )?;
        // H′(x_o) c, onto y_c.
        let staging = bufs.staging.take().expect("the staging is home");
        let staging = held.gpu(0).stream().download(staging, x_o)?.sync()?;
        let host = staging[..count].to_vec();
        bufs.staging = Some(staging);
        self.derivative.apply(held, (self.pairs, sets), &host, y_c)
    }
}

/// The port check at a point: the crate's `apply_coupled` against
/// [`Fp32::apply`] in fp64 and in fp32 J/K, on a seeded x (CI rows off
/// the roots): `(‖Δ‖ / ‖y‖ fp64, ‖Δ‖ / ‖y‖ fp32)`.
#[allow(clippy::too_many_arguments, reason = "the product and its buffers")]
fn check_port(
    held: &mut Held<'_>,
    relaxed: &mut RelaxedHessian<'_, '_>,
    fp: &mut Fp32<'_, '_>,
    sets: (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    (count, rows, roots, dim): (usize, usize, &[f64], usize),
    [x_o, x_c, y_o, y_c]: [&mut DeviceBuf<f64>; 4],
    mut staging: PinnedBuf<f64>,
) -> Result<((f64, f64), PinnedBuf<f64>)> {
    let mut state = SEED;
    let mut random = |len: usize| -> Vec<f64> {
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect()
    };
    let orbital = random(count);
    let mut ci = random(rows);
    off_roots(&mut ci, roots, dim);
    let ((ro, rc), back) = product(
        held,
        relaxed,
        (&orbital, &ci),
        [&mut *x_o, &mut *x_c, &mut *y_o, &mut *y_c],
        staging,
    )?;
    staging = back;
    let mut rc = rc;
    off_roots(&mut rc, roots, dim);
    let reference: Vec<f64> = ro.into_iter().chain(rc).collect();
    let mut ratios = [0.0; 2];
    for (i, fp32) in [false, true].into_iter().enumerate() {
        staging = upload(held, &orbital, x_o, staging)?;
        staging = upload(held, &ci, x_c, staging)?;
        fp.apply(
            held,
            relaxed,
            sets,
            (&part(x_o, 0, count), &part(x_c, 0, rows)),
            (&mut part_mut(y_o, 0, count), &mut part_mut(y_c, 0, rows)),
            fp32,
        )?;
        let (yo, back) = download(held, y_o, count, staging)?;
        let (mut yc, back) = download(held, y_c, rows, back)?;
        staging = back;
        // `apply_coupled` takes its CI rows off the roots; the copy leaves
        // H′ c's part along them to the solve's operator, which takes it.
        off_roots(&mut yc, roots, dim);
        let diff: f64 = (yo.iter().chain(&yc).zip(&reference))
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        ratios[i] = diff / norm(&reference);
    }
    Ok(((ratios[0], ratios[1]), staging))
}

/// Mean seconds of one product at the seeded x [`check_port`] left in
/// `x_o` and `x_c`, synced, over [`PRODUCT_REPS`] calls after one
/// warm-up: `apply_coupled` (fp64), [`Fp32::apply`] in fp32 J/K, and its
/// `H x_o` alone in fp64 and in fp32 J/K.
fn time_products(
    held: &mut Held<'_>,
    relaxed: &mut RelaxedHessian<'_, '_>,
    fp: &mut Fp32<'_, '_>,
    sets: (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    (count, rows): (usize, usize),
    [x_o, x_c, y_o, y_c]: [&mut DeviceBuf<f64>; 4],
) -> Result<[f64; 4]> {
    let mut times = [0.0; 4];
    for (i, time) in times.iter_mut().enumerate() {
        let mut clock = Instant::now();
        for rep in 0..=PRODUCT_REPS {
            if rep == 1 {
                held.gpu(0).stream().sync()?;
                clock = Instant::now();
            }
            let (xo, xc) = (part(x_o, 0, count), part(x_c, 0, rows));
            let (mut yo, mut yc) = (part_mut(y_o, 0, count), part_mut(y_c, 0, rows));
            match i {
                0 => {
                    relaxed.apply_coupled(held, 1, (&xo, &xc, &[]), (&mut yo, &mut yc, &mut []))?
                }
                1 => fp.apply(held, relaxed, sets, (&xo, &xc), (&mut yo, &mut yc), true)?,
                _ => {
                    let bufs = &mut fp.derivative.bufs;
                    fp.orbital.product(
                        fp.manager,
                        held,
                        &xo,
                        &mut yo,
                        &mut bufs.orbital_scratch,
                        i == 3,
                    )?;
                }
            }
        }
        held.gpu(0).stream().sync()?;
        *time = clock.elapsed().as_secs_f64() / PRODUCT_REPS as f64;
    }
    Ok(times)
}

/// One fp32-J/K coupled solve's result.
#[derive(Clone, Debug, Default)]
pub struct Solve32 {
    pub lambda: (Vec<f64>, Vec<f64>),
    pub residual: f64,
    pub sweeps: usize,
    /// Products of the coupled operator, its fp32 ones apart.
    pub products: usize,
    pub fp32_products: usize,
    pub fp32_passes: usize,
    /// `fb_recipes::pcg`'s restart line: where the fp32 phase ended.
    pub restart: Option<String>,
}

/// `coupled::solve` at one column with `Solver::solve`'s fp32 sweeps:
/// −b scaled as `coupled`'s, products [`Fp32::apply`] while the PCG asks
/// fp32 and `apply_coupled` after, every δ projected off the roots and
/// root r's CI rows at `2 w_r`.
#[allow(
    clippy::too_many_arguments,
    reason = "the solve, its operator and its λ"
)]
#[allow(clippy::too_many_lines, reason = "the block, its operator and its λ")]
fn solve32(
    solver: &mut Solver<'_>,
    held: &mut Held<'_>,
    (relaxed, fp, sets): (
        &mut RelaxedHessian<'_, '_>,
        &mut Fp32<'_, '_>,
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    ),
    (roots, host_roots, weights): (&DeviceBuf<f64>, &[f64], &[f64]),
    column: &Column,
    [x_o, x_c, y_o, y_c]: [&mut DeviceBuf<f64>; 4],
    system: &mut System,
) -> Result<Solve32> {
    let (count, rows) = (column.orbital.len(), column.ci.len());
    let r = weights.len();
    let (l, order) = (rows / r, count + rows);
    let rows_scale = weights.iter().fold(1.0_f64, |s, w| s.min(2.0 * w));
    let stop = column.tolerance * rows_scale;
    let minus: Vec<f64> = column
        .orbital
        .iter()
        .chain(&column.ci)
        .map(|v| -v)
        .collect();
    let staging = system.staging.take().expect("the system's staging");
    let staging = upload(held, &minus, &mut system.b, staging)?;
    system.staging = Some(staging);
    RESTART_LINES.lock().unwrap().clear();
    let passes_before = fp.fp32_passes;
    let mut products = 0;
    let (b, x, inverse, overlap) = (
        &system.b,
        &mut system.x,
        &system.inverse,
        &mut system.overlap,
    );
    let mut op = |held: &mut Held<'_>,
                  _: &[usize],
                  input: &Part<'_, f64>,
                  output: &mut PartMut<'_, f64>,
                  fp32: bool|
     -> Status {
        products += 1;
        let (ni, ci, ri) = (order as i32, count as i32, rows as i32);
        let gpu = held.gpu(0);
        let x_ci = part(input, count, rows);
        let mut xo = part_mut(x_o, 0, count);
        gpu.geam(
            OP_N, OP_N, ci, 1, 1.0, input, ni, 0.0, input, ni, &mut xo, ci,
        )?;
        let mut xc = part_mut(x_c, 0, rows);
        gpu.geam(
            OP_N, OP_N, ri, 1, 1.0, &x_ci, ri, 0.0, &x_ci, ri, &mut xc, ri,
        )?;
        project(gpu, roots, (l, r, r), &mut xc, overlap)?;
        let (xo, xc) = (part(x_o, 0, count), part(x_c, 0, rows));
        let (mut yo, mut yc) = (part_mut(y_o, 0, count), part_mut(y_c, 0, rows));
        if fp32 {
            fp.apply(held, relaxed, sets, (&xo, &xc), (&mut yo, &mut yc), true)?;
        } else {
            relaxed.apply_coupled(held, 1, (&xo, &xc, &[]), (&mut yo, &mut yc, &mut []))?;
        }
        let gpu = held.gpu(0);
        let mut yc = part_mut(y_c, 0, rows);
        project(gpu, roots, (l, r, r), &mut yc, overlap)?;
        let yo = part(y_o, 0, count);
        gpu.geam(OP_N, OP_N, ci, 1, 1.0, &yo, ci, 0.0, &yo, ci, output, ni)?;
        for (root, w) in weights.iter().enumerate() {
            let from = part(y_c, root * l, l);
            let mut to = part_mut(output, count + root * l, l);
            gpu.geam(
                OP_N,
                OP_N,
                l as i32,
                1,
                2.0 * w,
                &from,
                l as i32,
                0.0,
                &from,
                l as i32,
                &mut to,
                l as i32,
            )?;
        }
        Ok(())
    };
    let mut residuals = [0.0];
    let (sweeps, fp32_products) = solver.solve(
        held,
        STEP,
        (&part(b, 0, order), inverse),
        &mut part_mut(x, 0, order),
        (stop, MAX_SWEEPS, true),
        &mut residuals,
        &mut op,
    )?;
    let staging = system.staging.take().expect("the system's staging");
    let (solution, back) = download(held, &system.x, order, staging)?;
    system.staging = Some(back);
    let (o, c) = solution.split_at(count);
    let mut c = c.to_vec();
    off_roots(&mut c, host_roots, l);
    Ok(Solve32 {
        lambda: (o.to_vec(), c),
        residual: residuals[0],
        sweeps,
        products,
        fp32_products,
        fp32_passes: fp.fp32_passes - passes_before,
        restart: RESTART_LINES.lock().unwrap().pop(),
    })
}

/// The fp32 sigma's bound at a point's shapes ([`sigma_bound`]).
#[derive(Clone, Debug, Default)]
pub struct SigmaBound {
    /// The layout's rows, the packed pairs, a chunk's rows, links a row.
    pub rows: usize,
    pub pairs: usize,
    pub chunk: usize,
    pub links: usize,
    /// Mean seconds: an fp64 sigma (one vector), and its gemm loop (D
    /// zeroed and the gemm, chunk by chunk) in fp64 and in fp32.
    pub sigma64: f64,
    pub gemm64: f64,
    pub gemm32: f64,
    /// Bytes moved: the gathers' elements in fp64 and fp32, and their
    /// scattered reads at a 32-byte sector each.
    pub gathers64: f64,
    pub gathers32: f64,
}

/// [`SigmaBound`]: `sigma` (H₀'s, its integrals set) timed on root 0,
/// and the gemm loop of `fb_ci::sigma` at its shapes in both precisions.
fn sigma_bound(
    held: &mut Held<'_>,
    (sigma, sets, layout): (
        &Sigma<'_>,
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
        CiLayout,
    ),
    s: &Shared,
    b: &mut Buffers,
    length: usize,
) -> Result<SigmaBound> {
    let a = s.point.space.2;
    let rows = sigma_rows(s, layout);
    let p = pairs_of(a);
    let chunk = chunk_rows(a, rows);
    let links = s.alpha.per_string() + s.beta.per_string();
    let gpu = held.gpu(0);
    for buf in [&mut b.d64, &mut b.g64, &mut b.k64] {
        gpu.stream().zero(buf)?;
    }
    for buf in [&mut b.d32, &mut b.g32, &mut b.k32] {
        gpu.stream().zero(buf)?;
    }
    gpu.stream().sync()?;
    let time = |f: &mut dyn FnMut() -> Status| -> Result<f64> {
        f()?;
        held_sync(gpu)?;
        let clock = Instant::now();
        for _ in 0..REPS {
            f()?;
        }
        held_sync(gpu)?;
        Ok(clock.elapsed().as_secs_f64() / REPS as f64)
    };
    let (pi, qi, ri) = (p as i32, (p + 1) as i32, rows as i32);
    let sigma64 = time(&mut || {
        sigma.apply(
            gpu,
            sets.0,
            sets.1,
            layout,
            &part(&b.c_layout, 0, length),
            &mut part_mut(&mut b.plus_minus, 0, length),
            &mut b.sigma_scratch,
        )
    })?;
    let gemm64 = time(&mut || {
        for begin in (0..rows).step_by(chunk) {
            let count = chunk.min(rows - begin);
            let mut dc = part_mut(&mut b.d64, 0, count * p);
            gpu.stream().zero(&mut dc)?;
            let mut gc = part_mut(&mut b.g64, begin, rows * p + count);
            gpu.gemm(
                OP_N,
                OP_N,
                count as i32,
                qi,
                pi,
                1.0,
                &dc,
                count as i32,
                &b.k64,
                pi,
                0.0,
                &mut gc,
                ri,
            )?;
        }
        Ok(())
    })?;
    let gemm32 = time(&mut || {
        for begin in (0..rows).step_by(chunk) {
            let count = chunk.min(rows - begin);
            let mut dc = part_mut(&mut b.d32, 0, count * p);
            gpu.stream().zero(&mut dc)?;
            let mut gc = part_mut(&mut b.g32, begin, rows * p + count);
            gpu.gemm(
                OP_N,
                OP_N,
                count as i32,
                qi,
                pi,
                1.0_f32,
                &dc,
                count as i32,
                &b.k32,
                pi,
                0.0_f32,
                &mut gc,
                ri,
            )?;
        }
        Ok(())
    })?;
    // The gathers' traffic in an element's bytes e: D's gather writes P
    // elements a row; σ's reads a G element a link, scattered over G's
    // rows, so a 32-byte sector each whatever e, and G_I's last column
    // and writes σ_I. c and the lists are L2-resident (a few MB) and are
    // not counted.
    let gathers = |e: f64| {
        let rows = rows as f64;
        rows * (p as f64 * e) + rows * (links as f64 * 32.0 + 2.0 * e)
    };
    Ok(SigmaBound {
        rows,
        pairs: p,
        chunk,
        links,
        sigma64,
        gemm64,
        gemm32,
        gathers64: gathers(8.0),
        gathers32: gathers(4.0),
    })
}

fn held_sync(gpu: &GpuResources) -> Status {
    gpu.stream().sync()
}

/// One row's solve of one physical column.
#[derive(Clone, Default)]
pub struct Row {
    /// "block, cold", "coupled, cold", "coupled, cold, fp32 J/K",
    /// "coupled_carried" or "coupled_carried, fp32 J/K".
    pub name: &'static str,
    pub column: usize,
    /// ‖r₀‖ / ‖b‖ in the solve's coordinates: 1 from zero.
    pub start: f64,
    /// Products (r₀'s among them for a carried row), of them fp32.
    pub products: usize,
    pub fp32_products: usize,
    pub probe: usize,
    pub sigmas: usize,
    pub passes: usize,
    pub fp32_passes: usize,
    pub waits: u64,
    pub seconds: f64,
    pub lambda: (Vec<f64>, Vec<f64>),
    pub residual: Residual,
    pub restart: Option<String>,
}

/// A point's run.
pub struct Point {
    pub n_pairs: usize,
    pub dim: usize,
    pub build: (usize, f64),
    pub columns: Vec<Column>,
    pub reference_columns: Vec<Column>,
    pub reference: Vec<Solved>,
    pub reference_residuals: Vec<Residual>,
    pub rows: Vec<Row>,
    pub rho: f64,
    /// The port check's ‖Δ‖ / ‖y‖, fp64 and fp32 J/K.
    pub port: (f64, f64),
    /// [`time_products`]'s seconds.
    pub timing: [f64; 4],
    /// B's fp32 copy on gpu0: resident rows, columns, bytes; and B's
    /// rows.
    pub copy: (usize, usize, usize, usize),
    pub bound: Option<SigmaBound>,
}

/// What a point hands the next: the fp64 coupled row's λ a column, and ρ.
#[derive(Clone)]
pub struct Carry {
    pub coupled: Vec<(Vec<f64>, Vec<f64>)>,
    pub rho: f64,
}

/// A λ (orbital rows, CI rows) a column.
type Lambdas = Vec<(Vec<f64>, Vec<f64>)>;

struct Input {
    starts: Option<Lambdas>,
    rho: Option<f64>,
}

static INPUT: Mutex<Option<Input>> = Mutex::new(None);
static SYSTEM: Mutex<Option<(System, Buffers)>> = Mutex::new(None);
struct Output {
    rows: Vec<Row>,
    reference_columns: Vec<Column>,
    reference: Vec<Solved>,
    reference_residuals: Vec<Residual>,
    rho: f64,
    port: (f64, f64),
    timing: [f64; 4],
    copy: (usize, usize, usize, usize),
    bound: Option<SigmaBound>,
}
static OUTPUT: Mutex<Option<Output>> = Mutex::new(None);

/// The probe's products said since the last clear: 0 for a reused ρ.
fn probe_count() -> usize {
    let lines = std::mem::take(&mut *PROBE_LINES.lock().unwrap());
    lines.last().map_or(0, |line| {
        line.split("after ")
            .nth(1)
            .and_then(|rest| rest.split(' ').next())
            .and_then(|n| n.parse().ok())
            .unwrap_or(0)
    })
}

/// `BlockTenants::solve` of `column` from zero with its probe, and what it
/// cost (`coupled_carried`'s `block_solve`).
fn block_solve(
    block: &mut BlockTenants<'_>,
    held: &mut Held<'_>,
    relaxed: &mut RelaxedHessian<'_, '_>,
    manager: &EriManager,
    column: &Column,
    diagonal: &[f64],
) -> Result<Solved> {
    let mut solved = Solved {
        orbital: vec![0.0; column.orbital.len()],
        ci: vec![0.0; column.ci.len()],
        ..Solved::default()
    };
    let (mut products, mut reported) = ([0], [0.0]);
    let before = (relaxed.counts(), manager.passes());
    let waits = sync_meter().0;
    PROBE_LINES.lock().unwrap().clear();
    let clock = Instant::now();
    solved.rho = block.solve(
        held,
        relaxed,
        (&column.orbital, &column.ci, &[]),
        diagonal,
        column.tolerance,
        None,
        None,
        &mut Lambda {
            orbital: &mut solved.orbital,
            ci: &mut solved.ci,
            theta: &mut [],
            products: &mut products,
            residuals: &mut reported,
        },
    )?;
    solved.seconds = clock.elapsed().as_secs_f64();
    solved.waits = sync_meter().0 - waits;
    solved.passes = manager.passes() - before.1;
    let (now, was) = (relaxed.counts(), before.0);
    solved.counts = ResponseCounts {
        columns: now.columns - was.columns,
        solves: now.solves - was.solves,
        sweeps: now.sweeps - was.sweeps,
        most_sweeps: now.most_sweeps,
        solve_sigmas: now.solve_sigmas - was.solve_sigmas,
        derivative_sigmas: now.derivative_sigmas - was.derivative_sigmas,
    };
    solved.probe = probe_count();
    solved.products = products[0];
    solved.reported = reported[0];
    Ok(solved)
}

/// `coupled_carried`'s step on the fp32-copy manager, with this module's
/// rows.
#[derive(Clone, Copy)]
struct Fp32JkS;

impl Step<Run> for Fp32JkS {
    const NAME: &'static str = "fp32_jk";
    type Output = PointOutput;
    type Reads = (EriFp32S,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<PointOutput> {
        &bus.point
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (m, nc, a) = s.point.space;
        let integrals = EriManager::active_space_least(&s.dims, (m, a), RING);
        let pass = EriManager::jk_least(&s.dims, (Some(nc + a), 1), PassSize::new(2, RING));
        on.bytes(EriFp32S, integrals.0.max(pass.0), integrals.1.max(pass.1));
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<PointOutput> {
        let out = <PointS as Step<Run>>::mem_budget(s, budget)?;
        let sys = system(s, budget)?;
        let bufs = buffers(s, budget)?;
        *SYSTEM.lock().unwrap() = Some((sys, bufs));
        Ok(out)
    }

    #[allow(clippy::too_many_lines, reason = "the harness's point, then the rows")]
    fn compute(
        out: &mut PointOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        // The harness's `PointS::compute`, to the columns (`coupled_carried`'s).
        let s = view.shared();
        let p = &s.point;
        let (tables, response, block) = out.layouts.take().expect("laid out once");
        let mut t = tables.carve(lease, s);
        let (n, (m, nc, a)) = (s.dims.n_ao, p.space);
        let pairs = Pairs::new(m, nc, a)?;
        let count = pairs.count();
        let dim = s.alpha.count() * s.beta.count();
        let roots = p.weights.len();
        let rows = dim * roots;
        let manager = &view.read(EriFp32S).manager;
        let (passes0, start) = (manager.passes(), Instant::now());
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut t.sets.0, &s.alpha), (&mut t.sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        staging = upload(held, &p.c, &mut out.c, staging)?;
        staging = upload(held, &p.ci, &mut out.roots, staging)?;

        let mut into = ActiveSpaceInto {
            h_eff: part_mut(&mut out.h_eff, 0, a * a),
            eri: part_mut(&mut out.eri, 0, a.pow(4)),
            ppaa: part_mut(&mut out.ppaa, 0, m * m * a * a),
            papa: part_mut(&mut out.papa, 0, m * m * a * a),
        };
        let e_core = manager.active_space(
            &s.dims,
            &s.basis,
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            (nc, a),
            s.e_nuc,
            (&mut t.work, &mut out.slab),
            &mut into,
        )?;
        let (h_eff, back) = download(held, &into.h_eff, a * a, staging)?;
        let (eri, back) = download(held, &into.eri, a.pow(4), back)?;
        staging = t
            .sigma
            .set_integrals(held.gpu(0).stream(), e_core, &h_eff, &eri, back)?
            .sync()?;

        let mut one_hot = vec![0.0; roots];
        one_hot[1] = 1.0;
        let len = out.rdm_scratch.len();
        for what in 0..3 {
            let gpu = held.gpu(0);
            let (gamma, gamma2) = (
                &mut part_mut(&mut out.gamma, 0, a * a),
                &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
            );
            let scratch = &mut part_mut(&mut out.rdm_scratch, 0, len);
            let vectors = part(&out.roots, 0, rows);
            match what {
                0 => rdm::rdm12(
                    gpu,
                    (&t.sets.0, &t.sets.1),
                    CiLayout::Full,
                    &one_hot,
                    &vectors,
                    gamma,
                    gamma2,
                    scratch,
                ),
                1 => rdm::trans_rdm12(
                    gpu,
                    (&t.sets.0, &t.sets.1),
                    CiLayout::Full,
                    &part(&out.roots, 0, dim),
                    &part(&out.roots, dim, dim),
                    gamma,
                    gamma2,
                    scratch,
                ),
                _ => rdm::rdm12(
                    gpu,
                    (&t.sets.0, &t.sets.1),
                    CiLayout::Full,
                    &p.weights,
                    &vectors,
                    gamma,
                    gamma2,
                    scratch,
                ),
            }?;
            let [inactive, active, generalized, gradient] = &mut out.matrices;
            let mut matrices = Matrices {
                inactive: part_mut(inactive, 0, m * m),
                active: part_mut(active, 0, m * m),
                generalized: part_mut(generalized, 0, m * m),
                gradient: part_mut(gradient, 0, count),
            };
            (_, staging) = fock::build(
                manager,
                (&s.dims, &s.basis),
                held,
                (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                (nc, a),
                (e_core, &into),
                (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
                (&mut out.fock_scratch, staging),
                &mut matrices,
            )?;
            let gpu = held.gpu(0);
            match what {
                0 => gpu.stream().copy_device(
                    &mut part_mut(&mut out.gradients, 0, count),
                    &matrices.gradient,
                )?,
                1 => nac::transition_gradient(
                    gpu,
                    (m, nc),
                    &part(&matrices.inactive, 0, m * m),
                    &part(&matrices.gradient, 0, count),
                    &mut part_mut(&mut out.gradients, count, count),
                )?,
                _ => (),
            }
        }
        let (gradients, back) = download(held, &out.gradients, 2 * count, staging)?;
        staging = back;

        let (g1, g01) = gradients.split_at(count);
        let gap = p.energies[1] - p.energies[0];
        let columns_at = |t: f64| {
            vec![
                Column {
                    name: "g_1, no CI rows",
                    orbital: g1.to_vec(),
                    ci: vec![0.0; rows],
                    tolerance: t,
                },
                Column {
                    name: "coupling g^(01)",
                    orbital: g01.to_vec(),
                    ci: vec![0.0; rows],
                    tolerance: nac::tolerance(t, gap),
                },
            ]
        };
        let columns = columns_at(STEP_TOLERANCE);
        let reference_columns = columns_at(TOLERANCE);
        let tightest = |c: &[Column]| c.iter().map(|c| c.tolerance).fold(1.0, f64::min);

        let [inactive, active, generalized, gradient] = &mut out.matrices;
        let matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, count),
        };
        let (hessian, host) = Hessian::new(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            (nc, a),
            &into,
            (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
            &matrices,
            (&mut out.store, staging),
        )?;
        let diagonal = host[..count].to_vec();
        staging = host;

        let (mut system, mut bufs) = SYSTEM.lock().unwrap().take().expect("the buffers");
        let mut own = bufs.own.take().expect("H's own");
        let h0 = &mut out.check[3];
        t.sigma
            .diagonal(held.gpu(0), &t.sets.0, &t.sets.1, &mut part_mut(h0, 0, dim))?;
        let (h0, back) = download(held, &out.check[3], dim, staging)?;
        staging = back;
        let mut inverse: Vec<f64> = (diagonal.iter())
            .map(|d| if *d > DIAGONAL_FLOOR { 1.0 / d } else { 1.0 })
            .collect();
        for (e, w) in p.energies.iter().zip(&p.weights) {
            inverse.extend(
                (h0.iter()).map(|d| 1.0 / (2.0 * w * (d - e).abs().max(DENOMINATOR_FLOOR))),
            );
        }
        let back = system.staging.take().expect("the system's staging");
        system.staging = Some(upload(held, &inverse, &mut system.inverse, back)?);

        // This module's pieces: Cᵀ h C and H_act, the host's F^I, ppaa
        // and papa, the roots in the response's layout, a one.
        build_own(
            held.gpu(0),
            (n, m, a),
            (
                &part(&out.h, 0, n * n),
                &part(&out.c, 0, n * m),
                &part(&out.gamma2, 0, a.pow(4)),
            ),
            (
                &part(&into.ppaa, 0, m * m * a * a),
                &part(&into.papa, 0, m * m * a * a),
            ),
            &mut own,
            &mut bufs.orbital_scratch,
        )?;
        let (fi, back) = download_chunked(held, &matrices.inactive, m * m, staging)?;
        let (ppaa, back) = download_chunked(held, &into.ppaa, m * m * a * a, back)?;
        let (papa, back) = download_chunked(held, &into.papa, m * m * a * a, back)?;
        staging = back;
        let layout = layout_of(s);
        let (_, spans, _) = laid(s)?;
        let (length, full) = (spans.dim(layout), spans.dim(CiLayout::Full));
        let strings = s.alpha.count();
        {
            let gpu = held.gpu(0);
            let roots_full = part(&out.roots, 0, rows);
            match layout {
                CiLayout::Symmetric => pack(gpu, strings, roots, &roots_full, &mut bufs.c_layout)?,
                CiLayout::Full => gpu
                    .stream()
                    .copy_device(&mut part_mut(&mut bufs.c_layout, 0, rows), &roots_full)?,
            }
            gpu.stream().zero(&mut bufs.zero_o)?;
        }
        staging = upload(held, &[1.0], &mut bufs.ones, staging)?;
        let third = spans.carve(lease, 0);

        let input = INPUT.lock().unwrap().take().expect("the step's input");
        let mut responding = response.carve(lease);
        let relaxed = RelaxedHessian::new(
            hessian,
            held,
            (&t.sigma, &mut t.response),
            (&t.sets.0, &t.sets.1),
            (&p.energies, &p.weights, part(&out.roots, 0, rows)),
            (
                part(&matrices.inactive, 0, m * m),
                part(&into.ppaa, 0, m * m * a * a),
                part(&into.papa, 0, m * m * a * a),
            ),
            &mut responding,
        )?
        .response_tolerance(response_tolerance_for(tightest(&columns)));
        let mut relaxed = match input.rho {
            Some(rho) => relaxed.probed(rho),
            None => relaxed,
        };
        out.build = (manager.passes() - passes0, start.elapsed().as_secs_f64());
        let mut block = block.carve(lease);
        let (pcg, _, _) = laid(s)?;
        let mut solver = pcg.carve(lease);
        let sets = (&t.sets.0, &t.sets.1);
        let mut fp = Fp32 {
            orbital: Orbital {
                n,
                m,
                nc,
                a,
                pairs: &pairs,
                c: part(&out.c, 0, n * m),
                gamma: part(&out.gamma, 0, a * a),
                h_mo: part(&own, 0, m * m),
                h_act: part(&own, m * m, m * m * a * a),
                f_i: part(&matrices.inactive, 0, m * m),
                f_a: part(&matrices.active, 0, m * m),
                f: part(&matrices.generalized, 0, m * m),
            },
            derivative: Derivative {
                orbitals: (m, nc, a),
                fi,
                ppaa,
                papa,
                sigma: third,
                layout,
                strings,
                roots,
                length,
                full,
                bufs,
                kappa: vec![0.0; m * m],
                h1: vec![0.0; a * a],
                eri1: vec![0.0; a.pow(4)],
                xs: vec![0.0; a.pow(4)],
            },
            manager: (manager, &s.dims, &s.basis),
            pairs: &pairs,
            fp32_passes: 0,
        };
        let mut rows_out = Vec::new();

        // The port check.
        let port;
        (port, staging) = check_port(
            held,
            &mut relaxed,
            &mut fp,
            sets,
            (count, rows, &p.ci, dim),
            out.check.each_mut(),
            staging,
        )?;
        let timing = time_products(
            held,
            &mut relaxed,
            &mut fp,
            sets,
            (count, rows),
            out.check.each_mut(),
        )?;

        // k = 0: the block solve cold (ρ), the coupled PCG cold in fp64
        // and in fp32 J/K.
        if input.starts.is_none() {
            for (j, column) in columns.iter().enumerate() {
                let solved =
                    block_solve(&mut block, held, &mut relaxed, manager, column, &diagonal)?;
                rows_out.push(Row {
                    name: "block, cold",
                    column: j,
                    start: 1.0,
                    products: solved.products + solved.probe,
                    probe: solved.probe,
                    sigmas: solved.counts.solve_sigmas + solved.counts.derivative_sigmas,
                    passes: solved.passes,
                    waits: solved.waits,
                    seconds: solved.seconds,
                    lambda: (solved.orbital, solved.ci),
                    ..Row::default()
                });
            }
        }
        let rho = input
            .rho
            .unwrap_or_else(|| relaxed.rho().expect("the cold block solve's probe set ρ"));

        // The fp64 coupled PCG (`coupled::solve`) and the fp32 one, of
        // `column`, its costs taken around it.
        for (j, column) in columns.iter().enumerate() {
            let start = input.starts.as_ref().map(|st| &st[j]);
            for fp32 in [false, true] {
                let (passes, waits, clock) = (manager.passes(), sync_meter().0, Instant::now());
                // r₀ = b + A λ₀ by one fp64 product, from a start.
                let (solved_column, ratio) = match start {
                    Some((o, c)) => {
                        let ((y_o, y_c), back) =
                            product(held, &mut relaxed, (o, c), out.check.each_mut(), staging)?;
                        staging = back;
                        correction(column, (&y_o, &y_c), (&p.weights, &p.ci))
                    }
                    None => (column.clone(), 1.0),
                };
                let extra = usize::from(start.is_some());
                let mut row = if fp32 {
                    let r = solve32(
                        &mut solver,
                        held,
                        (&mut relaxed, &mut fp, sets),
                        (&out.roots, &p.ci, &p.weights),
                        &solved_column,
                        out.check.each_mut(),
                        &mut system,
                    )?;
                    Row {
                        products: r.products + extra,
                        fp32_products: r.fp32_products,
                        sigmas: 2 * roots * (r.products + extra),
                        fp32_passes: r.fp32_passes,
                        lambda: r.lambda,
                        restart: r.restart,
                        ..Row::default()
                    }
                } else {
                    let [x_o, x_c, y_o, y_c] = &mut out.check;
                    let back = system.staging.take().expect("the system's staging");
                    let (c, back) = coupled::solve(
                        &mut solver,
                        held,
                        (&mut relaxed, manager),
                        (&out.roots, &p.ci, &p.weights, &system.inverse),
                        std::slice::from_ref(&solved_column),
                        [
                            &mut system.b,
                            &mut system.x,
                            x_o,
                            x_c,
                            y_o,
                            y_c,
                            &mut system.overlap,
                        ],
                        back,
                    )?;
                    system.staging = Some(back);
                    Row {
                        products: c.products + extra,
                        sigmas: c.sigmas + 2 * roots * extra,
                        lambda: c.lambda.into_iter().next().expect("one column"),
                        ..Row::default()
                    }
                };
                if let Some((o, c)) = start {
                    row.lambda.0.iter_mut().zip(o).for_each(|(d, v)| *d += v);
                    row.lambda.1.iter_mut().zip(c).for_each(|(d, v)| *d += v);
                }
                off_roots(&mut row.lambda.1, &p.ci, dim);
                row.name = match (start.is_some(), fp32) {
                    (false, false) => "coupled, cold",
                    (false, true) => "coupled, cold, fp32 J/K",
                    (true, false) => "coupled_carried",
                    (true, true) => "coupled_carried, fp32 J/K",
                };
                row.column = j;
                row.start = ratio;
                row.passes = manager.passes() - passes;
                row.waits = sync_meter().0 - waits;
                row.seconds = clock.elapsed().as_secs_f64();
                rows_out.push(row);
            }
        }

        // The fp32 sigma's bound, at k = 0.
        let bound = if input.starts.is_none() {
            Some(sigma_bound(
                held,
                (&t.sigma, sets, layout),
                s,
                &mut fp.derivative.bufs,
                length,
            )?)
        } else {
            None
        };

        // The reference: the block solve from zero at 1e-10, last.
        let mut relaxed =
            relaxed.response_tolerance(response_tolerance_for(tightest(&reference_columns)));
        let mut reference = Vec::new();
        for column in &reference_columns {
            reference.push(block_solve(
                &mut block,
                held,
                &mut relaxed,
                manager,
                column,
                &diagonal,
            )?);
        }

        let [x_o, x_c, y_o, y_c] = &mut out.check;
        let mut reference_residuals = Vec::new();
        for (column, solved) in reference_columns.iter().zip(&reference) {
            let residual;
            (residual, staging) = unreduced(
                held,
                &mut relaxed,
                (column, &p.weights),
                (&solved.orbital, &solved.ci),
                [&mut *x_o, &mut *x_c, &mut *y_o, &mut *y_c],
                staging,
            )?;
            reference_residuals.push(residual);
        }
        for row in &mut rows_out {
            (row.residual, staging) = unreduced(
                held,
                &mut relaxed,
                (&columns[row.column], &p.weights),
                (&row.lambda.0, &row.lambda.1),
                [&mut *x_o, &mut *x_c, &mut *y_o, &mut *y_c],
                staging,
            )?;
        }
        let resident = manager.resident_rows().first().copied().unwrap_or(0);
        let copy = (
            resident,
            manager.n_col(),
            resident * manager.n_col() * 4,
            manager.n_aux(),
        );
        out.columns = columns;
        *OUTPUT.lock().unwrap() = Some(Output {
            rows: rows_out,
            reference_columns,
            reference,
            reference_residuals,
            rho,
            port,
            timing,
            copy,
            bound,
        });
        out.staging = Some(staging);
        Ok(())
    }
    fn load(
        _: &mut PointOutput,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &PointOutput,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// Point `k`'s starts: the fp64 coupled row's λ_{k−1} transported by the
/// MO overlap; the coupling's column (index 1) is bilinear in roots 0
/// and 1.
fn starts(along: &[Along], k: usize, before: &[Carry]) -> Result<Option<Lambdas>> {
    if k == 0 {
        return Ok(None);
    }
    let pair = |j: usize| (j == 1).then_some((0, 1));
    (before[k - 1].coupled.iter().enumerate())
        .map(|(j, (o, c))| transport(&along[k - 1], &along[k], (o, c), pair(j)))
        .collect::<Result<Vec<_>>>()
        .map(Some)
}

/// Point `k` of `along`'s H̃ on gpu0 over the fp32-copy manager, then the
/// rows from point k − 1's `Carry` and the reference, each λ checked by
/// [`unreduced`], in one plan (`coupled_carried::run`'s).
///
/// # Errors
/// `InvalidConfig` for fewer than k earlier points or a transport's; the
/// bases', the caps', the plan's budget and execution.
///
/// # Panics
/// If the runtime's library mismatches.
pub fn run(along: &[Along], k: usize, before: &[Carry]) -> Result<Point> {
    if before.len() < k || along.len() <= k {
        return Err(Error::config(format!(
            "fp32_jk: point {k} needs {k} earlier points' λ and ρ"
        )));
    }
    let point = &along[k].point;
    if fb_mcscf::zvector::rotating_pairs(&point.weights).any(|r| r) {
        return Err(Error::config(format!(
            "{}: the coupled solve takes no rotation rows, and weights {:?} rotate",
            point.name, point.weights
        )));
    }
    *INPUT.lock().unwrap() = Some(Input {
        starts: starts(along, k, before)?,
        rho: k.checked_sub(1).map(|j| before[j].rho),
    });
    fb_core_gpu::check_library().map_err(Error::config)?;
    let place = |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&point.molecule);
    let basis = place(fb_io::basis::resolve_basis("cc-pvdz")?)?;
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")?)?;
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            metric[p + q * r] = v;
            metric[r + q * p] = v;
        }
    }
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = fb_integrals_host::v_potential_en::point_charges(&point.molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let mut h = vec![0.0; n * n];
    for p in 0..n {
        for r in 0..=p {
            let v = kinetic[p * (p + 1) / 2 + r] + potential[p * (p + 1) / 2 + r];
            h[p + n * r] = v;
            h[r + n * p] = v;
        }
    }
    let e_nuc = nuclear_repulsion_energy(&point.molecule);
    let alpha = StringSet::new(point.space.2, point.electrons.0)?;
    let beta = StringSet::new(point.space.2, point.electrons.1)?;
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real)?;
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
            h,
            e_nuc,
            point: point.clone(),
            alpha,
            beta,
        },
        eri: Slot::new(),
        point: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriFp32S).add(Fp32JkS);
    let plan: Plan<Run> = dag.build(bus)?;
    let executor = Executor::new(2);
    plan.budget(&executor)?;
    plan.execute(&executor)?;
    let s = &plan.bus().shared;
    let (m, nc, a) = s.point.space;
    let (n_pairs, dim) = (
        Pairs::new(m, nc, a)?.count(),
        s.alpha.count() * s.beta.count(),
    );
    let o = plan.output(Fp32JkS);
    let r = OUTPUT.lock().unwrap().take().expect("the step's output");
    drop(SYSTEM.lock().unwrap().take());
    Ok(Point {
        n_pairs,
        dim,
        build: o.build,
        columns: o.columns.clone(),
        reference_columns: r.reference_columns,
        reference: r.reference,
        reference_residuals: r.reference_residuals,
        rows: r.rows,
        rho: r.rho,
        port: r.port,
        timing: r.timing,
        copy: r.copy,
        bound: r.bound,
    })
}
