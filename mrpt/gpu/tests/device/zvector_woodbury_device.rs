//! `fb_mcscf::zvector::BlockTenants`' Woodbury path (tier 4) past the
//! roots' Z-vectors, in both orientations: `solve_transposed` at a
//! coupling's gap-scaled tolerance and `solve` with `Some(dynamic)`
//! at the CP solve's own. On `common::water`'s state-averaged point
//! converged at its own dynamic weights ([`Sa::dynamic`]) at β = 3 Eh⁻¹,
//! `casscf_fock.json`'s water, cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,4),
//! all-electron, three roots, every pair rotating. G is the roots' own
//! orbital gradients there ([`water::QdMoved::cas_gradient`] at each root's
//! mix e_r), and the roots' Z-vectors are `fb_mcscf::dynamic_response`'s
//! to [`ROOTS_TOLERANCE`].
//!
//! Woodbury's λ = λ₀ + Z W′ᵀ a (transposed) or λ₀ + Z W′ β carries the
//! roots' residual E_Z = A Z + G into λ's as E_Z W′ᵀ a or E_Z W′ β, which
//! no tolerance of λ₀'s reaches; the solve refines on the unreduced
//! residual (`fb_mcscf::zvector`, "The block solve", 6.).
//!
//! **The checks**, for the orbital right-hand sides g_0 and g_1, one column
//! each:
//!
//! - `reaches_the_gap_scaled_bar_past_the_roots_z_vectors`: the
//!   transposed solve's true unreduced residual over every row is at or
//!   under its tolerance, `fb_mcscf::nac::tolerance(1e-10, E_1 − E_0)`, the
//!   coupling ⟨0|d1⟩'s (`docs/nevpt2_gradient.md`, "Dynamic weights"),
//!   about 2.9e-11. With the roots at 1e-7 it was 7.0e-9 before the solve
//!   refined, 240 bars. The coupling's step holds the roots to 1e-10, and
//!   skew H₂CO's SA3 at β = 10 put that share at 3.1e-11 against its bar
//!   of 1.7e-11; the water point at β = 10 is no such case, its weights
//!   (1 − 7e-9, 6e-9, 1e-9) and W′ about 1e-8, so the check takes the
//!   floor's cause at a β the point has weight in every root.
//! - `the_cp_orientation_reaches_its_bar_past_the_roots_z_vectors`: the CP
//!   orientation's, `A + G W′ Gᵀ`, the dynamically weighted Hessian's
//!   columns' (`docs/casscf_hessian.md`, "The bound on the response
//!   tolerance"), at or under [`TOLERANCE`], `[casscf]
//!   response_tolerance`'s default, the τ that bound holds the Hessian to
//!   its bar by. With the roots at 1e-7 it was 7.1e-9 before the solve
//!   refined, 71 bars.
//! - `the_ceiling_refuses_what_the_refinements_do_not_reduce`: the
//!   ceiling's own refusal (`docs/casscf_hessian.md`, "The bound on the
//!   response tolerance"), on roots' Z-vectors scaled by s, whose residual
//!   is (s − 1) of G at the same H̃, so nothing but the unreduced equations
//!   sees them. In the eigenvalue q of M W′ᵀ a pass leaves q (s − 1) /
//!   (1 + s q) of its right-hand side: under 1e-2 at [`NEAR`], about 1 at
//!   [`FAR`]. At the default tolerance the first pass at [`NEAR`] is
//!   refused, past both ceilings; at [`LOOSE`] it is refined under the
//!   tolerance; at [`FAR`] it is refused at [`LOOSE`] too, its refinements
//!   spent.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::sync::OnceLock;

use common::nevpt2_water::{
    self as water, Cas, EriS, QdMoved, Run, SA_PC_FLOOR, Sa, Shared, TOLERANCE,
};
use fb_core::error_handling::{ErrorKind, Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_mcscf::dynamic_response;
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::zvector::{BlockSpans, Dynamic, Lambda, rotating_pairs};

use crate::common;

/// The dynamic weights' β, Eh⁻¹, and the roots.
const BETA: f64 = 3.0;
const ROOTS: usize = 3;
/// The roots' Z-vectors' tolerance, a thousand times the solve's
/// [`TOLERANCE`]: their residual stands far above the bar.
const ROOTS_TOLERANCE: f64 = 1e-7;
/// A tolerance past the fixed ceiling, 1e-6, and the scales of the roots'
/// Z-vectors the ceiling is read at.
const LOOSE: f64 = 1e-5;
const NEAR: f64 = 1.01;
const FAR: f64 = 1e3;
/// The ceiling's solves, each a scale and a tolerance.
const SCALED: [(f64, f64); 3] = [(NEAR, TOLERANCE), (NEAR, LOOSE), (FAR, LOOSE)];
/// The right-hand sides: the orbital gradients of these roots.
const COLUMNS: [usize; 2] = [0, 1];

/// Each column's unreduced residual and products, and the tolerance, of
/// the transposed solve and then of the CP orientation's.
#[derive(Clone, Default)]
struct Got {
    residuals: Vec<f64>,
    products: Vec<usize>,
    tolerance: f64,
    cp: (Vec<f64>, Vec<usize>),
    /// The solves on scaled roots' Z-vectors: each one's residuals, or its
    /// refusal's text.
    scaled: Vec<std::result::Result<Vec<f64>, String>>,
}

/// The probe's own buffers on gpu0.
struct Bufs {
    gradients: DeviceBuf<f64>,
    z_o: DeviceBuf<f64>,
    z_c: DeviceBuf<f64>,
    host: Option<PinnedBuf<f64>>,
}

struct ProbeOutput {
    sa: Sa,
    moved: QdMoved,
    spans: Option<(dynamic_response::Spans, BlockSpans)>,
    bufs: Bufs,
    got: Got,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run<ProbeOutput, ()>> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, ()>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<()>) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared<()>, _: usize, on: &mut Demands<'_, Run<ProbeOutput, ()>, Self>) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<()>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (dim, count, nr) = (s.dim(), s.count(), ROOTS);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &[1.0 / 3.0; ROOTS])?
            .dynamic(DynamicWeights::new(BETA)?);
        let roots = dynamic_response::Spans::new(&mut device, &mut pinned, count, nr);
        let block = BlockSpans::new(&mut device, &mut pinned, (count, nr, dim), 1);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        common::lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            sa,
            moved: QdMoved::new(s, budget, nr, SA_PC_FLOOR)?,
            spans: Some((roots, block)),
            bufs: Bufs {
                gradients: budget.device(0, count * nr),
                z_o: budget.device(0, count * nr),
                z_c: budget.device(0, nr * nr * dim),
                host: Some(budget.pinned(0, (nr * nr * dim).max(count * nr))),
            },
            got: Got::default(),
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the probe's solves in the order its buffers are written, each beside its tolerance"
    )]
    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, ()>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let (dim, count) = (s.dim(), s.count());
        let (roots_spans, block) = out.spans.take().expect("laid out once");
        let mut solves = roots_spans.carve(lease);
        let mut block = block.carve(lease);
        let (bufs, got, moved) = (&mut out.bufs, &mut out.got, &mut out.moved);
        out.sa.run(s, manager, held, lease, |held, mut p| {
            let (b_rows, _) = manager.b_whole()?;
            let nr = p.weights.len();
            let weights = p.weights.to_vec();
            let energies = p.energies.clone();
            let c0 = p.host_c.to_vec();
            let roots = {
                let end = bufs.host.take().expect("the staging is home");
                let end = (held.gpu(0).stream())
                    .download(end, &part(&p.roots, 0, nr * dim))?
                    .sync()?;
                let roots = end[..nr * dim].to_vec();
                bufs.host = Some(end);
                roots
            };
            let rotating = rotating_pairs(&weights).filter(|&r| r).count();
            println!("the point's weights {weights:?}, energies {energies:?}");

            // G, each root's orbital gradient at the point, and the roots'
            // Z-vectors.
            let mut gradients = Vec::with_capacity(count * nr);
            for r in 0..nr {
                let mut e_r = vec![0.0; nr];
                e_r[r] = 1.0;
                gradients.extend(moved.cas_gradient(
                    s,
                    manager,
                    held,
                    &mut p,
                    &b_rows,
                    (&c0, &roots),
                    (&e_r, &[]),
                )?);
            }
            {
                let mut end = bufs.host.take().expect("the staging is home");
                end[..count * nr].copy_from_slice(&gradients);
                end = held
                    .gpu(0)
                    .stream()
                    .upload(&mut part_mut(&mut bufs.gradients, 0, count * nr), end)?
                    .sync()?;
                bufs.host = Some(end);
            }
            let mut root_theta = vec![0.0; nr * nr * (nr - 1) / 2];
            solves.solve(
                held,
                &mut *p.relaxed,
                (&part(&bufs.gradients, 0, count * nr), &p.diagonal),
                ROOTS_TOLERANCE,
                (
                    &mut part_mut(&mut bufs.z_o, 0, count * nr),
                    &mut part_mut(&mut bufs.z_c, 0, nr * nr * dim),
                ),
                &mut root_theta,
            )?;

            // The coupling ⟨0|d1⟩'s tolerance, and the columns.
            let tolerance = fb_mcscf::nac::tolerance(TOLERANCE, energies[1] - energies[0]);
            let dynamic = Dynamic {
                weights: (DynamicWeights::new(BETA)?, &energies),
                gradients: part(&bufs.gradients, 0, count * nr),
                z: (
                    part(&bufs.z_o, 0, count * nr),
                    part(&bufs.z_c, 0, nr * nr * dim),
                    &root_theta,
                ),
            };
            let k = COLUMNS.len();
            let b_o: Vec<f64> = COLUMNS
                .iter()
                .flat_map(|&r| gradients[r * count..(r + 1) * count].iter().copied())
                .collect();
            let (b_c, b_theta) = (vec![0.0; k * nr * dim], vec![0.0; k * rotating]);
            let (mut l_o, mut l_c, mut l_theta) = (
                vec![0.0; k * count],
                vec![0.0; k * nr * dim],
                vec![0.0; k * rotating],
            );
            let (mut products, mut residuals) = (vec![0; k], vec![0.0; k]);
            block.solve_transposed(
                held,
                &mut *p.relaxed,
                (&b_o, &b_c, &b_theta),
                &p.diagonal,
                tolerance,
                &dynamic,
                None,
                &mut Lambda {
                    orbital: &mut l_o,
                    ci: &mut l_c,
                    theta: &mut l_theta,
                    products: &mut products,
                    residuals: &mut residuals,
                },
            )?;
            // The CP orientation's, at the Hessian's τ.
            let (mut cp_residuals, mut cp_products) = (vec![0.0; k], vec![0; k]);
            block.solve(
                held,
                &mut *p.relaxed,
                (&b_o, &b_c, &b_theta),
                &p.diagonal,
                TOLERANCE,
                Some(&dynamic),
                None,
                &mut Lambda {
                    orbital: &mut l_o,
                    ci: &mut l_c,
                    theta: &mut l_theta,
                    products: &mut cp_products,
                    residuals: &mut cp_residuals,
                },
            )?;
            // The roots' Z-vectors scaled, the ceiling's cases.
            let mut scaled = Vec::new();
            let mut at = 1.0;
            for (scale, tolerance) in SCALED {
                let by = scale / at;
                at = scale;
                for (buf, len) in [(&mut bufs.z_o, count * nr), (&mut bufs.z_c, nr * nr * dim)] {
                    let mut end = bufs.host.take().expect("the staging is home");
                    end = (held.gpu(0).stream())
                        .download(end, &part(buf, 0, len))?
                        .sync()?;
                    for v in &mut end[..len] {
                        *v *= by;
                    }
                    end = (held.gpu(0).stream())
                        .upload(&mut part_mut(buf, 0, len), end)?
                        .sync()?;
                    bufs.host = Some(end);
                }
                for v in &mut root_theta {
                    *v *= by;
                }
                let dynamic = Dynamic {
                    weights: (DynamicWeights::new(BETA)?, &energies),
                    gradients: part(&bufs.gradients, 0, count * nr),
                    z: (
                        part(&bufs.z_o, 0, count * nr),
                        part(&bufs.z_c, 0, nr * nr * dim),
                        &root_theta,
                    ),
                };
                let mut residuals = vec![0.0; k];
                let solved = block.solve_transposed(
                    held,
                    &mut *p.relaxed,
                    (&b_o, &b_c, &b_theta),
                    &p.diagonal,
                    tolerance,
                    &dynamic,
                    None,
                    &mut Lambda {
                        orbital: &mut l_o,
                        ci: &mut l_c,
                        theta: &mut l_theta,
                        products: &mut vec![0; k],
                        residuals: &mut residuals,
                    },
                );
                scaled.push(match solved {
                    Ok(_) => Ok(residuals),
                    Err(e) if e.kind == ErrorKind::Divergence => Err(e.message),
                    Err(e) => return Err(e),
                });
            }
            *got = Got {
                residuals,
                products,
                tolerance,
                cp: (cp_residuals, cp_products),
                scaled,
            };
            Ok(())
        })
    }
    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<ProbeOutput, ()>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run<ProbeOutput, ()>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// What the probe's plan found, run once for the file's tests: the host
/// results alone, the plan and its device memory dropped.
fn got() -> &'static Got {
    static GOT: OnceLock<Got> = OnceLock::new();
    GOT.get_or_init(|| water::run(Probe, ()).output(Probe).got.clone())
}

/// The transposed orientation's block solve under a coupling's gap-scaled
/// tolerance past the roots' Z-vectors.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn reaches_the_gap_scaled_bar_past_the_roots_z_vectors() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let got = got();
    assert_eq!(got.residuals.len(), COLUMNS.len());
    for ((root, residual), products) in COLUMNS.iter().zip(&got.residuals).zip(&got.products) {
        println!(
            "g_{root}: the unreduced residual {residual:.3e} after {products} products, the bar \
             {:.3e}",
            got.tolerance
        );
        assert!(
            *residual <= got.tolerance,
            "g_{root}: the unreduced residual {residual:e} is above the tolerance {:e}",
            got.tolerance
        );
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_cp_orientation_reaches_its_bar_past_the_roots_z_vectors() {
    let (residuals, products) = &got().cp;
    assert_eq!(residuals.len(), COLUMNS.len());
    for ((root, residual), products) in COLUMNS.iter().zip(residuals).zip(products) {
        println!(
            "g_{root}, A + G W′ Gᵀ: the unreduced residual {residual:.3e} after {products} \
             products, the bar {TOLERANCE:.3e}"
        );
        assert!(
            *residual <= TOLERANCE,
            "g_{root}: the CP orientation's unreduced residual {residual:e} is above the \
             tolerance {TOLERANCE:e}"
        );
    }
}

/// The unreduced residual a refusal's text names, and that the text is the
/// ceiling's, `above`.
fn refused(solved: &std::result::Result<Vec<f64>, String>, above: &str) -> f64 {
    let message = solved.as_ref().expect_err("the ceiling refuses it");
    println!("refused: {message}");
    assert!(
        message.contains(&format!("is above {above},")) && message.contains("a saddle"),
        "another refusal's text: {message}"
    );
    let (_, rest) = message
        .split_once("its unreduced residual ")
        .expect("the residual is named");
    rest.split(' ')
        .next()
        .and_then(|r| r.parse().ok())
        .expect("a number")
}

/// A pass left above the ceiling by the roots' Z-vectors is refused at the
/// default tolerance, refined at a tolerance past 1e-6, and refused there
/// too when the refinements do not reduce it.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_ceiling_refuses_what_the_refinements_do_not_reduce() {
    let [near, loose, far] = &got().scaled[..] else {
        panic!("three solves");
    };
    let first = refused(near, "1e-6");
    assert!(
        first > 2.0 * (LOOSE + 1e-6),
        "the first pass's {first:e} is not past the loose tolerance's ceiling"
    );
    let residuals = loose.as_ref().expect("the refinements reach it");
    println!("scaled by {NEAR}, at {LOOSE:e}: the unreduced residuals {residuals:?}");
    assert!(residuals.iter().all(|r| *r <= LOOSE), "{residuals:?}");
    refused(far, "1.1e-5");
}
