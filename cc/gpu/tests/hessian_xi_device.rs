//! ξ over every GPU, `fb_cc::eom::solve::Sigma::xi`, on a card (tier 4,
//! `docs/ccsd_hessian.md`, "The first-order quantities", "The bars"), at
//! the first-order harness's points (`common::harness`,
//! `ccsd_hessian_harness_reference.py`): the water with every electron
//! and the skew formaldehyde with its cores frozen, two coordinates each,
//! at the CCSD iteration's amplitudes over the rows' committed MO stores
//! (`common::ccsd`, `[ccsd] amplitude_tolerance` 1e-10 as
//! `eom_ccsd.json` records), the harness's `Bˣ` and `hˣ` the first-order
//! store and one-electron matrix, a bus of one step whose body is a
//! started sigma and its ξ at each coordinate.
//!
//! **ξ against Ω's central difference, 1e-11 of ξ's largest element**,
//! on two logical GPUs, so every path of the sigma's assembly is used.
//! At fixed t, Ω is linear in the dressed blocks' products and in F̃, and
//! F̃ is linear in h and quadratic in B, so `Ω(B + s Bˣ, h + s hˣ)` is a
//! quadratic in s whose linear coefficient, ξ, is `[Ω(+1) − Ω(−1)] / 2`
//! exactly: no step, no truncation. Ω is EOM's own forward phases at each
//! point: the dress phase at the store `B ± Bˣ` and t1, F̃ = `𝒯(F) + the
//! dress's shares` with `F = h ± hˣ + G(B ± Bˣ)`, h the store's own (its
//! Fock matrix `diag(ε)`, `common::h_mo`), then the residual phase and the
//! ladder summed on the host, `(ia|jb)` and Φ formed there. What is left
//! is rounding, `hessian_omega_device.rs`' bar.
//!
//! **ξ against the harness's dense ξ, 1e-6 of its largest element**: a
//! convention check, catching a wrong gauge, layout, sign or factor,
//! which show at 1e-3 or more; the precision is the central difference's.
//! The harness's ξ is a complex-step tangent of the dense Ω at its own B
//! and amplitudes; measured, the miss is 2.5e-9 (water) and 5.1e-9
//! (formaldehyde) of ξ's largest element, unmoved by the amplitudes at
//! 1e-12, and scaling as the harness's `store_minus_fixture` does (1.5e-11
//! and 2.5e-11), so likely the store against the harness's B, unconfirmed.
//!
//! **Two logical GPUs of one card against the plain run, 1e-12
//! relative**: σ's fixed-order sum, the right phase's bar for ξ's share,
//! both with every slab held and, for the water, at the sigma's least,
//! both slabs streamed and every phase at its narrowest. **ξ2 exactly
//! symmetric**, by the sum. Every result starts as NaN bytes.

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::use_debug,
    reason = "a test binary"
)]
#![expect(
    clippy::disallowed_macros,
    reason = "a test's own bus and host data: it builds its inputs on the plain heap and reads its results back, the harness waits"
)]
#![expect(clippy::cast_possible_truncation, reason = "test sizes are literals")]

mod common;

use std::sync::Arc;

use fb_cc::ccsd::dress::DressPhase;
use fb_cc::ccsd::hessian::dress::FirstOrderDress;
use fb_cc::ccsd::iteration::Cut;
use fb_cc::ccsd::ladder::LadderPhase;
use fb_cc::ccsd::residual::{Operands, ResidualPhase};
use fb_cc::ccsd::{OrbitalCounts, Pinned, Share, Vv};
use fb_cc::eom::solve::{Context, Phases, Sigma, Tenants, Work, tenants};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core::testing::{fast_tests, max_abs_diff};
use fb_core_gpu::budget::{Backing, Budget, Caps, Kind, Lease, Ledger, LockId, Span};
use fb_core_gpu::device::{ForkStream, GpuResources};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, GpuStreams, Held, Locks, Placement, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_core_gpu::testing::{download, ledger, upload};
use fb_core_gpu::turn_read;

/// What a run reads: the row's cut, the orbital energies, the MO store,
/// the amplitudes, each coordinate's `Bˣ` and `hˣ` (row-major), and the
/// limit the sigma's phases are cut within.
struct Case {
    cut: Cut,
    eps: Vec<f64>,
    store: [Vec<f64>; 3],
    t1: Vec<f64>,
    t2: Vec<f64>,
    points: Vec<([Vec<f64>; 3], Vec<f64>)>,
    limit: u64,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    case: Case,
    xi: Slot<Formed>,
}

impl Bus for Run {
    type Shared = Case;
    fn shared(&self) -> &Case {
        &self.case
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

/// The step's result: each coordinate's ξ, `[ξ2, ξ1]`, and the sigma's
/// phases and host buffers.
struct Formed {
    phases: Phases,
    columns: Vec<f64>,
    work: Work,
}

/// gpu0's tenants past the sigma's: ξ's column and its pinned host end.
fn gpu0(t: &mut Tenants, column: usize) -> (Span<f64>, Span<f64>) {
    (t.device.span(column), t.pinned.span(column))
}

/// A step whose body is the sigma's start and its ξ at each coordinate.
#[derive(Clone, Copy)]
struct Xi;

impl Step<Run> for Xi {
    const NAME: &'static str = "xi";
    const STREAMS: usize = 1;
    type Output = Formed;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Formed> {
        &bus.xi
    }

    fn placement(_: &Case) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(case: &Case, budget: &Budget<'_>) -> Result<Formed> {
        let c = &case.cut;
        let phases = Phases::new(c, case.limit)?;
        let mut t = tenants(c, &phases);
        let _ = gpu0(&mut t, c.column());
        for gpu in 0..budget.gpus() {
            let (device, pinned) = if gpu == 0 {
                (t.device.bytes(), t.pinned.bytes())
            } else {
                (t.device_common, t.pinned_common)
            };
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        budget.locks((0..budget.gpus()).map(LockId::Gpu));
        Ok(Formed {
            phases,
            columns: vec![f64::NAN; case.points.len() * c.column()],
            work: Work::budget(Work::lens(c, &phases), budget),
        })
    }

    fn compute(
        out: &mut Formed,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let case = view.shared();
        let (c, p) = (case.cut, out.phases);
        let column = c.column();
        let n = streams.gpus().len();
        let gpus = (0..n).map(|k| tenants(&c, &p).carve(scratch, k)).collect();
        let zero = tenants(&c, &p).carve_gpu0(scratch);
        let (xi, h) = gpu0(&mut tenants(&c, &p), column);
        let (mut xi, mut h) = (scratch.device(0, xi), Some(scratch.pinned(0, h)));
        let rings: Vec<&ForkStream> = (streams.gpus().iter())
            .map(|its: &GpuStreams| its.streams().first())
            .collect::<Option<_>>()
            .ok_or_else(|| Error::config("a ring stream a GPU"))?;
        let ctx = Context {
            cut: c,
            phases: p,
            eps: &case.eps,
            store: [&case.store[0], &case.store[1], &case.store[2]],
            t1: &case.t1,
            t2: &case.t2,
        };
        let mut sigma = Sigma::new(&ctx, gpus, zero, &mut out.work);
        sigma.start(held, &rings)?;
        for ((b, h_x), got) in case.points.iter().zip(out.columns.chunks_exact_mut(column)) {
            held.gpu(0).stream().fill(&mut xi, 0xFF)?;
            sigma.xi(held, &rings, [&b[0], &b[1], &b[2]], h_x, &mut xi)?;
            let down = held
                .gpu(0)
                .stream()
                .download(h.take().expect("home"), &xi)?;
            let formed = turn_read!(down)?;
            got.copy_from_slice(&formed[..]);
            h = Some(formed);
        }
        Ok(())
    }

    fn load(
        _: &mut Formed,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Formed,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// Each coordinate's ξ over `gpus` logical GPUs of card 0.
fn run(case: Case, gpus: usize) -> Vec<f64> {
    let devices = vec![0; gpus];
    // Not fb_core_gpu::testing::ledger: every buffer NaN-filled.
    let caps = Caps::read(&devices, &vec![None; gpus], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.clone(), true),
        locks: Locks::new(&devices),
        case,
        xi: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(Xi);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    plan.output(Xi).columns.clone()
}

/// A harness column, t1 `[i, a]` then t2, in the amplitudes' `[t2, t1]`.
fn column(x: &[f64], ov: usize) -> Vec<f64> {
    [&x[ov..], &x[..ov]].concat()
}

/// The harness row `row` at the energy case `name`, cut within `limit`:
/// the case, and the harness's ξ at each coordinate in the amplitudes'
/// layout.
fn case(row: &str, name: &str, limit: u64) -> (Case, Vec<f64>) {
    let energy = common::eom_ccsd_case(name);
    let (ended, _, (t1, t2)) = common::ccsd(row, &energy, 100);
    ended.expect("the CCSD iteration converges");
    let (harness, points) = common::harness(row);
    let n = |key: &str| harness[key].as_u64().unwrap() as usize;
    let (f, o, v) = (n("frozen"), n("n_act"), n("n_vir"));
    let cut = Cut::extents(n("n_aux"), (f, o, v)).unwrap();
    let (store, eps, _) = common::ccsd_store(row);
    let n_mo = f + o + v;
    let mut want = Vec::new();
    let mut inputs = Vec::new();
    for p in &points {
        want.extend(column(&p.xi, o * v));
        // hˣ column-major to row-major.
        let h_x = (0..n_mo * n_mo)
            .map(|at| p.h[(at % n_mo) * n_mo + at / n_mo])
            .collect();
        inputs.push((p.b.clone(), h_x));
    }
    let case = Case {
        cut,
        eps,
        store,
        t1,
        t2,
        points: inputs,
        limit,
    };
    (case, want)
}

/// The largest magnitude of `a − b`, every element of `a` finite.
fn largest(a: &[f64], b: &[f64]) -> f64 {
    assert!(a.iter().all(|x| x.is_finite()), "an element not written");
    max_abs_diff(a, b)
}

/// The store's three blocks at `B + s Bˣ`.
fn shifted_store(case: &Case, b_x: &[Vec<f64>; 3], s: f64) -> Vec<Vec<f64>> {
    (0..3)
        .map(|k| {
            (case.store[k].iter().zip(&b_x[k]))
                .map(|(b, x)| b + s * x)
                .collect()
        })
        .collect()
}

/// F = h + G at the store `at_s`, `B + s Bˣ`, and `h + s hˣ`: h the
/// store's, `diag(ε) − G(B)`; `n_mo × n_mo` row-major.
fn shifted_fock(case: &Case, at_s: [&[f64]; 3], h_x: &[f64], s: f64) -> Vec<f64> {
    let c = case.cut;
    let (q, n_occ, n) = (c.q, c.f + c.o, c.f + c.o + c.v);
    let h0 = common::h_mo(
        &case.eps,
        n_occ,
        q,
        [&case.store[0], &case.store[1], &case.store[2]],
    );
    let g = common::h_mo(&case.eps, n_occ, q, at_s);
    (0..n * n)
        .map(|k| {
            let diag = if k % (n + 1) == 0 {
                case.eps[k / (n + 1)]
            } else {
                0.0
            };
            h0[k] + s * h_x[k] + diag - g[k]
        })
        .collect()
}

/// Ω `[Ω2, Ω1]` at `case`'s t, the store `B + s Bˣ` and `h + s hˣ`
/// (the module doc), on GPU 0 of card 0.
fn omega_at(case: &Case, (b_x, h_x): (&[Vec<f64>; 3], &[f64]), s: f64) -> Vec<f64> {
    let c = case.cut;
    let (q, f, o, v) = (c.q, c.f, c.o, c.v);
    let n = f + o + v;
    let ledger = ledger(&[0]).unwrap();
    let budget = ledger.budget("test");
    let guard = GpuResources::new(0, 0);
    let gpu = guard.lock().unwrap();
    let (ring, stream) = (ForkStream::new(0), gpu.stream());
    let up = |y: &[f64]| upload(&budget, 0, stream, y).unwrap();
    let store = shifted_store(case, b_x, s);
    let at_s = [&store[0][..], &store[1][..], &store[2][..]];
    let orbitals = OrbitalCounts {
        n_frz: f,
        n_act: o,
        n_vir: v,
    };
    let phase = DressPhase::new(q, orbitals, usize::MAX).unwrap();
    let dressed = common::dress(&phase, (&budget, &gpu, &ring), at_s, &case.t1, None);
    let [oo, vo, ov, vv, shares] = &dressed[..] else {
        unreachable!()
    };
    let fock = shifted_fock(case, at_s, h_x, s);
    let mut dressed_fock = vec![f64::NAN; n * n];
    let tilde = FirstOrderDress::new(q, orbitals, usize::MAX).unwrap();
    tilde.fock(&fock, &fock, &case.t1, None, shares, &mut dressed_fock);

    let (u, g, [f_ov, fp_oo, fp_vv]) =
        common::turn_blocks((f, o, v, q), &case.t2, ov, &dressed_fock);
    let [_, f_vo, _, _] = common::fock_blocks(
        (f, o, v),
        &dressed_fock,
        &vec![0.0; o * o],
        &vec![0.0; v * v],
    );
    let residual = ResidualPhase::new(q, o, v, usize::MAX).unwrap();
    let (d_t2, d_u, d_g) = (up(&case.t2), up(&u), up(&g));
    let (d_oo, d_ov, d_vo) = (up(oo), up(ov), up(vo));
    let (d_f_ov, d_f_vo, d_fp_oo, d_fp_vv) = (up(&f_ov), up(&f_vo), up(&fp_oo), up(&fp_vv));
    let mut scratch = budget.device::<f64>(0, residual.device_len());
    let mut out = budget.device::<f64>(0, residual.out_len());
    stream.fill(&mut out, 0xFF).unwrap();
    let staging = budget.pinned::<f64>(0, residual.staging_len());
    drop(
        (residual.run_share(
            Share {
                k: 0,
                n_gpus: 1,
                gpu: &gpu,
                ring: &ring,
            },
            staging,
            Vv::Host(vv),
            &Operands {
                t2: common::whole(&d_t2),
                u: common::whole(&d_u),
                g: common::whole(&d_g),
                oo: common::whole(&d_oo),
                ov: common::whole(&d_ov),
                vo: common::whole(&d_vo),
                f_ov: common::whole(&d_f_ov),
                f_vo: common::whole(&d_f_vo),
                fp_oo: common::whole(&d_fp_oo),
                fp_vv: common::whole(&d_fp_vv),
            },
            &mut scratch,
            &mut out,
        ))
        .unwrap(),
    );
    let rows = download(&budget, 0, stream, &out).unwrap();
    let ladder = LadderPhase::new(q, o, v, usize::MAX).unwrap();
    let mut slices = vec![f64::NAN; ladder.slices_len()];
    let mut dealt = ladder.deal(1, &mut slices);
    let mut scratch = budget.device::<f64>(0, ladder.device_len());
    let staging = budget.pinned::<f64>(0, ladder.staging_len());
    let landing = budget.pinned::<f64>(0, ladder.landing_len());
    drop(
        (ladder.run_share(
            Share {
                k: 0,
                n_gpus: 1,
                gpu: &gpu,
                ring: &ring,
            },
            Pinned { staging, landing },
            Vv::Host(vv),
            &d_t2,
            &mut scratch,
            &mut dealt[0],
        ))
        .unwrap(),
    );
    drop(dealt);
    let mut lad = vec![f64::NAN; o * o * v * v];
    ladder.gather(&slices, &mut lad);
    let mut omega = vec![f64::NAN; residual.out_len()];
    residual.omega(&lad, &rows, &mut omega);
    omega
}

/// The relative 2-norm of `got − want`, every element of `got` finite.
fn relative(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    assert!(got.iter().all(|x| x.is_finite()), "an element not written");
    let diff: f64 = got.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
    let norm: f64 = want.iter().map(|b| b * b).sum();
    (diff / norm).sqrt()
}

/// Every column's ξ2 exactly symmetric, `ξ_ij^ab = ξ_ji^ba` bitwise.
fn assert_symmetric(columns: &[f64], cut: &Cut) {
    let (o, v) = (cut.o, cut.v);
    let at = |i: usize, j: usize, a: usize, b: usize| b + v * (a + v * (j + o * i));
    for xi in columns.chunks_exact(cut.column()) {
        for (i, j, a, b) in (0..o).flat_map(|i| {
            (0..o).flat_map(move |j| (0..v).flat_map(move |a| (0..v).map(move |b| (i, j, a, b))))
        }) {
            let (p, q) = (xi[at(i, j, a, b)], xi[at(j, i, b, a)]);
            assert!(
                p.to_bits() == q.to_bits(),
                "ξ2 at ({i}, {j}, {a}, {b}) {p:e} against {q:e}"
            );
        }
    }
}

/// Each row's ξ on two logical GPUs against Ω's central difference
/// within 1e-11 of ξ's largest element, and against the harness's ξ
/// within 1e-6 of it; ξ2 exactly symmetric (the module doc).
/// Slow (`docs/testing.md`, "Slow cases"): a central difference of Ω over the harness points; `xi_is_omegas_central_difference_in_its_integrals` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn xi_is_omegas_central_difference_and_the_harness_tangent() {
    if fast_tests() {
        return;
    }
    let mut misses = Vec::new();
    for (row, name) in [
        ("ccsd_h2o_ccpvdz", "h2o_ccpvdz"),
        ("ccsd_h2co_skew_ccpvdz", "h2co_ccpvdz_fc"),
    ] {
        let start = std::time::Instant::now();
        let (case, harness) = case(row, name, u64::MAX);
        let cut = case.cut;
        // Ω(s) is a quadratic in s: its linear coefficient is
        // [Ω(1) − Ω(−1)] / 2, exactly.
        let mut stencil = Vec::new();
        for (b_x, h_x) in &case.points {
            let (plus, minus) = (
                omega_at(&case, (b_x, h_x), 1.0),
                omega_at(&case, (b_x, h_x), -1.0),
            );
            stencil.extend(plus.iter().zip(&minus).map(|(p, m)| 0.5 * (p - m)));
        }
        let got = run(case, 2);
        let scale = max_abs(&stencil);
        let (exact, convention) = (
            largest(&got, &stencil) / scale,
            largest(&got, &harness) / scale,
        );
        println!(
            "{row}: ξ off Ω's central difference by {exact:.1e} and off the harness's by \
             {convention:.1e} of its largest element ({scale:.2e}); {:.1?}",
            start.elapsed()
        );
        assert_symmetric(&got, &cut);
        misses.push((row, exact, convention));
    }
    for (row, exact, convention) in misses {
        assert!(
            exact <= 1e-11,
            "{row}: off Ω's central difference by {exact:e}"
        );
        assert!(
            convention <= 1e-6,
            "{row}: off the harness's by {convention:e}"
        );
    }
}

/// Two logical GPUs against the plain run within 1e-12 relative, every
/// slab held and at the sigma's least (the module doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_logical_gpus_match_the_plain_run() {
    let (case, _) = case("ccsd_h2o_ccpvdz", "h2o_ccpvdz", u64::MAX);
    let cut = case.cut;
    let least = Phases::least(&cut);
    assert!(Phases::new(&cut, u64::MAX).unwrap().held);
    assert!(!Phases::new(&cut, least).unwrap().held);
    let again = |limit| Case {
        eps: case.eps.clone(),
        store: case.store.clone(),
        t1: case.t1.clone(),
        t2: case.t2.clone(),
        points: case.points.clone(),
        limit,
        ..case
    };
    let (two, narrow) = (run(again(u64::MAX), 2), run(again(least), 2));
    let plain = run(case, 1);
    for (got, at) in [(&two, "held"), (&narrow, "the least")] {
        let miss = relative(got, &plain);
        println!("two logical GPUs, {at}: off the plain run by {miss:.1e} relative");
        assert!(miss <= 1e-12, "{at}: {miss:e}");
        assert_symmetric(got, &cut);
    }
}
