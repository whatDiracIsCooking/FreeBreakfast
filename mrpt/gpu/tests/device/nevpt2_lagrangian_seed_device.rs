//! `fb_mrpt::nevpt2::lagrangian`'s downstream on GPU 0 (tier 4;
//! `docs/caspt2_gradient.md`, "f̄, z^c and Φ", "The Lagrangians"): the
//! Lagrangian of `E = tr(V R) + ⟨f̄, f⟩`, a functional whose own adjoint
//! leaves f̄ alone (h̄, Λ and ȳ zero), through `Tenants::inactive` and
//! `Tenants::respond` on `Spans::downstream`'s tenants, over
//! `common::nevpt2_water`'s one-root point and its SA2 one.
//!
//! f̄ is seeded over the core–core, virtual–virtual and core–virtual blocks
//! and a multiple of δ_tu over the active one, so that E is one function of
//! the active space whatever orbitals span it and the gate's active block
//! holds. The gate (six blocks of A^L under 1e-8) refuses what is not
//! stationary, and the Z-vector's residual is at `water::TOLERANCE`:
//!
//! - **One root**, V = \[1\].
//! - **An average's own f**, which the roots' rotation leaves alone at equal
//!   weights. At a diagonal V, `PairRule::Whole`: tr(V R) is stationary in
//!   the rotation too, R_01 zero, so no τ is left (under 1e-8 of the
//!   largest |ȳ|, the gate's own bar) and ζ is `2 V_01`, 0. At a V held
//!   fixed with V_01 not 0, `PairRule::WholeDivided`: τ is
//!   `2 V_01 (E_1 − E_0)`, and it takes ζ back to 0 within that bar, as
//!   R_01 is 0 at every geometry. `PairRule::Whole` at a V_01 not 0 is
//!   for a V that turns with the roots, which this functional has none of.
//! - **Root r of the average**, V one-hot: f at γ_r moves with the roots'
//!   rotation, so ζ is `−τ/(E_1 − E_0)`, `PairRule::Divided`, not 0 at an
//!   f̄ without the molecule's symmetry, and the gate reads it.
//!
//! Each call's first half is in the frame R its own f is canonical in, by
//! `caspt2::canonicalize` from the CASSCF's orbitals: C R, h and B turned
//! there, f̄ given there, and h̄ and Λ turned back after it. At a root of
//! the average R is not the CASSCF's own frame.
//!
//! **No seed against a zero one**: at a seeded h̄ and Λ, z^c, Φ, h̄, Λ and
//! ȳ are the same doubles.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use common::nevpt2_water::{self as water, Cas, EriS, Run, Sa, Shared, TOLERANCE};
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_core::dense::matmul;
use fb_core::error_handling::{Result, Status};
use fb_core::testing::{Seeded, max_abs_diff};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, Part, part};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::testing::{download_at, upload_at};
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mrpt::caspt2::{Space, canonicalize, canonicalize_scratch, fock, fock_scratch};
use fb_mrpt::integrals::{BMo, BRead};
use fb_mrpt::nevpt2::lagrangian::downstream::{Spans, Tenants};
use fb_mrpt::nevpt2::lagrangian::{
    Adjoints, CasPart, FockSeed, FockTerms, PairRule, Point, Responded, Response, Shape as Laid,
    Solved,
};

use crate::common;
use crate::common::nevpt2_water::Shape as _;

const SA2: [f64; 2] = [0.5, 0.5];
/// τ of a functional the roots' rotation leaves alone.
const INVARIANT: f64 = 1e-8;

/// The probe's own buffers on gpu0.
struct Bufs {
    h_bar: DeviceBuf<f64>,
    lambda: DeviceBuf<f64>,
    x: DeviceBuf<f64>,
    f: DeviceBuf<f64>,
    seed: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    scratch: DeviceBuf<f64>,
    /// C R, h and B in the frame R, R, and f there.
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    b: DeviceBuf<f64>,
    r: DeviceBuf<f64>,
    out: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    host: Option<PinnedBuf<f64>>,
    host_info: Option<PinnedBuf<i32>>,
}

/// One call's: its name, `respond`'s report and ζ.
type Call = (&'static str, Responded, Vec<f64>);

struct ProbeOutput {
    cas: Cas,
    sa: Sa,
    spans: [Option<Spans>; 2],
    bufs: Bufs,
    calls: Vec<Call>,
    /// The largest |Δ| of the zero seed's outputs off no seed's, a name each.
    zero: Vec<(&'static str, f64)>,
}

#[derive(Clone, Copy)]
struct Probe;

/// `len` doubles of `device` down through `staging`.
fn down(
    held: &mut Held<'_>,
    device: &impl DeviceSlice<f64>,
    staging: &mut Option<PinnedBuf<f64>>,
) -> Result<Vec<f64>> {
    let end = staging.take().expect("the staging is home");
    let (got, end) = download_at(held.gpu(0).stream(), device, (0, device.len()), end)?;
    *staging = Some(end);
    Ok(got)
}

/// `from` up into `device` through `staging`.
fn up(
    held: &mut Held<'_>,
    from: &[f64],
    device: &mut DeviceBuf<f64>,
    staging: &mut Option<PinnedBuf<f64>>,
) -> Status {
    let end = staging.take().expect("the staging is home");
    *staging = Some(upload_at(held.gpu(0).stream(), from, device, 0, end)?);
    Ok(())
}

/// The seeded f̄.
fn seeded(s: &Shared<()>) -> Vec<f64> {
    let counts = s.functional().counts;
    let (m, nc) = (s.water.n_mo, counts.core);
    let is_active = |p: usize| (nc..nc + counts.act).contains(&p);
    let v = Seeded::splitmix64(7250).symmetric(m);
    (0..m * m)
        .map(|k| match (k % m, k / m) {
            (p, q) if is_active(p) || is_active(q) => 0.3 * f64::from(u8::from(p == q)),
            _ => 0.1 * v[k],
        })
        .collect()
}

/// f at `at`'s roots and weights into `b.f`; its diagonal.
fn fock_at(
    s: &Shared<()>,
    held: &mut Held<'_>,
    at: &Point<'_>,
    b_mo: Part<'_, f64>,
    b: &mut Bufs,
) -> Result<Vec<f64>> {
    let space = Space {
        counts: s.functional().counts,
        frozen: 0,
    };
    rdm::rdm12(
        held.gpu(0),
        at.strings,
        CiLayout::Full,
        at.weights,
        &at.roots,
        &mut b.gamma,
        &mut b.gamma2,
        &mut b.scratch,
    )?;
    let gamma = down(held, &b.gamma, &mut b.host)?;
    let host = b.host.take().expect("the staging is home");
    let gpu = held.gpu(0);
    let sent = fock(
        gpu,
        &space,
        &at.h_mo,
        &b_mo,
        &gamma,
        host,
        &mut b.f,
        &mut b.scratch,
    )?;
    b.host = Some(sent.sync()?);
    let f = down(held, &b.f, &mut b.host)?;
    Ok(f.iter().step_by(s.water.n_mo + 1).copied().collect())
}

/// `at` in the frame its own f is canonical in: R, ε, and C R, h and B
/// there on gpu0 with that f, in `b`'s buffers.
fn own_frame(
    s: &Shared<()>,
    held: &mut Held<'_>,
    at: &Point<'_>,
    b_mo: Part<'_, f64>,
    b: &mut Bufs,
) -> Result<(Vec<f64>, Vec<f64>)> {
    fock_at(s, held, at, b_mo, b)?;
    let space = Space {
        counts: s.functional().counts,
        frozen: 0,
    };
    let host = b.host.take().expect("the staging is home");
    let host_info = b.host_info.take().expect("the staging is home");
    let gpu = held.gpu(0);
    gpu.stream().copy_device(&mut b.c, &at.c)?;
    let (energies, host, host_info) = canonicalize(
        gpu,
        &space,
        s.dims.n_ao,
        &b.f,
        &mut b.c,
        &mut b.r,
        &mut b.out,
        &mut b.scratch,
        &mut b.info,
        host,
        host_info,
    )?;
    (b.host, b.host_info) = (Some(host), Some(host_info));
    let r = down(held, &b.r, &mut b.host)?;
    let h = down(held, &at.h_mo, &mut b.host)?;
    up(held, &turned(&r, &h), &mut b.h, &mut b.host)?;
    let whole = down(held, &b_mo, &mut b.host)?;
    up(held, &turned(&r, &whole), &mut b.b, &mut b.host)?;
    let active = vec![0.0; space.counts.act];
    Ok((r, [energies.e_core, active, energies.e_virt].concat()))
}

/// `rᵀ x r` of each symmetric `n_mo²` slice of `x`, `[p][q][Q]`.
fn turned(r: &[f64], x: &[f64]) -> Vec<f64> {
    let (mm, q) = (r.len(), x.len() / r.len());
    let m = mm.isqrt();
    let rt: Vec<f64> = (0..mm).map(|k| r[(k % m) * m + k / m]).collect();
    let mut out = vec![0.0; x.len()];
    for l in 0..q {
        let slice: Vec<f64> = (0..mm).map(|k| x[k * q + l]).collect();
        let slice = matmul(&rt, &matmul(&slice, r, m, m, m), m, m, m);
        slice
            .iter()
            .enumerate()
            .for_each(|(k, v)| out[k * q + l] = *v);
    }
    out
}

/// Which functional a call is of, at the CASSCF's point: where f is taken
/// and what goes with it.
struct Of<'v> {
    name: &'static str,
    /// The weights f averages, the point's first root of those `column`.
    weights: &'v [f64],
    column: usize,
    v: &'v [f64],
    pairs: PairRule,
}

/// What a call runs on: the tenants, the device, the CASSCF's point and
/// B there.
struct On<'c, 'a, 'h> {
    tenants: &'c mut Tenants<'a>,
    held: &'c mut Held<'h>,
    at: Point<'c>,
    b_mo: Part<'c, f64>,
}

/// The two calls for `of`, from zero sums.
fn lagrangian(
    s: &Shared<()>,
    on: On<'_, '_, '_>,
    relaxed: &mut RelaxedHessian<'_, '_>,
    diagonal: &[f64],
    b: &mut Bufs,
    of: &Of<'_>,
) -> Result<Call> {
    let On {
        tenants,
        held,
        at,
        b_mo,
    } = on;
    let (m, n, dim) = (s.water.n_mo, at.weights.len(), s.dim());
    let own = Point {
        weights: of.weights,
        energies: &at.energies[of.column..][..of.weights.len()],
        roots: part(&at.roots, of.column * dim, of.weights.len() * dim),
        ..at
    };
    let (r, epsilon) = own_frame(s, held, &own, b_mo, b)?;
    up(held, &seeded(s), &mut b.seed, &mut b.host)?;
    {
        let stream = held.gpu(0).stream();
        stream.zero(&mut b.h_bar)?;
        stream.zero(&mut b.lambda)?;
        stream.zero(&mut tenants.lend().y)?;
    }
    let own = Point {
        c: part(&b.c, 0, b.c.len()),
        h_mo: part(&b.h, 0, m * m),
        ..own
    };
    let mut sums = Adjoints {
        h_bar: &mut b.h_bar,
        lambda: &mut b.lambda,
        x: &mut b.x,
    };
    let terms = FockTerms {
        epsilon: &epsilon,
        seed: Some(FockSeed {
            fock: part(&b.out, 0, m * m),
            bar: part(&b.seed, 0, m * m),
        }),
        column: of.column,
        weighted: false,
    };
    let read = BRead::Lent(BMo::Device(part(&b.b, 0, b.b.len())));
    let mut z_c = vec![0.0; m * m];
    let inactive = tenants.inactive(held, &own, read, &terms, &mut sums, &mut z_c)?;
    // h̄ and Λ back in the CASSCF's orbitals.
    let back: Vec<f64> = (0..m * m).map(|k| r[(k % m) * m + k / m]).collect();
    for bar in [&mut b.h_bar, &mut b.lambda] {
        let own = down(held, bar, &mut b.host)?;
        up(held, &turned(&back, &own), bar, &mut b.host)?;
    }
    let mut sums = Adjoints {
        h_bar: &mut b.h_bar,
        lambda: &mut b.lambda,
        x: &mut b.x,
    };
    let (mut z_o, mut z_ci) = (vec![0.0; s.count()], vec![0.0; n * dim]);
    let mut zeta = vec![0.0; n * (n - 1) / 2];
    let cas = CasPart {
        v: of.v,
        omega: 1.0,
        pairs: of.pairs,
        p: &[],
        column: 0,
    };
    let response = Response {
        relaxed,
        diagonal,
        tolerance: TOLERANCE,
        dynamic: None,
        start: None,
        extra: None,
    };
    let mut solved = Solved {
        inactive: &mut z_c,
        z_o: &mut z_o,
        z_c: &mut z_ci,
        theta: &mut [],
        zeta: &mut zeta,
    };
    let got = tenants.respond(held, &at, &cas, response, &mut sums, &mut solved)?;
    println!(
        "{}: Φ {:.6}, max |z^c| {:.3e}, {} products, ζ {zeta:?}, τ {:.2e}, the gate {:?}",
        of.name, inactive.phi, inactive.multipliers.max_z, got.products, got.tau, got.asymmetry
    );
    Ok((of.name, got, zeta))
}

/// `Tenants::inactive` at a seeded h̄ and Λ without a seed and with a zero
/// one, their outputs' largest differences.
fn zero_seed(s: &Shared<()>, on: On<'_, '_, '_>, b: &mut Bufs) -> Result<Vec<(&'static str, f64)>> {
    let On {
        tenants,
        held,
        at,
        b_mo,
    } = on;
    let (m, q) = (s.water.n_mo, s.dims.n_aux);
    let epsilon = fock_at(s, held, &at, b_mo, b)?;
    let mut rng = Seeded::splitmix64(7252);
    let (h_bar, row) = (rng.symmetric(m), rng.symmetric(m));
    let lambda: Vec<f64> = (0..m * m * q)
        .map(|k| row[k / q] / (1 + k % q) as f64)
        .collect();
    up(held, &vec![0.0; m * m], &mut b.seed, &mut b.host)?;
    let mut got = Vec::new();
    for seeded in [false, true] {
        up(held, &h_bar, &mut b.h_bar, &mut b.host)?;
        up(held, &lambda, &mut b.lambda, &mut b.host)?;
        held.gpu(0).stream().zero(&mut tenants.lend().y)?;
        let terms = FockTerms {
            epsilon: &epsilon,
            seed: seeded.then(|| FockSeed {
                fock: part(&b.f, 0, m * m),
                bar: part(&b.seed, 0, m * m),
            }),
            column: 0,
            weighted: false,
        };
        let mut sums = Adjoints {
            h_bar: &mut b.h_bar,
            lambda: &mut b.lambda,
            x: &mut b.x,
        };
        let mut z_c = vec![0.0; m * m];
        let read = BRead::Lent(BMo::Device(b_mo));
        let phi = tenants
            .inactive(held, &at, read, &terms, &mut sums, &mut z_c)?
            .phi;
        let y = down(held, &tenants.lend().y, &mut b.host)?;
        let h_bar = down(held, &b.h_bar, &mut b.host)?;
        let lambda = down(held, &b.lambda, &mut b.host)?;
        got.push([z_c, vec![phi], h_bar, lambda, y]);
    }
    Ok(["z^c", "Φ", "h̄", "Λ", "ȳ"]
        .into_iter()
        .zip(got[0].iter().zip(&got[1]))
        .map(|(name, (a, b))| (name, max_abs_diff(a, b)))
        .collect())
}

impl Step<Run<ProbeOutput, ()>> for Probe {
    const NAME: &'static str = "probe";
    const STREAMS: usize = 1;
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
        let f = s.functional();
        let (mm, q, a) = (f.n_mo().pow(2), f.counts.aux, f.counts.act);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let cas = Cas::new(s, budget, (&mut device, &mut pinned))?;
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &SA2)?;
        let mut spans = [None, None];
        for (roots, at) in (1..).zip(&mut spans) {
            let shape = Laid {
                method: "caspt2",
                alpha: &s.alpha,
                beta: &s.beta,
                dims: &s.dims,
                roots,
                adjoint: (0, 0),
                gate: true,
            };
            *at = Some(Spans::downstream(&mut device, &mut pinned, &f, &shape)?);
        }
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        common::lock_eri_and_every_gpu(budget);
        let space = Space {
            counts: f.counts,
            frozen: 0,
        };
        let scratch = rdm::scratch_len(a, s.dim())
            .max(fock_scratch(&space, f.n_mo()))
            .max(canonicalize_scratch(&space, s.dims.n_ao, |o| s.lwork(o))?);
        Ok(ProbeOutput {
            cas,
            sa,
            spans,
            bufs: Bufs {
                h_bar: budget.device(0, mm),
                lambda: budget.device(0, q * mm),
                x: budget.device(0, mm),
                f: budget.device(0, mm),
                seed: budget.device(0, mm),
                gamma: budget.device(0, a * a),
                gamma2: budget.device(0, a.pow(4)),
                scratch: budget.device(0, scratch),
                c: budget.device(0, s.dims.n_ao * f.n_mo()),
                h: budget.device(0, mm),
                b: budget.device(0, q * mm),
                r: budget.device(0, mm),
                out: budget.device(0, mm),
                info: budget.device::<i32>(0, 2),
                host_info: Some(budget.pinned::<i32>(0, 2)),
                host: Some(budget.pinned(0, (q * mm).max(2 * s.dim()))),
            },
            calls: Vec::new(),
            zero: Vec::new(),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, ()>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let [mut one, mut two] =
            (out.spans.each_mut()).map(|sp| sp.take().expect("laid out once").carve(lease));
        let (bufs, calls, zero) = (&mut out.bufs, &mut out.calls, &mut out.zero);
        out.cas.run(s, manager, held, lease, |held, p| {
            let at = Point {
                manager,
                dims: &s.dims,
                basis: &s.basis,
                c: p.c,
                h_ao: p.h_ao,
                h_mo: p.h_mo,
                strings: p.sets,
                roots: p.vector,
                weights: &[1.0],
                energies: &[p.energy],
            };
            let of = Of {
                name: "one root",
                weights: &[1.0],
                column: 0,
                v: &[1.0],
                pairs: PairRule::Whole,
            };
            let on = On {
                tenants: &mut one,
                held: &mut *held,
                at,
                b_mo: p.b_mo,
            };
            calls.push(lagrangian(s, on, p.relaxed, &p.diagonal, bufs, &of)?);
            let on = On {
                tenants: &mut one,
                held,
                at,
                b_mo: p.b_mo,
            };
            *zero = zero_seed(s, on, bufs)?;
            Ok(())
        })?;
        out.sa.run(s, manager, held, lease, |held, p| {
            let at = Point {
                manager,
                dims: &s.dims,
                basis: &s.basis,
                c: p.c,
                h_ao: p.h_ao,
                h_mo: p.h_mo,
                strings: p.sets,
                roots: p.roots,
                weights: p.weights,
                energies: &p.energies,
            };
            let root = |name, column, v| Of {
                name,
                weights: &[1.0],
                column,
                v,
                pairs: PairRule::Divided,
            };
            for of in [
                Of {
                    name: "the average",
                    weights: p.weights,
                    column: 0,
                    v: &[0.7, 0.0, 0.0, 0.3],
                    pairs: PairRule::Whole,
                },
                Of {
                    name: "the average at a V not diagonal",
                    weights: p.weights,
                    column: 0,
                    v: &[0.7, 0.2, 0.2, 0.3],
                    pairs: PairRule::WholeDivided,
                },
                root("root 0", 0, &[1.0, 0.0, 0.0, 0.0]),
                root("root 1", 1, &[0.0, 0.0, 0.0, 1.0]),
            ] {
                let on = On {
                    tenants: &mut two,
                    held: &mut *held,
                    at,
                    b_mo: p.b_mo,
                };
                calls.push(lagrangian(s, on, p.relaxed, &p.diagonal, bufs, &of)?);
            }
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
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_downstream_of_a_fock_seed_passes_the_gate_and_a_zero_seed_is_none() {
    let plan = water::run(Probe, ());
    let out = plan.output(Probe);
    assert_eq!(out.calls.len(), 5, "every functional ran");
    for (name, got, _) in &out.calls {
        assert!(
            got.residual <= TOLERANCE,
            "{name}: the Z-vector is at {:e}",
            got.residual
        );
        assert!(
            got.asymmetry.iter().all(|a| *a <= 1e-8),
            "{name}: the gate {:?}",
            got.asymmetry
        );
    }
    let (_, average, zeta) = &out.calls[1];
    assert!(average.tau <= INVARIANT, "τ is {:e}", average.tau);
    assert_eq!(zeta[..], [0.0], "2 V_01");
    let (name, _, zeta) = &out.calls[2];
    assert!(zeta[0].abs() <= INVARIANT, "{name}: ζ is {zeta:?}");
    for (name, _, zeta) in &out.calls[3..] {
        assert!(zeta[0].abs() > 1e-4, "{name}: ζ is {zeta:?}, no pair moved");
    }
    for (name, off) in &out.zero {
        assert_eq!(*off, 0.0, "{name} moved at a zero seed");
    }
}
