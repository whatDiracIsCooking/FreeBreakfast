//! The left sigma on a card (tier 4, `docs/eom_ccsd.md`, "The left
//! sigma", "The bars"): the frozen-core water of
//! `tests/data/eom_ccsd_terms.json` (`eom_ccsd_dense.py`), `σ = L A` at the
//! script's left probe pair (L1, L2) by the Λ phases' entries on their
//! homogeneous switch, σ1 and σ2 against the dense script's, 1e-10
//! relative.
//!
//! **The fixture** is `common`'s: the script's B, the tree's fitted
//! tensor in the JSON's orbitals, as the committed MO store
//! (`tests/data/eom_mo_store_reference.py`), the store the dress phase reads. The dressed blocks and F̃
//! are the dress at the JSON's t1 and ε, t2 the JSON's; `(ia|jb)`, u, Φ
//! and the Fock blocks are formed on the host as the `ccsd` step forms
//! them, and h is the script's, `diag(ε) − G`. σ2 is the `ccsd_lambda`
//! step's g2 at L: the ladder phase over [`LambdaPhase::exchange`]'s copy
//! of `B̃_vv` with L2 in `t2`'s place, the homogeneous [`LambdaPhase`]'s
//! rows, summed by [`ResidualPhase::omega`]; σ1 its g1, the homogeneous
//! [`DensityPhase`]'s Λ1 shares over the ladder's part of Γ̃3 at L2.
//!
//! **The bar, 1e-10 relative**, the reference's own input error: the
//! script's B is PySCF's, which the tree's B meets to 1e-10 of B's
//! largest element (`fb-steps`' `chain_device.rs`, `waters_b_matches_pyscf`), and
//! every term of `L A` is linear in L and a sum of products at most
//! bilinear in B̃, each linear in B, so it carries that error at first
//! order; its own rounding, sums of `n_aux`, `o v` and `v²` products, is
//! far under it. σ1 in full, on the 2-norm of the difference; σ2 on its
//! summary, as `common::misses` reads it. The switch's own bars,
//! `g(L) − g(0)` and zero at `L = 0`, are this crate's `tests/lambda_device.rs`'
//! and `tests/density_device.rs`'.
//!
//! **The adjoint** (`docs/eom_ccsd.md`, "The left sigma", "The bars"):
//! `⟨L, A R⟩ = ⟨L A, R⟩` at the script's probe pairs, A R by the
//! right sigma's turn over every GPU ([`fb_cc::eom::solve::Sigma`]) and
//! L A by the left sigma's ([`fb_cc::eom::left::Sigma`]), each a step of
//! a bus of two on GPU 0, the fixture's h handed to the left sigma as the
//! core Hamiltonian with the identity for the orbitals. **The bar, 1e-10
//! of `‖L‖ ‖A R‖ + ‖L A‖ ‖R‖`**: the two sides are the same sums in two
//! contraction orders, each at the tree's B, so B's own error cancels and
//! what is left is the two turns' rounding, sums of at most `n_aux`, `o v`
//! and `v²` products at ε each, over the pairing's `o v + o² v²` terms,
//! of the products' scale; the scale and not the pairing itself, since
//! the probes' pairing cancels to some 1e-3 of it.

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::use_debug,
    reason = "a test binary"
)]
#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own fixture and host arrays; it reads its results back, the harness waits"
)]
#![expect(clippy::cast_possible_truncation, reason = "test sizes are literals")]

mod common;

use std::sync::Arc;

use common::{
    case, dims, dress, flat, h_mo, left_probes, misses, probes, store, turn_blocks, whole,
};
use fb_cc::ccsd::density::{DensityPhase, LadderSources, Sources};
use fb_cc::ccsd::dress::DressPhase;
use fb_cc::ccsd::iteration::Cut;
use fb_cc::ccsd::ladder::LadderPhase;
use fb_cc::ccsd::lambda::{LambdaPhase, Operands};
use fb_cc::ccsd::residual::ResidualPhase;
use fb_cc::ccsd::{OrbitalCounts, Pinned, Share, Vv, lambda};
use fb_cc::eom::{left, solve};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Backing, Budget, Caps, Kind, Layout, Lease, Ledger, LockId, Span};
use fb_core_gpu::device::{ForkStream, GpuResources};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, GpuStreams, Held, Locks, Placement, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_core_gpu::testing::{download, ledger, upload};

/// The bar, relative.
const BAR: f64 = 1e-10;

/// The dense script's frozen-core water: σ1 and σ2 at the left probe
/// pair against the JSON's `left` `sigma1` and `sigma2` at [`BAR`].
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(clippy::too_many_lines, reason = "one fixture's inputs, in order")]
fn the_left_sigma_matches_the_dense_scripts() {
    let case = case();
    let (f, o, v, q) = dims(&case);
    let (n, len2) = (f + o + v, o * o * v * v);
    let store = store();
    let eps = flat(&case["arrays"]["eps"]["values"]);
    let t1 = flat(&case["arrays"]["t1"]["values"]);
    let t2 = flat(&case["arrays"]["t2"]);
    assert_eq!(t2.len(), len2);
    let (l1, l2) = left_probes(o, v);

    let ledger = ledger(&[0]).unwrap();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let held = gpu.lock().unwrap();
    let ring = ForkStream::new(0);
    let stream = held.stream();

    // The dress at t1, F̃, the turn's host blocks and h.
    let orbitals = OrbitalCounts {
        n_frz: f,
        n_act: o,
        n_vir: v,
    };
    let dress_phase = DressPhase::new(q, orbitals, usize::MAX).unwrap();
    let store = [&store[0][..], &store[1][..], &store[2][..]];
    let at_t = dress(&dress_phase, (&budget, &held, &ring), store, &t1, None);
    let mut fock = vec![f64::NAN; n * n];
    dress_phase.fock(&eps, &t1, &at_t[4], &mut fock);
    let (u, g, [f_ov, fp_oo, fp_vv]) = turn_blocks((f, o, v, q), &t2, &at_t[2], &fock);
    let h = h_mo(&eps, f + o, q, store);

    let up = |x: &[f64]| upload(&budget, 0, stream, x).unwrap();
    let (d_t1, d_t2, d_u, d_g) = (up(&t1), up(&t2), up(&u), up(&g));
    let (d_l1, d_l2) = (up(&l1), up(&l2));
    let (d_oo, d_ov, d_vo) = (up(&at_t[0]), up(&at_t[2]), up(&at_t[1]));
    let (d_f_ov, d_fp_oo, d_fp_vv) = (up(&f_ov), up(&fp_oo), up(&fp_vv));

    // The ladder's term over the exchanged copy, L2 in t2's place.
    let lambda = LambdaPhase::new(q, o, v, usize::MAX).unwrap().homogeneous();
    let mut exchanged = vec![f64::NAN; at_t[3].len()];
    lambda.exchange(&at_t[3], &mut exchanged);
    let ladder = {
        let phase = LadderPhase::new(q, o, v, usize::MAX).unwrap();
        let mut slices = vec![f64::NAN; phase.slices_len()];
        let mut dealt = phase.deal(1, &mut slices);
        let mut scratch = budget.device::<f64>(0, phase.device_len());
        stream.fill(&mut scratch, 0xFF).unwrap();
        let staging = budget.pinned::<f64>(0, phase.staging_len());
        let landing = budget.pinned::<f64>(0, phase.landing_len());
        let buffers = (phase.run_share(
            Share {
                k: 0,
                n_gpus: 1,
                gpu: &held,
                ring: &ring,
            },
            Pinned { staging, landing },
            Vv::Host(&exchanged),
            &d_l2,
            &mut scratch,
            &mut dealt[0],
        ))
        .unwrap();
        drop(buffers);
        drop(dealt);
        let mut ladder = vec![f64::NAN; len2];
        phase.gather(&slices, &mut ladder);
        ladder
    };

    // The homogeneous Λ phase's rows of Ŝ^Λ.
    let mut scratch = budget.device::<f64>(0, lambda.device_len());
    let mut out = budget.device::<f64>(0, lambda.out_len());
    stream.fill(&mut scratch, 0xFF).unwrap();
    stream.fill(&mut out, 0xFF).unwrap();
    let staging = budget.pinned::<f64>(0, lambda.staging_len());
    let staging = (lambda.run_share(
        Share {
            k: 0,
            n_gpus: 1,
            gpu: &held,
            ring: &ring,
        },
        staging,
        &Operands {
            t2: whole(&d_t2),
            u: whole(&d_u),
            l1: whole(&d_l1),
            l2: whole(&d_l2),
            g: whole(&d_g),
            oo: whole(&d_oo),
            ov: whole(&d_ov),
            vo: whole(&d_vo),
            f_ov: whole(&d_f_ov),
            fp_oo: whole(&d_fp_oo),
            fp_vv: whole(&d_fp_vv),
            vv: &at_t[3],
        },
        &mut scratch,
        &mut out,
    ))
    .unwrap();
    drop(staging);
    let rows = download(&budget, 0, stream, &out).unwrap();

    // The homogeneous density phase's g1: the ladder's part of Γ̃3 at L2,
    // then Λ1's shares.
    let density = DensityPhase::new(q, f, o, v, usize::MAX)
        .unwrap()
        .homogeneous();
    let mut scratch = budget.device::<f64>(0, density.device_len());
    stream.fill(&mut scratch, 0xFF).unwrap();
    let staging = budget.pinned::<f64>(0, density.staging_len());
    let landing = budget.pinned::<f64>(0, density.landing_len());
    let mut lad = vec![f64::NAN; q * v * v];
    let (staging, landing) = {
        let mut dealt = density.deal_ladder(1, &mut lad);
        (density.run_ladder_share(
            Share {
                k: 0,
                n_gpus: 1,
                gpu: &held,
                ring: &ring,
            },
            Pinned { staging, landing },
            LadderSources {
                b_vv: &at_t[3],
                t2: whole(&d_t2),
                l2: whole(&d_l2),
            },
            &mut scratch,
            &mut dealt[0],
        ))
        .unwrap()
    };
    let mut shares = vec![f64::NAN; density.batch_tasks() * o * v];
    {
        let mut dealt = density.deal_lambda(1, &mut shares);
        let ends = (density.run_lambda_share(
            Share {
                k: 0,
                n_gpus: 1,
                gpu: &held,
                ring: &ring,
            },
            Pinned { staging, landing },
            Sources {
                store,
                lad: &lad,
                t1: whole(&d_t1),
                t2: whole(&d_t2),
                l1: whole(&d_l1),
                l2: whole(&d_l2),
            },
            &h,
            &mut scratch,
            &mut dealt[0],
        ))
        .unwrap();
        drop(ends);
    }
    let mut g1 = vec![f64::NAN; o * v];
    density.gather_lambda(&shares, &mut g1);

    // σ = g at L: t̄^lad + Ŝ^Λ + P Ŝ^Λ, g1 beside it.
    let mut gathered = vec![f64::NAN; lambda.out_len()];
    lambda.gather(&[&rows[..]], &mut gathered);
    gathered[len2..].copy_from_slice(&g1);
    let residual = ResidualPhase::new(q, o, v, usize::MAX).unwrap();
    let mut sigma = vec![f64::NAN; residual.out_len()];
    residual.omega(&ladder, &gathered, &mut sigma);
    let (sigma2, sigma1) = sigma.split_at(len2);

    let left = &case["arrays"]["at_probes"]["left"];
    let want = flat(&left["sigma1"]["values"]);
    let diff: f64 = (sigma1.iter().zip(&want))
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    let norm: f64 = want.iter().map(|b| b * b).sum();
    let miss1 = (diff / norm).sqrt();
    let misses2 = misses(sigma2, &left["sigma2"]);
    println!(
        "σ1: {miss1:.1e} relative; σ2: norm, largest, probe off by {:.1e} {:.1e} {:.1e} relative",
        misses2[0], misses2[1], misses2[2]
    );
    assert!(miss1 <= BAR, "σ1: {miss1:e}");
    let worst = misses2.iter().fold(0.0, |m: f64, x| m.max(*x));
    assert!(worst <= BAR, "σ2: {worst:e}");
}

/// The adjoint's bar, of `‖L‖ ‖A R‖ + ‖L A‖ ‖R‖`.
const ADJOINT: f64 = 1e-10;

/// What both sigmas read: the cut, the MO store, the orbital energies,
/// the amplitudes, h in the orbitals and the probe pairs, each `[X2, X1]`.
struct Fixture {
    cut: Cut,
    eps: Vec<f64>,
    store: [Vec<f64>; 3],
    t1: Vec<f64>,
    t2: Vec<f64>,
    h: Vec<f64>,
    r: Vec<f64>,
    l: Vec<f64>,
}

struct Pair {
    ledger: Ledger,
    locks: Locks,
    fixture: Fixture,
    right: Slot<Applied<solve::Work>>,
    left: Slot<Applied<lambda::Work>>,
}

impl Bus for Pair {
    type Shared = Fixture;
    fn shared(&self) -> &Fixture {
        &self.fixture
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

/// A sigma's result on the host and its turn's host buffers.
struct Applied<W> {
    sigma: Vec<f64>,
    work: W,
}

/// The ring stream of each GPU of `streams`.
fn rings_of(streams: &StepStreams) -> Result<Vec<&ForkStream>> {
    (streams.gpus().iter())
        .map(|its: &GpuStreams| its.streams().first())
        .collect::<Option<_>>()
        .ok_or_else(|| Error::config("a sigma has a ring stream a GPU"))
}

/// Beside a sigma's tenants on gpu0: the vector in and σ out, `n` each,
/// h and the orbitals, `m` each, and one pinned host end for them all.
fn extra(device: &mut Layout, pinned: &mut Layout, n: usize, m: usize) -> [Span<f64>; 5] {
    [
        device.span(n),
        device.span(n),
        device.span(m),
        device.span(m),
        pinned.span(n.max(m)),
    ]
}

/// The right sigma's phases at the widest cut.
fn right_phases(c: &Cut) -> solve::Phases {
    solve::Phases::new(c, u64::MAX).unwrap()
}

/// The left sigma's phases at the widest cut.
fn left_phases(c: &Cut) -> lambda::Phases {
    left::homogeneous(c, u64::MAX).unwrap()
}

/// `n_mo²`.
fn mo2(c: &Cut) -> usize {
    (c.f + c.o + c.v).pow(2)
}

/// The right sigma's layout with [`extra`]'s after it.
fn right_layout(c: &Cut) -> (solve::Tenants, [Span<f64>; 5]) {
    let mut t = solve::tenants(c, &right_phases(c));
    let x = extra(&mut t.device, &mut t.pinned, c.column(), mo2(c));
    (t, x)
}

/// The left sigma's layout with [`extra`]'s after it.
fn left_layout(c: &Cut) -> (lambda::Tenants, [Span<f64>; 5]) {
    let mut t = lambda::layout_of(c, &left_phases(c), 0);
    let x = extra(&mut t.device, &mut t.pinned, c.column(), mo2(c));
    (t, x)
}

/// `A R` at the probe R.
#[derive(Clone, Copy)]
struct Right;

/// `L A` at the probe L.
#[derive(Clone, Copy)]
struct Left;

impl Step<Pair> for Right {
    const NAME: &'static str = "right sigma";
    const STREAMS: usize = 1;
    type Output = Applied<solve::Work>;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Pair) -> &Slot<Self::Output> {
        &bus.right
    }

    fn placement(_: &Fixture) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(f: &Fixture, budget: &Budget<'_>) -> Result<Self::Output> {
        let (t, _) = right_layout(&f.cut);
        budget.scratch(0, Kind::Device, t.device.bytes());
        budget.scratch(0, Kind::Pinned, t.pinned.bytes());
        budget.locks([LockId::Gpu(0)]);
        let p = right_phases(&f.cut);
        Ok(Applied {
            sigma: Vec::new(),
            work: solve::Work::budget(solve::Work::lens(&f.cut, &p), budget),
        })
    }

    fn compute(
        out: &mut Self::Output,
        view: &View<'_, Pair, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let f = view.shared();
        let (c, p) = (f.cut, right_phases(&f.cut));
        let (_, [x, s, _, _, host]) = right_layout(&c);
        let (mut x, mut s) = (scratch.device(0, x), scratch.device(0, s));
        let mut host = scratch.pinned(0, host);
        host[..f.r.len()].copy_from_slice(&f.r);
        let host = held.gpu(0).stream().upload(&mut x, host)?.sync()?;
        let gpus = vec![solve::tenants(&c, &p).carve(scratch, 0)];
        let zero = solve::tenants(&c, &p).carve_gpu0(scratch);
        let ctx = solve::Context {
            cut: c,
            phases: p,
            eps: &f.eps,
            store: [&f.store[0], &f.store[1], &f.store[2]],
            t1: &f.t1,
            t2: &f.t2,
        };
        let rings = rings_of(streams)?;
        let mut sigma = solve::Sigma::new(&ctx, gpus, zero, &mut out.work);
        sigma.start(held, &rings)?;
        sigma.apply(held, &rings, &x, &mut s)?;
        let host = held.gpu(0).stream().download(host, &s)?.sync()?;
        out.sigma = host[..c.column()].to_vec();
        Ok(())
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Pair, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Self::Output,
        _: &View<'_, Pair, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

impl Step<Pair> for Left {
    const NAME: &'static str = "left sigma";
    const STREAMS: usize = 1;
    type Output = Applied<lambda::Work>;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Pair) -> &Slot<Self::Output> {
        &bus.left
    }

    fn placement(_: &Fixture) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(f: &Fixture, budget: &Budget<'_>) -> Result<Self::Output> {
        let (t, _) = left_layout(&f.cut);
        budget.scratch(0, Kind::Device, t.device.bytes());
        budget.scratch(0, Kind::Pinned, t.pinned.bytes());
        budget.locks([LockId::Gpu(0)]);
        let p = left_phases(&f.cut);
        Ok(Applied {
            sigma: Vec::new(),
            work: lambda::Work::budget(lambda::Work::lens(&f.cut, &p), budget),
        })
    }

    fn compute(
        out: &mut Self::Output,
        view: &View<'_, Pair, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let f = view.shared();
        let (c, p) = (f.cut, left_phases(&f.cut));
        let (n, m) = (c.column(), mo2(&c));
        let (_, [x, s, core, orbitals, host]) = left_layout(&c);
        let (mut x, mut s) = (scratch.device(0, x), scratch.device(0, s));
        let (mut core, mut orbitals) = (scratch.device(0, core), scratch.device(0, orbitals));
        let mut host = scratch.pinned(0, host);
        let stream = held.gpu(0).stream();
        host[..n].copy_from_slice(&f.l);
        let mut host = stream.upload(&mut x, host)?.sync()?;
        // h is symmetric, so its row-major layout is the column-major one.
        host[..m].copy_from_slice(&f.h);
        let mut host = stream.upload(&mut core, host)?.sync()?;
        let mo = c.f + c.o + c.v;
        host[..m].fill(0.0);
        (0..mo).for_each(|p| host[p * (mo + 1)] = 1.0);
        let host = stream.upload(&mut orbitals, host)?.sync()?;
        let on = vec![lambda::gpu_of(scratch, 0, left_layout(&c).0)];
        let zero = lambda::gpu0_of(scratch, left_layout(&c).0);
        let ctx = left::Context {
            cut: c,
            phases: p,
            eps: &f.eps,
            store: [&f.store[0], &f.store[1], &f.store[2]],
            t1: &f.t1,
            t2: &f.t2,
        };
        let rings = rings_of(streams)?;
        let mut sigma = left::Sigma::new(&ctx, on, zero, &mut out.work);
        sigma.start(held, &rings, &core, &orbitals)?;
        sigma.apply(held, &rings, &x, &mut s)?;
        let host = held.gpu(0).stream().download(host, &s)?.sync()?;
        out.sigma = host[..n].to_vec();
        Ok(())
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Pair, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Self::Output,
        _: &View<'_, Pair, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The dense script's frozen-core water: `⟨L, A R⟩` by the right sigma's
/// turn against `⟨L A, R⟩` by the left sigma's, at the script's probe
/// pairs, to [`ADJOINT`] of the scale.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_two_sigmas_are_one_jacobian() {
    let case = case();
    let (f, o, v, q) = dims(&case);
    let store = store();
    let eps = flat(&case["arrays"]["eps"]["values"]);
    let h = h_mo(&eps, f + o, q, [&store[0], &store[1], &store[2]]);
    let column = |(x1, x2): (Vec<f64>, Vec<f64>)| [x2, x1].concat();
    let fixture = Fixture {
        cut: Cut::extents(q, (f, o, v)).unwrap(),
        t1: flat(&case["arrays"]["t1"]["values"]),
        t2: flat(&case["arrays"]["t2"]),
        eps,
        store,
        h,
        r: column(probes(o, v)),
        l: column(left_probes(o, v)),
    };
    let devices = [0];
    // Not fb_core_gpu::testing::ledger: every buffer NaN-filled.
    let caps = Caps::read(&devices, &[None], None, Backing::Real).unwrap();
    let bus = Arc::new(Pair {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), true),
        locks: Locks::new(&devices),
        fixture,
        right: Slot::new(),
        left: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(Right);
    dag.add(Left);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let (ar, la) = (&plan.output(Right).sigma, &plan.output(Left).sigma);
    let fx = plan.bus().shared();
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
    let norm = |x: &[f64]| dot(x, x).sqrt();
    let (lar, lar_t) = (dot(&fx.l, ar), dot(la, &fx.r));
    let scale = norm(&fx.l) * norm(ar) + norm(la) * norm(&fx.r);
    let miss = (lar - lar_t).abs() / scale;
    println!("⟨L, A R⟩ {lar:.15e}, ⟨L A, R⟩ {lar_t:.15e}: {miss:.1e} of the scale {scale:.3e}");
    assert!(miss <= ADJOINT, "{miss:e}");
}
