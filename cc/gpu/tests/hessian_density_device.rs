//! The first-order densities, `fb_cc::ccsd::hessian::density`, on a card
//! (tier 4, `docs/ccsd_hessian.md`, "The first-order quantities"), at
//! seeded B, t, λ, the ladder's rows and a seeded perturbation: nothing
//! here relies on stationarity.
//!
//! **The tangent in t, 1e-9 relative**, against Richardson's central
//! difference (h = 1e-3, 2e-3) of [`DensityPhase::run_share`]'s D and Γ3
//! along `(t1^x, t2^x)` at fixed B, λ and ladder rows. The densities are
//! polynomials in t of degree past two, so the stencil leaves `h⁴` of
//! their fifth derivative; rounding, `ε / h` of the result, is under it.
//! The ladder's first-order rows enter before the undressing: the tangent
//! at seeded `lad_x` less it at zero is the plain phase at B = 0 with
//! `lad_x` as its ladder rows, `sym(xᵀ lad_x yᵀ)`, within 1e-12.
//!
//! **The blocks' family, 1e-11 relative**: `Γ3_rel[X]`, the plain phase
//! over X's blocks with no ladder rows and `relaxation::separable` over
//! them, against the plain central difference (h = 1e-3) of `Γ3 + Γ3z`
//! along X at fixed t, λ and ladder rows, exact but for rounding since
//! both are linear in B.
//!
//! **The ladder's first-order rows, 1e-11 relative**:
//! [`DensityPhase::run_ladder_x_share`] against the central difference of
//! [`DensityPhase::run_ladder_share`] `L` along `(B̃^(x)_vv, t2^x)`, taken
//! at its exact value: `L` is bilinear in `B̃_vv` and t2, so the difference
//! at any h is `L(B̃^(x)_vv, t2) + L(B̃_vv, t2^x)`, two plain runs, with no
//! step's rounding. Without the tangent half, the ladder at the
//! first-order block, within 1e-14. **With them, the whole first-order
//! densities, 1e-9 relative**: `Σ h D^(x) + ½ Σ Γ3^(x) B`, the ladder's
//! rows at `B̃_vv`'s tangent in `t1^x`, against Richardson's central
//! difference of `Σ h D + ½ Σ Γ3 B` along `t^x` at fixed B, the ladder's
//! rows recomputed at each point, the tangent's bar.
//!
//! **Placements, 1e-12 relative**: the narrowest batch, one aux row, on
//! one GPU and over two logical GPUs of one card, and the widest over
//! two, against the widest on one: a deal changes no task's arithmetic,
//! and a batch only the gemms' shapes; the ladder's first-order rows the
//! same over its narrowest and widest row blocks. Every scratch and result
//! starts as NaN bytes.

#![expect(clippy::unwrap_used, clippy::print_stderr, reason = "a test binary")]
#![expect(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

use fb_cc::ccsd::density::{DensityPhase, LadderSources, LadderTerm, Sources};
use fb_cc::ccsd::hessian::density::{AlongT, Tangent};
use fb_cc::ccsd::relaxation::separable;
use fb_cc::ccsd::{Pinned, Share};
use fb_core::testing::fd::extrapolated;
use fb_core::testing::{Seeded, relative_diff};
use fb_core_gpu::budget::{Budget, DeviceBuf, Ledger};
use fb_core_gpu::device::{DeviceSlice, ForkStream, GpuResources, Stream, part};
use fb_core_gpu::flow::fan_out;
use fb_core_gpu::testing::ledger;

/// 14 auxiliary functions, one frozen and three active occupied orbitals
/// and five virtuals: every block of Γ3 has a frozen row.
const DIMS: Dims = Dims {
    q: 14,
    f: 1,
    o: 3,
    v: 5,
};

#[derive(Clone, Copy)]
struct Dims {
    q: usize,
    f: usize,
    o: usize,
    v: usize,
}

impl Dims {
    fn no(&self) -> usize {
        self.f + self.o
    }
    fn n(&self) -> usize {
        self.no() + self.v
    }
}

/// The seeded operands: B and X, `n_aux × n_mo × n_mo` symmetric in their
/// orbitals; t, λ and the perturbation `t^x` at a tenth, t2, λ2 and `t2^x`
/// with the pair symmetry; the ladder's rows and first-order rows; and
/// Dz's frozen-active and virtual-occupied blocks.
struct Inputs {
    b: Vec<f64>,
    x_b: Vec<f64>,
    t1: Vec<f64>,
    t2: Vec<f64>,
    l1: Vec<f64>,
    l2: Vec<f64>,
    t1x: Vec<f64>,
    t2x: Vec<f64>,
    lad: Vec<f64>,
    lad_x: Vec<f64>,
    x: Vec<f64>,
    z: Vec<f64>,
}

fn inputs(dims: Dims, seed: u64) -> Inputs {
    let (q, f, o, v, n) = (dims.q, dims.f, dims.o, dims.v, dims.n());
    let mut rng = Seeded::splitmix64(seed);
    let mut rows = || {
        let mut b = vec![0.0; q * n * n];
        for qq in 0..q {
            for p in 0..n {
                for r in 0..=p {
                    let x = rng.next_f64();
                    b[(qq * n + p) * n + r] = x;
                    b[(qq * n + r) * n + p] = x;
                }
            }
        }
        b
    };
    let (b, x_b) = (rows(), rows());
    let mut seeded =
        |len: usize, scale: f64| -> Vec<f64> { (0..len).map(|_| scale * rng.next_f64()).collect() };
    let pair = |t: Vec<f64>| -> Vec<f64> {
        let mut out = t.clone();
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        let at = ((i * o + j) * v + a) * v + b;
                        let swap = ((j * o + i) * v + b) * v + a;
                        out[at] = 0.5 * (t[at] + t[swap]);
                    }
                }
            }
        }
        out
    };
    let (ov, oovv) = (o * v, o * o * v * v);
    Inputs {
        b,
        x_b,
        t1: seeded(ov, 0.1),
        t2: pair(seeded(oovv, 0.1)),
        l1: seeded(ov, 0.1),
        l2: pair(seeded(oovv, 0.1)),
        t1x: seeded(ov, 0.1),
        t2x: pair(seeded(oovv, 0.1)),
        lad: seeded(q * v * v, 1.0),
        lad_x: seeded(q * v * v, 1.0),
        x: seeded(f * o, 0.1),
        z: seeded(v * (f + o), 0.1),
    }
}

/// Dense rows packed as the MO store's three blocks.
fn store(dims: Dims, b: &[f64]) -> [Vec<f64>; 3] {
    let (no, v, n) = (dims.no(), dims.v, dims.n());
    let at = |qq: usize, p: usize, r: usize| b[(qq * n + p) * n + r];
    let (mut oo, mut vo, mut vv) = (Vec::new(), Vec::new(), Vec::new());
    for qq in 0..dims.q {
        for i in 0..no {
            for j in 0..=i {
                oo.push(at(qq, i, j));
            }
        }
        for i in 0..no {
            for a in 0..v {
                vo.push(at(qq, no + a, i));
            }
        }
        for a in 0..v {
            for c in 0..=a {
                vv.push(at(qq, no + a, no + c));
            }
        }
    }
    [oo, vo, vv]
}

/// `a + s b`.
fn axpy(a: &[f64], s: f64, b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + s * y).collect()
}

/// The largest gap of `got` from `want` over `want`'s largest element,
/// every element finite, held under `bar`.
fn within(what: &str, got: &[f64], want: &[f64], bar: f64) -> f64 {
    assert_eq!(got.len(), want.len(), "{what}");
    assert!(
        got.iter().all(|g| g.is_finite()),
        "{what}: an element is not finite"
    );
    let rel = relative_diff(got, want);
    assert!(rel <= bar, "{what}: {rel:e} relative, past the bar {bar:e}");
    eprintln!("{what}: {rel:e} relative, the bar {bar:e}");
    rel
}

// ---- The device runs ------------------------------------------------------

/// `values` on GPU `gpu`'s device, through `stream`, synced.
// Not fb_core_gpu::testing::upload: an empty slice still gets one element.
fn device_on(budget: &Budget<'_>, gpu: usize, stream: &Stream, values: &[f64]) -> DeviceBuf<f64> {
    let mut buf = budget.device::<f64>(gpu, values.len().max(1));
    let mut staged = budget.pinned::<f64>(gpu, values.len().max(1));
    staged[..values.len()].copy_from_slice(values);
    drop(stream.upload(&mut buf, staged).unwrap().sync().unwrap());
    buf
}

/// The ledger over two logical GPUs of card 0, and their guards, the
/// libraries checked.
fn two_gpus() -> (Ledger, [std::sync::Mutex<GpuResources>; 2]) {
    fb_core_gpu::check_library().unwrap();
    fb_cc::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let ledger = ledger(&[0, 0]).unwrap();
    (ledger, [GpuResources::new(0, 0), GpuResources::new(1, 0)])
}

/// What a run of either phase brings down: D, or its tangent, and Γ3, or
/// its tangent, in aux rows.
struct Run {
    d: Vec<f64>,
    g3: Vec<f64>,
}

/// The amplitudes a run reads: t1, t2, λ1, λ2, t1^x, t2^x.
type Amplitudes<'a> = [&'a [f64]; 6];

/// The phase or the tangent over the first `gpus` of `held`, every device
/// and pinned buffer and every host result NaN first. `tangent` none runs
/// [`DensityPhase::run_share`] over `b`'s blocks and `lad`; otherwise
/// [`Tangent::run_share`] with `lad_x` too.
#[expect(clippy::too_many_arguments, reason = "a run's operands")]
fn run(
    budget: &Budget<'_>,
    held: &mut [std::sync::MutexGuard<'_, GpuResources>],
    gpus: usize,
    dims: Dims,
    phase: Result<&DensityPhase, &Tangent>,
    b: &[f64],
    (lad, lad_x): (&[f64], &[f64]),
    amps: Amplitudes<'_>,
) -> Run {
    let (q, n) = (dims.q, dims.n());
    let store = store(dims, b);
    let store = [&store[0][..], &store[1][..], &store[2][..]];
    let (device_len, staging_len, landing_len) = match phase {
        Ok(p) => (p.device_len(), p.staging_len(), p.landing_len()),
        Err(t) => (t.device_len(), t.staging_len(), t.landing_len()),
    };
    let mut d = vec![f64::NAN; n * n];
    let mut g3 = vec![f64::NAN; q * n * n];
    let dealt = match phase {
        Ok(p) => p.deal_batches(gpus, &mut g3),
        Err(t) => t.deal_batches(gpus, &mut g3),
    };
    let mut d_end = Some(&mut d[..]);
    let work: Vec<_> = (held.iter_mut().take(gpus).zip(dealt).enumerate())
        .map(|(k, (held, tasks))| {
            let held = &mut **held;
            let mut scratch = budget.device::<f64>(k, device_len);
            held.stream().fill(&mut scratch, 0xFF).unwrap();
            let mut staging = budget.pinned::<f64>(k, staging_len);
            let mut landing = budget.pinned::<f64>(k, landing_len);
            staging.fill(f64::NAN);
            landing.fill(f64::NAN);
            let up: Vec<_> = (amps.iter())
                .map(|a| device_on(budget, k, held.stream(), a))
                .collect();
            let d = if k == 0 { d_end.take() } else { None };
            (k, held, (scratch, staging, landing), up, d, tasks)
        })
        .collect();
    fan_out(
        work,
        |(k, held, (mut scratch, staging, landing), up, d, mut tasks)| {
            let ring = ForkStream::new(0);
            let ends = match phase {
                Ok(p) => p.run_share(
                    Share {
                        k,
                        n_gpus: gpus,
                        gpu: held,
                        ring: &ring,
                    },
                    Pinned { staging, landing },
                    Sources {
                        store,
                        lad,
                        t1: part(&up[0], 0, up[0].len()),
                        t2: part(&up[1], 0, up[1].len()),
                        l1: part(&up[2], 0, up[2].len()),
                        l2: part(&up[3], 0, up[3].len()),
                    },
                    &mut scratch,
                    d,
                    &mut tasks,
                )?,
                Err(t) => t.run_share(
                    Share {
                        k,
                        n_gpus: gpus,
                        gpu: held,
                        ring: &ring,
                    },
                    Pinned { staging, landing },
                    AlongT {
                        from: Sources {
                            store,
                            lad,
                            t1: part(&up[0], 0, up[0].len()),
                            t2: part(&up[1], 0, up[1].len()),
                            l1: part(&up[2], 0, up[2].len()),
                            l2: part(&up[3], 0, up[3].len()),
                        },
                        lad_x,
                        t1x: part(&up[4], 0, up[4].len()),
                        t2x: part(&up[5], 0, up[5].len()),
                    },
                    &mut scratch,
                    d,
                    &mut tasks,
                )?,
            };
            drop(ends);
            Ok(())
        },
    )
    .unwrap();
    Run { d, g3 }
}

/// `B̃_vv` in its host layout, `B̃_Q,ac = B_Q,ac − Σ_k t_k^a B_Q,kc` at
/// `Q + n_aux (c + n_vir a)`; with `plain` false its second term alone,
/// the dressing's tangent along `t1` at fixed B.
fn dressed_vv(dims: Dims, b: &[f64], t1: &[f64], plain: bool) -> Vec<f64> {
    let (q, f, o, v, no, n) = (dims.q, dims.f, dims.o, dims.v, dims.no(), dims.n());
    let mut out = vec![0.0; q * v * v];
    for qq in 0..q {
        let at = |p: usize, r: usize| b[(qq * n + p) * n + r];
        for a in 0..v {
            for c in 0..v {
                let base = if plain { at(no + a, no + c) } else { 0.0 };
                let sum: f64 = (0..o).map(|k| t1[a + v * k] * at(f + k, no + c)).sum();
                out[qq + q * (c + v * a)] = base - sum;
            }
        }
    }
    out
}

/// The ladder's rows over the first `gpus` of `held`, every device and
/// pinned buffer and every host result NaN first: `x` none runs
/// [`DensityPhase::run_ladder_share`] at `b_vv`, otherwise
/// [`DensityPhase::run_ladder_x_share`] at `b_vv` as the first-order block
/// with `x`'s `(B̃_vv, t2^x)` as its tangent half where given.
#[expect(clippy::too_many_arguments, reason = "a run's operands")]
fn ladder(
    budget: &Budget<'_>,
    held: &mut [std::sync::MutexGuard<'_, GpuResources>],
    gpus: usize,
    dims: Dims,
    phase: &DensityPhase,
    b_vv: &[f64],
    x: Option<Option<(&[f64], &[f64])>>,
    (t2, l2): (&[f64], &[f64]),
) -> Vec<f64> {
    let mut lad = vec![f64::NAN; dims.q * dims.v * dims.v];
    let dealt = phase.deal_ladder(gpus, &mut lad);
    let t2x = x.flatten().map_or(&[][..], |(_, t2x)| t2x);
    let work: Vec<_> = (held.iter_mut().take(gpus).zip(dealt).enumerate())
        .map(|(k, (held, tasks))| {
            let held = &mut **held;
            let mut scratch = budget.device::<f64>(k, phase.device_len());
            held.stream().fill(&mut scratch, 0xFF).unwrap();
            let mut staging = budget.pinned::<f64>(k, phase.staging_len());
            let mut landing = budget.pinned::<f64>(k, phase.landing_len());
            staging.fill(f64::NAN);
            landing.fill(f64::NAN);
            let up: Vec<_> = ([t2, l2, t2x].iter())
                .map(|a| device_on(budget, k, held.stream(), a))
                .collect();
            (k, held, (scratch, staging, landing), up, tasks)
        })
        .collect();
    fan_out(
        work,
        |(k, held, (mut scratch, staging, landing), up, mut tasks)| {
            let ring = ForkStream::new(0);
            let ends = match x {
                None => phase.run_ladder_share(
                    Share {
                        k,
                        n_gpus: gpus,
                        gpu: held,
                        ring: &ring,
                    },
                    Pinned { staging, landing },
                    LadderSources {
                        b_vv,
                        t2: part(&up[0], 0, up[0].len()),
                        l2: part(&up[1], 0, up[1].len()),
                    },
                    &mut scratch,
                    &mut tasks,
                )?,
                Some(tangent) => phase.run_ladder_x_share(
                    Share {
                        k,
                        n_gpus: gpus,
                        gpu: held,
                        ring: &ring,
                    },
                    Pinned { staging, landing },
                    LadderSources {
                        b_vv,
                        t2: part(&up[0], 0, up[0].len()),
                        l2: part(&up[1], 0, up[1].len()),
                    },
                    tangent.map(|(b, t2x)| LadderTerm {
                        b_vv: b,
                        t2: part(&up[2], 0, t2x.len()),
                    }),
                    &mut scratch,
                    &mut tasks,
                )?,
            };
            drop(ends);
            Ok(())
        },
    )
    .unwrap();
    lad
}

/// The ladder's first-order rows against the plain ladder's product rule,
/// `L(B̃^(x)_vv, t2) + L(B̃_vv, t2^x)`, and without the tangent half against
/// the ladder at the first-order block. The widest runs on one GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_ladders_first_order_rows_are_the_plain_ladders_product_rule() {
    let dims = DIMS;
    let (q, f, o, v) = (dims.q, dims.f, dims.o, dims.v);
    let inp = inputs(dims, 4908);
    let (ledger, gpus) = two_gpus();
    let budget = ledger.budget("test");
    let mut held: Vec<_> = gpus[..1].iter().map(|g| g.lock().unwrap()).collect();
    let phase = DensityPhase::new(q, f, o, v, usize::MAX).unwrap();
    // The seeded ladder rows stand in for B̃_vv and its first order.
    let (b_vv, b_vv_x) = (&inp.lad[..], &inp.lad_x[..]);
    let amps = (&inp.t2[..], &inp.l2[..]);
    let in_b = ladder(&budget, &mut held[..], 1, dims, &phase, b_vv_x, None, amps);
    let in_t = (&inp.t2x[..], &inp.l2[..]);
    let in_t = ladder(&budget, &mut held[..], 1, dims, &phase, b_vv, None, in_t);
    let want: Vec<f64> = in_b.iter().zip(&in_t).map(|(a, b)| a + b).collect();
    let tangent = Some((b_vv, &inp.t2x[..]));
    let got = ladder(
        &budget,
        &mut held[..],
        1,
        dims,
        &phase,
        b_vv_x,
        Some(tangent),
        amps,
    );
    within("the ladder's first-order rows", &got, &want, 1e-11);
    let half = ladder(
        &budget,
        &mut held[..],
        1,
        dims,
        &phase,
        b_vv_x,
        Some(None),
        amps,
    );
    within("the ladder at the first-order block", &half, &in_b, 1e-14);
}

/// The tangent against Richardson's central difference of the plain
/// phase along `t^x`, the ladder's first-order rows' share against the
/// plain phase at B = 0, and the whole first-order densities' energy
/// against Richardson's central difference of the energy, the ladder's
/// rows recomputed at each point. The widest runs on one GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "one point's tangent and its displaced runs, compared where every operand is in scope"
)]
fn the_tangent_is_richardsons_central_difference_of_the_densities() {
    let dims = DIMS;
    let (q, f, o, v) = (dims.q, dims.f, dims.o, dims.v);
    let inp = inputs(dims, 4905);
    let (ledger, gpus) = two_gpus();
    let budget = ledger.budget("test");
    let mut held: Vec<_> = gpus[..1].iter().map(|g| g.lock().unwrap()).collect();
    let phase = DensityPhase::new(q, f, o, v, usize::MAX).unwrap();
    let tangent = Tangent::new(q, f, o, v, usize::MAX).unwrap();
    assert_eq!(tangent.batch(), q);
    let zeros = vec![0.0; q * v * v];
    let mut at = |s: f64| {
        let (t1, t2) = (axpy(&inp.t1, s, &inp.t1x), axpy(&inp.t2, s, &inp.t2x));
        let amps = [&t1[..], &t2, &inp.l1, &inp.l2, &inp.t1x, &inp.t2x];
        run(
            &budget,
            &mut held[..],
            1,
            dims,
            Ok(&phase),
            &inp.b,
            (&inp.lad, &zeros),
            amps,
        )
    };
    let mut central = |h: f64| {
        let (up, down) = (at(h), at(-h));
        let diff = |a: &[f64], b: &[f64]| -> Vec<f64> {
            a.iter().zip(b).map(|(x, y)| (x - y) / (2.0 * h)).collect()
        };
        (diff(&up.d, &down.d), diff(&up.g3, &down.g3))
    };
    let (d1, g1) = central(1e-3);
    let (d2, g2) = central(2e-3);
    let richardson = |a: &[f64], b: &[f64]| -> Vec<f64> {
        a.iter().zip(b).map(|(x, y)| extrapolated(*x, *y)).collect()
    };
    let (want_d, want_g) = (richardson(&d1, &d2), richardson(&g1, &g2));
    let amps = [&inp.t1[..], &inp.t2, &inp.l1, &inp.l2, &inp.t1x, &inp.t2x];
    let got = run(
        &budget,
        &mut held[..],
        1,
        dims,
        Err(&tangent),
        &inp.b,
        (&inp.lad, &zeros),
        amps,
    );
    within("D^(x)", &got.d, &want_d, 1e-9);
    within("Γ3^(x)", &got.g3, &want_g, 1e-9);
    // The ladder's first-order rows, before the undressing.
    let with = run(
        &budget,
        &mut held[..],
        1,
        dims,
        Err(&tangent),
        &inp.b,
        (&inp.lad, &inp.lad_x),
        amps,
    );
    let share: Vec<f64> = with.g3.iter().zip(&got.g3).map(|(a, b)| a - b).collect();
    let none = vec![0.0; inp.b.len()];
    let plain = [&inp.t1[..], &inp.t2, &inp.l1, &inp.l2, &inp.t1x, &inp.t2x];
    let want = run(
        &budget,
        &mut held[..],
        1,
        dims,
        Ok(&phase),
        &none,
        (&inp.lad_x, &zeros),
        plain,
    );
    within("lad_x's share of Γ3^(x)", &share, &want.g3, 1e-12);
    within("lad_x's share of D^(x)", &with.d, &got.d, 1e-14);
    // The whole first-order densities: the ladder's rows at the dressed
    // B_vv recomputed at each point, its first-order rows at B̃_vv's
    // tangent in t1^x.
    let n = dims.n();
    let mut rng = Seeded::splitmix64(4908);
    let mut hm = vec![0.0; n * n];
    for p in 0..n {
        for r in 0..=p {
            let x = rng.next_f64();
            (hm[p * n + r], hm[r * n + p]) = (x, x);
        }
    }
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let energy = |run: &Run| dot(&hm, &run.d) + 0.5 * dot(&run.g3, &inp.b);
    let mut at = |s: f64| {
        let (t1, t2) = (axpy(&inp.t1, s, &inp.t1x), axpy(&inp.t2, s, &inp.t2x));
        let b_vv = dressed_vv(dims, &inp.b, &t1, true);
        let lad = ladder(
            &budget,
            &mut held[..],
            1,
            dims,
            &phase,
            &b_vv,
            None,
            (&t2, &inp.l2),
        );
        let amps = [&t1[..], &t2, &inp.l1, &inp.l2, &inp.t1x, &inp.t2x];
        let run = run(
            &budget,
            &mut held[..],
            1,
            dims,
            Ok(&phase),
            &inp.b,
            (&lad, &zeros),
            amps,
        );
        energy(&run)
    };
    let mut central = |h: f64| (at(h) - at(-h)) / (2.0 * h);
    let want = extrapolated(central(1e-3), central(2e-3));
    let b_vv = dressed_vv(dims, &inp.b, &inp.t1, true);
    let b_vv_x = dressed_vv(dims, &inp.b, &inp.t1x, false);
    let ladder_amps = (&inp.t2[..], &inp.l2[..]);
    let lad = ladder(
        &budget,
        &mut held[..],
        1,
        dims,
        &phase,
        &b_vv,
        None,
        ladder_amps,
    );
    let x = Some(Some((&b_vv[..], &inp.t2x[..])));
    let lad_x = ladder(
        &budget,
        &mut held[..],
        1,
        dims,
        &phase,
        &b_vv_x,
        x,
        ladder_amps,
    );
    let got = run(
        &budget,
        &mut held[..],
        1,
        dims,
        Err(&tangent),
        &inp.b,
        (&lad, &lad_x),
        amps,
    );
    within("Σ h D^(x) + ½ Σ Γ3^(x) B", &[energy(&got)], &[want], 1e-9);
}

/// `Γ3_rel[X]` against the plain central difference of `Γ3 + Γ3z` along X.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_blocks_family_is_the_central_difference_in_b() {
    let dims = DIMS;
    let (q, f, o, v) = (dims.q, dims.f, dims.o, dims.v);
    let inp = inputs(dims, 4906);
    let (ledger, gpus) = two_gpus();
    let budget = ledger.budget("test");
    let mut held: Vec<_> = gpus[..1].iter().map(|g| g.lock().unwrap()).collect();
    let phase = DensityPhase::new(q, f, o, v, usize::MAX).unwrap();
    let zeros = vec![0.0; q * v * v];
    let amps = [&inp.t1[..], &inp.t2, &inp.l1, &inp.l2, &inp.t1x, &inp.t2x];
    let mut rel = |b: &[f64], lad: &[f64]| {
        let mut g3 = run(
            &budget,
            &mut held[..],
            1,
            dims,
            Ok(&phase),
            b,
            (lad, &zeros),
            amps,
        )
        .g3;
        let [oo, vo, _] = store(dims, b);
        separable((q, f, o, v), (&oo, &vo), (&inp.x, &inp.z), &mut g3);
        g3
    };
    let h = 1e-3;
    let up = rel(&axpy(&inp.b, h, &inp.x_b), &inp.lad);
    let down = rel(&axpy(&inp.b, -h, &inp.x_b), &inp.lad);
    let want: Vec<f64> = up
        .iter()
        .zip(&down)
        .map(|(a, b)| (a - b) / (2.0 * h))
        .collect();
    let got = rel(&inp.x_b, &zeros);
    within("Γ3_rel[X]", &got, &want, 1e-11);
}

/// The narrowest batch on one GPU and over two, and the widest over two,
/// against the widest on one.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_narrowest_batch_and_two_gpus_match_the_widest_one_gpu_run() {
    let dims = DIMS;
    let (q, f, o, v) = (dims.q, dims.f, dims.o, dims.v);
    let inp = inputs(dims, 4907);
    let (ledger, gpus) = two_gpus();
    let budget = ledger.budget("test");
    let mut held: Vec<_> = gpus.iter().map(|g| g.lock().unwrap()).collect();
    let widest = Tangent::new(q, f, o, v, usize::MAX).unwrap();
    let narrowest = Tangent::new(q, f, o, v, Tangent::least_bytes(q, f, o, v)).unwrap();
    assert_eq!((widest.batch(), narrowest.batch()), (q, 1));
    let amps = [&inp.t1[..], &inp.t2, &inp.l1, &inp.l2, &inp.t1x, &inp.t2x];
    let lads = (&inp.lad[..], &inp.lad_x[..]);
    let want = run(
        &budget,
        &mut held[..],
        1,
        dims,
        Err(&widest),
        &inp.b,
        lads,
        amps,
    );
    for (what, tangent, n) in [
        ("the narrowest, one GPU", narrowest, 1),
        ("the narrowest, two GPUs", narrowest, 2),
        ("the widest, two GPUs", widest, 2),
    ] {
        let got = run(
            &budget,
            &mut held[..],
            n,
            dims,
            Err(&tangent),
            &inp.b,
            lads,
            amps,
        );
        within(&format!("{what}: D^(x)"), &got.d, &want.d, 1e-12);
        within(&format!("{what}: Γ3^(x)"), &got.g3, &want.g3, 1e-12);
    }
    // The ladder's first-order rows, with the tangent half and without, at
    // many aux functions and few virtuals, where the least streams row
    // blocks of one: B̃_vv resident for the second alone at the widest.
    let dims = Dims {
        q: 60,
        f: 1,
        o: 2,
        v: 5,
    };
    let (q, f, o, v) = (dims.q, dims.f, dims.o, dims.v);
    let inp = inputs(dims, 4908);
    let widest = DensityPhase::new(q, f, o, v, usize::MAX).unwrap();
    let narrowest = DensityPhase::new(q, f, o, v, DensityPhase::least_bytes(q, f, o, v)).unwrap();
    assert_eq!(
        (widest.width(), widest.ladder_tasks(), widest.resident()),
        (2, 3, true)
    );
    assert_eq!((narrowest.width(), narrowest.resident()), (1, false));
    let ladder_amps = (&inp.t2[..], &inp.l2[..]);
    for (half, x) in [
        ("with t2^x", Some((&inp.lad[..], &inp.t2x[..]))),
        ("without", None),
    ] {
        let lad = |phase: &DensityPhase, n: usize, held: &mut [_]| {
            let x = Some(x);
            ladder(&budget, held, n, dims, phase, &inp.lad_x, x, ladder_amps)
        };
        let want = lad(&widest, 1, &mut held[..]);
        for (what, phase, n) in [
            ("the narrowest, one GPU", narrowest, 1),
            ("the narrowest, two GPUs", narrowest, 2),
            ("the widest, two GPUs", widest, 2),
        ] {
            let got = lad(&phase, n, &mut held[..]);
            within(
                &format!("{what}: the ladder's rows {half}"),
                &got,
                &want,
                1e-12,
            );
        }
    }
}
