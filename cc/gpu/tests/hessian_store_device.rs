//! A coordinate's first-order densities over every GPU,
//! `fb_cc::ccsd::hessian::store`, on a card (tier 4,
//! `docs/ccsd_hessian.md`, "The first-order quantities", "The Hessian"), at
//! seeded B, X, t, λ, `t^x`, x and z: nothing here relies on stationarity.
//! The reference is the gradient's own densities, [`density::densities`],
//! its ladder rows recomputed at each point.
//!
//! **D^(x) and Γ3^(x), 1e-9 relative**, against Richardson's central
//! difference (h = 1e-3, 2e-3) of the densities along `t^x` at fixed B
//! and λ: they are polynomials in t of degree past two, so the stencil
//! leaves `h⁴` of their fifth derivative, rounding, `ε / h`, under it
//! (`hessian_density_device.rs`' bar for the tangent).
//!
//! **Γ3_rel[X], 1e-11 relative**, against the central difference
//! (h = 1e-3) of the densities' Γ3 plus `relaxation::separable` along
//! `B → B + h X`: at fixed t, λ and z the dressing, the ladder's rows, Γ3
//! and Γ3z are all linear in B, so the stencil is exact at any h and the
//! bar is rounding.
//!
//! **Placements, 1e-12 relative**: the narrowest cut on one GPU and over
//! two logical GPUs of one card, and the widest over two, against the
//! widest on one: a deal changes no task's arithmetic, and a cut only the
//! gemms' shapes. Every scratch and result starts as NaN bytes.

#![expect(clippy::unwrap_used, clippy::print_stderr, reason = "a test binary")]
#![expect(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

use std::sync::{Mutex, MutexGuard};

use fb_cc::ccsd::density::{self, Gpu0, OnGpu};
use fb_cc::ccsd::hessian::store::{self, Phases};
use fb_cc::ccsd::iteration::Cut;
use fb_cc::ccsd::relaxation::separable;
use fb_cc::ccsd::{Carved, Gpus, Vector};
use fb_core::testing::fd::extrapolated;
use fb_core::testing::{Seeded, relative_diff};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout};
use fb_core_gpu::device::{ForkStream, GpuResources, Stream};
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
    fn cut(&self) -> Cut {
        Cut::extents(self.q, (self.f, self.o, self.v)).unwrap()
    }
}

/// The seeded operands: B and X, `n_aux × n_mo × n_mo` symmetric in their
/// orbitals; t, λ and `t^x` at a tenth, t2, λ2 and `t2^x` with the pair
/// symmetry; and Dz's frozen-active block x and z.
struct Inputs {
    b: Vec<f64>,
    x_b: Vec<f64>,
    t1: Vec<f64>,
    t2: Vec<f64>,
    l1: Vec<f64>,
    l2: Vec<f64>,
    t1x: Vec<f64>,
    t2x: Vec<f64>,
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
        x: seeded(f * o, 0.1),
        z: seeded(v * (f + o), 0.1),
    }
}

/// Dense rows packed as the MO store's three blocks.
fn packed(dims: Dims, b: &[f64]) -> [Vec<f64>; 3] {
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
fn within(what: &str, got: &[f64], want: &[f64], bar: f64) {
    assert_eq!(got.len(), want.len(), "{what}");
    assert!(
        got.iter().all(|g| g.is_finite()),
        "{what}: an element is not finite"
    );
    let rel = relative_diff(got, want);
    assert!(rel <= bar, "{what}: {rel:e} relative, past the bar {bar:e}");
    eprintln!("{what}: {rel:e} relative, the bar {bar:e}");
}

/// `values` on GPU `gpu`'s device, through `stream`, synced.
// Not fb_core_gpu::testing::upload: an empty slice still gets one element.
fn device_on(budget: &Budget<'_>, gpu: usize, stream: &Stream, values: &[f64]) -> DeviceBuf<f64> {
    let mut buf = budget.device::<f64>(gpu, values.len().max(1));
    let mut staged = budget.pinned::<f64>(gpu, values.len().max(1));
    staged[..values.len()].copy_from_slice(values);
    drop(stream.upload(&mut buf, staged).unwrap().sync().unwrap());
    buf
}

/// The guards of two logical GPUs of card 0, the libraries checked.
fn two_gpus() -> [Mutex<GpuResources>; 2] {
    fb_core_gpu::check_library().unwrap();
    fb_cc::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    [GpuResources::new(0, 0), GpuResources::new(1, 0)]
}

/// The gradient's densities at `b`, t and λ on gpu0, its widest default
/// cut: D and Γ3. h is the zero matrix in the identity's orbitals, which
/// neither reads.
fn reference(
    gpu: &Mutex<GpuResources>,
    dims: Dims,
    b: &[f64],
    (t1, t2): (&[f64], &[f64]),
    (l1, l2): (&[f64], &[f64]),
) -> (Vec<f64>, Vec<f64>) {
    let mut gpu = gpu.lock().unwrap();
    let (cut, n) = (dims.cut(), dims.n());
    let phases = density::Phases::within(&cut, density::Phases::wide(&cut)).unwrap();
    let t = density::layout_of(&cut, &phases);
    let lens = density::lens(&cut, &phases);
    let ledger = ledger(&[0]).unwrap();
    let budget = ledger.budget("ccsd_density");
    let mut unit = vec![0.0; n * n];
    (0..n).for_each(|p| unit[p * (n + 1)] = 1.0);
    let core_h = device_on(&budget, 0, gpu.stream(), &vec![0.0; n * n]);
    let c_mo = device_on(&budget, 0, gpu.stream(), &unit);
    let [d, g3, fg, ..] = lens;
    let (mut d, mut g3, mut fg) = (budget.heap(d), budget.heap(g3), budget.heap(fg));
    let [_, _, _, _, _, oo, vo, ov, vv, shares, lad, fock, h] = lens.map(|l| budget.heap(l));
    let mut work = density::Work {
        oo,
        vo,
        ov,
        vv,
        shares,
        lad,
        fock,
        h,
    };
    budget.scratch(0, Kind::Device, t.device.bytes());
    budget.scratch(0, Kind::Pinned, t.pinned.bytes());
    ledger.finish(&["ccsd_density"], &[vec![]]).unwrap();
    let lease = ledger.lease("ccsd_density");
    let mut on = [OnGpu::carve(&lease, 0, density::layout_of(&cut, &phases))];
    let mut zero = Gpu0::carve(&lease, t);
    let ring = ForkStream::new(0);
    let store = packed(dims, b);
    density::densities(
        &cut,
        &phases,
        Gpus {
            guards: &mut [&mut *gpu],
            rings: &[&ring],
        },
        Carved {
            on: &mut on,
            zero: &mut zero,
        },
        &mut work,
        density::Inputs {
            store: [&store[0], &store[1], &store[2]],
            core_h: &core_h,
            c_mo: &c_mo,
            t: Vector {
                singles: t1,
                doubles: t2,
            },
            l: Vector {
                singles: l1,
                doubles: l2,
            },
        },
        density::Outputs {
            d: &mut d,
            g3: &mut g3,
            fg: &mut fg,
        },
    )
    .unwrap();
    (d.to_vec(), g3.to_vec())
}

/// What a coordinate brings down: D^(x), Γ3^(x) and Γ3_rel[X].
struct Run {
    d_x: Vec<f64>,
    g3_x: Vec<f64>,
    g3_rel: Vec<f64>,
}

/// Every GPU's device tenants `0xFF` and pinned ends NaN, so a span no
/// phase wrote shows in a result.
fn unwritten(gs: &[&mut GpuResources], on: &mut [store::OnGpu<'_>]) {
    for (gpu, on) in gs.iter().zip(on.iter_mut()) {
        let s = gpu.stream();
        for buf in [&mut on.amps, &mut on.lam, &mut on.amps_x, &mut on.phases] {
            s.fill(buf, 0xFF).unwrap();
        }
        for h in [
            &mut on.h_amps,
            &mut on.h_lam,
            &mut on.h_dress,
            &mut on.h_stage,
            &mut on.h_land,
        ] {
            h.as_mut().unwrap().fill(f64::NAN);
        }
    }
}

/// The store's start and one coordinate over the first `gpus` of `held`
/// at the phases `p`, every lease's span, every host buffer and every
/// result NaN first.
fn run(
    held: &mut [MutexGuard<'_, GpuResources>],
    gpus: usize,
    dims: Dims,
    p: &Phases,
    inp: &Inputs,
) -> Run {
    let cut = dims.cut();
    let lay = || {
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let t = store::layout(&cut, p, &mut device, &mut pinned);
        (t, device.bytes(), pinned.bytes())
    };
    let ledger = ledger(&vec![0; gpus]).unwrap();
    let budget = ledger.budget("store");
    let lens = store::lens(&cut, p);
    let [d_x, g3_x, g3_rel, oo, vo, ov, vv, shares, vv_x, lad, lad_x] = lens.map(|l| {
        let mut h = budget.heap::<f64>(l);
        h.fill(f64::NAN);
        h
    });
    let (mut d_x, mut g3_x, mut g3_rel) = (d_x, g3_x, g3_rel);
    let mut work = store::Work {
        oo,
        vo,
        ov,
        vv,
        shares,
        vv_x,
        lad,
        lad_x,
    };
    for k in 0..gpus {
        let (_, device, pinned) = lay();
        budget.scratch(k, Kind::Device, device);
        budget.scratch(k, Kind::Pinned, pinned);
    }
    ledger.finish(&["store"], &[vec![]]).unwrap();
    let lease = ledger.lease("store");
    let mut gs: Vec<&mut GpuResources> = held.iter_mut().take(gpus).map(|g| &mut **g).collect();
    let mut on: Vec<_> = (0..gpus).map(|k| lay().0.carve(&lease, k)).collect();
    unwritten(&gs, &mut on);
    let rings: Vec<ForkStream> = (0..gpus).map(|_| ForkStream::new(0)).collect();
    let rings: Vec<&ForkStream> = rings.iter().collect();
    let b = packed(dims, &inp.b);
    let b = [&b[0][..], &b[1][..], &b[2][..]];
    let x = packed(dims, &inp.x_b);
    let x = [&x[0][..], &x[1][..], &x[2][..]];
    store::start(
        &cut,
        p,
        Gpus {
            guards: &mut gs,
            rings: &rings,
        },
        &mut on,
        &mut work,
        store::Start {
            store: b,
            t: Vector {
                singles: &inp.t1,
                doubles: &inp.t2,
            },
            l: Vector {
                singles: &inp.l1,
                doubles: &inp.l2,
            },
        },
    )
    .unwrap();
    store::coordinate(
        &cut,
        p,
        Gpus {
            guards: &mut gs,
            rings: &rings,
        },
        &mut on,
        &mut work,
        store::Coordinate {
            store: b,
            first: x,
            t1: &inp.t1,
            t_x: Vector {
                singles: &inp.t1x,
                doubles: &inp.t2x,
            },
            x: &inp.x,
            z: &inp.z,
        },
        store::Densities {
            d_x: &mut d_x,
            g3_x: &mut g3_x,
            g3_rel: &mut g3_rel,
        },
    )
    .unwrap();
    Run {
        d_x: d_x.to_vec(),
        g3_x: g3_x.to_vec(),
        g3_rel: g3_rel.to_vec(),
    }
}

/// D^(x) and Γ3^(x) against Richardson's central difference of the
/// densities along `t^x`, and Γ3_rel[X] against the central difference of
/// the densities' Γ3 and Γ3z along X. The widest runs on one GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ccsd_store_densities_are_the_central_differences_of_the_densities() {
    let dims = DIMS;
    let inp = inputs(dims, 5092);
    let gpus = two_gpus();
    let mut held: Vec<_> = gpus[..1].iter().map(|g| g.lock().unwrap()).collect();
    let widest = Phases::within(&dims.cut(), u64::MAX).unwrap();
    assert_eq!(widest.tangent.batch(), dims.q);
    let got = run(&mut held[..], 1, dims, &widest, &inp);
    drop(held);
    let lam = (&inp.l1[..], &inp.l2[..]);
    let central = |h: f64| {
        let at = |s: f64| {
            let (t1, t2) = (axpy(&inp.t1, s, &inp.t1x), axpy(&inp.t2, s, &inp.t2x));
            reference(&gpus[0], dims, &inp.b, (&t1, &t2), lam)
        };
        let ((d_up, g_up), (d_down, g_down)) = (at(h), at(-h));
        let diff = |a: &[f64], b: &[f64]| -> Vec<f64> {
            a.iter().zip(b).map(|(x, y)| (x - y) / (2.0 * h)).collect()
        };
        (diff(&d_up, &d_down), diff(&g_up, &g_down))
    };
    let (d1, g1) = central(1e-3);
    let (d2, g2) = central(2e-3);
    let richardson = |a: &[f64], b: &[f64]| -> Vec<f64> {
        a.iter().zip(b).map(|(x, y)| extrapolated(*x, *y)).collect()
    };
    within("D^(x)", &got.d_x, &richardson(&d1, &d2), 1e-9);
    within("Γ3^(x)", &got.g3_x, &richardson(&g1, &g2), 1e-9);
    let (q, f, o, v) = (dims.q, dims.f, dims.o, dims.v);
    let rel = |s: f64| {
        let b = axpy(&inp.b, s, &inp.x_b);
        let (_, mut g3) = reference(&gpus[0], dims, &b, (&inp.t1, &inp.t2), lam);
        let [oo, vo, _] = packed(dims, &b);
        separable((q, f, o, v), (&oo, &vo), (&inp.x, &inp.z), &mut g3);
        g3
    };
    let h = 1e-3;
    let (up, down) = (rel(h), rel(-h));
    let want: Vec<f64> = up
        .iter()
        .zip(&down)
        .map(|(a, b)| (a - b) / (2.0 * h))
        .collect();
    within("Γ3_rel[X]", &got.g3_rel, &want, 1e-11);
}

/// The narrowest cut on one GPU and over two, and the widest over two,
/// against the widest on one.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ccsd_store_placements_match_the_widest_one_gpu_run() {
    let dims = DIMS;
    let cut = dims.cut();
    let inp = inputs(dims, 5093);
    let gpus = two_gpus();
    let mut held: Vec<_> = gpus.iter().map(|g| g.lock().unwrap()).collect();
    let widest = Phases::within(&cut, u64::MAX).unwrap();
    let narrowest = Phases::within(&cut, Phases::least(&cut)).unwrap();
    assert_eq!(
        (widest.tangent.batch(), narrowest.tangent.batch()),
        (dims.q, 1)
    );
    assert!(narrowest.density.batch() < dims.q && narrowest.density.batch_tasks() > 1);
    let want = run(&mut held[..], 1, dims, &widest, &inp);
    for (what, p, n) in [
        ("the narrowest, one GPU", &narrowest, 1),
        ("the narrowest, two GPUs", &narrowest, 2),
        ("the widest, two GPUs", &widest, 2),
    ] {
        let got = run(&mut held[..], n, dims, p, &inp);
        within(&format!("{what}: D^(x)"), &got.d_x, &want.d_x, 1e-12);
        within(&format!("{what}: Γ3^(x)"), &got.g3_x, &want.g3_x, 1e-12);
        within(
            &format!("{what}: Γ3_rel[X]"),
            &got.g3_rel,
            &want.g3_rel,
            1e-12,
        );
    }
}
