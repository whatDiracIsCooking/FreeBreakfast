//! `fb_cc::ccsd::hessian::dress`'s first-order dress on GPU 0 (tier 4),
//! over a seeded MO store, `t1`, first-order store `B^x`, `t1^x` and
//! one-electron matrix: the four first-order blocks against the central
//! differences of the dress phase in B and in t1, and `F̃^(x)` against the
//! exact central stencil of its F̃; at `B^x = 0` the EOM first-order
//! dress's; and the narrowest batch on two logical GPUs of one card, and
//! the first-order `vv` block written into a device copy, against the
//! widest one-GPU run.

#![expect(clippy::unwrap_used, reason = "a test binary")]
#![expect(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

use std::sync::Mutex;

use fb_cc::ccsd::dress::{self, DressPhase, Dressed, Undressed};
use fb_cc::ccsd::hessian::dress::{Direction, FirstOrderDress};
use fb_cc::ccsd::{OrbitalCounts, Share};
use fb_core::testing::Seeded;
use fb_core_gpu::device::{ForkStream, GpuResources, part_mut};
use fb_core_gpu::flow::fan_out;
use fb_core_gpu::testing::ledger;

/// Frozen, active occupied and virtual orbitals, and aux rows.
const ORBITALS: (usize, usize, usize) = (1, 3, 7);

/// [`ORBITALS`] as the dress phase takes them.
const COUNTS: OrbitalCounts = OrbitalCounts {
    n_frz: ORBITALS.0,
    n_act: ORBITALS.1,
    n_vir: ORBITALS.2,
};
const N_AUX: usize = 23;
const N: usize = ORBITALS.0 + ORBITALS.1 + ORBITALS.2;

/// `n_aux` dense symmetric rows, `n_mo × n_mo` row-major, from `seed`.
fn rows(seed: u64) -> Vec<Vec<f64>> {
    let raw = Seeded::splitmix64(seed).uniform(N_AUX * N * N);
    (0..N_AUX)
        .map(|q| {
            let mut b = vec![0.0; N * N];
            for p in 0..N {
                for r in 0..=p {
                    let x = raw[q * N * N + p * N + r];
                    b[p * N + r] = x;
                    b[r * N + p] = x;
                }
            }
            b
        })
        .collect()
}

/// The MO store's three blocks packed from dense rows.
fn pack(dense: &[Vec<f64>]) -> [Vec<f64>; 3] {
    let (f, o, v) = ORBITALS;
    let n_occ = f + o;
    let mut store = [Vec::new(), Vec::new(), Vec::new()];
    for b in dense {
        for p in 0..n_occ {
            for r in 0..=p {
                store[0].push(b[p * N + r]);
            }
        }
        for i in 0..n_occ {
            for a in 0..v {
                store[1].push(b[(n_occ + a) * N + i]);
            }
        }
        for a in 0..v {
            for c in 0..=a {
                store[2].push(b[(n_occ + a) * N + n_occ + c]);
            }
        }
    }
    store
}

/// The store's three blocks as the phases take them.
fn blocks(s: &[Vec<f64>; 3]) -> [&[f64]; 3] {
    [&s[0][..], &s[1][..], &s[2][..]]
}

/// `a + s b`, element by element, over each of the store's blocks.
fn along(a: &[Vec<f64>; 3], b: &[Vec<f64>; 3], s: f64) -> [Vec<f64>; 3] {
    [0, 1, 2].map(|k| a[k].iter().zip(&b[k]).map(|(x, y)| x + s * y).collect())
}

/// `a + s b`.
fn axpy(a: &[f64], b: &[f64], s: f64) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + s * y).collect()
}

/// The seeded problem: B's dense rows and store, the first-order store's,
/// `t1` and `t1^x` at a tenth of B's scale, and the orbital energies,
/// occupied below virtual, with a first-order set of them.
struct Problem {
    dense: Vec<Vec<f64>>,
    store: [Vec<f64>; 3],
    first_dense: Vec<Vec<f64>>,
    first: [Vec<f64>; 3],
    t1: Vec<f64>,
    t1_x: Vec<f64>,
    eps: Vec<f64>,
    eps_x: Vec<f64>,
}

fn problem() -> Problem {
    let (f, o, v) = ORBITALS;
    let n_occ = f + o;
    let dense = rows(7);
    let first_dense = rows(17);
    let tenth = |seed| {
        Seeded::splitmix64(seed)
            .uniform(o * v)
            .iter()
            .map(|x| 0.1 * x)
            .collect()
    };
    let eps = (0..N)
        .map(|p| {
            if p < n_occ {
                -2.0 + 0.3 * p as f64
            } else {
                0.2 + 0.25 * (p - n_occ) as f64
            }
        })
        .collect();
    Problem {
        store: pack(&dense),
        first: pack(&first_dense),
        dense,
        first_dense,
        t1: tenth(11),
        t1_x: tenth(13),
        eps,
        eps_x: Seeded::splitmix64(19).uniform(N),
    }
}

/// Which dress a run is: the dress phase at `t1`, its first-order dress
/// along `r1`, or the Hessian's along a first-order store and `t1^x`.
#[derive(Clone, Copy)]
enum Kind<'a> {
    Dress(&'a [Vec<f64>; 3], &'a [f64]),
    Eom(&'a [Vec<f64>; 3], &'a [f64], &'a [f64]),
    Hessian(
        &'a [Vec<f64>; 3],
        Option<&'a [Vec<f64>; 3]>,
        &'a [f64],
        Option<&'a [f64]>,
    ),
}

/// The run's four slabs, every batch's share, and the batch width.
struct Ends {
    slabs: [Vec<f64>; 4],
    shares: Vec<f64>,
    width: usize,
}

/// One run cut from `grant` over `n_gpus` logical GPUs of card 0, each
/// share on its own thread, the `vv` block into a device copy on each GPU
/// when `on_device` and read back from GPU 0's. Every buffer starts as
/// NaN, so an element no task writes reads NaN.
#[expect(clippy::too_many_lines, reason = "one harness, three dresses")]
fn run(grant: usize, n_gpus: usize, kind: Kind<'_>, on_device: bool) -> Ends {
    let (phase, hessian) = match kind {
        Kind::Hessian(..) => {
            let dress = FirstOrderDress::new(N_AUX, COUNTS, grant).unwrap();
            (*dress.phase(), Some(dress))
        }
        _ => (DressPhase::new(N_AUX, COUNTS, grant).unwrap(), None),
    };
    let writes_ov = matches!(kind, Kind::Dress(..) | Kind::Hessian(_, Some(_), _, _));
    let devices = vec![0; n_gpus];
    let ledger = ledger(&devices).unwrap();
    let budget = ledger.budget("test");
    fb_core_gpu::check_library().unwrap();
    fb_cc::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let gpus: Vec<_> = (0..n_gpus).map(|k| GpuResources::new(k, 0)).collect();
    let lens = phase.host_lens();
    let mut host: Vec<Vec<f64>> = lens.iter().map(|&l| vec![f64::NAN; l]).collect();
    let mut vv_of_gpu0 = None;
    {
        let [oo, vo, ov, vv, shares] = &mut host[..] else {
            unreachable!()
        };
        let ov = if writes_ov { &mut ov[..] } else { &mut ov[..0] };
        let out = Mutex::new(Dressed {
            oo,
            vo,
            ov,
            vv,
            shares,
        });
        let work: Vec<_> = gpus
            .iter()
            .enumerate()
            .map(|(k, gpu)| {
                let mut scratch = budget.device::<f64>(k, phase.device_len());
                gpu.lock()
                    .unwrap()
                    .stream()
                    .fill(&mut scratch, 0xFF)
                    .unwrap();
                let staging = budget.pinned::<f64>(k, phase.staging_len());
                let d_vv = on_device.then(|| {
                    let mut d = budget.device::<f64>(k, lens[3]);
                    gpu.lock().unwrap().stream().fill(&mut d, 0xFF).unwrap();
                    (d, budget.pinned::<f64>(k, lens[3]))
                });
                (k, gpu, scratch, staging, d_vv)
            })
            .collect();
        let out = &out;
        let device_vv = fan_out(work, |(k, gpu, mut scratch, staging, d_vv)| {
            let held = gpu.lock().unwrap();
            let ring = ForkStream::new(0);
            let (mut d, down) = match d_vv {
                Some((d, down)) => (Some(d), Some(down)),
                None => (None, None),
            };
            let vv = d.as_mut().map(|d| part_mut(d, 0, lens[3]));
            let of = Share {
                k,
                n_gpus,
                gpu: &held,
                ring: &ring,
            };
            match kind {
                Kind::Dress(store, t1) => phase.run_share(
                    of,
                    staging,
                    Undressed {
                        store: blocks(store),
                        t1,
                    },
                    &mut scratch,
                    dress::Ends { host: out, vv },
                )?,
                Kind::Eom(store, t1, r1) => phase.run_first_order_share(
                    of,
                    staging,
                    Undressed {
                        store: blocks(store),
                        t1,
                    },
                    r1,
                    &mut scratch,
                    dress::Ends { host: out, vv },
                )?,
                Kind::Hessian(store, first, t1, t1_x) => hessian.unwrap().run_share(
                    of,
                    staging,
                    Undressed {
                        store: blocks(store),
                        t1,
                    },
                    Direction {
                        store: first.map(blocks),
                        t1: t1_x,
                    },
                    &mut scratch,
                    dress::Ends { host: out, vv },
                )?,
            };
            match (d, down) {
                (Some(d), Some(down)) => {
                    Ok(Some(held.stream().download(down, &d)?.sync()?.to_vec()))
                }
                _ => Ok(None),
            }
        })
        .unwrap();
        if let Some(Some(vv)) = device_vv.into_iter().next() {
            vv_of_gpu0 = Some(vv);
        }
    }
    if let Some(vv) = vv_of_gpu0 {
        host[3] = vv;
    }
    let [oo, vo, ov, vv, shares] = <[Vec<f64>; 5]>::try_from(host).unwrap();
    Ends {
        slabs: [oo, vo, ov, vv],
        shares,
        width: phase.width(),
    }
}

/// F̃ at `t1` over `store`, at the orbital energies `eps`: the dress
/// phase's, widest on one GPU.
fn fock(store: &[Vec<f64>; 3], t1: &[f64], eps: &[f64]) -> Vec<f64> {
    let phase = DressPhase::new(N_AUX, COUNTS, usize::MAX).unwrap();
    let ends = run(usize::MAX, 1, Kind::Dress(store, t1), false);
    let mut out = vec![f64::NAN; N * N];
    phase.fock(eps, t1, &ends.shares, &mut out);
    out
}

/// `F̃^(x)` from the shares of a Hessian run cut from `grant`, at the
/// problem's F̃ and `h^x`.
fn first_order_fock(
    p: &Problem,
    (grant, ends): (usize, &Ends),
    t1_x: Option<&[f64]>,
    h_x: &[f64],
) -> Vec<f64> {
    let dress = FirstOrderDress::new(N_AUX, COUNTS, grant).unwrap();
    let mut out = vec![f64::NAN; N * N];
    dress.fock(
        &fock(&p.store, &p.t1, &p.eps),
        h_x,
        &p.t1,
        t1_x,
        &ends.shares,
        &mut out,
    );
    out
}

/// The one-electron matrix's first order under the dress phase's F̃,
/// which takes `h = diag(ε) − G(B)`: `diag(ε^x) − G'(B)[B^x]`, `G'(B)[X] =
/// Σ_Q [2 J^X_Q B_Q + 2 J_Q X_Q − X_Q O B_Q − B_Q O X_Q]`, J over every
/// occupied orbital.
fn h_x(p: &Problem) -> Vec<f64> {
    let n_occ = ORBITALS.0 + ORBITALS.1;
    let mut h = vec![0.0; N * N];
    for q in 0..N {
        h[q * N + q] = p.eps_x[q];
    }
    for (b, x) in p.dense.iter().zip(&p.first_dense) {
        let trace = |m: &[f64]| (0..n_occ).map(|k| m[k * N + k]).sum::<f64>();
        let (j, j_x) = (trace(b), trace(x));
        for r in 0..N {
            for s in 0..N {
                let exchange: f64 = (0..n_occ)
                    .map(|k| x[r * N + k] * b[k * N + s] + b[r * N + k] * x[k * N + s])
                    .sum();
                h[r * N + s] -= 2.0 * j_x * b[r * N + s] + 2.0 * j * x[r * N + s] - exchange;
            }
        }
    }
    h
}

/// `‖a − b‖ / ‖b‖` over every element.
fn relative(a: &[f64], b: &[f64]) -> f64 {
    let diff: f64 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let norm: f64 = b.iter().map(|y| y * y).sum();
    (diff / norm).sqrt()
}

const NAMES: [&str; 4] = ["oo", "vo", "ov", "vv"];

/// `docs/rules/cc.md`, "The DF-CCSD Hessian": the four first-order blocks
/// along `B^x` and `t1^x` together are the dress phase's central
/// difference in B along `B^x` plus its central difference in t1 along
/// `t1^x`, each at a step of one, within 1e-12 relative in each slab's
/// 2-norm (`docs/ccsd_hessian.md`, "The first-order quantities"): the
/// dressing is linear in B and quadratic in t1, so each difference is
/// exact but for rounding, `n_mo ε` of B's scale. `F̃^(x)`, with `h^x` the
/// one-electron matrix's first order under the dress phase's F̃, is the
/// derivative of that F̃ along `B^x`, `t1^x` and `ε^x` together, within
/// 1e-12 relative: F̃ is a polynomial of degree six along the line (B̃ of
/// degree three, G̃ quadratic in it), so the sixth-order central stencil at
/// a step of one is exact but for rounding, each F̃ element's `(n_aux + 2
/// n_mo) ε` of its magnitude bound at the stencil's farthest point, three
/// steps out, through weights summing to under two.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_first_order_blocks_and_fock_are_the_dress_phases_differences() {
    let p = problem();
    let got = run(
        usize::MAX,
        1,
        Kind::Hessian(&p.store, Some(&p.first), &p.t1, Some(&p.t1_x)),
        false,
    );
    assert_eq!(got.width, N_AUX);
    let (b_up, b_down) = (
        along(&p.store, &p.first, 1.0),
        along(&p.store, &p.first, -1.0),
    );
    let (t_up, t_down) = (axpy(&p.t1, &p.t1_x, 1.0), axpy(&p.t1, &p.t1_x, -1.0));
    let ends = [
        run(usize::MAX, 1, Kind::Dress(&b_up, &p.t1), false),
        run(usize::MAX, 1, Kind::Dress(&b_down, &p.t1), false),
        run(usize::MAX, 1, Kind::Dress(&p.store, &t_up), false),
        run(usize::MAX, 1, Kind::Dress(&p.store, &t_down), false),
    ];
    for (slab, name) in NAMES.iter().enumerate() {
        let want: Vec<f64> = (0..got.slabs[slab].len())
            .map(|e| {
                let at = |k: usize| ends[k].slabs[slab][e];
                (at(0) - at(1)) / 2.0 + (at(2) - at(3)) / 2.0
            })
            .collect();
        let err = relative(&got.slabs[slab], &want);
        eprintln!("{name}: {err:e} relative");
        assert!(
            err <= 1e-12,
            "the first-order {name}: {err:e} against 1e-12"
        );
    }

    // F̃ along the line s at s = ±1, ±2, ±3: the sixth-order central
    // stencil at a step of one, exact for a polynomial of degree eight.
    let f_at = |s: f64| {
        fock(
            &along(&p.store, &p.first, s),
            &axpy(&p.t1, &p.t1_x, s),
            &axpy(&p.eps, &p.eps_x, s),
        )
    };
    let at = [1.0, 2.0, 3.0].map(|s| (f_at(s), f_at(-s)));
    let want: Vec<f64> = (0..N * N)
        .map(|e| {
            let odd = |k: usize| at[k].0[e] - at[k].1[e];
            (45.0 * odd(0) - 9.0 * odd(1) + odd(2)) / 60.0
        })
        .collect();
    let got_fock = first_order_fock(&p, (usize::MAX, &got), Some(&p.t1_x), &h_x(&p));
    let err = relative(&got_fock, &want);
    eprintln!("F̃^(x): {err:e} relative");
    assert!(err <= 1e-12, "F̃^(x): {err:e} against 1e-12");
}

/// `docs/rules/cc.md`, "The DF-CCSD Hessian": at `B^x = 0` the first-order
/// blocks and `F̃^(x)` at `h^x = 0` are the EOM first-order dress's along
/// `t1^x` within 1e-14 relative, the same arithmetic added onto zeros,
/// and `B^x_ov` is zero; without a first-order store they are its
/// exactly, the same body.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_no_first_order_store_the_dress_is_eoms() {
    let p = problem();
    let zero = [0, 1, 2].map(|k| vec![0.0; p.store[k].len()]);
    let eom = run(usize::MAX, 1, Kind::Eom(&p.store, &p.t1, &p.t1_x), false);
    let at_zero = run(
        usize::MAX,
        1,
        Kind::Hessian(&p.store, Some(&zero), &p.t1, Some(&p.t1_x)),
        false,
    );
    let without = run(
        usize::MAX,
        1,
        Kind::Hessian(&p.store, None, &p.t1, Some(&p.t1_x)),
        false,
    );
    for slab in [0, 1, 3] {
        let err = relative(&at_zero.slabs[slab], &eom.slabs[slab]);
        eprintln!("{}: {err:e} relative", NAMES[slab]);
        assert!(err <= 1e-14, "{}: {err:e} against 1e-14", NAMES[slab]);
        assert!(
            without.slabs[slab] == eom.slabs[slab],
            "{} without B^x is not EOM's",
            NAMES[slab]
        );
    }
    assert!(
        at_zero.slabs[2].iter().all(|x| *x == 0.0),
        "B^x_ov is not zero"
    );
    assert!(
        without.slabs[2].iter().all(|x| x.is_nan()),
        "ov was written"
    );

    let phase = DressPhase::new(N_AUX, COUNTS, usize::MAX).unwrap();
    let mut want = vec![f64::NAN; N * N];
    phase.first_order_fock(
        &fock(&p.store, &p.t1, &p.eps),
        &p.t1_x,
        &eom.shares,
        &mut want,
    );
    let no_h = vec![0.0; N * N];
    let err = relative(
        &first_order_fock(&p, (usize::MAX, &at_zero), Some(&p.t1_x), &no_h),
        &want,
    );
    eprintln!("F̃^(x): {err:e} relative");
    assert!(err <= 1e-14, "F̃^(x): {err:e} against 1e-14");
}

/// `docs/rules/cc.md`, "The DF-CCSD Hessian": the narrowest batch, one aux
/// row, dealt over two logical GPUs of one card, and the widest batch on
/// one GPU with the first-order `vv` block written into a device copy, are
/// the widest one-GPU run within 1e-13 relative, slabs and `F̃^(x)`: a
/// row's arithmetic is the same at any width but for the gemms' shapes,
/// and the shares are summed in batch order.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_narrowest_batch_on_two_gpus_is_the_plain_run() {
    let p = problem();
    let kind = Kind::Hessian(&p.store, Some(&p.first), &p.t1, Some(&p.t1_x));
    let h = h_x(&p);
    let plain = run(usize::MAX, 1, kind, false);
    let plain_fock = first_order_fock(&p, (usize::MAX, &plain), Some(&p.t1_x), &h);
    let least = FirstOrderDress::least_bytes(N_AUX, COUNTS);
    for (grant, n_gpus, on_device) in [(least, 2, false), (usize::MAX, 1, true)] {
        let got = run(grant, n_gpus, kind, on_device);
        assert_eq!(got.width == 1, grant == least);
        eprintln!(
            "batches of {} on {n_gpus} GPU(s), vv on the device: {on_device}",
            got.width
        );
        for (slab, name) in NAMES.iter().enumerate() {
            let err = relative(&got.slabs[slab], &plain.slabs[slab]);
            eprintln!("{name}: {err:e} relative");
            assert!(err <= 1e-13, "{name}: {err:e} against 1e-13");
        }
        let err = relative(
            &first_order_fock(&p, (grant, &got), Some(&p.t1_x), &h),
            &plain_fock,
        );
        eprintln!("F̃^(x): {err:e} relative");
        assert!(err <= 1e-13, "F̃^(x): {err:e} against 1e-13");
    }
}
