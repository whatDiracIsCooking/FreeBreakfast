//! `fb_cc::ccsd::dress`'s phase on GPU 0 (tier 4), over a seeded MO store
//! and `t1`: every dressed slab and F̃ against the host's dense dressing,
//! `t1 = 0` against the store's blocks unpacked, the narrowest batch on
//! two logical GPUs of one card against the widest one-GPU run, and
//! `B̃_vv` written into a device copy against the host slab; and the
//! first-order dress along a singles vector against the dressing's
//! central difference and the host's dense commutator.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

use std::sync::Mutex;

use fb_cc::ccsd::dress::{DressPhase, Dressed};
use fb_core_gpu::budget::{Backing, Caps, Ledger};
use fb_core_gpu::device::{ForkStream, GpuResources, part_mut};
use fb_core_gpu::flow::fan_out;

/// Frozen, active occupied and virtual orbitals, and aux rows.
const ORBITALS: (usize, usize, usize) = (1, 3, 7);
const N_AUX: usize = 23;

/// Uniform in [-1, 1): splitmix64.
fn seeded(n: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        })
        .collect()
}

/// The seeded problem: every row's dense symmetric `B_Q`, `n_mo × n_mo`
/// row-major, the store packed from them, `t1` at a tenth of B's scale,
/// and the orbital energies, occupied below virtual.
struct Problem {
    dense: Vec<Vec<f64>>,
    store: [Vec<f64>; 3],
    t1: Vec<f64>,
    eps: Vec<f64>,
}

fn problem() -> Problem {
    let (f, o, v) = ORBITALS;
    let (n_occ, n) = (f + o, f + o + v);
    let raw = seeded(N_AUX * n * n, 7);
    let dense: Vec<Vec<f64>> = (0..N_AUX)
        .map(|q| {
            let mut b = vec![0.0; n * n];
            for p in 0..n {
                for r in 0..=p {
                    let x = raw[q * n * n + p * n + r];
                    b[p * n + r] = x;
                    b[r * n + p] = x;
                }
            }
            b
        })
        .collect();
    let mut store = [Vec::new(), Vec::new(), Vec::new()];
    for b in &dense {
        for p in 0..n_occ {
            for r in 0..=p {
                store[0].push(b[p * n + r]);
            }
        }
        for i in 0..n_occ {
            for a in 0..v {
                store[1].push(b[(n_occ + a) * n + i]);
            }
        }
        for a in 0..v {
            for c in 0..=a {
                store[2].push(b[(n_occ + a) * n + n_occ + c]);
            }
        }
    }
    let t1 = seeded(o * v, 11).iter().map(|x| 0.1 * x).collect();
    let eps = (0..n)
        .map(|p| {
            if p < n_occ {
                -2.0 + 0.3 * p as f64
            } else {
                0.2 + 0.25 * (p - n_occ) as f64
            }
        })
        .collect();
    Problem {
        dense,
        store,
        t1,
        eps,
    }
}

/// `a b`, `n × n` row-major.
fn mul(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut c = vec![0.0; n * n];
    for p in 0..n {
        for r in 0..n {
            for s in 0..n {
                c[p * n + s] += a[p * n + r] * b[r * n + s];
            }
        }
    }
    c
}

/// `1 + sign t`, `n × n`.
fn one_and(t1: &[f64], sign: f64) -> Vec<f64> {
    let (f, o, v) = ORBITALS;
    let n = f + o + v;
    let mut m = vec![0.0; n * n];
    for p in 0..n {
        m[p * n + p] = 1.0;
    }
    for i in 0..o {
        for a in 0..v {
            m[(f + o + a) * n + f + i] = sign * t1[a + v * i];
        }
    }
    m
}

/// `𝒯(X) = (1 − t) X (1 + t)`.
fn similar(x: &[f64], t1: &[f64]) -> Vec<f64> {
    let n = x.len().isqrt();
    mul(&mul(&one_and(t1, -1.0), x, n), &one_and(t1, 1.0), n)
}

/// `G = Σ_Q [2 B_Q J_Q − B_Q P B_Q]` over every row.
fn g(rows: &[Vec<f64>]) -> Vec<f64> {
    let (f, o, v) = ORBITALS;
    let (n_occ, n) = (f + o, f + o + v);
    let mut g = vec![0.0; n * n];
    for b in rows {
        let j: f64 = (0..n_occ).map(|k| b[k * n + k]).sum();
        for p in 0..n {
            for q in 0..n {
                let x: f64 = (0..n_occ).map(|k| b[p * n + k] * b[k * n + q]).sum();
                g[p * n + q] += 2.0 * b[p * n + q] * j - x;
            }
        }
    }
    g
}

/// The host's four slabs from dense rows, aux-fastest as the phase's:
/// `oo`, `vo`, `ov` and `vv`.
fn slabs(rows: &[Vec<f64>]) -> [Vec<f64>; 4] {
    let (f, o, v) = ORBITALS;
    let (n_occ, n) = (f + o, f + o + v);
    let q = rows.len();
    let mut out = [
        vec![0.0; q * o * o],
        vec![0.0; q * v * o],
        vec![0.0; q * o * v],
        vec![0.0; q * v * v],
    ];
    for (row, b) in rows.iter().enumerate() {
        for i in 0..o {
            for k in 0..o {
                out[0][row + q * (k + o * i)] = b[(f + k) * n + f + i];
            }
            for a in 0..v {
                out[1][row + q * (a + v * i)] = b[(n_occ + a) * n + f + i];
                out[2][row + q * (a + v * i)] = b[(f + i) * n + n_occ + a];
            }
        }
        for a in 0..v {
            for c in 0..v {
                out[3][row + q * (c + v * a)] = b[(n_occ + a) * n + n_occ + c];
            }
        }
    }
    out
}

/// The phase cut from `grant` run over `n_gpus` logical GPUs of card 0,
/// each share on its own thread: the four slabs and F̃. Every buffer
/// starts as NaN, so an element no task writes reads NaN.
fn run(grant: usize, n_gpus: usize, p: &Problem, t1: &[f64]) -> ([Vec<f64>; 4], Vec<f64>, usize) {
    run_into(grant, n_gpus, p, (t1, None), false)
}

/// [`run`], with `B̃_vv` written into a device copy on each GPU when
/// `on_device`, and the slab read back from GPU 0's copy; along `r1`, the
/// first-order dress instead, its three slabs (`ov` left NaN) and F̃ˣ
/// over the one-GPU F̃ at `t1`.
fn run_into(
    grant: usize,
    n_gpus: usize,
    p: &Problem,
    (t1, along): (&[f64], Option<&[f64]>),
    on_device: bool,
) -> ([Vec<f64>; 4], Vec<f64>, usize) {
    let phase = DressPhase::new(N_AUX, ORBITALS, grant).unwrap();
    let devices = vec![0; n_gpus];
    let caps = Caps::read(&devices, &vec![None; n_gpus], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, devices.clone(), false);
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
        // The first-order dress reads and writes no ov.
        let ov = if along.is_some() {
            &mut ov[..0]
        } else {
            &mut ov[..]
        };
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
        let store = [&p.store[0][..], &p.store[1][..], &p.store[2][..]];
        let out = &out;
        let device_vv = fan_out(work, |(k, gpu, mut scratch, staging, d_vv)| {
            let held = gpu.lock().unwrap();
            let ring = ForkStream::new(0);
            let (mut d, down) = match d_vv {
                Some((d, down)) => (Some(d), Some(down)),
                None => (None, None),
            };
            let len = lens[3];
            let vv = d.as_mut().map(|d| part_mut(d, 0, len));
            match along {
                None => phase.run_share(
                    (k, n_gpus),
                    &held,
                    &ring,
                    staging,
                    store,
                    t1,
                    &mut scratch,
                    out,
                    vv,
                )?,
                Some(r1) => phase.run_first_order_share(
                    (k, n_gpus),
                    &held,
                    &ring,
                    staging,
                    store,
                    (t1, r1),
                    &mut scratch,
                    out,
                    vv,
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
    let n = ORBITALS.0 + ORBITALS.1 + ORBITALS.2;
    let mut fock = vec![f64::NAN; n * n];
    match along {
        None => phase.fock(&p.eps, t1, &host[4], &mut fock),
        Some(r1) => {
            let (_, dressed, _) = run(usize::MAX, 1, p, t1);
            phase.first_order_fock(&dressed, r1, &host[4], &mut fock);
        }
    }
    let [oo, vo, ov, vv, _] = <[Vec<f64>; 5]>::try_from(host).unwrap();
    ([oo, vo, ov, vv], fock, phase.width())
}

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |m, y| m.max(y.abs()))
}

/// The host's dense dressing of every row, its slabs and its
/// `F̃ = 𝒯(ε − G) + G̃`.
fn reference(p: &Problem) -> ([Vec<f64>; 4], Vec<f64>) {
    let n = p.eps.len();
    let dressed: Vec<Vec<f64>> = p.dense.iter().map(|b| similar(b, &p.t1)).collect();
    let mut want = slabs(&dressed);
    want[2] = slabs(&p.dense)[2].clone();
    let mut eps_minus_g: Vec<f64> = g(&p.dense).iter().map(|x| -x).collect();
    for q in 0..n {
        eps_minus_g[q * n + q] += p.eps[q];
    }
    let fock: Vec<f64> = similar(&eps_minus_g, &p.t1)
        .iter()
        .zip(g(&dressed))
        .map(|(a, b)| a + b)
        .collect();
    (want, fock)
}

/// The bar on F̃: each element of G or G̃ sums `3 n_occ` products of
/// elements at most `max|B̃|` a row over `n_aux` rows, and its rounding in
/// any order is `(n_aux + n_mo) ε` of that sum's magnitude bound; 𝒯 adds
/// an orbital sum of it.
fn fock_bar(p: &Problem) -> f64 {
    let (f, o, v) = ORBITALS;
    let n = f + o + v;
    let big = p
        .dense
        .iter()
        .map(|b| largest(&similar(b, &p.t1)).max(largest(b)))
        .fold(0.0, f64::max);
    (N_AUX + 2 * n) as f64 * f64::EPSILON * 3.0 * (f + o) as f64 * N_AUX as f64 * big * big
}

/// `docs/rules/cc.md`, "The DF-CCSD energy": every dressed slab against the
/// host's dense `(1 − t) B_Q (1 + t)` within `n_mo ε` times the slab's
/// largest element, the two gemms' rounding over an orbital sum; `B_ov`
/// exactly the store's; F̃ within [`fock_bar`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_dressed_slabs_and_fock_match_the_hosts_dense_dressing() {
    let p = problem();
    let (got, fock, width) = run(usize::MAX, 1, &p, &p.t1);
    assert_eq!(width, N_AUX);
    let (want, want_fock) = reference(&p);
    let n = p.eps.len();
    for (name, (got, want)) in ["oo", "vo", "ov", "vv"].iter().zip(got.iter().zip(&want)) {
        let bar = if *name == "ov" {
            0.0
        } else {
            n as f64 * f64::EPSILON * largest(want)
        };
        let err = got
            .iter()
            .zip(want)
            .fold(0.0, |m: f64, (a, b)| m.max((a - b).abs()));
        assert!(err <= bar, "{name}: {err:e} against the bar {bar:e}");
        eprintln!("{name}: {err:e} against {bar:e}");
    }
    let bar = fock_bar(&p);
    let err = fock
        .iter()
        .zip(&want_fock)
        .fold(0.0, |m: f64, (a, b)| m.max((a - b).abs()));
    assert!(err <= bar, "F̃: {err:e} against the bar {bar:e}");
    eprintln!("F̃: {err:e} against {bar:e}");
}

/// `t1 = 0` gives the store's blocks unpacked, exactly: `1 ± t` is the
/// identity, and a product by one plus zeros is exact; F̃ is `diag(ε)`
/// exactly, G̃ and `𝒯(G)` the same arithmetic over the same numbers.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn t1_zero_gives_the_stores_blocks_exactly() {
    let p = problem();
    let zero = vec![0.0; p.t1.len()];
    let (got, fock, _) = run(usize::MAX, 1, &p, &zero);
    let want = slabs(&p.dense);
    for (name, (got, want)) in ["oo", "vo", "ov", "vv"].iter().zip(got.iter().zip(&want)) {
        assert!(got == want, "{name}: not the store's block");
    }
    let n = p.eps.len();
    for a in 0..n {
        for b in 0..n {
            let want = if a == b { p.eps[a] } else { 0.0 };
            assert_eq!(fock[a * n + b], want, "F̃({a}, {b})");
        }
    }
}

/// `docs/rules/cc.md`, "The DF-CCSD energy": the narrowest batch, one aux
/// row, dealt over two logical GPUs of one card is the widest one-GPU
/// run's slabs exactly, a row's two gemms the same whatever the batch and
/// the GPU; its F̃ is the one-GPU run's at the same width exactly, the
/// shares added in batch order, and the widest's within [`fock_bar`], its
/// sums over the batch's rows reassociated.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_narrowest_batch_on_two_gpus_is_the_widest_one_gpu_run() {
    let p = problem();
    let least = DressPhase::least_bytes(N_AUX, ORBITALS);
    let (wide, wide_fock, _) = run(usize::MAX, 1, &p, &p.t1);
    let (narrow, narrow_fock, width) = run(least, 2, &p, &p.t1);
    let (_, one_gpu_fock, _) = run(least, 1, &p, &p.t1);
    assert_eq!(width, 1);
    for (name, (a, b)) in ["oo", "vo", "ov", "vv"]
        .iter()
        .zip(narrow.iter().zip(&wide))
    {
        assert!(
            a == b,
            "{name}: the narrowest two-GPU run's slab is not the widest run's"
        );
    }
    assert!(narrow_fock == one_gpu_fock, "F̃ moved with the GPU count");
    let bar = fock_bar(&p);
    let err = narrow_fock
        .iter()
        .zip(&wide_fock)
        .fold(0.0, |m: f64, (a, b)| m.max((a - b).abs()));
    assert!(
        err <= bar,
        "F̃ narrowest against widest: {err:e} against {bar:e}"
    );
}

/// `B̃_vv` written by the phase into a device copy, on one GPU at the
/// widest batch and at one aux row a batch, is the host slab the same run
/// writes otherwise, exactly: the same permute of the same rows, into a
/// strided block of the copy rather than the staging. The three host
/// slabs and F̃ are the host run's exactly too.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn b_vv_on_the_device_is_the_host_slab() {
    let p = problem();
    for grant in [usize::MAX, DressPhase::least_bytes(N_AUX, ORBITALS)] {
        let (host, host_fock, _) = run(grant, 1, &p, &p.t1);
        let (device, device_fock, width) = run_into(grant, 1, &p, (&p.t1, None), true);
        for (name, (a, b)) in ["oo", "vo", "ov", "vv"]
            .iter()
            .zip(device.iter().zip(&host))
        {
            assert!(
                a == b,
                "{name} at batches of {width}: the device run's is not the host's"
            );
        }
        assert!(device_fock == host_fock, "F̃ at batches of {width}");
    }
}

/// A singles vector at a tenth of B's scale, another seed than `t1`'s.
fn singles_vector() -> Vec<f64> {
    let (_, o, v) = ORBITALS;
    seeded(o * v, 13).iter().map(|x| 0.1 * x).collect()
}

/// `‖a − b‖ / ‖b‖` over every element.
fn relative(a: &[f64], b: &[f64]) -> f64 {
    let diff: f64 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let norm: f64 = b.iter().map(|y| y * y).sum();
    (diff / norm).sqrt()
}

/// `docs/rules/cc.md`, "EOM-CCSD": the first-order blocks are
/// `[dress(t1 + h x) − dress(t1 − h x)] / 2h` at h = 1, within 1e-10
/// relative in each slab's 2-norm (`docs/eom_ccsd.md`, "The bars"). The
/// dressing is quadratic in t1, so the difference is exact but for
/// rounding: each dressed element carries `n_mo ε` of B's scale, which
/// the difference keeps, against a first-order block of a tenth of it.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_first_order_blocks_are_the_dressings_central_difference() {
    let p = problem();
    let r1 = singles_vector();
    let plus: Vec<f64> = p.t1.iter().zip(&r1).map(|(t, r)| t + r).collect();
    let minus: Vec<f64> = p.t1.iter().zip(&r1).map(|(t, r)| t - r).collect();
    let (up, _, _) = run(usize::MAX, 1, &p, &plus);
    let (down, _, _) = run(usize::MAX, 1, &p, &minus);
    let (got, _, _) = run_into(usize::MAX, 1, &p, (&p.t1, Some(&r1)), false);
    for (slab, name) in [(0, "oo"), (1, "vo"), (3, "vv")] {
        let want: Vec<f64> = up[slab]
            .iter()
            .zip(&down[slab])
            .map(|(a, b)| (a - b) / 2.0)
            .collect();
        let err = relative(&got[slab], &want);
        eprintln!("{name}: {err:e} relative");
        assert!(err <= 1e-10, "B̃ˣ_{name}: {err:e} against 1e-10");
    }
    assert!(got[2].iter().all(|x| x.is_nan()), "ov was written");
}

/// `x`, `n_mo × n_mo`, whose one block is `x_ai = R_i^a`.
fn singles(r1: &[f64]) -> Vec<f64> {
    let mut x = one_and(r1, 1.0);
    let n = x.len().isqrt();
    for p in 0..n {
        x[p * n + p] = 0.0;
    }
    x
}

/// The first-order dress, at the narrowest batch dealt over two logical
/// GPUs of one card and at the widest on one GPU with `B̃ˣ_vv` written into
/// a device copy, each against the host's
/// dense `B̃ˣ_Q = B̃_Q x − x B̃_Q` and `F̃ˣ = [F̃, x] + Σ_Q (2 J̃ˣ_Q B̃_Q −
/// B̃_Q x B̃_Q)` (`docs/eom_ccsd.md`, "The first-order dress"). Each slab
/// element is a sum of at most `n_mo` products of a dressed element and an
/// element of R, the dressed one already `n_mo ε` of B's scale from the
/// host's: the bar is `2 n_mo² ε max|B̃| max|R|`. Each F̃ˣ element sums
/// `3 n_aux n_act n_vir` products of two dressed elements and one of R,
/// rounded in any order within `(n_aux + n_act n_vir + n_mo) ε` of that
/// sum's magnitude bound, beside the commutator's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_first_order_dress_matches_the_hosts_commutator() {
    let p = problem();
    let r1 = singles_vector();
    let least = DressPhase::least_bytes(N_AUX, ORBITALS);
    for (grant, n_gpus, on_device) in [(least, 2, false), (usize::MAX, 1, true)] {
        let (got, fock, width) = run_into(grant, n_gpus, &p, (&p.t1, Some(&r1)), on_device);
        eprintln!("batches of {width} on {n_gpus} GPU(s), B̃ˣ_vv on the device: {on_device}");
        check_first_order(&p, &r1, &got, &fock);
    }
}

/// One run's first-order slabs and F̃ˣ against the host's, at the bars of
/// [`the_first_order_dress_matches_the_hosts_commutator`].
fn check_first_order(p: &Problem, r1: &[f64], got: &[Vec<f64>; 4], got_fock: &[f64]) {
    let (f, o, v) = ORBITALS;
    let n = f + o + v;
    let x = singles(r1);
    let dressed: Vec<Vec<f64>> = p.dense.iter().map(|b| similar(b, &p.t1)).collect();
    let first: Vec<Vec<f64>> = dressed
        .iter()
        .map(|b| {
            let (bx, xb) = (mul(b, &x, n), mul(&x, b, n));
            bx.iter().zip(&xb).map(|(a, c)| a - c).collect()
        })
        .collect();
    let want = slabs(&first);
    let big = dressed.iter().map(|b| largest(b)).fold(0.0, f64::max);
    let r_big = largest(r1);
    let bar = 2.0 * (n * n) as f64 * f64::EPSILON * big * r_big;
    for (slab, name) in [(0, "oo"), (1, "vo"), (3, "vv")] {
        let err = got[slab]
            .iter()
            .zip(&want[slab])
            .fold(0.0, |m: f64, (a, b)| m.max((a - b).abs()));
        eprintln!("{name}: {err:e} against {bar:e}");
        assert!(err <= bar, "B̃ˣ_{name}: {err:e} against the bar {bar:e}");
    }
    // F̃ˣ on the host: [F̃, x] at the host's F̃, then the Fock build of x
    // over the dressed rows.
    let (_, fock) = reference(p);
    let mut want_fock: Vec<f64> = mul(&fock, &x, n)
        .iter()
        .zip(mul(&x, &fock, n))
        .map(|(a, c)| a - c)
        .collect();
    for (b, bt) in p.dense.iter().zip(&dressed) {
        let jx: f64 = (0..o)
            .flat_map(|k| (0..v).map(move |c| (k, c)))
            .map(|(k, c)| b[(f + k) * n + f + o + c] * r1[c + v * k])
            .sum();
        let xb = mul(&mul(bt, &x, n), bt, n);
        for (y, (d, e)) in want_fock.iter_mut().zip(bt.iter().zip(&xb)) {
            *y += 2.0 * jx * d - e;
        }
    }
    let commutator = 2.0 * (n * n) as f64 * f64::EPSILON * largest(&fock) * r_big * n as f64;
    let bar = (N_AUX + o * v + n) as f64
        * f64::EPSILON
        * 3.0
        * (N_AUX * o * v) as f64
        * big
        * big
        * r_big
        + commutator
        + fock_bar(p) * r_big * n as f64;
    let err = got_fock
        .iter()
        .zip(&want_fock)
        .fold(0.0, |m: f64, (a, b)| m.max((a - b).abs()));
    eprintln!("F̃ˣ: {err:e} against {bar:e}");
    assert!(err <= bar, "F̃ˣ: {err:e} against the bar {bar:e}");
}
