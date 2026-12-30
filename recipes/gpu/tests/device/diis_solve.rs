//! `diis_solve`, the bordered DIIS solve on GPU 0: the coefficients of two
//! orthogonal residuals, and a singular subspace's unit selector.

#![expect(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger, Plain};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Stream};
use fb_recipes::diis::diis_solve;

/// A real ledger on device 0, for the buffers.
fn ledger() -> Ledger {
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    Ledger::new(caps, Backing::Real, vec![0], false)
}

/// `data` uploaded into a device buffer.
fn device<T: Plain>(budget: &Budget<'_>, stream: &Stream, data: &[T]) -> DeviceBuf<T> {
    let mut d = budget.device::<T>(0, data.len());
    let mut p = budget.pinned::<T>(0, data.len());
    p.copy_from_slice(data);
    drop(stream.upload(&mut d, p).unwrap().sync().unwrap());
    d
}

/// `d` downloaded, after the stream drains.
fn read<T: Plain>(budget: &Budget<'_>, stream: &Stream, d: &DeviceBuf<T>) -> Vec<T> {
    let host = budget.pinned::<T>(0, d.len());
    stream.download(host, d).unwrap().sync().unwrap().to_vec()
}

/// Two residuals of squared norms 1 and 4, orthogonal: the coefficients
/// minimising `|c_0 e_0 + c_1 e_1|` on `c_0 + c_1 = 1` are proportional to
/// the inverse norms squared, 0.8 and 0.2, within a few ulps of an order-3
/// elimination (1e-14); a zero Gram is singular and gives the unit
/// selector at `newest`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn diis_solve_weighs_residuals_by_their_inverse_norms() {
    fb_recipes::check_library().unwrap();
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let held = gpu.lock().unwrap();
    let stream = held.stream();
    // The Gram at leading dimension 3, of which two columns are read.
    let gram = device(&budget, stream, &[1.0, 0.0, 0.0, 0.0, 4.0, 0.0]);
    let mut coeff = device(&budget, stream, &[f64::NAN; 2]);
    let mut flag = device(&budget, stream, &[-1i32]);
    diis_solve(&held, 2, 3, 1, &gram, &mut coeff, &mut flag).unwrap();
    let stream = held.stream();
    let (c, singular) = (read(&budget, stream, &coeff), read(&budget, stream, &flag));
    assert_eq!(singular, [0]);
    assert!(
        (c[0] - 0.8).abs() < 1e-14 && (c[1] - 0.2).abs() < 1e-14,
        "{c:?}"
    );

    let zero = device(&budget, stream, &[0.0; 6]);
    diis_solve(&held, 2, 3, 1, &zero, &mut coeff, &mut flag).unwrap();
    let stream = held.stream();
    let (c, singular) = (read(&budget, stream, &coeff), read(&budget, stream, &flag));
    assert_eq!((c, singular), (vec![0.0, 1.0], vec![1]));
}

/// A history of `m` pairs from fixed vectors standing for F and D (`F_i =
/// H + A d_i`, A positive definite, so the model is convex on the
/// simplex): energies `d_i·h + ½ d_i·A d_i` and traces `tr(F_i D_j)`.
fn history(m: usize, seed: usize) -> (Vec<f64>, Vec<f64>) {
    const LEN: usize = 6;
    let r = |at: usize| ((at * 7919 + seed * 104_729) % 1013) as f64 / 1013.0 - 0.5;
    let d: Vec<Vec<f64>> = (0..m)
        .map(|i| (0..LEN).map(|k| r(i * LEN + k)).collect())
        .collect();
    let h: Vec<f64> = (0..LEN).map(|k| 0.3 * r(1000 + k)).collect();
    // A = 1 + 0.1 (symmetric pseudo-random).
    let a = |p: usize, q: usize| {
        f64::from(u8::from(p == q)) + 0.1 * r(2000 + p.min(q) * LEN + p.max(q))
    };
    let f: Vec<Vec<f64>> = d
        .iter()
        .map(|di| {
            (0..LEN)
                .map(|p| h[p] + (0..LEN).map(|q| a(p, q) * di[q]).sum::<f64>())
                .collect()
        })
        .collect();
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
    let e = (0..m)
        .map(|i| 0.5 * (dot(&d[i], &h) + dot(&d[i], &f[i])))
        .collect();
    let mut t = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..m {
            t[i + j * m] = dot(&f[i], &d[j]);
        }
    }
    (e, t)
}

/// The model energy at `c` from `e` and `t`.
fn model(e: &[f64], t: &[f64], c: &[f64]) -> f64 {
    let m = e.len();
    let mut v: f64 = (0..m).map(|i| c[i] * e[i]).sum();
    for i in 0..m {
        for j in 0..m {
            v -= 0.25 * c[i] * c[j] * (t[i + i * m] + t[j + j * m] - t[i + j * m] - t[j + i * m]);
        }
    }
    v
}

/// `ediis_solve` over a history of `m` at residual norm `eps` (the Gram's
/// newest diagonal at unit scale), the blend's thresholds `1e-4` and
/// `1e-1`, from CDIIS coefficients `cdiis`: (`c^E`, the blend, `E(c)`).
fn solve(e: &[f64], t: &[f64], eps: f64, cdiis: &[f64]) -> (Vec<f64>, Vec<f64>, f64) {
    let m = e.len();
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let held = gpu.lock().unwrap();
    let stream = held.stream();
    let mut gram = vec![0.0; m * m];
    gram[(m - 1) * m + m - 1] = eps * eps;
    let (energies, traces, gram) = (
        device(&budget, stream, e),
        device(&budget, stream, t),
        device(&budget, stream, &gram),
    );
    let mut coeff = device(&budget, stream, cdiis);
    let mut ediis = device(&budget, stream, &vec![f64::NAN; m]);
    let mut value = device(&budget, stream, &[f64::NAN]);
    fb_recipes::diis::ediis_solve(
        &held,
        m,
        m,
        m - 1,
        &energies,
        &traces,
        &gram,
        (1.0, 1e-4, 1e-1),
        &mut coeff,
        &mut ediis,
        &mut value,
    )
    .unwrap();
    let stream = held.stream();
    (
        read(&budget, stream, &ediis),
        read(&budget, stream, &coeff),
        read(&budget, stream, &value)[0],
    )
}

/// The EDIIS solve's coefficients are a point of the simplex (`c_i ≥ 0`,
/// `Σ c_i = 1` within 1e-14, a sum of at most 16 rounded terms) and its
/// least model energy: its `E(c)` is the host's at that point within
/// 1e-12, and no vertex nor any of 20,000 points of the simplex on a grid
/// (`m = 4` at steps of 1/40, every point exactly) is lower by more than
/// 1e-12, the model's rounding at energies of order 1. At `m = 16`, the
/// largest history, the same simplex conditions hold.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ediis_solve_finds_the_least_model_energy_on_the_simplex() {
    fb_recipes::check_library().unwrap();
    for seed in 0..3 {
        let (e, t) = history(4, seed);
        let (c, _, value) = solve(&e, &t, 1.0, &[0.25; 4]);
        println!("seed {seed}: c^E = {c:?}, E(c) = {value}");
        assert!(c.iter().all(|&x| x >= 0.0), "{c:?}");
        assert!((c.iter().sum::<f64>() - 1.0).abs() <= 1e-14, "{c:?}");
        assert!((model(&e, &t, &c) - value).abs() <= 1e-12);
        let steps = 40;
        for a in 0..=steps {
            for b in 0..=steps - a {
                for d in 0..=steps - a - b {
                    let p = [a, b, d, steps - a - b - d].map(|k| f64::from(k) / f64::from(steps));
                    assert!(model(&e, &t, &p) >= value - 1e-12, "{p:?} lower than {c:?}");
                }
            }
        }
    }
    let (e, t) = history(16, 7);
    let (c, _, value) = solve(&e, &t, 1.0, &[1.0 / 16.0; 16]);
    assert!(c.iter().all(|&x| x >= 0.0), "{c:?}");
    assert!((c.iter().sum::<f64>() - 1.0).abs() <= 1e-14, "{c:?}");
    assert!((model(&e, &t, &c) - value).abs() <= 1e-12);
    for (i, v) in e.iter().enumerate() {
        assert!(*v >= value - 1e-12, "vertex {i} lower");
    }
}

/// The blend's ends are bitwise: above `ediis_above` the coefficients are
/// EDIIS's, below `cdiis_below` the CDIIS ones handed in, untouched; between
/// them, `w c^E + (1 − w) c^C` at `w = ε / ediis_above`, within an ulp or
/// two (1e-15). A history past 16 is refused before anything is read.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ediis_solve_blends_by_the_residuals_norm() {
    fb_recipes::check_library().unwrap();
    let (e, t) = history(4, 1);
    let cdiis = [0.7, -0.4, 0.2, 0.5];
    let (ce, above, _) = solve(&e, &t, 0.5, &cdiis);
    assert_eq!(above, ce);
    let (_, below, _) = solve(&e, &t, 1e-5, &cdiis);
    assert_eq!(below, cdiis);
    let (ce, between, _) = solve(&e, &t, 0.03, &cdiis);
    for i in 0..4 {
        let want = 0.3 * ce[i] + 0.7 * cdiis[i];
        assert!(
            (between[i] - want).abs() <= 1e-15,
            "{i}: {} {want}",
            between[i]
        );
    }

    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let held = gpu.lock().unwrap();
    let stream = held.stream();
    let big = device(&budget, stream, &[0.0; 17 * 17]);
    let mut out = device(&budget, stream, &[0.0; 17]);
    let mut out2 = device(&budget, stream, &[0.0; 17]);
    let mut one = device(&budget, stream, &[0.0]);
    let refused = fb_recipes::diis::ediis_solve(
        &held,
        17,
        17,
        0,
        &big,
        &big,
        &big,
        (1.0, 1e-4, 1e-1),
        &mut out,
        &mut out2,
        &mut one,
    );
    assert!(refused.is_err());
}

/// An empty subspace is the launcher's refusal, an error before anything
/// is read, with no Gram to hold. Catches a solve of no pair handed to
/// the kernel, or a Gram's extent at no pair taken as one column's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn diis_solve_refuses_an_empty_subspace() {
    fb_recipes::check_library().unwrap();
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let held = gpu.lock().unwrap();
    let stream = held.stream();
    let mut coeff = device(&budget, stream, &[0.0]);
    let mut flag = device(&budget, stream, &[-1i32]);
    let none = budget.device::<f64>(0, 0);
    let refused = diis_solve(&held, 0, 1, 0, &none, &mut coeff, &mut flag);
    assert!(refused.is_err(), "an empty subspace was solved");
}
