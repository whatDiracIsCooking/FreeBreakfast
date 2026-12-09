//! `fb_mcscf::rotation::exp` on GPU 0 (tier 4): `exp(κ)` of a full real
//! antisymmetric κ, orthogonal and equal to its Taylor series.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's host arrays, and it reads its result back on the host: the harness waits, \
              not a task"
)]

use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Stream};
use fb_mcscf::rotation::{exp, scratch_len};

/// `data` uploaded into a device buffer.
fn device(budget: &Budget<'_>, stream: &Stream, data: &[f64]) -> DeviceBuf<f64> {
    let mut d = budget.device::<f64>(0, data.len());
    let mut p = budget.pinned::<f64>(0, data.len());
    p.copy_from_slice(data);
    drop(stream.upload(&mut d, p).unwrap().sync().unwrap());
    d
}

/// `d` read back to the host, after `stream` drains.
fn read(budget: &Budget<'_>, stream: &Stream, d: &impl DeviceSlice<f64>) -> Vec<f64> {
    let host = budget.pinned::<f64>(0, d.len());
    stream.download(host, d).unwrap().sync().unwrap().to_vec()
}

/// A fixed pseudo-random entry in ±½.
fn entry(seed: usize, at: usize) -> f64 {
    ((seed * 104_729 + at * 7919) % 1013) as f64 / 1013.0 - 0.5
}

/// An `n × n` column-major antisymmetric κ of fixed pseudo-random entries,
/// scaled to Frobenius norm `norm`.
fn antisymmetric(n: usize, seed: usize, norm: f64) -> Vec<f64> {
    let mut k = vec![0.0; n * n];
    for j in 0..n {
        for i in j + 1..n {
            let x = entry(seed, i + n * j);
            (k[i + n * j], k[j + n * i]) = (x, -x);
        }
    }
    let scale = norm / k.iter().map(|x| x * x).sum::<f64>().sqrt();
    k.iter().map(|x| x * scale).collect()
}

/// `a b`, both `n × n` column-major.
fn product(n: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; n * n];
    for j in 0..n {
        for l in 0..n {
            let blj = b[l + n * j];
            for i in 0..n {
                c[i + n * j] += a[i + n * l] * blj;
            }
        }
    }
    c
}

/// `Σ κ^k / k!` on the host, summed until a term's largest element is
/// under 1e-20: past `‖κ‖₂ ≤ ‖κ‖_F ≤ 1` the tail after it is smaller still.
fn taylor(n: usize, kappa: &[f64]) -> Vec<f64> {
    let identity: Vec<f64> = (0..n * n)
        .map(|at| if at % (n + 1) == 0 { 1.0 } else { 0.0 })
        .collect();
    let (mut sum, mut term) = (identity.clone(), identity);
    for k in 1.. {
        term = product(n, &term, kappa)
            .into_iter()
            .map(|x| x / k as f64)
            .collect();
        sum.iter_mut().zip(&term).for_each(|(s, t)| *s += t);
        if term.iter().all(|t| t.abs() < 1e-20) {
            break;
        }
    }
    sum
}

/// At n of 2, 7 and 100 and `‖κ‖_F` of 1e-6, 0.1 and 1, `exp(κ)` is
/// orthogonal, `‖exp(κ)ᵀ exp(κ) − 1‖_max ≤ 1e-13`, syevd's backward error
/// `n ε ‖κ‖²` (2.2e-14 at n = 100, ‖κ‖ = 1) with the gemms' own `n ε`
/// beside it; and it is the host's Taylor series to 1e-12, its rounding,
/// `n ε` again, under that bar with two orders to spare. The smallest
/// norm takes `sin θ / θ`'s series, each θ² under 1e-12. One run each,
/// the bars by that analysis (`docs/testing.md`, "Acceptance criteria:
/// one run, a bar from analysis").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn exp_kappa_is_orthogonal_and_its_series() {
    fb_core_gpu::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for n in [2, 7, 100] {
        let len = scratch_len(n, |k| gpu.syevd_lwork(k)).unwrap();
        let mut scratch = budget.device::<f64>(0, len);
        let mut info = budget.device::<i32>(0, 1);
        for (seed, norm) in [1e-6, 0.1, 1.0].into_iter().enumerate() {
            let at = format!("n {n}, ‖κ‖_F {norm}");
            let kappa = antisymmetric(n, seed + 1, norm);
            let kappa_d = device(&budget, gpu.stream(), &kappa);
            let mut u_d = device(&budget, gpu.stream(), &vec![f64::NAN; n * n]);
            let (host, host_info) = (budget.pinned::<f64>(0, 2 * n), budget.pinned::<i32>(0, 1));
            let (up, host_info) = exp(
                &gpu,
                n,
                &kappa_d,
                &mut scratch,
                &mut info,
                host,
                host_info,
                &mut u_d,
            )
            .unwrap();
            assert_eq!(host_info[0], 0, "{at}");
            drop(up.sync().unwrap());
            let u = read(&budget, gpu.stream(), &u_d);

            let ut: Vec<f64> = (0..n * n).map(|a| u[a / n + n * (a % n)]).collect();
            let gram = product(n, &ut, &u);
            let off = (0..n * n)
                .map(|a| (gram[a] - if a % (n + 1) == 0 { 1.0 } else { 0.0 }).abs())
                .fold(0.0, f64::max);
            assert!(off <= 1e-13, "‖UᵀU − 1‖_max = {off:e} at {at}");

            let series = taylor(n, &kappa);
            let error = u
                .iter()
                .zip(&series)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(
                error <= 1e-12,
                "‖exp(κ) − Σ κ^k/k!‖_max = {error:e} at {at}"
            );
        }
    }
}
