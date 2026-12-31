//! `fb_ci::singlets::DeviceSinglets` on GPU 0 (tier 4), against the host
//! oracle's S² (`oracles/`): a vector put back is a singlet, and a singlet
//! is put back to itself.

#![expect(clippy::unwrap_used, reason = "a test binary")]
#![expect(clippy::cast_possible_truncation, reason = "test sizes are literals")]
#![expect(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

mod oracles;

use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2};

use fb_ci::singlets::SingletSpans;
use fb_ci::strings::StringSet;
use fb_core::primitives::{lower_index, max_abs, triangle_len};
use fb_core::testing::{Seeded, max_abs_diff};
use fb_core_gpu::budget::{Kind, Layout};
use fb_core_gpu::device::GpuResources;
use fb_core_gpu::testing::ledger;
use oracles::host_spin_square;

/// S² of the packed vector `x`, packed.
fn spin_square(set: &StringSet, x: &[f64]) -> Vec<f64> {
    let m = set.count();
    let full: Vec<f64> = (0..m * m)
        .map(|e| {
            let (a, b) = (e / m, e % m);
            x[lower_index(a.max(b), a.min(b))] * if a == b { 1.0 } else { FRAC_1_SQRT_2 }
        })
        .collect();
    let y = host_spin_square(set, set, &full);
    (0..m)
        .flat_map(|a| (0..=a).map(move |b| (a, b)))
        .map(|(a, b)| y[a * m + b] * if a == b { 1.0 } else { SQRT_2 })
        .collect()
}

/// The singlet part of the packed `x`: S = 2, 4, … up to `most` taken out,
/// each by `1 − S² / S(S + 1)`.
fn singlet_part(set: &StringSet, mut x: Vec<f64>, most: usize) -> Vec<f64> {
    for s in (2..=most).step_by(2) {
        let y = spin_square(set, &x);
        for (x, y) in x.iter_mut().zip(y) {
            *x -= y / (s * (s + 1)) as f64;
        }
    }
    x
}

/// The norm of S² on `x` over `d`, at unit norm.
fn divided(set: &StringSet, x: &[f64], d: &[f64]) -> f64 {
    let y: Vec<f64> = x.iter().zip(d).map(|(x, d)| x / d).collect();
    let norm = |v: &[f64]| v.iter().map(|v| v * v).sum::<f64>().sqrt();
    norm(&spin_square(set, &y)) / norm(&y)
}

/// Two vectors a set, one a singlet by the oracle's projector and one of
/// every even spin. The first comes back itself and the second a singlet,
/// `S² x = 0`, each at 1e-12: a row reads at most C(8, 4) − C(8, 3) = 14
/// pivots at coefficients of at most a few, and S² sums a few tens of terms
/// of order one. Put back again both are as they were, 1e-14, the pivots
/// being left alone; and the singlet over a diagonal averaged over each
/// configuration is one still, at 1e-12, where the plain one's is not.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_vector_put_back_is_a_singlet_and_a_singlet_itself() {
    fb_core_gpu::check_library().unwrap();
    fb_ci::check_library().unwrap();
    for (n, e) in [(4, 2), (5, 1), (6, 3), (7, 4), (8, 4)] {
        let set = StringSet::new(n, e).unwrap();
        let length = triangle_len(set.count());
        let mut rng = Seeded::splitmix64(7429 + n as u64);
        let any = rng.uniform(length);
        let singlet = singlet_part(&set, rng.uniform(length), e.min(n - e));
        let ledger = ledger(&[0]).unwrap();
        let budget = ledger.budget("test");
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let spans = SingletSpans::new(&mut device, &mut pinned, set.singlets().unwrap());
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let mut x = budget.device::<f64>(0, 2 * length);
        let mut staging = budget.pinned::<f64>(0, 2 * length);
        ledger.finish(&["test"], &[vec![]]).unwrap();
        let lease = ledger.lease("test");
        let gpu = GpuResources::new(0, 0);
        let gpu = gpu.lock().unwrap();

        staging[..length].copy_from_slice(&singlet);
        staging[length..].copy_from_slice(&any);
        let mut singlets = spans.carve(&lease, 0);
        singlets.upload(&gpu).unwrap();
        let staging = gpu.stream().upload(&mut x, staging).unwrap();
        let staging = staging.sync().unwrap();
        singlets.put_back(&gpu, &mut x).unwrap();
        let staging = gpu.stream().download(staging, &x).unwrap().sync().unwrap();
        let got = staging.to_vec();
        singlets.put_back(&gpu, &mut x).unwrap();
        let again = gpu.stream().download(staging, &x).unwrap().sync().unwrap();
        let moved = max_abs_diff(&again, &got);
        assert!(moved <= 1e-14, "n {n}, N {e}: put back again, {moved:e}");

        let plain: Vec<f64> = rng.uniform(length).iter().map(|v| 3.0 + v).collect();
        let mut averaged = plain.clone();
        set.singlets().unwrap().average(&mut averaged);
        let by_mean = divided(&set, &got[length..], &averaged);
        assert!(by_mean <= 1e-12, "n {n}, N {e}: over the mean {by_mean:e}");
        let by_own = divided(&set, &got[length..], &plain);
        assert!(e < 2 || by_own > 1e-3, "n {n}, N {e}: {by_own:e}");

        let off = max_abs_diff(&got[..length], &singlet);
        assert!(off <= 1e-12, "n {n}, N {e}: a singlet moved by {off:e}");
        let s2 = max_abs(&spin_square(&set, &got[length..]));
        assert!(s2 <= 1e-12, "n {n}, N {e}: S² x is {s2:e}");
        let moved = max_abs_diff(&got[length..], &any);
        assert!(
            e < 2 || moved > 0.1,
            "n {n}, N {e}: moved by {moved:e} alone"
        );
    }
}
