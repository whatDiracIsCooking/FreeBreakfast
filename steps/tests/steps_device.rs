//! The steps on a card (tier 4, device 0): water (with the metric over
//! cc-pVDZ-JKFIT) and benzene in cc-pVDZ set up, budgeted and run
//! once, X = S^(-1/2) brought back and held against the host's from the
//! same S, and the orthogonalizer's scratch apart from every step
//! unordered with it in the real plan's table.
//!
//! The reference is cyclic Jacobi on the host's S, then `V diag(w^(-1/2))
//! Vᵀ`. The bar is fixed by analysis, one run: X moves by about
//! `½ λ_min^(-3/2)` per unit of backward error in S, so its error relative
//! to its largest element, `λ_min^(-1/2)`, is the eigensolve's backward
//! error relative to `‖S‖₂` times `κ₂(S) / 2`. A Householder eigensolve's
//! backward error is a modest multiple of `ε ‖S‖₂` (the worst-case bound
//! carries a factor `n` that is not seen in practice), and `κ₂(S)` is
//! 2.5e2 for water and 2.4e4 for benzene in cc-pVDZ (printed), so the
//! error is about `ε κ₂ / 2 ≈ 3e-12` at benzene, and 1e-10 of the largest
//! element, the issue's bar, holds over a decade of margin, Jacobi's own
//! error, `ε κ₂`-sized too, inside it.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's host reference, outside any step's run"
)]

mod common;

use fb_core_gpu::budget::{Backing, device_margin};
use fb_core_gpu::flow::{Bus, Executor};
use fb_steps::{EIGENVALUE_FLOOR, MainBus, OrthogonalizerStep, plan};

use common::{fast_tests, max_abs, max_abs_difference};

/// The bar: X's error relative to its largest element.
const BAR: f64 = 1e-10;

/// The eigenvalues (ascending) and eigenvectors (column-major) of the
/// symmetric `n × n` `a`, by cyclic Jacobi to round-off.
fn jacobi(mut a: Vec<f64>, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i + n * i] = 1.0;
    }
    for _ in 0..100 {
        let off: f64 = (0..n)
            .flat_map(|j| (0..j).map(move |i| (i, j)))
            .map(|(i, j)| a[i + n * j] * a[i + n * j])
            .sum();
        if off < 1e-32 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p + n * q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (a[q + n * q] - a[p + n * p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[k + n * p], a[k + n * q]);
                    a[k + n * p] = c * akp - s * akq;
                    a[k + n * q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p + n * k], a[q + n * k]);
                    a[p + n * k] = c * apk - s * aqk;
                    a[q + n * k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k + n * p], v[k + n * q]);
                    v[k + n * p] = c * vkp - s * vkq;
                    v[k + n * q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[i + n * i].total_cmp(&a[j + n * j]));
    let values = order.iter().map(|&i| a[i + n * i]).collect();
    let vectors = order
        .iter()
        .flat_map(|&j| v[n * j..n * (j + 1)].to_vec())
        .collect();
    (values, vectors)
}

/// The host's S^(-1/2) of the packed `s`, and κ₂(S).
fn host_x(packed: &[f64], n: usize) -> (Vec<f64>, f64) {
    let mut s = vec![0.0; n * n];
    for p in 0..n {
        for q in 0..=p {
            let v = packed[p * (p + 1) / 2 + q];
            s[p + n * q] = v;
            s[q + n * p] = v;
        }
    }
    let (w, v) = jacobi(s, n);
    let scale: Vec<f64> = w
        .iter()
        .map(|&w| {
            if w <= EIGENVALUE_FLOOR {
                0.0
            } else {
                1.0 / w.sqrt()
            }
        })
        .collect();
    let mut x = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            x[i + n * j] = (0..n).map(|k| v[i + n * k] * scale[k] * v[j + n * k]).sum();
        }
    }
    (x, w[n - 1] / w[0])
}

/// `xyz` in cc-pVDZ, with `[eri]` over `aux` when given, set up on device
/// 0, budgeted and run once; X against the host's, and the orthogonalizer's
/// scratch apart from the `unordered` steps' in the plan's table.
fn x_against_the_host(xyz: &str, aux: Option<&str>, unordered: usize) {
    let executor = Executor::new(4);
    let config = common::config(xyz, "cc-pvdz", aux);
    let plan = plan(MainBus::setup(config, Backing::Real).unwrap()).unwrap();
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    assert_eq!(
        common::orthogonalizer_scratch_is_its_own(plan.bus().ledger()),
        unordered
    );

    let shared = plan.bus().shared();
    let n = shared.dims.n_ao;
    let got = common::download(0, plan.output(OrthogonalizerStep).x());

    let (want, kappa) = host_x(&fb_integrals_host::s_overlap::overlap(&shared.basis), n);
    let largest = max_abs(&want);
    let error = max_abs_difference(&got, &want) / largest;
    println!(
        "{xyz}: n {n}, κ₂(S) {kappa:.3e}, ε κ₂ / 2 = {:.1e}, max |X - X_host| / max |X_host| = {error:.2e} (bar {BAR:e})",
        f64::EPSILON * kappa / 2.0
    );
    assert!(
        !error.is_nan() && error <= BAR,
        "{xyz}: {error:e} > {BAR:e}"
    );
}

/// Water, with the metric: the family's representative. Most of its time
/// is the solver library loading its kernels at the first syevd.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_x_matches_the_hosts_inverse_square_root_of_s() {
    let _card = common::hold_the_card();
    // Pinned: the guess, H, the metric and the ERI are unordered with it;
    // device: the ERI, and H's and the metric's triangles.
    x_against_the_host("h2o.xyz", Some("cc-pvdz-jkfit"), 7);
}

/// Benzene, κ₂(S) a hundred times water's: a slow case, about 2 s on the
/// gfx1200, most of it the solver library's load in a fresh plan.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn benzenes_x_matches_the_hosts_inverse_square_root_of_s() {
    let _card = common::hold_the_card();
    if fast_tests() {
        return;
    }
    x_against_the_host("benzene.xyz", None, 3);
}

/// Water's metric over cc-pVDZ-JKFIT on the `devices` named, run once: the
/// one staging uploaded to every GPU under one `Pending`. Each GPU's (P|Q) is
/// the host integrals' full matrix, bit for bit (exact: a copy of one
/// host build).
fn the_metric_reaches_every_gpu(devices: &str) {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data");
    let text = format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[resources]\ndevices = {devices}\n"
    );
    let config = fb_steps::Config::parse(&text, &dir).unwrap();
    let physical = config.resources.devices.clone();
    let executor = Executor::new(4);
    let plan = plan(MainBus::setup(config, Backing::Real).unwrap()).unwrap();
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();

    let shared = plan.bus().shared();
    let q = shared.dims.eri.n_aux;
    let packed = fb_integrals_host::df_metric::metric(shared.aux.as_ref().unwrap());
    let mut want = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            want[p * q + r] = v;
            want[r * q + p] = v;
        }
    }
    let metric = plan.output(fb_steps::MetricStep);
    let gpus = metric.gpus();
    assert_eq!(gpus.len(), physical.len());
    for (gpu, (metric, &device)) in gpus.iter().zip(&physical).enumerate() {
        let host = common::download(device, metric);
        assert!(
            host.iter()
                .zip(&want)
                .all(|(g, w)| g.to_bits() == w.to_bits()),
            "gpu {gpu} (device {device}): (P|Q) is not the host's"
        );
    }
}

/// The metric to two logical GPUs on the card (`the_metric_reaches_every_gpu`).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_metric_reaches_two_gpus_of_one_card() {
    let _card = common::hold_the_card();
    the_metric_reaches_every_gpu("[0, 0]");
}

/// The metric to two devices (`the_metric_reaches_every_gpu`).
#[test]
#[ignore = "tier 5: needs two GPUs"]
fn tier5_the_metric_reaches_two_devices() {
    let _card = common::hold_the_card();
    the_metric_reaches_every_gpu("[0, 1]");
}

/// The most the card's free memory may move between setup's reading and
/// the test's, through other processes alone: the RTX 3080's display
/// clients move it (#1573, #1589), and nothing of this process allocates
/// between the two reads. That holds on one test thread, tier 4's process
/// model (`docs/testing.md`, "Running on a card: the process model"), and
/// on libtest's default parallel threads too, since each case of this
/// binary holds the card whole (`common::hold_the_card`): before it, this
/// binary's other cases set up their own handles and buffers on device 0
/// between the two reads, 4 or 8 MiB of them on an A100 (#1988) and
/// 192 MiB on a GH200 (#2341), and no bar covers what a sibling case
/// allocates.
const DRIFT: u64 = 2 << 20;

/// The default device cap is read after the handles exist: water set up
/// with no cap written, device 0's free memory then read by hand, the cap
/// is that reading less the margin, up to what other processes took
/// between the two reads.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_default_device_cap_is_the_free_memory_after_setup_less_the_margin() {
    let _card = common::hold_the_card();
    let bus = MainBus::setup(common::config("h2o.xyz", "cc-pvdz", None), Backing::Real).unwrap();
    let (free, total) = fb_core_gpu::device::memory(0).unwrap();
    let cap = &bus.ledger().caps().device[0];
    let want = free.saturating_sub(device_margin(total));
    println!(
        "free after setup {free} B of {total} B, margin {} B: cap {} B, by hand {want} B, \
         |Δ| = {} B",
        device_margin(total),
        cap.used,
        cap.used.abs_diff(want)
    );
    assert_eq!(cap.written, None);
    assert!(cap.used.abs_diff(want) <= DRIFT);
}
