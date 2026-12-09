//! `fb_ci::rdm::rdm12` on GPU 0 (tier 4): the state-averaged γ and Γ
//! against the host oracle (`oracles/`) on random unit vectors over shapes
//! of either layout, and against PySCF's `make_rdm12` on
//! `direct_spin1.json`'s state averages.
//!
//! The bars, by analysis (`docs/casscf.md`, "The bars"): against the
//! oracle, 1e-12 of the largest element of each, since both sum the same
//! products of order one, a few hundred a determinant, in another order (a
//! syrk over chunks against an outer product per determinant), so the
//! difference is roundoff, ~1e-15 a term; against PySCF, 1e-10 on each
//! element, the vectors being the stored ones, so the only difference is
//! PySCF's own summation, roundoff alone.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

mod oracles;

use fb_ci::rdm::{rdm12, scratch_len};
use fb_ci::sigma::Layout;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Stream};
use oracles::host_rdm12;
use std::f64::consts::FRAC_1_SQRT_2;

/// Uniform in [-1, 1): splitmix64, so each case's numbers are its own.
fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// A block of `k` random unit vectors of `dim`.
fn unit_block(dim: usize, k: usize, state: &mut u64) -> Vec<f64> {
    let mut x: Vec<f64> = (0..dim * k).map(|_| uniform(state)).collect();
    for v in x.chunks_mut(dim) {
        let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
        v.iter_mut().for_each(|a| *a /= norm);
    }
    x
}

/// `values` on GPU 0, synced.
fn device(budget: &Budget<'_>, stream: &Stream, values: &[f64]) -> DeviceBuf<f64> {
    let mut buf = budget.device::<f64>(0, values.len());
    let mut staged = budget.pinned::<f64>(0, values.len());
    staged.copy_from_slice(values);
    drop(stream.upload(&mut buf, staged).unwrap().sync().unwrap());
    buf
}

/// `d` read back to the host, after `stream` drains.
fn read(budget: &Budget<'_>, stream: &Stream, d: &impl DeviceSlice<f64>) -> Vec<f64> {
    let host = budget.pinned::<f64>(0, d.len());
    stream.download(host, d).unwrap().sync().unwrap().to_vec()
}

/// The device copy of `set` on GPU 0, synced.
fn strings(budget: &Budget<'_>, stream: &Stream, set: &StringSet) -> DeviceStringSet {
    let mut copy = DeviceStringSet::new(budget, 0, set);
    let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(set));
    drop(copy.upload(stream, set, staging).unwrap().sync().unwrap());
    copy
}

/// The full-layout vectors of `x`, `m²` each, packed: the triangle
/// `a ≥ b`, `(x(a, b) + x(b, a)) / √2` off the diagonal.
fn host_pack(m: usize, x: &[f64]) -> Vec<f64> {
    x.chunks(m * m)
        .flat_map(|v| {
            (0..m).flat_map(move |a| {
                (0..=a).map(move |b| {
                    if a == b {
                        v[a * m + a]
                    } else {
                        FRAC_1_SQRT_2 * (v[a * m + b] + v[b * m + a])
                    }
                })
            })
        })
        .collect()
}

/// `max |a − b|` over `max |b|`; an all-zero `b` wants an all-zero `a`.
fn relative(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let top = b.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    off(a, b) / top.max(f64::MIN_POSITIVE)
}

/// `max |a − b|`.
fn off(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// The ledger's budget on GPU 0, the library checked.
fn ledger() -> Ledger {
    fb_ci::check_library().unwrap();
    fb_core_gpu::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    Ledger::new(caps, Backing::Real, vec![0], false)
}

/// γ and Γ of the vectors `x` in `layout` at `weights`, over `alpha` and
/// `beta` (one device copy when they are the same shape), read back.
fn run(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (alpha, beta): (&StringSet, &StringSet),
    layout: Layout,
    weights: &[f64],
    x: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let stream = gpu.stream();
    let one = (alpha.n_orbitals(), alpha.n_electrons()) == (beta.n_orbitals(), beta.n_electrons());
    let dev_a = strings(budget, stream, alpha);
    let dev_b = (!one).then(|| strings(budget, stream, beta));
    let dev_b = dev_b.as_ref().unwrap_or(&dev_a);
    let n = alpha.n_orbitals();
    let rows = x.len() / weights.len();
    let xd = device(budget, stream, x);
    let mut gamma = budget.device::<f64>(0, n * n);
    let mut gamma2 = budget.device::<f64>(0, n.pow(4));
    let mut scratch = budget.device::<f64>(0, scratch_len(n, rows));
    rdm12(
        gpu,
        (&dev_a, dev_b),
        layout,
        weights,
        &xd,
        &mut gamma,
        &mut gamma2,
        &mut scratch,
    )
    .unwrap();
    (read(budget, stream, &gamma), read(budget, stream, &gamma2))
}

/// The full layout on random unit vectors: γ and Γ within 1e-12 of the
/// largest element of the oracle's, at three weights (one of them zero,
/// whose root is skipped), over open and closed shells, an empty spin, a
/// full one, a single orbital, N_α < N_β, CAS(8,8), and at one weight 11
/// orbitals over (5, 4), whose 152,460 determinants span three chunks of
/// D.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_full_layout_matches_the_host_oracle() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let three = [0.6, 0.0, 0.4];
    let shapes: [(usize, usize, usize, &[f64]); 9] = [
        (4, 2, 2, &[0.5, 0.3, 0.2]),
        (6, 3, 2, &three),
        (5, 0, 2, &three),
        (5, 5, 3, &three),
        (1, 1, 0, &three),
        (1, 1, 1, &[1.0]),
        (6, 2, 3, &three),
        (8, 4, 4, &[0.5, 0.5]),
        (11, 5, 4, &[1.0]),
    ];
    for (n, na, nb, weights) in shapes {
        let (alpha, beta) = (
            StringSet::new(n, na).unwrap(),
            StringSet::new(n, nb).unwrap(),
        );
        let dim = alpha.count() * beta.count();
        let mut state = 3061 + dim as u64;
        let x = unit_block(dim, weights.len(), &mut state);
        let (gamma, gamma2) = run(&budget, &gpu, (&alpha, &beta), Layout::Full, weights, &x);
        let (want, want2) = host_rdm12(&alpha, &beta, &x, weights);
        let what = format!("n {n}, ({na}, {nb})");
        let err = relative(&gamma, &want);
        assert!(err < 1e-12, "{what}: gamma off by {err:e}");
        let err = relative(&gamma2, &want2);
        assert!(err < 1e-12, "{what}: Gamma off by {err:e}");
    }
}

/// The symmetric layout over one set for both spins: γ and Γ of packed
/// swap-symmetric unit vectors within 1e-12 of the largest element of the
/// oracle's over the full ones, at two weights. A single orbital, an empty
/// set, a full one, CAS(4,4) to CAS(10,10).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_symmetric_layout_matches_the_host_oracle() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let weights = [0.7, 0.3];
    for (n, e) in [(1, 1), (5, 0), (5, 5), (4, 2), (6, 3), (8, 4), (10, 5)] {
        let set = StringSet::new(n, e).unwrap();
        let m = set.count();
        let mut state = 1959 + m as u64;
        // Swap-symmetric full vectors: the mean of each and its mirror,
        // normalized.
        let mut full = unit_block(m * m, weights.len(), &mut state);
        for v in full.chunks_mut(m * m) {
            for a in 0..m {
                for b in 0..a {
                    let mean = 0.5 * (v[a * m + b] + v[b * m + a]);
                    v[a * m + b] = mean;
                    v[b * m + a] = mean;
                }
            }
            let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
            v.iter_mut().for_each(|a| *a /= norm);
        }
        let packed = host_pack(m, &full);
        let (gamma, gamma2) = run(
            &budget,
            &gpu,
            (&set, &set),
            Layout::Symmetric,
            &weights,
            &packed,
        );
        let (want, want2) = host_rdm12(&set, &set, &full, &weights);
        let what = format!("n {n}, N {e}");
        let err = relative(&gamma, &want);
        assert!(err < 1e-12, "{what}: gamma off by {err:e}");
        let err = relative(&gamma2, &want2);
        assert!(err < 1e-12, "{what}: Gamma off by {err:e}");
    }
}

/// The `values` of an array of `direct_spin1.json`.
fn values(v: &serde_json::Value) -> Vec<f64> {
    v["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// Against PySCF: every state average of `direct_spin1.json` (each case's
/// ground state, and water's two lowest singlets in STO-3G at [0.7, 0.3]),
/// its stored CI vectors at its weights, γ and Γ within 1e-10 of
/// `make_rdm12`'s on each element, in the full layout and, the averages
/// being singlets over N_α = N_β, packed in the symmetric one; and the full
/// layout's within 1e-12 of the oracle's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn rdm12_matches_pyscfs_make_rdm12() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/direct_spin1.json");
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut checked = 0;
    for case in doc["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let n = case["n_orbitals"].as_u64().unwrap() as usize;
        let na = case["n_alpha"].as_u64().unwrap() as usize;
        let nb = case["n_beta"].as_u64().unwrap() as usize;
        let (alpha, beta) = (
            StringSet::new(n, na).unwrap(),
            StringSet::new(n, nb).unwrap(),
        );
        assert_eq!(na, nb, "{name}: the averages are singlets over one set");
        let m = alpha.count();
        for average in case["rdm12"].as_array().unwrap() {
            let weights: Vec<f64> = average["weights"]
                .as_array()
                .unwrap()
                .iter()
                .map(|w| w.as_f64().unwrap())
                .collect();
            let x = values(&average["vectors"]);
            assert_eq!(x.len(), weights.len() * m * m, "{name}");
            let (want, want2) = (values(&average["rdm1"]), values(&average["rdm2"]));
            let what = format!("{name}, weights {weights:?}");
            let full = run(&budget, &gpu, (&alpha, &beta), Layout::Full, &weights, &x);
            let packed = run(
                &budget,
                &gpu,
                (&alpha, &alpha),
                Layout::Symmetric,
                &weights,
                &host_pack(m, &x),
            );
            for ((gamma, gamma2), layout) in [(&full, "full"), (&packed, "symmetric")] {
                let err = off(gamma, &want);
                assert!(err < 1e-10, "{what}, {layout}: gamma off by {err:e}");
                let err = off(gamma2, &want2);
                assert!(err < 1e-10, "{what}, {layout}: Gamma off by {err:e}");
            }
            let (oracle, oracle2) = host_rdm12(&alpha, &beta, &x, &weights);
            let err = relative(&full.0, &oracle);
            assert!(err < 1e-12, "{what}: gamma off the oracle's by {err:e}");
            let err = relative(&full.1, &oracle2);
            assert!(err < 1e-12, "{what}: Gamma off the oracle's by {err:e}");
            checked += 1;
        }
    }
    assert!(checked >= 5, "every state average: {checked}");
}
