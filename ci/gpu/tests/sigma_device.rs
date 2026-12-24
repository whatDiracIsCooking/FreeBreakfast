//! `fb_ci::sigma::Sigma` on GPU 0 (tier 4): σ, diag(H) and the 1-RDM
//! against the host oracles (`oracles/`) on random integrals over shapes
//! of either layout, and σ and the 1-RDM against PySCF's
//! `fci.direct_spin1` on `direct_spin1.json`'s roots.
//!
//! The bars, by analysis (`docs/casscf.md`, "The bars"): against the
//! oracles, 1e-12 of the largest element, since both sum the same terms of
//! order one in another order, a few hundred a determinant at most, so the
//! difference is roundoff, ~1e-15 a term; against PySCF, 1e-10 on each
//! committed root's `Hc − E c` and on `⟨c|Hc⟩ − E` in hartree, the root's
//! own residual against the dense spectrum PySCF checked it on (its
//! `conv_tol` 1e-13), and 1e-10 on its 1-RDM, which is the vector's own and
//! so roundoff alone.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]

mod oracles;

use fb_ci::sigma::{Layout, SigmaSpans, pack, unpack};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::testing::fast_tests;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, DeviceScratch, Kind, Layout as Scratch, Ledger,
};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Stream};
use oracles::{host_diagonal, host_rdm1, host_sigma};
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

/// A seeded H over n orbitals: `h_eff` symmetric and `eri` with the
/// 8-fold symmetry, the mean of a random array over the eight index
/// orders, entries of order one.
fn integrals(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut state = seed;
    let raw_h: Vec<f64> = (0..n * n).map(|_| uniform(&mut state)).collect();
    let h = (0..n * n)
        .map(|i| 0.5 * (raw_h[i] + raw_h[(i % n) * n + i / n]))
        .collect();
    let raw: Vec<f64> = (0..n.pow(4)).map(|_| uniform(&mut state)).collect();
    let at = |t: usize, u: usize, v: usize, w: usize| raw[((t * n + u) * n + v) * n + w];
    let mut eri = vec![0.0; n.pow(4)];
    for t in 0..n {
        for u in 0..n {
            for v in 0..n {
                for w in 0..n {
                    eri[((t * n + u) * n + v) * n + w] = (at(t, u, v, w)
                        + at(u, t, v, w)
                        + at(t, u, w, v)
                        + at(u, t, w, v)
                        + at(v, w, t, u)
                        + at(w, v, t, u)
                        + at(v, w, u, t)
                        + at(w, v, u, t))
                        / 8.0;
                }
            }
        }
    }
    (h, eri)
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

/// The device copy of `set` in `table` on GPU 0, synced.
fn strings<'a>(
    budget: &Budget<'_>,
    stream: &Stream,
    table: DeviceScratch<'a, u64>,
    set: &StringSet,
) -> DeviceStringSet<'a> {
    let mut copy = DeviceStringSet::new(table, set);
    let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(set));
    drop(copy.upload(stream, set, staging).unwrap().sync().unwrap());
    copy
}

/// A finished ledger on GPU 0 whose one step, `tables`, holds `device`'s
/// bytes of scratch: the lease the device tables are carved from, apart
/// from the test's budget, which allocates its buffers as it goes.
fn tables(device: &Scratch) -> Ledger {
    let tables = ledger();
    tables
        .budget("tables")
        .scratch(0, Kind::Device, device.bytes());
    tables.finish(&["tables"], &[vec![]]).unwrap();
    tables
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

/// `max |a − b|` over `max |b|`; an all-zero `b` (an empty set's γ) wants
/// an all-zero `a`.
fn relative(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let top = b.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let off = a
        .iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    off / top.max(f64::MIN_POSITIVE)
}

/// What one sigma over two sets gives, read back: σ of the block `x` in
/// `layout`, diag(H), and the 1-RDM of each column.
struct Run {
    sigma: Vec<f64>,
    diagonal: Vec<f64>,
    rdm1: Vec<Vec<f64>>,
}

/// One sigma over `alpha` and `beta` (one device copy when they are the
/// same shape), its integrals set, applied to `x` and read back: in the
/// whole scratch, or with `width` in a scratch of string blocks that
/// many strings wide (`SigmaSpans::block_scratch_len`), which the 1-RDM's D chunk takes
/// too.
#[allow(
    clippy::too_many_arguments,
    reason = "the sets, the integrals, the block and its scratch"
)]
fn run(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    alpha: &StringSet,
    beta: &StringSet,
    (e_core, h, eri): (f64, &[f64], &[f64]),
    layout: Layout,
    x: &[f64],
    width: Option<usize>,
) -> Run {
    let stream = gpu.stream();
    let one = (alpha.n_orbitals(), alpha.n_electrons()) == (beta.n_orbitals(), beta.n_electrons());
    let mut at = Scratch::new();
    let span_a = at.span(DeviceStringSet::staging_len(alpha));
    let span_b = (!one).then(|| at.span(DeviceStringSet::staging_len(beta)));
    let spans = SigmaSpans::new(&mut at, alpha, beta).unwrap();
    let scratch_len = width.map_or(spans.scratch_len(layout), |w| {
        spans.block_scratch_len(layout, w)
    });
    let tables = tables(&at);
    let lease = tables.lease("tables");
    let dev_a = strings(budget, stream, lease.device(0, span_a), alpha);
    let dev_b = span_b.map(|span| strings(budget, stream, lease.device(0, span), beta));
    let dev_b = dev_b.as_ref().unwrap_or(&dev_a);
    let mut sigma = spans.carve(&lease, 0);
    let staging = budget.pinned::<f64>(0, sigma.staging_len());
    drop(
        sigma
            .set_integrals(stream, e_core, h, eri, staging)
            .unwrap()
            .sync()
            .unwrap(),
    );
    let dim = sigma.dim(layout);
    let xd = device(budget, stream, x);
    let mut y = budget.device::<f64>(0, x.len());
    let mut scratch = budget.device::<f64>(0, scratch_len);
    sigma
        .apply(gpu, &dev_a, dev_b, layout, &xd, &mut y, &mut scratch)
        .unwrap();
    let mut diagonal = budget.device::<f64>(0, sigma.dim(Layout::Full));
    sigma.diagonal(gpu, &dev_a, dev_b, &mut diagonal).unwrap();
    let n = alpha.n_orbitals();
    let rdm1 = (0..x.len() / dim)
        .map(|j| {
            let c = fb_core_gpu::device::part(&xd, j * dim, dim);
            let mut gamma = budget.device::<f64>(0, n * n);
            sigma
                .rdm1(gpu, &dev_a, dev_b, layout, &c, &mut gamma, &mut scratch)
                .unwrap();
            read(budget, stream, &gamma)
        })
        .collect();
    Run {
        sigma: read(budget, stream, &y),
        diagonal: read(budget, stream, &diagonal),
        rdm1,
    }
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

/// The ledger's budget on GPU 0, the library checked.
fn ledger() -> Ledger {
    fb_ci::check_library().unwrap();
    fb_core_gpu::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    Ledger::new(caps, Backing::Real, vec![0], false)
}

/// The full layout on random integrals, a block of `k` vectors of each
/// `(n, N_α, N_β, k)`: σ of the block, diag(H) and each column's 1-RDM
/// within 1e-12 of the largest element of the oracles'.
fn full_layout(shapes: &[(usize, usize, usize, usize)]) {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for &(n, na, nb, k) in shapes {
        let (alpha, beta) = (
            StringSet::new(n, na).unwrap(),
            StringSet::new(n, nb).unwrap(),
        );
        let (h, eri) = integrals(n, 3059 + n as u64 * 10 + na as u64);
        let e_core = -7.25;
        let dim = alpha.count() * beta.count();
        let mut state = 7 + dim as u64;
        let x = unit_block(dim, k, &mut state);
        let got = run(
            &budget,
            &gpu,
            &alpha,
            &beta,
            (e_core, &h, &eri),
            Layout::Full,
            &x,
            None,
        );
        let what = format!("n {n}, ({na}, {nb})");
        for (j, c) in x.chunks(dim).enumerate() {
            let want = host_sigma(&alpha, &beta, e_core, &h, &eri, c);
            let err = relative(&got.sigma[j * dim..(j + 1) * dim], &want);
            assert!(err < 1e-12, "{what}, column {j}: sigma off by {err:e}");
            let err = relative(&got.rdm1[j], &host_rdm1(&alpha, &beta, c));
            assert!(err < 1e-12, "{what}, column {j}: rdm1 off by {err:e}");
        }
        let err = relative(
            &got.diagonal,
            &host_diagonal(&alpha, &beta, e_core, &h, &eri),
        );
        assert!(err < 1e-12, "{what}: diagonal off by {err:e}");
    }
}

/// [`full_layout`] over open and closed shells, an empty spin, a full one,
/// a single orbital and CAS(8,8).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_full_layout_matches_the_host_oracles() {
    full_layout(&[
        (4, 2, 2, 3),
        (6, 3, 2, 2),
        (5, 0, 2, 2),
        (5, 5, 3, 2),
        (1, 1, 0, 2),
        (1, 1, 1, 1),
        (8, 4, 4, 2),
        (8, 5, 3, 2),
    ]);
}

/// [`full_layout`] over 11 orbitals and (5, 4), whose 152,460 determinants
/// span two chunks of D. Slow (`docs/testing.md`, "Slow cases"): the host
/// oracles' sums over that space; `the_full_layout_matches_the_host_oracles`
/// is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_full_layout_over_two_chunks_matches_the_host_oracles() {
    if fast_tests() {
        return;
    }
    full_layout(&[(11, 5, 4, 1)]);
}

/// The symmetric layout over one set for both spins: σ of a packed block
/// of swap-symmetric vectors within 1e-12 of the largest element of the
/// oracle's σ of the full vectors, packed, and each column's 1-RDM of the
/// oracle's; `unpack` gives each full vector back and `pack` the packed
/// one, within 1e-15. A single orbital, an empty set, a full one, CAS(4,4)
/// to CAS(10,10).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_symmetric_layout_matches_the_host_oracles() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for (n, e, k) in [
        (1, 1, 1),
        (5, 0, 1),
        (5, 5, 1),
        (4, 2, 2),
        (6, 3, 3),
        (8, 4, 2),
        (10, 5, 1),
    ] {
        let set = StringSet::new(n, e).unwrap();
        let m = set.count();
        let (h, eri) = integrals(n, 1959 + n as u64);
        let e_core = 3.5;
        let mut state = 11 + m as u64;
        // Swap-symmetric full vectors: x + xᵀ of each, normalized.
        let mut full = unit_block(m * m, k, &mut state);
        for v in full.chunks_mut(m * m) {
            for a in 0..m {
                for b in 0..a {
                    let mean = 0.5 * (v[a * m + b] + v[b * m + a]);
                    v[a * m + b] = mean;
                    v[b * m + a] = mean;
                }
            }
        }
        let packed = host_pack(m, &full);
        let got = run(
            &budget,
            &gpu,
            &set,
            &set,
            (e_core, &h, &eri),
            Layout::Symmetric,
            &packed,
            None,
        );
        let dim = m * (m + 1) / 2;
        let what = format!("n {n}, N {e}");
        for (j, c) in full.chunks(m * m).enumerate() {
            let want = host_pack(m, &host_sigma(&set, &set, e_core, &h, &eri, c));
            let err = relative(&got.sigma[j * dim..(j + 1) * dim], &want);
            assert!(err < 1e-12, "{what}, column {j}: sigma off by {err:e}");
            let err = relative(&got.rdm1[j], &host_rdm1(&set, &set, c));
            assert!(err < 1e-12, "{what}, column {j}: rdm1 off by {err:e}");
        }

        let stream = gpu.stream();
        let packed_d = device(&budget, stream, &packed);
        let mut back = budget.device::<f64>(0, full.len());
        unpack(&gpu, m, k, &packed_d, &mut back).unwrap();
        let err = relative(&read(&budget, stream, &back), &full);
        assert!(err < 1e-15, "{what}: unpack off by {err:e}");
        let full_d = device(&budget, stream, &full);
        let mut again = budget.device::<f64>(0, packed.len());
        pack(&gpu, m, k, &full_d, &mut again).unwrap();
        let err = relative(&read(&budget, stream, &again), &packed);
        assert!(err < 1e-15, "{what}: pack off by {err:e}");
    }
}

/// G a block of strings at a time: σ of a block, diag(H) and each
/// column's 1-RDM in a scratch of string blocks one, two and three strings
/// wide within 1e-12 of the largest element of the whole scratch's, in
/// both layouts: the same sums in another order, so roundoff alone, the
/// oracles' bar. Full: open shells with more α strings than β and more β
/// than α, CAS(8,8), widths that leave a ragged last block; symmetric: CAS(6,6) and CAS(8,8). Each forced scratch is short
/// of the whole one, so every case runs the blocks.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn string_blocks_equal_the_whole_g() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let cases = [
        (6, 3, 2, Layout::Full, 2),
        (6, 2, 4, Layout::Full, 1),
        (5, 1, 2, Layout::Full, 2),
        (8, 4, 4, Layout::Full, 1),
        (8, 5, 3, Layout::Full, 2),
        (6, 3, 3, Layout::Symmetric, 2),
        (8, 4, 4, Layout::Symmetric, 1),
    ];
    for (n, na, nb, layout, k) in cases {
        let (alpha, beta) = (
            StringSet::new(n, na).unwrap(),
            StringSet::new(n, nb).unwrap(),
        );
        let (h, eri) = integrals(n, 3126 + n as u64 * 10 + na as u64);
        let e_core = -2.5;
        let spans = SigmaSpans::new(&mut Scratch::new(), &alpha, &beta).unwrap();
        let dim = spans.dim(layout);
        let mut state = 13 + dim as u64;
        // A packed vector is any vector of the triangle: the packing of a
        // swap-symmetric one.
        let x = unit_block(dim, k, &mut state);
        let integrals = (e_core, h.as_slice(), eri.as_slice());
        let whole = run(&budget, &gpu, &alpha, &beta, integrals, layout, &x, None);
        for strings in [1, 2, 3] {
            let what = format!("n {n}, ({na}, {nb}), {layout:?}, {strings} strings");
            assert!(
                spans.block_scratch_len(layout, strings) < spans.scratch_len(layout),
                "{what}: the forced scratch holds the whole G"
            );
            let got = run(
                &budget,
                &gpu,
                &alpha,
                &beta,
                integrals,
                layout,
                &x,
                Some(strings),
            );
            for j in 0..k {
                let at = j * dim..(j + 1) * dim;
                let err = relative(&got.sigma[at.clone()], &whole.sigma[at]);
                assert!(err < 1e-12, "{what}, column {j}: sigma off by {err:e}");
                let err = relative(&got.rdm1[j], &whole.rdm1[j]);
                assert!(err < 1e-12, "{what}, column {j}: rdm1 off by {err:e}");
            }
            let err = relative(&got.diagonal, &whole.diagonal);
            assert!(err < 1e-12, "{what}: diagonal off by {err:e}");
        }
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

/// Against PySCF: on every case of `direct_spin1.json`, over its own
/// active-space integrals, each committed root's `⟨c|Hc⟩` within 1e-10
/// hartree of its energy and its σ within 1e-10 of `E c`, and each state average's 1-RDM, its roots' γ at its weights, within
/// 1e-10 of `make_rdm12`'s. σ of each root within 1e-12 of the oracle's
/// too, on the case's own integrals.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn sigma_and_rdm1_match_pyscfs_roots() {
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
        let e_core = case["e_core"].as_f64().unwrap();
        let (h, eri) = (values(&case["h1"]), values(&case["eri"]));
        let (alpha, beta) = (
            StringSet::new(n, na).unwrap(),
            StringSet::new(n, nb).unwrap(),
        );
        let dim = alpha.count() * beta.count();
        for average in case["rdm12"].as_array().unwrap() {
            let roots: Vec<usize> = average["roots"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| r.as_u64().unwrap() as usize)
                .collect();
            let weights: Vec<f64> = average["weights"]
                .as_array()
                .unwrap()
                .iter()
                .map(|w| w.as_f64().unwrap())
                .collect();
            let x: Vec<f64> = average["vectors"]["values"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            assert_eq!(x.len(), roots.len() * dim, "{name}");
            let got = run(
                &budget,
                &gpu,
                &alpha,
                &beta,
                (e_core, &h, &eri),
                Layout::Full,
                &x,
                None,
            );
            let mut gamma = vec![0.0; n * n];
            for (j, (&root, &w)) in roots.iter().zip(&weights).enumerate() {
                let c = &x[j * dim..(j + 1) * dim];
                let s = &got.sigma[j * dim..(j + 1) * dim];
                let energy = case["roots"][root]["energy"].as_f64().unwrap();
                let quotient: f64 = c.iter().zip(s).map(|(a, b)| a * b).sum();
                assert!(
                    (quotient - energy).abs() < 1e-10,
                    "{name}, root {root}: <c|Hc> {quotient} against {energy}"
                );
                let residual = c
                    .iter()
                    .zip(s)
                    .fold(0.0_f64, |m, (a, b)| m.max((b - energy * a).abs()));
                assert!(
                    residual < 1e-10,
                    "{name}, root {root}: |Hc - E c|_inf {residual:e}"
                );
                let err = relative(s, &host_sigma(&alpha, &beta, e_core, &h, &eri, c));
                assert!(
                    err < 1e-12,
                    "{name}, root {root}: sigma off the oracle's by {err:e}"
                );
                for (g, r) in gamma.iter_mut().zip(&got.rdm1[j]) {
                    *g += w * r;
                }
                checked += 1;
            }
            let want = values(&average["rdm1"]);
            let off = gamma
                .iter()
                .zip(&want)
                .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
            assert!(off < 1e-10, "{name}, roots {roots:?}: rdm1 off by {off:e}");
        }
    }
    assert!(checked >= 5, "every case's roots: {checked}");
}
