//! `fb_ci::sigma::Sigma` on GPU 0 (tier 4): σ, diag(H) and the 1-RDM
//! against the host oracles (`oracles/`) on random integrals over shapes
//! of either layout, and σ and the 1-RDM against PySCF's
//! `fci.direct_spin1` on `direct_spin1.json`'s roots; and a singlet's σ
//! over its pivots against the symmetric layout's.
//!
//! The bars, by analysis (`docs/casscf.md`, "The bars"): against the
//! oracles, 1e-12 of the largest element, since both sum the same terms of
//! order one in another order, a few hundred a determinant at most, so the
//! difference is roundoff, ~1e-15 a term; against PySCF, 1e-10 on each
//! committed root's `Hc − E c` and on `⟨c|Hc⟩ − E` in hartree, the root's
//! own residual against the dense spectrum PySCF checked it on (its
//! `conv_tol` 1e-13), and 1e-10 on its 1-RDM, which is the vector's own and
//! so roundoff alone.

#![expect(clippy::unwrap_used, reason = "a test binary")]
#![expect(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]
#![expect(clippy::cast_possible_truncation, reason = "test sizes are literals")]

mod oracles;

use std::f64::consts::FRAC_1_SQRT_2;

use fb_ci::sigma::{Layout, SigmaSpans, SingletLayout, pack, unpack};
use fb_ci::singlets::SingletSpans;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::ErrorKind;
use fb_core::primitives::{max_abs, triangle_len};
use fb_core::testing::{Seeded, fast_tests, max_abs_diff};
use fb_core_gpu::budget::{Budget, DeviceScratch, Kind, Layout as Scratch, Ledger};
use fb_core_gpu::device::{GpuResources, Stream, part_mut};
use fb_core_gpu::testing::{download, upload};
use oracles::{host_diagonal, host_rdm1, host_sigma};

/// A seeded H over n orbitals: `h_eff` symmetric and `eri` with the
/// 8-fold symmetry, the mean of a random array over the eight index
/// orders, entries of order one.
fn integrals(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut rng = Seeded::splitmix64(seed);
    let h = rng.symmetric(n);
    let raw = rng.uniform(n.pow(4));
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
// Not fb_core::primitives::pack_lower: each off-diagonal pair is summed over √2.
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
// Not `relative_diff`: an all-zero `b` is floored at the least positive double.
fn relative(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let top = max_abs(b);
    max_abs_diff(a, b) / top.max(f64::MIN_POSITIVE)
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
#[expect(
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
    let xd = upload(budget, 0, stream, x).unwrap();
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
            download(budget, 0, stream, &gamma).unwrap()
        })
        .collect();
    Run {
        sigma: download(budget, 0, stream, &y).unwrap(),
        diagonal: download(budget, 0, stream, &diagonal).unwrap(),
        rdm1,
    }
}

/// A block of `k` random unit vectors of `dim`.
fn unit_block(dim: usize, k: usize, rng: &mut Seeded) -> Vec<f64> {
    let mut x = rng.uniform(dim * k);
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
    fb_core_gpu::testing::ledger(&[0]).unwrap()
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
        let mut rng = Seeded::splitmix64(7 + dim as u64);
        let x = unit_block(dim, k, &mut rng);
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
        let mut rng = Seeded::splitmix64(11 + m as u64);
        // Swap-symmetric full vectors: x + xᵀ of each, normalized.
        let mut full = unit_block(m * m, k, &mut rng);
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
        let dim = triangle_len(m);
        let what = format!("n {n}, N {e}");
        for (j, c) in full.chunks(m * m).enumerate() {
            let want = host_pack(m, &host_sigma(&set, &set, e_core, &h, &eri, c));
            let err = relative(&got.sigma[j * dim..(j + 1) * dim], &want);
            assert!(err < 1e-12, "{what}, column {j}: sigma off by {err:e}");
            let err = relative(&got.rdm1[j], &host_rdm1(&set, &set, c));
            assert!(err < 1e-12, "{what}, column {j}: rdm1 off by {err:e}");
        }

        let stream = gpu.stream();
        let packed_d = upload(&budget, 0, stream, &packed).unwrap();
        let mut back = budget.device::<f64>(0, full.len());
        unpack(&gpu, m, k, &packed_d, &mut back).unwrap();
        let err = relative(&download(&budget, 0, stream, &back).unwrap(), &full);
        assert!(err < 1e-15, "{what}: unpack off by {err:e}");
        let full_d = upload(&budget, 0, stream, &full).unwrap();
        let mut again = budget.device::<f64>(0, packed.len());
        pack(&gpu, m, k, &full_d, &mut again).unwrap();
        let err = relative(&download(&budget, 0, stream, &again).unwrap(), &packed);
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
        let mut rng = Seeded::splitmix64(13 + dim as u64);
        // A packed vector is any vector of the triangle: the packing of a
        // swap-symmetric one.
        let x = unit_block(dim, k, &mut rng);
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
            let off = max_abs_diff(&gamma, &want);
            assert!(off < 1e-10, "{name}, roots {roots:?}: rdm1 off by {off:e}");
        }
    }
    assert!(checked >= 5, "every case's roots: {checked}");
}

/// σ of `k` seeded singlets of each `(n, N, k)` over their pivots, each
/// vector less its own shift, within 1e-12 of the largest element of
/// `Sigma::apply_shifted`'s in the symmetric layout: the same terms of order
/// one, those of G off the pivots split by R's small integers. The singlets
/// are a uniform draw put back from its pivots, which
/// `singlets_device.rs` holds to the oracle's S².
fn over_the_pivots(shapes: &[(usize, usize, usize)]) {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    for &(n, e, k) in shapes {
        let set = StringSet::new(n, e).unwrap();
        let of = set.singlets().unwrap();
        let (mut at, mut pinned) = (Scratch::new(), Scratch::new());
        let span = at.span(DeviceStringSet::staging_len(&set));
        let spans = SigmaSpans::new(&mut at, &set, &set).unwrap();
        let table = SingletSpans::new(&mut at, &mut pinned, of);
        let lens = [
            spans.scratch_len(Layout::Symmetric),
            spans.singlets_scratch_len(of),
        ];
        let tables = self::ledger();
        let step = tables.budget("tables");
        step.scratch(0, Kind::Device, at.bytes());
        step.scratch(0, Kind::Pinned, pinned.bytes());
        tables.finish(&["tables"], &[vec![]]).unwrap();
        let lease = tables.lease("tables");
        let copy = strings(&budget, stream, lease.device(0, span), &set);
        let mut singlets = table.carve(&lease, 0);
        singlets.upload(&gpu).unwrap();
        let mut sigma = spans.carve(&lease, 0);
        let (h, eri) = integrals(n, 7756 + n as u64);
        let staging = budget.pinned::<f64>(0, sigma.staging_len());
        let set_up = sigma.set_integrals(stream, 3.5, &h, &eri, staging);
        drop(set_up.unwrap().sync().unwrap());

        let dim = sigma.dim(Layout::Symmetric);
        let draw = unit_block(dim, k, &mut Seeded::splitmix64(7756 + dim as u64));
        let mut x = upload(&budget, 0, stream, &draw).unwrap();
        singlets.put_back(&gpu, &mut x).unwrap();
        let of = SingletLayout::new(&copy, &singlets);
        let shifts: Vec<f64> = (0..k).map(|j| 1.25 - 2.0 * j as f64).collect();
        let [mut whole, mut short] = lens.map(|len| budget.device::<f64>(0, len));
        let mut y = budget.device::<f64>(0, k * dim);
        sigma
            .apply_shifted(
                &gpu,
                &copy,
                &copy,
                Layout::Symmetric,
                &x,
                &mut y,
                &mut whole,
                &shifts,
            )
            .unwrap();
        let want = download(&budget, 0, stream, &y).unwrap();
        stream.zero(&mut y).unwrap();
        sigma
            .apply_singlets(&gpu, of, &x, &mut y, &mut short, |j| shifts[j])
            .unwrap();
        let got = download(&budget, 0, stream, &y).unwrap();
        for (j, (got, want)) in got.chunks(dim).zip(want.chunks(dim)).enumerate() {
            let err = relative(got, want);
            assert!(err < 1e-12, "n {n}, N {e}, column {j}: off by {err:e}");
        }
        // One double short of the least is refused.
        let mut under = part_mut(&mut short, 0, lens[1] - 1);
        let refused = sigma
            .apply_singlets(&gpu, of, &x, &mut y, &mut under, |_| 0.0)
            .unwrap_err();
        assert_eq!(refused.kind, ErrorKind::Unsupported, "{refused}");
    }
}

/// [`over_the_pivots`] at a single orbital, an empty set and a full one,
/// one electron a spin, CAS(4,4) to CAS(8,8), and CAS(10,10) at one root and
/// two.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_singlets_sigma_over_its_pivots_is_the_symmetric_layouts() {
    over_the_pivots(&[
        (1, 1, 1),
        (5, 0, 1),
        (5, 5, 1),
        (5, 1, 2),
        (4, 2, 2),
        (6, 3, 3),
        (7, 4, 1),
        (8, 4, 2),
        (10, 5, 1),
        (10, 5, 2),
    ]);
}

/// [`over_the_pivots`] at CAS(12,12), one root and two, whose 226,512 pivots
/// span three chunks of D. Slow (`docs/testing.md`, "Slow cases"): its
/// tables and draws over 427,350 determinants on the host;
/// `a_singlets_sigma_over_its_pivots_is_the_symmetric_layouts` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_singlets_sigma_over_three_chunks_is_the_symmetric_layouts() {
    if fast_tests() {
        return;
    }
    over_the_pivots(&[(12, 6, 1), (12, 6, 2)]);
}
