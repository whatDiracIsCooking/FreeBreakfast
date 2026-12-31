//! `fb_ci::rdm` on GPU 0 (tier 4): `rdm12`'s state-averaged γ and Γ and
//! the transition RDMs, `trans_rdm1` and `trans_rdm12`, against the host
//! oracles (`oracles/`) on random unit vectors over shapes of either
//! layout, and against PySCF's `make_rdm12` on `direct_spin1.json`'s state
//! averages and its `trans_rdm1` and symmetrized `trans_rdm12` over the
//! pairs of those vectors (`trans_rdm.json`); and the three over a
//! restricted space against the host oracles over its determinants
//! (`oracles/space.rs`) and `rdm12` against the masked `fci.direct_spin1`'s
//! state averages of `ras_direct_spin1.json`. The oracles hold the three
//! under a lower limit on RAS1's holes too, and `trans_rdm1` between two
//! spaces' vectors through `Space::embed`.
//!
//! The bars, by analysis (`docs/casscf.md`, "The bars"): against the
//! oracle, 1e-12 of the largest element of each, since both sum the same
//! products of order one, a few hundred a determinant, in another order (a
//! gemm over chunks against an outer product per determinant), so the
//! difference is roundoff, ~1e-15 a term; against PySCF, 1e-10 on each
//! element, the vectors being the stored ones, so the only difference is
//! PySCF's own summation, roundoff alone. `rdm12`'s and `trans_rdm12`'s Γ
//! at CAS(10,10) are held to the library's `syrk` and `syr2k` of the same D
//! besides, at the oracle's bar.

#![expect(clippy::unwrap_used, reason = "a test binary")]
#![expect(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its result back on the host: the harness allocates and waits, not a step's body"
)]
#![expect(clippy::cast_possible_truncation, reason = "test sizes are literals")]

mod oracles;

use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2};

use fb_ci::rdm::{rdm12, scratch_len, trans_rdm1, trans_rdm12};
use fb_ci::sigma::Layout;
use fb_ci::strings::{DeviceStringSet, Space, StringSet};
use fb_core::primitives::{lower_index, max_abs, triangle_len};
use fb_core::testing::{Seeded, fast_tests, max_abs_diff};
use fb_core_gpu::budget::{Budget, DeviceScratch, Kind, Layout as Scratch, Ledger};
use fb_core_gpu::device::{GpuResources, LOWER, OP_T, Stream};
use fb_core_gpu::testing::{download, upload};
use oracles::space::{LOWER_SPACES, Ras, host_trans_rdm1_space, host_trans_rdm12_space};
use oracles::{host_rdm12, host_trans_rdm1, host_trans_rdm12, one_replacement};

/// A block of `k` random unit vectors of `dim`.
fn unit_block(dim: usize, k: usize, rng: &mut Seeded) -> Vec<f64> {
    let mut x = rng.uniform(dim * k);
    for v in x.chunks_mut(dim) {
        let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
        v.iter_mut().for_each(|a| *a /= norm);
    }
    x
}

/// A block of `k` random unit vectors over `m` strings of either spin,
/// `m²` each, symmetric under their swap: the mean of a vector and its
/// mirror, normalized.
fn swap_symmetric_block(m: usize, k: usize, rng: &mut Seeded) -> Vec<f64> {
    let mut full = unit_block(m * m, k, rng);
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
    full
}

/// The device copy of `set` in `table` on GPU 0, with the tables of
/// `spaces`, a restricted space and its extended one, when it is their α
/// set, synced.
fn strings<'a>(
    budget: &Budget<'_>,
    stream: &Stream,
    table: DeviceScratch<'a, u64>,
    set: &StringSet,
    spaces: Option<(&Space, &Space)>,
) -> DeviceStringSet<'a> {
    let mut copy = DeviceStringSet::new(table, set);
    let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(set));
    let pending = match spaces {
        Some(spaces) => copy.upload_space(stream, set, spaces, staging),
        None => copy.upload(stream, set, staging),
    };
    drop(pending.unwrap().sync().unwrap());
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

/// `max |a − b|` over `max |b|`; an all-zero `b` wants an all-zero `a`.
// Not `relative_diff`: an all-zero `b` is floored at the least positive double.
fn relative(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let top = max_abs(b);
    max_abs_diff(a, b) / top.max(f64::MIN_POSITIVE)
}

/// The ledger's budget on GPU 0, the library checked.
fn ledger() -> Ledger {
    fb_ci::check_library().unwrap();
    fb_core_gpu::check_library().unwrap();
    fb_core_gpu::testing::ledger(&[0]).unwrap()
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
    run_over(budget, gpu, (alpha, beta), None, layout, weights, x)
}

/// [`run`] over `spaces`, a restricted space of `alpha`'s and `beta`'s
/// strings and its extended space, when given, the vectors the space's.
fn run_over(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (alpha, beta): (&StringSet, &StringSet),
    spaces: Option<(&Space, &Space)>,
    layout: Layout,
    weights: &[f64],
    x: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let stream = gpu.stream();
    let one = (alpha.n_orbitals(), alpha.n_electrons()) == (beta.n_orbitals(), beta.n_electrons());
    let mut at = Scratch::new();
    let span_a = at.span(DeviceStringSet::staging_len(alpha));
    let span_b = (!one).then(|| at.span(DeviceStringSet::staging_len(beta)));
    let tables = tables(&at);
    let lease = tables.lease("tables");
    let dev_a = strings(budget, stream, lease.device(0, span_a), alpha, spaces);
    let dev_b = span_b.map(|span| strings(budget, stream, lease.device(0, span), beta, None));
    let dev_b = dev_b.as_ref().unwrap_or(&dev_a);
    let n = alpha.n_orbitals();
    // D's rows: the extended space's over a restricted one.
    let rows = spaces.map_or(x.len() / weights.len(), |(_, e)| e.dimension());
    let xd = upload(budget, 0, stream, x).unwrap();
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
    (
        download(budget, 0, stream, &gamma).unwrap(),
        download(budget, 0, stream, &gamma2).unwrap(),
    )
}

/// The full layout on random unit vectors of each `(n, N_α, N_β,
/// weights)`: γ and Γ within 1e-12 of the largest element of the oracle's.
fn full_layout(shapes: &[(usize, usize, usize, &[f64])]) {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for &(n, na, nb, weights) in shapes {
        let (alpha, beta) = (
            StringSet::new(n, na).unwrap(),
            StringSet::new(n, nb).unwrap(),
        );
        let dim = alpha.count() * beta.count();
        let mut rng = Seeded::splitmix64(3061 + dim as u64);
        let x = unit_block(dim, weights.len(), &mut rng);
        let (gamma, gamma2) = run(&budget, &gpu, (&alpha, &beta), Layout::Full, weights, &x);
        let (want, want2) = host_rdm12(&alpha, &beta, &x, weights);
        let what = format!("n {n}, ({na}, {nb})");
        let err = relative(&gamma, &want);
        assert!(err < 1e-12, "{what}: gamma off by {err:e}");
        let err = relative(&gamma2, &want2);
        assert!(err < 1e-12, "{what}: Gamma off by {err:e}");
    }
}

/// [`full_layout`] at three weights (one of them zero, whose root is
/// skipped), over open and closed shells, an empty spin, a full one, a
/// single orbital, N_α < N_β and CAS(8,8).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_full_layout_matches_the_host_oracle() {
    let three = [0.6, 0.0, 0.4];
    full_layout(&[
        (4, 2, 2, &[0.5, 0.3, 0.2]),
        (6, 3, 2, &three),
        (5, 0, 2, &three),
        (5, 5, 3, &three),
        (1, 1, 0, &three),
        (1, 1, 1, &[1.0]),
        (6, 2, 3, &three),
        (8, 4, 4, &[0.5, 0.5]),
    ]);
}

/// [`full_layout`] at one weight over 11 orbitals and (5, 4), whose 152,460
/// determinants span three chunks of D. Slow (`docs/testing.md`, "Slow
/// cases"): the host oracle's sums over that space;
/// `the_full_layout_matches_the_host_oracle` is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_full_layout_over_three_chunks_matches_the_host_oracle() {
    if fast_tests() {
        return;
    }
    full_layout(&[(11, 5, 4, &[1.0])]);
}

/// The symmetric layout over one set of each `(n, N)` for both spins: γ
/// and Γ of packed swap-symmetric unit vectors within 1e-12 of the largest
/// element of the oracle's over the full ones, at two weights.
fn symmetric_layout(sets: &[(usize, usize)]) {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let weights = [0.7, 0.3];
    for &(n, e) in sets {
        let set = StringSet::new(n, e).unwrap();
        let m = set.count();
        let mut rng = Seeded::splitmix64(1959 + m as u64);
        let full = swap_symmetric_block(m, weights.len(), &mut rng);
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

/// [`symmetric_layout`] over a single orbital, an empty set, a full one and
/// CAS(4,4) to CAS(8,8).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_symmetric_layout_matches_the_host_oracle() {
    symmetric_layout(&[(1, 1), (5, 0), (5, 5), (4, 2), (6, 3), (8, 4)]);
}

/// [`symmetric_layout`] at CAS(10,10). Slow (`docs/testing.md`, "Slow
/// cases"): the host oracle's sums over 63,504 determinants;
/// `the_symmetric_layout_matches_the_host_oracle` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_symmetric_layout_at_cas_10_10_matches_the_host_oracle() {
    if fast_tests() {
        return;
    }
    symmetric_layout(&[(10, 5)]);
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
                let err = max_abs_diff(gamma, &want);
                assert!(err < 1e-10, "{what}, {layout}: gamma off by {err:e}");
                let err = max_abs_diff(gamma2, &want2);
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

/// The transition RDMs of `bra` and `ket` in `layout` over `alpha` and
/// `beta`: `trans_rdm1`'s γ^IJ, then `trans_rdm12`'s symmetrized γ and Γ,
/// read back.
fn run_trans(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (alpha, beta): (&StringSet, &StringSet),
    layout: Layout,
    (bra, ket): (&[f64], &[f64]),
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    run_trans_over(budget, gpu, (alpha, beta), None, layout, (bra, ket))
}

/// [`run_trans`] over `spaces`, a restricted space of `alpha`'s and
/// `beta`'s strings and its extended space, when given, `bra` and `ket`
/// the space's.
fn run_trans_over(
    budget: &Budget<'_>,
    gpu: &GpuResources,
    (alpha, beta): (&StringSet, &StringSet),
    spaces: Option<(&Space, &Space)>,
    layout: Layout,
    (bra, ket): (&[f64], &[f64]),
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let stream = gpu.stream();
    let one = (alpha.n_orbitals(), alpha.n_electrons()) == (beta.n_orbitals(), beta.n_electrons());
    let mut at = Scratch::new();
    let span_a = at.span(DeviceStringSet::staging_len(alpha));
    let span_b = (!one).then(|| at.span(DeviceStringSet::staging_len(beta)));
    let tables = tables(&at);
    let lease = tables.lease("tables");
    let dev_a = strings(budget, stream, lease.device(0, span_a), alpha, spaces);
    let dev_b = span_b.map(|span| strings(budget, stream, lease.device(0, span), beta, None));
    let dev_b = dev_b.as_ref().unwrap_or(&dev_a);
    let n = alpha.n_orbitals();
    let (bra_d, ket_d) = (
        upload(budget, 0, stream, bra).unwrap(),
        upload(budget, 0, stream, ket).unwrap(),
    );
    let mut gamma1 = budget.device::<f64>(0, n * n);
    let mut gamma = budget.device::<f64>(0, n * n);
    let mut gamma2 = budget.device::<f64>(0, n.pow(4));
    // D's rows: the extended space's over a restricted one.
    let rows = spaces.map_or(bra.len(), |(_, e)| e.dimension());
    let mut scratch = budget.device::<f64>(0, scratch_len(n, rows));
    let sets = (&dev_a, dev_b);
    trans_rdm1(gpu, sets, layout, &bra_d, &ket_d, &mut gamma1, &mut scratch).unwrap();
    trans_rdm12(
        gpu,
        sets,
        layout,
        &bra_d,
        &ket_d,
        &mut gamma,
        &mut gamma2,
        &mut scratch,
    )
    .unwrap();
    (
        download(budget, 0, stream, &gamma1).unwrap(),
        download(budget, 0, stream, &gamma).unwrap(),
        download(budget, 0, stream, &gamma2).unwrap(),
    )
}

/// The transition RDMs on random unit vectors of each `(n, N_α, N_β)` in
/// the full layout: `trans_rdm1` and `trans_rdm12`'s γ and Γ within 1e-12
/// of the largest element of the oracles' (the same sums in another order,
/// as for `rdm12`). A shape under 10,000 determinants takes its bra with
/// itself too, which is `rdm12`'s at weight 1.
fn transition_rdms(shapes: &[(usize, usize, usize)]) {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for &(n, na, nb) in shapes {
        let (alpha, beta) = (
            StringSet::new(n, na).unwrap(),
            StringSet::new(n, nb).unwrap(),
        );
        let dim = alpha.count() * beta.count();
        let mut rng = Seeded::splitmix64(3081 + dim as u64);
        let x = unit_block(dim, 2, &mut rng);
        let (bra, ket) = x.split_at(dim);
        // The equal pair under 10,000 determinants: the oracle's cost is
        // the case's.
        let pairs = [("bra, ket", (bra, ket)), ("bra, bra", (bra, bra))];
        for (pair, (bra, ket)) in pairs.into_iter().take(if dim < 10_000 { 2 } else { 1 }) {
            let (gamma1, gamma, gamma2) =
                run_trans(&budget, &gpu, (&alpha, &beta), Layout::Full, (bra, ket));
            let want1 = host_trans_rdm1(&alpha, &beta, bra, ket);
            let (want, want2) = host_trans_rdm12(&alpha, &beta, bra, ket);
            let what = format!("n {n}, ({na}, {nb}), {pair}");
            let err = relative(&gamma1, &want1);
            assert!(err < 1e-12, "{what}: trans_rdm1 off by {err:e}");
            let err = relative(&gamma, &want);
            assert!(err < 1e-12, "{what}: gamma off by {err:e}");
            let err = relative(&gamma2, &want2);
            assert!(err < 1e-12, "{what}: Gamma off by {err:e}");
        }
    }
}

/// [`transition_rdms`] over open and closed shells, an empty spin, a full
/// one, a single orbital, N_α < N_β and CAS(8,8).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_transition_rdms_match_the_host_oracles() {
    transition_rdms(&[
        (4, 2, 2),
        (6, 3, 2),
        (5, 0, 2),
        (5, 5, 3),
        (1, 1, 0),
        (6, 2, 3),
        (8, 4, 4),
    ]);
}

/// [`transition_rdms`] over 11 orbitals and (5, 4), whose 152,460
/// determinants span five pairs of chunks of D. Slow (`docs/testing.md`,
/// "Slow cases"): the host oracles' sums over that space;
/// `the_transition_rdms_match_the_host_oracles` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_transition_rdms_over_five_pairs_of_chunks_match_the_host_oracles() {
    if fast_tests() {
        return;
    }
    transition_rdms(&[(11, 5, 4)]);
}

/// The transition RDMs in the symmetric layout over one set of each
/// `(n, N)` for both spins: packed swap-symmetric unit vectors against the
/// oracles over the full ones, within 1e-12 of the largest element.
fn symmetric_transition_rdms(sets: &[(usize, usize)]) {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    for &(n, e) in sets {
        let set = StringSet::new(n, e).unwrap();
        let m = set.count();
        let mut rng = Seeded::splitmix64(3081 + m as u64);
        let full = swap_symmetric_block(m, 2, &mut rng);
        let packed = host_pack(m, &full);
        let (bra, ket) = full.split_at(m * m);
        let (packed_bra, packed_ket) = packed.split_at(packed.len() / 2);
        let (gamma1, gamma, gamma2) = run_trans(
            &budget,
            &gpu,
            (&set, &set),
            Layout::Symmetric,
            (packed_bra, packed_ket),
        );
        let want1 = host_trans_rdm1(&set, &set, bra, ket);
        let (want, want2) = host_trans_rdm12(&set, &set, bra, ket);
        let what = format!("n {n}, N {e}");
        let err = relative(&gamma1, &want1);
        assert!(err < 1e-12, "{what}: trans_rdm1 off by {err:e}");
        let err = relative(&gamma, &want);
        assert!(err < 1e-12, "{what}: gamma off by {err:e}");
        let err = relative(&gamma2, &want2);
        assert!(err < 1e-12, "{what}: Gamma off by {err:e}");
    }
}

/// [`symmetric_transition_rdms`] over a single orbital, an empty set, a
/// full one and CAS(4,4) to CAS(8,8).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_symmetric_transition_rdms_match_the_host_oracles() {
    symmetric_transition_rdms(&[(1, 1), (5, 0), (5, 5), (4, 2), (6, 3), (8, 4)]);
}

/// [`symmetric_transition_rdms`] at CAS(10,10). Slow (`docs/testing.md`,
/// "Slow cases"): the host oracles' sums over 63,504 determinants;
/// `the_symmetric_transition_rdms_match_the_host_oracles` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_symmetric_transition_rdms_at_cas_10_10_match_the_host_oracles() {
    if fast_tests() {
        return;
    }
    symmetric_transition_rdms(&[(10, 5)]);
}

/// D of the full-layout vector `c` over one set for both spins, column
/// `p n + q` of determinant K `⟨c|E_pq|K⟩`, column-major: over every
/// determinant, then over the triangle `a ≥ b` alone, each off-diagonal
/// row scaled by √2, the symmetric layout's.
fn host_d(set: &StringSet, c: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (m, nn) = (set.count(), set.n_orbitals().pow(2));
    let (rows, folded) = (m * m, triangle_len(m));
    let (mut full, mut triangle) = (vec![0.0; rows * nn], vec![0.0; folded * nn]);
    let mut d = vec![0.0; nn];
    for a in 0..m {
        for b in 0..m {
            one_replacement(set, set, c, (a, b), &mut d);
            for (pq, &x) in d.iter().enumerate().filter(|(_, x)| **x != 0.0) {
                full[pq * rows + a * m + b] = x;
                if a >= b {
                    let scale = if a == b { 1.0 } else { SQRT_2 };
                    triangle[pq * folded + lower_index(a, b)] = scale * x;
                }
            }
        }
    }
    (full, triangle)
}

/// `Γ_tuvw = M(tu, wv) − δ_uv γ_tw` from the lower triangle of the
/// column-major `m`.
fn host_assemble(n: usize, m: &[f64], gamma: &[f64]) -> Vec<f64> {
    let nn = n * n;
    let mut gamma2 = vec![0.0; nn * nn];
    for (at, x) in gamma2.iter_mut().enumerate() {
        let (tu, v, w) = (at / nn, at / n % n, at % n);
        let wv = w * n + v;
        *x = m[tu.max(wv) + nn * tu.min(wv)];
        if tu % n == v {
            *x -= gamma[tu / n * n + w];
        }
    }
    gamma2
}

/// `rdm12`'s and `trans_rdm12`'s Γ at CAS(10,10), M by gemms, against the
/// same D's M by the library's `syrk` and `syr2k` in this process, within
/// 1e-12 of the largest element: two seeded swap-symmetric unit vectors,
/// averaged at [0.7, 0.3] and as bra and ket, in either layout. The
/// reference's D is the host's, its γ the call's own, which no product of
/// M enters. The bar is the oracles', the same products of order one summed
/// in another order.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_gemms_give_the_rank_k_updates_rdms_at_cas_10_10() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let set = StringSet::new(10, 5).unwrap();
    let (n, m) = (set.n_orbitals(), set.count());
    let (nn, weights) = (n * n, [0.7, 0.3]);
    let mut rng = Seeded::splitmix64(7428);
    let full = swap_symmetric_block(m, 2, &mut rng);
    let packed = host_pack(m, &full);
    let (full_d, folded_d): (Vec<_>, Vec<_>) = full.chunks(m * m).map(|c| host_d(&set, c)).unzip();
    for (layout, x, d) in [
        (Layout::Full, &full, &full_d),
        (Layout::Symmetric, &packed, &folded_d),
    ] {
        let [k, order] = [d[0].len() / nn, nn].map(|x| i32::try_from(x).unwrap());
        let on_card = [0, 1].map(|r: usize| upload(&budget, 0, stream, &d[r]).unwrap());
        let zeros = vec![0.0; nn * nn];
        let mut by_syrk = upload(&budget, 0, stream, &zeros).unwrap();
        for (w, d) in weights.into_iter().zip(&on_card) {
            gpu.syrk(LOWER, OP_T, order, k, w, d, k, 1.0, &mut by_syrk, order)
                .unwrap();
        }
        let mut by_syr2k = upload(&budget, 0, stream, &zeros).unwrap();
        let [bra, ket] = &on_card;
        gpu.syr2k(
            LOWER,
            OP_T,
            order,
            k,
            0.5,
            bra,
            k,
            ket,
            k,
            1.0,
            &mut by_syr2k,
            order,
        )
        .unwrap();
        let (gamma, gamma2) = run(&budget, &gpu, (&set, &set), layout, &weights, x);
        let pair = x.split_at(x.len() / 2);
        let (_, trans, trans2) = run_trans(&budget, &gpu, (&set, &set), layout, pair);
        for (call, product, gamma, gamma2) in [
            ("rdm12", &by_syrk, &gamma, &gamma2),
            ("trans_rdm12", &by_syr2k, &trans, &trans2),
        ] {
            let product = download(&budget, 0, stream, product).unwrap();
            let err = relative(gamma2, &host_assemble(n, &product, gamma));
            println!("{call}, {layout:?}: {err:.2e} of the largest element");
            assert!(err < 1e-12, "{call}, {layout:?}: Gamma off by {err:e}");
        }
    }
}

/// Against PySCF: every ordered pair of the CI vectors `direct_spin1.json`
/// stores (water's two lowest singlets in STO-3G, and each case's ground
/// state with itself), `trans_rdm1` against the transpose of PySCF's
/// `trans_rdm1(bra, ket)` and `trans_rdm12`'s γ and Γ against the
/// symmetrized `trans_rdm12` of `trans_rdm.json`, within 1e-10 on each
/// element, in the full layout and, the vectors being singlets over
/// N_α = N_β, packed in the symmetric one. The bar is `rdm12`'s: the
/// vectors are the stored ones, so the difference is PySCF's summation.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_transition_rdms_match_pyscfs() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let data = |file: &str| -> serde_json::Value {
        let path = format!("{}/tests/data/{file}", env!("CARGO_MANIFEST_DIR"));
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    };
    let (stored, trans) = (data("direct_spin1.json"), data("trans_rdm.json"));
    let mut checked = 0;
    for (case, want) in stored["cases"]
        .as_array()
        .unwrap()
        .iter()
        .zip(trans["cases"].as_array().unwrap())
    {
        let name = case["name"].as_str().unwrap();
        assert_eq!(want["name"], case["name"]);
        let n = case["n_orbitals"].as_u64().unwrap() as usize;
        let na = case["n_alpha"].as_u64().unwrap() as usize;
        let set = StringSet::new(n, na).unwrap();
        assert_eq!(case["n_beta"].as_u64().unwrap() as usize, na, "{name}");
        let m = set.count();
        // Each stored root's vector.
        let mut vectors = std::collections::BTreeMap::new();
        for average in case["rdm12"].as_array().unwrap() {
            let x = values(&average["vectors"]);
            for (root, v) in average["roots"]
                .as_array()
                .unwrap()
                .iter()
                .zip(x.chunks(m * m))
            {
                vectors.insert(root.as_u64().unwrap(), v.to_vec());
            }
        }
        for pair in want["pairs"].as_array().unwrap() {
            let (b, k) = (pair["bra"].as_u64().unwrap(), pair["ket"].as_u64().unwrap());
            let (bra, ket) = (&vectors[&b], &vectors[&k]);
            // PySCF's trans_rdm1 is ⟨bra|a†_q a_p|ket⟩ at [p, q]: γ^IJ's
            // transpose.
            let pyscf1 = values(&pair["trans_rdm1"]);
            let want1: Vec<f64> = (0..n * n).map(|i| pyscf1[(i % n) * n + i / n]).collect();
            let (want, want2) = (values(&pair["rdm1"]), values(&pair["rdm2"]));
            let full = run_trans(&budget, &gpu, (&set, &set), Layout::Full, (bra, ket));
            let packed = run_trans(
                &budget,
                &gpu,
                (&set, &set),
                Layout::Symmetric,
                (&host_pack(m, bra), &host_pack(m, ket)),
            );
            for ((gamma1, gamma, gamma2), layout) in [(&full, "full"), (&packed, "symmetric")] {
                let what = format!("{name}, roots ({b}, {k}), {layout}");
                let err = max_abs_diff(gamma1, &want1);
                assert!(err < 1e-10, "{what}: trans_rdm1 off by {err:e}");
                let err = max_abs_diff(gamma, &want);
                assert!(err < 1e-10, "{what}: gamma off by {err:e}");
                let err = max_abs_diff(gamma2, &want2);
                assert!(err < 1e-10, "{what}: Gamma off by {err:e}");
            }
            checked += 1;
        }
    }
    assert!(checked >= 7, "every pair: {checked}");
}

/// A restricted space: its two sets, built at one more hole and electron
/// than its limits, and the space and its extended space over them.
struct Restricted {
    alpha: StringSet,
    beta: StringSet,
    space: Space,
    extended: Space,
}

impl Restricted {
    /// N_α and N_β in n orbitals, RAS1 and RAS3 of `n1` and `n3`, `fewest`
    /// to `holes` holes and at most `electrons` electrons, the extended
    /// space one hole below as one above.
    fn new(
        n: usize,
        (na, nb): (usize, usize),
        (n1, n3): (usize, usize),
        (fewest, holes, electrons): (usize, usize, usize),
    ) -> Self {
        let set = |e| StringSet::restricted(n, e, n1, n3, holes + 1, electrons + 1).unwrap();
        let (alpha, beta) = (set(na), set(nb));
        let space = Space::new(&alpha, &beta, fewest, holes, electrons).unwrap();
        let below = fewest.saturating_sub(1);
        let extended = Space::new(&alpha, &beta, below, holes + 1, electrons + 1).unwrap();
        Self {
            alpha,
            beta,
            space,
            extended,
        }
    }

    /// The sets, as the device runs take them.
    fn sets(&self) -> (&StringSet, &StringSet) {
        (&self.alpha, &self.beta)
    }

    /// The space and its extended space, as the device runs take them.
    fn spaces(&self) -> Option<(&Space, &Space)> {
        Some((&self.space, &self.extended))
    }

    /// The sets and the space, as the oracles take them.
    fn oracle(&self) -> (&StringSet, &StringSet, &Space) {
        (&self.alpha, &self.beta, &self.space)
    }
}

/// `ras_direct_spin1.json`'s cases.
fn ras_cases() -> Vec<serde_json::Value> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/ras_direct_spin1.json"
    );
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    doc["cases"].as_array().unwrap().clone()
}

/// A case of `ras_direct_spin1.json`, its space built from its spec, and
/// the map from its full-layout vectors to the space's: a full vector's
/// elements in the space's block order, each determinant checked to sit
/// at its element.
fn ras_case(case: &serde_json::Value) -> (Restricted, impl Fn(&[f64]) -> Vec<f64>) {
    let name = case["name"].as_str().unwrap();
    let int = |key: &str| case[key].as_u64().unwrap() as usize;
    let ras: Vec<usize> = (case["ras"].as_array().unwrap().iter())
        .map(|x| x.as_u64().unwrap() as usize)
        .collect();
    let r = Restricted::new(
        int("n_orbitals"),
        (int("n_alpha"), int("n_beta")),
        (ras[0], ras[2]),
        (0, int("max_holes"), int("max_electrons")),
    );
    // (I_α, I_β, element of the full layout), by element of the space.
    let dets: Vec<[usize; 3]> = (case["determinants"].as_array().unwrap().iter())
        .map(|d| [0, 1, 2].map(|k| d[k].as_u64().unwrap() as usize))
        .collect();
    assert_eq!(dets.len(), r.space.dimension(), "{name}");
    for (at, &[a, b, _]) in dets.iter().enumerate() {
        assert_eq!(r.space.element(a, b), Some(at), "{name}: ({a}, {b})");
    }
    let gather = move |full: &[f64]| dets.iter().map(|d| full[d[2]]).collect::<Vec<f64>>();
    (r, gather)
}

/// A larger restricted space: n orbitals, N_α and N_β, RAS1 and RAS3, and
/// the limits: the fewest and the most holes, and the most electrons.
type Larger = (usize, (usize, usize), (usize, usize), (usize, usize, usize));

/// `rdm12`, `trans_rdm1` and `trans_rdm12` over a restricted space against
/// the host oracles over the space's determinants (`oracles/space.rs`),
/// within 1e-12 of the largest element of each: on two of the stored
/// vectors of each case of `ras_direct_spin1.json` when `stored` (a
/// singlet over three subspaces, a doublet, a triplet, an empty RAS1, an
/// empty RAS3), and on two random unit vectors of each `larger` space.
/// `rdm12` averages the two at [0.6, 0.4]; the transition RDMs take them as
/// bra and ket. The bar is the CAS path's: the same products of order one
/// summed in another order.
fn restricted_space(stored: bool, larger: &[Larger]) {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let mut cases: Vec<(String, Restricted, Vec<f64>)> = ras_cases()
        .iter()
        .filter(|_| stored)
        .map(|case| {
            let (r, gather) = ras_case(case);
            let stored = case["vectors"].as_array().unwrap();
            let x = [&stored[0], &stored[1]]
                .iter()
                .flat_map(|v| gather(&values(v)))
                .collect();
            (case["name"].as_str().unwrap().to_owned(), r, x)
        })
        .collect();
    for &(n, sector, subspaces, limits) in larger {
        let r = Restricted::new(n, sector, subspaces, limits);
        let mut rng = Seeded::splitmix64(4729 + r.space.dimension() as u64);
        let x = unit_block(r.space.dimension(), 2, &mut rng);
        let name = format!("n {n}, {sector:?}, RAS1 and RAS3 {subspaces:?} at {limits:?}");
        cases.push((name, r, x));
    }
    let weights = [0.6, 0.4];
    for (name, r, x) in &cases {
        let dim = r.space.dimension();
        assert!(
            r.extended.dimension() > dim,
            "{name}: the extended space adds rows"
        );
        let (bra, ket) = x.split_at(dim);
        // The oracle's unsymmetrized pair, each order.
        let (bk1, bk2) = host_trans_rdm12_space(r.oracle(), bra, ket);
        let (kb1, kb2) = host_trans_rdm12_space(r.oracle(), ket, bra);
        let (bb1, bb2) = host_trans_rdm12_space(r.oracle(), bra, bra);
        let (kk1, kk2) = host_trans_rdm12_space(r.oracle(), ket, ket);
        let mix = |a: &[f64], b: &[f64], (wa, wb): (f64, f64)| -> Vec<f64> {
            a.iter().zip(b).map(|(x, y)| wa * x + wb * y).collect()
        };
        let (gamma, gamma2) = run_over(
            &budget,
            &gpu,
            r.sets(),
            r.spaces(),
            Layout::Full,
            &weights,
            x,
        );
        let err = relative(&gamma, &mix(&bb1, &kk1, (0.6, 0.4)));
        assert!(err < 1e-12, "{name}: rdm12's gamma off by {err:e}");
        let err = relative(&gamma2, &mix(&bb2, &kk2, (0.6, 0.4)));
        assert!(err < 1e-12, "{name}: rdm12's Gamma off by {err:e}");
        let (gamma1, gamma, gamma2) = run_trans_over(
            &budget,
            &gpu,
            r.sets(),
            r.spaces(),
            Layout::Full,
            (bra, ket),
        );
        let err = relative(&gamma1, &host_trans_rdm1_space(r.oracle(), bra, ket));
        assert!(err < 1e-12, "{name}: trans_rdm1 off by {err:e}");
        let err = relative(&gamma1, &bk1);
        assert!(err < 1e-12, "{name}: trans_rdm1 off the pair's by {err:e}");
        let err = relative(&gamma, &mix(&bk1, &kb1, (0.5, 0.5)));
        assert!(err < 1e-12, "{name}: trans_rdm12's gamma off by {err:e}");
        let err = relative(&gamma2, &mix(&bk2, &kb2, (0.5, 0.5)));
        assert!(err < 1e-12, "{name}: trans_rdm12's Gamma off by {err:e}");
    }
}

/// [`restricted_space`] on the stored vectors, CAS(8,8) at one hole and one
/// electron, and (5, 3) in 9 orbitals at two of each.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_restricted_space_matches_the_host_oracles() {
    restricted_space(
        true,
        &[
            (8, (4, 4), (2, 2), (0, 1, 1)),
            (9, (5, 3), (3, 3), (0, 2, 2)),
        ],
    );
}

/// [`restricted_space`] under a lower limit on RAS1's holes, on
/// [`LOWER_SPACES`]: the extended space one hole below the space's least
/// as one above its most (`experimental/ras/hexs/results/rdm/reach.json`
/// measured the reach exact within 2.7e-15).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn under_a_lower_limit_the_space_matches_the_host_oracles() {
    let spaces = LOWER_SPACES.map(|(n, sector, [n1, _, n3], limits)| (n, sector, (n1, n3), limits));
    restricted_space(false, &spaces);
}

/// Planted: the dm2 of a seeded random unit vector of [2, 3, 1]'s space at
/// three holes, its extended space's lower limit left at the space's, the
/// determinants of two holes left out of the intermediate, misses the
/// oracle's by more than 1e-2 of its largest element (`reach.json`
/// measured 0.36 on its vector): one hole below is what makes the sum
/// complete.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn an_extended_space_no_hole_below_the_lower_limit_misses() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let ras = Ras::new(LOWER_SPACES[3]);
    let (_, _, _, (fewest, holes, electrons)) = LOWER_SPACES[3];
    let short = Space::new(&ras.alpha, &ras.beta, fewest, holes + 1, electrons + 1).unwrap();
    let mut rng = Seeded::splitmix64(60_280);
    let c = unit_block(ras.space.dimension(), 1, &mut rng);
    let sets = (&ras.alpha, &ras.beta);
    let spaces = Some((&ras.space, &short));
    let (_, dm2) = run_over(&budget, &gpu, sets, spaces, Layout::Full, &[1.0], &c);
    let (_, want) = host_trans_rdm12_space(ras.oracle(), &c, &c);
    let miss = relative(&dm2, &want);
    assert!(miss > 1e-2, "no hole below misses by only {miss:e}");
}

/// The transition 1-RDM between two spaces' vectors, a dipole's: a seeded
/// random unit vector of [2, 3, 1] at up to two holes, its bra, and one of
/// the same space at one hole at least, its ket put into the first's
/// layout by `Space::embed`. The copy is the ket at each determinant's
/// element there and zero elsewhere, exactly, and `trans_rdm1` over the
/// larger space is within 1e-12 of the largest element of the host's
/// ⟨bra|E_pq|ket⟩ over the whole CAS sector.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn trans_rdm1_between_two_spaces_is_the_embedded_kets() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let (n, sector, subspaces, (_, holes, electrons)) = LOWER_SPACES[2];
    let ground = Ras::new((n, sector, subspaces, (0, holes, electrons)));
    let holed = Ras::new(LOWER_SPACES[2]);
    let (large, small) = (ground.space.dimension(), holed.space.dimension());
    assert!(small < large);
    let mut rng = Seeded::splitmix64(60_281);
    let bra = unit_block(large, 1, &mut rng);
    let ket = unit_block(small, 1, &mut rng);
    let mut want = vec![0.0; large];
    for a in 0..ground.alpha.count() {
        for b in 0..ground.beta.count() {
            if let Some(at) = holed.space.element(a, b) {
                want[ground.space.element(a, b).unwrap()] = ket[at];
            }
        }
    }
    let stream = gpu.stream();
    let vector = upload(&budget, 0, stream, &ket).unwrap();
    let mut out = budget.device::<f64>(0, large);
    stream.fill(&mut out, 0xff).unwrap();
    (holed.space)
        .embed(stream, &ground.space, &vector, &mut out)
        .unwrap();
    let wide = download(&budget, 0, stream, &out).unwrap();
    assert_eq!(wide, want, "the ket in the larger space's layout");
    let (sets, spaces) = ground.device();
    let (gamma, _, _) = run_trans_over(&budget, &gpu, sets, spaces, Layout::Full, (&bra, &wide));
    let cas = (&ground.cas.0, &ground.cas.1);
    let (bra, ket) = (ground.embed(&bra), holed.embed(&ket));
    let err = relative(&gamma, &host_trans_rdm1(cas.0, cas.1, &bra, &ket));
    assert!(err < 1e-12, "trans_rdm1 off the CAS sector's by {err:e}");
}

/// [`restricted_space`] over 10 orbitals and (5, 5) at two holes and two
/// electrons. Slow (`docs/testing.md`, "Slow cases"): the host oracles'
/// sums over that space; `the_restricted_space_matches_the_host_oracles` is
/// its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_restricted_space_of_10_orbitals_matches_the_host_oracles() {
    if fast_tests() {
        return;
    }
    restricted_space(false, &[(10, (5, 5), (3, 3), (0, 2, 2))]);
}

/// Against the masked `fci.direct_spin1`: on every case of
/// `ras_direct_spin1.json`, `rdm12` of its state average's roots, the
/// stored vectors in the space's block order, at its weights, γ and Γ
/// within 1e-10 of the fixture's weighted `make_rdm12` on each element.
/// The bar is the CAS path's against PySCF: the vectors are the stored
/// ones, so the difference is PySCF's summation over the full layout.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn rdm12_over_a_space_matches_the_masked_fcis_make_rdm12() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let mut checked = 0;
    for case in ras_cases() {
        let name = case["name"].as_str().unwrap();
        let (r, gather) = ras_case(&case);
        let average = &case["state_average"];
        let weights: Vec<f64> = (average["weights"].as_array().unwrap().iter())
            .map(|w| w.as_f64().unwrap())
            .collect();
        let roots = case["roots"].as_array().unwrap();
        let x: Vec<f64> = (average["roots"].as_array().unwrap().iter())
            .flat_map(|k| gather(&values(&roots[k.as_u64().unwrap() as usize]["vector"])))
            .collect();
        let (gamma, gamma2) = run_over(
            &budget,
            &gpu,
            r.sets(),
            r.spaces(),
            Layout::Full,
            &weights,
            &x,
        );
        let err = max_abs_diff(&gamma, &values(&average["rdm1"]));
        assert!(err < 1e-10, "{name}: gamma off by {err:e}");
        let err = max_abs_diff(&gamma2, &values(&average["rdm2"]));
        assert!(err < 1e-10, "{name}: Gamma off by {err:e}");
        checked += 1;
    }
    assert!(checked >= 5, "every case's state average: {checked}");
}
