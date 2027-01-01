//! Λ formed on the host (tier 4): `fb_mrpt::nevpt2::adjoint::sc_adjoint_rows`
//! and `fb_mrpt::nevpt2::qd_adjoint::qd_adjoint_rows`, whose walk and
//! h2e's adjoint add onto the builders' block bars and whose Λ reaches the
//! host a run of orbital rows at a time (`docs/nevpt2_gradient.md`, "What
//! it holds"), against `sc_adjoint` and `qd_adjoint` onto Λ whole on gpu0.
//! Both run under one `with_tile_cap` of four orbital rows of Λ, so Λ
//! comes down in three runs of the twelve orbitals and the RDM tiles and
//! the symmetrization's batches are the same in both.
//!
//! - **Λ within 1e-13 of its largest element** (`docs/nevpt2_gradient.md`,
//!   "The bars", the row "A walk in batches, an adjoint in tiles", as
//!   `nevpt2_lambda_target_device.rs` holds the block bars by rows): each
//!   element takes the same terms, the walk's slab bars, the builders'
//!   terms and h2e's, summed in another order, the walk's B_vc bar apart
//!   from B_cv's.
//! - **Λ's symmetrization exact**: on the host, the same two halvings and
//!   one add as on gpu0, so every Λ_L is symmetric bit for bit.
//! - **h̄ and y within 1e-13 of their largest element**: no sum of theirs
//!   moves.
//! - At one root (SC's eight classes), at QD's two at a state's W = u uᵀ
//!   and at a coupling's pair W = (u vᵀ + v uᵀ) / 2 (SC's couplings), all
//!   electron and with the lowest core orbital frozen.
//!
//! The inputs are random, h symmetric with its diagonal spread over the
//! core, active and virtual orbitals so no denominator nears zero, and
//! each B_L symmetric over its pair, on 12 orbitals (3 core, 4 active, 5
//! virtual) and 10 aux functions, the roots random unit CAS(4,4) vectors:
//! the two paths read the same doubles, so no molecule is needed. X and A
//! read Λ where it lies (`orbital_source` takes Λ's batch from the host
//! as it took it down), so they follow Λ; the steps' gradient and coupling
//! cases hold them at their bars.
//!
//! Measured on the gfx1200 (HIP): Λ within 1.6e-16 of its largest element,
//! h̄ and y bit for bit; 4 s.

#![expect(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use fb_ci::rdm::Parity;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core_gpu::budget::{Kind, Layout};
use fb_core_gpu::device::{GpuResources, part};
use fb_core_gpu::testing::{download, upload};
use fb_mrpt::class::Batch;
use fb_mrpt::functional::Functional;
use fb_mrpt::integrals::{Counts, TILE_BYTES};
use fb_mrpt::nevpt2::adjoint::{sc_adjoint, sc_adjoint_rows};
use fb_mrpt::nevpt2::qd_adjoint::{self, qd_adjoint, qd_adjoint_rows};
use fb_mrpt::nevpt2::sc_adjoint::{
    class_energies_adjoint, class_energies_adjoint_scratch, sc_effective_hamiltonian_adjoint,
    sc_effective_hamiltonian_adjoint_scratch,
};

use crate::common::fd;
use crate::common::qd_point::ledger;

/// The aux functions, the core (the frozen among it), active and virtual
/// orbitals.
const AUX: usize = 10;
const CORE: usize = 3;
const ACT: usize = 4;
const VIRT: usize = 5;
/// Four orbital rows of Λ a run: three runs of the twelve.
const ROWS: usize = 4;
/// Λ, h̄ and y against the whole Λ's run, of each one's largest element.
const SAME_SUMS: f64 = 1e-13;
/// The slabs' batch in the walks.
const WIDTH: Batch = Batch::Width(2);

/// `m² x` random values, symmetric over the pair `(p, q)` of `[p][q][x]`,
/// scaled by `scale`.
fn symmetric(seed: u64, m: usize, x: usize, scale: f64) -> Vec<f64> {
    let v = fd::direction(seed, m * m * x);
    (0..m * m * x)
        .map(|k| {
            let (p, q, l) = (k / (m * x), (k / x) % m, k % x);
            scale * 0.5 * (v[k] + v[(q * m + p) * x + l])
        })
        .collect()
}

/// `got` against `want` within [`SAME_SUMS`] of `want`'s largest element.
fn same(case: &str, what: &str, want: &[f64], got: &[f64]) {
    assert_eq!(want.len(), got.len(), "{case}: {what}'s length");
    let largest = want.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
    assert!(largest > 0.0, "{case}: {what} is written");
    let worst = want
        .iter()
        .zip(got)
        .fold(0.0_f64, |w, (a, b)| w.max((a - b).abs()));
    assert!(
        worst <= SAME_SUMS * largest,
        "{case}: {what} from the host path within {:.3e} of its largest {largest:.3e}, over \
         {SAME_SUMS:e}",
        worst / largest
    );
    println!(
        "{case}: {what} within {:.3e} of its largest",
        worst / largest
    );
}

/// Every Λ_L symmetric bit for bit over its orbital pair.
fn exactly_symmetric(case: &str, lambda: &[f64], m: usize) {
    for p in 0..m {
        for r in 0..p {
            for l in 0..AUX {
                let (a, b) = (lambda[(p * m + r) * AUX + l], lambda[(r * m + p) * AUX + l]);
                assert_eq!(a.to_bits(), b.to_bits(), "{case}: Λ_{l} at ({p}, {r})");
            }
        }
    }
}

/// Slow: `nevpt2_lambda_target_device.rs`'s
/// `every_walk_onto_the_block_bars_by_rows_is_onto_the_whole_lambda` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "one card and its tables, then each walk's two targets compared over them"
)]
fn lambda_on_the_host_by_row_runs_is_lambda_whole_on_gpu0() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let books = ledger();
    let budget = books.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let m = CORE + ACT + VIRT;
    let set = StringSet::new(ACT, ACT / 2).unwrap();
    let dim = set.count() * set.count();

    // The strings, tenants of a lease of their own.
    let tables = ledger();
    let mut at = Layout::new();
    let span_a = at.span(DeviceStringSet::staging_len(&set));
    let span_b = at.span(DeviceStringSet::staging_len(&set));
    tables.budget("tables").scratch(0, Kind::Device, at.bytes());
    tables.finish(&["tables"], &[vec![]]).unwrap();
    let lease = tables.lease("tables");
    let mut alpha = DeviceStringSet::new(lease.device(0, span_a), &set);
    let mut beta = DeviceStringSet::new(lease.device(0, span_b), &set);
    for copy in [&mut alpha, &mut beta] {
        let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(&set));
        drop(copy.upload(stream, &set, staging).unwrap().sync().unwrap());
    }

    // h: core near −2, active near 0 and virtual near 2 on the diagonal.
    let mut h = symmetric(40_660, m, 1, 0.05);
    for p in 0..m {
        let level = match p {
            p if p < CORE => -2.0 - 0.3 * p as f64,
            p if p < CORE + ACT => 0.1 * (p - CORE) as f64,
            p => 2.0 + 0.3 * (p - CORE - ACT) as f64,
        };
        h[p * m + p] += level;
    }
    let b = symmetric(40_661, m, AUX, 0.2);
    let mut roots = Vec::new();
    for r in 0..2 {
        let v = fd::direction(40_662 + r, dim);
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        roots.extend(v.iter().map(|x| x / norm));
    }
    let (h_dev, b_dev, roots_dev) = (
        upload(&budget, 0, stream, &h).unwrap(),
        upload(&budget, 0, stream, &b).unwrap(),
        upload(&budget, 0, stream, &roots).unwrap(),
    );
    let whole = AUX * m * m;
    let cap = ROWS * m * AUX * size_of::<f64>();
    // A state's W = u uᵀ and a coupling's (u vᵀ + v uᵀ) / 2 over two
    // states, u and v orthonormal.
    let (c, s) = (0.8, 0.6);
    let (u, v) = ([c, s], [-s, c]);
    let state: Vec<f64> = (0..4).map(|k| u[k / 2] * u[k % 2]).collect();
    let pair: Vec<f64> = (0..4)
        .map(|k| 0.5 * (u[k / 2] * v[k % 2] + v[k / 2] * u[k % 2]))
        .collect();

    for frozen in [0, 1] {
        let f = Functional {
            counts: Counts {
                aux: AUX,
                core: CORE - frozen,
                act: ACT,
                virt: VIRT,
            },
            frozen,
            electrons: ACT,
            tile_bytes: TILE_BYTES,
        };
        let counts = f.counts;
        let integrals = (part(&h_dev, 0, m * m), part(&b_dev, 0, whole));
        let sets = (&alpha, &beta);

        // One root, SC's eight classes.
        {
            let case = format!("one root, {frozen} frozen");
            let (ad, ap) = {
                let f = Functional {
                    tile_bytes: cap,
                    ..f
                };
                f.adjoint_scratch(dim)
            }
            .unwrap();
            let (wd, wp) = class_energies_adjoint_scratch(&counts, WIDTH).unwrap();
            let mut scratch = budget.device::<f64>(0, ad.max(wd).max(whole));
            let mut host = Some(budget.pinned::<f64>(0, ap.max(wp).max(whole)));
            let len = f.arrays_len();
            let (mut arrays, mut bars) =
                (budget.device::<f64>(0, len), budget.device::<f64>(0, len));
            let (mut h_bar, mut y) = (budget.device::<f64>(0, m * m), budget.device::<f64>(0, dim));
            let mut lambda = budget.device::<f64>(0, whole);
            let vector = part(&roots_dev, 0, dim);
            let gpu = &*gpu;
            {
                let f = Functional {
                    tile_bytes: cap,
                    ..f
                };
                sc_adjoint(
                    gpu,
                    &f,
                    integrals,
                    sets,
                    (&vector, Parity::None),
                    |built, energy_bars, lambda, host, scratch| {
                        class_energies_adjoint(
                            gpu,
                            &counts,
                            &built.blocks(),
                            &built.inputs(),
                            WIDTH,
                            energy_bars,
                            lambda,
                            host,
                            scratch,
                        )
                    },
                    (&mut arrays, &mut bars),
                    (&mut h_bar, &mut lambda, &mut y),
                    &mut host,
                    &mut scratch,
                )
            }
            .unwrap();
            let want = (
                download(&budget, 0, stream, &part(&lambda, 0, whole)).unwrap(),
                download(&budget, 0, stream, &part(&h_bar, 0, m * m)).unwrap(),
                download(&budget, 0, stream, &part(&y, 0, dim)).unwrap(),
            );
            let mut on_host = vec![f64::NAN; whole];
            {
                let f = Functional {
                    tile_bytes: cap,
                    ..f
                };
                sc_adjoint_rows(
                    gpu,
                    &f,
                    integrals,
                    sets,
                    (&vector, Parity::None),
                    |built, energy_bars, blocks, host, scratch| {
                        class_energies_adjoint(
                            gpu,
                            &counts,
                            &built.blocks(),
                            &built.inputs(),
                            WIDTH,
                            energy_bars,
                            blocks,
                            host,
                            scratch,
                        )
                    },
                    (&mut arrays, &mut bars),
                    (&mut h_bar, &mut on_host[..], &mut y),
                    &mut host,
                    &mut scratch,
                )
            }
            .unwrap();
            same(&case, "Λ", &want.0, &on_host);
            exactly_symmetric(&case, &on_host, m);
            same(
                &case,
                "h̄",
                &want.1,
                &download(&budget, 0, stream, &part(&h_bar, 0, m * m)).unwrap(),
            );
            same(
                &case,
                "y",
                &want.2,
                &download(&budget, 0, stream, &part(&y, 0, dim)).unwrap(),
            );
        }

        // QD's two roots, SC's couplings, at a state's W and a pair's.
        for (name, w) in [("a state's W", &state), ("a coupling's W", &pair)] {
            let case = format!("two roots at {name}, {frozen} frozen");
            let n = 2;
            let weights = [0.5, 0.5];
            let walk = sc_effective_hamiltonian_adjoint_scratch(&counts, WIDTH).unwrap();
            let (ad, ap) = {
                let f = Functional {
                    tile_bytes: cap,
                    ..f
                };
                qd_adjoint::adjoint_scratch(&f, dim, walk)
            }
            .unwrap();
            let mut scratch = budget.device::<f64>(0, ad.max(whole));
            let mut host = Some(budget.pinned::<f64>(0, ap.max(whole)));
            let (arrays_len, bars_len) = qd_adjoint::arrays_len(&f, n);
            let (mut arrays, mut bars) = (
                budget.device::<f64>(0, arrays_len),
                budget.device::<f64>(0, bars_len),
            );
            let (mut h_bar, mut y) = (
                budget.device::<f64>(0, m * m),
                budget.device::<f64>(0, n * dim),
            );
            let mut lambda = budget.device::<f64>(0, whole);
            let vectors = part(&roots_dev, 0, n * dim);
            let gpu = &*gpu;
            {
                let f = Functional {
                    tile_bytes: cap,
                    ..f
                };
                qd_adjoint(
                    gpu,
                    &f,
                    &weights,
                    integrals,
                    sets,
                    (&vectors, Parity::None),
                    |qd, energy_bars, lambda, transition, host, scratch| {
                        sc_effective_hamiltonian_adjoint(
                            gpu,
                            &counts,
                            &qd.blocks(),
                            &qd.pairs(),
                            w,
                            WIDTH,
                            energy_bars,
                            lambda,
                            transition,
                            host,
                            scratch,
                        )
                    },
                    (&mut arrays, &mut bars),
                    (&mut h_bar, &mut lambda, &mut y),
                    &mut host,
                    &mut scratch,
                )
            }
            .unwrap();
            let want = (
                download(&budget, 0, stream, &part(&lambda, 0, whole)).unwrap(),
                download(&budget, 0, stream, &part(&h_bar, 0, m * m)).unwrap(),
                download(&budget, 0, stream, &part(&y, 0, n * dim)).unwrap(),
            );
            let mut on_host = vec![f64::NAN; whole];
            {
                let f = Functional {
                    tile_bytes: cap,
                    ..f
                };
                qd_adjoint_rows(
                    gpu,
                    &f,
                    &weights,
                    integrals,
                    sets,
                    (&vectors, Parity::None),
                    |qd, energy_bars, blocks, transition, host, scratch| {
                        sc_effective_hamiltonian_adjoint(
                            gpu,
                            &counts,
                            &qd.blocks(),
                            &qd.pairs(),
                            w,
                            WIDTH,
                            energy_bars,
                            blocks,
                            transition,
                            host,
                            scratch,
                        )
                    },
                    (&mut arrays, &mut bars),
                    (&mut h_bar, &mut on_host[..], &mut y),
                    &mut host,
                    &mut scratch,
                )
            }
            .unwrap();
            same(&case, "Λ", &want.0, &on_host);
            exactly_symmetric(&case, &on_host, m);
            same(
                &case,
                "h̄",
                &want.1,
                &download(&budget, 0, stream, &part(&h_bar, 0, m * m)).unwrap(),
            );
            same(
                &case,
                "ȳ",
                &want.2,
                &download(&budget, 0, stream, &part(&y, 0, n * dim)).unwrap(),
            );
        }
    }
}
