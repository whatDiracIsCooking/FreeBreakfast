//! The builders with B_cv, B_vc and B_cc never on gpu0 (tier 4):
//! `fb_mcscf::nevpt2::adjoint::builders_streamed` and
//! `sc_adjoint_streamed`, whose terms over B_cv and B_cc run a batch of the
//! whole core's rows at a time from B's host end and whose walk reads B_cv
//! and B_vc streamed (`docs/nevpt2_gradient.md`, "What it holds"), against
//! `builders` and `sc_adjoint_rows` over B whole on gpu0. Both run under
//! one `with_tile_cap` of one row of the core's run, so the five core rows
//! go in five runs, the walk's B_cv and B_vc stream up in runs of their
//! rows and its bars on them go down onto Λ's host rows in runs of the
//! same (`fb_mcscf::nevpt2::integrals::StreamedBars`), and Λ comes down in
//! runs of its rows.
//!
//! - **h1e, every `h1e_v_*` and ε within 1e-13 of their largest element**
//!   (`docs/nevpt2_gradient.md`, "The bars", the row "A walk in batches,
//!   an adjoint in tiles"): each element takes the same products, the core
//!   sums split by the runs. d is read through every one of them.
//! - **Λ, h̄ and y within 1e-13 of their largest element**: the same terms'
//!   adjoints summed in another order, ε_i's bar on B_cc taken at its run's
//!   rows (B symmetric) and B_cc's diagonal's added on the host.
//! - All electron and with the lowest core orbital frozen, SC's eight
//!   classes at one root.
//! - **QD's** (`fb_mcscf::nevpt2::qd_adjoint::builders_streamed` and
//!   `qd_adjoint_streamed` against `builders` and `qd_adjoint_rows`): two
//!   roots at weights 0.6 and 0.4, so γ_SA's rebuild of g and ε (ε's terms
//!   over B_cc and B_cv by the core's runs again) is not root 0's, h1e,
//!   every `h1e_v_*` and ε_SA forward; Λ, h̄, every root's ȳ, γ̄_SA and
//!   ∂E/∂w_r backwards, at a state's W and at a coupling's (trace 0), SC's
//!   walk; each within the same bar.
//!
//! The inputs are random, as `nevpt2_lambda_host_device.rs`'s: h symmetric
//! with its diagonal spread over the core, active and virtual orbitals,
//! each B_L symmetric over its pair, on 14 orbitals (5 core, 4 active, 5
//! virtual) and 10 aux functions, the root a random unit CAS(4,4) vector.
//! X and A read Λ where it lies, so they follow Λ.
//!
//! Measured on the gfx1200 (HIP): every output within 5.8e-16 of its
//! largest element, h1e bit for bit; 1 s.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use fb_ci::rdm::Parity;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core_gpu::budget::{Kind, Layout};
use fb_core_gpu::device::{GpuResources, part, part_mut};
use fb_mcscf::nevpt2::adjoint::{
    Functional, TILE_BYTES, builders, builders_streamed, sc_adjoint_rows, sc_adjoint_streamed,
};
use fb_mcscf::nevpt2::integrals::{Counts, streamed_scratch};
use fb_mcscf::nevpt2::qd_adjoint::{self, QdBuilt, qd_adjoint_rows, qd_adjoint_streamed};
use fb_mcscf::nevpt2::sc::Batch;
use fb_mcscf::nevpt2::sc_adjoint::{
    class_energies_adjoint, class_energies_adjoint_scratch, sc_effective_hamiltonian_adjoint,
    sc_effective_hamiltonian_adjoint_scratch,
};

use crate::common::fd;
use crate::common::qd_point::ledger;
use fb_core_gpu::testing::{download, upload};

/// The aux functions, the core (the frozen among it), active and virtual
/// orbitals.
const AUX: usize = 10;
const CORE: usize = 5;
const ACT: usize = 4;
const VIRT: usize = 5;
/// Each output against the resident builders', of its largest element.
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
        "{case}: {what} streamed within {:.3e} of its largest {largest:.3e}, over {SAME_SUMS:e}",
        worst / largest
    );
    println!(
        "{case}: {what} within {:.3e} of its largest",
        worst / largest
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(
    clippy::too_many_lines,
    reason = "the inputs, then the forward and the reverse of both paths, in order"
)]
/// Slow: `nevpt2_streamed_bars_device.rs`' `the_streamed_bars_are_the_whole_lambda_in_one_slot_and_in_runs` is its fast representative.
fn builders_by_core_rows_are_the_resident_builders() {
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
    let mut h = symmetric(40_720, m, 1, 0.05);
    for p in 0..m {
        let level = match p {
            p if p < CORE => -2.0 - 0.3 * p as f64,
            p if p < CORE + ACT => 0.1 * (p - CORE) as f64,
            p => 2.0 + 0.3 * (p - CORE - ACT) as f64,
        };
        h[p * m + p] += level;
    }
    let b = symmetric(40_721, m, AUX, 0.2);
    let unit = |seed: u64| {
        let v = fd::direction(seed, dim);
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.iter().map(|x| x / norm).collect::<Vec<_>>()
    };
    let root = unit(40_722);
    // QD's two roots side by side, root 0 the SC case's.
    let roots: Vec<f64> = root.iter().copied().chain(unit(40_723)).collect();
    let (h_dev, b_dev, root_dev, roots_dev) = (
        upload(&budget, 0, stream, &h).unwrap(),
        upload(&budget, 0, stream, &b).unwrap(),
        upload(&budget, 0, stream, &root).unwrap(),
        upload(&budget, 0, stream, &roots).unwrap(),
    );
    // A state's W, u uᵀ, and a coupling's, ½ (u vᵀ + v uᵀ), u ⊥ v.
    let (u, v) = ([0.8, 0.6], [-0.6, 0.8]);
    let state: Vec<f64> = (0..4).map(|k| u[k / 2] * u[k % 2]).collect();
    let pair: Vec<f64> = (0..4)
        .map(|k| 0.5 * (u[k / 2] * v[k % 2] + v[k / 2] * u[k % 2]))
        .collect();
    let whole = AUX * m * m;
    let gpu = &*gpu;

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
        let case = format!("{frozen} frozen");
        let sets = (&alpha, &beta);
        let vector = part(&root_dev, 0, dim);
        let h_mo = part(&h_dev, 0, m * m);
        // One core row a run: a run's doubles a row are B's row, B_cv's
        // and B_cc's and their bars, and a column of h1e_v_sir.
        let row = (m + 2 * (VIRT + CORE)) * AUX + VIRT;
        let cap = row * size_of::<f64>();

        let (ad, ap) = {
            let f = Functional {
                tile_bytes: cap,
                ..f
            };
            f.adjoint_scratch(dim)
        }
        .unwrap();
        let (sd, sp) = {
            let f = Functional {
                tile_bytes: cap,
                ..f
            };
            f.streamed_scratch(dim, Parity::None)
        }
        .unwrap();
        let (wd, wp) = class_energies_adjoint_scratch(&counts, WIDTH).unwrap();
        let mut scratch = budget.device::<f64>(0, ad.max(sd).max(wd).max(whole));
        let mut host = Some(budget.pinned::<f64>(0, ap.max(sp).max(wp).max(whole)));
        let slot = streamed_scratch(&counts, cap);
        assert!(
            slot < counts.lens().cv,
            "{case}: the walk's B_cv streams in runs"
        );
        let mut stage = budget.device::<f64>(0, 4 * slot);
        let mut stage_host = Some(budget.pinned::<f64>(0, slot));
        let mut bars_host = Some(budget.pinned::<f64>(0, slot));
        // B's own pinned end, which the streamed walk's fetches take by value.
        let mut b_end = Some(budget.pinned::<f64>(0, b.len()));
        b_end.as_mut().expect("made").copy_from_slice(&b);
        let (len, (slen, sbars)) = (f.arrays_len(), f.streamed_lens());
        let (mut arrays, mut bars) = (
            budget.device::<f64>(0, len.max(slen)),
            budget.device::<f64>(0, len.max(sbars)),
        );

        // The forward: h1e, every h1e_v_* and ε.
        let outputs = |built: &fb_mcscf::nevpt2::adjoint::Built<'_>| {
            let inputs = built.inputs();
            let get =
                |p: fb_core_gpu::device::Part<'_, f64>| download(&budget, 0, stream, &p).unwrap();
            (
                [
                    get(inputs.h1e),
                    get(inputs.h1e_v_sr),
                    get(inputs.h1e_v_si),
                    get(inputs.h1e_v_sir),
                ],
                built.epsilon().to_vec(),
            )
        };
        let want = {
            let f = Functional {
                tile_bytes: cap,
                ..f
            };
            let built = builders(
                gpu,
                &f,
                (h_mo, part(&b_dev, 0, whole)),
                sets,
                (&vector, Parity::None),
                &mut arrays,
                &mut host,
                &mut scratch,
            )
            .unwrap();
            outputs(&built)
        };
        let got = {
            let f = Functional {
                tile_bytes: cap,
                ..f
            };
            let built = builders_streamed(
                gpu,
                &f,
                (h_mo, &b[..]),
                sets,
                (&vector, Parity::None),
                &mut arrays,
                &mut host,
                &mut scratch,
            )
            .unwrap();
            outputs(&built)
        };
        for (k, name) in ["h1e", "h1e_v_sr", "h1e_v_si", "h1e_v_sir"]
            .iter()
            .enumerate()
        {
            same(&case, name, &want.0[k], &got.0[k]);
        }
        // The active orbitals' ε are zeros on both.
        same(&case, "ε", &want.1, &got.1);

        // The reverse: Λ on the host, h̄ and y.
        let (mut h_bar, mut y) = (budget.device::<f64>(0, m * m), budget.device::<f64>(0, dim));
        let mut resident = vec![f64::NAN; whole];
        let e_want = {
            let f = Functional {
                tile_bytes: cap,
                ..f
            };
            sc_adjoint_rows(
                gpu,
                &f,
                (h_mo, part(&b_dev, 0, whole)),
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
                (&mut h_bar, &mut resident[..], &mut y),
                &mut host,
                &mut scratch,
            )
        }
        .unwrap()
        .0
        .total;
        let want = (
            download(&budget, 0, stream, &part(&h_bar, 0, m * m)).unwrap(),
            download(&budget, 0, stream, &part(&y, 0, dim)).unwrap(),
        );
        let mut streamed = vec![f64::NAN; whole];
        let e_got = {
            let f = Functional {
                tile_bytes: cap,
                ..f
            };
            sc_adjoint_streamed(
                gpu,
                &f,
                (h_mo, &mut b_end),
                sets,
                (&vector, Parity::None),
                |built, source, energy_bars, blocks, host, scratch| {
                    class_energies_adjoint(
                        gpu,
                        &counts,
                        source,
                        &built.inputs(),
                        WIDTH,
                        energy_bars,
                        blocks,
                        host,
                        scratch,
                    )
                },
                (&mut arrays, &mut bars),
                (&mut h_bar, &mut streamed[..], &mut y),
                &mut host,
                (
                    &mut part_mut(&mut stage, 0, 4 * slot),
                    [&mut stage_host, &mut bars_host],
                ),
                &mut scratch,
            )
        }
        .unwrap()
        .0
        .total;
        same(&case, "E", &[e_want], &[e_got]);
        same(&case, "Λ", &resident, &streamed);
        same(
            &case,
            "h̄",
            &want.0,
            &download(&budget, 0, stream, &part(&h_bar, 0, m * m)).unwrap(),
        );
        same(
            &case,
            "y",
            &want.1,
            &download(&budget, 0, stream, &part(&y, 0, dim)).unwrap(),
        );

        // QD's two roots, forward and backwards at a state's W and a
        // coupling's.
        let (n, weights) = (2, [0.6, 0.4]);
        let walk = sc_effective_hamiltonian_adjoint_scratch(&counts, WIDTH).unwrap();
        let (qd_d, qd_p) = {
            let f = Functional {
                tile_bytes: cap,
                ..f
            };
            qd_adjoint::adjoint_scratch(&f, dim, walk)
        }
        .unwrap();
        let (qs_d, qs_p) = {
            let f = Functional {
                tile_bytes: cap,
                ..f
            };
            qd_adjoint::streamed_scratch(&f, n, 1, (dim, Parity::None), walk)
        }
        .unwrap();
        let mut scratch = budget.device::<f64>(0, qd_d.max(qs_d).max(whole));
        let mut host = Some(budget.pinned::<f64>(0, qd_p.max(qs_p).max(whole)));
        // B's own pinned end, which the streamed walk's fetches take by value.
        let mut b_end = Some(budget.pinned::<f64>(0, b.len()));
        b_end.as_mut().expect("made").copy_from_slice(&b);
        let ((len, bars_len), (slen, sbars)) = (
            qd_adjoint::arrays_len(&f, n),
            qd_adjoint::streamed_lens(&f, n),
        );
        let (mut arrays, mut bars) = (
            budget.device::<f64>(0, len.max(slen)),
            budget.device::<f64>(0, bars_len.max(sbars)),
        );
        let vectors = part(&roots_dev, 0, n * dim);
        let qd_outputs = |qd: &QdBuilt<'_>| {
            let inputs = qd.pairs()[0];
            let get =
                |p: fb_core_gpu::device::Part<'_, f64>| download(&budget, 0, stream, &p).unwrap();
            (
                [
                    get(inputs.h1e),
                    get(inputs.h1e_v_sr),
                    get(inputs.h1e_v_si),
                    get(inputs.h1e_v_sir),
                ],
                qd.epsilon().to_vec(),
            )
        };
        let want = {
            let f = Functional {
                tile_bytes: cap,
                ..f
            };
            let qd = qd_adjoint::builders(
                gpu,
                &f,
                &weights,
                (h_mo, part(&b_dev, 0, whole)),
                sets,
                (&vectors, Parity::None),
                &mut arrays,
                &mut host,
                &mut scratch,
            )
            .unwrap();
            qd_outputs(&qd)
        };
        let got = {
            let f = Functional {
                tile_bytes: cap,
                ..f
            };
            let qd = qd_adjoint::builders_streamed(
                gpu,
                &f,
                &weights,
                (h_mo, &b[..]),
                sets,
                (&vectors, Parity::None),
                &mut arrays,
                &mut host,
                &mut scratch,
            )
            .unwrap();
            qd_outputs(&qd)
        };
        let case = format!("two roots, {frozen} frozen");
        for (k, name) in ["h1e", "h1e_v_sr", "h1e_v_si", "h1e_v_sir"]
            .iter()
            .enumerate()
        {
            same(&case, name, &want.0[k], &got.0[k]);
        }
        same(&case, "ε_SA", &want.1, &got.1);

        for (name, w) in [("a state's W", &state), ("a coupling's W", &pair)] {
            let case = format!("two roots at {name}, {frozen} frozen");
            let (mut h_bar, mut y) = (
                budget.device::<f64>(0, m * m),
                budget.device::<f64>(0, n * dim),
            );
            let mut resident = vec![f64::NAN; whole];
            let want_qd = {
                let f = Functional {
                    tile_bytes: cap,
                    ..f
                };
                qd_adjoint_rows(
                    gpu,
                    &f,
                    &weights,
                    (h_mo, part(&b_dev, 0, whole)),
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
                    (&mut h_bar, &mut resident[..], &mut y),
                    &mut host,
                    &mut scratch,
                )
            }
            .unwrap();
            let want = (
                download(&budget, 0, stream, &part(&h_bar, 0, m * m)).unwrap(),
                download(&budget, 0, stream, &part(&y, 0, n * dim)).unwrap(),
            );
            let mut streamed = vec![f64::NAN; whole];
            let got_qd = {
                let f = Functional {
                    tile_bytes: cap,
                    ..f
                };
                qd_adjoint_streamed(
                    gpu,
                    &f,
                    &weights,
                    (h_mo, &mut b_end),
                    sets,
                    (&vectors, Parity::None),
                    |qd, source, energy_bars, blocks, transition, host, scratch| {
                        sc_effective_hamiltonian_adjoint(
                            gpu,
                            &counts,
                            source,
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
                    (&mut h_bar, &mut streamed[..], &mut y),
                    &mut host,
                    (
                        &mut part_mut(&mut stage, 0, 4 * slot),
                        [&mut stage_host, &mut bars_host],
                    ),
                    &mut scratch,
                )
            }
            .unwrap();
            let totals = |e: &[fb_mcscf::nevpt2::sc::ClassEnergies]| -> Vec<f64> {
                e.iter().map(|c| c.total).collect()
            };
            same(
                &case,
                "H_MN",
                &totals(&want_qd.walked),
                &totals(&got_qd.walked),
            );
            same(&case, "ε_SA", &want_qd.epsilon, &got_qd.epsilon);
            same(&case, "Λ", &resident, &streamed);
            same(
                &case,
                "h̄",
                &want.0,
                &download(&budget, 0, stream, &part(&h_bar, 0, m * m)).unwrap(),
            );
            same(
                &case,
                "ȳ",
                &want.1,
                &download(&budget, 0, stream, &part(&y, 0, n * dim)).unwrap(),
            );
            same(&case, "γ̄_SA", &want_qd.gamma_bar, &got_qd.gamma_bar);
            same(&case, "∂E/∂w", &want_qd.weight_bars, &got_qd.weight_bars);
        }
    }
}
