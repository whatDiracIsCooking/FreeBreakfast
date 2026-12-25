//! The streamed adjoints over B's resident pieces (tier 4):
//! `fb_mcscf::nevpt2::adjoint::sc_adjoint_streamed` and
//! `fb_mcscf::nevpt2::qd_adjoint::qd_adjoint_streamed` handed B's pinned
//! host end with its pieces on gpu0 (`fb_mcscf::nevpt2::adjoint::BPieces`,
//! `docs/nevpt2_gradient.md`, "What it holds"), against the same calls
//! handed the bare host end, B's host route.
//!
//! - **Everything bit for bit but y and ȳ**, at four sets of pieces: B whole with the
//!   corners store whole, the corners store alone, the corners store cut
//!   inside B_cv (its first two rows), and nothing resident. A run of
//!   B_cv's or B_vc's rows that lies in the corners store is copied from
//!   it on gpu0, any other taken up from the host end as before, so the
//!   walk's slots hold the same doubles and every later call is the
//!   same. SC at one root, and QD at two roots (weights 0.6 and 0.4) at a
//!   state's W, SC's walk; all electron and with the lowest core orbital
//!   frozen. Under a tile cap of one core row, so B_cv and B_vc stream in
//!   runs and a cut corners store splits them between the two routes.
//! - **y and ȳ within `nevpt2_adjoint_device.rs`' `SPLIT`**: two runs of
//!   the host route itself differ in them by up to 2.5e-16 of their largest
//!   element on the H100 (CUDA), the card's run-to-run differences in the
//!   adjoint onto the CI vector, which no route of B's reaches.
//!
//! The inputs are `nevpt2_adjoint_device.rs`' streamed cases' random ones
//! on 14 orbitals (5 core, 4 active, 5 virtual) and 10 aux functions: a
//! copy is exact whatever its values.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use fb_ci::rdm::Parity;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core_gpu::budget::{Kind, Layout};
use fb_core_gpu::device::{GpuResources, Part, part, part_mut};
use fb_mcscf::nevpt2::adjoint::{BPieces, Functional, sc_adjoint_streamed};
use fb_mcscf::nevpt2::integrals::{Counts, streamed_scratch};
use fb_mcscf::nevpt2::qd_adjoint::{self, qd_adjoint_streamed};
use fb_mcscf::nevpt2::sc::Batch;
use fb_mcscf::nevpt2::sc_adjoint::{
    class_energies_adjoint, class_energies_adjoint_scratch, sc_effective_hamiltonian_adjoint,
    sc_effective_hamiltonian_adjoint_scratch,
};

use crate::common::fd;
use crate::common::qd_point::ledger;
use crate::nevpt2_adjoint_device::{same_split, split_inputs};
use fb_core_gpu::testing::{download, upload};

const AUX: usize = 10;
const CORE: usize = 5;
const ACT: usize = 4;
const VIRT: usize = 5;
const WIDTH: Batch = Batch::Width(2);

/// The corners store of `b` (`[p][q][Q]` over `m` orbitals) at `frozen`
/// frozen orbitals: B_cv's correlated core rows over the virtuals, then
/// B_vc's virtual rows over the correlated core, each `[x][y][Q]`.
fn corners(b: &[f64], m: usize, frozen: usize) -> Vec<f64> {
    let (core, virt) = (frozen..CORE, CORE + ACT..m);
    let mut out = Vec::new();
    for (xs, ys) in [(core.clone(), virt.clone()), (virt, core)] {
        for x in xs {
            for y in ys.clone() {
                let at = (x * m + y) * AUX;
                out.extend_from_slice(&b[at..at + AUX]);
            }
        }
    }
    out
}

/// Each of `got`'s outputs bit for bit `want`'s, the CI vector's adjoint
/// (y, ȳ) within [`same_split`]'s bar.
fn bitwise(case: &str, want: &[(&str, Vec<f64>)], got: &[(&str, Vec<f64>)]) {
    for ((what, want), (_, got)) in want.iter().zip(got) {
        if matches!(*what, "y" | "ȳ") {
            same_split(&format!("{case}: {what}"), want, got);
            continue;
        }
        assert_eq!(want.len(), got.len(), "{case}: {what}'s length");
        for (k, (x, y)) in want.iter().zip(got).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "{case}: {what} at {k}");
        }
    }
    println!("{case}: bit for bit but y and ȳ");
}

/// Slow, the nightly's (`docs/testing.md`, "Slow cases"): about 1.9 s alone
/// on the GH200, against the bar's 1.5 s; `nevpt2_adjoint_device.rs`'
/// `the_streamed_adjoint_onto_lambda_by_rows_is_the_all_host_ones_at_four_splits`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(
    clippy::too_many_lines,
    reason = "the inputs, then SC's and QD's runs at each set of pieces, in order"
)]
fn the_streamed_adjoints_over_bs_pieces_are_the_host_routes_bit_for_bit() {
    if fb_core::testing::fast_tests() {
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
    let (h, b, root) = split_inputs(m, AUX, CORE, ACT, dim);
    let other = {
        let v = fd::direction(40_723, dim);
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.iter().map(|x| x / norm).collect::<Vec<_>>()
    };
    let roots: Vec<f64> = root.iter().copied().chain(other).collect();
    let (h_dev, b_dev, roots_dev) = (
        upload(&budget, 0, stream, &h).unwrap(),
        upload(&budget, 0, stream, &b).unwrap(),
        upload(&budget, 0, stream, &roots).unwrap(),
    );
    let (n, weights) = (2, [0.6, 0.4]);
    let u = [0.8, 0.6];
    let w: Vec<f64> = (0..4).map(|k| u[k / 2] * u[k % 2]).collect();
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
            tile_bytes: ((m + 2 * (VIRT + CORE)) * AUX + VIRT) * size_of::<f64>(),
        };
        let counts = f.counts;
        let store = corners(&b, m, frozen);
        let store_dev = upload(&budget, 0, stream, &store).unwrap();
        let cv_row = counts.virt * AUX;
        let sets: [(&str, [Option<Part<'_, f64>>; 2]); 4] = [
            (
                "B whole and the corners",
                [
                    Some(part(&store_dev, 0, store.len())),
                    Some(part(&b_dev, 0, whole)),
                ],
            ),
            (
                "the corners",
                [Some(part(&store_dev, 0, store.len())), None],
            ),
            (
                "B_cv's first two rows",
                [Some(part(&store_dev, 0, 2 * cv_row)), None],
            ),
            ("nothing", [None, None]),
        ];
        let slot = streamed_scratch(&counts, f.tile_bytes);
        assert!(slot < counts.lens().cv, "B_cv streams in runs");
        let mut stage = budget.device::<f64>(0, 4 * slot);
        let mut stage_host = Some(budget.pinned::<f64>(0, slot));
        let mut bars_host = Some(budget.pinned::<f64>(0, slot));
        let mut b_end = Some(budget.pinned::<f64>(0, whole));
        b_end.as_mut().expect("made").copy_from_slice(&b);

        // SC at one root: the bare host end, then each set of pieces.
        let (sd, sp) = f.streamed_scratch(dim, Parity::None).unwrap();
        let (wd, wp) = class_energies_adjoint_scratch(&counts, WIDTH).unwrap();
        let mut scratch = budget.device::<f64>(0, sd.max(wd));
        let mut host = Some(budget.pinned::<f64>(0, sp.max(wp)));
        let (len, bars_len) = f.streamed_lens();
        let (mut arrays, mut bars) = (
            budget.device::<f64>(0, len),
            budget.device::<f64>(0, bars_len),
        );
        let (mut h_bar, mut y) = (budget.device::<f64>(0, m * m), budget.device::<f64>(0, dim));
        let mut sc = |pieces: Option<[Option<Part<'_, f64>>; 2]>| {
            let mut lambda = vec![f64::NAN; whole];
            let b: BPieces<'_, '_, _> = match pieces {
                Some(resident) => BPieces {
                    end: &mut b_end,
                    resident,
                },
                None => (&mut b_end).into(),
            };
            let energies = sc_adjoint_streamed(
                gpu,
                &f,
                (part(&h_dev, 0, m * m), b),
                (&alpha, &beta),
                (&part(&roots_dev, 0, dim), Parity::None),
                |built, source, energy_bars, target, host, scratch| {
                    class_energies_adjoint(
                        gpu,
                        &counts,
                        source,
                        &built.inputs(),
                        WIDTH,
                        energy_bars,
                        target,
                        host,
                        scratch,
                    )
                },
                (&mut arrays, &mut bars),
                (&mut h_bar, &mut lambda[..], &mut y),
                &mut host,
                (
                    &mut part_mut(&mut stage, 0, 4 * slot),
                    [&mut stage_host, &mut bars_host],
                ),
                &mut scratch,
            )
            .unwrap();
            vec![
                ("E", vec![energies.0.total]),
                ("ε", energies.1),
                ("Λ", lambda),
                (
                    "h̄",
                    download(&budget, 0, stream, &part(&h_bar, 0, m * m)).unwrap(),
                ),
                (
                    "y",
                    download(&budget, 0, stream, &part(&y, 0, dim)).unwrap(),
                ),
            ]
        };
        let want = sc(None);
        for (name, resident) in sets {
            let got = sc(Some(resident));
            bitwise(&format!("SC, {frozen} frozen, {name}"), &want, &got);
        }

        // QD at two roots and a state's W.
        let walk = sc_effective_hamiltonian_adjoint_scratch(&counts, WIDTH).unwrap();
        let (sd, sp) = qd_adjoint::streamed_scratch(&f, n, 1, (dim, Parity::None), walk).unwrap();
        let mut scratch = budget.device::<f64>(0, sd);
        let mut host = Some(budget.pinned::<f64>(0, sp));
        let (len, bars_len) = qd_adjoint::streamed_lens(&f, n);
        let (mut arrays, mut bars) = (
            budget.device::<f64>(0, len),
            budget.device::<f64>(0, bars_len),
        );
        let mut y = budget.device::<f64>(0, n * dim);
        let mut qd = |pieces: Option<[Option<Part<'_, f64>>; 2]>| {
            let mut lambda = vec![f64::NAN; whole];
            let b: BPieces<'_, '_, _> = match pieces {
                Some(resident) => BPieces {
                    end: &mut b_end,
                    resident,
                },
                None => (&mut b_end).into(),
            };
            let got = qd_adjoint_streamed(
                gpu,
                &f,
                &weights,
                (part(&h_dev, 0, m * m), b),
                (&alpha, &beta),
                (&part(&roots_dev, 0, n * dim), Parity::None),
                |qd, source, energy_bars, target, transition, host, scratch| {
                    sc_effective_hamiltonian_adjoint(
                        gpu,
                        &counts,
                        source,
                        &qd.pairs(),
                        &w,
                        WIDTH,
                        energy_bars,
                        target,
                        transition,
                        host,
                        scratch,
                    )
                },
                (&mut arrays, &mut bars),
                (&mut h_bar, &mut lambda[..], &mut y),
                &mut host,
                (
                    &mut part_mut(&mut stage, 0, 4 * slot),
                    [&mut stage_host, &mut bars_host],
                ),
                &mut scratch,
            )
            .unwrap();
            vec![
                ("H_MN", got.walked.iter().map(|c| c.total).collect()),
                ("ε_SA", got.epsilon),
                ("Λ", lambda),
                (
                    "h̄",
                    download(&budget, 0, stream, &part(&h_bar, 0, m * m)).unwrap(),
                ),
                (
                    "ȳ",
                    download(&budget, 0, stream, &part(&y, 0, n * dim)).unwrap(),
                ),
                ("γ̄_SA", got.gamma_bar),
                ("∂E/∂w", got.weight_bars),
            ]
        };
        let want = qd(None);
        for (name, resident) in sets {
            let got = qd(Some(resident));
            bitwise(&format!("QD, {frozen} frozen, {name}"), &want, &got);
        }
    }
}
