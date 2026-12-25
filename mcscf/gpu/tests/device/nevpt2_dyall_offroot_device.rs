//! `fb_mcscf::nevpt2::intermediates::make_transition`'s Dyall blocks
//! K^(I,J) = ⟨I|μ† [H_act, ν]|J⟩ on GPU 0 (tier 4), against
//! `dyall_offroot/`'s plain inner products in the active space
//! (`mcscf/gpu/tests/data/README.md`, its `dyall_offroot/` row):
//!
//! - **Every class's K over every ordered pair**, Sr's A16, Si's A22,
//!   Sijr's A3, Srsi's K27, Srs's A7, Sij's A9 and Sir's blocks of A12 and
//!   A13, both orders of each pair and each root with itself, on the
//!   seeded random CAS(4,4) and `qd_nevpt2/`'s H₈ SA-3, from the pair's
//!   transition RDMs at an overlap of 0 between two roots and 1 on one,
//!   within 1e-12 of the reference's elements. The largest is 17: the
//!   reference's own sum and the device's of a few hundred products of
//!   that size each round to a few 1e-14 (the prototype's own misses are
//!   under 4e-14); 1e-12 leaves a decade and a half over that and is far
//!   under any wrong term's size, the C++'s A3 row off by 2 to 9 off a
//!   root. On a root the reference is PySCF's `make_*` to 3e-14
//!   (`dyall_offroot.json`), so at I = J the transition form is `make`'s
//!   block to the same bar: the two differ in A3's first row alone, the
//!   C++'s `"ia,ip->pa"` against `"ia,pi->pa"`, equal on a root's
//!   symmetric dm1.
//! - **A25 refused**: Si's one-body block has no transition form,
//!   `InvalidConfig`.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use std::path::{Path, PathBuf};

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::{Budget, DeviceBuf};
use fb_core_gpu::device::{GpuResources, Part, Stream, part, part_mut};
use fb_mcscf::nevpt2::intermediates::{Intermediate as I, make, make_transition};
use fb_mcscf::nevpt2::sc::EnergyInputs;

use crate::common::qd_point::{ledger, must};
use fb_core_gpu::testing::{download, upload};

/// The bar on every element, the module's analysis.
const BAR: f64 = 1e-12;
/// The active orbitals of both cases.
const N: usize = 4;

/// The cases: the directory of K, and of the inputs and their pairs.
const CASES: [(&str, &str); 2] = [
    (
        "dyall_offroot/random_4o4e_seed7",
        "dyall_offroot/random_4o4e_seed7",
    ),
    (
        "dyall_offroot/h8_sto3g_sa3_polished",
        "qd_nevpt2/h8_sto3g_sa3_polished",
    ),
];

/// Every intermediate the seven blocks read, each after those it reads.
const BUILT: [I; 14] = [
    I::Hdm1,
    I::A3,
    I::K27,
    I::Rm2,
    I::Rm3,
    I::A7,
    I::Dm2b,
    I::Hdm2,
    I::Hdm3,
    I::A9,
    I::A12,
    I::A13,
    I::A16,
    I::A22,
];

/// The first `N^rank` elements of `b`.
fn whole(b: &DeviceBuf<f64>, rank: u32) -> Part<'_, f64> {
    part(b, 0, N.pow(rank))
}

/// Every intermediate of [`BUILT`] of the pair `energy`, by
/// `make_transition` at `Some` overlap or by `make`.
fn build(
    gpu: &GpuResources,
    budget: &Budget<'_>,
    energy: &EnergyInputs<'_>,
    overlap: Option<f64>,
    scratch: &mut DeviceBuf<f64>,
    pair: &str,
) -> Vec<(I, DeviceBuf<f64>)> {
    let mut made: Vec<(I, DeviceBuf<f64>)> = Vec::new();
    for which in BUILT {
        let len = which.len(N);
        let mut out = budget.device::<f64>(0, len);
        let earlier: Vec<(I, Part<'_, f64>)> = (made.iter())
            .map(|(b, buf)| (*b, part(buf, 0, b.len(N))))
            .collect();
        let mut into = part_mut(&mut out, 0, len);
        match overlap {
            Some(s) => make_transition(gpu, which, N, (energy, s), &earlier, &mut into, scratch),
            None => make(gpu, which, N, energy, &earlier, &mut into, scratch),
        }
        .unwrap_or_else(|e| panic!("{pair} {which:?}: {e}"));
        made.push((which, out));
    }
    made
}

/// `which`'s elements among `made`, read back.
fn fetch(budget: &Budget<'_>, stream: &Stream, made: &[(I, DeviceBuf<f64>)], which: I) -> Vec<f64> {
    let (_, buf) = made.iter().find(|(b, _)| *b == which).unwrap();
    download(budget, 0, stream, &part(buf, 0, which.len(N))).unwrap()
}

fn data(dir: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(dir)
}

/// The class's K, row-major in the reference's layout, from the built
/// intermediates: one of them, or Sir's `(2 a12, −a12; −a12, a13)`.
fn class_k(class: &str, got: &dyn Fn(I) -> Vec<f64>) -> Vec<f64> {
    match class {
        "Sr" => got(I::A16),
        "Si" => got(I::A22),
        "Sijr" => got(I::A3),
        "Srsi" => got(I::K27),
        "Srs" => got(I::A7),
        "Sij" => got(I::A9),
        "Sir" => {
            let (a12, a13) = (got(I::A12), got(I::A13));
            let n2 = N * N;
            let mut k = vec![0.0; 4 * n2 * n2];
            for row in 0..n2 {
                for col in 0..n2 {
                    let at = |x: usize, y: usize| (x * n2 + row) * 2 * n2 + y * n2 + col;
                    let (v12, v13) = (a12[row * n2 + col], a13[row * n2 + col]);
                    k[at(0, 0)] = 2.0 * v12;
                    k[at(0, 1)] = -v12;
                    k[at(1, 0)] = -v12;
                    k[at(1, 1)] = v13;
                }
            }
            k
        }
        _ => unreachable!("{class}"),
    }
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_class_is_the_inner_products_over_every_ordered_pair() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let need = BUILT.iter().map(|b| b.scratch(N).unwrap()).max().unwrap();
    let mut scratch = budget.device::<f64>(0, need);
    let delta: Vec<f64> = (0..N * N)
        .map(|k| f64::from(u8::from(k / N == k % N)))
        .collect();
    let delta = upload(&budget, 0, stream, &delta).unwrap();
    let empty = upload(&budget, 0, stream, &[]).unwrap();
    let classes = ["Sr", "Si", "Sijr", "Srsi", "Srs", "Sij", "Sir"];
    let mut worst = 0.0f64;
    let mut largest = 0.0f64;
    for (k_dir, in_dir) in CASES {
        let inputs = data(in_dir);
        let load = |dir: &Path, name: &str| upload(&budget, 0, stream, &must(dir, name).1).unwrap();
        let (h1e, h2e) = (load(&inputs, "h1e"), load(&inputs, "h2e"));
        let roots = must(&inputs, "ci").0[0];
        for (i, j) in (0..roots).flat_map(|i| (0..roots).map(move |j| (i, j))) {
            let pair = format!("pair_{i}_{j}");
            let rdms = inputs.join(&pair);
            let [dm1, dm2, dm3, f3ca, f3ac] =
                ["dm1", "dm2", "dm3", "f3ca", "f3ac"].map(|name| load(&rdms, name));
            let none = part(&empty, 0, 0);
            let energy = EnergyInputs {
                h1e: whole(&h1e, 2),
                h2e: whole(&h2e, 4),
                h1e_v_sr: none,
                h1e_v_si: none,
                h1e_v_sir: none,
                dm1: whole(&dm1, 2),
                dm2: whole(&dm2, 4),
                dm3: whole(&dm3, 6),
                f3ca: whole(&f3ca, 6),
                f3ac: whole(&f3ac, 6),
                delta: whole(&delta, 2),
                e_core: &[],
                e_virt: &[],
            };
            let overlap = f64::from(u8::from(i == j));
            let made = build(&gpu, &budget, &energy, Some(overlap), &mut scratch, &pair);
            let got = |which: I| fetch(&budget, stream, &made, which);
            // At I = J, `make`'s own blocks to the same bar.
            let own = (i == j).then(|| build(&gpu, &budget, &energy, None, &mut scratch, &pair));
            let own_got = |which: I| fetch(&budget, stream, own.as_ref().unwrap(), which);
            let k_pair = data(k_dir).join(&pair);
            for class in classes {
                let want = must(&k_pair, &format!("k_{class}")).1;
                let have = class_k(class, &got);
                assert_eq!(have.len(), want.len(), "{k_dir} {pair} {class}");
                let miss = (have.iter().zip(&want))
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                eprintln!("{k_dir} {pair} {class}: {miss:.1e}");
                assert!(miss < BAR, "{k_dir} {pair} {class}: off by {miss:.3e}");
                worst = worst.max(miss);
                if own.is_some() {
                    let root = class_k(class, &own_got);
                    let off = (have.iter().zip(&root))
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f64::max);
                    assert!(off < BAR, "{k_dir} {pair} {class}: off make's by {off:.3e}");
                }
                if i != j {
                    largest = want.iter().fold(largest, |m, x| m.max(x.abs()));
                }
            }
        }
    }
    eprintln!("every K within {worst:.1e}; the largest off-root |K| {largest:.2}");
    assert!(
        largest > 1.0,
        "the off-root blocks are not zero against zero"
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a25_has_no_transition_form() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let zeros = upload(&budget, 0, stream, &vec![0.0; N.pow(6)]).unwrap();
    let p = |rank: u32| part(&zeros, 0, N.pow(rank));
    let energy = EnergyInputs {
        h1e: p(2),
        h2e: p(4),
        h1e_v_sr: p(0),
        h1e_v_si: p(0),
        h1e_v_sir: p(0),
        dm1: p(2),
        dm2: p(4),
        dm3: p(6),
        f3ca: p(6),
        f3ac: p(6),
        delta: p(2),
        e_core: &[],
        e_virt: &[],
    };
    let mut out = budget.device::<f64>(0, I::A25.len(N));
    let mut scratch = budget.device::<f64>(0, I::A25.scratch(N).unwrap().max(1));
    let err =
        make_transition(&gpu, I::A25, N, (&energy, 0.0), &[], &mut out, &mut scratch).unwrap_err();
    assert_eq!(err.kind, ErrorKind::InvalidConfig, "{err}");
}
