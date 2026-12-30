//! The QD builders' transition pairs (tier 4): `fb_mrpt::nevpt2::qd_adjoint::builders`
//! and `builders_streamed` build each unordered pair's transition RDMs once
//! and write the pair (J, I), J > I, as (I, J)'s index reversal,
//! `⟨J|E_pq E_rs E_tu|I⟩ = ⟨I|E_ut E_sr E_qp|J⟩` for real vectors.
//!
//! - **(J, I)'s dm3 is `trans_rdm3(J, I)`'s, built directly**, within 1e-13
//!   of its largest element: the identity itself, the reversal's four
//!   permutes moving nothing and the direct build summing in the same
//!   order up to the roles of bra and ket.
//! - **(J, I)'s dm1, dm2 and dm3 are (I, J)'s reversed on the host**,
//!   within the same bar: dm1 and dm2 the traces of the reversed dm3.
//!
//! Three random unit CAS(4,4) roots over 14 orbitals (5 core, 4 active, 5
//! virtual) and 10 aux functions, h and B random and symmetric as
//! `nevpt2_builders_streamed_device.rs`'s, so every one of the three
//! unordered pairs is reversed once, by both builders.

#![expect(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use fb_ci::rdm::{Parity, trans_rdm3};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::primitives::permuted;
use fb_core_gpu::budget::{Kind, Layout};
use fb_core_gpu::device::{GpuResources, part, part_mut};
use fb_core_gpu::testing::{download, upload};
use fb_mrpt::class::Batch;
use fb_mrpt::integrals::Counts;
use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
use fb_mrpt::nevpt2::qd_adjoint::{self, QdBuilt};
use fb_mrpt::nevpt2::sc_adjoint::sc_effective_hamiltonian_adjoint_scratch;

use crate::common::fd;
use crate::common::qd_point::ledger;

const AUX: usize = 10;
const CORE: usize = 5;
const ACT: usize = 4;
const VIRT: usize = 5;
const ROOTS: usize = 3;
/// Each tensor against its reference, of the reference's largest element.
const SAME: f64 = 1e-13;

/// `m² x` random values, symmetric over the pair `(p, q)` of `[p][q][x]`.
fn symmetric(seed: u64, m: usize, x: usize, scale: f64) -> Vec<f64> {
    let v = fd::direction(seed, m * m * x);
    (0..m * m * x)
        .map(|k| {
            let (p, q, l) = (k / (m * x), (k / x) % m, k % x);
            scale * 0.5 * (v[k] + v[(q * m + p) * x + l])
        })
        .collect()
}

/// `got` against `want` within [`SAME`] of `want`'s largest element.
fn same(case: &str, want: &[f64], got: &[f64]) {
    assert_eq!(want.len(), got.len(), "{case}: length");
    let largest = want.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
    assert!(largest > 0.0, "{case}: written");
    let worst = want
        .iter()
        .zip(got)
        .fold(0.0_f64, |w, (a, b)| w.max((a - b).abs()));
    assert!(
        worst <= SAME * largest,
        "{case}: within {:.3e} of its largest {largest:.3e}, over {SAME:e}",
        worst / largest
    );
}

#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "one card, tables and roots, then each pair's two builds compared over them"
)]
fn each_reversed_pair_is_the_directly_built_one() {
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

    let mut h = symmetric(42_980, m, 1, 0.05);
    for p in 0..m {
        h[p * m + p] += match p {
            p if p < CORE => -2.0 - 0.3 * p as f64,
            p if p < CORE + ACT => 0.1 * (p - CORE) as f64,
            p => 2.0 + 0.3 * (p - CORE - ACT) as f64,
        };
    }
    let b = symmetric(42_981, m, AUX, 0.2);
    let roots: Vec<f64> = (0..ROOTS as u64)
        .flat_map(|r| {
            let v = fd::direction(42_982 + r, dim);
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            v.into_iter().map(move |x| x / norm)
        })
        .collect();
    let (h_dev, b_dev, roots_dev) = (
        upload(&budget, 0, stream, &h).unwrap(),
        upload(&budget, 0, stream, &b).unwrap(),
        upload(&budget, 0, stream, &roots).unwrap(),
    );
    let whole = AUX * m * m;
    let gpu = &*gpu;
    let f = Functional {
        counts: Counts {
            aux: AUX,
            core: CORE,
            act: ACT,
            virt: VIRT,
        },
        frozen: 0,
        electrons: ACT,
        tile_bytes: TILE_BYTES,
    };
    let weights = [0.5, 0.3, 0.2];
    let walk = sc_effective_hamiltonian_adjoint_scratch(&f.counts, Batch::Width(2)).unwrap();
    let (qd_d, qd_p) = qd_adjoint::adjoint_scratch(&f, dim, walk).unwrap();
    let (qs_d, qs_p) =
        qd_adjoint::streamed_scratch(&f, ROOTS, 1, (dim, Parity::None), walk).unwrap();
    let mut scratch = budget.device::<f64>(0, qd_d.max(qs_d).max(whole));
    let mut host = Some(budget.pinned::<f64>(0, qd_p.max(qs_p).max(whole)));
    let ((len, _), (slen, _)) = (
        qd_adjoint::arrays_len(&f, ROOTS),
        qd_adjoint::streamed_lens(&f, ROOTS),
    );
    let mut arrays = budget.device::<f64>(0, len.max(slen));
    let vectors = part(&roots_dev, 0, ROOTS * dim);
    let h_mo = part(&h_dev, 0, m * m);
    let (a2, a4, a6) = (ACT * ACT, ACT.pow(4), ACT.pow(6));

    // trans_rdm3(J, I) built directly, the reference for every builder.
    let direct: Vec<Vec<f64>> = (0..ROOTS)
        .flat_map(|i| (0..ROOTS).map(move |j| (i, j)))
        .map(|(bra, ket)| {
            let mut out = [a2, a4, a6].map(|l| budget.device::<f64>(0, l));
            let [dm1, dm2, dm3] = &mut out;
            let mut tile = budget.device::<f64>(0, dim * (a2 + a4));
            trans_rdm3(
                gpu,
                (&alpha, &beta),
                (
                    &part(&roots_dev, bra * dim, dim),
                    &part(&roots_dev, ket * dim, dim),
                ),
                (Parity::None, Parity::None),
                (dm1, dm2, dm3),
                &mut part_mut(&mut tile, 0, dim * (a2 + a4)),
            )
            .unwrap();
            download(&budget, 0, stream, &part(&out[2], 0, a6)).unwrap()
        })
        .collect();

    let check = |name: &str, qd: &QdBuilt<'_>| {
        let pairs = qd.pairs();
        for bra in 0..ROOTS {
            for ket in 0..bra {
                let case = format!("{name}: ({bra}, {ket})");
                let (ji, ij) = (&pairs[bra * ROOTS + ket], &pairs[ket * ROOTS + bra]);
                let get = |p| download(&budget, 0, stream, &p).unwrap();
                same(
                    &format!("{case}'s dm3 against trans_rdm3's"),
                    &direct[bra * ROOTS + ket],
                    &get(ji.dm3),
                );
                for (what, (dims, axes), mine, mirror) in [
                    ("dm1", (&[ACT; 2][..], &[1, 0][..]), ji.dm1, ij.dm1),
                    ("dm2", (&[ACT; 4][..], &[3, 2, 1, 0][..]), ji.dm2, ij.dm2),
                    (
                        "dm3",
                        (&[ACT; 6][..], &[5, 4, 3, 2, 1, 0][..]),
                        ji.dm3,
                        ij.dm3,
                    ),
                ] {
                    same(
                        &format!("{case}'s {what} against ({ket}, {bra})'s reversed"),
                        &permuted(&get(mirror), dims, axes),
                        &get(mine),
                    );
                }
            }
        }
    };
    let resident = qd_adjoint::builders(
        gpu,
        &f,
        &weights,
        (h_mo, part(&b_dev, 0, whole)),
        (&alpha, &beta),
        (&vectors, Parity::None),
        &mut arrays,
        &mut host,
        &mut scratch,
    )
    .unwrap();
    check("builders", &resident);
    drop(resident);
    let streamed = qd_adjoint::builders_streamed(
        gpu,
        &f,
        &weights,
        (h_mo, &b[..]),
        (&alpha, &beta),
        (&vectors, Parity::None),
        &mut arrays,
        &mut host,
        &mut scratch,
    )
    .unwrap();
    check("builders_streamed", &streamed);
}
