//! `fb_mrpt::nevpt2::hessian_product::uniform_pair_fold_tangent` against
//! a central difference of `qd_adjoint::uniform_pair_fold` (tier 4,
//! `docs/nevpt2_hessian.md`, "The QD Hessian"; `docs/nevpt2.md`, "The
//! uniform perturber space"), on the `qd_nevpt2_uniform/` goldens'
//! determinant spaces and active sizes: `h8_sto3g_sa3_polished`'s closed
//! shell, CAS(4,4) with N_α = N_β, its vectors even under the spin swap
//! and declared so, which walks the triangle; and
//! `h2o_skew_cation_sto3g_sa3`'s open shell, CAS(4,4) with N_α ≠ N_β,
//! every determinant. At a seeded random point, c_I and c_J, (tu|vw) with
//! its eight-fold symmetry and the bars Ē of both orders (dm3, f3ca and
//! f3ac each), moved along a seeded random direction of all four, (I, J)'s
//! transition dm3 the point's, `fb_ci::rdm::trans_rdm3`'s at the moved
//! vectors, and its tangent that map's at (ċ_I, c_J) plus (c_I, ċ_J),
//! exact for a bilinear map.
//!
//! **The degree.** Along the line the fold is a polynomial in the step:
//! dm3 is of degree 2, the f3 reversal's adjoint bilinear in (tu|vw) and
//! dm3 and linear in the bars (degree 3 onto (tu|vw)'s bar, 2 onto dm3's),
//! and `trans_rdm3_f3_adjoint` linear in the other vector, in the folded
//! bars and in (tu|vw) through the f3s (degree 3 onto each vector), its
//! (tu|vw) bar bilinear in the vectors and linear in the f3 bars (degree
//! 3). Degree 3, so the five-point stencil, exact through degree 4, is the
//! tangent but for the evaluations' rounding.
//!
//! **The bar**, `TANGENT` of each output's largest tangent entry: ε times
//! the terms' size over the step, `~ 1e-16 · |F| / STEP` with every input
//! of unit norm and |F| of the tangent's size, a few thousand terms a sum
//! at most; 1e-10 leaves the sums' growth room and still fails any missing
//! term, each of the tangent's own size.
//!
//! The checks are in one process on the same point: they hold on any card
//! and need no committed reference.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use fb_ci::rdm::{Parity, rdm3_scratch_len, trans_rdm3};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core_gpu::budget::{Budget, DeviceBuf, DeviceScratch, Kind, Layout, Ledger};
use fb_core_gpu::device::{GpuResources, Part, Stream, part, part_mut, split_at_mut};
use fb_core_gpu::testing::{download, upload};
use fb_mrpt::integrals::Counts;
use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
use fb_mrpt::nevpt2::hessian_product::uniform_pair_fold_tangent;
use fb_mrpt::nevpt2::qd_adjoint::{uniform_pair_fold, uniform_pair_fold_scratch};

use crate::common::fd;
use crate::common::qd_point::ledger;

/// The goldens' cases: the name, the active electrons of each spin, and
/// the vectors' declared swap parity.
const CASES: [(&str, (usize, usize), Parity); 2] = [
    ("h8_sto3g_sa3_polished", (2, 2), Parity::Even),
    ("h2o_skew_cation_sto3g_sa3", (3, 2), Parity::None),
];
/// The active orbitals, both cases'.
const ACT: usize = 4;
/// The seed of the point and the direction.
const SEED: u64 = 5295;
/// The stencil's step: exact for the cubic, its size sets only the
/// rounding.
const STEP: f64 = 0.25;
/// The tangent against the stencil, of each output's largest entry.
const TANGENT: f64 = 1e-10;

/// A finished ledger on GPU 0 whose one step holds `device`'s bytes.
fn tables(device: &Layout) -> Ledger {
    let tables = fb_core_gpu::testing::ledger(&[0]).unwrap();
    tables
        .budget("tables")
        .scratch(0, Kind::Device, device.bytes());
    tables.finish(&["tables"], &[vec![]]).unwrap();
    tables
}

/// The device copy of `set` in `table`, synced.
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

/// `n` seeded numbers of unit norm, even under the spin swap of an
/// `m × m` vector where `parity` is.
fn seeded(seed: u64, n: usize, m: usize, parity: Parity) -> Vec<f64> {
    let x = fd::direction(seed, n);
    if parity != Parity::Even {
        return x;
    }
    (0..n)
        .map(|k| 0.5 * (x[k] + x[(k % m) * m + k / m]))
        .collect()
}

/// `n_act⁴` seeded numbers with (tu|vw)'s eight-fold symmetry.
fn eri_seeded(seed: u64) -> Vec<f64> {
    let a = ACT;
    let x = fd::direction(seed, a.pow(4));
    let at = |t: usize, u: usize, v: usize, w: usize| x[((t * a + u) * a + v) * a + w];
    (0..a.pow(4))
        .map(|k| {
            let (t, u, v, w) = (k / a.pow(3), (k / (a * a)) % a, (k / a) % a, k % a);
            (at(t, u, v, w)
                + at(u, t, v, w)
                + at(t, u, w, v)
                + at(u, t, w, v)
                + at(v, w, t, u)
                + at(w, v, t, u)
                + at(v, w, u, t)
                + at(w, v, u, t))
                / 8.0
        })
        .collect()
}

/// `x + s d`.
fn moved(x: &[f64], d: &[f64], s: f64) -> Vec<f64> {
    x.iter().zip(d).map(|(x, d)| x + s * d).collect()
}

/// (I, J)'s transition dm3 at (`bra`, `ket`), through `scratch`'s
/// head.
fn transition_dm3(
    gpu: &GpuResources,
    budget: &Budget<'_>,
    (sets, parity): ((&DeviceStringSet, &DeviceStringSet), Parity),
    (bra, ket): (&Part<'_, f64>, &Part<'_, f64>),
    scratch: &mut DeviceBuf<f64>,
) -> Vec<f64> {
    let (a2, a4, a6) = (ACT * ACT, ACT.pow(4), ACT.pow(6));
    let mut dm3 = budget.device::<f64>(0, a6);
    let (mut head, mut work) = split_at_mut(scratch, a2 + a4);
    let (mut dm1, mut dm2) = split_at_mut(&mut head, a2);
    trans_rdm3(
        gpu,
        sets,
        (bra, ket),
        (parity, parity),
        (&mut dm1, &mut dm2, &mut dm3),
        &mut work,
    )
    .unwrap();
    download(budget, 0, gpu.stream(), &part(&dm3, 0, a6)).unwrap()
}

#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "one point and direction, the fold as a closure over them, then its stencil"
)]
fn the_uniform_pair_folds_tangent_is_the_five_point_stencil() {
    let books = ledger();
    let budget = books.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let (a2, a4, a6) = (ACT * ACT, ACT.pow(4), ACT.pow(6));
    for (case, &(name, (n_alpha, n_beta), parity)) in CASES.iter().enumerate() {
        let f = Functional {
            counts: Counts {
                aux: 1,
                core: 0,
                act: ACT,
                virt: 0,
            },
            frozen: 0,
            electrons: n_alpha + n_beta,
            tile_bytes: TILE_BYTES,
        };
        let (alpha, beta) = (
            StringSet::new(ACT, n_alpha).unwrap(),
            StringSet::new(ACT, n_beta).unwrap(),
        );
        let mut layout = Layout::new();
        let spans = (
            layout.span(DeviceStringSet::staging_len(&alpha)),
            layout.span(DeviceStringSet::staging_len(&beta)),
        );
        let table = tables(&layout);
        let lease = table.lease("tables");
        let da = strings(&budget, stream, lease.device(0, spans.0), &alpha);
        let db = strings(&budget, stream, lease.device(0, spans.1), &beta);
        let sets = (&da, &db);
        let (m, n_det) = (alpha.count(), alpha.count() * beta.count());
        let seed = SEED + 100 * case as u64;

        // The point and the direction: c_I, c_J, (tu|vw), then Ē's six,
        // (I, J)'s dm3, f3ca and f3ac and (J, I)'s.
        let mut point = vec![
            seeded(seed, n_det, m, parity),
            seeded(seed + 1, n_det, m, parity),
            eri_seeded(seed + 2),
        ];
        let mut along = vec![
            seeded(seed + 10, n_det, m, parity),
            seeded(seed + 11, n_det, m, parity),
            eri_seeded(seed + 12),
        ];
        for k in 0..6 {
            point.push(fd::direction(seed + 3 + k, a6));
            along.push(fd::direction(seed + 13 + k, a6));
        }
        let identity: Vec<f64> = (0..a2)
            .map(|k| if k / ACT == k % ACT { 1.0 } else { 0.0 })
            .collect();
        let delta = upload(&budget, 0, stream, &identity).unwrap();
        let delta = part(&delta, 0, a2);
        let fold_need = uniform_pair_fold_scratch(&f, n_det, parity).unwrap();
        let rdm_need = a2 + a4 + rdm3_scratch_len(ACT, n_det, n_det, parity);
        let mut scratch = budget.device::<f64>(0, (5 * a6 + fold_need).max(rdm_need));

        // The fold at the point moved by s along the direction: ȳ_I, ȳ_J
        // and (tu|vw)'s bar.
        let mut forward = |s: f64| -> [Vec<f64>; 3] {
            let x: Vec<_> = point
                .iter()
                .zip(&along)
                .map(|(p, d)| upload(&budget, 0, stream, &moved(p, d, s)).unwrap())
                .collect();
            let (bra, ket) = (part(&x[0], 0, n_det), part(&x[1], 0, n_det));
            let dm3 = transition_dm3(&gpu, &budget, (sets, parity), (&bra, &ket), &mut scratch);
            let dm3 = upload(&budget, 0, stream, &dm3).unwrap();
            let mut bars: Vec<_> = (3..9)
                .map(|k| upload(&budget, 0, stream, &moved(&point[k], &along[k], s)).unwrap())
                .collect();
            let mut out = [
                upload(&budget, 0, stream, &vec![0.0; n_det]).unwrap(),
                upload(&budget, 0, stream, &vec![0.0; n_det]).unwrap(),
                upload(&budget, 0, stream, &vec![0.0; a4]).unwrap(),
            ];
            {
                let [m3, mca, mac, o3, oca, oac] = &mut bars[..] else {
                    unreachable!()
                };
                let [y_bra, y_ket, eri_bar] = &mut out;
                uniform_pair_fold(
                    &gpu,
                    &f,
                    sets,
                    ((bra, ket), parity),
                    (part(&x[2], 0, a4), delta, part(&dm3, 0, a6)),
                    [
                        &mut part_mut(m3, 0, a6),
                        &mut part_mut(mca, 0, a6),
                        &mut part_mut(mac, 0, a6),
                    ],
                    (&mut part_mut(o3, 0, a6), part(oca, 0, a6), part(oac, 0, a6)),
                    (
                        &mut part_mut(y_bra, 0, n_det),
                        &mut part_mut(y_ket, 0, n_det),
                        &mut part_mut(eri_bar, 0, a4),
                    ),
                    &mut part_mut(&mut scratch, 0, fold_need),
                )
                .unwrap();
            }
            let lens = [n_det, n_det, a4];
            [0, 1, 2].map(|k| download(&budget, 0, stream, &part(&out[k], 0, lens[k])).unwrap())
        };
        let stencil: Vec<[Vec<f64>; 3]> = [STEP, -STEP, 2.0 * STEP, -2.0 * STEP]
            .into_iter()
            .map(&mut forward)
            .collect();

        let x: Vec<_> = point
            .iter()
            .map(|p| upload(&budget, 0, stream, p).unwrap())
            .collect();
        let d: Vec<_> = along
            .iter()
            .map(|p| upload(&budget, 0, stream, p).unwrap())
            .collect();
        let (bra, ket) = (part(&x[0], 0, n_det), part(&x[1], 0, n_det));
        let (bra_dot, ket_dot) = (part(&d[0], 0, n_det), part(&d[1], 0, n_det));
        let mut dm3_at = |bra: &Part<'_, f64>, ket: &Part<'_, f64>| {
            transition_dm3(&gpu, &budget, (sets, parity), (bra, ket), &mut scratch)
        };
        let dm3 = upload(&budget, 0, stream, &dm3_at(&bra, &ket)).unwrap();
        let dm3_dot: Vec<f64> = dm3_at(&bra_dot, &ket)
            .iter()
            .zip(dm3_at(&bra, &ket_dot))
            .map(|(p, q)| p + q)
            .collect();
        let dm3_dot = upload(&budget, 0, stream, &dm3_dot).unwrap();
        let bars: [Part<'_, f64>; 6] = [3, 4, 5, 6, 7, 8].map(|k| part(&x[k], 0, a6));
        let mut bars_dot: Vec<_> = (3..9)
            .map(|k| upload(&budget, 0, stream, &along[k]).unwrap())
            .collect();
        let mut out = [
            upload(&budget, 0, stream, &vec![0.0; n_det]).unwrap(),
            upload(&budget, 0, stream, &vec![0.0; n_det]).unwrap(),
            upload(&budget, 0, stream, &vec![0.0; a4]).unwrap(),
        ];
        {
            let [m3, mca, mac, o3, oca, oac] = &mut bars_dot[..] else {
                unreachable!()
            };
            let [y_bra, y_ket, eri_bar] = &mut out;
            uniform_pair_fold_tangent(
                &gpu,
                &f,
                sets,
                ((bra, ket), (bra_dot, ket_dot), parity),
                (part(&x[2], 0, a4), delta, part(&dm3, 0, a6)),
                (part(&d[2], 0, a4), part(&dm3_dot, 0, a6)),
                bars,
                (
                    [
                        &mut part_mut(m3, 0, a6),
                        &mut part_mut(mca, 0, a6),
                        &mut part_mut(mac, 0, a6),
                    ],
                    (&mut part_mut(o3, 0, a6), part(oca, 0, a6), part(oac, 0, a6)),
                ),
                (
                    &mut part_mut(y_bra, 0, n_det),
                    &mut part_mut(y_ket, 0, n_det),
                    &mut part_mut(eri_bar, 0, a4),
                ),
                &mut part_mut(&mut scratch, 0, 5 * a6 + fold_need),
            )
            .unwrap();
        }
        let lens = [n_det, n_det, a4];
        for (k, what) in ["ȳ_I", "ȳ_J", "(tu|vw)'s bar"].into_iter().enumerate() {
            let tangent = download(&budget, 0, stream, &part(&out[k], 0, lens[k])).unwrap();
            let largest = tangent.iter().fold(0.0_f64, |l, t| l.max(t.abs()));
            assert!(largest > 0.0, "{name}: {what} moved");
            let worst = (0..lens[k]).fold(0.0_f64, |worst, i| {
                let [p, m, p2, m2] = [0, 1, 2, 3].map(|s| stencil[s][k][i]);
                // Paired as 8 (p − m) − (p₂ − m₂), not FIRST_5's term order: kept.
                let fd = (8.0 * (p - m) - (p2 - m2)) / (12.0 * STEP);
                worst.max((fd - tangent[i]).abs())
            });
            println!(
                "{name}: {what}'s tangent within {:.3e} of its largest {largest:.3e}",
                worst / largest
            );
            assert!(
                worst <= TANGENT * largest,
                "{name}: {what}'s tangent within {:.3e} of its largest {largest:.3e} of the \
                 stencil, over {TANGENT:e}",
                worst / largest
            );
        }
    }
}
