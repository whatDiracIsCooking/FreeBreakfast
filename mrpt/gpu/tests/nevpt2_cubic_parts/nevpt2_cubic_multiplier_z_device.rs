//! `fb_mrpt::nevpt2::cubic::multiplier_z` over
//! `sa_terms::Tenants::z_terms` (tier 4; `docs/nevpt2_cubic.md`, "The
//! 2n+1 form", "The κ_oo rows at third order"; `docs/nevpt2_hessian.md`,
//! "The Z terms"), SC and PC, at the harness's one-root point, in one plan
//! there laid out as `nevpt2_cubic_multiplier_gcas_device`'s.
//!
//! - **Check (a)**: at the committed first-order multipliers (Z, z)^C
//!   (`responses_zx_<scheme>.npy`), every C one run, the tensor contracted
//!   along the straight set's triples, plus eq. koo3's κ_oo product of each
//!   split, −½ ⟨Ĝ_λ^w, [κ_nr^u, κ_oo^v] + [κ_nr^v, κ_oo^u]⟩ at λ^w = Σ_C
//!   w_C λ^C (the harness's path carries κ_oo, D^nr does not; Ĝ_λ as
//!   `nevpt2_cubic_multiplier_gcas_device` builds it), against the
//!   multiplier set's g_cas share (`multiplier_<scheme>.npy`'s `cas`),
//!   within twice its recorded bar (`cas_error`, the multipliers' bars
//!   through it) plus ‖A⁻¹‖ τ of the largest of the share, the tensor's and
//!   the product's. Both sides take the same committed multipliers, so the
//!   miss is printed against the sum's own difference bar too.
//! - **Check (b)**: at seeded multipliers over a run of two coordinates,
//!   the tensor against the Hessian's Z terms one multiplier at a time
//!   (`lxy`, `lxl` against the columns in both orders and `apply`, as
//!   `nevpt2_cubic_multiplier_gcas_device` takes them), summed over the
//!   splits here: the same arithmetic, within [`SAME`] of the largest.
//!
//! Slow: `nevpt2_cubic_multiplier_device`'s fast case is the harness's.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::ops::Range;

use fb_mcscf::orbital_pairs::Pairs;

use crate::common;

use common::nevpt2_cubic;
use common::nevpt2_cubic::assembly::z_probe::{RUN, probe_at};
use common::nevpt2_cubic::multiplier::{bilinear, commutator, inner};
use common::nevpt2_cubic::point::Point;
use common::nevpt2_cubic::read;
use common::nevpt2_cubic::straight::{TRIPLES, directions};
use common::nevpt2_water::Contraction;

/// The response's residual τ, every column's.
const TAU: f64 = 1e-10;
/// Check (b)'s bar, of the largest element: the same terms summed in
/// another order.
const SAME: f64 = 1e-10;
/// The multiplier set's row: its g_cas share, that share's bar, and the
/// row's length; the sum's own difference bar, without the multipliers'.
const CAS: (usize, usize, usize) = (3, 4, 11);
const DIFFERENCE: usize = 2;

/// Σ_(AB|C) of the one-coordinate blocks `blocks` over `run`, `n³`.
fn splits(blocks: &[Vec<f64>], run: Range<usize>, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n * n];
    for (block, c) in blocks.iter().zip(run) {
        for a in 0..n {
            for b in 0..n {
                let v = block[a * n + b];
                out[(a * n + b) * n + c] += v;
                out[(c * n + a) * n + b] += v;
                out[(a * n + c) * n + b] += v;
            }
        }
    }
    out
}

/// Checks (a) and (b) (the module's doc), SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "both checks over the one run, which is the case's whole cost"
)]
fn the_multiplier_z_terms_are_the_fixtures_share_and_the_hessians_z_terms_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let record = &nevpt2_cubic::Manifest::read("responses").doc["record"];
    for (contraction, tag) in [(Contraction::Sc, "sc"), (Contraction::Pc, "pc")] {
        let start = std::time::Instant::now();
        let p = Point::build(contraction);
        let (_, zx) = read(&format!("responses_zx_{tag}.npy"));
        let got = probe_at(p, &zx);
        let n = p.coordinates();
        let w = &p.water;
        let (m, nc, a) = (w.n_mo, w.n_core, w.n_act);
        let pairs = Pairs::new(m, nc, a).expect("the pairs");
        let overlap: f64 = got.root.iter().zip(&p.root).map(|(u, v)| u * v).sum();
        println!(
            "{contraction:?}: the point and the probe, {:.1} s; the roots' overlap {overlap}",
            start.elapsed().as_secs_f64()
        );
        assert!(
            (overlap - 1.0).abs() < 1e-8,
            "{contraction:?}: the plan's root is not the point's, overlap {overlap}"
        );

        // Check (b).
        let blocks: Vec<Vec<f64>> = (got.one.iter())
            .map(|[l, x, t]| (0..n * n).map(|i| l[i] + x[i] + t[i]).collect())
            .collect();
        let want = splits(&blocks, RUN, n);
        let largest = want.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        let miss = (got.b.iter().zip(&want)).fold(0.0_f64, |l, (u, v)| l.max((u - v).abs()));
        println!(
            "{contraction:?} (b): |multiplier_z − the Z terms one at a time| {miss:.3e} of the \
             largest {largest:.3e}"
        );
        assert!(
            largest > 0.0 && miss <= SAME * largest,
            "{contraction:?} (b): off by {miss:e}, past {SAME:e} of {largest:e}"
        );

        // Check (a).
        let inverse_norm = record[tag]["inverse_norm"].as_f64().expect("‖A⁻¹‖");
        let (shape, rows) = read(&format!("multiplier_{tag}.npy"));
        assert_eq!(shape, [TRIPLES.len(), CAS.2], "{tag}'s multiplier rows");
        let split = |kappa: &[f64]| -> (Vec<f64>, Vec<f64>) {
            let (mut nr, mut oo) = (kappa.to_vec(), kappa.to_vec());
            for qq in 0..m {
                for pp in 0..m {
                    let at = pp + m * qq;
                    match pp != qq && pairs.position(pp.max(qq), pp.min(qq)).is_some() {
                        true => oo[at] = 0.0,
                        false => nr[at] = 0.0,
                    }
                }
            }
            (nr, oo)
        };
        let dirs = directions(p);
        let kappas: Vec<(Vec<f64>, Vec<f64>)> =
            dirs.iter().map(|d| split(&p.along(d).kappa)).collect();
        let hat = |d: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0; m * m];
            for (h, wc) in got.hats.iter().zip(d) {
                out.iter_mut().zip(h).for_each(|(o, v)| *o += wc * v);
            }
            out
        };
        for (row, [i, j, k]) in TRIPLES.iter().enumerate() {
            let (cas, bar) = (rows[row * CAS.2 + CAS.0], rows[row * CAS.2 + CAS.1]);
            let own = rows[row * CAS.2 + DIFFERENCE];
            let (da, db, dc) = (&dirs[*i], &dirs[*j], &dirs[*k]);
            let mut tensor = 0.0;
            for (c, wc) in dc.iter().enumerate() {
                let slice: Vec<f64> = (0..n * n).map(|ab| got.a[ab * n + c]).collect();
                tensor += wc * bilinear(&slice, (da, db));
            }
            let mut koo = 0.0;
            for (u, v, single) in [(*i, *j, *k), (*j, *k, *i), (*i, *k, *j)] {
                let ((pu, qu), (pv, qv)) = (&kappas[u], &kappas[v]);
                let mut pq = commutator(pu, qv, m);
                pq.iter_mut()
                    .zip(commutator(pv, qu, m))
                    .for_each(|(x, y)| *x += y);
                koo += -0.5 * inner(&hat(&dirs[single]), &pq, m);
            }
            let largest = [cas, tensor, koo]
                .iter()
                .fold(0.0_f64, |l, v| l.max(v.abs()));
            let allowance = 2.0 * bar + inverse_norm * TAU * largest;
            let miss = (tensor + koo - cas).abs();
            println!(
                "{contraction:?} (a) ({i}, {j}, {k}): share {cas:.10e} ± {bar:.2e}; tensor \
                 {tensor:.6e}, the κ_oo product {koo:.6e}; miss {miss:.3e}, {:.3} of the \
                 allowance {allowance:.3e}; without the product {:.3e} allowances; the miss \
                 {:.3e} of the sum's own difference bar {own:.2e}",
                miss / allowance,
                (tensor - cas).abs() / allowance,
                miss / own
            );
            assert!(
                miss <= allowance,
                "{contraction:?} (a) ({i}, {j}, {k}): the tensor plus the κ_oo product \
                 {:e} against the share {cas:e}, past {allowance:e}",
                tensor + koo
            );
        }
        println!(
            "{contraction:?}: done in {:.1} s",
            start.elapsed().as_secs_f64()
        );
    }
}
