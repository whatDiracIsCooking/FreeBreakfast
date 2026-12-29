//! `fb_mrpt::nevpt2::cubic_response::qd_pairs_share` (tier 4;
//! `docs/nevpt2_cubic.md`, "The 2n+1 form", eq. bx, "A QD state", "The
//! bars"): b^A's pairs' share at the unequal-weight QD point, SC and PC.
//!
//! - **Linear in p** (the fast case): over seeded integrals, roots and
//!   directions of a small active space, the share at p₁ + p₂ is the
//!   shares' sum at p₁ and p₂, every row, within 1e-10 of the largest.
//! - **Check (a)** (the slow case): at `Point::unequal`, the share along
//!   every coordinate's MO tangents t_A at the point's p_sr = 2 (w_r −
//!   w_s) Θ_sr + ζ_sr (`qd::lx`'s fold) against `qd_unequal_b_shares`'
//!   part `pairs` within twice its error bar, every coordinate and every
//!   row, κ_oo's included in `b::inactive_pairs`' order (the skew H₂CO is
//!   C₁). With Θ's term dropped (p_sr = ζ_sr) it misses by more than ten
//!   bars on some component, so the check sees Θ.
//!
//! Slow: `qd_pairs_share_is_linear_in_p` is its fast representative.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own buffers and host arrays; it reads its results back"
)]

use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core_gpu::budget::{Kind, Layout};
use fb_core_gpu::device::{GpuResources, part_mut};
use fb_mcscf::zvector::rotating_pairs;
use fb_mrpt::integrals::Counts;
use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
use fb_mrpt::nevpt2::cubic_response::qd_pairs_share::{
    QdPairsShare, qd_pairs_share, qd_pairs_share_scratch,
};

use crate::common;
use crate::nevpt2_cubic_qd_unequal_b_shares_device::SET;
use common::nevpt2_cubic::qd::card::at_point;

use common::fd;
use common::nevpt2_cubic::b::inactive_pairs;
use common::nevpt2_cubic::qd::b_shares;
use common::nevpt2_cubic::qd::lx;
use common::nevpt2_cubic::qd::point::{Point, Qd};
use common::qd_point::ledger;

/// The fixture's part of the pairs' share, `b_shares::PARTS`' index.
const PAIRS: usize = 3;

/// p_sr a pair r < s (`qd::lx`'s fold): ζ_sr, and 2 (w_r − w_s) Θ_sr
/// where the pair rotates and `theta`.
pub(crate) fn coefficients(p: &Point, qd: &Qd, theta: bool) -> Vec<f64> {
    let (w, n) = (&p.weights, p.weights.len());
    let (mut rotates, mut thetas) = (rotating_pairs(w), qd.theta.iter());
    let mut out = Vec::new();
    let mut k = 0;
    for r in 0..n {
        for s in r + 1..n {
            let mut c = qd.zeta[k];
            if rotates.next() == Some(true) {
                let t = thetas.next().expect("a Θ a rotating pair");
                if theta {
                    c += 2.0 * (w[r] - w[s]) * t;
                }
            }
            out.push(c);
            k += 1;
        }
    }
    out
}

/// The pairs' share at `p` under `qd` at the coefficients `coefficient`,
/// every coordinate's column.
///
/// # Panics
/// If a library call fails.
pub(crate) fn pairs_share_at(p: &Point, qd: &Qd, coefficient: &[f64]) -> QdPairsShare {
    let (nr, n3) = (p.weights.len(), p.coordinates());
    let (mut h_dot, mut b_dot, mut c_dot) = (Vec::new(), Vec::new(), Vec::new());
    for x in 0..n3 {
        let mut e = vec![0.0; n3];
        e[x] = 1.0;
        let t = p.along(&e);
        h_dot.extend(t.h_dot);
        b_dot.extend(t.b_dot);
        c_dot.extend(t.c_dot);
    }
    at_point(p, qd, 1, |card| {
        let a = card.f.counts.act;
        let (need, host) = qd_pairs_share_scratch(card.spans, a, nr);
        let mut b_line = vec![0.0; p.b_mo.len()];
        let mut scratch = card.budget.device::<f64>(0, need);
        let mut host = Some(card.budget.pinned::<f64>(0, host));
        qd_pairs_share(
            card.gpu,
            &card.f,
            (&p.h_mo, &p.b_mo),
            ((&p.roots, p.roots.len() / nr), coefficient),
            (&h_dot, &b_dot, &c_dot),
            (&mut *card.sigma, card.sets),
            (&mut part_mut(&mut scratch, 0, need), &mut b_line),
            &mut host,
        )
    })
    .unwrap_or_else(|e| panic!("{:?}: the QD pairs' share: {e}", qd.contraction))
}

/// The share at p₁ + p₂ is the sum of the shares at p₁ and p₂ (the
/// module's "Linear in p").
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "one seeded state and its tenants, then the three shares the check adds"
)]
fn qd_pairs_share_is_linear_in_p() {
    let counts = Counts {
        aux: 3,
        core: 1,
        act: 2,
        virt: 2,
    };
    let f = Functional {
        counts,
        frozen: 0,
        electrons: 4,
        tile_bytes: TILE_BYTES,
    };
    let (m, a, n, k) = (f.n_mo(), counts.act, 3, 2);
    let (m2, q) = (m * m, counts.aux);
    let owner = ledger();
    let budget = owner.budget("qd_pairs_share");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let set = StringSet::new(a, 1).unwrap();
    let tables = ledger();
    let mut at = Layout::new();
    let spans = (
        at.span(DeviceStringSet::staging_len(&set)),
        at.span(DeviceStringSet::staging_len(&set)),
    );
    let sigma_spans = SigmaSpans::new(&mut at, &set, &set).unwrap();
    let sizing = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
    tables.budget("tables").scratch(0, Kind::Device, at.bytes());
    tables.finish(&["tables"], &[vec![]]).unwrap();
    let lease = tables.lease("tables");
    let mut sets = (
        DeviceStringSet::new(lease.device(0, spans.0), &set),
        DeviceStringSet::new(lease.device(0, spans.1), &set),
    );
    for s in [&mut sets.0, &mut sets.1] {
        let staging = budget.pinned::<u64>(0, DeviceStringSet::staging_len(&set));
        drop(s.upload(stream, &set, staging).unwrap().sync().unwrap());
    }
    let mut sigma = sigma_spans.carve(&lease, 0);
    let dim = sizing.dim(fb_ci::sigma::Layout::Full);

    // Seeded symmetric h and B, three orthonormal roots, k directions.
    let mut h = fd::direction(71_001, m2);
    let mut b = fd::direction(71_002, q * m2);
    for i in 0..m {
        for j in 0..i {
            h[j + m * i] = h[i + m * j];
            for l in 0..q {
                b[l + q * (j + m * i)] = b[l + q * (i + m * j)];
            }
        }
    }
    let mut roots = fd::direction(71_003, n * dim);
    for r in 0..n {
        for s in 0..r {
            let along: f64 = (0..dim)
                .map(|i| roots[r * dim + i] * roots[s * dim + i])
                .sum();
            for i in 0..dim {
                roots[r * dim + i] -= along * roots[s * dim + i];
            }
        }
        let norm: f64 = roots[r * dim..(r + 1) * dim]
            .iter()
            .map(|x| x * x)
            .sum::<f64>()
            .sqrt();
        roots[r * dim..(r + 1) * dim]
            .iter_mut()
            .for_each(|x| *x /= norm);
    }
    let h_dot = fd::direction(71_004, k * m2);
    let b_dot = fd::direction(71_005, k * q * m2);
    let c_dot = fd::direction(71_006, k * n * dim);
    let (need, host_len) = qd_pairs_share_scratch(&sizing, a, n);
    let mut scratch = budget.device::<f64>(0, need);
    let mut host = Some(budget.pinned::<f64>(0, host_len));
    let mut b_line = vec![0.0; b.len()];
    let mut share = |p: &[f64]| {
        qd_pairs_share(
            &gpu,
            &f,
            (&h, &b),
            ((&roots, dim), p),
            (&h_dot, &b_dot, &c_dot),
            (&mut sigma, (&sets.0, &sets.1)),
            (&mut part_mut(&mut scratch, 0, need), &mut b_line),
            &mut host,
        )
        .unwrap()
    };
    let (p1, p2) = (fd::direction(71_007, 3), fd::direction(71_008, 3));
    let sum: Vec<f64> = p1.iter().zip(&p2).map(|(x, y)| x + y).collect();
    let (one, two, both) = (share(&p1), share(&p2), share(&sum));
    let largest = both.rows.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
    assert!(largest > 0.0, "the share is not zero");
    for (i, ((x, y), z)) in one.rows.iter().zip(&two.rows).zip(&both.rows).enumerate() {
        assert!(
            (x + y - z).abs() <= 1e-10 * largest,
            "row {i}: {x:e} + {y:e} is not {z:e}"
        );
    }
    for (i, ((x, y), z)) in one.koo.iter().zip(&two.koo).zip(&both.koo).enumerate() {
        assert!((x + y - z).abs() <= 1e-10 * largest, "κ_oo entry {i}");
    }
}

/// Each component's miss of the fixture's part `pairs` over twice its
/// bar: `share`'s rows then its κ_oo rows in `lx::n_param`'s order.
fn ratios(p: &Point, share: &QdPairsShare, shares: &b_shares::Shares) -> Vec<f64> {
    let w = &p.water;
    let m = w.n_mo;
    let oo = inactive_pairs(m, (w.n_core, w.n_act));
    let n_param = lx::n_param(p);
    let per = n_param - oo.len();
    let [rows, n3] = shares.shape;
    assert_eq!(rows, n_param, "the shares' rows");
    assert_eq!(share.rows.len(), per * n3, "the (κ_nr, ξ, pairs) rows");
    let mut out = Vec::with_capacity(rows * n3);
    for x in 0..n3 {
        for i in 0..n_param {
            let got = match i < per {
                true => share.rows[x * per + i],
                false => {
                    let (pp, qq) = oo[i - per];
                    share.koo[x * m * m + pp + m * qq]
                }
            };
            let (want, bar) = (
                shares.value[PAIRS][i * n3 + x],
                shares.bar[PAIRS][i * n3 + x],
            );
            let allowance = 2.0 * bar;
            out.push((got - want).abs() / allowance);
        }
    }
    out
}

/// Check (a) and Θ's visibility (the module's doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn qd_pairs_share_is_the_harnesss_pairs_part_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = std::time::Instant::now();
    let p = Point::unequal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    for qd in &p.qd {
        let c = qd.contraction;
        let shares = b_shares::read(SET, c);
        let start = std::time::Instant::now();
        let share = pairs_share_at(&p, qd, &coefficients(&p, qd, true));
        println!("{c:?}: the share, {:.1} s", start.elapsed().as_secs_f64());
        let got = ratios(&p, &share, &shares);
        let worst = got.iter().copied().fold(0.0_f64, f64::max);
        let at = got.iter().position(|&r| r == worst).unwrap_or(0);
        println!(
            "{c:?}: {} components, the share misses part pairs by at most {worst:.2e} of twice \
             the bar (component {at})",
            got.len()
        );
        assert!(
            worst <= 1.0,
            "{c:?}: component {at} misses by {worst} of twice its bar"
        );
        let dropped = pairs_share_at(&p, qd, &coefficients(&p, qd, false));
        let worst_dropped = ratios(&p, &dropped, &shares)
            .into_iter()
            .fold(0.0_f64, f64::max);
        println!(
            "{c:?}: with Θ's term dropped, the worst miss is {worst_dropped:.2e} of twice the bar"
        );
        assert!(
            worst_dropped > 5.0,
            "{c:?}: with Θ's term dropped the share misses by only {worst_dropped} of twice the bar"
        );
    }
}
