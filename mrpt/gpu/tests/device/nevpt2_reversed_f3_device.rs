//! `fb_mrpt::nevpt2::qd_adjoint::reversed_f3_tangent` and
//! `reversed_f3_adjoint` (tier 4, `docs/nevpt2.md`, "The uniform perturber
//! space"): (J, I)'s f3ca and f3ac from (I, J)'s by
//! `intermediates::reversed_f3`, moved and carried back, at a seeded random
//! point over `ACT` active orbitals, every input (`eri`, dm3, f3ca, f3ac)
//! moved along a seeded random direction and the two outputs' bars seeded
//! random. The map is general in its inputs, so no symmetry is imposed.
//!
//! - **The tangent against the forward's central difference**
//!   (`the_tangent_is_the_central_difference_and_the_adjoint_its_transpose`):
//!   the map is linear in the f3s and bilinear in `eri` and dm3, so
//!   `(F(x + h v) − F(x − h v)) / 2h` is its tangent along `v` exactly at
//!   any `h`, the step's size moving only the rounding. Bar: `TANGENT` of
//!   each output's largest element.
//! - **The adjoint, the tangent's transpose**: ⟨adjoint(w), v⟩ =
//!   ⟨w, tangent(v)⟩, over the four inputs' bars and the two outputs'.
//!   Bar: `TRANSPOSE`, relative.
//!
//! Every run is in one process on the same point: the checks hold on any
//! card and need no committed reference.

#![expect(
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use fb_core_gpu::device::{GpuResources, part};
use fb_core_gpu::testing::{download, upload};
use fb_mrpt::intermediates::{reversed_f3, reversed_f3_scratch};
use fb_mrpt::nevpt2::qd_adjoint::{
    reversed_f3_adjoint, reversed_f3_adjoint_scratch, reversed_f3_tangent,
};

use crate::common::fd;
use crate::common::qd_point::ledger;

/// The active orbitals: every index pattern of the tables' rows, two equal
/// and three distinct, is taken.
const ACT: usize = 3;
/// The seed of the point, the direction and the bars.
const SEED: u64 = 4868;
/// The central difference's step: exact for the quadratic map, so its size
/// sets only the rounding.
const STEP: f64 = 0.5;
/// The tangent against the difference, of each output's largest element:
/// rounding over sums of a few hundred terms.
const TANGENT: f64 = 1e-12;
/// ⟨adjoint(w), v⟩ against ⟨w, tangent(v)⟩, relative: rounding over
/// sums of a few thousand terms.
const TRANSPOSE: f64 = 1e-12;

/// `⟨a, b⟩`.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "one card and its fields, then both checks over the same forward"
)]
fn the_tangent_is_the_central_difference_and_the_adjoint_its_transpose() {
    let books = ledger();
    let budget = books.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    let (n4, n6) = (ACT.pow(4), ACT.pow(6));
    // eri, dm3, f3ca and f3ac, in the tangent's order.
    let lens = [n4, n6, n6, n6];
    let at: Vec<Vec<f64>> = (0..4)
        .map(|k| fd::direction(SEED + k, lens[k as usize]))
        .collect();
    let v: Vec<Vec<f64>> = (0..4)
        .map(|k| fd::direction(SEED + 10 + k, lens[k as usize]))
        .collect();
    let w: Vec<Vec<f64>> = (0..2).map(|k| fd::direction(SEED + 20 + k, n6)).collect();
    let identity: Vec<f64> = (0..ACT * ACT)
        .map(|k| if k / ACT == k % ACT { 1.0 } else { 0.0 })
        .collect();
    let delta = upload(&budget, 0, stream, &identity).unwrap();
    let delta = part(&delta, 0, ACT * ACT);
    let need = reversed_f3_scratch(ACT)
        .unwrap()
        .max(reversed_f3_adjoint_scratch(ACT).unwrap());
    let mut scratch = budget.device::<f64>(0, need.max(1));

    // The forward at x + s v.
    let mut forward = |s: f64| {
        let x: Vec<_> = at
            .iter()
            .zip(&v)
            .map(|(a, d)| {
                let moved: Vec<f64> = a.iter().zip(d).map(|(a, d)| a + s * d).collect();
                upload(&budget, 0, stream, &moved).unwrap()
            })
            .collect();
        let mut out = [
            upload(&budget, 0, stream, &vec![0.0; n6]).unwrap(),
            upload(&budget, 0, stream, &vec![0.0; n6]).unwrap(),
        ];
        let [ca, ac] = &mut out;
        reversed_f3(
            &gpu,
            ACT,
            (part(&x[0], 0, n4), delta),
            (part(&x[1], 0, n6), part(&x[2], 0, n6), part(&x[3], 0, n6)),
            (ca, ac),
            &mut scratch,
        )
        .unwrap();
        out.map(|o| download(&budget, 0, stream, &part(&o, 0, n6)).unwrap())
    };
    let (plus, minus) = (forward(STEP), forward(-STEP));

    let x: Vec<_> = at
        .iter()
        .map(|a| upload(&budget, 0, stream, a).unwrap())
        .collect();
    let d: Vec<_> = v
        .iter()
        .map(|a| upload(&budget, 0, stream, a).unwrap())
        .collect();
    let (eri, dm3) = (part(&x[0], 0, n4), part(&x[1], 0, n6));
    let mut moved = [
        upload(&budget, 0, stream, &vec![0.0; n6]).unwrap(),
        upload(&budget, 0, stream, &vec![0.0; n6]).unwrap(),
    ];
    {
        let [ca, ac] = &mut moved;
        reversed_f3_tangent(
            &gpu,
            ACT,
            (eri, delta),
            dm3,
            (
                part(&d[0], 0, n4),
                part(&d[1], 0, n6),
                part(&d[2], 0, n6),
                part(&d[3], 0, n6),
            ),
            (ca, ac),
            &mut scratch,
        )
        .unwrap();
    }
    let tangent = moved.map(|o| download(&budget, 0, stream, &part(&o, 0, n6)).unwrap());
    for (k, what) in ["f3ca", "f3ac"].into_iter().enumerate() {
        let largest = tangent[k].iter().fold(0.0_f64, |l, t| l.max(t.abs()));
        assert!(largest > 0.0, "(J, I)'s {what}: moved");
        let worst = (0..n6).fold(0.0_f64, |worst, i| {
            let fd = (plus[k][i] - minus[k][i]) / (2.0 * STEP);
            worst.max((fd - tangent[k][i]).abs())
        });
        assert!(
            worst <= TANGENT * largest,
            "(J, I)'s {what}: the tangent within {:.3e} of its largest {largest:.3e} of the difference, over {TANGENT:e}",
            worst / largest
        );
    }

    let bars: Vec<_> = w
        .iter()
        .map(|b| upload(&budget, 0, stream, b).unwrap())
        .collect();
    let mut onto: Vec<_> = lens
        .iter()
        .map(|&l| upload(&budget, 0, stream, &vec![0.0; l]).unwrap())
        .collect();
    {
        let [eri_bar, dm3_bar, ca_bar, ac_bar] = &mut onto[..] else {
            unreachable!()
        };
        reversed_f3_adjoint(
            &gpu,
            ACT,
            (eri, delta),
            dm3,
            (part(&bars[0], 0, n6), part(&bars[1], 0, n6)),
            (eri_bar, dm3_bar, ca_bar, ac_bar),
            &mut scratch,
        )
        .unwrap();
    }
    let carried: f64 = onto
        .iter()
        .zip(&v)
        .zip(lens)
        .map(|((o, v), l)| dot(&download(&budget, 0, stream, &part(o, 0, l)).unwrap(), v))
        .sum();
    let moved = dot(&w[0], &tangent[0]) + dot(&w[1], &tangent[1]);
    assert!(moved.abs() > 0.0, "⟨w, tangent(v)⟩ is not zero");
    let off = (carried - moved).abs() / moved.abs();
    assert!(
        off <= TRANSPOSE,
        "⟨adjoint(w), v⟩ = {carried:e} against ⟨w, tangent(v)⟩ = {moved:e}: {off:.3e} relative, over {TRANSPOSE:e}"
    );
}
