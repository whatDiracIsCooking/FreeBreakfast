//! The harness's goldens (#5752): the readers' shapes against the headers,
//! the displaced points' geometries, orbitals and occupied spans, and the
//! canonical gradient's stencil and translation sum rule.
//!
//! The bars. `Cᵀ S C = 1` with the host S, 1e-10, and that S against
//! PySCF's at the same point, 1e-12, as `../mp2/tests/goldens.rs`. The sum
//! rule, 1e-8: the stencil's rounding over 14 atoms. The displaced points'
//! own energies differenced along each direction against the gradient's
//! projection on it, 1e-8 too: the same energies through the other file.

use fb_dlpno_mp2::linalg::{matmul, unpack_lower};
use fb_dlpno_mp2_gradient::harness::{
    Displaced, Golden, OFFSETS, TestMolecule, canonical_gradient, central_difference, converged,
    displaced, load, point_name, scf_names,
};
use fb_integrals_host::s_overlap::overlap;

const S_BAR: f64 = 1e-12;
const ORTHONORMAL_BAR: f64 = 1e-10;
const UNIT_BAR: f64 = 1e-14;
const SUM_RULE_BAR: f64 = 1e-8;
const PROJECTION_BAR: f64 = 1e-8;

const GRADIENTS: [&str; 3] = ["h2o", "h2o_dimer", "butane"];
const DISPLACED: [&str; 2] = ["h2o_dimer", "butane"];

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn max_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0, |m, (x, y)| m.max((x - y).abs()))
}

fn positions(test: &TestMolecule) -> Vec<f64> {
    test.molecule
        .atoms()
        .iter()
        .flat_map(|a| [a.position.x, a.position.y, a.position.z])
        .collect()
}

fn correlation(golden: &Golden) -> f64 {
    golden.e_corr_df_mp2.expect("a golden has it")
}

/// Every displaced point of `set` with its label and its offset in steps.
fn points(set: &Displaced) -> impl Iterator<Item = (&[f64], i32, &TestMolecule)> {
    set.directions.iter().flat_map(|d| {
        OFFSETS
            .iter()
            .zip(&d.points)
            .map(|(&offset, p)| (d.vector.as_slice(), offset, p))
    })
}

#[test]
fn the_stencil_is_exact_on_a_quartic() {
    // Integers over a power of two: no rounding.
    let f = |x: f64| 3.0 + 5.0 * x - 7.0 * x.powi(2) + 2.0 * x.powi(3) + x.powi(4);
    let step = 0.25;
    let values = OFFSETS.map(|k| f(f64::from(k) * step));
    assert_eq!(central_difference(values, step), 5.0);
}

#[test]
fn the_canonical_gradient_is_its_energies_stencil_and_sums_to_zero() {
    for name in GRADIENTS {
        let golden = canonical_gradient(name).unwrap();
        assert_eq!(
            golden.gradient.len(),
            3 * load(name).unwrap().molecule.natoms() as usize
        );
        let again: Vec<f64> = golden
            .energies
            .iter()
            .map(|&e| central_difference(e, golden.step))
            .collect();
        let stencil = max_difference(&again, &golden.gradient);
        let sum = (0..3)
            .map(|k| golden.gradient.iter().skip(k).step_by(3).sum::<f64>().abs())
            .fold(0.0, f64::max);
        println!("{name:10} stencil {stencil:.1e}  sum rule {sum:.1e}");
        // Two orders of the same four terms: rounding of E over h.
        assert!(stencil <= 1e-12, "{name}: {stencil:e}");
        assert!(sum <= SUM_RULE_BAR, "{name}: {sum:e}");
    }
}

#[test]
fn the_directions_are_the_seeded_units_and_the_points_lie_on_them() {
    let mut names: Vec<String> = GRADIENTS.map(|name| format!("{name}_ref")).into();
    for name in DISPLACED {
        let reference = positions(&load(name).unwrap());
        let set = displaced(name).unwrap();
        assert_eq!((set.seed, set.step), (5752, 5e-3), "{name}");
        assert_eq!(set.directions.len(), 4, "{name}");
        for (k, direction) in set.directions.iter().enumerate() {
            let norm = dot(&direction.vector, &direction.vector).sqrt();
            assert!((norm - 1.0).abs() <= UNIT_BAR, "{name} {k}: {norm}");
            names.extend(OFFSETS.map(|offset| point_name(name, k, offset)));
        }
        for (vector, offset, point) in points(&set) {
            let at: Vec<f64> = reference
                .iter()
                .zip(vector)
                .map(|(x, v)| x + f64::from(offset) * set.step * v)
                .collect();
            assert!(
                max_difference(&at, &positions(point)) <= 1e-14,
                "{}",
                point.name
            );
        }
    }
    assert_eq!(scf_names().unwrap(), names);
}

/// The largest of `|S_host − S|` and `|Cᵀ S_host C − 1|` at `point`.
fn orthonormality(point: &TestMolecule, golden: &Golden) -> (f64, f64) {
    let (n, m) = (golden.nao, golden.nmo);
    let s = unpack_lower(n, &overlap(&point.basis().unwrap()));
    let sc = matmul(&s, (n, n), false, &golden.c, (n, m), false);
    let ctsc = matmul(&golden.c, (n, m), true, &sc, (n, m), false);
    let one: Vec<f64> = (0..m * m)
        .map(|k| if k % (m + 1) == 0 { 1.0 } else { 0.0 })
        .collect();
    (max_difference(&s, &golden.s), max_difference(&ctsc, &one))
}

#[test]
fn every_scf_golden_has_its_shapes_and_host_orthonormal_orbitals() {
    for name in GRADIENTS {
        let reference = load(name).unwrap().golden().unwrap();
        let mut worst = (0.0_f64, 0.0_f64);
        let mut goldens = vec![converged(name).unwrap()];
        if DISPLACED.contains(&name) {
            let set = displaced(name).unwrap();
            goldens.extend(points(&set).map(|(_, _, point)| point.clone()));
        }
        for point in &goldens {
            // The reader holds each array to its header's shape.
            let golden = point.golden().unwrap();
            let counts = |g: &Golden| [g.nao, g.nmo, g.naux, g.n_frozen, g.n_occupied];
            assert_eq!(counts(&golden), counts(&reference), "{}", point.name);
            let (ds, dc) = orthonormality(point, &golden);
            worst = (worst.0.max(ds), worst.1.max(dc));
        }
        println!(
            "{name:10} |S_host - S| {:.1e}  |CᵀSC - 1| {:.1e}",
            worst.0, worst.1
        );
        assert!(worst.0 <= S_BAR, "{name}: S {:e}", worst.0);
        assert!(worst.1 <= ORTHONORMAL_BAR, "{name}: C {:e}", worst.1);
    }
}

/// `‖C_aᵀ S C_b‖²` of `a`'s and `b`'s orbitals `range`, over their count:
/// 1 for one span.
fn shared(a: &Golden, b: &Golden, range: std::ops::Range<usize>) -> f64 {
    let (n, k) = (a.nao, range.len());
    let of = |g: &Golden| g.c[n * range.start..n * range.end].to_vec();
    let sb = matmul(&a.s, (n, n), false, &of(b), (n, k), false);
    let o = matmul(&of(a), (n, k), true, &sb, (n, k), false);
    dot(&o, &o) / k as f64
}

#[test]
fn the_converged_reference_is_the_energy_milestones_molecule() {
    for name in GRADIENTS {
        let (ours, theirs) = (converged(name).unwrap(), load(name).unwrap());
        assert_eq!(positions(&ours), positions(&theirs), "{name}");
        let (ours, theirs) = (ours.golden().unwrap(), theirs.golden().unwrap());
        // The energy is stationary: both stop within the looser golden's
        // tolerance.
        let error = (ours.e_rhf - theirs.e_rhf).abs();
        println!(
            "{name:10} ΔE(RHF) {error:.1e}  ΔE_corr {:.1e}",
            (correlation(&ours) - correlation(&theirs)).abs()
        );
        assert!(error <= 1e-10, "{name}: {error:e}");
    }
}

#[test]
fn the_displaced_core_and_valence_spans_are_the_references() {
    for name in DISPLACED {
        let reference = converged(name).unwrap().golden().unwrap();
        let (core, occupied) = (reference.n_frozen, reference.n_occupied);
        let (mut least, mut gaps) = (1.0_f64, [f64::MAX; 2]);
        for (_, _, point) in points(&displaced(name).unwrap()) {
            let golden = point.golden().unwrap();
            let e = &golden.mo_energy;
            assert!(e.windows(2).all(|w| w[0] <= w[1]), "{}", point.name);
            for (gap, at) in gaps.iter_mut().zip([core, occupied]) {
                *gap = gap.min(e[at] - e[at - 1]);
            }
            least = least.min(shared(&reference, &golden, 0..core)).min(shared(
                &reference,
                &golden,
                core..occupied,
            ));
        }
        println!(
            "{name:10} shared span {least:.6}  gaps: core {:.2}, HOMO-LUMO {:.2}",
            gaps[0], gaps[1]
        );
        // A 1s lies 10 hartree below the valence, and a core orbital traded
        // for a valence one would take 1/n off the shared span; the
        // displacement alone moves it by h².
        assert!(gaps[0] > 5.0 && gaps[1] > 0.1, "{name}: {gaps:?}");
        assert!(least > 0.99, "{name}: {least}");
    }
}

#[test]
fn the_displaced_energies_difference_to_the_gradient_along_each_direction() {
    for name in DISPLACED {
        let gradient = canonical_gradient(name).unwrap().gradient;
        let set = displaced(name).unwrap();
        for (k, direction) in set.directions.iter().enumerate() {
            let energies = direction
                .points
                .each_ref()
                .map(|p| correlation(&p.golden().unwrap()));
            let along = central_difference(energies, set.step);
            let error = (along - dot(&gradient, &direction.vector)).abs();
            println!("{name:10} direction {k}: {along:+.10}  error {error:.1e}");
            assert!(error <= PROJECTION_BAR, "{name} {k}: {error:e}");
        }
    }
}
