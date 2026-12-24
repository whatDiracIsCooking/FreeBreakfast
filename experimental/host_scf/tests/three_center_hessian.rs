//! `fb_host_scf::three_center_hessian` (#6047): both contractions of
//! `∂²(μν|P)/∂R∂R'`, with a seeded random packed `Γ` and with a seeded
//! random `D` and `c`, against the five-point central difference of
//! `three_center_gradient`'s, on every molecule of `molecules.json`
//! (cc-pVDZ against cc-pVDZ-JKFIT) and on water in
//! `reference/three_center.py`'s sets through g and l = 8; on the last
//! with some aux shells on no atom too; the matrix's symmetry and its rows' sums over the
//! atoms; and the product form against the packed one. No reference file is
//! read but the molecules and the high-l sets.

#[allow(dead_code, reason = "the energy difference is the gradients' tests'")]
mod common;
mod three_center_common;

use std::time::Instant;

use common::{STEP, displaced, distance, largest};
use fb_basis::BasisSet;
use fb_host_scf::molecules::TestMolecule;
use fb_host_scf::{three_center_gradient as gradient, three_center_hessian as hessian};
use gradient::atoms_of;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use three_center_common::{
    element_rounding, five_point, inputs, product_gamma, rounding, steepest, systems, tensor,
    truncation,
};

/// `‖Γ ∘ (μν|P)‖_F`: the size of a sum of `Γ_kP (k|P)` whose terms' errors
/// add at random, each of its own term's size.
fn random_sum(gamma: &[f64], tensor: &[f64]) -> f64 {
    let squares = gamma.iter().zip(tensor).map(|(g, x)| (g * x).powi(2));
    squares.sum::<f64>().sqrt()
}

/// The rounding of one component of a contracted gradient: the seeded `Γ`'s
/// signs are random, so its terms' errors add as [`random_sum`]; each term
/// is off by [`element_rounding`] of itself, and a derivative on an orbital
/// centre is `slope` times its integral, `slope` the steepest orbital
/// shell's `‖∇φ‖`.
fn gradient_rounding(
    test: &TestMolecule,
    basis: &BasisSet,
    aux: &BasisSet,
    gamma: &[f64],
    tensor: &[f64],
) -> f64 {
    element_rounding(test, basis, aux) * steepest(basis, 0) * random_sum(gamma, tensor)
}

/// `aux` with the shells that name no atom where `reference` has them: the
/// displaced set of `aux_atoms`, ungrouped.
fn staying(reference: &BasisSet, aux: &BasisSet, aux_atoms: &[Option<usize>]) -> BasisSet {
    let shells = reference.shells().iter().zip(aux.shells());
    BasisSet::new(
        shells
            .zip(aux_atoms)
            .map(|((stays, moves), atom)| if atom.is_some() { moves } else { stays }.clone())
            .collect(),
    )
}

/// The central difference of a contracted gradient over every coordinate,
/// row by row, `3N × 3N`: `gradient(basis, aux)` is its `atoms`.
fn difference(
    test: &TestMolecule,
    sets: three_center_common::SetsOf,
    gradient: impl Fn(&BasisSet, &BasisSet) -> Vec<f64>,
) -> Vec<f64> {
    (0..3 * test.molecule.atoms().len())
        .flat_map(|x| {
            five_point(STEP, |by| {
                let (basis, aux) = sets(&displaced(test, x, by));
                gradient(&basis, &aux)
            })
        })
        .collect()
}

/// Both forms against the difference of the gradient's, with every aux
/// shell on its atom, and the packed one, on
/// the high-l set, with every third shell on none.
///
/// The bar, by analysis, is truncation plus rounding, `h⁴ / (30 ℓ⁴)
/// max |H| + 1.5 δ / h`: `three_center_common`'s [`truncation`] derives
/// `ℓ`, [`gradient_rounding`] the `δ`. The Hessian's own rounding is one
/// `slope` more than the gradient's `δ`, 1e2 at most against the `1.5 / h =
/// 1.5e3` of the difference, and is within it.
///
/// The shells that stay are the high-l set's alone. Such a shell parts from
/// the atom it was on, a separation of 0 that [`truncation`]'s shortest
/// bond does not bound; there `f⁽⁵⁾ / f'` is of the size
/// `(2 α (L + 5))²`, `α <= 1.2` the largest reduced exponent of that set's
/// pairs and aux shells, so 2.5e3 bohr⁻⁴ at L = 16 and within `ℓ⁻⁴`. In
/// cc-pVDZ-JKFIT `α` reaches a core's and no step resolves it.
#[test]
fn both_forms_match_the_difference_of_the_gradient() {
    let mut rng = ChaCha8Rng::seed_from_u64(6047);
    for (label, test, sets) in systems() {
        let (basis, aux) = sets(&test);
        let (n, naux) = (basis.nao_sphe() as usize, aux.nao_sphe() as usize);
        let (d, c, gamma) = inputs(&mut rng, n, naux);
        let eri3 = tensor(&basis, &aux);
        let moving = atoms_of(&aux);
        let mut some_stay = moving.clone();
        for atom in some_stay.iter_mut().step_by(3) {
            *atom = None;
        }
        let check = |form: &str, gamma: &[f64], got: Vec<f64>, seconds: f64, want: Vec<f64>| {
            let delta = gradient_rounding(&test, &basis, &aux, gamma, &eri3);
            let top = largest(want.iter().copied());
            let (truncated, rounded) = (truncation(STEP, top), rounding(STEP, delta));
            let (error, bar) = (distance(&got, &want), truncated + rounded);
            println!(
                "{label:13} {form:9} max |H| {top:.2e}  worst {error:.2e}, bar {bar:.2e} \
                 (truncation {truncated:.1e}, rounding {rounded:.1e})  {seconds:.3} s"
            );
            assert!(error <= bar, "{label}, {form}: {error:e} over {bar:e}");
        };

        let mut packed = vec![("Γ", &moving)];
        if label == "high_l" {
            packed.push(("Γ, stay", &some_stay));
        }
        for (form, atoms) in packed {
            let start = Instant::now();
            let got = hessian::contract_gamma(&basis, &aux, atoms, &gamma);
            let seconds = start.elapsed().as_secs_f64();
            let want = difference(&test, sets, |basis, moved| {
                let moved = staying(&aux, moved, atoms);
                gradient::contract_gamma(basis, &moved, atoms, &gamma).atoms
            });
            check(form, &gamma, got, seconds, want);
        }
        let start = Instant::now();
        let got = hessian::contract_product(&basis, &aux, &moving, &d, &c);
        let seconds = start.elapsed().as_secs_f64();
        let want = difference(&test, sets, |basis, aux| {
            gradient::contract_product(basis, aux, &moving, &d, &c).atoms
        });
        check("D⊗c", &product_gamma(&d, &c, n), got, seconds, want);
    }
}

/// The matrix is symmetric, its rows sum to zero over the atoms, and the
/// product form is the packed one at `Γ = D c` to 1e-12 of the largest
/// element (the issue's bar).
///
/// The first two to rounding: each triple's blocks are symmetric and sum to
/// zero but for the roundings of their own sums, so what is left is `4 ε`
/// of each term, the terms two derivatives on an orbital centre, `slope²`
/// times their integrals, added at random ([`random_sum`]). No position
/// enters: every block reads the same ones.
#[test]
fn the_matrix_is_symmetric_and_translation_invariant_in_both_forms() {
    const FORMS_BAR: f64 = 1e-12;
    let mut rng = ChaCha8Rng::seed_from_u64(60470);
    for (label, test, sets) in systems() {
        let (basis, aux) = sets(&test);
        let (n, naux) = (basis.nao_sphe() as usize, aux.nao_sphe() as usize);
        let aux_atoms = atoms_of(&aux);
        let (d, c, gamma) = inputs(&mut rng, n, naux);
        let product = product_gamma(&d, &c, n);
        let eri3 = tensor(&basis, &aux);

        let by_product = hessian::contract_product(&basis, &aux, &aux_atoms, &d, &c);
        let by_gamma = hessian::contract_gamma(&basis, &aux, &aux_atoms, &product);
        let forms = distance(&by_product, &by_gamma) / largest(by_gamma);
        println!("{label:13} D⊗c vs Γ {forms:.2e}");
        assert!(forms <= FORMS_BAR, "{label}: the forms differ by {forms:e}");

        let by_random = hessian::contract_gamma(&basis, &aux, &aux_atoms, &gamma);
        for (form, gamma, h) in [("D⊗c", &product, &by_product), ("Γ", &gamma, &by_random)] {
            let bar = 4.0 * f64::EPSILON * steepest(&basis, 0).powi(2) * random_sum(gamma, &eri3);
            let n3 = 3 * test.molecule.atoms().len();
            let asymmetry = largest((0..n3 * n3).map(|at| h[at] - h[at % n3 * n3 + at / n3]));
            let sums = largest((0..3 * n3).map(|at| {
                let row = &h[at / 3 * n3..][..n3];
                row.iter().skip(at % 3).step_by(3).sum()
            }));
            println!(
                "{label:13} {form:3} asymmetry {asymmetry:.2e}  row sums {sums:.2e}  bar {bar:.2e}"
            );
            assert!(
                asymmetry <= bar,
                "{label}, {form}: {asymmetry:e} over {bar:e}"
            );
            assert!(sums <= bar, "{label}, {form}: {sums:e} over {bar:e}");
        }
    }
}
