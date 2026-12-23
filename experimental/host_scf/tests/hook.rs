//! `fb_host_scf::hook` (#5662): a caller's term in the SCF, by two checks.
//!
//! - **Electrostatic embedding**, a fixed term both ways: seeded point
//!   charges 4 to 8 bohr from each molecule of `molecules.json`
//!   (`reference/hook.py`, which writes them beside PySCF's
//!   `qmmm.mm_charge` over the DF-RHF, converged as `rhf.py`'s), their
//!   potential added to `core` and their energy with the nuclei to the
//!   result, and the same field through `Embedding::hook`, a hook that
//!   ignores its density. Each energy against the golden at 1e-8 hartree
//!   (the SCF's bar, #5661), the two routes against each other at 1e-10:
//!   the same SCF, the term entering by two seams.
//! - **A density-dependent toy**, `V = λ S D S`, `E = λ/2 tr(D S D S)`
//!   (`hook::overlap_toy`): the converged `F` is `h + J − K/2 + λ S D S`
//!   of the converged `D` (the hook reached `F`), it commutes with `D S` to
//!   the SCF's tolerance, and the energy is stationary under a seeded
//!   occupied-virtual rotation, its central difference under 1e-7. This
//!   toy is constant on closed-shell densities (`E_term = λ N`: the ½
//!   checked exactly), so it leaves `D` the plain SCF's and its
//!   stationarity cannot fail; the same checks are run on
//!   `hook::quadratic` in the charges' potential, a term that moves `D`,
//!   where the plain SCF's orbitals are not stationary, which shows the
//!   check bites.

use faer::{Mat, MatRef};
use fb_basis::molecule::nuclear_repulsion_energy;
use fb_host_scf::hook::{Embedding, overlap_toy, quadratic};
use fb_host_scf::jk::jk;
use fb_host_scf::linalg::unpack_lower;
use fb_host_scf::molecules;
use fb_host_scf::rhf::{Options, Scf, core_hamiltonian, rhf};
use fb_integrals_host::s_overlap::overlap;
use fb_integrals_host::v_potential_en::PointCharge;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const GOLDEN_BAR: f64 = 1e-8;
const ROUTES_BAR: f64 = 1e-10;
const STATIONARY_BAR: f64 = 1e-7;
/// The overlap toy's strength: `E_term = λ N`, a hartree on water.
const OVERLAP_LAMBDA: f64 = 0.1;
/// The field term's: large enough to move `D` well past the check's
/// resolution, small enough that it converges as the plain SCF does.
const FIELD_LAMBDA: f64 = 0.05;
/// The central difference's step along a unit-norm rotation: its
/// truncation `h² E'''/6` and its rounding `ε E / h` both under 1e-8 here.
const STEP: f64 = 1e-4;
const SEED: u64 = 5662;

fn view(a: &[f64], n: usize, m: usize) -> MatRef<'_, f64> {
    MatRef::from_column_major_slice(a, n, m)
}

fn to_vec(m: MatRef<'_, f64>) -> Vec<f64> {
    (0..m.ncols())
        .flat_map(|j| m.col(j).iter().copied().collect::<Vec<_>>())
        .collect()
}

fn largest(m: MatRef<'_, f64>) -> f64 {
    (0..m.ncols())
        .flat_map(|j| m.col(j).iter().copied().collect::<Vec<_>>())
        .fold(0.0_f64, |a, x| a.max(x.abs()))
}

fn charges(golden: &serde_json::Value) -> Vec<PointCharge> {
    golden["charges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let p = c["position"].as_array().unwrap();
            PointCharge {
                position: [0, 1, 2].map(|k| p[k].as_f64().unwrap()),
                charge: c["charge"].as_f64().unwrap(),
            }
        })
        .collect()
}

#[test]
fn embedding_by_core_and_by_hook_match_pyscf_and_each_other() {
    let mut worst = [(0.0_f64, String::new()), (0.0_f64, String::new())];
    for test in molecules::all().unwrap() {
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let golden = molecules::read_json(&format!("hook/{}.json", test.name)).unwrap();
        let want = golden["energy"].as_f64().unwrap();
        let embedding = Embedding::new(&basis, &test.molecule, &charges(&golden));
        let core = core_hamiltonian(&basis, &test.molecule);
        let options = Options::default();

        let embedded: Vec<f64> = core
            .iter()
            .zip(&embedding.potential)
            .map(|(h, v)| h + v)
            .collect();
        let by_core = rhf(&test.molecule, &basis, &aux, &embedded, None, &options).unwrap();
        let core_energy = by_core.energy + embedding.nuclear;

        let mut hook = embedding.hook();
        let by_hook = rhf(
            &test.molecule,
            &basis,
            &aux,
            &core,
            Some(&mut hook),
            &options,
        )
        .unwrap();

        let golden_error = (core_energy - want)
            .abs()
            .max((by_hook.energy - want).abs());
        let routes_error = (core_energy - by_hook.energy).abs();
        let nuclear_error =
            (embedding.nuclear - golden["nuclear_embedding"].as_f64().unwrap()).abs();
        println!(
            "{:13} E {:.12}  ΔE golden {golden_error:.2e}  ΔE routes {routes_error:.2e}  \
             E_nuc,mm {:+.6} (Δ {nuclear_error:.1e})  {} / {} builds (PySCF's {})",
            test.name,
            by_hook.energy,
            embedding.nuclear,
            by_core.iterations,
            by_hook.iterations,
            golden["cycles"]
        );
        assert!(
            golden_error <= GOLDEN_BAR,
            "{}: the embedded energy is {golden_error:e} hartree off",
            test.name
        );
        assert!(
            routes_error <= ROUTES_BAR,
            "{}: the two routes differ by {routes_error:e} hartree",
            test.name
        );
        for (k, error) in [golden_error, routes_error].into_iter().enumerate() {
            if error > worst[k].0 {
                worst[k] = (error, test.name.clone());
            }
        }
    }
    println!(
        "largest: golden {:.2e} ({}), routes {:.2e} ({})",
        worst[0].0, worst[0].1, worst[1].0, worst[1].1
    );
}

/// `exp(K)` of a small square matrix, by its Taylor series to rounding.
fn exponential(k: MatRef<'_, f64>) -> Mat<f64> {
    let n = k.nrows();
    let mut sum = Mat::<f64>::identity(n, n);
    let mut term = Mat::<f64>::identity(n, n);
    for order in 1..60 {
        term = &term * k * (1.0 / f64::from(order));
        sum += &term;
        if largest(term.as_ref()) < 1e-18 {
            break;
        }
    }
    sum
}

/// The term's energy functional `tr(D h) + ½ tr(D G[D]) + λ/2 tr(D M D M)
/// + E_nuc` at the closed-shell density of `c`'s first `occupied` columns.
fn energy_of(scf: &Scf, c: MatRef<'_, f64>, term: &Term<'_>) -> f64 {
    let n = c.nrows();
    let occ = c.subcols(0, scf.occupied);
    let d = to_vec((occ * occ.transpose() * 2.0).as_ref());
    let (j, k) = jk(&scf.fit, &d);
    let (_, toy) = quadratic(term.m, n, term.lambda)(&d);
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let g: Vec<f64> = j.iter().zip(&k).map(|(j, k)| j - 0.5 * k).collect();
    dot(&d, term.core) + 0.5 * dot(&d, &g) + toy + term.nuclear
}

/// The central difference of [`energy_of`] along the rotation
/// `C exp(t K)`, `K` antisymmetric over the occupied-virtual pairs only,
/// of unit Frobenius norm.
fn directional_derivative(scf: &Scf, kappa: MatRef<'_, f64>, term: &Term<'_>) -> f64 {
    let (n, nmo) = (scf.c.len() / scf.nmo(), scf.nmo());
    let c = view(&scf.c, n, nmo);
    let at = |t: f64| {
        let u = exponential((kappa * t).as_ref());
        energy_of(scf, (c * &u).as_ref(), term)
    };
    (at(STEP) - at(-STEP)) / (2.0 * STEP)
}

/// A seeded `K`: `K_ai = −K_ia = κ_ai` for each virtual `a` and occupied
/// `i`, zero elsewhere, `‖K‖_F = 1`.
fn rotation(rng: &mut ChaCha8Rng, nmo: usize, occupied: usize) -> Mat<f64> {
    let mut k = Mat::<f64>::zeros(nmo, nmo);
    for i in 0..occupied {
        for a in occupied..nmo {
            let x: f64 = rng.random_range(-1.0..1.0);
            k[(a, i)] = x;
            k[(i, a)] = -x;
        }
    }
    let norm = k.norm_l2();
    k * (1.0 / norm)
}

/// A quadratic term `λ M D M` and the molecule's `h` and `E_nuc`.
struct Term<'a> {
    core: &'a [f64],
    m: &'a [f64],
    lambda: f64,
    nuclear: f64,
}

/// What [`converged_and_stationary`] measured.
struct Measured {
    scf: Scf,
    term_energy: f64,
    slope: f64,
    control: f64,
}

/// The SCF with `term` through the hook, held to the issue's bars: `F` is
/// `h + J − K/2 + λ M D M` of the returned `D`, it commutes with `D S` to
/// the SCF's tolerance, `E(0)` is the functional's, and the functional is
/// stationary along a seeded rotation (1e-7). `control` is the same
/// derivative at the plain SCF's orbitals, `plain`.
fn converged_and_stationary(
    test: &molecules::TestMolecule,
    term: &Term<'_>,
    plain: &Scf,
    rng: &mut ChaCha8Rng,
) -> Measured {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let n = basis.nao_sphe() as usize;
    let s = unpack_lower(n, &overlap(&basis));
    let options = Options::default();
    let mut hook = quadratic(term.m, n, term.lambda);
    let scf = rhf(
        &test.molecule,
        &basis,
        &aux,
        term.core,
        Some(&mut hook),
        &options,
    )
    .unwrap();
    assert_eq!(scf.nmo(), n, "{}", test.name);

    // F is h + G + λ M D M of the returned D: the hook reached F.
    let d = &scf.density;
    let (j, k) = jk(&scf.fit, d);
    let (v, term_energy) = quadratic(term.m, n, term.lambda)(d);
    let f_error = (0..n * n).fold(0.0_f64, |m, x| {
        m.max((scf.fock[x] - (term.core[x] + j[x] - 0.5 * k[x] + v[x])).abs())
    });
    assert!(f_error <= 1e-12, "{}: F is {f_error:e} off", test.name);

    // F commutes with D S: Cᵀ (F D S − S D F) C, C orthonormal, is the
    // SCF's residual Xᵀ e X turned by an orthogonal Y (nmo = nao), so its
    // largest element is under nmo times the residual's.
    let (fm, dm, sm) = (view(&scf.fock, n, n), view(d, n, n), view(&s, n, n));
    let fds = fm * dm * sm;
    let c = view(&scf.c, n, n);
    let commutator = largest((c.transpose() * (&fds - fds.transpose()) * c).as_ref());
    assert!(
        commutator <= n as f64 * options.tolerance,
        "{}: the commutator is {commutator:e}",
        test.name
    );

    // The energy is the functional's at the converged orbitals, and
    // stationary in them.
    let at_zero = energy_of(&scf, c, term);
    assert!(
        (at_zero - scf.energy).abs() <= 1e-10,
        "{}: E(0) {at_zero} vs {}",
        test.name,
        scf.energy
    );
    let kappa = rotation(rng, n, scf.occupied);
    let slope = directional_derivative(&scf, kappa.as_ref(), term).abs();
    let control = directional_derivative(plain, kappa.as_ref(), term).abs();
    println!(
        "{:13} λ {:4}  E {:.12}  E_term {term_energy:.9}  (ΔE vs plain {:+.9})  \
         |F − F[D]| {f_error:.1e}  |[F, DS]| {commutator:.1e}  dE/dt {slope:.2e}  \
         (at the plain SCF's orbitals {control:.2e})  {} builds",
        test.name,
        term.lambda,
        scf.energy,
        scf.energy - plain.energy,
        scf.iterations
    );
    assert!(slope <= STATIONARY_BAR, "{}: dE/dt is {slope:e}", test.name);
    Measured {
        scf,
        term_energy,
        slope,
        control,
    }
}

/// The issue's toy, `M = S`: converged and stationary, and, since
/// `(D S)² = 2 D S` at a closed-shell `D`, `E_term = λ N` exactly and `D`
/// the plain SCF's (`hook::overlap_toy`'s documentation).
#[test]
fn the_overlap_toy_is_converged_and_stationary() {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut worst = (0.0_f64, String::new());
    for test in molecules::all().unwrap() {
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let n = basis.nao_sphe() as usize;
        let s = unpack_lower(n, &overlap(&basis));
        let core = core_hamiltonian(&basis, &test.molecule);
        let term = Term {
            core: &core,
            m: &s,
            lambda: OVERLAP_LAMBDA,
            nuclear: nuclear_repulsion_energy(&test.molecule),
        };
        let plain = rhf(
            &test.molecule,
            &basis,
            &aux,
            &core,
            None,
            &Options::default(),
        )
        .unwrap();
        let measured = converged_and_stationary(&test, &term, &plain, &mut rng);

        // The ½ is the callee's: λ/2 tr(D S D S) = λ N.
        let electrons = 2.0 * measured.scf.occupied as f64;
        let half_error = (measured.term_energy - OVERLAP_LAMBDA * electrons).abs();
        assert!(
            half_error <= 1e-10,
            "{}: E_term − λN = {half_error:e}",
            test.name
        );
        let shift = (measured.scf.energy - plain.energy - OVERLAP_LAMBDA * electrons).abs();
        assert!(shift <= 1e-8, "{}: E − E_plain − λN = {shift:e}", test.name);
        let toy_s = overlap_toy(&s, n, OVERLAP_LAMBDA)(&measured.scf.density);
        assert_eq!(
            toy_s.1, measured.term_energy,
            "overlap_toy is quadratic in S"
        );
        if measured.slope > worst.0 {
            worst = (measured.slope, test.name.clone());
        }
    }
    println!("largest dE/dt: {:.2e} ({})", worst.0, worst.1);
}

/// A term that moves `D`: `M` the seeded charges' potential (`hook.py`'s)
/// over its largest element, a reaction-field-like `λ/2 tr(D M D M)`. Converged and stationary, and
/// the plain SCF's orbitals are not stationary in it, so the check bites.
#[test]
fn a_term_that_moves_the_density_is_converged_and_stationary() {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED + 1);
    let mut worst = (0.0_f64, String::new());
    for test in molecules::all().unwrap() {
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let n = basis.nao_sphe() as usize;
        let golden = molecules::read_json(&format!("hook/{}.json", test.name)).unwrap();
        let embedding = Embedding::new(&basis, &test.molecule, &charges(&golden));
        let core = core_hamiltonian(&basis, &test.molecule);
        // Scaled to a largest element of 1, so λ is the same strength on
        // each molecule whatever its charges' distance.
        let scale = largest(view(&embedding.potential, n, n));
        let m: Vec<f64> = embedding.potential.iter().map(|v| v / scale).collect();
        let term = Term {
            core: &core,
            m: &m,
            lambda: FIELD_LAMBDA,
            nuclear: nuclear_repulsion_energy(&test.molecule),
        };
        let plain = rhf(
            &test.molecule,
            &basis,
            &aux,
            &core,
            None,
            &Options::default(),
        )
        .unwrap();
        let measured = converged_and_stationary(&test, &term, &plain, &mut rng);
        assert!(
            measured.control > 1e2 * STATIONARY_BAR,
            "{}: the plain SCF's orbitals are stationary in the term too ({:e}), so the \
             check does not bite",
            test.name,
            measured.control
        );
        if measured.slope > worst.0 {
            worst = (measured.slope, test.name.clone());
        }
    }
    println!("largest dE/dt: {:.2e} ({})", worst.0, worst.1);
}
