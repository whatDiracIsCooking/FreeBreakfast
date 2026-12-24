//! `fb_relativistic::ghf_gradient` (#6179): the nuclear gradient of the
//! two-component SCF over the DLU core Hamiltonian.
//!
//! - The two-electron part at a seeded random Hermitian density against a
//!   central difference of `spinor_jk`'s energy, 1e-7 of its largest element
//!   (1e-3 bohr, one Richardson level, as `spinor_dlu_gradient`'s).
//! - At the converged SCF, bare and screened, against a difference of
//!   `ghf`'s energy, every coordinate: formaldehyde in cc-pVDZ, HBr and HI
//!   in x2c-SVPall-2c, 1e-6 of the largest.
//! - With a spin-free core, `fb_host_scf::rhf_gradient`'s with
//!   `dlu_gradient` for the core, 1e-9.
//! - `Σ_A g_A = 0` and `Σ_A R_A × g_A = 0`, 1e-8 of the largest element,
//!   but HI's rotation, 1e-8 hartree: its Hamiltonian, not the gradient,
//!   turns by 6.2e-10 (`notes/ghf_gradient.md`, "HI's rotation sum").
//! - Fractional occupations are refused.
//!
//! **The difference of the SCF's energy** is a central stencil over `±h`,
//! `±2h`, …: seven points at 0.04 bohr, nine at 0.12 for HI. The largest
//! elements are 0.03 (formaldehyde), 3.8e-3 (HBr) and 1.9e-3 hartree/bohr
//! (HI), near the bonds' minima, so the bar asks 3e-8, 3.8e-9 and 1.9e-9 of
//! it. Its error has three parts:
//!
//! - the truncation, `h⁶ E⁽⁷⁾ / 140` at seven points and `h⁸ E⁽⁹⁾ / 630` at
//!   nine. On a Morse bond of force constant `k` and range `a`, `E⁽⁷⁾ =
//!   −63 a⁵ k`: some 2e-10 for HBr (`k` 0.2, `a` 0.9) and 5e-9 for the C–O
//!   bond (`k` 1, `a` 1.2). HI's one order lower is 3e-8 off, `E⁽⁷⁾` 1.5;
//!   the next pair of derivatives is some 5 times larger, 5e-10;
//! - the energies' rounding `ε`, at most `46 ε` at seven points and `17 ε` at
//!   HI's nine. The converged energy scatters over 1e-11 hartree for HBr and
//!   8e-11 for HI with the guess, at one fit: HBr 5e-10, HI 7e-10 (and 1.8e-9
//!   at the others' stencil, as large as its bar);
//! - the SCF's tolerance, 1e-10 on the residual: second order in the energy,
//!   nothing here, and first order in the analytic gradient, 1e-10.
//!
//! Every fit of HI is 40 s in debug, so its case is ignored and run by hand,
//! as are the bond lengths `notes/ghf_gradient.md` quotes:
//! `cargo test --test ghf_gradient -- --ignored --nocapture`.

use std::time::Instant;

use faer::c64;
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_basis::{BasisSet, BasisStamp};
use fb_host_scf::jk::Fit;
use fb_host_scf::rhf::{self, rhf};
use fb_host_scf::rhf_gradient::rhf_gradient;
use fb_integrals_host::s_overlap::overlap;
use fb_integrals_host::v_potential_en::point_charges;
use fb_relativistic::dlu::{Decoupling, dlu_parts};
use fb_relativistic::dlu_gradient::dlu_gradient;
use fb_relativistic::ghf::{Ghf, Options, aufbau, ghf};
use fb_relativistic::ghf_gradient::{GhfGradient, ghf_gradient, two_electron_gradient};
use fb_relativistic::linalg::unpack_lower;
use fb_relativistic::molecules::{self, BasisName};
use fb_relativistic::pvp::{components, pvp};
use fb_relativistic::spinor_dlu::{SpinorDlu, screening, spinor_dlu_parts};
use fb_relativistic::spinor_jk::jk;
use fb_relativistic::spinor_x2c::{Integrals, NuclearModel, spin_diagonal};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const TIGHT: Options = Options {
    tolerance: 1e-10,
    max_iterations: 100,
    diis_history: 8,
};
const RANDOM_STEP: f64 = 1e-3;
const RANDOM_BAR: f64 = 1e-7;
const DIFFERENCE_BAR: f64 = 1e-6;
const SPIN_FREE_BAR: f64 = 1e-9;
const SUM_BAR: f64 = 1e-8;
const HAMILTONIANS: [&str; 2] = ["bare", "screened"];

fn largest(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// `max |a − b|`.
fn gap(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// `molecule` with atom `atom`'s coordinate `k` moved by `shift`.
fn moved(molecule: &Molecule, (atom, k, shift): (usize, usize, f64)) -> Molecule {
    let mut atoms = molecule.atoms().to_vec();
    let r = &mut atoms[atom].position;
    match k {
        0 => r.x += shift,
        1 => r.y += shift,
        _ => r.z += shift,
    }
    Molecule::new(atoms, molecule.charge(), molecule.multiplicity())
}

/// `set`'s orbital and fitting sets on `molecule`, and the fit.
fn fitted(set: BasisName, molecule: &Molecule) -> (BasisSet, BasisSet, Fit) {
    let place = |stamp: BasisStamp| stamp.primitive_normalized().place(molecule).unwrap();
    let (basis, aux) = (place(set.stamp().unwrap()), place(set.aux_stamp().unwrap()));
    let fit = Fit::new(&basis, &aux).unwrap();
    (basis, aux, fit)
}

/// The atoms' SAD density in `basis`.
fn sad(basis: &BasisSet, molecule: &Molecule) -> Vec<f64> {
    fb_stamps::sad_density(
        basis,
        molecule.atoms(),
        Some(fb_io::sad::builtin_sad_density),
    )
    .unwrap()
}

/// `1 ⊗ D / 2`.
fn half_each(d: &[f64]) -> Vec<c64> {
    let half: Vec<f64> = d.iter().map(|d| 0.5 * d).collect();
    spin_diagonal(&half, d.len().isqrt())
}

/// One geometry's sets, fit and decoupling, one for both Hamiltonians.
struct Point {
    molecule: Molecule,
    basis: BasisSet,
    aux: BasisSet,
    fit: Fit,
    parts: SpinorDlu,
    c: f64,
}

impl Point {
    fn new(set: BasisName, molecule: &Molecule) -> Point {
        let c = molecules::light_speed().unwrap();
        let (basis, aux, fit) = fitted(set, molecule);
        Point {
            molecule: molecule.clone(),
            basis,
            aux,
            fit,
            parts: spinor_dlu_parts(&set.stamp().unwrap(), molecule, c, NuclearModel::Point)
                .unwrap(),
            c,
        }
    }

    /// The molecule's screening, the same at every geometry.
    fn screening(&self, set: BasisName) -> [Vec<f64>; 3] {
        let d = sad(&self.basis, &self.molecule);
        screening(&set.stamp().unwrap(), &self.molecule, self.c, &d).unwrap()
    }

    fn solve(&self, core: &[c64], guess: &[c64]) -> Ghf {
        ghf(
            core,
            &unpack_lower(self.fit.nao(), &overlap(&self.basis)),
            &self.fit,
            nuclear_repulsion_energy(&self.molecule),
            &aufbau(self.molecule.electron_count() as usize),
            guess,
            &TIGHT,
        )
        .unwrap()
    }

    /// The SCFs over [`HAMILTONIANS`].
    fn solve_both(&self, h2e: &[Vec<f64>; 3], guesses: [&[c64]; 2]) -> [Ghf; 2] {
        [
            self.solve(&self.parts.core_hamiltonian(), guesses[0]),
            self.solve(&self.parts.screened(h2e), guesses[1]),
        ]
    }

    fn gradient(&self, scf: &Ghf) -> GhfGradient {
        ghf_gradient(
            &self.molecule,
            &self.basis,
            &self.aux,
            &self.parts,
            self.c,
            &self.fit,
            scf,
        )
        .unwrap()
    }
}

/// `max_k |Σ_A g_Ak|` and `max_k |(Σ_A R_A × g_A)_k|`.
fn sums(molecule: &Molecule, g: &[f64]) -> [f64; 2] {
    let (mut force, mut torque) = ([0.0; 3], [0.0; 3]);
    for (atom, g) in molecule.atoms().iter().zip(g.chunks_exact(3)) {
        let r = [atom.position.x, atom.position.y, atom.position.z];
        for k in 0..3 {
            let (a, b) = ((k + 1) % 3, (k + 2) % 3);
            force[k] += g[k];
            torque[k] += r[a] * g[b] - r[b] * g[a];
        }
    }
    [largest(&force), largest(&torque)]
}

#[test]
fn two_electron_part_matches_a_difference_at_a_random_density() {
    let mut rng = ChaCha8Rng::seed_from_u64(6179);
    for name in ["water", "h2s"] {
        let molecule = molecules::load(name).unwrap().molecule;
        let (basis, aux, fit) = fitted(BasisName::CcPvdz, &molecule);
        let m = 2 * fit.nao();
        // Hermitian, with no other symmetry: neither idempotent nor even
        // under time reversal.
        let mut d = vec![c64::new(0.0, 0.0); m * m];
        for j in 0..m {
            for i in 0..=j {
                let im = if i == j {
                    0.0
                } else {
                    rng.random_range(-1.0..1.0)
                };
                let value = c64::new(rng.random_range(-1.0..1.0), im);
                d[i + m * j] = value;
                d[j + m * i] = value.conj();
            }
        }
        let analytic = two_electron_gradient(&basis, &aux, &fit, &d);
        let energy = |at| {
            let (_, _, fit) = fitted(BasisName::CcPvdz, &moved(&molecule, at));
            let (j, k) = jk(&fit, &d);
            0.5 * (j.iter().zip(&k).zip(&d))
                .map(|((j, k), d)| d.re * (j.re - k.re) + d.im * (j.im - k.im))
                .sum::<f64>()
        };
        let numeric: Vec<f64> = (0..analytic.len())
            .map(|i| {
                let at = |shift| energy((i / 3, i % 3, shift));
                let slope = |h: f64| (at(h) - at(-h)) / (2.0 * h);
                (4.0 * slope(RANDOM_STEP) - slope(2.0 * RANDOM_STEP)) / 3.0
            })
            .collect();
        let error = gap(&analytic, &numeric) / largest(&analytic);
        println!("{name}: {error:.2e} of {:.3e}", largest(&analytic));
        assert!(error <= RANDOM_BAR, "{name}: {error:e}");
    }
}

/// The central first difference's weights of `E(m h) − E(−m h)`, `m` from 1,
/// over `h`, exact through order `2 len`.
fn stencil(len: usize) -> &'static [f64] {
    match len {
        2 => &[2.0 / 3.0, -1.0 / 12.0],
        3 => &[3.0 / 4.0, -3.0 / 20.0, 1.0 / 60.0],
        _ => &[4.0 / 5.0, -1.0 / 5.0, 4.0 / 105.0, -1.0 / 280.0],
    }
}

/// The converged gradient of `name` in `set` against the energy's
/// difference of `points` steps of `h` a side, and its sums, the rotation's relative to `rotation_scale`,
/// or to the gradient's largest element if none.
fn check(name: &str, set: BasisName, (points, h): (usize, f64), rotation_scale: Option<f64>) {
    let start = Instant::now();
    let molecule = molecules::load(name).unwrap().molecule;
    let here = Point::new(set, &molecule);
    let h2e = here.screening(set);
    let guess = half_each(&sad(&here.basis, &molecule));
    let solved = here.solve_both(&h2e, [&guess, &guess]);
    let took = start.elapsed();
    let start = Instant::now();
    let analytic = solved.each_ref().map(|scf| here.gradient(scf).total);
    println!(
        "{name} n {} naux {}: fit and SCFs {took:.1?}, two gradients {:.1?}",
        here.fit.nao(),
        here.fit.naux(),
        start.elapsed()
    );

    let start = Instant::now();
    let energies = |at| {
        Point::new(set, &moved(&molecule, at))
            .solve_both(&h2e, solved.each_ref().map(|scf| scf.density.as_slice()))
            .map(|scf| scf.energy)
    };
    let natoms = molecule.atoms().len();
    // The difference, and the next lower one of the same energies, whose
    // distance from it is that one's truncation.
    let mut numeric = [vec![0.0; 3 * natoms], vec![0.0; 3 * natoms]];
    let mut lower = numeric.clone();
    // A diatomic's energy is the same function of the first atom's
    // displacement as of the second's, reversed: one is computed.
    let first = usize::from(natoms == 2);
    for i in 3 * first..3 * natoms {
        let odd: Vec<[f64; 2]> = (1..=points)
            .map(|m| {
                let shift = m as f64 * h;
                let plus = energies((i / 3, i % 3, shift));
                let minus = energies((i / 3, i % 3, -shift));
                [plus[0] - minus[0], plus[1] - minus[1]]
            })
            .collect();
        let slope = |of: usize, len: usize| {
            let terms = stencil(len).iter().zip(&odd);
            terms.map(|(w, e)| w * e[of]).sum::<f64>() / h
        };
        for of in 0..2 {
            numeric[of][i] = slope(of, points);
            lower[of][i] = slope(of, points - 1);
            if first == 1 {
                numeric[of][i - 3] = -numeric[of][i];
                lower[of][i - 3] = -lower[of][i];
            }
        }
    }
    println!("{name}: the difference {:.1?}", start.elapsed());
    for (h, label) in HAMILTONIANS.into_iter().enumerate() {
        let scale = largest(&analytic[h]);
        let error = gap(&analytic[h], &numeric[h]);
        let [force, torque] = sums(&molecule, &analytic[h]);
        println!(
            "{name} {label:8} E {:.9}  largest {scale:.6e}  vs difference {error:.2e} \
             ({:.2e} relative; one order lower {:.1e})  sums {force:.1e}, {torque:.1e}",
            solved[h].energy,
            error / scale,
            gap(&analytic[h], &lower[h])
        );
        assert!(
            error <= DIFFERENCE_BAR * scale,
            "{name} {label}: {error:e} of {scale:e}"
        );
        assert!(
            force <= SUM_BAR * scale && torque <= SUM_BAR * rotation_scale.unwrap_or(scale),
            "{name} {label}: sums {force:e}, {torque:e} of {scale:e}"
        );
    }
}

#[test]
fn formaldehyde_matches_a_difference_of_the_energy() {
    check("formaldehyde", BasisName::CcPvdz, (3, 0.04), None);
}

#[test]
fn hbr_matches_a_difference_of_the_energy() {
    check("hbr", BasisName::X2cSvpAll2c, (3, 0.04), None);
}

#[test]
#[ignore = "25 fits of HI, half an hour in debug"]
fn hi_matches_a_difference_of_the_energy() {
    check("hi", BasisName::X2cSvpAll2c, (4, 0.12), Some(1.0));
}

#[test]
fn a_spin_free_core_gives_the_closed_shells_gradient() {
    let c = molecules::light_speed().unwrap();
    let set = BasisName::CcPvdz;
    for name in ["water", "formaldehyde", "hbr"] {
        let molecule = molecules::load(name).unwrap().molecule;
        let (basis, aux, fit) = fitted(set, &molecule);
        let spin_free = dlu_parts(&set.stamp().unwrap(), &molecule, c, Decoupling::Dlu).unwrap();
        // spinor_dlu's parts without pV×p: 1 ⊗ the spin-free atoms' X and R.
        let n = spin_free.n;
        let charges = point_charges(&molecule);
        let parts = SpinorDlu {
            model: NuclearModel::Point,
            integrals: Integrals {
                n,
                s: spin_free.s.clone(),
                t: spin_free.t.clone(),
                v: spin_free.v.clone(),
                pvp: pvp(&components(&spin_free.uncontraction.basis, &charges)),
                pvxp: [0, 1, 2].map(|_| vec![0.0; n * n]),
            },
            x: spin_diagonal(&spin_free.x, n),
            r: spin_diagonal(&spin_free.r, n),
            h: spin_diagonal(&spin_free.h, n),
            uncontraction: spin_free.uncontraction.clone(),
        };
        let core: Vec<f64> = {
            let (both, n) = (parts.core_hamiltonian(), fit.nao());
            (0..n * n)
                .map(|k| both[k % n + 2 * n * (k / n)].re)
                .collect()
        };
        let options = rhf::Options {
            tolerance: 1e-10,
            ..rhf::Options::default()
        };
        let closed = rhf(&molecule, &basis, &aux, &core, None, &options).unwrap();
        let reference = rhf_gradient(&molecule, &basis, &aux, &closed, None);
        let [kinetic, potential, _, coulomb, exchange, _] = &reference.terms;
        let h = dlu_gradient(&spin_free, &molecule, c, &closed.density).unwrap();
        let want: Vec<f64> = (0..h.len())
            .map(|i| reference.total[i] - kinetic[i] - potential[i] + h[i])
            .collect();
        let two_electron: Vec<f64> = coulomb.iter().zip(exchange).map(|(j, k)| j + k).collect();

        let point = Point {
            molecule,
            basis,
            aux,
            fit,
            parts,
            c,
        };
        // From the SAD density, not the closed shell's.
        let guess = half_each(&sad(&point.basis, &point.molecule));
        let scf = point.solve(&point.parts.core_hamiltonian(), &guess);
        let got = point.gradient(&scf);
        let error = gap(&got.total, &want) / largest(&want);
        let part = gap(&got.terms[2], &two_electron) / largest(&two_electron);
        println!(
            "{name}: {error:.2e} of {:.3e}, the two-electron part {part:.2e} of {:.3e}",
            largest(&want),
            largest(&two_electron)
        );
        assert!(error <= SPIN_FREE_BAR, "{name}: {error:e}");
        assert!(part <= SPIN_FREE_BAR, "{name}, two-electron: {part:e}");
    }
}

#[test]
fn fractional_occupations_are_refused() {
    let molecule = molecules::load("water").unwrap().molecule;
    let point = Point::new(BasisName::CcPvdz, &molecule);
    let guess = half_each(&sad(&point.basis, &molecule));
    let mut scf = point.solve(&point.parts.core_hamiltonian(), &guess);
    scf.occupations[9] = 0.5;
    scf.occupations[10] = 0.5;
    let error = ghf_gradient(
        &molecule,
        &point.basis,
        &point.aux,
        &point.parts,
        point.c,
        &point.fit,
        &scf,
    )
    .unwrap_err();
    assert!(error.to_string().contains("0.5"), "{error}");
}

/// The note's bond lengths, no bar: `dE/dr` at three distances, each the
/// last ones' prediction of its zero, and the zero of the parabola through
/// them.
fn bond_length(name: &str) {
    let set = BasisName::X2cSvpAll2c;
    let table = molecules::load(name).unwrap().molecule;
    let [a, b] = [0, 1].map(|i| table.atoms()[i].position);
    let bond = [b.x - a.x, b.y - a.y, b.z - a.z];
    let r0 = bond.iter().map(|x| x * x).sum::<f64>().sqrt();
    let unit = bond.map(|x| x / r0);
    let at = |r: f64| (0..3).fold(table.clone(), |m, k| moved(&m, (1, k, (r - r0) * unit[k])));
    let mut h2e = None;
    let mut densities: Option<[Vec<c64>; 2]> = None;
    // (r, [dE/dr bare, screened]).
    let mut points: Vec<(f64, [f64; 2])> = Vec::new();
    let mut r = r0;
    while points.len() < 3 {
        let start = Instant::now();
        let point = Point::new(set, &at(r));
        let h2e = h2e.get_or_insert_with(|| point.screening(set));
        let guess = densities.take().unwrap_or_else(|| {
            let guess = half_each(&sad(&point.basis, &point.molecule));
            [guess.clone(), guess]
        });
        let solved = point.solve_both(h2e, [&guess[0], &guess[1]]);
        let built = start.elapsed();
        let slopes = solved.each_ref().map(|scf| {
            let g = point.gradient(scf).total;
            (0..3).map(|k| g[3 + k] * unit[k]).sum::<f64>()
        });
        println!(
            "{name} r {r:.6}  dE/dr {:+.6e} {:+.6e}  E {:.9} {:.9}  fit and SCFs {built:.0?}, \
             all {:.0?}",
            slopes[0],
            slopes[1],
            solved[0].energy,
            solved[1].energy,
            start.elapsed()
        );
        points.push((r, slopes));
        densities = Some(solved.map(|scf| scf.density));
        // A hydride's force constant, then the two points' own.
        let mean = |i: usize| 0.5 * (points[i].1[0] + points[i].1[1]);
        let k = if points.len() == 1 {
            0.2
        } else {
            (mean(1) - mean(0)) / (points[1].0 - points[0].0)
        };
        r -= mean(points.len() - 1) / k;
        // The third point is kept off the second, whose prediction it is.
        if points.len() == 2 && (r - points[1].0).abs() < 0.01 {
            r = points[1].0 + 0.01_f64.copysign(r - points[1].0);
        }
    }
    for (h, label) in HAMILTONIANS.into_iter().enumerate() {
        let [(x0, y0), (x1, y1), (x2, y2)] = [0, 1, 2].map(|i| (points[i].0, points[i].1[h]));
        let first = (y1 - y0) / (x1 - x0);
        let second = ((y2 - y1) / (x2 - x1) - first) / (x2 - x0);
        let slope = |x: f64| first + second * (2.0 * x - x0 - x1);
        let mut x = x2;
        for _ in 0..20 {
            x -= (y0 + (x - x0) * (first + second * (x - x1))) / slope(x);
        }
        println!(
            "{name} {label:8} r_e {x:.6} bohr, {:.5} angstrom  k {:.6} hartree/bohr²",
            x * 0.529_177_210_9,
            slope(x)
        );
    }
}

#[test]
#[ignore = "a measurement for the note, no bar"]
fn hi_bond_length() {
    bond_length("hi");
}

#[test]
#[ignore = "a measurement for the note, no bar"]
fn tlh_bond_length() {
    bond_length("tlh");
}
