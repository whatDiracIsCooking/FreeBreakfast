//! `grid_ks_hessians`: what the grid's response is worth in a nuclear
//! Hessian and its harmonic frequencies, printed as Markdown tables.
//!
//! `fb_host_scf::molecules`' water, formaldehyde and H2S, `lda,vwn`,
//! `pbe,pbe` and B3LYP, in cc-pVDZ fitted in cc-pVDZ-JKFIT on the SSF grids
//! of levels 1 and 3: [`hessian`] with the grid moving with the nuclei and
//! with it held, both at one SCF ([`rks`] to 1e-10) and one geometry, the
//! molecule's fixed one. The argument `open` takes triplet methylene and the
//! NH2 radical instead, by [`uks`] and [`uks_scf::hessian`].
//!
//! **The frequencies** ([`frequencies`]) are the tree's analysis
//! (`fb_recipes::harmonic`, a device module): the Hessian weighted by the
//! most abundant isotopes' masses, translations and rotations projected out
//! of both sides, each eigenvalue λ left as `sign(λ) √|λ|` in cm⁻¹, so an
//! imaginary frequency is negative. The geometries are not stationary points,
//! so these are the curvatures at a point, not a molecule's harmonic
//! spectrum; the difference between two Hessians at that point is what is
//! read. The projection removes a held grid's failure to be translation
//! invariant, so that is printed apart, the largest sum of a row over the
//! atoms, beside the largest component of the gradient.
//!
//! `cargo run --release --bin grid_ks_hessians`, and with `-- open`

use std::process::ExitCode;
use std::time::Instant;

use fb_basis::molecule::Molecule;
use fb_core::constants::{ELECTRON_MASSES_PER_DALTON, ISOTOPE_MASSES, WAVENUMBERS_PER_HARTREE};
use fb_core::error_handling::{Error, Result};
use fb_grid::ks_hessian::GridResponse;
use fb_grid::ks_scf::{HessianOptions, gradient, hessian, rks};
use fb_grid::uks_scf::{self, uks};
use fb_grid::xc::Functional;
use fb_host_scf::linalg::eigh;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::Options;

const FUNCTIONALS: [(&str, Functional); 3] = [
    ("`lda,vwn`", Functional::SlaterVwn5),
    ("`pbe,pbe`", Functional::Pbe),
    ("B3LYP", Functional::B3lyp),
];
const LEVELS: [usize; 2] = [1, 3];

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// The rigid motions' orthonormal basis in mass-weighted coordinates: three
/// translations, then the rotations about the centre of mass, by modified
/// Gram-Schmidt, a rotation of no length (a linear molecule's) dropped.
fn rigid(molecule: &Molecule, masses: &[f64]) -> Vec<Vec<f64>> {
    let positions: Vec<[f64; 3]> = (molecule.atoms().iter())
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect();
    let total: f64 = masses.iter().sum();
    let centre = [0, 1, 2].map(|k| {
        let moment = positions.iter().zip(masses).map(|(r, m)| m * r[k]);
        moment.sum::<f64>() / total
    });
    let second: f64 = (positions.iter().zip(masses))
        .map(|(r, m)| m * (0..3).map(|k| (r[k] - centre[k]).powi(2)).sum::<f64>())
        .sum();
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for motion in 0..6 {
        let k = motion % 3;
        let mut v: Vec<f64> = (positions.iter().zip(masses))
            .flat_map(|(r, m)| {
                let mut step = [0.0; 3];
                if motion < 3 {
                    step[k] = 1.0;
                } else {
                    // e_k × (r − the centre).
                    let (i, j) = ((k + 1) % 3, (k + 2) % 3);
                    step[i] = centre[j] - r[j];
                    step[j] = r[i] - centre[i];
                }
                step.map(|x| m.sqrt() * x)
            })
            .collect();
        for q in &basis {
            let overlap = dot(q, &v);
            v.iter_mut().zip(q).for_each(|(v, q)| *v -= overlap * q);
        }
        let square = dot(&v, &v);
        if motion < 3 || square > 1e-8 * second {
            v.iter_mut().for_each(|x| *x /= square.sqrt());
            basis.push(v);
        }
    }
    basis
}

/// The harmonic frequencies of `h` (`3N × 3N`, hartree/bohr²) in cm⁻¹,
/// ascending, translations and rotations left out.
fn frequencies(molecule: &Molecule, h: &[f64]) -> Result<Vec<f64>> {
    /// Where the projected motions' eigenvalues go, hartree/(bohr² Da): far
    /// over any vibration's, so that the last ones are theirs.
    const FAR: f64 = 1e3;
    let masses: Vec<f64> = (molecule.atoms().iter())
        .map(|a| ISOTOPE_MASSES[usize::from(a.element.z())])
        .collect();
    let n = 3 * masses.len();
    let mut weighted: Vec<f64> = (0..n * n)
        .map(|at| {
            let (i, j) = (at / n, at % n);
            0.5 * (h[at] + h[j * n + i]) / (masses[i / 3] * masses[j / 3]).sqrt()
        })
        .collect();
    // (1 − q qᵀ) H (1 − q qᵀ) + FAR q qᵀ, one motion q at a time.
    let motions = rigid(molecule, &masses);
    for q in &motions {
        let hq: Vec<f64> = weighted.chunks_exact(n).map(|row| dot(row, q)).collect();
        let qhq = dot(&hq, q);
        for i in 0..n {
            for j in 0..n {
                weighted[i * n + j] += (qhq + FAR) * q[i] * q[j] - q[i] * hq[j] - hq[i] * q[j];
            }
        }
    }
    let (values, _) = eigh(&weighted, n)?;
    let wavenumber = |l: &f64| {
        l.signum() * (l.abs() / ELECTRON_MASSES_PER_DALTON).sqrt() * WAVENUMBERS_PER_HARTREE
    };
    let vibrations = &values[..n - motions.len()];
    Ok(vibrations.iter().map(wavenumber).collect())
}

/// `x`, each to 0.1, `sign` with a plus.
fn list(x: &[f64], sign: bool) -> String {
    let one = |x: &f64| {
        if sign {
            format!("{x:+.1}")
        } else {
            format!("{x:.1}")
        }
    };
    x.iter().map(one).collect::<Vec<_>>().join(", ")
}

/// `test`'s gradient, its Hessian, and its Hessian on a held grid, at one SCF.
type Curvature = fn(&TestMolecule, Functional, usize) -> Result<[Vec<f64>; 3]>;

fn options() -> Options {
    Options {
        tolerance: 1e-10,
        ..Options::default()
    }
}

/// The two Hessians' options, the whole response's first.
fn responses() -> [HessianOptions; 2] {
    [GridResponse::Full, GridResponse::Fixed].map(|grid| HessianOptions {
        grid,
        ..HessianOptions::default()
    })
}

fn closed(test: &TestMolecule, functional: Functional, level: usize) -> Result<[Vec<f64>; 3]> {
    let (basis, aux) = (test.basis()?, test.aux()?);
    let at = rks(&test.molecule, &basis, &aux, level, functional, &options())?;
    let [full, held] = responses().map(|options| hessian(&at, &options).map(|h| h.total));
    Ok([gradient(&at)?.total, full?, held?])
}

fn open(test: &TestMolecule, functional: Functional, level: usize) -> Result<[Vec<f64>; 3]> {
    let (basis, aux) = (test.basis()?, test.aux()?);
    let at = uks(&test.molecule, &basis, &aux, level, functional, &options())?;
    let [full, held] = responses().map(|options| uks_scf::hessian(&at, &options).map(|h| h.total));
    Ok([uks_scf::gradient(&at)?.total, full?, held?])
}

/// `test` under one functional at one level: its rows of the two tables, and
/// its frequencies with the whole response.
fn rows(
    test: &TestMolecule,
    (label, functional): (&str, Functional),
    level: usize,
    curvature: Curvature,
) -> Result<([String; 2], Vec<f64>)> {
    let [slope, full, held] = curvature(test, functional, level)?;
    let n = slope.len();
    // The sum over the atoms of one column's elements along one axis.
    let sums = |h: &[f64]| {
        largest((0..3 * n).map(|at| {
            let (k, j) = (at / n, at % n);
            (k..n).step_by(3).map(|i| h[i * n + j]).sum::<f64>()
        }))
    };
    let missing = largest(full.iter().zip(&held).map(|(a, b)| a - b));
    let with = frequencies(&test.molecule, &full)?;
    let without = frequencies(&test.molecule, &held)?;
    let shift: Vec<f64> = without.iter().zip(&with).map(|(a, b)| a - b).collect();
    let head = format!("| {} | {label} | {level} |", test.name);
    let elements = format!(
        "{head} {:.4} | {:.4} | {missing:.1e} | {:.1e} | {:.1e} |",
        largest(slope),
        largest(full.iter().copied()),
        sums(&full),
        sums(&held)
    );
    let spectrum = format!("{head} {} | {} |", list(&with, false), list(&shift, true));
    Ok(([elements, spectrum], with))
}

fn run() -> Result<()> {
    let start = Instant::now();
    let (molecules, curvature) = match std::env::args().nth(1).as_deref() {
        None => (molecules::all()?, closed as Curvature),
        Some("open") => {
            let radicals = ["methylene", "nh2"].map(molecules::load);
            (radicals.into_iter().collect::<Result<_>>()?, open as _)
        }
        Some(_) => return Err(Error::config("the argument is `open`".to_owned())),
    };
    let (mut tables, mut levels) = (Vec::new(), Vec::new());
    for test in molecules {
        for functional in FUNCTIONALS {
            let mut spectra = Vec::new();
            for level in LEVELS {
                let (row, spectrum) = rows(&test, functional, level, curvature)?;
                tables.push(row);
                spectra.push(spectrum);
            }
            let moved = largest(spectra[0].iter().zip(&spectra[1]).map(|(a, b)| a - b));
            levels.push(format!("| {} | {} | {moved:.1} |", test.name, functional.0));
        }
    }
    println!("The Hessian, hartree/bohr² (the gradient hartree/bohr):\n");
    println!(
        "| molecule | functional | level | gradient | largest element | what a held grid leaves \
         out | row sums | row sums, held |"
    );
    println!("|---|---|---:|---:|---:|---:|---:|---:|");
    tables.iter().for_each(|[row, _]| println!("{row}"));
    println!("\nThe harmonic frequencies, cm⁻¹:\n");
    println!("| molecule | functional | level | the grid's whole response | held grid, less it |");
    println!("|---|---|---:|---|---|");
    tables.iter().for_each(|[_, row]| println!("{row}"));
    println!("\nThe largest change of a frequency from level 1 to 3, whole response, cm⁻¹:\n");
    println!("| molecule | functional | change |");
    println!("|---|---|---:|");
    levels.iter().for_each(|row| println!("{row}"));
    println!("\nThe run took {:.0} s", start.elapsed().as_secs_f64());
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
