//! `grid_ks_cubic_reference`: writes the references of the cubic
//! contraction, `∂³E/∂R³` with two directions, as differences of the
//! Hessian's products.
//!
//! `fb_host_scf::molecules`' water, formaldehyde and H2S in cc-pVDZ fitted
//! in cc-pVDZ-JKFIT. Under `lda,vwn`, `pbe,pbe` and B3LYP, [`rks`] on the
//! SSF grid of level 1 and [`hessian`], into `tests/data/ks_cubic.json`;
//! with no functional, [`rhf`] and [`rhf_hessian`] at the exchange fractions
//! 1, 0.2 and 0, into
//! `../host_scf/reference/data/rhf_cubic/<molecule>.json`.
//!
//! **The difference.** For each pair of seeded unit directions `(a, b)`
//!
//! ```text
//! D3E[a, b]_i = d/dt Σ_j H_ij(R + t a) b_j,
//! ```
//!
//! by the five-point rule at a small step, the SCF converged and the grid
//! rebuilt at every displaced geometry. Three measures of its error are kept
//! beside it: `error`, the largest element of its distance from the
//! three-point rule at the same step, refused over [`BAR`]; `step_error`,
//! from the five-point rule at twice the step, and `translation`, the
//! largest sum of its elements over the atoms, which is zero but for
//! rounding, both refused over [`ACCURACY`]. The first is the three-point
//! rule's own truncation, and cannot see rounding: both of its rules carry
//! the same two evaluations' over the same step.
//!
//! **The rounding, and the blocks left out.** A block of H on one nucleus
//! cancels one-electron terms of 1e5 hartree/bohr² (sulfur's) and is rounded
//! at 1e-10, 1e-6 of a difference at this step. H is translation invariant,
//! `Σ_B H_AB = 0`, so the product is taken as
//!
//! ```text
//! (H b)_A = Σ_{B ≠ A} H_AB (b_B − b_A),
//! ```
//!
//! which reads no such block. A block between two atoms is taken from the
//! lighter one's column, H being symmetric: a heavy nucleus' column comes of
//! its own potential's response, rounded at 1e-12. What is left is under
//! 1e-12.
//!
//! **The step** ([`Method::step`]) is 1e-4 bohr on a grid, where wider ones
//! meet its roughness: SSF's cell function has a jump in its fourth
//! derivative where it saturates, and on PBE's water a step of 1e-3 is off
//! by 9e-7. With no grid it is 3e-4, a third of the rounding and still under
//! [`BAR`] in the three-point rule's truncation.
//!
//! The run is release only: `cargo run --release --bin grid_ks_cubic_reference`

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use fb_basis::molecule::Molecule;
use fb_core::error_handling::{Error, Result};
use fb_core::types::Double3;
use fb_grid::ks_scf::{HessianOptions, hessian, rks};
use fb_grid::xc::Functional;
use fb_host_scf::cphf;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::{Options, core_hamiltonian, rhf};
use fb_host_scf::rhf_hessian::rhf_hessian;

mod lattice;
use lattice::Stream;

/// One pair of directions each: `Stream(seed)` draws `a`, then `b`.
const SEEDS: [u64; 2] = [6515, 6516];
/// The bar on the three- against the five-point difference, and the bar the
/// cubics are held to, hartree/bohr³.
const BAR: f64 = 1e-7;
/// The bar on the measures of a difference's own error, a fifth of it.
const ACCURACY: f64 = 2e-8;
/// The grid level.
const LEVEL: usize = 1;
/// The SCF's commutator, and the response's residual.
const TOLERANCE: f64 = 1e-12;
const FUNCTIONALS: [(&str, Functional); 3] = [
    ("lda_vwn", Functional::SlaterVwn5),
    ("pbe", Functional::Pbe),
    ("b3lyp", Functional::B3lyp),
];
/// The exchange fractions of the runs with no functional.
const FRACTIONS: [f64; 3] = [1.0, 0.2, 0.0];

/// What the energy is of.
#[derive(Clone, Copy)]
enum Method {
    KohnSham(Functional),
    Exchange(f64),
}

impl Method {
    /// The five-point rule's step along `a`, bohr (module doc).
    const fn step(self) -> f64 {
        match self {
            Method::KohnSham(_) => 1e-4,
            Method::Exchange(_) => 3e-4,
        }
    }
}

/// `test` with every coordinate moved by `t` times `direction`'s.
fn displaced(test: &TestMolecule, direction: &[f64], t: f64) -> TestMolecule {
    let mut atoms = test.molecule.atoms().to_vec();
    for (atom, d) in atoms.iter_mut().zip(direction.as_chunks::<3>().0) {
        let r = atom.position;
        atom.position = Double3 {
            x: r.x + t * d[0],
            y: r.y + t * d[1],
            z: r.z + t * d[2],
        };
    }
    let (charge, multiplicity) = (test.molecule.charge(), test.molecule.multiplicity());
    TestMolecule {
        molecule: Molecule::new(atoms, charge, multiplicity),
        ..test.clone()
    }
}

/// The nuclear Hessian of `test`'s converged energy, `3N × 3N`.
fn converged_hessian(test: &TestMolecule, method: Method) -> Result<Vec<f64>> {
    let (molecule, basis, aux) = (&test.molecule, test.basis()?, test.aux()?);
    let options = Options {
        tolerance: TOLERANCE,
        ..Options::default()
    };
    let response = cphf::Options {
        tolerance: TOLERANCE,
        ..cphf::Options::default()
    };
    match method {
        Method::KohnSham(functional) => {
            let at = rks(molecule, &basis, &aux, LEVEL, functional, &options)?;
            let options = HessianOptions {
                response,
                ..HessianOptions::default()
            };
            Ok(hessian(&at, &options)?.total)
        }
        Method::Exchange(exchange) => {
            let core = core_hamiltonian(&basis, molecule);
            let options = Options {
                exchange,
                ..options
            };
            let scf = rhf(molecule, &basis, &aux, &core, None, &options)?;
            Ok(rhf_hessian(molecule, &basis, &aux, &scf, None, &response)?.total)
        }
    }
}

/// A pair's directions, its difference and that one's error (module doc).
struct Pair {
    seed: u64,
    a: Vec<f64>,
    b: Vec<f64>,
    difference: Vec<f64>,
    error: f64,
    step_error: f64,
    translation: f64,
}

impl Pair {
    fn new(test: &TestMolecule, method: Method, seed: u64) -> Result<Self> {
        let n3 = 3 * test.molecule.atoms().len();
        let mut stream = Stream(seed);
        let (a, b) = (stream.direction(n3), stream.direction(n3));
        let (step, atoms) = (method.step(), test.molecule.atoms());
        let charge = |i: usize| atoms[i / 3].element.z();
        // Row i on its atom A: Σ_j H_ij (b_j − b_A), b_A's element along j's
        // axis, H_ij from the lighter atom's column (module doc).
        let product = |multiple: f64| -> Result<Vec<f64>> {
            let h = converged_hessian(&displaced(test, &a, multiple * step), method)?;
            let element = |i: usize, j: usize| {
                let (row, column) = if charge(j) > charge(i) {
                    (j, i)
                } else {
                    (i, j)
                };
                h[row * n3 + column]
            };
            let row = |i: usize| -> f64 {
                let own = &b[i / 3 * 3..][..3];
                (0..n3).map(|j| element(i, j) * (b[j] - own[j % 3])).sum()
            };
            Ok((0..n3).map(row).collect())
        };
        let half = |multiple: f64| -> Result<Vec<f64>> {
            let (plus, minus) = (product(multiple)?, product(-multiple)?);
            let slope = |(p, m)| (p - m) / (2.0 * multiple * step);
            Ok(plus.iter().zip(&minus).map(slope).collect())
        };
        // The three-point rules at one, two and four steps.
        let [one, two, four] = [half(1.0)?, half(2.0)?, half(4.0)?];
        let five = |near: &[f64], far: &[f64]| -> Vec<f64> {
            (near.iter().zip(far))
                .map(|(n, f)| (4.0 * n - f) / 3.0)
                .collect()
        };
        let distance = |x: &[f64], y: &[f64]| {
            (x.iter().zip(y)).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
        };
        let difference = five(&one, &two);
        let error = distance(&difference, &one);
        let step_error = distance(&difference, &five(&two, &four));
        let translation = (0..3)
            .map(|k| difference.iter().skip(k).step_by(3).sum::<f64>().abs())
            .fold(0.0, f64::max);
        if error > BAR || step_error.max(translation) > ACCURACY {
            return Err(Error::numerical(format!(
                "{} seed {seed}: the difference is off by {error:e}, {step_error:e} and \
                 {translation:e}",
                test.name
            )));
        }
        Ok(Pair {
            seed,
            a,
            b,
            difference,
            error,
            step_error,
            translation,
        })
    }

    fn json(&self) -> String {
        format!(
            "{{\"seed\": {}, \"a\": {:?}, \"b\": {:?}, \"difference\": {:?}, \"error\": {:?}, \
             \"step_error\": {:?}, \"translation\": {:?}}}",
            self.seed,
            self.a,
            self.b,
            self.difference,
            self.error,
            self.step_error,
            self.translation
        )
    }
}

/// The JSON of every seed's pair, each with a line printed.
fn pairs(test: &TestMolecule, label: &str, method: Method) -> Result<String> {
    let mut rows = Vec::new();
    for seed in SEEDS {
        let start = Instant::now();
        let pair = Pair::new(test, method, seed)?;
        println!(
            "{:12} {label:8} seed {seed}: |D3E[a, b]|∞ {:.3}, error {:.1e}, step error {:.1e}, \
             sum {:.1e}, {:.1} s",
            test.name,
            pair.difference.iter().fold(0.0_f64, |m, x| m.max(x.abs())),
            pair.error,
            pair.step_error,
            pair.translation,
            start.elapsed().as_secs_f64()
        );
        rows.push(format!("        {}", pair.json()));
    }
    Ok(rows.join(",\n"))
}

/// What both files' headers say of their differences.
fn rule(step: f64) -> String {
    format!(
        "  \"step\": {step:?},\n  \"seeds\": {SEEDS:?},\n  \"bar\": {BAR:?},\n  \"accuracy\": {ACCURACY:?},\n"
    )
}

fn write(path: &Path, text: &str) -> Result<()> {
    let bad = |e| Error::io(format!("cannot write '{}': {e}", path.display()));
    if let Some(directory) = path.parent() {
        std::fs::create_dir_all(directory).map_err(bad)?;
    }
    std::fs::write(path, text).map_err(bad)
}

fn run() -> Result<()> {
    let start = Instant::now();
    let tests = molecules::all()?;
    for test in &tests {
        let mut rows = Vec::new();
        for x in FRACTIONS {
            let pairs = pairs(test, &format!("x = {x}"), Method::Exchange(x))?;
            rows.push(format!(
                "    {{\"exchange\": {x:?}, \"pairs\": [\n{pairs}\n    ]}}"
            ));
        }
        let rows = rows.join(",\n");
        let text = format!(
            "{{\n{}  \"fractions\": [\n{rows}\n  ]\n}}\n",
            rule(Method::Exchange(1.0).step())
        );
        let path = molecules::reference_dir().join(format!("rhf_cubic/{}.json", test.name));
        write(&path, &text)?;
    }
    let mut cases = Vec::new();
    for test in &tests {
        let mut rows = Vec::new();
        for (key, functional) in FUNCTIONALS {
            let pairs = pairs(test, key, Method::KohnSham(functional))?;
            rows.push(format!(
                "      {{\"functional\": \"{key}\", \"pairs\": [\n{pairs}\n      ]}}"
            ));
        }
        cases.push(format!(
            "    {{\"name\": \"{}\", \"cubics\": [\n{}\n    ]}}",
            test.name,
            rows.join(",\n")
        ));
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/ks_cubic.json");
    let cases = cases.join(",\n");
    write(
        &path,
        &format!(
            "{{\n{}  \"level\": {LEVEL},\n  \"cases\": [\n{cases}\n  ]\n}}\n",
            rule(Method::KohnSham(Functional::Pbe).step())
        ),
    )?;
    println!("The run took {:.0} s", start.elapsed().as_secs_f64());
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
