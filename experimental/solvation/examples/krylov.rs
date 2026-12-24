//! The matrix-free products and the iterative solves timed at molecule
//! scale (#5905, #5906): the numbers of the README's `matrix_free` and
//! `iterative`.
//!
//! ```bash
//! cargo run --locked --release --example krylov -- gly5 [--stored] [--cold]
//! ```
//!
//! The argument names a `tests/data/*.xyz` of the tree. The potential is
//! the nuclei's, the solvent water. `--stored` also builds `Matrices` and
//! factors K, four and more `n × n` arrays; `--cold` runs each method's
//! `solve` from zero and no other solve.

use std::path::Path;
use std::time::Instant;

use fb_solvation::esp::nuclear;
use fb_solvation::iterative::{Options, Solver};
use fb_solvation::matrices::{self, Matrices, Method};
use fb_solvation::matrix_free::Operator;
use fb_solvation::surface::{self, Surface};

const EPSILON: f64 = 78.3553;

fn timed<T>(what: &str, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let out = f();
    println!("  {what:32} {:8.2} s", start.elapsed().as_secs_f64());
    out
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let stored = arguments.iter().any(|a| a == "--stored");
    let cold_only = arguments.iter().any(|a| a == "--cold");
    let name = arguments
        .iter()
        .find(|a| !a.starts_with("--"))
        .expect("a molecule of tests/data, gly5 say");
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../tests/data/{name}.xyz"));
    let molecule = fb_io::xyz::read_xyz(&path, 0, 1).expect("the geometry reads");
    let surface =
        Surface::new(&molecule, &surface::Options::default()).expect("the cavity is built");
    let v = nuclear(&molecule, &surface);
    println!(
        "{name}: {} points, {} threads",
        surface.len(),
        rayon::current_num_threads()
    );
    let stored = stored.then(|| timed("Matrices::new", || Matrices::new(&surface)));
    for method in [Method::CPcm, Method::IefPcm, Method::SsVPe] {
        println!("{method:?}");
        let operator = Operator::new(&surface, method, EPSILON);
        timed("K x", || operator.k(&v));
        let solver = timed("Solver::new (the diagonal)", || {
            Solver::new(operator, Options::default())
        });
        let cold = timed("solve", || solver.solve(&v, None).expect("it converges"));
        println!("    {} iterations", cold.iterations);
        if cold_only {
            continue;
        }
        // Each charge off by 1e-3 of itself, in alternate signs: rough over
        // the surface, where an SCF's change is smooth.
        let near: Vec<f64> = cold
            .x
            .iter()
            .enumerate()
            .map(|(p, q)| q * if p % 2 == 0 { 1.001 } else { 0.999 })
            .collect();
        let warm = timed("solve, from 1e-3 away", || {
            solver.solve(&v, Some(&near)).expect("it converges")
        });
        println!("    {} iterations", warm.iterations);
        if method.has_double_layer() {
            let t = timed("solve_transpose", || {
                solver.solve_transpose(&v, None).expect("it converges")
            });
            println!("    {} iterations", t.p.iterations);
        }
        if let Some(m) = &stored {
            let lu = timed("matrices::Solver::new (K, the LU)", || {
                matrices::Solver::new(m, method, EPSILON)
            });
            timed("matrices::Solver::solve", || lu.solve(&v));
        }
    }
}
