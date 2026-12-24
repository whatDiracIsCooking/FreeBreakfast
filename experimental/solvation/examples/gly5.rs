//! gly5's solvated DF-RHF (#5910), cc-pVDZ over cc-pVDZ-JKFIT in water:
//! the walked integrals and the iterated charges, timed by part, against
//! `reference/scale.py`'s golden.
//!
//! ```bash
//! cargo run --locked --release --example gly5 -- cpcm 302
//! ```
//!
//! The arguments are the method (`cpcm` or `iefpcm`) and the points a
//! sphere (110, 194 or 302). An iteration's `jk` is the seconds between two
//! calls of the hook: the two-electron matrices and the loop's algebra.

use std::path::Path;
use std::time::Instant;

use fb_basis::molecule::nuclear_charge;
use fb_host_scf::cphf::dipole_matrices;
use fb_host_scf::rhf::{self, core_hamiltonian};
use fb_solvation::iterative;
use fb_solvation::matrices::Method;
use fb_solvation::reference;
use fb_solvation::scf::Iterated;
use fb_solvation::surface::{Options, Surface};

const EPSILON: f64 = 78.3553;
const BATCH: usize = 256;
const BAR: f64 = 1e-7;

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [key, count] = arguments.as_slice() else {
        panic!("a method, cpcm or iefpcm, and the points a sphere");
    };
    let method = match key.as_str() {
        "cpcm" => Method::CPcm,
        "iefpcm" => Method::IefPcm,
        other => panic!("no method {other}"),
    };
    let points_per_sphere = count.parse().expect("the points a sphere");

    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/gly5.xyz");
    let molecule = fb_io::xyz::read_xyz(&path, 0, 1).expect("the geometry reads");
    let place = |set: fb_basis::BasisStamp| {
        set.primitive_normalized()
            .place(&molecule)
            .expect("the set has every element")
    };
    let basis = place(fb_io::basis::resolve_basis("cc-pVDZ").expect("carried"));
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pVDZ-JKFIT").expect("carried"));
    let options = Options {
        points_per_sphere,
        ..Options::default()
    };
    let surface = Surface::new(&molecule, &options).expect("the cavity is built");
    println!(
        "gly5, {key}, {count} a sphere: {} points, {} threads",
        surface.len(),
        rayon::current_num_threads()
    );

    let start = Instant::now();
    let core = core_hamiltonian(&basis, &molecule);
    let krylov = iterative::Options::default();
    let mut term = Iterated::new(&molecule, &basis, &surface, method, EPSILON, krylov, BATCH);
    let mut turns = 0;
    let mut g = 0.0;
    let mut left = Instant::now();
    let mut totals = [0.0; 3];
    println!("build   jk, s  walk, s  solve, s  iterations             G");
    let mut hook = |d: &[f64]| {
        let jk = left.elapsed().as_secs_f64();
        let (f, energy, cost) = term.term(d).expect("the charges converge");
        turns += 1;
        // The first interval holds the fit and the guess.
        let note = if turns == 1 { " (with the fit)" } else { "" };
        if turns > 1 {
            for (total, s) in totals.iter_mut().zip([jk, cost.walk, cost.solve]) {
                *total += s;
            }
        }
        println!(
            "{turns:5} {jk:7.1} {:8.1} {:9.1}   {:3} {:3}  {energy:.9}{note}",
            cost.walk, cost.solve, cost.iterations[0], cost.iterations[1],
        );
        g = energy;
        left = Instant::now();
        (f, energy)
    };
    let options = rhf::Options::default();
    let scf = rhf::rhf(&molecule, &basis, &aux, &core, Some(&mut hook), &options)
        .expect("the SCF converges");
    let seconds = start.elapsed().as_secs_f64();

    let moments = dipole_matrices(&basis);
    let dipole = [0, 1, 2].map(|k| {
        let nuclei: f64 = molecule
            .atoms()
            .iter()
            .map(|a| f64::from(nuclear_charge(a)) * [a.position.x, a.position.y, a.position.z][k])
            .sum();
        let electrons: f64 = scf
            .density
            .iter()
            .zip(&moments[k])
            .map(|(d, m)| d * m)
            .sum();
        nuclei - electrons
    });
    let share = (totals[1] + totals[2]) / totals.iter().sum::<f64>();
    println!("{turns} builds in {seconds:.0} s; past the first, the solvent's share {share:.3}");
    println!(
        "E {:.10}  G {g:.10}  |μ| {:.6} a.u.",
        scf.energy,
        dipole.iter().map(|x| x * x).sum::<f64>().sqrt()
    );

    let golden = reference::read_json("scale/gly5.json").expect("the golden reads");
    let want = |what: &str| golden[key][count][what].as_f64().expect("a golden number");
    let errors = [
        (scf.energy - want("energy")).abs(),
        (g - want("solvation")).abs(),
    ];
    println!("against PySCF: ΔE {:.1e}  ΔG {:.1e}", errors[0], errors[1]);
    assert!(errors.iter().all(|e| *e <= BAR), "{errors:?} over {BAR:e}");
}
