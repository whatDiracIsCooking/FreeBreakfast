//! Ethylene beside the seam: the state overlap of two points with orbitals
//! where they are, following the nuclei, and the latter's polar factor, as
//! the two points' Gaussians part (README, "Orbitals that follow the
//! nuclei").
//!
//! `cargo run --release --locked --bin follow [threads]`, threads 2 by default.

use std::error::Error;
use std::process::ExitCode;

use fb_aims::gaussian::{Gaussian, Pair};
use fb_aims::initial::Widths;
use fb_aims_pyscf::{Frame, Overlap, Pyscf, Settings, Want, ethylene, hessian, spawning};

/// The Gaussians' overlaps tabulated.
const CHI: [f64; 8] = [0.99, 0.9, 0.7, 0.5, 0.3, 0.1, 0.03, 0.01];
/// The seeded directions, each coordinate drawn in units of its Gaussian's
/// width.
const SEEDS: [u64; 3] = [6226, 6227, 6228];

fn main() -> ExitCode {
    let threads = match std::env::args().nth(1).map(|a| a.parse::<usize>()) {
        None => 2,
        Some(Ok(n)) if n > 0 => n,
        Some(_) => {
            eprintln!("usage: follow [threads]");
            return ExitCode::FAILURE;
        }
    };
    match run(threads) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("follow: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(threads: usize) -> Result<(), Box<dyn Error>> {
    let pyscf = Pyscf::new()?;
    let problem = ethylene::problem();
    let settings = Settings {
        threads,
        ..Settings::default()
    };
    let masses: Vec<f64> = hessian::masses(&pyscf, &problem.symbols)?
        .into_iter()
        .flat_map(|m| [m; 3])
        .collect();
    let widths = Widths::default().per_coordinate(&problem.symbols)?;
    let (x, p) = spawning::beside_seam(&masses);
    let start = pyscf.evaluate(&problem, &settings, &x, &Want::default(), None)?;

    let velocity: Vec<f64> = p.iter().zip(&masses).map(|(p, m)| p / m).collect();
    let mut directions = vec![("the start's velocity".to_owned(), velocity)];
    for seed in SEEDS {
        let v = ethylene::direction(seed);
        let v = v.iter().zip(&widths).map(|(v, a)| v / a.sqrt()).collect();
        directions.push((format!("seed {seed}"), v));
    }
    println!(
        "ethylene SA-2-CASSCF(2,2)/6-31G* beside the seam; σ: singular values; O followed, P its polar factor"
    );
    for (name, v) in directions {
        println!("{name}");
        println!(
            "{:>6} {:>7}  {:>13}  {:>13}  {:>27}  {:>13}  {:>9}",
            "S^χ", "δ/bohr", "raw σ", "followed σ", "|O| 00 01 10 11", "|P| 00 01", "max|O−P|"
        );
        // S^χ = exp(−½ Σ α δ²) at one momentum.
        let decay: f64 = v.iter().zip(&widths).map(|(v, a)| 0.5 * a * v * v).sum();
        let gaussian = |x: &[f64]| Gaussian::new(x.to_vec(), p.clone(), 0.0, widths.clone());
        let mut from = start.converged.clone();
        for chi in CHI {
            let step = (-chi.ln() / decay).sqrt();
            let y: Vec<f64> = x.iter().zip(&v).map(|(x, v)| x + step * v).collect();
            let (a, b) = (gaussian(&x), gaussian(&y));
            assert!((Pair::new(&a, &b).overlap().norm() - chi).abs() < 1e-12);
            let made = pyscf.evaluate(&problem, &settings, &y, &Want::default(), Some(&from))?;
            from = made.converged;
            let between = |frame| pyscf.between(&problem, frame, &start.converged, &from);
            let (raw, followed) = (between(Frame::Space)?, between(Frame::Follow)?);
            line(chi, step * norm(&v), &raw, &followed);
        }
    }
    Ok(())
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// The orthogonal matrix nearest a 2 × 2 one: a rotation, or a reflection
/// where the determinant is negative (the states' signs are PySCF's).
fn polar([a, b, c, d]: [f64; 4]) -> [f64; 4] {
    let s = (a * d - b * c).signum();
    let (x, y) = (a + s * d, b - s * c);
    let r = x.hypot(y);
    [x / r, y / r, -s * y / r, s * x / r]
}

fn line(chi: f64, distance: f64, raw: &Overlap, followed: &Overlap) {
    let o: [f64; 4] = followed.states.data[..].try_into().expect("two states");
    let p = polar(o);
    let off = o.iter().zip(p).map(|(o, p)| (o - p).abs());
    println!(
        "{chi:>6} {distance:>7.3}  {:.4} {:.4}  {:.4} {:.4}  {:.4} {:.4} {:.4} {:.4}  {:.4} {:.4}  {:>9.4}",
        raw.singular[0],
        raw.singular[1],
        followed.singular[0],
        followed.singular[1],
        o[0].abs(),
        o[1].abs(),
        o[2].abs(),
        o[3].abs(),
        p[0].abs(),
        p[1].abs(),
        off.fold(0.0, f64::max)
    );
}
