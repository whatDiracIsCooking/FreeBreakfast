//! Ethylene beside the seam: the state overlap of two points with orbitals
//! where they are, following the nuclei, and the latter's polar factor, as
//! the two points' Gaussians part (README, "Orbitals that follow the
//! nuclei"). With `rotation` instead what a rotation of the molecule does to
//! the followed overlap, and all three along ethylene's torsion (README, "A
//! rotation, and a torsion").
//!
//! `cargo run --release --locked --bin follow [threads] [rotation]`, threads 2
//! by default.

use std::error::Error;
use std::process::ExitCode;

use fb_aims::gaussian::{Gaussian, Pair};
use fb_aims::initial::Widths;
use fb_aims_pyscf::electronic::SaCasscf;
use fb_aims_pyscf::trajectory::{advance, begin, momentum};
use fb_aims_pyscf::{
    Converged, Frame, Overlap, Problem, Pyscf, Settings, Want, ethylene, hessian, spawning,
};

/// The Gaussians' overlaps tabulated.
const CHI: [f64; 8] = [0.99, 0.9, 0.7, 0.5, 0.3, 0.1, 0.03, 0.01];
/// The seeded directions, each coordinate drawn in units of its Gaussian's
/// width.
const SEEDS: [u64; 3] = [6226, 6227, 6228];
/// The seed of the axes the molecule is turned about.
const TURNED: u64 = 6836;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (threads, rotation) = match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        [] => (Some(2), false),
        ["rotation"] => (Some(2), true),
        [n] => (n.parse().ok(), false),
        [n, "rotation"] => (n.parse().ok(), true),
        _ => (None, false),
    };
    let Some(threads) = threads.filter(|&n: &usize| n > 0) else {
        eprintln!("usage: follow [threads] [rotation]");
        return ExitCode::FAILURE;
    };
    let made = if rotation {
        turned(threads)
    } else {
        parting(threads)
    };
    match made {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("follow: {err}");
            ExitCode::FAILURE
        }
    }
}

fn parting(threads: usize) -> Result<(), Box<dyn Error>> {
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
        header("S^χ");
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

/// Two points of README's "One TBF" run (S1, dt = 10, seed 5189), t = 50 and
/// 100: their followed overlap with both turned alike, and the first beside
/// itself turned; then a torsion of ethylene from planarity.
fn turned(threads: usize) -> Result<(), Box<dyn Error>> {
    let problem = ethylene::problem();
    let settings = Settings {
        threads,
        ..Settings::default()
    };
    let pyscf = Pyscf::new()?;
    let atoms = hessian::masses(&pyscf, &problem.symbols)?;
    let masses = fb_aims_pyscf::trajectory::per_coordinate(&atoms);
    let widths = Widths::default().per_coordinate(&problem.symbols)?;
    let p = momentum(&masses, 0.01, 5189);
    let mut backend = SaCasscf::new(pyscf, problem.clone(), settings.clone());
    let gaussian = Gaussian::new(hessian::ethylene_s0(), p, 0.0, widths);
    let (mut tbf, _) = begin(&mut backend, gaussian, 1, &masses)?;
    let mut points = Vec::new();
    for step in 1..=10 {
        advance(&mut backend, &mut tbf, 10.0)?;
        if step % 5 == 0 {
            points.push(tbf.carried().clone());
        }
    }
    let [a, b] = &points[..] else { unreachable!() };
    let pyscf = backend.pyscf();
    let solved = |x: &[f64], from: Option<&Converged>| {
        let made = pyscf.evaluate(&problem, &settings, x, &Want::default(), from);
        made.map(|p| p.converged)
    };
    let of = |a: &Converged, b: &Converged| followed(pyscf, &problem, a, b);

    println!("one TBF at t = 50 and 100, the turned points solved cold; |change| the largest");
    let axis = ethylene::direction(TURNED);
    let still = of(a, b)?;
    for degrees in [1.0, 5.0, 20.0, 137.0] {
        let turn = |p: &Converged| ethylene::turned(&p.geometry, &axis[..3], degrees);
        let (ta, tb) = (solved(&turn(a), None)?, solved(&turn(b), None)?);
        println!(
            "{degrees:>5}°: both turned, |change| {:.2e}; the first beside itself turned, |O − 1| {:.2e}",
            apart(of(&ta, &tb)?, still),
            apart(of(a, &ta)?, [1.0, 0.0, 0.0, 1.0]),
        );
    }

    println!("the torsion from 0°, each point warm from the last");
    header("angle");
    let flat = solved(&ethylene::geometry(), None)?;
    let mut from = flat.clone();
    for degrees in (0..=90).step_by(10).map(f64::from) {
        from = solved(&ethylene::twisted(degrees, 0, 0.0), Some(&from))?;
        let moved = from.geometry.iter().zip(&flat.geometry);
        let moved: Vec<f64> = moved.map(|(x, y)| x - y).collect();
        let between = |frame| pyscf.between(&problem, frame, &flat, &from);
        let (raw, followed) = (between(Frame::Space)?, between(Frame::Follow)?);
        line(degrees, norm(&moved), &raw, &followed);
    }
    Ok(())
}

fn followed(
    pyscf: &Pyscf,
    problem: &Problem,
    a: &Converged,
    b: &Converged,
) -> Result<[f64; 4], Box<dyn Error>> {
    let made = pyscf.between(problem, Frame::Follow, a, b)?;
    Ok(made.states.data[..].try_into()?)
}

/// The largest element of `o − p` at the signs of the states that make it
/// least: each point's are PySCF's.
fn apart(o: [f64; 4], p: [f64; 4]) -> f64 {
    (0..8)
        .map(|signs| {
            let sign = |bit: usize| if signs >> bit & 1 == 0 { 1.0 } else { -1.0 };
            let (row, col) = ([1.0, sign(0)], [sign(1), sign(2)]);
            (0..4)
                .map(|k| (row[k / 2] * col[k % 2] * o[k] - p[k]).abs())
                .fold(0.0, f64::max)
        })
        .fold(f64::INFINITY, f64::min)
}

fn header(first: &str) {
    println!(
        "{first:>6} {:>7}  {:>13}  {:>13}  {:>27}  {:>13}  {:>9}",
        "δ/bohr", "raw σ", "followed σ", "|O| 00 01 10 11", "|P| 00 01", "max|O−P|"
    );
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
