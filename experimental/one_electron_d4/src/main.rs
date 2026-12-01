//! `one-electron-d4 XYZ BASIS [THREADS...]`: each tensor's fourth
//! nuclear derivative over a molecule, contracted with a fixed symmetric
//! matrix, and its best time on each thread count (1 and 8 by default).
//! The dipole and quadrupole are about the origin.

use std::path::Path;
use std::time::{Duration, Instant};

use fb_integrals_host::v_potential_en::point_charges;
use fb_one_electron_d4 as d4;

/// The best of `runs` timings of `f`.
fn best(runs: usize, mut f: impl FnMut()) -> Duration {
    (0..runs)
        .map(|_| {
            let start = Instant::now();
            f();
            start.elapsed()
        })
        .min()
        .expect("at least one run")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert!(
        args.len() >= 3,
        "usage: one-electron-d4 XYZ BASIS [THREADS...]"
    );
    let molecule = fb_io::xyz::read_xyz(Path::new(&args[1]), 0, 1).expect("the XYZ file reads");
    let basis = fb_io::basis::resolve_basis(&args[2])
        .expect("a carried basis")
        .primitive_normalized()
        .place(&molecule)
        .expect("the basis covers the molecule");
    let charges = point_charges(&molecule);
    let threads: Vec<usize> = if args.len() > 3 {
        args[3..]
            .iter()
            .map(|t| t.parse().expect("a thread count"))
            .collect()
    } else {
        vec![1, 8]
    };
    let n = basis.nao_sphe() as usize;
    let mut d = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            d[i + n * j] = 1.0 / (i + j + 1) as f64;
        }
    }
    let origin = [0.0; 3];
    println!(
        "{} in {}: {} atoms, nao {n}",
        args[1],
        args[2],
        charges.len()
    );
    println!("| threads | d⁴S | d⁴T | d⁴V | d⁴μ | d⁴Q |");
    println!("|---|---|---|---|---|---|");
    for &count in &threads {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(count)
            .build()
            .expect("a rayon pool");
        pool.install(|| {
            let runs = 3;
            let ms = |t: Duration| format!("{:.1} ms", t.as_secs_f64() * 1e3);
            let s = best(runs, || drop(d4::overlap_fourth(&basis, &d)));
            let t = best(runs, || drop(d4::kinetic_fourth(&basis, &d)));
            let v = best(runs, || drop(d4::potential_fourth(&basis, &charges, &d)));
            let mu = best(runs, || drop(d4::dipole_fourth(&basis, origin, &d)));
            let q = best(runs, || drop(d4::quadrupole_fourth(&basis, origin, &d)));
            println!(
                "| {count} | {} | {} | {} | {} | {} |",
                ms(s),
                ms(t),
                ms(v),
                ms(mu),
                ms(q)
            );
        });
    }
}
