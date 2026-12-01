//! `one-electron-gradients XYZ BASIS [THREADS...]`: each tensor's nuclear
//! derivative over a molecule, contracted with a fixed symmetric matrix,
//! and its best time on each thread count (1 and 8 by default). The
//! dipole and quadrupole are about the origin. The metric's column is over
//! `BASIS-jkfit`, with a matrix of its own size, and a dash where that aux
//! set is not carried.

use std::path::Path;
use std::time::{Duration, Instant};

use fb_integrals_host::v_potential_en::point_charges;
use fb_one_electron_gradients as grad;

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
        "usage: one-electron-gradients XYZ BASIS [THREADS...]"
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
    let recipe = |n: usize| -> Vec<f64> {
        let mut d = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                d[i + n * j] = 1.0 / (i + j + 1) as f64;
            }
        }
        d
    };
    let d = recipe(n);
    let aux = fb_io::basis::resolve_aux_basis(&format!("{}-jkfit", args[2]))
        .ok()
        .map(|stamp| {
            stamp
                .primitive_normalized()
                .place(&molecule)
                .expect("the aux basis covers the molecule")
        });
    let naux = aux.as_ref().map_or(0, |a| a.nao_sphe() as usize);
    let d_aux = recipe(naux);
    let origin = [0.0; 3];
    println!(
        "{} in {}: {} atoms, nao {n}, naux {naux}",
        args[1],
        args[2],
        charges.len()
    );
    println!("| threads | dS | dT | dV | dμ | dQ | d(P\\|Q) |");
    println!("|---|---|---|---|---|---|---|");
    for &count in &threads {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(count)
            .build()
            .expect("a rayon pool");
        pool.install(|| {
            let runs = 3;
            let ms = |t: Duration| format!("{:.1} ms", t.as_secs_f64() * 1e3);
            let s = best(runs, || drop(grad::overlap_gradient(&basis, &d)));
            let t = best(runs, || drop(grad::kinetic_gradient(&basis, &d)));
            let v = best(runs, || {
                drop(grad::potential_gradient(&basis, &charges, &d))
            });
            let mu = best(runs, || drop(grad::dipole_gradient(&basis, origin, &d)));
            let q = best(runs, || drop(grad::quadrupole_gradient(&basis, origin, &d)));
            let pq = aux.as_ref().map_or("—".to_string(), |a| {
                ms(best(runs, || drop(grad::metric_gradient(a, &d_aux))))
            });
            println!(
                "| {count} | {} | {} | {} | {} | {} | {pq} |",
                ms(s),
                ms(t),
                ms(v),
                ms(mu),
                ms(q)
            );
        });
    }
}
