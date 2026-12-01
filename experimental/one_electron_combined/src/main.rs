//! `one-electron-combined XYZ BASIS [THREADS...]`: S, T and V of a molecule
//! by `fb-integrals-host`'s three calls and by the one combined pass, the
//! differences between them, and each one's best time on each thread count
//! (1, 8 and 24 by default).

use std::path::Path;
use std::time::{Duration, Instant};

use fb_integrals_host::s_overlap::overlap_into;
use fb_integrals_host::t_kinetic::kinetic_into;
use fb_integrals_host::v_potential_en::potential_en_into;
use fb_one_electron_combined::{one_electron_into, point_charges};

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

/// The largest `|a - b|` and the largest `|b|`.
fn difference(a: &[f64], b: &[f64]) -> (f64, f64) {
    a.iter().zip(b).fold((0.0_f64, 0.0_f64), |(d, m), (a, b)| {
        (d.max((a - b).abs()), m.max(b.abs()))
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert!(
        args.len() >= 3,
        "usage: one-electron-combined XYZ BASIS [THREADS...]"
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
        vec![1, 8, 24]
    };

    let n = basis.nao_sphe() as usize;
    let len = n * (n + 1) / 2;
    let zeros = || vec![0.0; len];
    let (mut s, mut t, mut v) = (zeros(), zeros(), zeros());
    let (mut s1, mut t1, mut v1) = (zeros(), zeros(), zeros());
    println!(
        "{} in {}: {} atoms, nao {n}",
        args[1],
        args[2],
        charges.len()
    );

    for (index, &count) in threads.iter().enumerate() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(count)
            .build()
            .expect("a rayon pool");
        pool.install(|| {
            let runs = if count == 1 { 5 } else { 20 };
            let time_s = best(runs, || overlap_into(&basis, &mut s));
            let time_t = best(runs, || kinetic_into(&basis, &mut t));
            let time_v = best(runs, || potential_en_into(&basis, &charges, &mut v));
            let separate = best(runs, || {
                overlap_into(&basis, &mut s);
                kinetic_into(&basis, &mut t);
                potential_en_into(&basis, &charges, &mut v);
            });
            let combined = best(runs, || {
                one_electron_into(&basis, &charges, &mut s1, &mut t1, &mut v1);
            });
            if index == 0 {
                let (ds, ms) = difference(&s1, &s);
                let (dt, mt) = difference(&t1, &t);
                let bitwise = v1.iter().zip(&v).all(|(a, b)| a.to_bits() == b.to_bits());
                println!("max |S - S_host| = {ds:.1e} (max |S| {ms:.3})");
                println!("max |T - T_host| = {dt:.1e} (max |T| {mt:.3})");
                println!("V bit for bit the host's: {bitwise}");
                println!("| threads | S | T | V | S, T, V in turn | combined | combined / in turn | combined / V |");
                println!("|---|---|---|---|---|---|---|---|");
            }
            let ms = |d: Duration| d.as_secs_f64() * 1e3;
            println!(
                "| {count} | {:.2} ms | {:.2} ms | {:.2} ms | {:.2} ms | {:.2} ms | {:.3} | {:.3} |",
                ms(time_s),
                ms(time_t),
                ms(time_v),
                ms(separate),
                ms(combined),
                ms(combined) / ms(separate),
                ms(combined) / ms(time_v),
            );
        });
    }
}
