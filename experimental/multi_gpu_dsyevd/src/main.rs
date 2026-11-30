//! `multi-gpu-dsyevd [--spectrum random|clustered|skewed] [--weight-floor x]
//! [--no-single] [--no-check] n ...`: for each order, solve one test matrix
//! with the split over two devices and with the vendor's `dsyevd` on one,
//! both host to host, and print the times, the split's phases, each result's
//! residual and orthogonality, and how far the two sets of eigenvalues are
//! apart. `FB_DSYEVD_TRACE=1` adds the sign iteration's progress.

use std::time::Instant;

use fb_multi_gpu_dsyevd::check::quality;
use fb_multi_gpu_dsyevd::device::Result;
use fb_multi_gpu_dsyevd::host::{Spectrum, fill_upper, symmetric};
use fb_multi_gpu_dsyevd::solver::{Options, syevd_single, syevd_split};

struct Arguments {
    spectrum: Spectrum,
    options: Options,
    single: bool,
    check: bool,
    orders: Vec<usize>,
}

fn arguments() -> Arguments {
    let mut o = Arguments {
        spectrum: Spectrum::Random,
        options: Options::default(),
        single: true,
        check: true,
        orders: vec![],
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--spectrum" => {
                o.spectrum = match args.next().as_deref() {
                    Some("random") => Spectrum::Random,
                    Some("clustered") => Spectrum::Clustered,
                    Some("skewed") => Spectrum::Skewed,
                    other => panic!("--spectrum random|clustered|skewed, not {other:?}"),
                }
            }
            "--weight-floor" => {
                let value = args.next().expect("--weight-floor takes a value");
                o.options.weight_floor = value.parse().expect("--weight-floor: a number");
            }
            "--no-single" => o.single = false,
            "--no-check" => o.check = false,
            n => o.orders.push(n.parse().expect("a matrix order")),
        }
    }
    if o.orders.is_empty() {
        o.orders = vec![16384];
    }
    o
}

fn run(n: usize, o: &Arguments) -> Result<()> {
    let a = symmetric(n, o.spectrum, 1);
    println!("n = {n}, {:?}", o.spectrum);

    let mut z = a.clone();
    let mut w = vec![0.0f64; n];
    let t = syevd_split(n, &mut z, &mut w, o.options)?;
    println!(
        "  split, two devices   {:8.3} s   ({} + {}, {} sign iterations{})",
        t.total,
        t.split.0,
        t.split.1,
        t.sign_iterations,
        if t.sketched { ", sketched basis" } else { "" }
    );
    println!(
        "    setup {:.3}  norm {:.3}  sign {:.3}  exchange {:.3}  basis {:.3}  project {:.3}  \
         leaf {:.3}  back {:.3}",
        t.setup, t.norm, t.sign, t.exchange, t.basis, t.project, t.leaf, t.back
    );
    if o.check {
        let q = quality(n, &a, &w, &z)?;
        println!(
            "    residual {:.2e}  orthogonality {:.2e}  ascending {}  ({} of {n} pairs)",
            q.residual, q.orthogonality, q.ascending, q.columns
        );
    }
    if !o.single {
        return Ok(());
    }

    let mut z1 = a.clone();
    let mut w1 = vec![0.0f64; n];
    let start = Instant::now();
    // The same host work the split does, so the two times compare.
    fill_upper(n, &mut z1);
    if let Err(e) = syevd_single(n, &mut z1, &mut w1) {
        println!("  vendor, one device   {e}");
        return Ok(());
    }
    let single = start.elapsed().as_secs_f64();
    println!(
        "  vendor, one device   {single:8.3} s   speedup {:.2}",
        single / t.total
    );
    if o.check {
        let q = quality(n, &a, &w1, &z1)?;
        println!(
            "    residual {:.2e}  orthogonality {:.2e}  ascending {}  ({} of {n} pairs)",
            q.residual, q.orthogonality, q.ascending, q.columns
        );
        let scale = w1.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let apart = w
            .iter()
            .zip(&w1)
            .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
        println!(
            "    eigenvalues apart by {:.2e} of the largest",
            apart / scale
        );
    }
    Ok(())
}

fn main() {
    let o = arguments();
    for &n in &o.orders {
        if let Err(e) = run(n, &o) {
            eprintln!("n = {n}: {e}");
            std::process::exit(1);
        }
    }
}
