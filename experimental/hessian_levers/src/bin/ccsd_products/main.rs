//! DF-CCSD's per-coordinate host products on the host's threads and on
//! the GPU (#7860, `ccsd_products.md`): `ccsd_products [--threads <n>]
//! [--host-only]`.
//!
//! Runs `ccsd_hessian_amplitudes`' `rotation`, the host part of its
//! first-order densities and its `stacks` for one coordinate at seeded
//! inputs: today's loops, the same loops and dgemms on a pool of threads,
//! and batched gemms on gpu0. Every result is compared with today's. At
//! water's sizes that is the check alone; at benzene's and decapentaene's
//! it is also the table. Exits 1 past the bar.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a prototype's own plans and host arrays; it reads its results back"
)]

mod case;
mod host;
mod step;
mod today;

use std::sync::Arc;
use std::time::Instant;

use fb_core::error_handling::Result;
use fb_core::primitives::max_abs;
use fb_hessian_levers::{Row, provenance, table};

use case::{Case, Results, Sizes};
use step::{Meter, Mode, PRODUCTS};

/// Each result against today's, of today's largest element.
const BAR: f64 = 1e-12;

const WATER: Sizes = Sizes {
    q: 116,
    n: 24,
    f: 1,
    o: 4,
};
const BENZENE: Sizes = Sizes {
    q: 558,
    n: 114,
    f: 6,
    o: 15,
};
/// C₁₀H₁₂ in cc-pVDZ / cc-pVDZ-JKFIT, its ten cores frozen.
const DECAPENTAENE: Sizes = Sizes {
    q: 976,
    n: 200,
    f: 10,
    o: 26,
};
/// `C₂₄H₃₆N⁺`, for its bytes alone.
const LRSB: Sizes = Sizes {
    q: 2578,
    n: 530,
    f: 25,
    o: 68,
};

/// max |x − y| / max |y|; a NaN is kept.
fn relative(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    let off = x.iter().zip(y).map(|(x, y)| (x - y).abs());
    off.fold(0.0, |w: f64, d| if d <= w { w } else { d }) / max_abs(y)
}

/// The larger, a NaN kept.
fn worst(errors: &[f64]) -> f64 {
    errors
        .iter()
        .fold(0.0, |w: f64, &e| if e <= w { w } else { e })
}

/// The products' errors against `today`, as [`PRODUCTS`] orders them.
fn errors(got: &Results, today: &Results) -> [f64; 3] {
    let first: Vec<f64> = (got.first.iter().zip(&today.first))
        .map(|(x, y)| relative(x, y))
        .collect();
    let first = worst(&first);
    [
        worst(&[first, relative(&got.h_x, &today.h_x)]),
        worst(&[first, relative(&got.g3_beta, &today.g3_beta)]),
        worst(&[relative(&got.y, &today.y), relative(&got.k_x, &today.k_x)]),
    ]
}

/// The three products on the host by `first`, `separable`, `h_x` and
/// `stacks`, and the mean seconds of `repeats` coordinates.
fn on_host(
    case: &Case,
    repeats: usize,
    first: impl Fn(&mut [Vec<f64>; 3]),
    separable: impl Fn(&[Vec<f64>; 3], &mut [f64]),
    h_x: impl Fn() -> Vec<f64>,
    stacks: impl Fn() -> (Vec<f64>, Vec<f64>),
) -> (Results, [f64; 3], f64) {
    let mut out = Results::zeroed(case);
    let (mut seconds, mut of_separable) = ([0.0; 3], 0.0);
    for _ in 0..repeats {
        out.g3_beta.copy_from_slice(&case.g3_beta);
        let start = Instant::now();
        first(&mut out.first);
        out.h_x = h_x();
        seconds[0] += start.elapsed().as_secs_f64();
        let start = Instant::now();
        first(&mut out.first);
        let rotated = Instant::now();
        separable(&out.first, &mut out.g3_beta);
        of_separable += rotated.elapsed().as_secs_f64();
        seconds[1] += start.elapsed().as_secs_f64();
        let start = Instant::now();
        (out.y, out.k_x) = stacks();
        seconds[2] += start.elapsed().as_secs_f64();
    }
    let each = |s: f64| s / repeats as f64;
    (out, seconds.map(each), each(of_separable))
}

/// The double-precision operations of the three products: the rotation's
/// `B_Q U` is one cube an aux row, and today's loops form it `cubes = 2`
/// times; the stacks are three.
fn host_flops(s: Sizes, cubes: f64) -> [f64; 3] {
    let [q, n, o, v] = [s.q, s.n, s.n_occ(), s.v()].map(|x| x as f64);
    let (cube, separable) = (2.0 * q * n.powi(3), 4.0 * q * o * o * v);
    [cubes * cube, cubes * cube + separable, 3.0 * cube]
}

fn host_rows(
    name: &str,
    variant: &str,
    s: Sizes,
    cubes: f64,
    seconds: [f64; 3],
    e: Option<[f64; 3]>,
) -> Vec<Row> {
    let flops = host_flops(s, cubes);
    (0..3)
        .map(|p| Row {
            case: format!("{name}, {}", PRODUCTS[p]),
            variant: variant.into(),
            counts: vec![("flops", flops[p])],
            seconds: seconds[p],
            error: e.map(|e| e[p]),
            ..Row::default()
        })
        .collect()
}

fn gpu_rows(name: &str, s: Sizes, mode: Mode, meters: &[Meter; 3], e: [f64; 3]) -> Vec<Row> {
    let (held, scratch) = step::device_len(s, mode);
    (0..3)
        .map(|p| Row {
            case: format!("{name}, {}", PRODUCTS[p]),
            variant: variant(s, mode),
            device: (8 * held as u64, 8 * scratch as u64),
            host: 8 * (mode.width.max(6) * s.n2()) as u64,
            counts: vec![
                ("flops", meters[p].flops),
                ("bytes up", meters[p].up),
                ("bytes down", meters[p].down),
                ("launches", meters[p].launches),
            ],
            seconds: meters[p].seconds(),
            error: Some(e[p]),
        })
        .collect()
}

fn variant(s: Sizes, mode: Mode) -> String {
    let held = if mode.resident {
        "B, Γ3_rel held"
    } else {
        "all streamed"
    };
    format!("GPU, {} batch(es), {held}", s.q.div_ceil(mode.width))
}

struct Options {
    threads: usize,
    host_only: bool,
}

/// Every variant of a case; prints each product's split and returns the
/// rows.
fn run_case(
    name: &'static str,
    s: Sizes,
    modes: &[Mode],
    repeats: usize,
    options: &Options,
) -> Result<Vec<Row>> {
    let case = Arc::new(Case::new(name, s));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(options.threads)
        .build()
        .expect("the pool's threads");
    let pool = Arc::new(pool);
    let c = &*case;
    let separable = |first: &[Vec<f64>; 3], g3: &mut [f64]| {
        fb_cc::ccsd::relaxation::separable(
            (s.q, s.f, s.o, s.v()),
            (&first[0], &first[1]),
            (&c.x, &c.z),
            g3,
        );
    };
    let (today, seconds, of_separable) = on_host(
        c,
        1,
        |first| today::first_order(c, first),
        separable,
        || today::h_x(c),
        || today::stacks(c),
    );
    println!("{}, today: separable {of_separable:.4} s", c.name);
    let mut rows = host_rows(name, "today", s, 2.0, seconds, None);
    let mut add = |variant: &str, cubes: f64, got: (Results, [f64; 3], f64)| {
        let e = errors(&got.0, &today);
        println!("{name}, {variant}: separable {:.4} s", got.2);
        rows.extend(host_rows(name, variant, s, cubes, got.1, Some(e)));
    };
    let t = options.threads;
    add(
        &format!("today's loops, {t} threads"),
        2.0,
        pool.install(|| {
            on_host(
                c,
                repeats,
                |first| host::loops::first_order(c, first),
                |first, g3| host::separable_rows(c, first, g3),
                || today::h_x(c),
                || host::loops::stacks(c),
            )
        }),
    );
    for threads in [1, t] {
        let one;
        let pool = if threads == t {
            &*pool
        } else {
            one = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("the pool's thread");
            &one
        };
        add(
            &format!("dgemm, {threads} thread(s)"),
            1.0,
            pool.install(|| {
                on_host(
                    c,
                    repeats,
                    |first| host::blas::first_order(c, first),
                    |first, g3| host::separable_rows(c, first, g3),
                    || host::blas::h_x(c),
                    || host::blas::stacks(c),
                )
            }),
        );
    }
    if options.host_only {
        return Ok(rows);
    }
    for &mode in modes {
        step::measure(&case, mode, repeats, &pool, |got, meters| {
            let e = errors(got, &today);
            for (what, m) in PRODUCTS.iter().zip(meters) {
                println!(
                    "{name}, {}, {what}: host {:.4} s, transfers {:.4} s, device {:.4} s",
                    variant(s, mode),
                    m.host,
                    m.transfer,
                    m.device
                );
            }
            rows.extend(gpu_rows(name, s, mode, meters, e));
        })?;
    }
    Ok(rows)
}

/// The device bytes by the layouts, at every size.
fn bytes() {
    let mib = |doubles: usize| doubles as f64 * 8.0 / f64::from(1 << 20);
    println!(
        "device MiB: one q n² array; held; scratch at a batch of q, q/4, 32 rows, resident and streamed"
    );
    for (name, s) in [
        ("benzene", BENZENE),
        ("decapentaene", DECAPENTAENE),
        ("L-RSB", LRSB),
    ] {
        let at = |width, resident| step::device_len(s, Mode { width, resident });
        print!(
            "{name}: {:.1}; {:.1};",
            mib(s.q * s.n2()),
            mib(at(s.q, true).0)
        );
        for w in [s.q, s.q.div_ceil(4), 32] {
            print!(" {:.1} and {:.1};", mib(at(w, true).1), mib(at(w, false).1));
        }
        println!();
    }
}

fn run(options: &Options) -> Result<bool> {
    bytes();
    let modes = |s: Sizes, widths: &[(usize, bool)]| -> Vec<Mode> {
        (widths.iter())
            .map(|&(batches, resident)| Mode {
                width: s.q.div_ceil(batches),
                resident,
            })
            .collect()
    };
    // 116 rows in 8 batches: 15 a batch, the last 11.
    let mut rows = run_case(
        "water",
        WATER,
        &modes(WATER, &[(1, true), (8, true), (8, false)]),
        1,
        options,
    )?;
    let frozen_none = Sizes {
        f: 0,
        o: 5,
        ..WATER
    };
    rows.extend(run_case(
        "water, none frozen",
        frozen_none,
        &modes(WATER, &[(3, true)]),
        1,
        options,
    )?);
    rows.extend(run_case(
        "benzene",
        BENZENE,
        &modes(BENZENE, &[(1, true), (4, true), (4, false), (18, false)]),
        3,
        options,
    )?);
    rows.extend(run_case(
        "decapentaene",
        DECAPENTAENE,
        &modes(DECAPENTAENE, &[(4, true), (16, false)]),
        2,
        options,
    )?);
    println!(
        "\n{}, {} host threads\n\n{}",
        provenance()?,
        options.threads,
        table(&rows)
    );
    Ok(rows.iter().all(|r| r.error.is_none_or(|e| e <= BAR)))
}

fn main() {
    let mut options = Options {
        threads: 6,
        host_only: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--host-only" => options.host_only = true,
            "--threads" => match args.next().and_then(|n| n.parse().ok()) {
                Some(n) if n > 0 => options.threads = n,
                _ => usage(),
            },
            _ => usage(),
        }
    }
    match run(&options) {
        Ok(true) => println!("every difference within {BAR:.0e}"),
        Ok(false) => {
            println!("a difference is past {BAR:.0e}");
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}

fn usage() -> ! {
    eprintln!("usage: ccsd_products [--threads <n>] [--host-only]");
    std::process::exit(2);
}
