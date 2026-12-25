//! The sigma's split at CAS(10,10) and CAS(12,12), one root and two
//! (#7111): `Sigma::apply` and the same launches scoped, alternated
//! [`CALLS`] times in one process, each number a median; then the card's
//! gemm at the sigma's shape and at 4096, and its copy. Exits 1 when a σ is
//! past 1e-10 of the library's, or the parts' sum past 5 % of the scoped
//! sigma's wall. The sum over `apply`'s own synced time is printed beside
//! it: what it has past 1 is the drains the scopes add, one a launch where
//! `apply` has one in all, and the last column's shares are less them.
//!
//! ```text
//! split
//! ```

use fb_core::error_handling::Result;
use fb_core::testing::{bits, relative_diff};
use fb_core_gpu::testing::download;
use fb_sigma_split::{Card, Case, Clock, PARTS, Part, with_card};
use std::time::Instant;

/// The timed calls of each of the two sigmas a case.
const CALLS: usize = 100;

/// The seconds of untimed calls before them, which bring the card's clock up.
const WARM: f64 = 1.0;

/// The side of the reference square gemm.
const SQUARE: usize = 4096;

/// The middle of `values`, sorted.
fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// One case's table; false when a check failed.
fn run(card: &Card<'_>) -> Result<bool> {
    let case = card.case;
    let (rows, p, chunk) = (case.dim(), case.pairs(), case.chunk());
    println!(
        "== CAS({0},{0}), {1} root(s): {rows} rows, {p} pairs, {2} chunk(s) of {chunk} rows",
        case.n,
        case.roots,
        rows.div_ceil(chunk)
    );
    let stream = card.gpu.stream();
    let (mut y, mut y_split) = (card.device(case.x.len()), card.device(case.x.len()));
    let mut scratch = card.device(card.scratch_len);

    let first = card.timed(|| card.apply(&mut y, &mut scratch))?;
    println!("first call: {:.3} ms", first * 1e3);
    let start = Instant::now();
    while start.elapsed().as_secs_f64() < WARM {
        card.timed(|| card.apply(&mut y, &mut scratch))?;
    }
    let (mut whole, mut scoped) = (Vec::new(), Vec::new());
    let mut parts: [Vec<f64>; 4] = Default::default();
    let mut launches = [0; 4];
    for _ in 0..CALLS {
        whole.push(card.timed(|| card.apply(&mut y, &mut scratch))?);
        let mut clock = Clock::new(stream)?;
        let start = Instant::now();
        card.split(&mut y_split, &mut scratch, &mut clock)?;
        scoped.push(start.elapsed().as_secs_f64());
        launches = clock.launches;
        for (all, s) in parts.iter_mut().zip(clock.seconds) {
            all.push(s);
        }
    }

    let (whole, scoped) = (median(whole), median(scoped));
    let parts = parts.map(median);
    let sum: f64 = parts.iter().sum();
    let coverage = sum / scoped;
    let enqueues: usize = launches.iter().sum();
    let drain = (sum - whole) / (enqueues - 1) as f64;
    let bytes = card.bytes();
    let gb = |b: usize| b as f64 / 1e9;
    let less =
        |at: usize| (parts[at] - drain * launches[at] as f64) / (sum - drain * enqueues as f64);
    for (at, part) in PARTS.into_iter().enumerate() {
        let (s, share) = (parts[at], parts[at] / sum);
        let work = match part {
            Part::Gemm => format!(
                "{:.4} GB, {:.4} Gflop, {:.1} GFLOP/s",
                gb(bytes.gemm),
                card.flops() as f64 / 1e9,
                card.flops() as f64 / s / 1e9
            ),
            Part::Gather => format!(
                "{:.4} GB, {:.1} GB/s",
                gb(bytes.gather),
                gb(bytes.gather) / s
            ),
            Part::Scatter => {
                format!(
                    "{:.4} GB, {:.1} GB/s",
                    gb(bytes.scatter),
                    gb(bytes.scatter) / s
                )
            }
            Part::Zero => format!("{:.4} GB, {:.1} GB/s", gb(bytes.zero), gb(bytes.zero) / s),
        };
        println!(
            "{:<8} {:9.4} ms  share {:.4}  ceiling {:.3}x  {} launch(es)  less drains {:.4}  {work}",
            format!("{part:?}"),
            s * 1e3,
            share,
            1.0 / (1.0 - share),
            launches[at],
            less(at)
        );
    }
    let gathers = (parts[1] + parts[2]) / sum;
    println!(
        "gather + scatter: share {gathers:.4}, ceiling {:.3}x, less drains {:.4}; lists {:.4} GB",
        1.0 / (1.0 - gathers),
        less(1) + less(2),
        gb(bytes.lists)
    );
    println!(
        "sum {:.4} ms of {:.4} ms scoped, coverage {coverage:.4}; apply {:.4} ms, sum over it {:.4}, {:.1} us a drain added; {enqueues} launches",
        sum * 1e3,
        scoped * 1e3,
        whole * 1e3,
        sum / whole,
        drain * 1e6
    );

    let want = download(card.budget, 0, stream, &y)?;
    let got = download(card.budget, 0, stream, &y_split)?;
    let error = relative_diff(&got, &want);
    println!(
        "sigma against apply's: {error:.2e} relative, bitwise {}",
        bits(&got) == bits(&want)
    );

    drop((y, y_split, scratch));
    println!(
        "card: gemm {chunk}x{}x{p} {:.1} GFLOP/s, gemm {SQUARE}^3 {:.1} GFLOP/s, copy 64 MiB {:.1} GB/s, copy 512 MiB {:.1} GB/s",
        p + 1,
        card.gemm_rate(chunk, p + 1, p, CALLS)? / 1e9,
        card.gemm_rate(SQUARE, SQUARE, SQUARE, 4)? / 1e9,
        card.copy_rate(8 << 20, CALLS)? / 1e9,
        card.copy_rate(64 << 20, CALLS)? / 1e9,
    );
    let ok = error <= 1e-10 && (coverage - 1.0).abs() <= 0.05;
    println!("{}\n", if ok { "ok" } else { "FAIL" });
    Ok(ok)
}

fn main() -> Result<()> {
    let mut ok = true;
    for (n, roots) in [(10, 1), (10, 2), (12, 1), (12, 2)] {
        ok &= with_card(&Case::new(n, roots), run)?;
    }
    if !ok {
        std::process::exit(1);
    }
    Ok(())
}
