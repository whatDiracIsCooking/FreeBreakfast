//! The singlet's sigma over its pivots against `Sigma::apply` (#7121), at
//! seeded singlets of CAS(10,10) and CAS(12,12), one root and two, in one
//! process: [`CALLS`] alternated calls of each, whole and scoped, each
//! number a median. Exits 1 when a σ is past 1e-10 relative of the
//! library's. Before it, untimed, the error on #7111's vectors, which are
//! even under the spin swap but no singlets: outside the prototype's domain.
//!
//! ```text
//! compressed
//! ```

use fb_core::error_handling::Result;
use fb_core::testing::relative_diff;
use fb_core_gpu::testing::download;
use fb_sigma_split::singlet::{Compressed, Singlets};
use fb_sigma_split::{Bytes, Card, Case, Clock, PARTS, median, with_card};
use std::time::Instant;

/// The timed calls of each of the four walks a case.
const CALLS: usize = 100;

/// The seconds of untimed calls before them, which bring the card's clock up.
const WARM: f64 = 1.0;

/// The largest relative error of the prototype's σ against the library's, a
/// vector's against its own largest element.
fn error(card: &Card<'_>, singlets: &Singlets) -> Result<f64> {
    let compressed = Compressed::new(card, singlets)?;
    let stream = card.gpu.stream();
    let mut y = card.device(card.case.x.len());
    let mut scratch = card.device(card.scratch_len.max(compressed.scratch_len()));
    card.apply(&mut y, &mut scratch)?;
    let want = download(card.budget, 0, stream, &y)?;
    compressed.apply(&mut y, &mut scratch, None)?;
    let got = download(card.budget, 0, stream, &y)?;
    let dim = card.case.dim();
    Ok(got
        .chunks(dim)
        .zip(want.chunks(dim))
        .map(|(g, w)| relative_diff(g, w))
        .fold(0.0, f64::max))
}

/// One sigma's timings.
#[derive(Default)]
struct Side {
    whole: Vec<f64>,
    parts: [Vec<f64>; 4],
    launches: [usize; 4],
}

impl Side {
    /// Takes one scoped walk's clock.
    fn scoped(&mut self, clock: &Clock<'_>) {
        self.launches = clock.launches;
        for (all, s) in self.parts.iter_mut().zip(clock.seconds) {
            all.push(s);
        }
    }

    /// Prints the side, and gives its synced seconds.
    fn print(self, name: &str, flops: usize, bytes: &Bytes) -> f64 {
        let whole = median(self.whole);
        let parts = self.parts.map(median);
        let listed: Vec<String> = PARTS
            .iter()
            .zip(parts)
            .zip(self.launches)
            .map(|((part, s), n)| format!("{part:?} {:.4} ms in {n}", s * 1e3))
            .collect();
        let gb = |b: usize| b as f64 / 1e9;
        println!("{name:<10} {:.4} ms; {}", whole * 1e3, listed.join(", "));
        println!(
            "           {:.4} Gflop, {:.1} GFLOP/s; {} launches; GB: gemm {:.4}, gather {:.4}, scatter {:.4}, zero {:.4}, tables {:.4}",
            flops as f64 / 1e9,
            flops as f64 / parts[0] / 1e9,
            self.launches.iter().sum::<usize>(),
            gb(bytes.gemm),
            gb(bytes.gather),
            gb(bytes.scatter),
            gb(bytes.zero),
            gb(bytes.lists)
        );
        whole
    }
}

/// One case's comparison; false when a σ is past the bar.
fn run(card: &Card<'_>, singlets: &Singlets) -> Result<bool> {
    let compressed = Compressed::new(card, singlets)?;
    let case = card.case;
    let mib = |doubles: usize| doubles as f64 / f64::from(1 << 17);
    println!(
        "== CAS({0},{0}), {1} root(s): {2} packed determinants, {3} pivots, {4:.4}x fewer rows; scratch {5:.1} MiB against {6:.1}",
        case.n,
        case.roots,
        case.dim(),
        singlets.dim(),
        case.dim() as f64 / singlets.dim() as f64,
        mib(compressed.scratch_len()),
        mib(card.scratch_len)
    );
    let stream = card.gpu.stream();
    let mut y = card.device(case.x.len());
    let mut scratch = card.device(card.scratch_len.max(compressed.scratch_len()));
    let first = card.timed(|| compressed.apply(&mut y, &mut scratch, None))?;
    println!("first call of the prototype: {:.3} ms", first * 1e3);
    let start = Instant::now();
    while start.elapsed().as_secs_f64() < WARM {
        card.timed(|| card.apply(&mut y, &mut scratch))?;
    }
    let (mut library, mut prototype) = (Side::default(), Side::default());
    for _ in 0..CALLS {
        library
            .whole
            .push(card.timed(|| card.apply(&mut y, &mut scratch))?);
        prototype
            .whole
            .push(card.timed(|| compressed.apply(&mut y, &mut scratch, None))?);
        let mut clock = Clock::new(stream)?;
        card.split(&mut y, &mut scratch, &mut clock)?;
        library.scoped(&clock);
        let mut clock = Clock::new(stream)?;
        compressed.apply(&mut y, &mut scratch, Some(&mut clock))?;
        prototype.scoped(&clock);
    }
    let today = library.print("library", card.flops(), &card.bytes());
    let pivots = prototype.print("prototype", compressed.flops(), &compressed.bytes());
    println!("ratio {:.4}x", today / pivots);
    drop((y, scratch));
    let error = error(card, singlets)?;
    let ok = error <= 1e-10;
    println!(
        "sigma against the library's: {error:.2e} relative {}\n",
        if ok { "ok" } else { "FAIL" }
    );
    Ok(ok)
}

fn main() -> Result<()> {
    let mut ok = true;
    for (n, roots) in [(10, 1), (10, 2), (12, 1), (12, 2)] {
        let mut case = Case::new(n, roots);
        let start = Instant::now();
        let singlets = Singlets::new(&case.set);
        println!("tables: {:.3} s on the host", start.elapsed().as_secs_f64());
        if roots == 1 {
            let off = with_card(&case, |card| error(card, &singlets))?;
            println!("CAS({n},{n}), an even vector that is no singlet: {off:.2e} relative");
        }
        case.x = singlets.vectors(roots);
        ok &= with_card(&case, |card| run(card, &singlets))?;
    }
    if !ok {
        std::process::exit(1);
    }
    Ok(())
}
