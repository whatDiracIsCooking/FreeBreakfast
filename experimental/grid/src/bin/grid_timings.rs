//! `grid_timings`: host wall times of the SSF grid and of everything the
//! model functional's derivatives run on it, on 1 thread and on every
//! thread of the box, and how one point's cost grows with the atom count,
//! printed as Markdown tables.
//!
//! The molecules are generated, so the timing needs no input: `nx × ny ×
//! nz` atoms on a simple cubic lattice of spacing 2.8 bohr (a C–O bond is
//! 2.7), each displaced by up to 0.3 bohr per Cartesian component, its
//! element drawn from H, C and O with weights 2 : 1 : 1, both from a
//! SplitMix64 stream seeded 5291 (written out here: `rand` is a
//! dev-dependency, which a binary does not get). The directions `a` and
//! `b` are unit 3N-vectors from the same stream. The sizes are [`CASES`]:
//! 24, 48, 96 and 144 atoms at level 1, and 96 at level 3, every grid
//! partitioned by [`Scheme::Ssf`], exact and unscreened.
//!
//! **The calls.** Per molecule: [`MolecularGrid::new`]; the neighbour lists,
//! [`Neighbours::new`]; the local derivatives over them,
//! [`weight_d1_local`] (`dW`), [`weight_d2_times_local`] (`dW · b`) and
//! [`weight_d3_times_local`] (`dW(a, b)`); and the model functional's
//! [`gradient`], [`hessian_times`] and [`cubic_times`], whose lists and
//! local derivatives are built inside them, chunk by chunk.
//!
//! **One call first.** Every call but the grid's is first timed on 1 thread
//! over [`PROBE`] evenly strided points, and its whole-grid time estimated
//! from it (one point's cost does not depend much on which point it is:
//! every list on these lattices is most of the molecule). A call estimated
//! past the limit (the binary's one argument in seconds, [`LIMIT`] by
//! default) runs on 1 point in k instead, k the least stride that brings
//! the estimate under it, and its whole-grid time is that times
//! `points / kept`; the table prints k. The local derivatives take their
//! lists over the same points, built outside the timing; the functional's
//! calls take [`MolecularGrid::restricted`] to the same points. The grid's
//! build is never strided: it is what every call runs on.
//!
//! **The tables.** One per molecule: each call's whole-grid time on 1
//! thread and on every thread, over the same points. Then one point's cost
//! on 1 thread, the 1-thread time over the points timed, against the atom
//! count, with the mean and largest list length (of the lists' row, over
//! its points), the power fitted to the level-1 rows, and the growth of
//! each local derivative from 48 to 144 atoms.
//!
//! `cargo run --release --bin grid_timings [limit]`.

use std::process::ExitCode;
use std::time::Instant;

use fb_core::error_handling::Result;
use fb_grid::becke::Scheme;
use fb_grid::becke_d1::{Riding, weight_d1_local};
use fb_grid::becke_d2::weight_d2_times_local;
use fb_grid::becke_d3::weight_d3_times_local;
use fb_grid::molecule::MolecularGrid;
use fb_grid::neighbours::Neighbours;
use fb_grid::response::{cubic_times, gradient, hessian_times};

const SPACING: f64 = 2.8;
/// The molecules: the lattice's shape and the level.
const CASES: [([usize; 3], usize); 5] = [
    ([4, 3, 2], 1),
    ([4, 4, 3], 1),
    ([6, 4, 4], 1),
    ([6, 6, 4], 1),
    ([6, 4, 4], 3),
];
/// The points a call is first timed on.
const PROBE: usize = 256;
/// The default limit in seconds on one call's estimated 1-thread time,
/// past which it runs on strided points.
const LIMIT: f64 = 30.0;
/// The calls timed after the grid, in the tables' order.
const CALLS: [&str; 7] = [
    "neighbour lists, `Neighbours::new`",
    "`dW`, `weight_d1_local`",
    "`dW · b`, `weight_d2_times_local`",
    "`dW(a, b)`, `weight_d3_times_local`",
    "`gradient`",
    "`hessian_times(b)`",
    "`cubic_times(a, b)`",
];

/// SplitMix64: uniform draws in `[lo, hi)`.
struct Stream(u64);

impl Stream {
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        lo + (hi - lo) * (x >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A unit `n`-vector.
    fn direction(&mut self, n: usize) -> Vec<f64> {
        let v: Vec<f64> = (0..n).map(|_| self.uniform(-1.0, 1.0)).collect();
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.into_iter().map(|x| x / norm).collect()
    }
}

/// A generated molecule (module doc), its grid and the grid's riding
/// points.
struct Case {
    z: Vec<u32>,
    nuclei: Vec<[f64; 3]>,
    grid: MolecularGrid,
    riding: Vec<Riding>,
    a: Vec<f64>,
    b: Vec<f64>,
}

impl Case {
    /// The molecule of `shape` and its grid at `level`, and the grid's
    /// build time on 1 thread and on `threads`.
    fn new([nx, ny, nz]: [usize; 3], level: usize, threads: usize) -> Result<(Self, [f64; 2])> {
        let mut rng = Stream(5291);
        let (mut z, mut nuclei) = (Vec::new(), Vec::new());
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let site = [i, j, k].map(|n| n as f64 * SPACING);
                    nuclei.push(site.map(|x| x + rng.uniform(-0.3, 0.3)));
                    z.push([1, 1, 6, 8][(rng.uniform(0.0, 4.0) as usize).min(3)]);
                }
            }
        }
        let build = |n| {
            on(n, || {
                timed(|| MolecularGrid::new(&z, &nuclei, level, Scheme::Ssf))
            })
        };
        let (one, grid) = build(1);
        grid?;
        let (many, grid) = build(threads);
        let grid = grid?;
        let riding = (0..nuclei.len())
            .flat_map(|parent| {
                let stamp = grid.stamp(parent);
                stamp
                    .points
                    .iter()
                    .map(move |&offset| Riding { parent, offset })
            })
            .collect();
        let (a, b) = (rng.direction(3 * z.len()), rng.direction(3 * z.len()));
        let case = Self {
            z,
            nuclei,
            grid,
            riding,
            a,
            b,
        };
        Ok((case, [one, many]))
    }

    fn count(&self, z: u32) -> usize {
        self.z.iter().filter(|&&x| x == z).count()
    }

    /// Call `call` (an index into [`CALLS`]) over every `stride`th point:
    /// its time in seconds, and for the lists' call the mean and largest
    /// list length.
    fn time(&self, call: usize, stride: usize) -> Result<(f64, Option<(f64, usize)>)> {
        let (z, nuclei, scheme) = (&self.z, &self.nuclei, Scheme::Ssf);
        let (a, b) = (&self.a, &self.b);
        let points: Vec<Riding> = self.riding.iter().step_by(stride).copied().collect();
        if call == 0 {
            let (t, lists) = timed(|| Neighbours::new(z, nuclei, scheme, &points));
            let lists = lists?;
            let total = *lists.offsets().last().expect("points + 1 offsets");
            let mean = total as f64 / lists.points() as f64;
            return Ok((t, Some((mean, lists.n_max()))));
        }
        if call <= 3 {
            let lists = Neighbours::new(z, nuclei, scheme, &points)?;
            let (t, out) = match call {
                1 => timed(|| weight_d1_local(z, nuclei, scheme, &points, &lists)),
                2 => timed(|| weight_d2_times_local(z, nuclei, scheme, &points, &lists, b)),
                _ => timed(|| weight_d3_times_local(z, nuclei, scheme, &points, &lists, a, b)),
            };
            out?;
            return Ok((t, None));
        }
        let keep: Vec<bool> = (0..self.grid.points.len())
            .map(|i| i % stride == 0)
            .collect();
        let grid = self.grid.restricted(&keep);
        let t = match call {
            4 => timed(|| gradient(&grid).map(drop)),
            5 => timed(|| hessian_times(&grid, b).map(drop)),
            _ => timed(|| cubic_times(&grid, a, b).map(drop)),
        };
        t.1?;
        Ok((t.0, None))
    }
}

/// `f`'s wall time in seconds, and its value.
fn timed<T>(f: impl FnOnce() -> T) -> (f64, T) {
    let start = Instant::now();
    let value = f();
    (start.elapsed().as_secs_f64(), value)
}

/// `f` on a rayon pool of `threads`.
fn on<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("a rayon pool")
        .install(f)
}

/// One molecule's row of the per-point table: atoms, level, points, the
/// lists' mean and largest length, and each call's µs per point on 1
/// thread.
struct PerPoint {
    atoms: usize,
    level: usize,
    points: usize,
    lists: (f64, usize),
    micros: [f64; CALLS.len()],
}

/// Times one molecule's calls and prints its table.
fn molecule(shape: [usize; 3], level: usize, threads: usize, limit: f64) -> Result<PerPoint> {
    let (case, grid) = Case::new(shape, level, threads)?;
    let points = case.riding.len();
    println!(
        "{} atoms ({} H, {} C, {} O), level {level}, {points} points, 3N = {}",
        case.z.len(),
        case.count(1),
        case.count(6),
        case.count(8),
        3 * case.z.len()
    );
    println!();
    println!("| call | points timed | 1 thread (s) | {threads} threads (s) | speed-up |");
    println!("|---|---|---:|---:|---:|");
    println!(
        "| molecular grid, `MolecularGrid::new` | all | {:.2} | {:.2} | {:.1} |",
        grid[0],
        grid[1],
        grid[0] / grid[1]
    );
    let mut micros = [0.0; CALLS.len()];
    let mut lists = (0.0, 0);
    for (call, name) in CALLS.iter().enumerate() {
        let probe = points.div_ceil(PROBE);
        let (t, _) = on(1, || case.time(call, probe))?;
        let estimate = t * points as f64 / points.div_ceil(probe) as f64;
        let stride = if estimate <= limit {
            1
        } else {
            (estimate / limit).ceil() as usize
        };
        let kept = points.div_ceil(stride);
        let scale = points as f64 / kept as f64;
        let (one, stats) = on(1, || case.time(call, stride))?;
        let (many, _) = on(threads, || case.time(call, stride))?;
        if let Some(s) = stats {
            lists = s;
        }
        micros[call] = 1e6 * one / kept as f64;
        let timed = if stride == 1 {
            "all".to_string()
        } else {
            format!("1 in {stride}, × {scale:.2}")
        };
        println!(
            "| {name} | {timed} | {:.2} | {:.2} | {:.1} |",
            one * scale,
            many * scale,
            one / many
        );
    }
    println!();
    Ok(PerPoint {
        atoms: case.z.len(),
        level,
        points,
        lists,
        micros,
    })
}

/// The least-squares slope of `ln y` against `ln x`.
fn power(x: &[f64], y: &[f64]) -> f64 {
    let (lx, ly): (Vec<f64>, Vec<f64>) = x.iter().zip(y).map(|(x, y)| (x.ln(), y.ln())).unzip();
    let n = lx.len() as f64;
    let (mx, my) = (lx.iter().sum::<f64>() / n, ly.iter().sum::<f64>() / n);
    let sxy: f64 = lx.iter().zip(&ly).map(|(x, y)| (x - mx) * (y - my)).sum();
    let sxx: f64 = lx.iter().map(|x| (x - mx).powi(2)).sum();
    sxy / sxx
}

fn run(limit: f64) -> Result<()> {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    println!("Under SSF; a call estimated past {limit} s on 1 thread runs on strided points.");
    println!();
    let mut rows = Vec::new();
    for (shape, level) in CASES {
        rows.push(molecule(shape, level, threads, limit)?);
    }
    println!(
        "One point's cost on 1 thread (µs), the 1-thread time over the points timed; \
         the lists' mean and n_max over their row's points."
    );
    println!();
    println!(
        "| atoms | level | points | mean list | n_max | lists | dW | dW · b | dW(a, b) | gradient | hessian_times | cubic_times |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    let cell = |x: f64| {
        if x < 10.0 {
            format!("{x:.2}")
        } else {
            format!("{x:.0}")
        }
    };
    for row in &rows {
        let micros: Vec<String> = row.micros.iter().map(|&x| cell(x)).collect();
        println!(
            "| {} | {} | {} | {:.2} | {} | {} |",
            row.atoms,
            row.level,
            row.points,
            row.lists.0,
            row.lists.1,
            micros.join(" | ")
        );
    }
    let level1: Vec<&PerPoint> = rows.iter().filter(|r| r.level == 1).collect();
    let atoms: Vec<f64> = level1.iter().map(|r| r.atoms as f64).collect();
    let fits: Vec<String> = (0..CALLS.len())
        .map(|c| {
            let y: Vec<f64> = level1.iter().map(|r| r.micros[c]).collect();
            format!("N^{:.2}", power(&atoms, &y))
        })
        .collect();
    let means: Vec<f64> = level1.iter().map(|r| r.lists.0).collect();
    println!(
        "| fitted power, level 1 | | | N^{:.2} | | {} |",
        power(&atoms, &means),
        fits.join(" | ")
    );
    let at = |n: usize| level1.iter().find(|r| r.atoms == n);
    if let (Some(from), Some(to)) = (at(48), at(144)) {
        let growth: Vec<String> = (0..CALLS.len())
            .map(|c| format!("{:.2}×", to.micros[c] / from.micros[c]))
            .collect();
        println!(
            "| 144 / 48 atoms, level 1 | | | {:.2}× | {:.2}× | {} |",
            to.lists.0 / from.lists.0,
            to.lists.1 as f64 / from.lists.1 as f64,
            growth.join(" | ")
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let limit = match std::env::args().nth(1).map(|l| l.parse::<f64>()) {
        None => LIMIT,
        Some(Ok(l)) if l > 0.0 => l,
        Some(Ok(l)) => {
            eprintln!("grid_timings: the limit {l} is not positive");
            return ExitCode::FAILURE;
        }
        Some(Err(e)) => {
            eprintln!("grid_timings: the limit: {e}");
            return ExitCode::FAILURE;
        }
    };
    match run(limit) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("grid_timings: {e}");
            ExitCode::FAILURE
        }
    }
}
