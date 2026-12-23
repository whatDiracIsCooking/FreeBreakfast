//! `grid_timings`: host wall times of the molecular grid and of the Becke
//! weights' nuclear derivatives, on 1 thread and on every thread of the
//! box, and how one point's derivatives scale with the atom count, printed
//! as two Markdown tables.
//!
//! The molecules are generated, so the timing needs no input: `nx × ny ×
//! nz` atoms on a simple cubic lattice of spacing 2.8 bohr (a C–O bond is
//! 2.7), each displaced by up to 0.3 bohr per Cartesian component, its
//! element drawn from H, C and O with weights 2 : 1 : 1, both from a
//! SplitMix64 stream seeded 5291 (written out here: `rand` is a
//! dev-dependency, which a binary does not get). The directions `a` and
//! `b` are unit 3N-vectors from the same stream.
//!
//! The first table is the 4 × 3 × 2 molecule, 24 atoms, at the level given
//! (1 by default), one call each: [`MolecularGrid::new`]; `weight_d1` over
//! every point (the dense `points × 3N` gradient); `weight_d2_times(b)`
//! over every point; and `weight_d3_times(a, b)` over every
//! [`STRIDE`]th point, whose whole-grid time is that times the stride (one
//! point's cost does not depend on which point it is). The second is one
//! point's time for each derivative, over [`SAMPLE`] evenly strided points
//! on 1 thread, at 6, 12, 24 and 36 atoms.
//!
//! `cargo run --release --bin grid_timings [level]`.

use std::process::ExitCode;
use std::time::Instant;

use fb_core::error_handling::Result;
use fb_grid::becke::Scheme;
use fb_grid::becke_d1::{Riding, weight_d1};
use fb_grid::becke_d2::weight_d2_times;
use fb_grid::becke_d3::weight_d3_times;
use fb_grid::molecule::MolecularGrid;

const SPACING: f64 = 2.8;
/// The whole-grid table's `weight_d3_times` takes every `STRIDE`th point.
const STRIDE: usize = 64;
/// The scaling table's points per molecule.
const SAMPLE: usize = 256;
/// The scaling table's molecules.
const SHAPES: [[usize; 3]; 4] = [[3, 2, 1], [3, 2, 2], [4, 3, 2], [4, 3, 3]];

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

/// A generated molecule (module doc) and its grid's riding points.
struct Case {
    z: Vec<u32>,
    nuclei: Vec<[f64; 3]>,
    grid: MolecularGrid,
    riding: Vec<Riding>,
    a: Vec<f64>,
    b: Vec<f64>,
}

impl Case {
    fn new([nx, ny, nz]: [usize; 3], level: usize) -> Result<Self> {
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
        let grid = MolecularGrid::new(&z, &nuclei, level, Scheme::OriginalBecke)?;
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
        Ok(Self {
            z,
            nuclei,
            grid,
            riding,
            a,
            b,
        })
    }

    /// Every `stride`th riding point.
    fn strided(&self, stride: usize) -> Vec<Riding> {
        self.riding.iter().step_by(stride).copied().collect()
    }

    fn count(&self, z: u32) -> usize {
        self.z.iter().filter(|&&x| x == z).count()
    }
}

/// `f`'s wall time in seconds, and its value.
fn timed<T>(f: impl FnOnce() -> T) -> (f64, T) {
    let start = Instant::now();
    let value = f();
    (start.elapsed().as_secs_f64(), value)
}

/// The whole-grid rows' times on a pool of `threads`.
fn whole_grid(case: &Case, level: usize, threads: usize) -> Result<[f64; 4]> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("a rayon pool");
    pool.install(|| {
        let (z, nuclei) = (&case.z, &case.nuclei);
        let few = case.strided(STRIDE);
        let (grid, built) = timed(|| MolecularGrid::new(z, nuclei, level, Scheme::OriginalBecke));
        built?;
        let (d1, out) = timed(|| weight_d1(z, nuclei, Scheme::OriginalBecke, &case.riding));
        out?;
        let (d2, out) =
            timed(|| weight_d2_times(z, nuclei, Scheme::OriginalBecke, &case.riding, &case.b));
        out?;
        let (d3, out) =
            timed(|| weight_d3_times(z, nuclei, Scheme::OriginalBecke, &few, &case.a, &case.b));
        out?;
        Ok([grid, d1, d2, d3 * STRIDE as f64])
    })
}

/// One point's time in µs for each derivative on 1 thread.
fn per_point(case: &Case) -> Result<[f64; 3]> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("a rayon pool");
    pool.install(|| {
        let (z, nuclei) = (&case.z, &case.nuclei);
        let few = case.strided(case.riding.len().div_ceil(SAMPLE));
        let n = few.len() as f64;
        let (d1, out) = timed(|| weight_d1(z, nuclei, Scheme::OriginalBecke, &few));
        out?;
        let (d2, out) = timed(|| weight_d2_times(z, nuclei, Scheme::OriginalBecke, &few, &case.b));
        out?;
        let (d3, out) =
            timed(|| weight_d3_times(z, nuclei, Scheme::OriginalBecke, &few, &case.a, &case.b));
        out?;
        Ok([d1, d2, d3].map(|t| 1e6 * t / n))
    })
}

fn run(level: usize) -> Result<()> {
    let all = std::thread::available_parallelism().map_or(1, usize::from);
    let case = Case::new([4, 3, 2], level)?;
    let one = whole_grid(&case, level, 1)?;
    let many = whole_grid(&case, level, all)?;
    println!(
        "{} atoms ({} H, {} C, {} O), level {level}, {} points, 3N = {}",
        case.z.len(),
        case.count(1),
        case.count(6),
        case.count(8),
        case.grid.points.len(),
        3 * case.z.len()
    );
    println!();
    println!("| | 1 thread (s) | {all} threads (s) | speed-up |");
    println!("|---|---:|---:|---:|");
    let rows = [
        "molecular grid, `MolecularGrid::new`".to_string(),
        "`weight_d1`, dense `points × 3N`".to_string(),
        "`weight_d2_times(b)`".to_string(),
        format!("`weight_d3_times(a, b)`, every {STRIDE}th point × {STRIDE}"),
    ];
    for ((row, t1), tn) in rows.iter().zip(one).zip(many) {
        println!("| {row} | {t1:.2} | {tn:.2} | {:.1} |", t1 / tn);
    }
    println!();
    println!("| atoms | points | d1 (µs/point) | d2·b (µs/point) | d3(a, b) (µs/point) |");
    println!("|---:|---:|---:|---:|---:|");
    for shape in SHAPES {
        let case = Case::new(shape, level)?;
        let [d1, d2, d3] = per_point(&case)?;
        println!(
            "| {} | {} | {d1:.1} | {d2:.0} | {d3:.0} |",
            case.z.len(),
            case.grid.points.len()
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let level = match std::env::args().nth(1).map(|l| l.parse::<usize>()) {
        None => 1,
        Some(Ok(l)) => l,
        Some(Err(e)) => {
            eprintln!("grid_timings: the level: {e}");
            return ExitCode::FAILURE;
        }
    };
    match run(level) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("grid_timings: {e}");
            ExitCode::FAILURE
        }
    }
}
