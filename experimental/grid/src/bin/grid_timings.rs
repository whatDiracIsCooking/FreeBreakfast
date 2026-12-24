//! `grid_timings`: host wall times of the SSF grid and of everything the
//! model functional's derivatives run on it, and of a real functional's
//! E_xc, V_xc and xc gradient on it, on 1 thread and on every thread of the
//! box, and how one point's cost grows with the atom count, printed as
//! Markdown tables.
//!
//! The molecules are generated, so the timing needs no input: `nx × ny ×
//! nz` atoms on a simple cubic lattice of spacing 2.8 bohr (a C–O bond is
//! 2.7), each displaced by up to 0.3 bohr per Cartesian component, its
//! element drawn from H, C and O with weights 2 : 1 : 1, both from a
//! SplitMix64 stream seeded 5291 (`lattice`). The directions `a` and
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
//! **A real functional** ([`KS_CASES`]: the level-1 molecules). Each
//! molecule's cc-pVDZ, the tree's, placed on its nuclei, and `D = C Cᵀ`
//! with C `nao × 2 nao`, entries uniform in [−1, 1] over `sqrt(2 nao)`
//! from a SplitMix64 stream seeded 5597, as `tests/ks_gradient.rs` draws
//! it. The calls, for `lda,vwn` and `pbe,pbe` ([`FUNCTIONALS`]):
//! [`vxc`] (E_xc and V_xc) and [`ks_gradient::gradient`], each on
//! [`MolecularGrid::restricted`] to its points under the same rule as
//! above. Then, over the same points on 1 thread, the split of one call's
//! cost by running its pieces apart, chunk by chunk of [`CHUNK`]: the AO
//! block ([`Ao::eval_chunk`], to the call's order), the density
//! ([`ks_density::chunk`]), the functional ([`Functional::eval`] at each
//! point) and, for the gradient, the weight term ([`weight_term`] at the
//! points' `e`); the rest of the call's 1-thread time, the difference of
//! the two runs, is its own pass, V's product or the explicit and riding
//! terms. Each molecule's line gives
//! its AO count, the dense AO block over the whole grid at each order, and
//! the share of its AO values `|φ| < 1e-15` and `< 1e-10` (over the points
//! `lda,vwn`'s E_xc is timed on), what screening could skip.
//!
//! **The density screen's error** ([`SCREENS`], the `screen` part), no
//! timing: on each level-1 molecule and at each τ, against τ = 0 on the
//! same points, the lists' mean and largest length
//! ([`Neighbours::screened`]), the largest change of a point's partition
//! weight `w_P`, and the changes in `N = Σ_g w_g ρ_g` and in `lda,vwn`'s
//! `E_xc` ([`MolecularGrid::screened`]) at the real functional's D.
//!
//! `cargo run --release --bin grid_timings [limit] [all|weights|ks|screen]`:
//! the limit in seconds, and the part to run (default all, which leaves
//! `screen` out): the weights' and model functional's tables, the real
//! functional's, or the screen's.

mod lattice;

use std::process::ExitCode;

use fb_core::error_handling::Result;
use fb_grid::ao::{Ao, components};
use fb_grid::becke::Scheme;
use fb_grid::becke_d1::{Riding, weight_d1_local};
use fb_grid::becke_d2::weight_d2_times_local;
use fb_grid::becke_d3::weight_d3_times_local;
use fb_grid::ks::{order, vxc};
use fb_grid::ks_density::{self, CHUNK};
use fb_grid::ks_gradient;
use fb_grid::molecule::MolecularGrid;
use fb_grid::neighbours::Neighbours;
use fb_grid::response::{cubic_times, gradient, hessian_times, weight_term};
use fb_grid::xc::Functional;
use lattice::{Stream, cc_pvdz, lattice, on, timed};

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

/// The molecules the real functional is timed on: [`CASES`]' level-1
/// lattices.
const KS_CASES: [[usize; 3]; 4] = [[4, 3, 2], [4, 4, 3], [6, 4, 4], [6, 6, 4]];
/// The real functionals, and their names as PySCF spells them.
const FUNCTIONALS: [(Functional, &str); 2] = [
    (Functional::SlaterVwn5, "lda,vwn"),
    (Functional::Pbe, "pbe,pbe"),
];
/// The density screen's thresholds τ, beside 0.
const SCREENS: [f64; 4] = [1e-6, 1e-5, 1e-4, 1e-3];
/// The real functional's calls, in the tables' order.
const KS_CALLS: [&str; 2] = [
    "E_xc and V_xc, `ks::vxc`",
    "xc gradient, `ks_gradient::gradient`",
];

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
    fn new(shape: [usize; 3], level: usize, threads: usize) -> Result<(Self, [f64; 2])> {
        let mut rng = Stream(5291);
        let (z, nuclei) = lattice(shape, &mut rng);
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

/// One call's times under the strided rule (module doc, "One call
/// first"): every `stride`th point timed, `kept` of them, on 1 thread and
/// on every thread.
struct Timing {
    stride: usize,
    kept: usize,
    one: f64,
    many: f64,
}

impl Timing {
    /// The call's row of its molecule's table: whole-grid times, scaled by
    /// `points / kept`.
    fn row(&self, name: &str, points: usize) -> String {
        let scale = points as f64 / self.kept as f64;
        let timed = if self.stride == 1 {
            "all".to_string()
        } else {
            format!("1 in {}, × {scale:.2}", self.stride)
        };
        format!(
            "| {name} | {timed} | {:.2} | {:.2} | {:.1} |",
            self.one * scale,
            self.many * scale,
            self.one / self.many
        )
    }
}

/// Times `time` (a call over every `stride`th of `points` points, its
/// seconds and a by-product) by the strided rule: probed on 1 thread over
/// [`PROBE`] points, then on 1 thread and on `threads` at the least stride
/// whose estimate is under `limit`; the by-product of the 1-thread run.
fn measure<T: Send>(
    points: usize,
    threads: usize,
    limit: f64,
    time: impl Fn(usize) -> Result<(f64, T)> + Sync,
) -> Result<(Timing, T)> {
    let probe = points.div_ceil(PROBE);
    let (t, _) = on(1, || time(probe))?;
    let estimate = t * points as f64 / points.div_ceil(probe) as f64;
    let stride = if estimate <= limit {
        1
    } else {
        (estimate / limit).ceil() as usize
    };
    let (one, by) = on(1, || time(stride))?;
    let (many, _) = on(threads, || time(stride))?;
    let timing = Timing {
        stride,
        kept: points.div_ceil(stride),
        one,
        many,
    };
    Ok((timing, by))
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
        let (timing, stats) = measure(points, threads, limit, |stride| case.time(call, stride))?;
        if let Some(s) = stats {
            lists = s;
        }
        micros[call] = 1e6 * timing.one / timing.kept as f64;
        println!("{}", timing.row(name, points));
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

/// A seeded `D = C Cᵀ` (module doc, "A real functional"), `nao × nao`.
fn density_matrix(nao: usize) -> Vec<f64> {
    let mut rng = Stream(5597);
    let m = 2 * nao;
    let scale = (m as f64).sqrt();
    let c: Vec<f64> = (0..nao * m)
        .map(|_| rng.uniform(-1.0, 1.0) / scale)
        .collect();
    let mut dm = vec![0.0; nao * nao];
    for column in c.chunks_exact(nao) {
        for (nu, &c_nu) in column.iter().enumerate() {
            for (d, &c_mu) in dm[nao * nu..][..nao].iter_mut().zip(column) {
                *d += c_mu * c_nu;
            }
        }
    }
    dm
}

/// One real-functional call's 1-thread time split by piece (module doc):
/// seconds in the AO block, the density, the functional and the weight
/// term (0 for E_xc), and the AO values counted below 1e-15 and 1e-10 in
/// `|φ|` and in all.
struct Split {
    seconds: [f64; 4],
    small: [usize; 2],
    values: usize,
}

/// `functional`'s call `call` (an index into [`KS_CALLS`]) run piece by
/// piece on `grid`, serially, chunk by chunk.
fn split(
    grid: &MolecularGrid,
    ao: &Ao<'_>,
    dm: &[f64],
    functional: Functional,
    call: usize,
) -> Result<Split> {
    let nao = ao.nao();
    let density_order = order(functional);
    let ao_order = density_order + call;
    let (mut values, mut phi_d) = (Vec::new(), Vec::new());
    let mut out = Split {
        seconds: [0.0; 4],
        small: [0; 2],
        values: 0,
    };
    let mut e = Vec::with_capacity(grid.points.len());
    for points in grid.points.chunks(CHUNK) {
        let n = points.len();
        values.resize(n * nao * components(ao_order), 0.0);
        phi_d.resize(n * nao, 0.0);
        let (t, ()) = timed(|| ao.eval_chunk(points, ao_order, &mut values));
        out.seconds[0] += t;
        let (t, density) =
            timed(|| ks_density::chunk(&values, n, nao, density_order, dm, &mut phi_d));
        out.seconds[1] += t;
        let (t, xc) = timed(|| {
            (0..n)
                .map(|p| {
                    let sigma = density.sigma.get(p).copied().unwrap_or(0.0);
                    functional.eval(density.rho[p], sigma)
                })
                .collect::<Vec<_>>()
        });
        out.seconds[2] += t;
        e.extend(xc.iter().map(|x| x.e));
        for &v in &values[..n * nao] {
            out.small[0] += usize::from(v.abs() < 1e-15);
            out.small[1] += usize::from(v.abs() < 1e-10);
        }
        out.values += n * nao;
    }
    if call == 1 {
        let (t, weight) = timed(|| weight_term(grid, &e));
        weight?;
        out.seconds[3] = t;
    }
    Ok(out)
}

/// One real-functional row of the per-point tables: the molecule, the
/// functional's name and call, and µs per point on 1 thread: the call's,
/// its AO block, density, functional, the rest, and its weight term.
struct KsPerPoint {
    atoms: usize,
    nao: usize,
    points: usize,
    name: &'static str,
    call: usize,
    micros: [f64; 6],
}

/// Times one molecule's real-functional calls and prints its table.
fn ks_molecule(shape: [usize; 3], threads: usize, limit: f64) -> Result<Vec<KsPerPoint>> {
    let (case, _) = Case::new(shape, 1, threads)?;
    let basis = cc_pvdz(&case.z, &case.nuclei)?;
    let ao = Ao::new(&basis);
    let nao = ao.nao();
    let dm = density_matrix(nao);
    let points = case.grid.points.len();
    let gb = |order: usize| (points * nao * components(order) * 8) as f64 / 1e9;
    let restrict = |stride: usize| {
        let keep: Vec<bool> = (0..points).map(|i| i % stride == 0).collect();
        case.grid.restricted(&keep)
    };
    let mut rows = Vec::new();
    let mut table = Vec::new();
    let mut small = String::new();
    for (functional, name) in FUNCTIONALS {
        for (call, label) in KS_CALLS.iter().enumerate() {
            let time = |stride: usize| -> Result<(f64, ())> {
                let grid = restrict(stride);
                if call == 0 {
                    let (t, v) = timed(|| vxc(&grid, &ao, &dm, functional));
                    v?;
                    Ok((t, ()))
                } else {
                    let (t, g) = timed(|| ks_gradient::gradient(&grid, &basis, &dm, functional));
                    g?;
                    Ok((t, ()))
                }
            };
            let (timing, ()) = measure(points, threads, limit, time)?;
            table.push(timing.row(&format!("{label}, `{name}`"), points));
            let pieces = on(1, || {
                split(&restrict(timing.stride), &ao, &dm, functional, call)
            })?;
            if small.is_empty() {
                let share = |k: usize| 100.0 * pieces.small[k] as f64 / pieces.values as f64;
                small = format!(
                    "AO values |φ| < 1e-15: {:.1}%, < 1e-10: {:.1}%, over {} points",
                    share(0),
                    share(1),
                    timing.kept
                );
            }
            let per = |t: f64| 1e6 * t / timing.kept as f64;
            let [ao_s, density_s, xc_s, weight_s] = pieces.seconds;
            let rest = timing.one - ao_s - density_s - xc_s - weight_s;
            rows.push(KsPerPoint {
                atoms: case.z.len(),
                nao,
                points,
                name,
                call,
                micros: [timing.one, ao_s, density_s, xc_s, rest, weight_s].map(per),
            });
        }
    }
    println!(
        "{} atoms, level 1, {points} points, cc-pVDZ, nao = {nao}; the dense AO block over the \
         whole grid: {:.2} GB (values), {:.2} GB (and ∇φ), {:.2} GB (and ∇∇φ); {small}",
        case.z.len(),
        gb(0),
        gb(1),
        gb(2)
    );
    println!();
    println!("| call | points timed | 1 thread (s) | {threads} threads (s) | speed-up |");
    println!("|---|---|---:|---:|---:|");
    for row in &table {
        println!("{row}");
    }
    println!();
    Ok(rows)
}

/// Prints the real functional's per-point tables, one per call, with the
/// power fitted to each functional's rows.
fn ks_tables(rows: &[KsPerPoint]) {
    let cell = |x: f64| {
        if x < 10.0 {
            format!("{x:.2}")
        } else {
            format!("{x:.0}")
        }
    };
    for (call, label) in KS_CALLS.iter().enumerate() {
        let (rest, weight) = if call == 0 {
            ("V's product", "")
        } else {
            ("explicit + riding", " | weight term")
        };
        let columns = if call == 0 { 5 } else { 6 };
        println!(
            "{label}: one point's cost on 1 thread (µs), the 1-thread time over the points timed, \
             and its pieces run apart."
        );
        println!();
        println!(
            "| atoms | nao | points | functional | the call | AO block | density | functional | {rest}{weight} |"
        );
        println!("|---:|---:|---:|---|{}", "---:|".repeat(columns));
        for row in rows.iter().filter(|r| r.call == call) {
            let micros: Vec<String> = row.micros[..columns].iter().map(|&x| cell(x)).collect();
            println!(
                "| {} | {} | {} | `{}` | {} |",
                row.atoms,
                row.nao,
                row.points,
                row.name,
                micros.join(" | ")
            );
        }
        for (_, name) in FUNCTIONALS {
            let mine: Vec<&KsPerPoint> = rows
                .iter()
                .filter(|r| r.call == call && r.name == name)
                .collect();
            let atoms: Vec<f64> = mine.iter().map(|r| r.atoms as f64).collect();
            let fits: Vec<String> = (0..columns)
                .map(|c| {
                    // The rest is a difference of two runs, and can be
                    // below their noise: no power is fitted to a value <= 0.
                    let y: Vec<f64> = mine.iter().map(|r| r.micros[c]).collect();
                    if y.iter().all(|&y| y > 0.0) {
                        format!("N^{:.2}", power(&atoms, &y))
                    } else {
                        "—".to_string()
                    }
                })
                .collect();
            println!("| fitted power, `{name}` | | | | {} |", fits.join(" | "));
        }
        println!();
    }
}

/// The weights' and the model functional's tables (module doc).
fn weights(threads: usize, limit: f64) -> Result<()> {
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
    println!();
    Ok(())
}

/// The density screen's error on the level-1 molecules (module doc), a row
/// a molecule and τ.
fn screens() -> Result<()> {
    println!("| atoms | τ | mean list | n_max | max abs Δw | ΔN | ΔN / N | ΔE_xc (Eh) |");
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|");
    for shape in KS_CASES {
        let (case, _) = Case::new(shape, 1, 1)?;
        let (z, nuclei) = (&case.z, &case.nuclei);
        let basis = cc_pvdz(z, nuclei)?;
        let ao = Ao::new(&basis);
        let dm = density_matrix(ao.nao());
        let rho = ks_density::density(&ao, &dm, &case.grid.points, 0).rho;
        let energy: Vec<f64> = rho
            .iter()
            .map(|&rho| Functional::SlaterVwn5.eval(rho, 0.0).e)
            .collect();
        let sum = |w: &[f64], f: &[f64]| w.iter().zip(f).map(|(w, f)| w * f).sum::<f64>();
        let exact = &case.grid.weights;
        let electrons = sum(exact, &rho);
        for tau in [0.0].into_iter().chain(SCREENS) {
            let grid = MolecularGrid::screened(z, nuclei, 1, Scheme::Ssf, tau)?;
            let lists = Neighbours::screened(z, nuclei, Scheme::Ssf, &case.riding, tau)?;
            let change: Vec<f64> = grid.weights.iter().zip(exact).map(|(a, b)| a - b).collect();
            let volumes = (0..z.len()).flat_map(|p| &grid.stamp(p).weights);
            let largest = change
                .iter()
                .zip(volumes)
                .fold(0.0f64, |m, (d, v)| m.max((d / v).abs()));
            let dn = sum(&change, &rho);
            println!(
                "| {} | {tau:.0e} | {:.2} | {} | {largest:.1e} | {dn:.1e} | {:.1e} | {:.1e} |",
                z.len(),
                lists.offsets()[lists.points()] as f64 / lists.points() as f64,
                lists.n_max(),
                dn / electrons,
                // An empty change sums to −0.
                sum(&change, &energy) + 0.0
            );
        }
    }
    Ok(())
}

/// The tables of `part` (`"all"`, `"weights"`, `"ks"` or `"screen"`) under
/// `limit`.
fn run(limit: f64, part: &str) -> Result<()> {
    if part == "screen" {
        return screens();
    }
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    println!("Under SSF; a call estimated past {limit} s on 1 thread runs on strided points.");
    println!();
    if part != "ks" {
        weights(threads, limit)?;
    }
    if part != "weights" {
        let mut rows = Vec::new();
        for shape in KS_CASES {
            rows.extend(ks_molecule(shape, threads, limit)?);
        }
        ks_tables(&rows);
    }
    Ok(())
}

fn main() -> ExitCode {
    let (mut limit, mut part) = (LIMIT, "all".to_string());
    for arg in std::env::args().skip(1) {
        if ["all", "weights", "ks", "screen"].contains(&arg.as_str()) {
            part = arg;
            continue;
        }
        match arg.parse::<f64>() {
            Ok(l) if l > 0.0 => limit = l,
            Ok(l) => {
                eprintln!("grid_timings: the limit {l} is not positive");
                return ExitCode::FAILURE;
            }
            Err(e) => {
                eprintln!(
                    "grid_timings: {arg:?} is no part (all, weights, ks, screen) and no limit: {e}"
                );
                return ExitCode::FAILURE;
            }
        }
    }
    match run(limit, &part) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("grid_timings: {e}");
            ExitCode::FAILURE
        }
    }
}
