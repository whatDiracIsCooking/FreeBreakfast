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
//! [`vxc_masked`] (E_xc and V_xc), [`gradient_masked`](ks_gradient::gradient_masked)
//! and one [`KsKernel::apply`] at a second seeded matrix, the kernel built
//! outside the timing; each dense and then over a chunk's surviving AOs at
//! [`CUTOFF`] ([`MASKS`]), on [`MolecularGrid::restricted`] to its points.
//! The rule is the one above but **by whole chunks** of [`CHUNK`]
//! consecutive points, 1 chunk in k, first timed on [`KS_PROBE`] of them:
//! a mask is a chunk's, and a chunk of points strided apart would reach
//! more AOs than any the whole grid has. Then, over the same points on 1
//! thread, the split of one call's cost by running its pieces apart, chunk
//! by chunk: the AO block ([`Ao::eval_chunk`], or the mask and
//! [`Ao::eval_chunk_masked`], to the call's order), the density
//! ([`ks_density::chunk`], the matrix over the surviving AOs gathered in
//! it), the functional ([`Functional::eval`] at each point; the kernel's
//! second partials are kept, so its call has none) and, for the gradient,
//! the weight term ([`weight_term`] at the points' `e`); the rest of the
//! call's 1-thread time, the difference of the two runs, is its own pass,
//! V's product or the explicit and riding terms. The AOs beside them are a
//! chunk's, a mean over the chunks timed. Each molecule's line gives its AO
//! count, the dense AO block over the whole grid at each order, and the
//! share of its AO values `|φ| < 1e-15` and `< 1e-10` (over the points
//! `lda,vwn`'s dense E_xc is timed on). The neighbour lists' build over the
//! same molecules, under the first rule, is a table of its own.
//!
//! **The density screen's error** ([`SCREENS`], the `screen` part), no
//! timing: on each level-1 molecule and at each τ, against τ = 0 on the
//! same points, the lists' mean and largest length
//! ([`Neighbours::screened`]), the largest change of a point's partition
//! weight `w_P`, and the changes in `N = Σ_g w_g ρ_g` and in `lda,vwn`'s
//! `E_xc` ([`MolecularGrid::screened`]) at the real functional's D.
//!
//! `cargo run --release --bin grid_timings [limit] [all|weights|ks|screen] [atoms=N]`:
//! the limit in seconds, the part to run (default all, which leaves `screen`
//! out): the weights' and model functional's tables, the real functional's,
//! or the screen's; and the largest molecule to run (default every one).

mod lattice;

use std::process::ExitCode;

use fb_basis::BasisSet;
use fb_core::error_handling::Result;
use fb_grid::ao::{Ao, components};
use fb_grid::becke::Scheme;
use fb_grid::becke_d1::{Riding, weight_d1_local};
use fb_grid::becke_d2::weight_d2_times_local;
use fb_grid::becke_d3::weight_d3_times_local;
use fb_grid::ks::{order, vxc_masked};
use fb_grid::ks_density::{self, CHUNK};
use fb_grid::ks_gradient;
use fb_grid::ks_kernel::KsKernel;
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
const KS_CALLS: [&str; 3] = [
    "E_xc and V_xc, `ks::vxc`",
    "xc gradient, `ks_gradient::gradient`",
    "one `KsKernel::apply`",
];
/// The AO cutoff of the masked calls.
const CUTOFF: f64 = 1e-10;
/// The AOs a real functional's call runs over, and their name in the tables:
/// every one, or a chunk's that can exceed [`CUTOFF`].
const MASKS: [(Option<f64>, &str); 2] = [(None, "dense"), (Some(CUTOFF), "masked")];
/// The chunks a real functional's call is first timed on.
const KS_PROBE: usize = 16;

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

    /// The grid's points of every `stride`th run of `grain`.
    fn strided(&self, grain: usize, stride: usize) -> MolecularGrid {
        let keep: Vec<bool> = (0..self.grid.points.len())
            .map(|i| kept(i, grain, stride))
            .collect();
        self.grid.restricted(&keep)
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
        let grid = self.strided(1, stride);
        let t = match call {
            4 => timed(|| gradient(&grid).map(drop)),
            5 => timed(|| hessian_times(&grid, b).map(drop)),
            _ => timed(|| cubic_times(&grid, a, b).map(drop)),
        };
        t.1?;
        Ok((t.0, None))
    }
}

/// Whether point `i` is in one of every `stride`th run of `grain` points.
fn kept(i: usize, grain: usize, stride: usize) -> bool {
    (i / grain).is_multiple_of(stride)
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

/// Times `time` (a call over every `stride`th run of `grain` of `points`
/// points, its seconds and a by-product) by the strided rule: probed on 1
/// thread over `probe` runs, then on 1 thread and on `threads` at the least stride
/// whose estimate is under `limit`; the by-product of the 1-thread run.
fn measure<T: Send>(
    points: usize,
    (grain, probe): (usize, usize),
    threads: usize,
    limit: f64,
    time: impl Fn(usize) -> Result<(f64, T)> + Sync,
) -> Result<(Timing, T)> {
    let count = |stride| (0..points).filter(|&i| kept(i, grain, stride)).count();
    let probe = points.div_ceil(grain).div_ceil(probe);
    let (t, _) = on(1, || time(probe))?;
    let estimate = t * points as f64 / count(probe) as f64;
    let stride = if estimate <= limit {
        1
    } else {
        (estimate / limit).ceil() as usize
    };
    let (one, by) = on(1, || time(stride))?;
    let (many, _) = on(threads, || time(stride))?;
    let timing = Timing {
        stride,
        kept: count(stride),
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
        let (timing, stats) = measure(points, (1, PROBE), threads, limit, |stride| {
            case.time(call, stride)
        })?;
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

/// [`power`]'s `N^x`, or a dash where there is none to fit: fewer than two
/// sizes, or a value that is not positive.
fn fitted(x: &[f64], y: &[f64]) -> String {
    if x.len() > 1 && y.iter().all(|&y| y > 0.0) {
        format!("N^{:.2}", power(x, y))
    } else {
        "—".to_string()
    }
}

/// `x` to two places under 10, to none past it.
fn cell(x: f64) -> String {
    if x.abs() < 10.0 {
        format!("{x:.2}")
    } else {
        format!("{x:.0}")
    }
}

/// `D = C Cᵀ` from `seed` (module doc, "A real functional"), `nao × nao`.
fn density_matrix(nao: usize, seed: u64) -> Vec<f64> {
    let mut rng = Stream(seed);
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
/// term (0 where the call has none), the AO values counted below 1e-15 and
/// 1e-10 in `|φ|` and in all, and the AOs of a chunk, a mean.
struct Split {
    seconds: [f64; 4],
    small: [usize; 2],
    values: usize,
    aos: f64,
}

/// What a real functional's calls take of one molecule: its AOs, D, and
/// the kernel's δD.
struct KsInput<'a> {
    ao: Ao<'a>,
    basis: &'a BasisSet,
    dm: Vec<f64>,
    dd: Vec<f64>,
}

/// One call of the real functional's tables: an index into [`KS_CALLS`],
/// one into [`MASKS`], and the functional with its name.
#[derive(Clone, Copy)]
struct KsCall {
    call: usize,
    mask: usize,
    functional: Functional,
    name: &'static str,
}

impl KsCall {
    /// Every call, a functional and a mask at a time.
    fn all() -> impl Iterator<Item = Self> {
        FUNCTIONALS.into_iter().flat_map(|(functional, name)| {
            (0..MASKS.len()).flat_map(move |mask| {
                (0..KS_CALLS.len()).map(move |call| Self {
                    call,
                    mask,
                    functional,
                    name,
                })
            })
        })
    }

    /// The call's seconds on `grid`.
    fn time(self, grid: &MolecularGrid, input: &KsInput<'_>) -> Result<f64> {
        let (functional, cutoff) = (self.functional, MASKS[self.mask].0);
        let (ao, dm) = (&input.ao, &input.dm);
        match self.call {
            0 => {
                let (t, v) = timed(|| vxc_masked(grid, ao, dm, functional, cutoff));
                v?;
                Ok(t)
            }
            1 => {
                let basis = input.basis;
                let (t, g) =
                    timed(|| ks_gradient::gradient_masked(grid, basis, dm, functional, cutoff));
                g?;
                Ok(t)
            }
            _ => {
                let kernel = KsKernel::masked(grid, ao, dm, functional, cutoff);
                Ok(timed(|| std::hint::black_box(kernel.apply(&input.dd))).0)
            }
        }
    }

    /// The call run piece by piece on `grid`, serially, chunk by chunk.
    fn split(self, grid: &MolecularGrid, input: &KsInput<'_>) -> Result<Split> {
        let (ao, all) = (&input.ao, input.ao.nao());
        let dm = if self.call == 2 { &input.dd } else { &input.dm };
        let density_order = order(self.functional);
        let ao_order = density_order + usize::from(self.call == 1);
        let screen = MASKS[self.mask].0.map(|cutoff| ao.screen(ao_order, cutoff));
        let (mut values, mut phi_d, mut sub) = (Vec::new(), Vec::new(), Vec::new());
        let mut out = Split {
            seconds: [0.0; 4],
            small: [0; 2],
            values: 0,
            aos: 0.0,
        };
        let mut e = Vec::with_capacity(grid.points.len());
        for points in grid.points.chunks(CHUNK) {
            let n = points.len();
            let (t, mask) = timed(|| {
                let mask = screen.as_ref().map(|screen| screen.mask(points));
                let nao = mask.as_ref().map_or(all, |mask| mask.aos().len());
                values.resize(n * nao * components(ao_order), 0.0);
                match &mask {
                    None => ao.eval_chunk(points, ao_order, &mut values),
                    Some(mask) => ao.eval_chunk_masked(points, ao_order, mask, &mut values),
                }
                mask
            });
            out.seconds[0] += t;
            let nao = mask.as_ref().map_or(all, |mask| mask.aos().len());
            let (t, density) = timed(|| {
                phi_d.resize(n * nao, 0.0);
                let dm = match &mask {
                    None => dm,
                    Some(mask) => {
                        sub.clear();
                        for &nu in mask.aos() {
                            let column = &dm[all * nu..][..all];
                            sub.extend(mask.aos().iter().map(|&mu| column[mu]));
                        }
                        &sub
                    }
                };
                ks_density::chunk(&values, n, nao, density_order, dm, &mut phi_d)
            });
            out.seconds[1] += t;
            if self.call < 2 {
                let (t, xc) = timed(|| {
                    (0..n)
                        .map(|p| {
                            let sigma = density.sigma.get(p).copied().unwrap_or(0.0);
                            self.functional.eval(density.rho[p], sigma)
                        })
                        .collect::<Vec<_>>()
                });
                out.seconds[2] += t;
                e.extend(xc.iter().map(|x| x.e));
            }
            for &v in &values[..n * nao] {
                out.small[0] += usize::from(v.abs() < 1e-15);
                out.small[1] += usize::from(v.abs() < 1e-10);
            }
            out.values += n * nao;
        }
        out.aos = out.values as f64 / grid.points.len() as f64;
        if self.call == 1 {
            let (t, weight) = timed(|| weight_term(grid, &e));
            weight?;
            out.seconds[3] = t;
        }
        Ok(out)
    }
}

/// One real-functional row of the per-point tables: the molecule, the
/// call, the AOs of a chunk, and µs per point on 1 thread: the call's, its
/// AO block, density, functional, the rest, and its weight term.
struct KsPerPoint {
    atoms: usize,
    nao: usize,
    points: usize,
    call: KsCall,
    aos: f64,
    micros: [f64; 6],
}

/// One molecule's row of the neighbour lists' table, and the values its
/// powers are fitted to: the atoms, the mean list and µs per point on 1
/// thread.
struct ListsRow {
    row: String,
    atoms: f64,
    mean: f64,
    micros: f64,
}

/// Times the build of one molecule's neighbour lists.
fn lists_row(case: &Case, threads: usize, limit: f64) -> Result<ListsRow> {
    let (atoms, points) = (case.z.len(), case.riding.len());
    let time = |stride| case.time(0, stride);
    let (timing, stats) = measure(points, (1, PROBE), threads, limit, time)?;
    let (mean, n_max) = stats.expect("the lists' call has its lengths");
    let micros = 1e6 * timing.one / timing.kept as f64;
    let seconds = timing.row(&format!("{atoms} | {points}"), points);
    Ok(ListsRow {
        row: format!("{seconds} {mean:.2} | {n_max} | {} |", cell(micros)),
        atoms: atoms as f64,
        mean,
        micros,
    })
}

/// Times one molecule's real-functional calls and prints its table; its
/// per-point rows and its neighbour lists' row.
fn ks_molecule(
    shape: [usize; 3],
    threads: usize,
    limit: f64,
) -> Result<(Vec<KsPerPoint>, ListsRow)> {
    let (case, _) = Case::new(shape, 1, threads)?;
    let lists = lists_row(&case, threads, limit)?;
    let basis = cc_pvdz(&case.z, &case.nuclei)?;
    let ao = Ao::new(&basis);
    let nao = ao.nao();
    let input = KsInput {
        ao,
        basis: &basis,
        dm: density_matrix(nao, 5597),
        dd: density_matrix(nao, 5598),
    };
    let points = case.grid.points.len();
    let gb = |order: usize| (points * nao * components(order) * 8) as f64 / 1e9;
    let mut rows = Vec::new();
    let mut table = Vec::new();
    let mut small = String::new();
    for call in KsCall::all() {
        let time = |stride| Ok((call.time(&case.strided(CHUNK, stride), &input)?, ()));
        let (timing, ()) = measure(points, (CHUNK, KS_PROBE), threads, limit, time)?;
        let (label, mask) = (KS_CALLS[call.call], MASKS[call.mask].1);
        table.push(timing.row(&format!("{label}, `{}`, {mask}", call.name), points));
        let grid = case.strided(CHUNK, timing.stride);
        let pieces = on(1, || call.split(&grid, &input))?;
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
            call,
            aos: pieces.aos,
            micros: [timing.one, ao_s, density_s, xc_s, rest, weight_s].map(per),
        });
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
    Ok((rows, lists))
}

/// Prints the real functional's per-point tables, one per call, with the
/// power fitted to the rows of each functional and mask.
fn ks_tables(rows: &[KsPerPoint]) {
    for (call, label) in KS_CALLS.iter().enumerate() {
        // The pieces the call has, of [`KsPerPoint::micros`].
        let (names, pieces): (&str, &[usize]) = match call {
            0 => (
                "AO block | density | functional | V's product",
                &[0, 1, 2, 3, 4],
            ),
            1 => (
                "AO block | density | functional | explicit + riding | weight term",
                &[0, 1, 2, 3, 4, 5],
            ),
            _ => ("AO block | density | V's product", &[0, 1, 2, 4]),
        };
        println!(
            "{label}: one point's cost on 1 thread (µs), the 1-thread time over the points timed, \
             and its pieces run apart; the AOs are a chunk's, a mean."
        );
        println!();
        println!("| atoms | nao | points | functional | AOs taken | AOs | the call | {names} |");
        println!(
            "|---:|---:|---:|---|---|---:|{}",
            "---:|".repeat(pieces.len())
        );
        for row in rows.iter().filter(|r| r.call.call == call) {
            let micros: Vec<String> = pieces.iter().map(|&k| cell(row.micros[k])).collect();
            println!(
                "| {} | {} | {} | `{}` | {} | {:.0} | {} |",
                row.atoms,
                row.nao,
                row.points,
                row.call.name,
                MASKS[row.call.mask].1,
                row.aos,
                micros.join(" | ")
            );
        }
        for (_, name) in FUNCTIONALS {
            for (mask, (_, taken)) in MASKS.iter().enumerate() {
                let mine: Vec<&KsPerPoint> = rows
                    .iter()
                    .filter(|r| (r.call.call, r.call.mask, r.call.name) == (call, mask, name))
                    .collect();
                let atoms: Vec<f64> = mine.iter().map(|r| r.atoms as f64).collect();
                let fit = |of: &dyn Fn(&KsPerPoint) -> f64| {
                    let y: Vec<f64> = mine.iter().map(|r| of(r)).collect();
                    fitted(&atoms, &y)
                };
                // The rest is a difference of two runs, and can be below
                // their noise: no power is fitted to a value <= 0.
                let fits: Vec<String> = pieces.iter().map(|&k| fit(&|r| r.micros[k])).collect();
                println!(
                    "| fitted power | | | `{name}` | {taken} | {} | {} |",
                    fit(&|r| r.aos),
                    fits.join(" | ")
                );
            }
        }
        println!();
    }
}

/// Prints the neighbour lists' table, with its fitted powers.
fn lists_table(rows: &[ListsRow], threads: usize) {
    println!("The neighbour lists' build, `Neighbours::new` over the cell list:");
    println!();
    println!(
        "| atoms | points | points timed | 1 thread (s) | {threads} threads (s) | speed-up | mean \
         list | n_max | a point on 1 thread (µs) |"
    );
    println!("|---:|---:|---|---:|---:|---:|---:|---:|---:|");
    for row in rows {
        println!("{}", row.row);
    }
    let of = |value: fn(&ListsRow) -> f64| rows.iter().map(value).collect::<Vec<f64>>();
    let atoms = of(|r| r.atoms);
    println!(
        "| fitted power | | | | | | {} | | {} |",
        fitted(&atoms, &of(|r| r.mean)),
        fitted(&atoms, &of(|r| r.micros))
    );
    println!();
}

/// The weights' and the model functional's tables (module doc).
fn weights(threads: usize, limit: f64, largest: usize) -> Result<()> {
    let mut rows = Vec::new();
    let within = |shape: &[usize; 3]| shape.iter().product::<usize>() <= largest;
    for (shape, level) in CASES.into_iter().filter(|(shape, _)| within(shape)) {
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
            fitted(&atoms, &y)
        })
        .collect();
    let means: Vec<f64> = level1.iter().map(|r| r.lists.0).collect();
    println!(
        "| fitted power, level 1 | | | {} | | {} |",
        fitted(&atoms, &means),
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

/// The density screen's error on the level-1 molecules of up to `largest`
/// atoms (module doc), a row a molecule and τ.
fn screens(largest: usize) -> Result<()> {
    println!("| atoms | τ | mean list | n_max | max abs Δw | ΔN | ΔN / N | ΔE_xc (Eh) |");
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|");
    let within = |shape: &[usize; 3]| shape.iter().product::<usize>() <= largest;
    for shape in KS_CASES.into_iter().filter(within) {
        let (case, _) = Case::new(shape, 1, 1)?;
        let (z, nuclei) = (&case.z, &case.nuclei);
        let basis = cc_pvdz(z, nuclei)?;
        let ao = Ao::new(&basis);
        let dm = density_matrix(ao.nao(), 5597);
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
/// `limit`, of the molecules of up to `largest` atoms.
fn run(limit: f64, part: &str, largest: usize) -> Result<()> {
    if part == "screen" {
        return screens(largest);
    }
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    println!("Under SSF; a call estimated past {limit} s on 1 thread runs on strided points.");
    println!();
    if part != "ks" {
        weights(threads, limit, largest)?;
    }
    if part != "weights" {
        let (mut rows, mut lists) = (Vec::new(), Vec::new());
        let within = |shape: &[usize; 3]| shape.iter().product::<usize>() <= largest;
        for shape in KS_CASES.into_iter().filter(within) {
            let (calls, build) = ks_molecule(shape, threads, limit)?;
            rows.extend(calls);
            lists.push(build);
        }
        ks_tables(&rows);
        lists_table(&lists, threads);
    }
    Ok(())
}

fn main() -> ExitCode {
    let (mut limit, mut part, mut largest) = (LIMIT, "all".to_string(), usize::MAX);
    for arg in std::env::args().skip(1) {
        if ["all", "weights", "ks", "screen"].contains(&arg.as_str()) {
            part = arg;
            continue;
        }
        if let Some(Ok(n)) = arg.strip_prefix("atoms=").map(str::parse) {
            largest = n;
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
                    "grid_timings: {arg:?} is no part (all, weights, ks, screen), no atoms=N and no limit: {e}"
                );
                return ExitCode::FAILURE;
            }
        }
    }
    match run(limit, &part, largest) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("grid_timings: {e}");
            ExitCode::FAILURE
        }
    }
}
