//! `[casscf] earlier_input` on a card (tier 4): the CASSCF's start from
//! orbitals extrapolated over the two points before it along a step,
//! C = orth(2 C₁′ − C₀′) (`docs/step_files.md`, "The CASSCF's start"),
//! against the start from the last point's carried alone, and over four
//! points, the CI too, against over two, through
//! [`fb_steps::run`]: the step's own start, no method crate's, so its
//! subject is the chain. The points are x_k = x₀ + k (x₁ − x₀), x₁ one
//! atom moved +0.02 bohr along x, each converged from the one before
//! (`experimental/zvector_solves`' `path`).
//!
//! **The bars, by analysis, one run.**
//! - **The extrapolated start reaches the carried start's weighted energy
//!   at 1e-10 hartree**: both converge to one stationary point at
//!   `conv_tol_grad`, the energy quadratic in what each leaves (‖g‖² over
//!   H̃'s least eigenvalue, ~1e-12 at 1e-6). Its first ‖g‖ is first order
//!   in the extrapolation's error, second order in the step (the
//!   prototype's 3.5e-4 on water and 5.6e-4 on decapentaene, against the
//!   carried start's 1.3e-2 and 2.1e-2, `experimental/zvector_solves`'
//!   `casscf_start.md`): under 1e-3 and fewer macro iterations.
//! - **Over four points it is fourth order**, two orders of a 0.02 bohr
//!   step past two points': under a tenth of their first ‖g‖, in no more
//!   macro iterations. Its first CI starts from a guess fourth order in
//!   the step where two points' is `input`'s, first order: two orders and
//!   more nearer, at least two Davidson iterations at under a tenth each.
//! - **Its active orbitals end where the last point's are.** A turn θ
//!   planted in the second point, at weight −6, is 6 √2 θ = 8.5e-3 of the
//!   sum's in [`turn`], and no macro iteration undoes one. Turned back, what the
//!   answer holds is second order in the loop's rotations (6 θ times a
//!   step's overlap error, under 1e-4, squared) and the last orbitals'
//!   own non-orthonormality in this S, third order in the step (8e-6).
//! - **A poor third point leaves the two-point start**: the same
//!   arithmetic on the same files, its first ‖g‖ the two-point's to 1e-6
//!   relative, five orders over the J/K's rounding.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};
use std::path::{Path, PathBuf};

use fb_core_gpu::budget::Backing;
use fb_steps::{CasscfStep, Config, run};

use crate::common;

/// The extrapolated start's energy against the carried start's, hartree.
const RESTART_BAR: f64 = 1e-10;

/// The turn planted in the second point's active orbitals, radians, and the
/// bar on what is left of it in the answer.
const TURN: f64 = 1e-3;
const TURN_BAR: f64 = 1e-4;

/// `[casscf]`'s lines for each point of [`walk`].
struct Along<'a> {
    name: &'a str,
    /// `tests/data/` or `examples/` geometry, Angstrom.
    xyz: PathBuf,
    /// The xyz line, 0-based, of the atom moved along x.
    line: usize,
    casscf: &'a str,
    /// The points behind the last that its two starts are taken over.
    points: [usize; 2],
}

/// A walked [`Along`]: its case, its directory, and its last point's
/// index, past the most of `case.points`.
struct Walked<'a> {
    case: &'a Along<'a>,
    dir: PathBuf,
    last: usize,
}

/// One start's CASSCF at the step's last point: its weighted energy,
/// its macro iterations, its first CI's iterations, ‖g‖ at its start and
/// at its end, and the turn of its active orbitals among themselves from
/// the last step's, radians ([`turn`]).
#[derive(Debug)]
struct Started {
    energy: f64,
    macro_iterations: usize,
    ci_iterations: usize,
    start: f64,
    gradient_norm: f64,
    turn: f64,
}

impl Walked<'_> {
    /// Point `k`'s files.
    fn at(&self, k: usize) -> PathBuf {
        self.dir.join(format!("k{k}"))
    }

    /// Point `k`'s config, its `[casscf]` with `start`'s line, from
    /// `input` into `output`.
    // FULL CHAIN: each point's CASSCF starts from the files the point before
    // wrote, and its SCF is that geometry's alone.
    fn point(&self, k: usize, input: Option<PathBuf>, output: PathBuf) -> Config {
        let case = self.case;
        let text = std::fs::read_to_string(&case.xyz).unwrap();
        let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
        let fields: Vec<&str> = lines[case.line].split_whitespace().collect();
        let x: f64 = fields[1].parse().unwrap();
        let moved = x + k as f64 * 0.02 / fb_core::constants::BOHR_PER_ANGSTROM;
        lines[case.line] = format!("{} {moved:.12} {} {}", fields[0], fields[2], fields[3]);
        let at = self.dir.join(format!("x{k}.xyz"));
        std::fs::write(&at, lines.join("\n") + "\n").unwrap();
        let start = input.as_ref().map_or("", |_| "start = \"input\"\n");
        let tables = format!("[overlap]\nwrite = true\n[casscf]\n{}{start}", case.casscf);
        let mut config = common::chain_with(&at.display().to_string(), &tables);
        if input.is_some() {
            config.options_mut::<CasscfStep>().active.clear();
        }
        (config.input, config.output) = (input, Some(output));
        config
    }

    /// The last point's CASSCF from the files of `from`, the last step's
    /// first.
    fn start(&self, from: &[PathBuf]) -> Started {
        let into = common::fresh_output(&format!("casscf_extrapolated_{}_last", self.case.name));
        let mut config = self.point(self.last, Some(from[0].clone()), into.clone());
        config.options_mut::<CasscfStep>().earlier_input = from[1..].to_vec();
        let ran = run(config, Backing::Real).unwrap_or_else(|e| panic!("{}: {e}", self.case.name));
        ran.write().unwrap();
        let out = ran.plan.output(CasscfStep);
        let (n_core, n_act) = out.split();
        let started = Started {
            energy: out.energy(),
            macro_iterations: out.macro_iterations(),
            ci_iterations: out.start_ci_iterations().expect("a run's start"),
            start: out.start_gradient_norm().expect("a run's start"),
            gradient_norm: out.gradient_norm(),
            turn: turn(&into, &from[0], n_core, n_act),
        };
        println!(
            "{} k = {} from {from:?}: {started:?}",
            self.case.name, self.last
        );
        started
    }

    /// The `points` points behind the last, the last step's first.
    fn behind(&self, points: usize) -> Vec<PathBuf> {
        (1..=points).map(|back| self.at(self.last - back)).collect()
    }
}

/// A copy of the point `at` in `into`, its orbital columns `i` and `j`
/// turned into each other by `angle`, radians, one pair after another.
fn planted(at: &Path, into: PathBuf, turns: &[(usize, usize, f64)]) -> PathBuf {
    std::fs::create_dir_all(&into).unwrap();
    for file in ["casscf_ci.npy", "casscf.json"] {
        std::fs::copy(at.join(file), into.join(file)).unwrap();
    }
    let mut c = fb_io::npy::read_npy(&at.join("casscf_orbitals.npy")).unwrap();
    let n = c.shape[0];
    for &(i, j, angle) in turns {
        let (sin, cos) = angle.sin_cos();
        for row in 0..n {
            let (x, y) = (c.data[row + n * i], c.data[row + n * j]);
            c.data[row + n * i] = cos * x + sin * y;
            c.data[row + n * j] = cos * y - sin * x;
        }
    }
    fb_io::npy::write_npy(&into.join("casscf_orbitals.npy"), &c.shape, &c.data).unwrap();
    into
}

/// The turn of `into`'s active orbitals among themselves from `last`'s:
/// ‖(U − Uᵀ) / 2‖_F of their overlap U in `into`'s S.
fn turn(into: &Path, last: &Path, n_core: usize, n_act: usize) -> f64 {
    let read = |dir: &Path, file: &str| fb_io::npy::read_npy(&dir.join(file)).unwrap().data;
    let (s, c) = (read(into, "overlap.npy"), read(into, "casscf_orbitals.npy"));
    let f = read(last, "casscf_orbitals.npy");
    let n = s.len().isqrt();
    let u = |i: usize, j: usize| -> f64 {
        let (x, y) = (&c[(n_core + i) * n..][..n], &f[(n_core + j) * n..][..n]);
        (0..n * n).map(|at| x[at % n] * s[at] * y[at / n]).sum()
    };
    (0..n_act * n_act)
        .map(|at| (at % n_act, at / n_act))
        .map(|(i, j)| ((u(i, j) - u(j, i)) / 2.0).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// `case`'s points x_k = x₀ + k (x₁ − x₀), x₁ its atom at `line` moved
/// +0.02 bohr along x, each a CASSCF in cc-pVDZ over cc-pVDZ-JKFIT, k ≥ 1
/// started from k − 1's files (`start = "input"`, `active` dropped: the
/// files are in the CASSCF's own order), all but the last run.
fn walk<'a>(case: &'a Along<'a>) -> Walked<'a> {
    let dir = common::fresh_output(&format!("casscf_extrapolated_{}", case.name));
    std::fs::create_dir_all(&dir).unwrap();
    let last = case.points[1];
    let walked = Walked { case, dir, last };
    for k in 0..last {
        let input = k.checked_sub(1).map(|before| walked.at(before));
        let ran = run(walked.point(k, input, walked.at(k)), Backing::Real)
            .unwrap_or_else(|e| panic!("{} k = {k}: {e}", case.name));
        ran.write().unwrap();
    }
    walked
}

/// `walked`'s last point from each of its case's two counts of points,
/// held to one weighted energy at [`RESTART_BAR`], each converged under
/// `conv_tol_grad`.
fn converged_alike(walked: &Walked<'_>, conv_tol_grad: f64) -> (Started, Started) {
    let points = walked.case.points;
    let [fewer, more] = points.map(|points| walked.start(&walked.behind(points)));
    let miss = (more.energy - fewer.energy).abs();
    assert!(miss <= RESTART_BAR, "|dE| = {miss:e} over {RESTART_BAR:e}");
    for (points, run) in points.iter().zip([&fewer, &more]) {
        assert!(
            run.gradient_norm < conv_tol_grad,
            "over {points}: |g| {}",
            run.gradient_norm
        );
    }
    (fewer, more)
}

/// The extrapolated start against the carried one, [`converged_alike`],
/// from a first ‖g‖ at or under 1e-3, in at most `most` macro
/// iterations, fewer than the carried start's.
fn starts_closer(case: &Along<'_>, conv_tol_grad: f64, most: usize) {
    let (carried, extrapolated) = converged_alike(&walk(case), conv_tol_grad);
    assert!(
        extrapolated.start <= 1e-3,
        "first |g| {:e}",
        extrapolated.start
    );
    assert!(
        extrapolated.macro_iterations <= most
            && extrapolated.macro_iterations < carried.macro_iterations,
        "{} macro iterations, carried {}",
        extrapolated.macro_iterations,
        carried.macro_iterations
    );
}

/// Skew water's SA(3)-CAS(4,4) along a step, its first H moved: the start
/// from orbitals extrapolated over k = 0 and 1 reaches the carried
/// start's energy at k = 2 closer and sooner ([`starts_closer`]; the
/// prototype's 4 macro iterations carried, 3 extrapolated).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_extrapolated_start_starts_closer() {
    let case = Along {
        name: "water",
        xyz: Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/water_cs.xyz"),
        line: 3,
        casscf: "ncas = 4\nnelecas = 4\nnroots = 3\nconv_tol_grad = 1e-8\n",
        points: [1, 2],
    };
    starts_closer(&case, 1e-8, 3);
}

/// The same water and step, the start at k = 4 from two points and from
/// four, its CI fitted and its active orbitals turned back: a first ‖g‖
/// under a tenth of two points', in no more macro iterations, and a first
/// CI in fewer iterations. A turn planted in one point is not in the
/// answer, and a point the fit cannot use leaves the start over two.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_four_point_start_starts_closer_than_two() {
    let case = Along {
        name: "water_four",
        xyz: Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/water_cs.xyz"),
        line: 3,
        casscf: "ncas = 4\nnelecas = 4\nnroots = 3\nconv_tol_grad = 1e-8\n",
        points: [2, 4],
    };
    let walked = walk(&case);
    let (two, four) = converged_alike(&walked, 1e-8);
    assert!(
        four.start <= two.start / 10.0,
        "first |g| {:e} over four points, {:e} over two",
        four.start,
        two.start
    );
    assert!(
        four.macro_iterations <= two.macro_iterations,
        "{} macro iterations over four points, {} over two",
        four.macro_iterations,
        two.macro_iterations
    );
    assert!(
        four.ci_iterations + 2 <= two.ci_iterations,
        "the first CI in {} iterations over four points, {} over two",
        four.ci_iterations,
        two.ci_iterations
    );
    // From files of which one is planted, water's active orbitals 3 to 6.
    let from = |back: usize, name: &str, turns: &[(usize, usize, f64)]| {
        let mut behind = walked.behind(4);
        behind[back] = planted(&behind[back], walked.dir.join(name), turns);
        let started = walked.start(&behind);
        let miss = (started.energy - two.energy).abs();
        assert!(miss <= RESTART_BAR, "{name}: |dE| = {miss:e}");
        started
    };
    let turned = from(1, "turned", &[(3, 4, TURN)]);
    assert!(
        turned.turn <= TURN_BAR,
        "the active orbitals end {:e} radians from the last step's",
        turned.turn
    );
    // Two of the active orbitals over one of the file's, the other's place
    // a virtual's: the third point and the fourth are left out.
    let poor = [(3, 4, FRAC_PI_4), (4, 7, FRAC_PI_2)];
    let left = from(2, "poor", &poor);
    assert!(
        (left.start - two.start).abs() <= 1e-6 * two.start
            && left.ci_iterations == two.ci_iterations,
        "with a poor third point {left:?}, over two {two:?}"
    );
}

/// Decapentaene's SA(2)-CAS(10,10) over its π space along a step, its
/// first C moved: [`starts_closer`] in at most 3 macro iterations (the
/// prototype's 5 carried). A slow case: four decapentaene chains in
/// cc-pVDZ.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn decapentaenes_extrapolated_start_converges_in_three() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let case = Along {
        name: "decapentaene",
        xyz: common::geometry("decapentaene.xyz"),
        line: 2,
        casscf: "ncas = 10\nnelecas = 10\nnroots = 2\n\
                 active = [31, 32, 33, 34, 35, 36, 37, 42, 46, 47]\n",
        points: [1, 2],
    };
    starts_closer(&case, 1e-6, 3);
}
