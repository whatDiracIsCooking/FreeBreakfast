//! `grid_ks_timings`: host wall times of the density-fitted Kohn-Sham SCF,
//! its response and its nuclear Hessian, B3LYP in cc-pVDZ fitted in
//! cc-pVDZ-JKFIT on the SSF grid, on 1 thread and on every thread of the
//! box, printed as Markdown tables. An argument, `scf`, `response` or `open`,
//! runs one part; none runs all three. Each part ends with its own wall time.
//!
//! # `scf`
//!
//! **The molecules** are `fb_host_scf::molecules`' water, formaldehyde and
//! H2S at levels 1 and 3, and `grid_timings`' 24-atom lattice (`lattice`,
//! the same seed) at level 1, charged +1 if its electrons are odd.
//!
//! **One Fock build** is J ([`coulomb`]), K ([`jk`] less J) and E_xc and
//! V_xc ([`vxc`]), timed apart, at the SAD guess's density: every product is
//! dense, so no time depends on D. Each time is the mean over the calls that
//! fill [`FILL`] seconds, one at least. The AO share is the time of the AO
//! blocks alone ([`Ao::eval_chunk`] with ∇φ, chunk by chunk of [`CHUNK`]) over
//! `vxc`'s, and over the whole build's, on 1 thread: what keeping the AOs
//! between builds would save.
//!
//! **The whole SCF** is one [`rks`] at its default options, the grid and the
//! fit in it, and those two alone beside it; then [`gradient`], at the SAD
//! guess's density too.
//!
//! # `response`
//!
//! Formaldehyde and the lattice at level 1, at [`rks`]'s converged SCF, run
//! once on every thread. One [`KsKernel::new`], one [`KsKernel::apply`] at
//! the dipole's response and one [`cphf::product`], the latter two repeated
//! as above; one coupled-perturbed solve, the dipole's x matrix at the
//! solver's defaults; and the nuclear Hessian by part, each the call
//! `ks_scf::hessian` makes:
//!
//! - E_xc's second derivatives, [`hessian_products`] over the 3N unit
//!   directions, and V_xc's derivatives, [`vxc_derivative`];
//! - the fitted J and K's second derivatives, [`two_electron_hessian`], and
//!   their first ones, [`JkDerivative`] over the 3N coordinates;
//! - the rest of [`rhf_hessian`], what the two above leave of its time: the
//!   3N coupled-perturbed solves, and the one-electron integrals.
//!
//! **What is not run whole.** A part that is one step per coordinate is
//! timed on the first coordinate and on the first two; where the line
//! through them puts all 3N past [`LIMIT`] seconds on 1 thread, the time
//! printed is the line's and the row says so. [`rhf_hessian`] has no such
//! subset: where 3N times the one solve is past the limit, that is the
//! rest's time. [`two_electron_hessian`] holds one fitted tensor a
//! coordinate for the exchange, `3N naux nao (nao + 1) / 2` doubles; past
//! [`MEMORY`] it is not run, and neither is the Hessian summed. The other
//! parts that are one call are always run. A row's name goes to stderr as it
//! starts.
//!
//! # `open`
//!
//! Two spins: the NH2 radical, and the lattice as a triplet.
//!
//! **At fixed densities**, level 1, each call beside the closed shell's own
//! at the total density, so that their ratio is what the second spin costs:
//! the Fock build's J, K and E_xc and V_xc, the xc gradient, the kernel's
//! partials and one kernel, and E_xc's second and V_xc's first nuclear
//! derivatives. The densities are the SAD guess's, split by the occupation,
//! and the kernel's trial densities are those too: every product is dense.
//! J and K are built as `fb_host_scf::uhf` builds them, a [`jk`] for each
//! spin's density. E_xc's second derivatives are estimated by the line above;
//! V_xc's derivatives, one call for all the coordinates, are timed on one
//! point in [`STRIDE`] and scaled by the points, and that is the time printed
//! where it is past [`LIMIT`] on 1 thread. An estimate carries a `≈`.
//!
//! **The whole SCF** is `scf`'s table for the radical at levels 1 and 3, by
//! [`uks`] and [`uks_scf::gradient`]. The lattice's is not run: at the closed
//! shell's number of builds it is past [`LIMIT`].
//!
//! **The radical's Hessian by part**, level 1, at the converged SCF: the
//! calls `uks_scf::hessian` makes. [`uhf_hessian`] is split where it calls its
//! hook's term, after the second derivatives at fixed densities and before
//! the responses, and the kernel's calls in it are timed as it makes them.
//! The lattice's is not run, for the bytes `response` gives.

mod lattice;

use std::process::ExitCode;
use std::time::Instant;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::error_handling::{Error, Result};
use fb_grid::ao::{Ao, components};
use fb_grid::becke::Scheme;
use fb_grid::ks::{order, vxc};
use fb_grid::ks_density::CHUNK;
use fb_grid::ks_gradient;
use fb_grid::ks_hessian::{GridResponse, hessian_products};
use fb_grid::ks_kernel::KsKernel;
use fb_grid::ks_scf::{Rks, gradient, rks};
use fb_grid::molecule::MolecularGrid;
use fb_grid::uks_kernel::UksKernel;
use fb_grid::uks_scf::{self, Uks, uks};
use fb_grid::vxc_derivative::vxc_derivative;
use fb_grid::xc::Functional;
use fb_grid::{uks as spins, uks_gradient, uks_hessian, uks_vxc_derivative};
use fb_host_scf::cphf::{self, dipole_matrices};
use fb_host_scf::hook::{
    HessianHook, HessianTerm, SpinHessianHook, SpinHessianTerm, UhfHessianHook,
};
use fb_host_scf::jk::{Fit, coulomb, jk};
use fb_host_scf::jk_derivative::JkDerivative;
use fb_host_scf::molecules;
use fb_host_scf::rhf::Options;
use fb_host_scf::rhf_hessian::rhf_hessian;
use fb_host_scf::two_electron_hessian::two_electron_hessian;
use fb_host_scf::uhf_hessian::uhf_hessian;
use lattice::{Stream, cc_pvdz, lattice, molecule, on, timed};

const FUNCTIONAL: Functional = Functional::B3lyp;
/// The seconds one build's piece is repeated for.
const FILL: f64 = 0.5;
/// The seconds on 1 thread past which a part of the Hessian is estimated.
const LIMIT: f64 = 120.0;
/// The bytes past which `two_electron_hessian` is not run.
const MEMORY: f64 = 8e9;
/// The points of which one is kept where a call is estimated from its points.
const STRIDE: usize = 16;

/// One molecule at one level.
struct Case {
    name: String,
    level: usize,
    molecule: Molecule,
    basis: BasisSet,
    aux: BasisSet,
}

impl Case {
    fn scf(&self, options: &Options) -> Result<Rks> {
        let (basis, aux) = (&self.basis, &self.aux);
        rks(&self.molecule, basis, aux, self.level, FUNCTIONAL, options)
    }

    fn open_scf(&self, options: &Options) -> Result<Uks> {
        let (basis, aux) = (&self.basis, &self.aux);
        uks(&self.molecule, basis, aux, self.level, FUNCTIONAL, options)
    }
}

fn cases() -> Result<Vec<Case>> {
    let mut cases = Vec::new();
    for test in molecules::all()? {
        for level in [1, 3] {
            cases.push(Case {
                name: test.name.clone(),
                level,
                molecule: test.molecule.clone(),
                basis: test.basis()?,
                aux: test.aux()?,
            });
        }
    }
    cases.push(lattice_case()?);
    Ok(cases)
}

/// The 24-atom lattice at level 1.
fn lattice_case() -> Result<Case> {
    let (z, nuclei) = lattice([4, 3, 2], &mut Stream(5291));
    let charge = (z.iter().sum::<u32>() % 2) as i32;
    let placed = molecule(&z, &nuclei, charge);
    Ok(Case {
        name: format!("lattice, {} atoms, charge {charge}", z.len()),
        level: 1,
        basis: cc_pvdz(&z, &nuclei)?,
        aux: fb_io::basis::resolve_aux_basis("cc-pVDZ-JKFIT")?
            .primitive_normalized()
            .place(&placed)?,
        molecule: placed,
    })
}

/// One build's options: at an infinite tolerance the SCF stops at the SAD
/// guess.
fn one_build() -> Options {
    Options {
        tolerance: f64::INFINITY,
        ..Options::default()
    }
}

/// The mean time of `f` over the calls that fill [`FILL`] seconds.
fn mean<T>(mut f: impl FnMut() -> T) -> f64 {
    let (mut total, mut calls) = (0.0, 0);
    while total < FILL {
        total += timed(&mut f).0;
        calls += 1;
    }
    total / f64::from(calls)
}

/// One Fock build's J, K, and E_xc and V_xc at `at`'s density, in seconds.
fn build(at: &Rks, ao: &Ao<'_>) -> Result<[f64; 3]> {
    let (fit, d) = (&at.scf.fit, &at.scf.density);
    vxc(&at.grid, ao, d, FUNCTIONAL)?;
    let j = mean(|| coulomb(fit, d));
    let both = mean(|| jk(fit, d));
    let xc = mean(|| vxc(&at.grid, ao, d, FUNCTIONAL));
    Ok([j, both - j, xc])
}

/// The AO blocks of one `vxc` on `grid` alone, in seconds.
fn ao_blocks(grid: &MolecularGrid, ao: &Ao<'_>) -> f64 {
    let ao_order = order(FUNCTIONAL);
    let mut values = vec![0.0; CHUNK * ao.nao() * components(ao_order)];
    mean(|| {
        for points in grid.points.chunks(CHUNK) {
            let len = points.len() * ao.nao() * components(ao_order);
            ao.eval_chunk(points, ao_order, &mut values[..len]);
        }
    })
}

/// `x`, to three figures.
fn figures(x: f64) -> String {
    let digits = (2.0 - x.log10().floor()).clamp(0.0, 6.0) as usize;
    format!("{x:.digits$}")
}

/// Times `case`: its row of the builds' table and of the whole runs'.
fn time(case: &Case, threads: usize) -> Result<[String; 2]> {
    let at = on(threads, || case.scf(&one_build()))?;
    let ao = Ao::new(&case.basis);
    let one = on(1, || build(&at, &ao))?;
    let many = on(threads, || build(&at, &ao))?;
    let blocks = on(1, || ao_blocks(&at.grid, &ao));
    let total = |b: &[f64; 3]| b.iter().sum::<f64>();

    let (charges, nuclei) = (&at.grid.charges, &at.grid.nuclei);
    let whole = |threads: usize| {
        on(threads, || -> Result<([f64; 4], Rks)> {
            let (grid, made) =
                timed(|| MolecularGrid::new(charges, nuclei, case.level, Scheme::Ssf));
            made?;
            let (fit, made) = timed(|| Fit::new(&case.basis, &case.aux));
            made?;
            let (scf, run) = timed(|| case.scf(&Options::default()));
            let (slope, made) = timed(|| gradient(&at));
            made?;
            Ok(([grid, fit, scf, slope], run?))
        })
    };
    let (alone, run) = whole(1)?;
    let (pooled, _) = whole(threads)?;

    let head = format!("| {} | {}", case.name, case.level);
    let pair = |a: f64, b: f64| format!("{} / {}", figures(a), figures(b));
    let ms = |a: f64, b: f64| pair(1e3 * a, 1e3 * b);
    let builds = format!(
        "{head} | {} | {} | {} | {} | {} | {} | {} | {:.0}% | {:.0}% |",
        at.grid.points.len(),
        at.scf.fit.nao(),
        at.scf.fit.naux(),
        ms(one[0], many[0]),
        ms(one[1], many[1]),
        ms(one[2], many[2]),
        ms(total(&one), total(&many)),
        100.0 * blocks / one[2],
        100.0 * blocks / total(&one)
    );
    let wholes: Vec<String> = (0..4).map(|i| pair(alone[i], pooled[i])).collect();
    let [grid, fit, scf, slope] = &wholes[..] else {
        unreachable!("four timings")
    };
    Ok([
        builds,
        format!(
            "{head} | {} | {:.6} | {grid} | {fit} | {scf} | {slope} |",
            run.scf.iterations, run.scf.energy
        ),
    ])
}

/// The `response` part's rows, in order.
const ROWS: [&str; 10] = [
    "the kernel's partials, `KsKernel::new`",
    "one kernel, `KsKernel::apply`",
    "one orbital Hessian product, `cphf::product`",
    "one coupled-perturbed solve",
    "E_xc's second derivatives, `hessian_products`",
    "V_xc's derivatives, `vxc_derivative`",
    "J and K's second derivatives, `two_electron_hessian`",
    "J and K's first derivatives, `JkDerivative`",
    "the 3N responses, the rest of `rhf_hessian`",
    "the Hessian, the last five",
];

/// How a row's time was got.
#[derive(Clone, Copy, PartialEq)]
enum How {
    /// The call's own.
    Whole,
    /// The line's (the binary's doc), and not the call's.
    Estimate,
    /// None: the bytes it would have held.
    NotRun(f64),
}

/// One row's seconds.
#[derive(Clone, Copy)]
struct Timed {
    seconds: f64,
    how: How,
}

fn whole(seconds: f64) -> Timed {
    let how = How::Whole;
    Timed { seconds, how }
}

fn estimate(seconds: f64) -> Timed {
    let how = How::Estimate;
    Timed { seconds, how }
}

/// The time of `f` over the first `n` of `n` steps: the call's own where the
/// line through its first one and first two is within [`LIMIT`], else the
/// line's. `before` decides in the line's place.
fn over(n: usize, before: Option<How>, mut f: impl FnMut(usize) -> Result<()>) -> Result<Timed> {
    let mut at = |n: usize| -> Result<f64> {
        let (seconds, done) = timed(|| f(n));
        done.map(|()| seconds)
    };
    if before != Some(How::Whole) {
        let (one, two) = (at(1)?, at(2)?);
        let line = one + (two - one).max(0.0) * (n - 1) as f64;
        if before.is_some() || line > LIMIT {
            return Ok(estimate(line));
        }
    }
    at(n).map(whole)
}

/// The rows of `at`, a converged SCF, on the caller's pool, and the
/// products the one solve took. `before` is 1 thread's rows, which decide
/// what is estimated.
fn response(at: &Rks, before: Option<&[Timed]>) -> Result<(Vec<Timed>, usize)> {
    let (grid, basis, scf) = (&at.grid, &at.basis, &at.scf);
    let (density, options) = (&scf.density, cphf::Options::default());
    let n3 = 3 * grid.nuclei.len();
    let before = |row: usize| {
        eprintln!("  {}", ROWS[row]);
        before.map(|b| b[row].how)
    };

    before(0);
    let ao = Ao::new(basis);
    let (partials, kernel) = timed(|| KsKernel::new(grid, &ao, density, FUNCTIONAL));
    let mut apply = |d: &[f64]| kernel.apply(d);
    before(3);
    let dipole = &dipole_matrices(basis)[0];
    let (solve, solved) = timed(|| cphf::solve(scf, &[dipole], Some(&mut apply), &options));
    let solved = solved?;
    before(1);
    let one = mean(|| kernel.apply(&solved.densities[0]));
    before(2);
    let product = mean(|| cphf::product(scf, &solved.solutions[0], Some(&mut apply)));

    let units: Vec<Vec<f64>> = (0..n3)
        .map(|c| (0..n3).map(|r| f64::from(u8::from(r == c))).collect())
        .collect();
    let second = over(n3, before(4), |n| {
        let full = GridResponse::Full;
        hessian_products(grid, basis, density, FUNCTIONAL, full, &units[..n]).map(drop)
    })?;
    before(5);
    let (potential, potentials) = timed(|| vxc_derivative(grid, basis, density, FUNCTIONAL));
    let potentials = potentials?;

    before(6);
    let (nao, naux) = (scf.fit.nao(), scf.fit.naux());
    let bytes = 8.0 * (n3 * naux * nao * (nao + 1) / 2) as f64;
    let two = if bytes > MEMORY {
        let how = How::NotRun(bytes);
        Timed { seconds: 0.0, how }
    } else {
        let run = || two_electron_hessian(basis, &at.aux, &scf.fit, density, scf.exchange);
        whole(timed(run).0)
    };
    let first = over(n3, before(7), |n| {
        let mut first = JkDerivative::new(basis, &at.aux, &scf.fit, density, scf.exchange);
        (0..n).for_each(|x| drop(first.at(x)));
        Ok(())
    })?;

    let solves = n3 as f64 * solve;
    let rest = if before(8).map_or(solves > LIMIT || two.how != How::Whole, |b| b != How::Whole) {
        estimate(solves)
    } else {
        // The hook's `second` does not enter the time: zeros.
        let mut parts = Some(HessianTerm {
            second: vec![0.0; n3 * n3],
            potentials: potentials.total(),
        });
        let hook = HessianHook {
            term: &mut |_| parts.take().expect("the hook is called once"),
            kernel: Some(&mut apply),
        };
        let run = || rhf_hessian(&at.molecule, basis, &at.aux, scf, Some(hook), &options);
        let (seconds, made) = timed(run);
        made?;
        whole(seconds - two.seconds - first.seconds)
    };
    let mut rows = vec![whole(partials), whole(one), whole(product), whole(solve)];
    let parts = [second, whole(potential), two, first, rest];
    rows.extend(parts);
    // The sum is as good as its worst part.
    let worst = |how: fn(&How) -> bool| parts.iter().map(|p| p.how).find(how);
    let how = worst(|h| matches!(h, How::NotRun(_)))
        .or_else(|| worst(|h| *h == How::Estimate))
        .unwrap_or(How::Whole);
    rows.push(Timed {
        seconds: parts.iter().map(|p| p.seconds).sum(),
        how,
    });
    Ok((rows, solved.iterations[0]))
}

fn responses(threads: usize) -> Result<()> {
    println!("The response and the Hessian, B3LYP at level 1:");
    for case in cases()?.iter().filter(|c| c.level == 1) {
        if case.name != "formaldehyde" && !case.name.starts_with("lattice") {
            continue;
        }
        let at = on(threads, || case.scf(&Options::default()))?;
        let (alone, products) = on(1, || response(&at, None))?;
        let (pooled, _) = on(threads, || response(&at, Some(&alone)))?;
        println!(
            "\n{}: {} points, nao = {}, naux = {}, {} occupied orbitals, 3N = {}; the solve took \
             {products} products\n",
            case.name,
            at.grid.points.len(),
            at.scf.fit.nao(),
            at.scf.fit.naux(),
            at.scf.occupied,
            3 * at.grid.nuclei.len(),
        );
        println!("| call | timed | 1 thread (s) | {threads} threads (s) |");
        println!("|---|---|---:|---:|");
        for (name, (one, many)) in ROWS.iter().zip(alone.iter().zip(&pooled)) {
            let (seconds, threaded) = (figures(one.seconds), figures(many.seconds));
            match one.how {
                How::Whole => println!("| {name} | whole | {seconds} | {threaded} |"),
                How::Estimate => println!("| {name} | estimate | {seconds} | {threaded} |"),
                How::NotRun(bytes) => {
                    println!("| {name} | not run: {:.1} GB | — | — |", bytes / 1e9);
                }
            }
        }
    }
    Ok(())
}

/// The `open` part's calls at fixed densities, in order.
const OPEN_ROWS: [&str; 9] = [
    "J, `coulomb`",
    "K, the rest of `jk`",
    "E_xc and V_xc, `vxc`",
    "one Fock build, the first three",
    "the xc gradient, `gradient`",
    "the kernel's partials, `KsKernel::new`, `UksKernel::new`",
    "one kernel, `apply`",
    "E_xc's second derivatives, `hessian_products`",
    "V_xc's derivatives, `vxc_derivative`",
];

/// The time of `f` over `grid`'s points: the call's own where [`STRIDE`]
/// times the one on every [`STRIDE`]th point is within [`LIMIT`], else that.
/// `before` decides in its place.
fn strided(
    grid: &MolecularGrid,
    before: Option<How>,
    f: impl Fn(&MolecularGrid) -> Result<()>,
) -> Result<Timed> {
    let at = |grid: &MolecularGrid| -> Result<f64> {
        let (seconds, done) = timed(|| f(grid));
        done.map(|()| seconds)
    };
    if before != Some(How::Whole) {
        let keep: Vec<bool> = (0..grid.points.len()).map(|i| i % STRIDE == 0).collect();
        let part = grid.restricted(&keep);
        let scaled = at(&part)? * grid.points.len() as f64 / part.points.len() as f64;
        if before.is_some() || scaled > LIMIT {
            return Ok(estimate(scaled));
        }
    }
    at(grid).map(whole)
}

/// [`OPEN_ROWS`]' times at `at`'s densities on the caller's pool, each the
/// closed shell's call at their sum and then the two spins' own. `before` as
/// [`response`]'s.
fn fixed(at: &Uks, before: Option<&[[Timed; 2]]>) -> Result<Vec<[Timed; 2]>> {
    let (grid, basis, fit) = (&at.grid, &at.basis, &at.scf.fit);
    let total = at.scf.density();
    let each = [&at.scf.alpha.density[..], &at.scf.beta.density[..]];
    let n3 = 3 * grid.nuclei.len();
    let ao = Ao::new(basis);
    let before = |row: usize, spins: usize| {
        eprintln!("  {}, {}", OPEN_ROWS[row], ["one", "two"][spins]);
        before.map(|b| b[row][spins].how)
    };
    // Any error is the first call's; what is timed is the calls after it.
    vxc(grid, &ao, &total, FUNCTIONAL)?;
    spins::vxc(grid, &ao, each, FUNCTIONAL)?;
    ks_gradient::gradient(grid, basis, &total, FUNCTIONAL)?;
    uks_gradient::gradient(grid, basis, each, FUNCTIONAL)?;

    let j = [
        mean(|| coulomb(fit, &total)),
        mean(|| each.map(|d| coulomb(fit, d))),
    ];
    let both = [mean(|| jk(fit, &total)), mean(|| each.map(|d| jk(fit, d)))];
    let k = [both[0] - j[0], both[1] - j[1]];
    let xc = [
        mean(|| vxc(grid, &ao, &total, FUNCTIONAL)),
        mean(|| spins::vxc(grid, &ao, each, FUNCTIONAL)),
    ];
    let slope = [
        mean(|| ks_gradient::gradient(grid, basis, &total, FUNCTIONAL)),
        mean(|| uks_gradient::gradient(grid, basis, each, FUNCTIONAL)),
    ];
    let partials = [
        mean(|| KsKernel::new(grid, &ao, &total, FUNCTIONAL)),
        mean(|| UksKernel::new(grid, &ao, each, FUNCTIONAL)),
    ];
    let one = KsKernel::new(grid, &ao, &total, FUNCTIONAL);
    let two = UksKernel::new(grid, &ao, each, FUNCTIONAL);
    let kernel = [mean(|| one.apply(&total)), mean(|| two.apply(each))];

    let units: Vec<Vec<f64>> = (0..n3)
        .map(|c| (0..n3).map(|r| f64::from(u8::from(r == c))).collect())
        .collect();
    let full = GridResponse::Full;
    let second = [
        over(n3, before(7, 0), |n| {
            hessian_products(grid, basis, &total, FUNCTIONAL, full, &units[..n]).map(drop)
        })?,
        over(n3, before(7, 1), |n| {
            let units = &units[..n];
            uks_hessian::hessian_products(grid, basis, each, FUNCTIONAL, full, units).map(drop)
        })?,
    ];
    let potential = [
        strided(grid, before(8, 0), |grid| {
            vxc_derivative(grid, basis, &total, FUNCTIONAL).map(drop)
        })?,
        strided(grid, before(8, 1), |grid| {
            uks_vxc_derivative::vxc_derivative(grid, basis, each, FUNCTIONAL).map(drop)
        })?,
    ];
    let build = [0, 1].map(|s| j[s] + k[s] + xc[s]);
    let mut rows: Vec<[Timed; 2]> = [j, k, xc, build, slope, partials, kernel]
        .map(|pair| pair.map(whole))
        .into();
    rows.extend([second, potential]);
    Ok(rows)
}

/// The radical's row of the whole runs' table.
fn open_whole(case: &Case, threads: usize) -> Result<String> {
    let at = on(threads, || case.open_scf(&one_build()))?;
    let (charges, nuclei) = (&at.grid.charges, &at.grid.nuclei);
    let run = |threads: usize| {
        on(threads, || -> Result<([f64; 4], Uks)> {
            let (grid, made) =
                timed(|| MolecularGrid::new(charges, nuclei, case.level, Scheme::Ssf));
            made?;
            let (fit, made) = timed(|| Fit::new(&case.basis, &case.aux));
            made?;
            let (scf, run) = timed(|| case.open_scf(&Options::default()));
            let (slope, made) = timed(|| uks_scf::gradient(&at));
            made?;
            Ok(([grid, fit, scf, slope], run?))
        })
    };
    let (alone, converged) = run(1)?;
    let (pooled, _) = run(threads)?;
    let cells = alone.iter().zip(&pooled);
    let cells: Vec<String> = cells
        .map(|(a, b)| format!("{} / {}", figures(*a), figures(*b)))
        .collect();
    Ok(format!(
        "| {} | {} | {} | {} | {:.6} | {} |",
        case.name,
        case.level,
        at.grid.points.len(),
        converged.scf.iterations,
        converged.scf.energy,
        cells.join(" | ")
    ))
}

/// The parts of [`open_hessian`], in order; the last two are part of, and the
/// sum of, the ones before.
const OPEN_HESSIAN_ROWS: [&str; 7] = [
    "E_xc's second derivatives, `hessian_products`",
    "V_xc's derivatives, `vxc_derivative`",
    "the kernel's partials, `UksKernel::new`",
    "the rest at fixed densities, `uhf_hessian` up to its hook's term",
    "J and K's first derivatives and the 3N responses, the rest of `uhf_hessian`",
    "of which the kernel, `UksKernel::apply`",
    "the Hessian, all but the line above",
];

/// The seconds of [`OPEN_HESSIAN_ROWS`] at `at`, a converged SCF, on the
/// caller's pool, with the calls of the kernel and each coordinate's products.
fn open_hessian(at: &Uks) -> Result<([f64; 7], usize, Vec<usize>)> {
    let (grid, basis) = (&at.grid, &at.basis);
    let each = [&at.scf.alpha.density[..], &at.scf.beta.density[..]];
    let n3 = 3 * grid.nuclei.len();
    let units: Vec<Vec<f64>> = (0..n3)
        .map(|c| (0..n3).map(|r| f64::from(u8::from(r == c))).collect())
        .collect();
    let full = GridResponse::Full;
    let (second, made) =
        timed(|| uks_hessian::hessian_products(grid, basis, each, FUNCTIONAL, full, &units));
    made?;
    let (potential, potentials) =
        timed(|| uks_vxc_derivative::vxc_derivative(grid, basis, each, FUNCTIONAL));
    // `second` does not enter the time: zeros.
    let mut parts = Some(SpinHessianTerm {
        second: vec![0.0; n3 * n3],
        potentials: potentials?,
    });
    let ao = Ao::new(basis);
    let (partials, kernel) = timed(|| UksKernel::new(grid, &ao, each, FUNCTIONAL));

    let (start, mut before) = (Instant::now(), 0.0);
    let (mut calls, mut applied) = (0, 0.0);
    let mut term = |_: &[f64], _: &[f64]| {
        before = start.elapsed().as_secs_f64();
        parts.take().expect("the hook is called once")
    };
    let mut apply = |da: &[f64], db: &[f64]| {
        let (seconds, out) = timed(|| kernel.apply([da, db]));
        applied += seconds;
        calls += 1;
        out.into()
    };
    let hook = UhfHessianHook::Spin(SpinHessianHook {
        term: &mut term,
        kernel: Some(&mut apply),
    });
    let options = cphf::Options::default();
    let hessian = uhf_hessian(&at.molecule, basis, &at.aux, &at.scf, Some(hook), &options)?;
    let rest = start.elapsed().as_secs_f64() - before;
    let sum = second + potential + partials + before + rest;
    let seconds = [second, potential, partials, before, rest, applied, sum];
    Ok((seconds, calls, hessian.iterations))
}

fn opens(threads: usize) -> Result<()> {
    let radical = molecules::load("nh2")?;
    let [near, far] = [1, 3].map(|level| -> Result<Case> {
        Ok(Case {
            name: radical.name.clone(),
            level,
            molecule: radical.molecule.clone(),
            basis: radical.basis()?,
            aux: radical.aux()?,
        })
    });
    let (near, far) = (near?, far?);
    let mut triplet = lattice_case()?;
    let (atoms, charge) = (triplet.molecule.atoms(), triplet.molecule.charge());
    triplet.molecule = Molecule::new(atoms.to_vec(), charge, 3);

    println!("Two spins at fixed densities, B3LYP at level 1:");
    for case in [&near, &triplet] {
        eprintln!("{}", case.name);
        let at = on(threads, || case.open_scf(&one_build()))?;
        let alone = on(1, || fixed(&at, None))?;
        let pooled = on(threads, || fixed(&at, Some(&alone)))?;
        println!(
            "\n{}, multiplicity {}: {} points, nao = {}, naux = {}, {} + {} occupied orbitals, \
             3N = {}\n",
            case.name,
            case.molecule.multiplicity(),
            at.grid.points.len(),
            at.scf.fit.nao(),
            at.scf.fit.naux(),
            at.scf.alpha.occupied,
            at.scf.beta.occupied,
            3 * at.grid.nuclei.len(),
        );
        println!(
            "| call | one density, ms on 1 / {threads} threads | two spins | two over one, 1 \
             thread |"
        );
        println!("|---|---:|---:|---:|");
        let cell = |a: Timed, b: Timed| {
            let mark = if a.how == How::Whole { "" } else { "≈ " };
            let (a, b) = (figures(1e3 * a.seconds), figures(1e3 * b.seconds));
            format!("{mark}{a} / {b}")
        };
        for (name, (a, b)) in OPEN_ROWS.iter().zip(alone.iter().zip(&pooled)) {
            let ratio = a[1].seconds / a[0].seconds;
            let [one, two] = [0, 1].map(|s| cell(a[s], b[s]));
            println!("| {name} | {one} | {two} | {ratio:.2} |");
        }
    }

    println!("\nThe whole open-shell SCF and its gradient, seconds on 1 / {threads} threads:\n");
    println!(
        "| molecule | level | points | Fock builds | E (hartree) | grid | fit | SCF, both in it | \
         gradient |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    for case in [&near, &far] {
        println!("{}", open_whole(case, threads)?);
    }

    let at = on(threads, || near.open_scf(&Options::default()))?;
    let (alone, calls, products) = on(1, || open_hessian(&at))?;
    let (pooled, _, _) = on(threads, || open_hessian(&at))?;
    println!(
        "\nThe Hessian of {} at level 1, 3N = {}; the kernel was called {calls} times, the \
         responses' products {products:?}:\n",
        near.name,
        3 * at.grid.nuclei.len()
    );
    println!("| part | 1 thread (s) | {threads} threads (s) |");
    println!("|---|---:|---:|");
    for (name, (one, many)) in OPEN_HESSIAN_ROWS.iter().zip(alone.iter().zip(&pooled)) {
        println!("| {name} | {} | {} |", figures(*one), figures(*many));
    }
    Ok(())
}

fn scfs(threads: usize) -> Result<()> {
    let mut rows = Vec::new();
    for case in cases()? {
        rows.push(time(&case, threads)?);
    }
    println!("One Fock build, B3LYP, ms on 1 / {threads} threads:\n");
    println!(
        "| molecule | level | points | nao | naux | J | K | E_xc and V_xc | the build | AO blocks, of V_xc | of the build |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    rows.iter().for_each(|[builds, _]| println!("{builds}"));
    println!("\nThe whole SCF and its gradient, seconds on 1 / {threads} threads:\n");
    println!(
        "| molecule | level | Fock builds | E (hartree) | grid | fit | SCF, both in it | gradient |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    rows.iter().for_each(|[_, wholes]| println!("{wholes}"));
    Ok(())
}

fn run() -> Result<()> {
    let threads = std::thread::available_parallelism()
        .map_err(|e| Error::config(format!("the thread count: {e}")))?
        .get();
    let part = std::env::args().nth(1);
    if !matches!(part.as_deref(), None | Some("scf" | "response" | "open")) {
        let parts = "the part is `scf`, `response` or `open`";
        return Err(Error::config(parts.to_owned()));
    }
    type Part = fn(usize) -> Result<()>;
    let parts = [
        ("scf", scfs as Part),
        ("response", responses),
        ("open", opens),
    ];
    for (name, run) in parts {
        if part.as_deref().is_none_or(|p| p == name) {
            let (seconds, done) = timed(|| run(threads));
            done?;
            println!("\n`{name}` took {seconds:.0} s\n");
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
