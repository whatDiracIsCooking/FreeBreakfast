//! `grid_ks_timings`: host wall times of the density-fitted Kohn-Sham SCF,
//! B3LYP in cc-pVDZ fitted in cc-pVDZ-JKFIT on the SSF grid, on 1 thread
//! and on every thread of the box, printed as Markdown tables.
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
//! `cargo run --release --bin grid_ks_timings` (about 7 minutes on 4 cores).

mod lattice;

use std::process::ExitCode;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::error_handling::{Error, Result};
use fb_grid::ao::{Ao, components};
use fb_grid::becke::Scheme;
use fb_grid::ks::{order, vxc};
use fb_grid::ks_density::CHUNK;
use fb_grid::ks_scf::{Rks, gradient, rks};
use fb_grid::molecule::MolecularGrid;
use fb_grid::xc::Functional;
use fb_host_scf::jk::{Fit, coulomb, jk};
use fb_host_scf::molecules;
use fb_host_scf::rhf::Options;
use lattice::{Stream, cc_pvdz, lattice, molecule, on, timed};

const FUNCTIONAL: Functional = Functional::B3lyp;
/// The seconds one build's piece is repeated for.
const FILL: f64 = 0.5;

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
    let (z, nuclei) = lattice([4, 3, 2], &mut Stream(5291));
    let charge = (z.iter().sum::<u32>() % 2) as i32;
    let placed = molecule(&z, &nuclei, charge);
    cases.push(Case {
        name: format!("lattice, {} atoms, charge {charge}", z.len()),
        level: 1,
        basis: cc_pvdz(&z, &nuclei)?,
        aux: fb_io::basis::resolve_aux_basis("cc-pVDZ-JKFIT")?
            .primitive_normalized()
            .place(&placed)?,
        molecule: placed,
    });
    Ok(cases)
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
    // One build at the SAD guess: any residual is under the tolerance.
    let guess = Options {
        tolerance: f64::INFINITY,
        ..Options::default()
    };
    let at = on(threads, || case.scf(&guess))?;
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

fn run() -> Result<()> {
    let threads = std::thread::available_parallelism()
        .map_err(|e| Error::config(format!("the thread count: {e}")))?
        .get();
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

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
