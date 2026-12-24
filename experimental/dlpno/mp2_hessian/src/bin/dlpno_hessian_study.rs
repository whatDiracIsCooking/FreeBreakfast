//! The study's tables (#6120): how far the DLPNO-MP2 Hessian and its
//! frequencies are from their zero-threshold values, over the thresholds
//! and over where the PNO cuts lie, and what a direction costs beside one
//! gradient. Every frequency is a total one, the DF-RHF Hessian included,
//! at the molecule's own geometry, which is no stationary point.
//!
//! The output is `notes/study.md`'s tables, markdown, on stdout; progress
//! on stderr. From `experimental/dlpno/mp2_hessian`, one part an
//! invocation:
//!
//! ```text
//! cargo run --release --locked --bin dlpno_hessian_study -- [--cache <dir>] <part>
//!
//! reference <molecule>              the two Hessians kept in the cache, no table
//! accuracy <molecule>               the defaults against zero thresholds
//! pno <molecule> [t_cut_pno …]      a sweep, one row a value
//! domains <molecule> [t_cut_do …]   the other
//! gaps <molecule>                   every pair's gap and response
//! cuts <molecule> [k … | all]       the k smallest gaps' counts moved
//! responses <molecule> [k … | all]  the k largest responses' instead
//! cost <molecule> [k | all]         a direction by stage, over k of them
//! cost-direction <molecule> [k | all]
//!                                   the same where the reference does not fit
//! ```
//!
//! With `--cache`, the zero-threshold and the DF-RHF Hessians of a molecule
//! and `gaps`' responses are kept in the directory, which must exist, and
//! read back by the next part. Nothing checks that they are this build's.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use fb_core::constants::{ELECTRON_MASSES_PER_DALTON, WAVENUMBERS_PER_HARTREE};
use fb_core::error_handling::{Error, Result};
use fb_dlpno_mp2::linalg::eigh;
use fb_dlpno_mp2::thresholds::Thresholds;
use fb_dlpno_mp2_gradient::frozen::{
    Frozen, Integrals, OrbitalInputs, ao_fock, orbital_stage, pair_stage,
};
use fb_dlpno_mp2_gradient::gradient::{
    RESIDUAL_TOLERANCE, Z_TOLERANCE, frozen_gradient, relax, scf,
};
use fb_dlpno_mp2_gradient::orbitals::orbitals_adjoint;
use fb_dlpno_mp2_gradient::pairs::{PnoResponse, pairs_adjoint};
use fb_dlpno_mp2_hessian::explicit::explicit_hessian;
use fb_dlpno_mp2_hessian::harness::{Golden, TestMolecule, load};
use fb_dlpno_mp2_hessian::hessian::harmonic;
use fb_dlpno_mp2_hessian::hessian_vector::{HessianReference, HessianVector, hessian_vector};
use fb_dlpno_mp2_hessian::orbital_response::ScfReference;
use fb_dlpno_mp2_hessian::orbitals_adjoint::{StageAdjoint, StagePoint};
use fb_dlpno_mp2_hessian::relax::RelaxReference;
use fb_host_scf::cphf;
use fb_host_scf::rhf_hessian::rhf_hessian;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;

const T_CUT_PNOS: [f64; 5] = [1e-6, 1e-7, 1e-8, 1e-9, 1e-10];
const T_CUT_DOS: [f64; 4] = [3e-2, 1e-2, 3e-3, 1e-3];

/// How far from `t_cut_pno`, as a factor either way, a moved cut may lie.
const REACH: f64 = 3.0;

/// The modes above this are X–H stretches, cm⁻¹.
const STRETCHES: f64 = 2700.0;

/// A correlation Hessian over all `3N` coordinates, and what its directions
/// met.
struct Run {
    /// `3N × 3N`, hartree/bohr², symmetrized.
    hessian: Vec<f64>,
    /// `max |H − Hᵀ|` before that.
    asymmetry: f64,
    /// Per pair, `n_a − n_x` at its cut; infinite for none.
    gaps: Vec<f64>,
    /// Per pair, the Frobenius norm over the directions of what
    /// `subspace`'s tangent adds to the pair's `K̄^v`.
    responses: Vec<f64>,
    /// PNOs a pair.
    pnos: f64,
}

impl Run {
    fn new(molecule: &TestMolecule, frozen: &Frozen) -> Result<Run> {
        let start = Instant::now();
        let reference = HessianReference::new(molecule, frozen, &frozen.reference)?;
        let n = reference.coordinates();
        let pairs = frozen.pairs.len();
        let (mut gaps, mut squares) = (vec![f64::INFINITY; pairs], vec![0.0; pairs]);
        let mut columns = Vec::with_capacity(n * n);
        for y in 0..n {
            let column = along_axis(&reference, y)?;
            for (p, d) in column.diagnostics.iter().enumerate() {
                gaps[p] = d.occupation_gap;
                squares[p] += d.response * d.response;
            }
            columns.extend(column.total);
            eprintln!("  {} of {n}, {:.0} s", y + 1, seconds(start));
        }
        let transposed = |at: usize| columns[at / n + at % n * n];
        let hessian = (0..n * n).map(|at| 0.5 * (columns[at] + transposed(at)));
        let apart = (0..n * n).map(|at| (columns[at] - transposed(at)).abs());
        Ok(Run {
            hessian: hessian.collect(),
            asymmetry: apart.fold(0.0, f64::max),
            gaps,
            responses: squares.iter().map(|x| x.sqrt()).collect(),
            pnos: pnos_a_pair(frozen),
        })
    }

    fn at(molecule: &TestMolecule, thresholds: &Thresholds) -> Result<(Frozen, Run)> {
        eprintln!(
            "{}: t_cut_pno {:.0e}, t_cut_do {:.0e}",
            molecule.name, thresholds.t_cut_pno, thresholds.t_cut_do
        );
        let frozen = Frozen::capture(molecule, thresholds)?;
        let run = Run::new(molecule, &frozen)?;
        Ok((frozen, run))
    }

    fn smallest_gap(&self) -> f64 {
        self.gaps.iter().copied().fold(f64::INFINITY, f64::min)
    }
}

/// `H e_y`.
fn along_axis(reference: &HessianReference<'_>, y: usize) -> Result<HessianVector> {
    let mut v = vec![0.0; reference.coordinates()];
    v[y] = 1.0;
    hessian_vector(reference, &v)
}

fn pnos_a_pair(frozen: &Frozen) -> f64 {
    let count: usize = frozen.pairs.iter().map(|p| p.count).sum();
    count as f64 / frozen.pairs.len() as f64
}

/// What every accuracy is measured against, at one geometry.
struct Exact<'a> {
    molecule: &'a TestMolecule,
    /// The correlation Hessian at zero thresholds.
    correlation: Vec<f64>,
    /// The DF-RHF Hessian.
    scf: Vec<f64>,
    /// The total frequencies of the two, ascending, cm⁻¹.
    frequencies: Vec<f64>,
}

impl<'a> Exact<'a> {
    fn new(molecule: &'a TestMolecule, cache: Option<&Path>) -> Result<Exact<'a>> {
        let elements = (3 * molecule.molecule.natoms() as usize).pow(2);
        let correlation = kept(cache, molecule, "zero", elements, || {
            let (_, run) = Run::at(molecule, &Thresholds::zero())?;
            eprintln!("  asymmetry {:.1e}", run.asymmetry);
            Ok(run.hessian)
        })?;
        let scf = kept(cache, molecule, "scf", elements, || {
            eprintln!("{}: the DF-RHF Hessian", molecule.name);
            let options = cphf::Options {
                tolerance: Z_TOLERANCE,
                ..cphf::Options::default()
            };
            let converged = scf(molecule, &molecule.computed()?)?;
            let hessian = rhf_hessian(
                &molecule.molecule,
                &molecule.basis()?,
                &molecule.aux_basis()?,
                &converged,
                None,
                &options,
            )?;
            Ok(hessian.total)
        })?;
        let frequencies = total_frequencies(molecule, &scf, &correlation)?;
        Ok(Exact {
            molecule,
            correlation,
            scf,
            frequencies,
        })
    }

    fn compare(&self, hessian: &[f64]) -> Result<Errors> {
        let frequencies = total_frequencies(self.molecule, &self.scf, hessian)?;
        let shifts = differences(&frequencies, &self.frequencies);
        Ok(Errors {
            element: largest(&differences(hessian, &self.correlation)),
            mean: mean(&shifts),
            worst: largest_signed(shifts.iter().copied()),
            stretches: largest_stretch(&self.frequencies, &shifts),
            shifts,
        })
    }
}

/// A Hessian's errors against [`Exact`]'s.
struct Errors {
    /// The largest element's, hartree/bohr².
    element: f64,
    /// The frequencies' mean absolute one, cm⁻¹, modes matched in ascending
    /// order.
    mean: f64,
    /// The largest, with its sign.
    worst: f64,
    /// The largest above [`STRETCHES`], with its sign.
    stretches: f64,
    /// Every mode's.
    shifts: Vec<f64>,
}

fn total_frequencies(
    molecule: &TestMolecule,
    scf: &[f64],
    correlation: &[f64],
) -> Result<Vec<f64>> {
    let total: Vec<f64> = scf.iter().zip(correlation).map(|(a, b)| a + b).collect();
    harmonic(&molecule.molecule, &total)
}

/// The `3N` frequencies with neither the translations nor the rotations
/// taken out, cm⁻¹, ascending. Away from a stationary point they are not
/// `harmonic`'s with six zeros beside them: the rotations mix with the rest.
fn unprojected_frequencies(
    molecule: &TestMolecule,
    scf: &[f64],
    correlation: &[f64],
) -> Result<Vec<f64>> {
    let masses = molecule.molecule.masses();
    let n = 3 * masses.len();
    let weighted: Vec<f64> = scf
        .iter()
        .zip(correlation)
        .enumerate()
        .map(|(at, (a, b))| (a + b) / (masses[at % n / 3] * masses[at / n / 3]).sqrt())
        .collect();
    let symmetric: Vec<f64> = (0..n * n)
        .map(|at| 0.5 * (weighted[at] + weighted[at / n + at % n * n]))
        .collect();
    let (values, _) = eigh(&symmetric, n)?;
    let wavenumber = |value: &f64| {
        let omega = (value.abs() / ELECTRON_MASSES_PER_DALTON).sqrt();
        (omega * WAVENUMBERS_PER_HARTREE).copysign(*value)
    };
    Ok(values.iter().map(wavenumber).collect())
}

/// `compute`'s `length` numbers, kept in `cache` as `<molecule>-<what>.f64`,
/// little endian, and read from there when present.
fn kept(
    cache: Option<&Path>,
    molecule: &TestMolecule,
    what: &str,
    length: usize,
    compute: impl FnOnce() -> Result<Vec<f64>>,
) -> Result<Vec<f64>> {
    let Some(directory) = cache else {
        return compute();
    };
    let path = directory.join(format!("{}-{what}.f64", molecule.name));
    let io = |e| Error::io(format!("'{}': {e}", path.display()));
    if path.exists() {
        let bytes = std::fs::read(&path).map_err(io)?;
        let (numbers, rest) = bytes.as_chunks::<8>();
        if numbers.len() != length || !rest.is_empty() {
            let message = format!("'{}' is not {length} numbers", path.display());
            return Err(Error::io(message));
        }
        eprintln!("{}: read", path.display());
        return Ok(numbers.iter().map(|b| f64::from_le_bytes(*b)).collect());
    }
    let numbers = compute()?;
    let bytes: Vec<u8> = numbers.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(&path, bytes).map_err(io)?;
    Ok(numbers)
}

fn differences(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn largest_signed(x: impl Iterator<Item = f64>) -> f64 {
    x.fold(0.0, |m: f64, x| if x.abs() > m.abs() { x } else { m })
}

/// The mean magnitude.
fn mean(x: &[f64]) -> f64 {
    x.iter().map(|x| x.abs()).sum::<f64>() / x.len() as f64
}

/// The largest shift of a mode above [`STRETCHES`], with its sign.
fn largest_stretch(frequencies: &[f64], shifts: &[f64]) -> f64 {
    let modes = frequencies.iter().zip(shifts);
    largest_signed(modes.filter(|(f, _)| **f > STRETCHES).map(|(_, s)| *s))
}

fn seconds(start: Instant) -> f64 {
    start.elapsed().as_secs_f64()
}

/// Part 1.
fn accuracy(exact: &Exact<'_>) -> Result<()> {
    let (_, run) = Run::at(exact.molecule, &Thresholds::default())?;
    let errors = exact.compare(&run.hessian)?;
    println!();
    println!(
        "| {}, the defaults against zero thresholds | |",
        exact.molecule.name
    );
    println!("|---|---|");
    println!(
        "| largest element of the correlation Hessian, zero thresholds | {:.3e} |",
        largest(&exact.correlation)
    );
    println!("| largest element's error | {:.3e} |", errors.element);
    println!(
        "| asymmetry before it is symmetrized | {:.1e} |",
        run.asymmetry
    );
    println!();
    println!(
        "| Total frequencies' errors, cm⁻¹ | Modes | Mean | Largest | Next largest | Largest \
         above {STRETCHES:.0} |"
    );
    println!("|---|---|---|---|---|---|");
    let (molecule, scf) = (exact.molecule, &exact.scf);
    let kept = unprojected_frequencies(molecule, scf, &exact.correlation)?;
    let moved = unprojected_frequencies(molecule, scf, &run.hessian)?;
    let rows = [
        (
            "rotations projected out",
            &exact.frequencies,
            &errors.shifts,
        ),
        ("rotations left in", &kept, &differences(&moved, &kept)),
    ];
    for (what, frequencies, shifts) in rows {
        let mut order = shifts.clone();
        order.sort_by(|a, b| b.abs().total_cmp(&a.abs()));
        println!(
            "| {what} | {} | {:.3} | {:+.3} | {:+.3} | {:+.3} |",
            shifts.len(),
            mean(shifts),
            order[0],
            order[1],
            largest_stretch(frequencies, shifts)
        );
    }
    println!();
    println!("| Mode | Zero thresholds, cm⁻¹ | The defaults | Error |");
    println!("|---|---|---|---|");
    for (k, (f, shift)) in exact.frequencies.iter().zip(&errors.shifts).enumerate() {
        println!("| {} | {f:.2} | {:.2} | {shift:+.3} |", k + 1, f + shift);
    }
    Ok(())
}

/// Part 2: one threshold moves, the others at the defaults.
fn sweep(
    exact: &Exact<'_>,
    name: &str,
    values: &[f64],
    set: fn(&mut Thresholds, f64),
) -> Result<()> {
    println!();
    println!(
        "| {}, {name} | Pairs | PNOs / pair | Smallest gap | Largest element's error | Mean \
         frequency error, cm⁻¹ | Largest | Largest above {STRETCHES:.0} | Asymmetry |",
        exact.molecule.name
    );
    println!("|---|---|---|---|---|---|---|---|---|");
    for &value in values {
        let mut thresholds = Thresholds::default();
        set(&mut thresholds, value);
        let (frozen, run) = Run::at(exact.molecule, &thresholds)?;
        let errors = exact.compare(&run.hessian)?;
        println!(
            "| {value:.0e} | {} | {:.2} | {:.2e} | {:.3e} | {:.3} | {:+.3} | {:+.3} | {:.1e} |",
            frozen.pairs.len(),
            run.pnos,
            run.smallest_gap(),
            errors.element,
            errors.mean,
            errors.worst,
            errors.stretches,
            run.asymmetry
        );
    }
    Ok(())
}

/// Part 3, the captured cuts: every pair by its gap, ascending.
fn gaps(molecule: &TestMolecule, cache: Option<&Path>) -> Result<()> {
    let (frozen, run) = Run::at(molecule, &Thresholds::default())?;
    let responses = || Ok(run.responses.clone());
    kept(cache, molecule, "responses", run.gaps.len(), responses)?;
    let order = ascending(&run.gaps);
    let total: f64 = run.responses.iter().map(|x| x * x).sum();
    println!();
    println!(
        "| {}, pair | PNOs / PAOs | Gap | Response norm | Its share of the squares, cumulative |",
        molecule.name
    );
    println!("|---|---|---|---|---|");
    let mut sum = 0.0;
    for &p in &order {
        let ([i, j], pair) = (frozen.domains.pairs[p], &frozen.pairs[p]);
        sum += run.responses[p].powi(2);
        println!(
            "| ({i}, {j}) | {} / {} | {:.2e} | {:.3e} | {:.1}% |",
            pair.count,
            pair.rank,
            run.gaps[p],
            run.responses[p],
            if total > 0.0 {
                100.0 * sum / total
            } else {
                0.0
            }
        );
    }
    Ok(())
}

/// The pairs' indices, the smallest value first.
fn ascending(values: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    order
}

/// The count that puts a cut in the widest gap a threshold within
/// [`REACH`] of `t_cut_pno` can reach, `occupations` being all of a pair's,
/// descending. Keeping every PNO is no cut, an infinite gap; keeping none
/// is not offered. `captured` where nothing else is wider.
fn widest(occupations: &[f64], t_cut_pno: f64, captured: usize) -> usize {
    let gap = |count: usize| match occupations.get(count) {
        Some(dropped) => occupations[count - 1] - dropped,
        None => f64::INFINITY,
    };
    if captured == 0 {
        return 0;
    }
    // A cut after `count` is a threshold t, n[count] < t ≤ n[count − 1].
    let reached = |count: &usize| {
        occupations[count - 1] >= t_cut_pno / REACH
            && occupations
                .get(*count)
                .is_none_or(|&dropped| dropped < t_cut_pno * REACH)
    };
    (1..=occupations.len())
        .filter(reached)
        .fold(
            captured,
            |best, count| {
                if gap(count) > gap(best) { count } else { best }
            },
        )
}

/// Which pairs [`cuts`] takes first.
#[derive(Clone, Copy)]
enum First {
    SmallestGap,
    LargestResponse,
}

/// Part 3, the cuts moved: the counts of the first `k` pairs set to
/// [`widest`]'s, and the Hessian there.
fn cuts(
    exact: &Exact<'_>,
    cache: Option<&Path>,
    first: First,
    moved: &[Option<usize>],
) -> Result<()> {
    let molecule = exact.molecule;
    let thresholds = Thresholds::default();
    let captured = Frozen::capture(molecule, &thresholds)?;
    let stage = HessianReference::new(molecule, &captured, &captured.reference)?.pairs;
    let occupations: Vec<Vec<f64>> = stage
        .pairs
        .iter()
        .map(|p| [&p.pno.pnos.occupations[..], &p.pno.pnos.dropped].concat())
        .collect();
    let (order, what) = match first {
        First::SmallestGap => {
            let gaps: Vec<f64> = captured
                .pairs
                .iter()
                .zip(&occupations)
                .map(|(pair, n)| match (pair.count, n.get(pair.count)) {
                    (0, _) | (_, None) => f64::INFINITY,
                    (count, Some(dropped)) => n[count - 1] - dropped,
                })
                .collect();
            (ascending(&gaps), "smallest gaps")
        }
        First::LargestResponse => {
            let pairs = captured.pairs.len();
            let responses = kept(cache, molecule, "responses", pairs, || {
                eprintln!("{}: the responses", molecule.name);
                Ok(Run::new(molecule, &captured)?.responses)
            })?;
            let order: Vec<usize> = ascending(&responses).into_iter().rev().collect();
            (order, "largest responses")
        }
    };
    println!();
    println!(
        "| {}, the {what} taken | Counts changed | Smallest gap | PNOs / pair | Response \
         norm | Largest element's error | Mean frequency error, cm⁻¹ | Largest | Largest above \
         {STRETCHES:.0} | Asymmetry |",
        molecule.name
    );
    println!("|---|---|---|---|---|---|---|---|---|---|");
    let mut taken: Vec<usize> = moved
        .iter()
        .map(|k| k.unwrap_or(order.len()).min(order.len()))
        .collect();
    taken.dedup();
    for k in taken {
        let mut frozen = captured.clone();
        for &p in &order[..k] {
            let count = &mut frozen.pairs[p].count;
            *count = widest(&occupations[p], thresholds.t_cut_pno, *count);
        }
        let changed = frozen.pairs.iter().zip(&captured.pairs);
        let changed = changed.filter(|(a, b)| a.count != b.count).count();
        eprintln!("{}: {k} taken, {changed} changed", molecule.name);
        let run = Run::new(molecule, &frozen)?;
        let errors = exact.compare(&run.hessian)?;
        println!(
            "| {k} of {} | {changed} | {:.2e} | {:.2} | {:.3e} | {:.3e} | {:.3} | {:+.3} | \
             {:+.3} | {:.1e} |",
            order.len(),
            run.smallest_gap(),
            run.pnos,
            run.responses.iter().map(|x| x * x).sum::<f64>().sqrt(),
            errors.element,
            errors.mean,
            errors.worst,
            errors.stretches,
            run.asymmetry
        );
    }
    Ok(())
}

/// The wall times of one thing, repeated.
#[derive(Default)]
struct Times(Vec<f64>);

impl Times {
    fn time<T>(&mut self, what: impl FnOnce() -> Result<T>) -> Result<T> {
        let start = Instant::now();
        let out = what()?;
        self.0.push(seconds(start));
        Ok(out)
    }

    fn mean(&self) -> f64 {
        self.0.iter().sum::<f64>() / self.0.len() as f64
    }

    /// The mean, and the least and the most.
    fn cell(&self) -> String {
        let least = self.0.iter().copied().fold(f64::INFINITY, f64::min);
        format!("{:.2} ({least:.2} to {:.2})", self.mean(), largest(&self.0))
    }
}

/// Part 4: a direction beside a gradient, over the first `directions`
/// coordinates, all of them for none given.
///
/// Each round times one DF-RHF and one gradient, and one direction, the
/// gradient first in every other round, so that neither gains by its place;
/// a single direction has two rounds. The reference is timed before the
/// rounds and after. One untimed gradient goes first.
///
/// Without `whole` it is [`without_fock_hessian`]'s, and the matrix has no
/// cost: a direction's time is its own, its result is not `H v`.
fn cost(molecule: &TestMolecule, directions: Option<usize>, whole: bool) -> Result<()> {
    let frozen = Frozen::capture(molecule, &Thresholds::default())?;
    let gradient_there =
        |scf: &Golden| frozen_gradient(molecule, &frozen, scf, PnoResponse::Relaxed);
    gradient_there(&frozen.reference)?;
    let [mut scf, mut gradient, mut shared, mut direction]: [Times; 4] = Default::default();
    let build = || match whole {
        true => HessianReference::new(molecule, &frozen, &frozen.reference),
        false => without_fock_hessian(molecule, &frozen),
    };
    eprintln!("  peak {:.2} GB before the reference", peak()?);
    let reference = shared.time(build)?;
    eprintln!("  peak {:.2} GB after it", peak()?);

    let n = reference.coordinates();
    let taken = directions.unwrap_or(n).clamp(1, n);
    let rounds = taken.max(2);
    let mut columns: Vec<HessianVector> = Vec::with_capacity(rounds);
    for round in 0..rounds {
        for gradients_turn in [round % 2 == 0, round % 2 != 0] {
            if gradients_turn {
                let converged = scf.time(|| molecule.computed())?;
                gradient.time(|| gradient_there(&converged))?;
            } else {
                columns.push(direction.time(|| along_axis(&reference, round % taken))?);
            }
        }
        eprintln!(
            "  {} of {rounds}: gradient {:.2} s, direction {:.2} s",
            round + 1,
            gradient.0[round],
            direction.0[round]
        );
    }
    let stages = reference.seconds.clone();
    drop(reference);
    shared.time(build)?;
    let peak = peak()?;

    let over_columns = |of: &dyn Fn(&HessianVector) -> f64| {
        columns.iter().map(of).sum::<f64>() / columns.len() as f64
    };
    println!();
    println!(
        "| {}, wall time, s, {rounds} rounds | Mean (least to most) |",
        molecule.name
    );
    println!("|---|---|");
    println!("| a DF-RHF | {} |", scf.cell());
    println!(
        "| **a gradient**, its energy included, its DF-RHF not | {} |",
        gradient.cell()
    );
    for (name, s) in &stages {
        println!("| what the directions share, the first time: {name} | {s:.2} |");
    }
    println!("| **what the directions share** | {} |", shared.cell());
    for (k, (name, _)) in columns[0].seconds.iter().enumerate() {
        let mean = over_columns(&|c| c.seconds[k].1);
        println!("| a direction: {name} | {mean:.2} |");
    }
    println!(
        "| **a direction**, over {taken} of the {n} | {} |",
        direction.cell()
    );
    println!(
        "| a direction / a gradient | {:.2} |",
        direction.mean() / gradient.mean()
    );
    println!(
        "| a direction's Fock builds, amplitude updates, multipliers' Fock builds | {:.1}, {:.1}, \
         {:.1} |",
        over_columns(&|c| c.iterations.orbitals as f64),
        over_columns(&|c| c.iterations.amplitudes as f64),
        over_columns(&|c| c.iterations.multipliers as f64)
    );
    println!("| peak resident memory, GB | {peak:.2} |");
    if !whole {
        println!("| the reference is without the Fock second derivatives | |");
        return Ok(());
    }
    let matrix = shared.mean() + n as f64 * direction.mean();
    let by_gradients = (2 * n) as f64 * (scf.mean() + gradient.mean());
    println!("| **the matrix**: what is shared and {n} directions, from the means | {matrix:.0} |");
    println!(
        "| **{} gradients**, each after its DF-RHF, from the means | {by_gradients:.0} |",
        2 * n
    );
    println!(
        "| the matrix / the gradients | {:.2} |",
        matrix / by_gradients
    );
    Ok(())
}

/// `HessianReference::new`'s steps but its last, the second derivatives of
/// the Fock matrix, which hold `3N` three-centre tensors at once: 78 on
/// octane. A direction multiplies them by v and does nothing else with them,
/// so with zeros in their place it takes its own time, and its `fock` term,
/// so its total, is wrong.
fn without_fock_hessian<'a>(
    molecule: &TestMolecule,
    frozen: &'a Frozen,
) -> Result<HessianReference<'a>> {
    let golden = &frozen.reference;
    let integrals = Integrals::new(molecule.basis()?, molecule.aux_basis()?, frozen.origin);
    let f_ao = ao_fock(golden);
    let orbitals = OrbitalInputs {
        c_core: &golden.c[..golden.nao * golden.n_frozen],
        c_val: golden.valence(),
        f_ao: &f_ao,
    };
    let stage = orbital_stage(frozen, &integrals, &orbitals)?;
    let pairs = pair_stage(frozen, &stage.inputs, RESIDUAL_TOLERANCE)?;
    let reverse = pairs_adjoint(frozen, &stage.inputs, &pairs, PnoResponse::Relaxed)?;
    let point = StagePoint {
        frozen,
        integrals: &integrals,
        orbitals,
        stage: &stage,
    };
    let stage_adjoint = StageAdjoint::new(
        &point,
        reverse.fit.clone(),
        reverse.paos.clone(),
        reverse.fock.clone(),
    );
    let (fit, paos) = (reverse.fit, reverse.paos);
    let adjoint = orbitals_adjoint(
        frozen,
        &integrals,
        &orbitals,
        &stage,
        fit,
        paos,
        &reverse.fock,
    )?;
    eprintln!("  peak {:.2} GB: energy, backwards", peak()?);

    let scf = ScfReference::new(molecule, golden)?;
    let c_bar = [&adjoint.c_core[..], &adjoint.c_val].concat();
    let overlap = &integrals.overlap;
    let relaxed = relax(&scf.scf, overlap, scf.n_core, &c_bar, &adjoint.f_ao)?;
    let relax = RelaxReference::new(&scf, &c_bar, &adjoint.f_ao, &relaxed);
    eprintln!("  peak {:.2} GB: orbital response", peak()?);
    let explicit = explicit_hessian(&integrals, frozen.origin, &adjoint);
    eprintln!("  peak {:.2} GB: integrals' second derivatives", peak()?);
    Ok(HessianReference {
        frozen,
        energy: pairs.energy(),
        fock: vec![0.0; (3 * molecule.molecule.natoms() as usize).pow(2)],
        energy_weighted: overlap_hessian(&integrals.basis, &relaxed.overlap),
        scf,
        integrals,
        stage,
        pairs,
        stage_adjoint,
        relax,
        explicit,
        seconds: Vec::new(),
    })
}

/// The process's largest resident memory so far, GB; Linux's `VmHWM`.
fn peak() -> Result<f64> {
    let status = std::fs::read_to_string("/proc/self/status")
        .map_err(|e| Error::io(format!("'/proc/self/status': {e}")))?;
    status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:")?.split_whitespace().next())
        .and_then(|kib| kib.parse::<f64>().ok())
        .map(|kib| kib * 1024.0 / 1e9)
        .ok_or_else(|| Error::io("'/proc/self/status' has no VmHWM".to_owned()))
}

/// The arguments after the part and the molecule as numbers, `all` none.
fn numbers<T: std::str::FromStr>(arguments: &[String]) -> Result<Vec<Option<T>>> {
    arguments
        .iter()
        .map(|a| match a.as_str() {
            "all" => Ok(None),
            a => a
                .parse()
                .map(Some)
                .map_err(|_| Error::config(format!("'{a}' is not a number"))),
        })
        .collect()
}

/// A sweep's values: those given, or `defaults`.
fn values(arguments: &[String], defaults: &[f64]) -> Result<Vec<f64>> {
    if arguments.is_empty() {
        return Ok(defaults.to_vec());
    }
    numbers(arguments)?
        .into_iter()
        .map(|v| v.ok_or_else(|| Error::config("a sweep takes numbers, not 'all'".to_owned())))
        .collect()
}

const USAGE: &str = "usage: dlpno_hessian_study [--cache <dir>] \
                     <reference | accuracy | pno | domains | gaps | cuts | responses | cost | \
                     cost-direction> <molecule> [value …]";

fn run(mut arguments: Vec<String>) -> Result<()> {
    let mut cache: Option<PathBuf> = None;
    if arguments.first().is_some_and(|a| a == "--cache") && arguments.len() > 1 {
        cache = Some(arguments[1].clone().into());
        arguments.drain(..2);
    }
    let [part, name, rest @ ..] = &arguments[..] else {
        return Err(Error::config(USAGE.to_owned()));
    };
    let molecule = load(name)?;
    let exact = || Exact::new(&molecule, cache.as_deref());
    println!(
        "{part} {name}: {} cores, {} rayon threads",
        std::thread::available_parallelism().map_or(0, std::num::NonZero::get),
        rayon::current_num_threads(),
    );
    match part.as_str() {
        "reference" => exact().map(|_| ()),
        "accuracy" => accuracy(&exact()?),
        "pno" => {
            let values = values(rest, &T_CUT_PNOS)?;
            sweep(&exact()?, "t_cut_pno", &values, |t, v| t.t_cut_pno = v)
        }
        "domains" => {
            let values = values(rest, &T_CUT_DOS)?;
            sweep(&exact()?, "t_cut_do", &values, |t, v| t.t_cut_do = v)
        }
        "gaps" => gaps(&molecule, cache.as_deref()),
        "cuts" | "responses" => {
            let first = match part.as_str() {
                "cuts" => First::SmallestGap,
                _ => First::LargestResponse,
            };
            let taken = numbers(rest)?;
            let taken = if taken.is_empty() {
                vec![Some(0), Some(5), Some(20), None]
            } else {
                taken
            };
            cuts(&exact()?, cache.as_deref(), first, &taken)
        }
        "cost" | "cost-direction" => {
            let directions = numbers(rest)?.first().copied().unwrap_or(Some(1));
            cost(&molecule, directions, part == "cost")
        }
        _ => Err(Error::config(USAGE.to_owned())),
    }
}

fn main() -> ExitCode {
    match run(std::env::args().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("dlpno_hessian_study: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::widest;

    #[test]
    fn a_cut_moves_to_the_widest_gap_in_reach() {
        // t = 1: thresholds in (1/3, 3). The gap of 90 above 10 is out of
        // reach, the one below 10 is reached from t = 3.
        let n = [100.0, 10.0, 2.9, 1.1, 0.9, 0.1, 0.01];
        assert_eq!(widest(&n, 1.0, 4), 2);
        // With 10 kept out by a dropped 3.5, the widest is 3.5 to 1.1.
        assert_eq!(widest(&[10.0, 3.5, 1.1, 0.9, 0.1], 1.0, 3), 2);
        // Keeping all is no cut, and wins when the last is in reach.
        assert_eq!(widest(&[10.0, 0.9, 0.5], 1.0, 1), 3);
        // Nothing in reach is wider than the captured one's.
        assert_eq!(widest(&[10.0, 0.1, 0.05], 1.0, 1), 1);
        // A pair with no PNO keeps none.
        assert_eq!(widest(&[0.9, 0.1], 1.0, 0), 0);
    }
}
