//! The study of the DLPNO-CCSD gradient (#6229), in parts, each a run of its
//! own:
//!
//! - `truncation`: the gradient against the canonical one's golden, one
//!   threshold at a time, then the three presets, on butane;
//! - `responses`: what the PNO response, the singles spaces' alone, the weak
//!   pairs' multipliers and `ΔE_crude` are each worth, on butane and octane;
//! - `terms`: the terms, the solves, the wall time and the memory at the
//!   defaults, on h2o_dimer, butane and octane;
//! - `steps`: where the unfrozen energy of h2o_dimer steps along seeded
//!   directions, by how much, and which choice changed there;
//! - `zero`: butane at zero thresholds against the golden.
//!
//! The output is `notes/study.md`'s tables, markdown, on stdout; progress on
//! stderr. From `experimental/dlpno/ccsd_gradient`:
//!
//! ```text
//! cargo run --release --locked --bin dlpno_ccsd_gradient_study -- <part> [<molecule>...]
//! ```

#![forbid(unsafe_code)]

use std::process::ExitCode;
use std::time::Instant;

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Atom;
use fb_core::error_handling::{Error, Result};
use fb_core::types::Double3;
use fb_dlpno_ccsd::energy::correlate;
use fb_dlpno_ccsd::pairs::classify;
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ccsd_gradient::crude::crude_adjoint;
use fb_dlpno_ccsd_gradient::frozen::{Frozen, SOLVER, orbital_stage, pair_stage};
use fb_dlpno_ccsd_gradient::goldens;
use fb_dlpno_ccsd_gradient::gradient::{
    Choices, ENERGY_STAGES, Gradient, frozen_gradient, geometry_gradient,
};
use fb_dlpno_ccsd_gradient::lambda;
use fb_dlpno_ccsd_gradient::orbitals::orbitals_adjoint;
use fb_dlpno_ccsd_gradient::pairs::{Response, WeakResponse, pairs_adjoint};
use fb_dlpno_ccsd_gradient::pno;
use fb_dlpno_mp2::domains::Domains;
use fb_dlpno_mp2::energy::{self, Orbitals};
use fb_dlpno_mp2::molecules::{self, TestMolecule};
use fb_dlpno_mp2_gradient::frozen::{self as mp2, Integrals, OrbitalInputs, ao_fock};
use fb_dlpno_mp2_gradient::pairs::PnoResponse;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

/// A geometry optimizer's usual bound on the gradient's largest component,
/// hartree per bohr.
const OPTIMIZER: f64 = 3e-4;

/// One part: its name, the molecules it runs on unless some are named, and
/// what it does to each.
type Part = (
    &'static str,
    &'static [&'static str],
    fn(&str) -> Result<()>,
);

const PARTS: [Part; 5] = [
    ("truncation", &["butane"], truncation),
    ("responses", &["butane", "octane"], responses),
    ("terms", &["h2o_dimer", "butane", "octane"], terms),
    ("steps", &["h2o_dimer"], steps),
    ("zero", &["butane"], zero),
];

fn norm(x: &[f64]) -> f64 {
    x.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn less(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}

/// A markdown table's head.
fn head(columns: &[&str]) {
    println!();
    println!("| {} |", columns.join(" | "));
    println!("|{}", "---|".repeat(columns.len()));
}

/// One threshold moved, every other at its default: the points, each a label
/// and a whole set.
struct Sweep {
    name: &'static str,
    points: Vec<(String, CcsdThresholds)>,
}

fn sweep(name: &'static str, values: &[f64], set: fn(&mut CcsdThresholds, f64)) -> Sweep {
    let point = |&v: &f64| {
        let mut t = CcsdThresholds::default();
        set(&mut t, v);
        (format!("{v:e}"), t)
    };
    let points = values.iter().map(point).collect();
    Sweep { name, points }
}

/// Loose, Normal and Tight as `../ccsd`'s sweeps have them: `t_cut_pno` × 10,
/// 1, 0.1; `t_cut_do` × 2, 1, 0.5; `t_cut_pairs` × 10, 1, 0.1.
fn presets() -> Sweep {
    let preset = |label: &str, pno: f64, d: f64, pairs: f64| {
        let mut t = CcsdThresholds::with_pairs(CcsdThresholds::default().t_cut_pairs * pairs);
        t.mp2.t_cut_pno *= pno;
        t.mp2.t_cut_do *= d;
        (label.to_owned(), t)
    };
    Sweep {
        name: "preset",
        points: vec![
            preset("Loose", 10.0, 2.0, 10.0),
            preset("Normal", 1.0, 1.0, 1.0),
            preset("Tight", 0.1, 0.5, 0.1),
        ],
    }
}

/// The gradient at one set of thresholds, over orbitals already made.
struct Run {
    gradient: Gradient,
    /// Strong, weak and dropped pairs.
    pairs: [usize; 3],
    /// Mean PNOs of a strong pair, mean orbitals of a singles space.
    spaces: [f64; 2],
    /// `ΔE_DIP`, which the gradient leaves out, hartree.
    dipole: f64,
    /// The choices and the gradient, seconds.
    seconds: f64,
}

fn mean(sizes: impl Iterator<Item = usize>) -> f64 {
    let (sum, count) = sizes.fold((0, 0), |(s, c), x| (s + x, c + 1));
    sum as f64 / f64::from(count.max(1))
}

impl Run {
    fn new(
        molecule: &TestMolecule,
        orbitals: &Orbitals,
        thresholds: &CcsdThresholds,
    ) -> Result<Run> {
        let start = Instant::now();
        let pairs = classify(orbitals, thresholds)?;
        let choices = Choices::of(orbitals, &pairs, thresholds)?;
        let dipole = pairs.delta_e_dip;
        drop(pairs);
        let gradient =
            frozen_gradient(molecule, &choices, &orbitals.reference, Response::default())?;
        let kept = &choices.kept;
        let strong = kept.strong.iter().filter(|&&s| s).count();
        let counts = kept.mp2.pairs.iter().zip(&kept.strong);
        let run = Run {
            pairs: [
                strong,
                kept.strong.len() - strong,
                choices.dropped.pairs.len(),
            ],
            spaces: [
                mean(counts.filter(|(_, s)| **s).map(|(p, _)| p.count)),
                mean(kept.singles.iter().copied()),
            ],
            dipole,
            seconds: start.elapsed().as_secs_f64(),
            gradient,
        };
        eprintln!(
            "  E {:.10}, {} + {} updates, {:.1} s",
            run.energy(),
            run.gradient.amplitude_iterations,
            run.gradient.lambda_iterations,
            run.seconds
        );
        Ok(run)
    }

    /// The method's energy, `ΔE_DIP` with it.
    fn energy(&self) -> f64 {
        self.gradient.energy.total() + self.dipole
    }

    /// Its row of a sweep: against the golden, and against the defaults.
    fn row(&self, label: &str, golden: &goldens::CanonicalGradient, defaults: &[f64]) -> String {
        let total = &self.gradient.total;
        let error = less(total, &golden.gradient);
        let gaps = self.gradient.gaps();
        format!(
            "| {label} | {:.2e} | {:.2e} | {:.2e} | {:.2} | {:.2e} | {} / {} / {} | {:.1} / {:.1} \
             | {:.1e} / {:.1e} | {:.0} |",
            self.energy() - golden.e_corr,
            largest(&error),
            norm(&error),
            largest(&error) / OPTIMIZER,
            largest(&less(total, defaults)),
            self.pairs[0],
            self.pairs[1],
            self.pairs[2],
            self.spaces[0],
            self.spaces[1],
            gaps.pair,
            gaps.single,
            self.seconds,
        )
    }
}

const SWEEP_COLUMNS: [&str; 9] = [
    "E − canonical (Eh)",
    "Gradient's error: largest (Eh/bohr)",
    "its norm",
    "largest / 3e-4",
    "Largest change from the defaults",
    "Strong / weak / dropped",
    "PNOs a strong pair / singles",
    "Smallest gap, pairs / singles",
    "Seconds",
];

fn truncation(name: &str) -> Result<()> {
    let sweeps = [
        sweep("t_cut_pno", &[1e-6, 3.33e-7, 1e-7, 1e-8], |t, v| {
            t.mp2.t_cut_pno = v;
        }),
        sweep("t_cut_pairs", &[1e-3, 1e-4, 1e-5], |t, v| {
            *t = CcsdThresholds::with_pairs(v);
        }),
        sweep(
            "singles_pno_scale",
            &[1.0, 0.1, 0.03, 0.01, 1e-3],
            |t, v| {
                t.singles_pno_scale = v;
            },
        ),
        presets(),
    ];
    let golden = goldens::canonical_gradient(name)?;
    let molecule = molecules::load(name)?;
    let orbitals = energy::orbitals(&molecule)?;
    println!(
        "{name}: canonical E {:.10} Eh, gradient's largest component {:.4e}, norm {:.4e} Eh/bohr",
        golden.e_corr,
        largest(&golden.gradient),
        norm(&golden.gradient),
    );
    // A set several sweeps share, the defaults, is run once.
    let mut done: Vec<(CcsdThresholds, Run)> = Vec::new();
    eprintln!("the defaults");
    let defaults = CcsdThresholds::default();
    done.push((defaults, Run::new(&molecule, &orbitals, &defaults)?));
    for s in sweeps {
        let mut columns = vec![s.name];
        columns.extend(SWEEP_COLUMNS);
        head(&columns);
        for (label, t) in &s.points {
            let at = match done.iter().position(|(d, _)| d == t) {
                Some(at) => at,
                None => {
                    eprintln!("{} {label}", s.name);
                    done.push((*t, Run::new(&molecule, &orbitals, t)?));
                    done.len() - 1
                }
            };
            println!(
                "{}",
                done[at].1.row(label, &golden, &done[0].1.gradient.total)
            );
        }
    }
    Ok(())
}

/// One solve of the amplitudes and of the multipliers, and from it the
/// gradient with each part left out: `gradient::frozen_gradient`'s order,
/// its pair stage kept.
fn responses(name: &str) -> Result<()> {
    let start = Instant::now();
    let molecule = molecules::load(name)?;
    let choices = Choices::capture(&molecule, &CcsdThresholds::default())?;
    let Choices { kept, dropped } = &choices;
    let reference = &kept.mp2.reference;
    let origin = kept.mp2.origin;
    let integrals = Integrals::new(molecule.basis()?, molecule.aux_basis()?, origin);
    let f_ao = ao_fock(reference);
    let orbitals = OrbitalInputs {
        c_core: &reference.c[..reference.nao * reference.n_frozen],
        c_val: reference.valence(),
        f_ao: &f_ao,
    };
    let stage = orbital_stage(kept, &integrals, &orbitals)?;
    let inputs = &stage.mp2.inputs;
    let pairs = pair_stage(kept, inputs, &stage.like, &SOLVER)?;
    let multipliers = lambda::solve(
        &pairs.equations,
        &pairs.solution.amplitudes,
        lambda::RESIDUAL,
        lambda::MAX_ITERATIONS,
    )?;
    eprintln!(
        "{name}: both solves by {:.0} s",
        start.elapsed().as_secs_f64()
    );
    let total = |response: Response| -> Result<Vec<f64>> {
        let reverse = pairs_adjoint(kept, inputs, &stage.like, &pairs, &multipliers, response)?;
        let adjoint = orbitals_adjoint(
            kept,
            &integrals,
            &orbitals,
            &stage,
            reverse.source,
            reverse.paos,
            &reverse.fock,
        )?;
        let gradient = geometry_gradient(&molecule, reference, &integrals, origin, &adjoint)?;
        eprintln!("  {response:?} by {:.0} s", start.elapsed().as_secs_f64());
        Ok(gradient.total())
    };
    let on = Response::default();
    let off = PnoResponse::Unrelaxed;
    let pno = |pair, single| Response {
        pno: pno::Response { pair, single },
        ..on
    };
    // The dropped pairs' share is a sum of its own: nothing is solved with it.
    let of_dropped = crude_adjoint(dropped, &integrals, &orbitals)?;
    let of_dropped = geometry_gradient(
        &molecule,
        reference,
        &integrals,
        origin,
        &of_dropped.adjoint,
    )?
    .total();
    let without_dropped = total(on)?;
    let mut full = without_dropped.clone();
    full.iter_mut().zip(&of_dropped).for_each(|(x, y)| *x += y);
    let weak = Response {
        weak: WeakResponse::Unrelaxed,
        ..on
    };
    let rows = [
        ("the PNO response, both spaces'", total(pno(off, off))?),
        ("the singles spaces' alone", total(pno(on.pno.pair, off))?),
        ("the weak pairs' multipliers", total(weak)?),
        ("`ΔE_crude`", less(&without_dropped, &of_dropped)),
    ];
    println!(
        "{name}: the full gradient's largest component {:.4e}, norm {:.4e} Eh/bohr",
        largest(&full),
        norm(&full)
    );
    head(&[
        "Left out",
        "Largest difference (Eh/bohr)",
        "Its norm",
        "Largest / 3e-4",
    ]);
    for (what, without) in rows {
        // Each row but the last is without the dropped pairs on both sides.
        let difference = less(&without_dropped, &without);
        println!(
            "| {what} | {:.3e} | {:.3e} | {:.2} |",
            largest(&difference),
            norm(&difference),
            largest(&difference) / OPTIMIZER,
        );
    }
    Ok(())
}

/// The process' peak resident memory since [`reset_peak`], MiB; `None` where
/// `/proc` has none.
fn peak() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find_map(|l| l.strip_prefix("VmHWM:"))?;
    let kib: f64 = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
    Some(kib / 1024.0)
}

fn resident(mib: Option<f64>) -> String {
    mib.map_or("—".into(), |x| format!("{x:.0}"))
}

/// Whether the kernel took the reset: without it a peak is the process' own.
fn reset_peak() -> bool {
    std::fs::write("/proc/self/clear_refs", "5").is_ok()
}

/// The terms, the solves, the wall time and the memory at the defaults.
fn terms(name: &str) -> Result<()> {
    let molecule = molecules::load(name)?;
    let thresholds = CcsdThresholds::default();
    let start = Instant::now();
    molecule.computed()?;
    let scf = start.elapsed().as_secs_f64();
    let orbitals = energy::orbitals(&molecule)?;

    let mut reset = reset_peak();
    eprintln!("{name}: the energy");
    let forward = correlate(&orbitals, &thresholds)?;
    let forward_peak = peak();
    reset &= reset_peak();
    eprintln!("{name}: the gradient");
    let run = Run::new(&molecule, &orbitals, &thresholds)?;
    let gradient_peak = peak();
    let g = &run.gradient;

    println!("{name}, at the defaults");
    head(&["Norm over the 3N components (Eh/bohr)", ""]);
    println!("| **gradient** | **{:.4e}** |", norm(&g.total));
    println!("| its largest component | {:.4e} |", largest(&g.total));
    let terms = g.geometry.terms();
    for (term, values) in &terms {
        println!("| {term} | {:.3e} |", norm(values));
    }
    let (s, w) = (&g.geometry.explicit.overlap, &g.geometry.energy_weighted);
    let sum: Vec<f64> = s.iter().zip(w).map(|(s, w)| s + w).collect();
    println!("| overlap + energy-weighted | {:.3e} |", norm(&sum));

    let e = &g.energy;
    let gaps = g.gaps();
    head(&["The frozen choices and the solves", ""]);
    println!(
        "| E_CCSD / E_weak / ΔE_PNO / ΔE_crude (Eh) | {:.8} / {:.2e} / {:.2e} / {:.2e} |",
        e.strong,
        e.weak + 0.0,
        e.pno + 0.0,
        e.crude + 0.0
    );
    println!("| ΔE_DIP, left out (Eh) | {:.2e} |", run.dipole + 0.0);
    println!(
        "| strong / weak / dropped pairs | {} / {} / {} |",
        run.pairs[0], run.pairs[1], run.pairs[2]
    );
    println!(
        "| PNOs a strong pair / singles | {:.1} / {:.1} |",
        run.spaces[0], run.spaces[1]
    );
    println!(
        "| smallest occupation gap, pairs / singles | {:.1e} / {:.1e} |",
        gaps.pair, gaps.single
    );
    println!(
        "| updates of the amplitudes to 1e-9, to 1e-12 / of the multipliers to 1e-12 | {}, {} / {} |",
        forward.iterations, g.amplitude_iterations, g.lambda_iterations
    );
    println!("| z-vector Fock builds | {} |", g.geometry.iterations);

    let made = (forward.timings.total() - forward.timings.orbitals).as_secs_f64();
    head(&["Wall time (s)", ""]);
    println!("| the DF-RHF alone | {scf:.2} |");
    println!("| `correlate`, its orbitals made | {made:.2} |");
    let seconds = |stages: &[(&str, f64)]| stages.iter().map(|x| x.1).sum::<f64>();
    let energy = seconds(&g.seconds[..ENERGY_STAGES]);
    let whole = seconds(&g.seconds);
    println!("| the choices | {:.2} |", run.seconds - whole);
    for (k, (stage, s)) in g.seconds.iter().enumerate() {
        println!("| {stage} | {s:.2} |");
        if k + 1 == ENERGY_STAGES {
            println!("| **one frozen energy**, the three above | **{energy:.2}** |");
        }
    }
    println!("| **gradient**, its energy included | **{whole:.2}** |");
    println!("| gradient / frozen energy | {:.1} |", whole / energy);

    let held = &forward.storage;
    let mib = |bytes: usize| bytes as f64 / f64::from(1 << 20);
    head(&["Memory (MiB)", ""]);
    println!(
        "| the pairs' fitted blocks, their metric factors | {:.0} |",
        mib(held.blocks + held.metrics)
    );
    println!(
        "| the three integral sets | {:.0} |",
        mib(held.half + held.pao_pairs + held.lmo_pairs)
    );
    println!(
        "| the overlaps, the doubles | {:.0} |",
        mib(held.overlaps + held.doubles)
    );
    println!(
        "| peak resident, `correlate` | {} |",
        resident(forward_peak)
    );
    println!(
        "| peak resident, the gradient | {} |",
        resident(gradient_peak)
    );
    if !reset {
        println!();
        println!("The kernel refused a reset: each peak is the process' since its start.");
    }
    Ok(())
}

/// The largest displacement of `steps`, bohr, and the points to a side.
const REACH: f64 = 4e-3;
const POINTS: i32 = 8;
/// A step is located to within this, bohr.
const LOCATED: f64 = 1e-5;
/// The seeded directions; the first is `tests/frozen.rs`'.
const SEEDS: std::ops::RangeInclusive<u64> = 1..=12;

/// The choices and energies along one direction.
struct Path<'a> {
    molecule: &'a TestMolecule,
    choices: &'a Choices,
    thresholds: CcsdThresholds,
    direction: Vec<f64>,
}

/// The unfrozen choices at one displacement, and `E − E_frozen` there: the
/// energy at them less that at the reference geometry's, over one SCF.
struct Displaced {
    at: f64,
    choices: Choices,
    apart: f64,
}

impl Path<'_> {
    fn at(&self, h: f64) -> Result<Displaced> {
        let molecule = moved(self.molecule, &self.direction, h);
        let orbitals = energy::orbitals(&molecule)?;
        let pairs = classify(&orbitals, &self.thresholds)?;
        let choices = Choices::of(&orbitals, &pairs, &self.thresholds)?;
        let reference = &orbitals.reference;
        let f_ao = ao_fock(reference);
        let of = |choices: &Choices| -> Result<f64> {
            let origin = choices.kept.mp2.origin;
            let integrals = Integrals::new(molecule.basis()?, molecule.aux_basis()?, origin);
            let orbitals = OrbitalInputs {
                c_core: &reference.c[..reference.nao * reference.n_frozen],
                c_val: reference.valence(),
                f_ao: &f_ao,
            };
            choices.energy(&integrals, &orbitals)
        };
        Ok(Displaced {
            at: h,
            apart: of(&choices)? - of(self.choices)?,
            choices,
        })
    }

    /// Every step between `a` and `b`, located by halving: a line each, and
    /// their jumps' sizes into `jumps`.
    fn between(&self, a: &Displaced, b: &Displaced, jumps: &mut Vec<f64>) -> Result<()> {
        let changes = changes(&a.choices, &b.choices);
        if changes.is_empty() {
            return Ok(());
        }
        if (b.at - a.at).abs() > LOCATED {
            let middle = self.at(0.5 * (a.at + b.at))?;
            self.between(a, &middle, jumps)?;
            return self.between(&middle, b, jumps);
        }
        let jump = b.apart - a.apart;
        println!(
            "| {:+.2e} to {:+.2e} | {} | {jump:+.2e} |",
            a.at,
            b.at,
            changes.join("; ")
        );
        jumps.push(jump.abs());
        Ok(())
    }
}

/// `molecule` moved by `h` along `direction`, bohr.
fn moved(molecule: &TestMolecule, direction: &[f64], h: f64) -> TestMolecule {
    let from = &molecule.molecule;
    let atoms = from.atoms().iter().zip(direction.chunks_exact(3));
    let atoms = atoms.map(|(atom, d)| {
        let r = atom.position;
        Atom {
            position: Double3 {
                x: r.x + h * d[0],
                y: r.y + h * d[1],
                z: r.z + h * d[2],
            },
            ..*atom
        }
    });
    TestMolecule {
        molecule: Molecule::new(atoms.collect(), from.charge(), from.multiplicity()),
        ..molecule.clone()
    }
}

/// What differs between two captures, in words.
fn changes(a: &Choices, b: &Choices) -> Vec<String> {
    let mut out = Vec::new();
    kept_changes(&a.kept, &b.kept, &mut out);
    // With no pair dropped nothing reads the crude pass's maps.
    if !(a.dropped.pairs.is_empty() && b.dropped.pairs.is_empty()) {
        problem_changes("dropped ", &a.dropped, &b.dropped, &mut out);
    }
    out
}

fn kept_changes(a: &Frozen, b: &Frozen, out: &mut Vec<String>) {
    problem_changes("", &a.mp2, &b.mp2, out);
    if a.mp2.domains.pairs == b.mp2.domains.pairs {
        for (p, [i, j]) in a.mp2.domains.pairs.iter().enumerate() {
            if a.strong[p] != b.strong[p] {
                let to = if b.strong[p] { "strong" } else { "weak" };
                out.push(format!("pair {i},{j} becomes {to}"));
            }
        }
    }
    for (i, (a, b)) in a.singles.iter().zip(&b.singles).enumerate() {
        if a != b {
            out.push(format!("LMO {i}'s singles {a} to {b}"));
        }
    }
}

/// The maps, the pair list, and each pair's rank and count.
fn problem_changes(label: &str, a: &mp2::Frozen, b: &mp2::Frozen, out: &mut Vec<String>) {
    let maps = |d: &Domains| {
        [
            d.lmo_ao.clone(),
            d.pao_ao.clone(),
            d.lmo_pao.clone(),
            d.lmo_aux.clone(),
        ]
    };
    let names = ["L(i→μ)", "L(μ̃→ν)", "L(i→μ̃)", "L(i→K)"];
    for ((name, a), b) in names.iter().zip(maps(&a.domains)).zip(maps(&b.domains)) {
        if a != b {
            out.push(format!("{label}map {name}"));
        }
    }
    if a.domains.pairs != b.domains.pairs {
        let (a, b) = (a.domains.pairs.len(), b.domains.pairs.len());
        out.push(format!("{label}pair list, {a} to {b}"));
        return;
    }
    let both = a.domains.pairs.iter().zip(a.pairs.iter().zip(&b.pairs));
    for ([i, j], (a, b)) in both {
        if a.rank != b.rank {
            let (a, b) = (a.rank, b.rank);
            out.push(format!("{label}pair {i},{j}'s rank {a} to {b}"));
        }
        if a.count != b.count {
            let (a, b) = (a.count, b.count);
            out.push(format!("{label}pair {i},{j}'s PNOs {a} to {b}"));
        }
    }
}

/// A seeded unit direction in `n` coordinates, `tests/frozen.rs`' at seed 1.
fn direction(seed: u64, n: usize) -> Vec<f64> {
    let mut rng = XorShiftRng::seed_from_u64(seed);
    let mut v: Vec<f64> = (0..n).map(|_| rng.random_range(-1.0..1.0)).collect();
    let length = norm(&v);
    v.iter_mut().for_each(|x| *x /= length);
    v
}

fn steps(name: &str) -> Result<()> {
    let molecule = molecules::load(name)?;
    let thresholds = CcsdThresholds::default();
    let choices = Choices::capture(&molecule, &thresholds)?;
    let n = 3 * molecule.molecule.atoms().len();
    let mut path = Path {
        molecule: &molecule,
        choices: &choices,
        thresholds,
        direction: Vec::new(),
    };
    println!("{name}: E − E_frozen along seeded unit directions, to {REACH:e} bohr either way");
    let mut all = Vec::new();
    let mut crossed = 0;
    for seed in SEEDS {
        eprintln!("seed {seed}");
        path.direction = direction(seed, n);
        // The first direction's whole profile; of the others the ends, and
        // the reference between them.
        let points = if seed == *SEEDS.start() { POINTS } else { 1 };
        let profile = (-points..=points)
            .map(|k| path.at(REACH * f64::from(k) / f64::from(points)))
            .collect::<Result<Vec<Displaced>>>()?;
        if points > 1 {
            head(&["h (bohr)", "E − E_frozen (Eh)", "Changed since h = 0"]);
            for x in &profile {
                let changes = changes(&choices, &x.choices).join("; ");
                println!("| {:+.1e} | {:+.2e} | {changes} |", x.at, x.apart);
            }
        }
        println!();
        println!("Seed {seed}:");
        head(&["Between (bohr)", "Changes", "Jump (Eh)"]);
        let mut jumps = Vec::new();
        for pair in profile.windows(2) {
            path.between(&pair[0], &pair[1], &mut jumps)?;
        }
        crossed += usize::from(!jumps.is_empty());
        all.extend(jumps);
    }
    all.sort_by(f64::total_cmp);
    println!();
    println!(
        "{crossed} of {} directions meet a step, {} in all; the median {:.1e} Eh, the largest {:.1e}",
        SEEDS.count(),
        all.len(),
        all.get(all.len() / 2).copied().unwrap_or(0.0),
        all.last().copied().unwrap_or(0.0),
    );
    Ok(())
}

fn zero(name: &str) -> Result<()> {
    let golden = goldens::canonical_gradient(name)?;
    let molecule = molecules::load(name)?;
    let orbitals = energy::orbitals(&molecule)?;
    eprintln!("{name}: zero thresholds");
    let run = Run::new(&molecule, &orbitals, &CcsdThresholds::zero())?;
    let error = less(&run.gradient.total, &golden.gradient);
    head(&[
        "Zero thresholds",
        "E − canonical (Eh)",
        "Gradient's error: largest (Eh/bohr)",
        "its norm",
        "Updates of t / λ",
        "Seconds",
    ]);
    println!(
        "| {name} | {:.1e} | {:.1e} | {:.1e} | {} / {} | {:.0} |",
        run.energy() - golden.e_corr,
        largest(&error),
        norm(&error),
        run.gradient.amplitude_iterations,
        run.gradient.lambda_iterations,
        run.seconds
    );
    let stages = run.gradient.seconds.iter();
    let stages: Vec<String> = stages.map(|(s, t)| format!("{s} {t:.0}")).collect();
    println!();
    println!("Seconds: {}.", stages.join(", "));
    println!("Peak resident memory: {} MiB.", resident(peak()));
    Ok(())
}

fn run(args: &[String]) -> Result<()> {
    let part = args.first().map(String::as_str);
    let found = PARTS.iter().find(|p| Some(p.0) == part);
    let Some((_, default, part)) = found else {
        let names: Vec<&str> = PARTS.iter().map(|p| p.0).collect();
        return Err(Error::config(format!(
            "usage: dlpno_ccsd_gradient_study {} [<molecule>...]",
            names.join(" | ")
        )));
    };
    println!(
        "{} cores, {} rayon threads; release, one run each",
        std::thread::available_parallelism().map_or(0, std::num::NonZero::get),
        rayon::current_num_threads(),
    );
    let named: Vec<&str> = args[1..].iter().map(String::as_str).collect();
    let names = if named.is_empty() {
        default
    } else {
        &named[..]
    };
    for name in names {
        println!();
        part(name)?;
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("dlpno_ccsd_gradient_study: {e}");
            ExitCode::FAILURE
        }
    }
}
