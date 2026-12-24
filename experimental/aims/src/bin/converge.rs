//! Does the spawning basis converge to the grid as the start is made of more
//! TBFs (#6238)? One wavepacket expanded over a coherent swarm of growing size
//! (`initial::swarm`), propagated as one amplitude vector and spawning on, on
//! the wide and the narrow cut and on the cone at impact offsets 0, one and
//! three widths, in modes `Vector`, `Overlap` and `Crude`.
//! `cargo run --release --locked --bin converge`.
//!
//! `--model wide|narrow|cone0|cone1|cone3`, `--mode vector|overlap|crude`,
//! `--size n,…` and `--placement lattice|wigner` each keep those rows alone;
//! `--dt h` steps every run and the grid by `h`; `--threads n` sets the pool
//! (0, the cores); `--check` runs the rows on a 1-thread and a 4-thread pool,
//! compares them bit for bit and prints no table; `--flip` follows a TBF whose
//! state exchanges whole within a step (`trajectory::Flip`), where a run is
//! refused without it. The table is on standard
//! output, markdown; each row's wall time on standard error.
//!
//! **The refusal of a child.** Mode `Crude` refuses one by its projection onto
//! the span of the whole basis (`Spawning::span`, #6232). Its rows are run a
//! second time, `Crude (state)`, with the other modes' test, the overlap with
//! the TBFs of the child's own state.
//!
//! **The start.** A swarm's TBFs hold the packet's upper state in two ways: in
//! modes `Vector` and `Overlap` the adiabatic state at each r, in mode `Crude`
//! the one at each TBF's own centre, frozen. So the grid is run three times:
//! from the packet on the adiabatic state (`adiabatic`), from it on the state
//! of its centre (`frozen`), and, a row's `exact`, from the wavefunction that
//! row itself starts from. The last is what the row would give with a whole
//! basis; the difference to the first two is the start's.
//!
//! **The node.** Behind the cone's intersection the packet's two halves meet
//! with opposite signs, and at offset 0 the grid's density on the *upper* state
//! vanishes on the line y = 0 by symmetry. The binary prints each state's
//! density over x > 0 on that line over its largest at any y. The node
//! `appears` in a row where the upper one is below [`NODE`].

use std::process::ExitCode;
use std::time::Instant;

use fb_aims::basis::{Basis, Coupling, Elements, Propagator};
use fb_aims::electronic::{Eigenvectors, Signs, Surrogate};
use fb_aims::gaussian::Gaussian;
use fb_aims::grid::{Axis, Packet, Wavepacket};
use fb_aims::initial::{self, Placement};
use fb_aims::model::{Cone, Cut, Diabatic, Lvc, diagonalize};
use fb_aims::run::{self, Counted, Evaluations, Settings, pool, run_overlapping};
use fb_aims::spawn::{Direction, Refusal, Spawning};
use fb_aims::trajectory::Flip;
use num_complex::Complex64;
use rayon::prelude::*;

/// Seeds the placements' draws and, by a stream a row, the backend's signs.
const SEED: u64 = 6238;
/// The initial TBFs. In one coordinate the lattice closes a shell at 1, 5, 9
/// and 13, in two at 1, 9 and 33: the others are not symmetric about the packet.
/// The Wigner sets stop at [`DRAWN`], for time: 33 take minutes a row.
const SIZES: [usize; 6] = [1, 3, 5, 9, 15, 33];
const DRAWN: usize = 15;
/// The lattice's step: neighbours overlap by `exp(−1/2) = 0.61`, about what
/// spawning allows a child (`spawn::OVERLAP_CAP`).
const SPACING: f64 = 1.0;
/// The Wigner sets drawn at each size on the cuts, and on the cone, whose rows
/// take minutes each.
const DRAWS: u64 = 10;
const CONE_DRAWS: u64 = 2;
/// The eigenvalue of `S` under which a direction is dropped, the swarm's and the run's.
const CUT: f64 = 1e-6;
/// The most TBFs a run may hold (#6238; the draft's largest run held 23).
const CAP: usize = 60;
/// A density on y = 0 under this fraction of its largest is a node.
const NODE: f64 = 0.1;
/// The bar on mode `Crude`'s norm, apart from what was projected out (#6238).
const NORM: f64 = 1e-10;
const LOWER: usize = 0;
const UPPER: usize = 1;

/// A model with its packet, its grid and its readout: those of `cut` and `cone`.
struct Study<M> {
    name: &'static str,
    model: M,
    packet: Packet,
    axes: Vec<Axis>,
    time: f64,
    draws: u64,
    flip: Flip,
}

/// The packet both binaries start: upper state, x = −4, P = 20, α = ½.
fn packet(offset: Option<f64>) -> Packet {
    let d = 1 + usize::from(offset.is_some());
    Packet {
        state: UPPER,
        centre: [-4.0].into_iter().chain(offset).collect(),
        momentum: [20.0, 0.0][..d].to_vec(),
        alpha: vec![0.5; d],
    }
}

/// The spacing is `grid`'s tests', 0.05; the axis is twice as long, since
/// a Wigner set's own start can hold a faster part than the packet.
fn cut(name: &'static str, model: Cut) -> Study<Cut> {
    let axis = Axis {
        min: -32.0,
        max: 32.0,
        n: 1280,
    };
    Study {
        name,
        model,
        packet: packet(None),
        axes: vec![axis],
        time: 900.0,
        draws: DRAWS,
        flip: Flip::Refuse,
    }
}

/// `offset` in widths, `1/(2√α)` bohr; the spacings are `cone`'s, the axes longer.
fn cone(name: &'static str, offset: f64) -> Study<Cone> {
    let axis = |half: f64, n| Axis {
        min: -half,
        max: half,
        n,
    };
    Study {
        name,
        model: Cone::STANDARD,
        packet: packet(Some(offset * std::f64::consts::FRAC_1_SQRT_2)),
        axes: vec![axis(15.0, 400), axis(12.0, 192)],
        time: 600.0,
        draws: CONE_DRAWS,
        flip: Flip::Refuse,
    }
}

/// One row's place in the table.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Case {
    mode: Coupling,
    placement: Placement,
    size: usize,
    /// Mode `Crude`'s refusal of a child, [`Spawning::span`].
    span: bool,
}

/// The modes with their refusals; `Crude (state)` is mode `Crude` with its
/// children refused as the other modes' are.
const MODES: [(Coupling, bool); 4] = [
    (Coupling::Vector, true),
    (Coupling::Overlap, true),
    (Coupling::Crude, true),
    (Coupling::Crude, false),
];

fn named(mode: Coupling, span: bool) -> String {
    format!("{mode:?}{}", if span { "" } else { " (state)" })
}

impl Case {
    fn placement(&self) -> String {
        match self.placement {
            Placement::Lattice { .. } => "lattice".into(),
            Placement::Wigner { index, .. } => format!("Wigner {index}"),
        }
    }
}

/// Every case, the lattice's first, and within a placement by mode and size.
fn cases() -> Vec<Case> {
    let lattice = Placement::Lattice { spacing: SPACING };
    let draws = (0..DRAWS).map(|index| Placement::Wigner {
        seed: SEED,
        index,
        scale: 1.0,
    });
    let mut out = vec![];
    for placement in [lattice].into_iter().chain(draws) {
        for (mode, span) in MODES {
            let lattice = matches!(placement, Placement::Lattice { .. });
            let sizes = SIZES.into_iter().filter(|n| lattice || *n <= DRAWN);
            out.extend(sizes.map(|size| Case {
                mode,
                placement,
                size,
                span,
            }));
        }
    }
    out
}

/// What a state of the nuclei shows on the grid at the readout.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Seen {
    /// The lower adiabatic state's share of the norm.
    lower: f64,
    /// In two coordinates, each state's density over x > 0 at y = 0 over its
    /// largest at any y.
    on_line: Option<[f64; 2]>,
}

/// [`Seen`] of a density per adiabatic state at each of the grid's points.
fn seen(axes: &[Axis], density: [&[f64]; 2]) -> Seen {
    let total = density.map(|d| d.iter().sum::<f64>());
    let on_line = (axes.len() == 2).then(|| {
        let ny = axes[1].n;
        density.map(|d| {
            let mut m = vec![0.0; ny];
            for (i, line) in d.chunks(ny).enumerate() {
                if axes[0].point(i) > 0.0 {
                    m.iter_mut().zip(line).for_each(|(m, x)| *m += x);
                }
            }
            // The axis is symmetric with an even count: point ny/2 is 0.
            m[ny / 2] / m.iter().copied().fold(0.0, f64::max)
        })
    });
    Seen {
        lower: total[LOWER] / (total[LOWER] + total[UPPER]),
        on_line,
    }
}

/// A wavepacket's start and its run to the readout.
struct Reference {
    start: Vec<Vec<Complex64>>,
    end: Vec<Vec<Complex64>>,
    seen: Seen,
}

fn finished(mut w: Wavepacket, time: f64) -> Result<Reference, String> {
    let start = w.components().to_vec();
    w.run_to(time).map_err(|e| e.to_string())?;
    Ok(Reference {
        start,
        end: w.components().to_vec(),
        seen: seen(
            w.axes(),
            [LOWER, UPPER]
                .map(|state| w.adiabatic_density(state))
                .each_ref()
                .map(|d| &d[..]),
        ),
    })
}

/// `|⟨a|b⟩|² / ⟨a|a⟩⟨b|b⟩` of two sets of components on one grid.
fn fidelity(a: &[Vec<Complex64>], b: &[Vec<Complex64>]) -> f64 {
    let dot = |a: &[Vec<Complex64>], b: &[Vec<Complex64>]| -> Complex64 {
        let pairs = a.iter().flatten().zip(b.iter().flatten());
        pairs.map(|(x, y)| x.conj() * y).sum()
    };
    dot(a, b).norm_sqr() / (dot(a, a).re * dot(b, b).re)
}

/// One row: what the run gave, and what the grid gives from the same start.
#[derive(Clone, Debug, PartialEq)]
struct Row {
    captured: f64,
    /// The start's fidelity with the packet on the adiabatic and on the frozen state.
    start: [f64; 2],
    exact: Seen,
    outcome: Result<Run, String>,
}

/// What a run that reached the readout left.
#[derive(Clone, Debug, PartialEq)]
struct Run {
    tbfs: usize,
    /// Whether a spawn was refused by [`CAP`].
    capped: bool,
    count: Evaluations,
    /// The lower state's share as the engine gives it, in mode `Crude` a
    /// Mulliken share of the frozen states.
    share: f64,
    /// The same of the adiabatic states, read off the run's wavefunction.
    seen: Seen,
    /// Mode `Crude`: the wavefunction's fidelity with `exact`'s.
    fidelity: Option<f64>,
    projected: f64,
    /// The largest `|c†Sc − c†Sc(0)|` past what had been projected out in all,
    /// and the readout's against exactly that; the worse of the two.
    norm: f64,
    /// The smallest eigenvalue of `S` in the run.
    smallest: f64,
}

/// The diabatic components at `r` of a basis whose TBFs carry their own
/// centre's state, frozen (mode `Crude`).
fn frozen(basis: &Basis<Eigenvectors>, r: &[f64]) -> [Complex64; 2] {
    let mut out = [Complex64::new(0.0, 0.0); 2];
    for (t, c) in basis.tbfs().iter().zip(basis.amplitudes()) {
        let value = c * t.gaussian().value(r) * t.signs()[t.state()];
        for (out, v) in out.iter_mut().zip(&t.carried().0) {
            *out += value * v[t.state()];
        }
    }
    out
}

/// `Σ_{i on state} c_i χ_i(r)`: the state's nuclear function in the modes
/// whose states follow r, the TBFs in one sign convention as their `S` has them.
fn nuclear(basis: &Basis<Eigenvectors>, state: usize, r: &[f64]) -> Complex64 {
    let on = basis.tbfs().iter().zip(basis.amplitudes());
    on.filter(|(t, _)| t.state() == state)
        .map(|(t, c)| c * t.gaussian().value(r))
        .sum()
}

/// A case's start on the grid: its fidelities with the two references, and
/// the one it is or else its own run.
struct Exact {
    start: [f64; 2],
    known: Option<usize>,
    run: Option<Reference>,
}

struct References {
    adiabatic: Reference,
    frozen: Reference,
}

impl<M: Diabatic + Clone + Into<Lvc> + Send + Sync> Study<M> {
    fn wavepacket(&self, dt: f64) -> Wavepacket {
        Wavepacket::new(&self.model, &self.axes, &self.packet, dt).expect("the grid's packet")
    }

    /// The upper adiabatic state at `r`, its sign that at the packet's centre.
    fn upper(&self, r: &[f64]) -> [f64; 2] {
        let at = |r: &[f64]| {
            let v = diagonalize(&self.model.w(r)).1;
            [v[0][UPPER], v[1][UPPER]]
        };
        let (v, centre) = (at(r), at(&self.packet.centre));
        let sign = (v[0] * centre[0] + v[1] * centre[1]).signum();
        v.map(|x| sign * x)
    }

    fn references(&self, dt: f64) -> References {
        let frozen = Wavepacket::frozen(&self.model, &self.axes, &self.packet, dt);
        let frozen = frozen.expect("the packet is on the grid");
        References {
            adiabatic: finished(self.wavepacket(dt), self.time).expect("the grid's run"),
            frozen: finished(frozen, self.time).expect("the grid's run"),
        }
    }

    fn settings(&self, case: &Case, dt: f64) -> Settings {
        Settings {
            mode: case.mode,
            spawning: Spawning {
                cap: CAP,
                span: case.span,
                ..Spawning::new(Direction::Coupling)
            },
            dt,
            time: self.time,
            elements: Elements::Centroid,
            substeps: 1,
            refine: None,
            selection: None,
            propagator: Propagator::Orthonormal { cut: CUT },
            prune: None,
            flip: self.flip,
            field: None,
        }
    }

    /// A case's swarm as a prepared basis, and its captured fraction.
    fn swarm(
        &self,
        case: &Case,
        dt: f64,
        backend: &mut Counted<Surrogate<M>>,
    ) -> (Basis<Eigenvectors>, f64) {
        let p = &self.packet;
        let whole = Gaussian::new(p.centre.clone(), p.momentum.clone(), 0.0, p.alpha.clone());
        let settings = self.settings(case, dt);
        let members = case.placement.members(&whole, case.size);
        let swarm = initial::swarm(&whole, members, CUT, 0.0).expect("no floor to miss");
        let masses = vec![self.model.mass(); p.centre.len()];
        let mut basis = run::swarm(backend, &swarm, UPPER, &masses, 2, &settings)
            .expect("the members of a swarm 4 bohr from the intersection");
        basis.prepare(backend).expect("the first point");
        (basis, swarm.captured)
    }

    /// The grid's run from the case's own start.
    fn exact(&self, case: &Case, dt: f64, refs: &References) -> Exact {
        let mut backend = Counted::new(Surrogate::new(self.model.clone(), Signs::Off));
        let (basis, _) = self.swarm(case, dt, &mut backend);
        let begun = |r: &[f64]| -> Vec<Complex64> {
            if case.mode == Coupling::Crude {
                return frozen(&basis, r).to_vec();
            }
            let g = nuclear(&basis, UPPER, r);
            self.upper(r).map(|x| x * g).to_vec()
        };
        let own = self
            .wavepacket(dt)
            .starting_from(begun)
            .expect("the swarm is on the grid");
        let start = [&refs.adiabatic, &refs.frozen].map(|x| fidelity(own.components(), &x.start));
        // A start that is a reference's to rounding needs no run of its own.
        let known = start.iter().position(|f| (1.0 - f).abs() < 1e-12);
        let run = known
            .is_none()
            .then(|| finished(own, self.time).expect("the grid's run"));
        Exact { start, known, run }
    }

    fn row(&self, case: &Case, stream: usize, dt: f64, start: [f64; 2], exact: &Reference) -> Row {
        let signs = Signs::Seeded(SEED + stream as u64);
        let mut backend = Counted::new(Surrogate::new(self.model.clone(), signs));
        let (basis, captured) = self.swarm(case, dt, &mut backend);
        let settings = self.settings(case, dt);
        let crude = case.mode == Coupling::Crude;
        let before = basis.norm();
        let ran = run_overlapping(&mut backend, basis, 2, &settings);
        let outcome = ran.map_err(|e| e.to_string()).map(|o| {
            let grid = self.wavepacket(dt);
            let points = 0..self.axes.iter().map(|a| a.n).product();
            let states: Vec<([Complex64; 2], [f64; 2])> = points
                .map(|index| {
                    let r = grid.point(index);
                    if !crude {
                        let on = [LOWER, UPPER].map(|state| nuclear(&o.basis, state, &r));
                        return (on, on.map(|z| z.norm_sqr()));
                    }
                    let psi = frozen(&o.basis, &r);
                    let v = diagonalize(&self.model.w(&r)).1;
                    let on = [LOWER, UPPER]
                        .map(|state| (psi[0] * v[0][state] + psi[1] * v[1][state]).norm_sqr());
                    (psi, on)
                })
                .collect();
            let column = |state: usize| states.iter().map(|s| s.1[state]).collect::<Vec<_>>();
            let component = |k: usize| states.iter().map(|s| s.0[k]).collect::<Vec<_>>();
            let projected = o.projected.iter().fold(0.0, |sum, (_, p)| sum + p.norm);
            let balance = (o.basis.norm() - before + projected).abs();
            Run {
                tbfs: o.basis.tbfs().len(),
                capped: (o.refusals.iter()).any(|(_, r)| matches!(r, Refusal::Capped(_))),
                count: backend.count,
                share: o.populations(2)[LOWER],
                seen: seen(&self.axes, [&column(LOWER), &column(UPPER)]),
                fidelity: crude.then(|| fidelity(&[component(0), component(1)], &exact.end)),
                projected,
                norm: balance.max(o.norm_drift - projected),
                smallest: o.basis.record().smallest_eigenvalue,
            }
        });
        Row {
            captured,
            start,
            exact: exact.seen,
            outcome,
        }
    }

    /// The rows of `cases` in their order, on the caller's pool; each row's
    /// sign stream is its place in [`cases`].
    fn rows(&self, cases: &[(usize, Case)], dt: f64, refs: &References) -> Vec<Row> {
        // The cases of one start share its grid run: all but the mode, and of
        // that only whether the states are frozen.
        let begins = |c: &Case| (c.placement, c.size, c.mode == Coupling::Crude);
        let mut starts: Vec<&Case> = vec![];
        for (_, c) in cases {
            if !starts.iter().any(|s| begins(s) == begins(c)) {
                starts.push(c);
            }
        }
        // One after the other: a grid run is parallel itself.
        let exacts: Vec<Exact> = starts.iter().map(|c| self.exact(c, dt, refs)).collect();
        eprintln!("{}: {} starts on the grid", self.name, starts.len());
        cases
            .par_iter()
            .map(|(stream, case)| {
                let begun = Instant::now();
                let of = (starts.iter())
                    .position(|s| begins(s) == begins(case))
                    .expect("every case's start");
                let Exact { start, known, run } = &exacts[of];
                let known = known.map(|k| [&refs.adiabatic, &refs.frozen][k]);
                let exact = known.or(run.as_ref()).expect("one of the two");
                let row = self.row(case, *stream, dt, *start, exact);
                let s = begun.elapsed().as_secs_f64();
                eprintln!("{} {case:?}: {s:.1} s", self.name);
                row
            })
            .collect()
    }

    /// The model's table, or under `--check` its comparison; whether its gate held,
    /// which a refused row, with no norm to read, does not break.
    fn report(mut self, options: &Options, cases: &[(usize, Case)]) -> bool {
        self.flip = options.flip;
        if options.model.as_deref().is_some_and(|m| m != self.name) {
            return true;
        }
        let cases: Vec<(usize, Case)> = (cases.iter())
            .filter(|(_, c)| match c.placement {
                Placement::Lattice { .. } => true,
                Placement::Wigner { index, .. } => index < self.draws,
            })
            .copied()
            .collect();
        let cases = &cases[..];
        let rows = |threads| {
            pool(threads).install(|| {
                let refs = self.references(options.dt);
                let rows = self.rows(cases, options.dt, &refs);
                (refs.adiabatic.seen, refs.frozen.seen, rows)
            })
        };
        if options.check {
            let same = rows(1) == rows(4);
            println!(
                "{}: {} rows on 1 and on 4 threads: {}",
                self.name,
                cases.len(),
                if same { "identical" } else { "DIFFERENT" }
            );
            return same;
        }
        let (adiabatic, frozen, rows) = rows(options.threads);
        let line = |s: &Seen| match s.on_line {
            Some([l, u]) => format!(", on y = 0 behind: lower {l:.3}, upper {u:.3}"),
            None => String::new(),
        };
        println!(
            "\n### {}: lower population on the grid at t = {}\n\nadiabatic start {:.4}{}; frozen \
             start {:.4}{}\n",
            self.name,
            self.time,
            adiabatic.lower,
            line(&adiabatic),
            frozen.lower,
            line(&frozen)
        );
        let two = self.axes.len() == 2;
        println!(
            "| placement | mode | initial TBFs | captured | start: adiabatic, frozen | exact | lower | \
             less exact | read at r | fidelity | TBFs | evaluations | with d | overlaps | \
             projected | norm | least eigenvalue |{}",
            if two {
                " upper on y = 0 | exact | node |"
            } else {
                ""
            }
        );
        println!("{}|", "|---".repeat(if two { 20 } else { 17 }));
        let mut held = true;
        for ((_, case), row) in cases.iter().zip(&rows) {
            let head = format!(
                "| {} | {} | {} | {:.4} | {:.4}, {:.4} | {:.4} |",
                case.placement(),
                named(case.mode, case.span),
                case.size,
                row.captured,
                row.start[0],
                row.start[1],
                row.exact.lower
            );
            let r = match &row.outcome {
                Ok(r) => r,
                Err(why) => {
                    println!(
                        "{head} refused: {why}{}",
                        " |".repeat(if two { 14 } else { 11 })
                    );
                    continue;
                }
            };
            held &= case.mode != Coupling::Crude || r.norm <= NORM;
            let mut out = format!(
                "{head} {:.4} | {:+.4} | {:.4} | {} | {}{} | {} | {} | {} | {:.1e} | {:.1e} | {:.1e} |",
                r.share,
                r.share - row.exact.lower,
                r.seen.lower,
                r.fidelity.map_or("-".into(), |f| format!("{f:.4}")),
                r.tbfs,
                if r.capped { " (cap)" } else { "" },
                r.count.total,
                r.count.coupling,
                r.count.overlaps,
                r.projected,
                r.norm,
                r.smallest
            );
            if let (Some([_, u]), Some([_, exact])) = (r.seen.on_line, row.exact.on_line) {
                let appears = if u < NODE { "appears" } else { "does not" };
                out += &format!(" {u:.3} | {exact:.3} | {appears} |");
            }
            println!("{out}");
        }
        self.draws(cases, &rows);
        held
    }

    /// The Wigner rows of each mode and size over their sets: means, the
    /// error's root mean square, and how many were refused, reached the cap
    /// and show the node.
    fn draws(&self, cases: &[(usize, Case)], rows: &[Row]) {
        if !(cases.iter()).any(|(_, c)| matches!(c.placement, Placement::Wigner { .. })) {
            return;
        }
        println!(
            "\n{}, over the Wigner sets of a mode and a size:\n",
            self.name
        );
        println!(
            "| mode | initial TBFs | captured, mean and least | lower | exact | less exact, mean | \
             rms | largest | fidelity, mean and least | TBFs | evaluations | overlaps | \
             projected, largest | least eigenvalue | refused | \
             at the cap | node |"
        );
        println!("{}|", "|---".repeat(17));
        for ((mode, span), size) in MODES.iter().flat_map(|m| SIZES.map(|n| (*m, n))) {
            let name = named(mode, span);
            let of: Vec<&Row> = (cases.iter().zip(rows))
                .filter(|((_, c), _)| {
                    (c.mode, c.span) == (mode, span)
                        && c.size == size
                        && matches!(c.placement, Placement::Wigner { .. })
                })
                .map(|(_, r)| r)
                .collect();
            let ran: Vec<(&Row, &Run)> = (of.iter())
                .filter_map(|r| r.outcome.as_ref().ok().map(|run| (*r, run)))
                .collect();
            if ran.is_empty() {
                if !of.is_empty() {
                    println!(
                        "| {name} | {size} | all {} refused |{}",
                        of.len(),
                        " |".repeat(14)
                    );
                }
                continue;
            }
            let mean = |f: &dyn Fn(&Row, &Run) -> f64| {
                ran.iter().map(|(r, run)| f(r, run)).sum::<f64>() / ran.len() as f64
            };
            let off = |r: &Row, run: &Run| run.share - r.exact.lower;
            let least = |v: &mut dyn Iterator<Item = f64>| v.fold(f64::INFINITY, f64::min);
            let whole = ran.iter().filter_map(|(_, run)| run.fidelity);
            let fidelity = match whole.clone().count() {
                0 => "-".into(),
                n => format!(
                    "{:.4}, {:.4}",
                    whole.clone().sum::<f64>() / n as f64,
                    least(&mut whole.clone())
                ),
            };
            let many = |f: &dyn Fn(&Run) -> bool| ran.iter().filter(|(_, run)| f(run)).count();
            println!(
                "| {name} | {size} | {:.4}, {:.4} | {:.4} | {:.4} | {:+.4} | {:.4} | {:.4} | \
                 {fidelity} | {:.1} | {:.0} | {:.0} | {:.1e} | {:.1e} | {} | {} | {} |",
                of.iter().map(|r| r.captured).sum::<f64>() / of.len() as f64,
                least(&mut of.iter().map(|r| r.captured)),
                mean(&|_, run| run.share),
                mean(&|r, _| r.exact.lower),
                mean(&off),
                mean(&|r, run| off(r, run).powi(2)).sqrt(),
                (ran.iter()).fold(0.0, |m, (r, run)| f64::max(m, off(r, run).abs())),
                mean(&|_, run| run.tbfs as f64),
                mean(&|_, run| run.count.total as f64),
                mean(&|_, run| run.count.overlaps as f64),
                (ran.iter()).fold(0.0, |m, (_, run)| f64::max(m, run.projected)),
                least(&mut ran.iter().map(|(_, run)| run.smallest)),
                of.len() - ran.len(),
                many(&|run| run.capped),
                match self.axes.len() {
                    2 => many(&|run| run.seen.on_line.is_some_and(|[_, u]| u < NODE)).to_string(),
                    _ => "-".into(),
                }
            );
        }
    }
}

#[derive(Default)]
struct Options {
    model: Option<String>,
    mode: Option<String>,
    placement: Option<String>,
    sizes: Option<Vec<usize>>,
    dt: f64,
    threads: usize,
    check: bool,
    flip: Flip,
}

impl Options {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut o = Options {
            dt: 1.0,
            ..Default::default()
        };
        fn number<T: std::str::FromStr>(name: &str, v: &str) -> Result<T, String> {
            v.parse().map_err(|_| format!("{name} {v}: no such number"))
        }
        while let Some(name) = args.next() {
            if name == "--check" {
                o.check = true;
                continue;
            }
            if name == "--flip" {
                o.flip = Flip::Follow;
                continue;
            }
            let value = args.next().ok_or(format!("{name} needs a value"))?;
            let one_of = |all: &[&str]| {
                let known = all.contains(&value.as_str());
                known
                    .then(|| Some(value.clone()))
                    .ok_or(format!("{name} takes one of {all:?}, not {value}"))
            };
            match name.as_str() {
                "--model" => o.model = one_of(&["wide", "narrow", "cone0", "cone1", "cone3"])?,
                "--mode" => o.mode = one_of(&["vector", "overlap", "crude"])?,
                "--placement" => o.placement = one_of(&["lattice", "wigner"])?,
                "--size" => {
                    let sizes: Result<_, _> = value.split(',').map(|n| number(&name, n)).collect();
                    o.sizes = Some(sizes?);
                }
                "--dt" => o.dt = number(&name, &value)?,
                "--threads" => o.threads = number(&name, &value)?,
                _ => return Err(format!("no option {name}")),
            }
        }
        Ok(o)
    }

    /// The cases kept, each with its place among all of them.
    fn cases(&self) -> Vec<(usize, Case)> {
        let keeps = |wanted: &Option<String>, name: String| {
            (wanted.as_ref()).is_none_or(|w| name.to_lowercase().starts_with(w))
        };
        cases()
            .into_iter()
            .enumerate()
            .filter(|(_, c)| {
                keeps(&self.mode, named(c.mode, c.span))
                    && keeps(&self.placement, c.placement())
                    && (self.sizes.as_ref()).is_none_or(|n| n.contains(&c.size))
            })
            .collect()
    }
}

fn main() -> ExitCode {
    let options = match Options::parse(std::env::args().skip(1)) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let cases = options.cases();
    println!(
        "seed {SEED}, lattice spacing {SPACING}, {DRAWS} Wigner sets at scale 1 ({CONE_DRAWS} on the cone), dt = {}, cut \
         {CUT:e}, at most {CAP} TBFs, direction d, repeated spawning{}",
        options.dt,
        match options.flip {
            Flip::Refuse => "",
            Flip::Follow => ", whole flips followed",
        }
    );
    let held = [
        cut("wide", Cut::WIDE).report(&options, &cases),
        cut("narrow", Cut::NARROW).report(&options, &cases),
        cone("cone0", 0.0).report(&options, &cases),
        cone("cone1", 1.0).report(&options, &cases),
        cone("cone3", 3.0).report(&options, &cases),
    ];
    if options.check {
        assert!(held.iter().all(|x| *x), "rows depend on the thread count");
    } else {
        let all = held.iter().all(|x| *x);
        println!(
            "\nmode Crude's norm within {NORM:e} of what was projected out, every row that ran: {}",
            if all { "PASS" } else { "FAIL" }
        );
        if !all {
            return ExitCode::FAILURE;
        }
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reduced to run in debug: the wide cut at sizes 1 and 5, dt = 4, a
    /// lattice and a Wigner row a mode. The rows are the same bits on one
    /// thread and on four, mode `Crude` keeps its norm to the binary's bar,
    /// and at one lattice TBF its start is the frozen packet, as the other
    /// modes' is the adiabatic one, to rounding.
    #[test]
    fn rows_do_not_depend_on_the_threads_and_start_from_the_references() {
        let study = cut("wide", Cut::WIDE);
        let few: Vec<(usize, Case)> = (cases().into_iter().enumerate())
            .filter(|(_, c)| {
                let first = match c.placement {
                    Placement::Lattice { .. } => true,
                    Placement::Wigner { index, .. } => index == 0,
                };
                first && [1, 5].contains(&c.size)
            })
            .collect();
        assert_eq!(few.len(), 16);
        let run = |threads| {
            pool(threads).install(|| {
                let refs = study.references(4.0);
                study.rows(&few, 4.0, &refs)
            })
        };
        let rows = run(1);
        assert_eq!(rows, run(4));
        for ((_, case), row) in few.iter().zip(&rows) {
            let crude = case.mode == Coupling::Crude;
            if crude {
                let norm = row.outcome.as_ref().expect("the run").norm;
                assert!(norm <= NORM, "{case:?}: {norm:e}");
            }
            if case.placement() == "lattice" && case.size == 1 {
                let own = row.start[usize::from(crude)];
                assert!((1.0 - own).abs() < 1e-12, "{case:?}: {:?}", row.start);
            }
        }
    }
}
