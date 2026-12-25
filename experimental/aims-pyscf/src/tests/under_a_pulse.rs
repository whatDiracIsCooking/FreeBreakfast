//! `[field]` (#6845): the file's keys, the signs of the dipoles the engine is
//! given, and ethylene excited from S0 by a pulse.

use std::collections::HashMap;

use fb_aims::basis::Coupling;
use fb_aims::electronic::{self as aims, Electronic, Overlaps, Persist, Signs};
use fb_aims::field::{Envelope, Pulse};
use fb_aims::gaussian::Gaussian;
use fb_aims::grid::{Axis, Packet, Wavepacket};
use fb_aims::lvc::LvcSurrogate;
use fb_aims::model::Lvc;
use fb_aims::run::{self, Outcome};

use super::the_aims_binary::{example, examples, refusal, vector_example};
use super::{backend, settings};
use crate::config::{Config, FIELD_THRESHOLD, Siblings};
use crate::electronic::SaCasscf;
use crate::{Converged, Frame, Settings};

fn pulse_example() -> String {
    std::fs::read_to_string(examples().join("ethylene_pulse.toml")).unwrap()
}

/// With no `[field]` the example's settings have no pulse and no threshold for
/// one, as they had before the key; with one, the pulse is the file's, its
/// phase 0 by default and its children's threshold [`FIELD_THRESHOLD`]. An
/// unknown key, a missing one, a value no pulse has and a threshold with no
/// field are refused by name. Every mode takes one, `"crude"` too.
#[test]
fn a_config_s_field() {
    for text in [example(), vector_example()] {
        let s = Config::parse(&text, &examples()).unwrap().settings();
        assert_eq!((s.field, s.spawning.potential_threshold), (None, None));
    }

    let text = vector_example();
    let keys = "polarisation = [0.0, 0.6, -0.8]\namplitude = 2e-3\nomega = 0.36\n\
                duration = 160.0\ncentre = 90.0\n";
    let with = |dynamics: &str, field: &str| {
        let text = text.replace("dt = 10.0", &format!("dt = 10.0\n{dynamics}"));
        format!("{text}\n[field]\n{field}")
    };
    let read = |dynamics: &str, field: &str| {
        let c = Config::parse(&with(dynamics, field), &examples()).unwrap();
        c.settings()
    };
    let s = read("", keys);
    let mut pulse = Pulse {
        amplitude: 2e-3,
        envelope: Envelope::SinSquared { duration: 160.0 },
        omega: 0.36,
        centre: 90.0,
        phase: 0.0,
    };
    assert_eq!(s.field, Some((pulse, [0.0, 0.6, -0.8])));
    assert_eq!(s.spawning.potential_threshold, Some(FIELD_THRESHOLD));
    let s = read("potential_threshold = 0.02", &format!("{keys}phase = 1.5"));
    pulse.phase = 1.5;
    assert_eq!(s.field, Some((pulse, [0.0, 0.6, -0.8])));
    assert_eq!(s.spawning.potential_threshold, Some(0.02));

    let m = refusal(&with("", &format!("{keys}chirp = 0.1")));
    assert!(m.contains("unknown field `chirp`"), "{m}");
    for (from, to, named) in [
        ("omega = 0.36\n", "", "missing field `omega`"),
        ("omega = 0.36", "omega = nan", "field.omega = NaN"),
        ("= 2e-3", "= inf", "field.amplitude = inf"),
        ("= 90.0", "= nan", "field.centre = NaN"),
        ("= 160.0", "= 0.0", "field.duration = 0"),
        (
            "[0.0, 0.6, -0.8]",
            "[0.0, 0.0, 0.0]",
            "field.polarisation = ",
        ),
        (
            "[0.0, 0.6, -0.8]",
            "[0.0, nan, 1.0]",
            "field.polarisation = ",
        ),
        ("[0.0, 0.6, -0.8]", "[0.6, -0.8]", "polarisation"),
    ] {
        assert!(keys.contains(from));
        let m = refusal(&with("", &keys.replace(from, to)));
        assert!(m.contains(named), "{m}");
    }
    let m = refusal(&with("", &format!("{keys}phase = inf")));
    assert!(m.contains("field.phase = inf"), "{m}");
    let c = Config::parse(&format!("{}\n[field]\n{keys}", example()), &examples()).unwrap();
    let s = c.settings();
    pulse.phase = 0.0;
    assert_eq!((s.mode, c.frame()), (Coupling::Crude, Frame::Follow));
    assert_eq!(s.field, Some((pulse, [0.0, 0.6, -0.8])));
    assert_eq!(s.spawning.potential_threshold, Some(FIELD_THRESHOLD));
    let m = refusal(&with("potential_threshold = 0.0", keys));
    assert!(m.contains("dynamics.potential_threshold = 0"), "{m}");
    let m = refusal(&text.replace("dt = 10.0", "dt = 10.0\npotential_threshold = 0.02"));
    assert!(m.contains("refused without [field]"), "{m}");
}

/// The backend, each call answered once: the same call again returns the same
/// bits, whatever signs PySCF would have drawn. Every stack of dipoles it is
/// given has to be that of the point returned with it, in the signs of that
/// point's own CI vectors.
struct Kept {
    inner: SaCasscf,
    made: HashMap<Vec<u8>, (aims::Point, Converged)>,
    /// `between`'s, by the two points' bytes.
    overlaps: HashMap<[Vec<u8>; 2], Vec<Vec<f64>>>,
    /// States PySCF returned negated beside the carried point's.
    turned: usize,
}

impl Kept {
    fn new(inner: SaCasscf) -> Self {
        Kept {
            inner,
            made: HashMap::new(),
            overlaps: HashMap::new(),
            turned: 0,
        }
    }

    fn dipoles(&self, of: &Converged) -> Vec<Vec<Vec<f64>>> {
        let stack = self.inner.pyscf().dipoles(self.inner.problem(), of);
        stack.unwrap().iter().map(crate::electronic::rows).collect()
    }
}

impl Electronic for Kept {
    type Carried = Converged;

    fn evaluate(
        &mut self,
        geometry: &[f64],
        want: &aims::Want,
        carried: Option<&Converged>,
    ) -> Result<(aims::Point, Converged), aims::Error> {
        let mut key: Vec<u8> = geometry.iter().flat_map(|x| x.to_le_bytes()).collect();
        key.extend(format!("{want:?}").bytes());
        key.extend(carried.map_or(vec![], |c| self.inner.carried_out(c)));
        if let Some(made) = self.made.get(&key) {
            return Ok(made.clone());
        }
        let made = self.inner.evaluate(geometry, want, carried)?;
        assert_eq!(
            made.0.dipoles,
            want.dipoles.then(|| self.dipoles(&made.1)),
            "the dipoles asked for are the point's own"
        );
        if let Some(o) = &made.0.overlap {
            self.turned += (0..o.len()).filter(|&k| o[k][k] < 0.0).count();
        }
        self.made.insert(key, made.clone());
        Ok(made)
    }
}

impl Overlaps for Kept {
    fn between(&mut self, a: &Converged, b: &Converged) -> Result<Vec<Vec<f64>>, aims::Error> {
        let key = [a, b].map(|c| self.inner.carried_out(c));
        if let Some(made) = self.overlaps.get(&key) {
            return Ok(made.clone());
        }
        let made = self.inner.between(a, b)?;
        self.overlaps.insert(key, made.clone());
        Ok(made)
    }
}

/// [`Kept`] in signs of its own, whatever PySCF drew: beside the carried point's
/// state 1 comes back negated at every second call and state 0 never, as PySCF
/// might have returned them, the CI vectors and so the couplings, the overlap
/// and the dipoles. `following` gives those dipoles by
/// `Pyscf::dipoles_following` the carried point instead, the last signs taken
/// off them already.
struct Turning<'a> {
    kept: &'a mut Kept,
    following: bool,
    calls: usize,
}

impl Electronic for Turning<'_> {
    /// The point as it was kept, and the states' signs on it.
    type Carried = (Converged, [f64; 2]);

    fn evaluate(
        &mut self,
        geometry: &[f64],
        want: &aims::Want,
        carried: Option<&Self::Carried>,
    ) -> Result<(aims::Point, Self::Carried), aims::Error> {
        let (mut point, made) = self.kept.evaluate(geometry, want, carried.map(|c| &c.0))?;
        self.calls += 1;
        let turn = if self.calls.is_multiple_of(2) {
            -1.0
        } else {
            1.0
        };
        let signs = match (&point.overlap, carried) {
            (Some(o), Some(c)) => {
                let kept = |k: usize| (o[k][k] * c.1[k]).signum();
                [kept(0), kept(1) * turn]
            }
            _ => [1.0; 2],
        };
        let signed = |c: &Converged, signs: [f64; 2]| {
            let mut c = c.clone();
            for (v, s) in c.ci.iter_mut().zip(signs) {
                v.data.iter_mut().for_each(|x| *x *= s);
            }
            c
        };
        for (i, j, d) in &mut point.couplings {
            d.iter_mut().for_each(|x| *x *= signs[*i] * signs[*j]);
        }
        if let (Some(o), Some(c)) = (&mut point.overlap, carried) {
            for (row, s) in o.iter_mut().zip(c.1) {
                row.iter_mut().zip(signs).for_each(|(x, t)| *x *= s * t);
            }
        }
        if want.dipoles {
            let now = signed(&made, signs);
            point.dipoles = Some(match carried {
                Some(c) if self.following => {
                    let (inner, before) = (&self.kept.inner, signed(&c.0, c.1));
                    let stack = (inner.pyscf()).dipoles_following(inner.problem(), &before, &now);
                    stack.unwrap().iter().map(crate::electronic::rows).collect()
                }
                _ => self.kept.dipoles(&now),
            });
        }
        Ok((point, (made, signs)))
    }
}

impl Overlaps for Turning<'_> {
    fn between(
        &mut self,
        a: &Self::Carried,
        b: &Self::Carried,
    ) -> Result<Vec<Vec<f64>>, aims::Error> {
        let mut o = self.kept.between(&a.0, &b.0)?;
        for (row, s) in o.iter_mut().zip(a.1) {
            row.iter_mut().zip(b.1).for_each(|(x, t)| *x *= s * t);
        }
        Ok(o)
    }
}

/// `config`'s run over `backend`, as `config::run` starts it, with no files and
/// no curvature.
fn over<E: Overlaps<Carried: Clone>>(backend: &mut E, config: &Config) -> Outcome<E::Carried> {
    let (s, start) = (config.settings(), config.start(0).unwrap());
    let c = config.dynamics.initial_state;
    let basis = run::alone(backend, start.gaussian, c, &start.masses, 2, &s).unwrap();
    run::run_overlapping(backend, basis, 2, &s).unwrap()
}

/// The engine aligns the dipoles itself, by the overlap that aligns the
/// couplings: `Point::dipoles` is `Pyscf::dipoles`, in the raw signs of the
/// point's CI vectors, not `dipoles_following` the carried point, whose last
/// sign would be applied twice.
///
/// The pulse example cut to 25 a.u. and strong, run once as PySCF answers and
/// again with state 1 turning at every second call and state 0 at none, over the
/// same kept evaluations: the amplitudes are the same but for the states' signs,
/// so the populations agree within 1e-12 (rounding through 5 steps). With the
/// dipoles following the carried point they are not, by over 1e-2: there each
/// step's end has the light's coupling of the wrong sign when the state turned
/// in that step.
///
/// In mode `"crude"` too, in the frame that follows the nuclei, where a pair's
/// element is a TBF's dipoles through the overlap of the two points' states
/// ([`Overlaps::between`]), in whatever signs each point has.
#[test]
fn a_state_that_turns_between_points_keeps_its_light() {
    let test = "a_state_that_turns_between_points_keeps_its_light";
    let text = pulse_example()
        .replace("dt = 1.875", "dt = 5.0")
        .replace("time = 165.0", "time = 25.0")
        .replace("duration = 165.0", "duration = 30.0")
        .replace("centre = 82.5", "centre = 10.0");
    let crude = text
        .replace("mode = \"vector\"", "mode = \"crude\"")
        .replace("elements = \"centres\"\n", "");
    for (text, mode) in [(text, Coupling::Vector), (crude, Coupling::Crude)] {
        let Some(pyscf) = backend(test) else {
            return;
        };
        let mut config = Config::parse(&text, &examples()).unwrap();
        assert_eq!(config.settings().mode, mode);
        config.field.as_mut().unwrap().amplitude = 0.05;
        let settings = Settings {
            frame: config.frame(),
            ..settings()
        };
        let mut kept = Kept::new(SaCasscf::new(pyscf, config.problem(), settings));
        let plain = over(&mut kept, &config);
        assert_eq!(plain.spawns.len(), 1);
        let calls = (kept.made.len(), kept.overlaps.len());
        assert_eq!(calls.1 > 0, mode == Coupling::Crude);
        let mut run = |following: bool| {
            let mut turning = Turning {
                kept: &mut kept,
                following,
                calls: 0,
            };
            over(&mut turning, &config).populations(2)[1]
        };
        let (raw, twice) = (run(false), run(true));
        let s1 = plain.populations(2)[1];
        eprintln!(
            "{mode:?}: S1 {s1:.6}; state 1 turning, {:.1e} off, and {:.1e} with its dipoles \
             followed too; {} calls and {} overlaps, {} states PySCF turned itself",
            (raw - s1).abs(),
            (twice - s1).abs(),
            calls.0,
            calls.1,
            kept.turned
        );
        let now = (kept.made.len(), kept.overlaps.len());
        assert_eq!(now, calls, "the same evaluations and overlaps");
        assert!(s1 > 0.05, "{s1}");
        assert!((raw - s1).abs() <= 1e-12, "{raw} against {s1}");
        assert!((twice - s1).abs() > 1e-2, "{twice} against {s1}");
    }
}

/// First-order perturbation theory with the nuclei held, `|∫ μ ε(t) g(t)
/// e^{iΔt} dt|²` over a sin² pulse by Simpson's rule at 1/40 a.u.
struct Held {
    pulse: Pulse,
    /// `μ`, and `Δ` at the packet's centre.
    mu: f64,
    gap: f64,
    /// The standard deviation of the gap over the packet's own density, to
    /// first order in r: `√(Σ_k ΔF_k² / 4α_k)`.
    spread: f64,
}

impl Held {
    fn transfer(&self, gap: f64, g: impl Fn(f64) -> f64) -> f64 {
        let Envelope::SinSquared { duration } = self.pulse.envelope else {
            panic!("a sin² pulse");
        };
        let n = 2 * (20.0 * duration).ceil() as usize;
        let h = duration / n as f64;
        let (mut re, mut im) = (0.0, 0.0);
        for k in 0..=n {
            let t = self.pulse.centre - 0.5 * duration + k as f64 * h;
            let w = match k {
                k if k == 0 || k == n => 1.0,
                k if k % 2 == 1 => 4.0,
                _ => 2.0,
            };
            let f = w * h / 3.0 * self.mu * self.pulse.at(t) * g(t);
            re += f * (gap * t).cos();
            im += f * (gap * t).sin();
        }
        re * re + im * im
    }

    /// At the centre alone, #6845's estimate.
    fn at_the_centre(&self) -> f64 {
        self.transfer(self.gap, |_| 1.0)
    }

    /// Over the packet's density: each held geometry at its own gap.
    fn over_the_packet(&self) -> f64 {
        let (mut sum, mut weights) = (0.0, 0.0);
        for k in -50..=50 {
            let z = f64::from(k) / 10.0;
            let w = (-0.5 * z * z).exp();
            sum += w * self.transfer(self.gap + z * self.spread, |_| 1.0);
            weights += w;
        }
        sum / weights
    }

    /// Into one child made at `t0`, whose momentum parts from its parent's by
    /// `ΔF (t − t0)`: their overlap is `exp(−½ (spread (t − t0))²)`.
    fn one_child(&self, t0: f64) -> f64 {
        self.transfer(self.gap, |t| {
            (-0.5 * (self.spread * (t - t0)).powi(2)).exp()
        })
    }
}

/// What `a_pulse_excites_ethylene_from_s0` measures at the planar minimum: the
/// gap, the transition dipole along C=C and the gap's spread over the packet.
const PLANAR: (f64, f64, f64) = (0.375_265_22, 1.530_167_59, 0.019_248_22);

/// The example's pulse on a linear model of its molecule, against the grid:
/// one coordinate of carbon's mass and width, S0 flat and S1 with ethylene's
/// gap and dipole and the slope that spreads the gap by as much ([`PLANAR`]).
///
/// What it shows, printed as ratios to first order at the centre: the grid's
/// own answer is under 0.8, as the packet's spread of gaps makes it (`Held`),
/// and one child is within 5 % of the grid, at every dt from 5 down. The light's
/// element turns by `Δ dt` between a step's ends, 1.9 radians at dt = 5, where a
/// line across the step kept `sinc⁴(Δ dt / 2)` = 0.55 of the transfer; without
/// its turn (#6976) at least 0.95 is kept where S1 is flat, and with the slope
/// dt = 5 is within 5 % of dt = 0.375. In mode `"crude"` too, by its own element.
///
/// `[dynamics.siblings]` (#7077) makes no child beside the pulse's own: the run is
/// the same with it.
#[test]
fn the_pulse_on_a_linear_model_of_ethylene() {
    const MASS: f64 = 21_894.713_607_856_298;
    const WIDTH: f64 = 22.7;
    let (gap, mu, spread) = PLANAR;
    let pulse_of = |c: &Config| c.field.unwrap().pulse();
    let example = Config::parse(&pulse_example(), &examples()).unwrap();
    let held = |spread| Held {
        pulse: pulse_of(&example),
        mu,
        gap,
        spread,
    };
    let whole = held(spread).at_the_centre();
    assert!((whole - 0.01).abs() < 1e-4, "{whole}: about 1 %");
    let model = |slope: f64| {
        let w0 = [vec![0.0, 0.0], vec![0.0, gap]];
        let w1 = vec![vec![0.0, 0.0], vec![0.0, slope]];
        Lvc::new(vec![MASS], &[vec![0.0]], &w0, &[w1]).unwrap()
    };
    let dipole = vec![vec![0.0, mu], vec![mu, 0.0]];
    let none = vec![vec![0.0; 2]; 2];
    let crude = pulse_example()
        .replace("mode = \"vector\"", "mode = \"crude\"")
        .replace("elements = \"centres\"\n", "");
    let crude = Config::parse(&crude, &examples()).unwrap();
    let aims = |c: &Config, slope: f64, dt: f64, substeps: usize, siblings: Option<Siblings>| {
        let mut c = c.clone();
        c.dynamics.siblings = siblings;
        (c.dynamics.dt, c.dynamics.substeps) = (dt, substeps);
        let s = c.settings();
        let surrogate = LvcSurrogate::new(model(slope), Signs::Seeded(6845));
        let stack = [none.clone(), none.clone(), dipole.clone()];
        let mut e = surrogate.with_dipole(&stack).unwrap();
        let g = Gaussian::new(vec![0.0], vec![0.0], 0.0, vec![WIDTH]);
        let basis = run::alone(&mut e, g, 0, &[MASS], 2, &s).unwrap();
        let made = run::run_overlapping(&mut e, basis, 2, &s).unwrap();
        assert!(made.norm_drift <= 1e-10, "{}", made.norm_drift);
        made.populations(2)[1] / whole
    };
    let slope = spread * (4.0 * WIDTH).sqrt();
    let packet = Packet {
        state: 0,
        centre: vec![0.0],
        momentum: vec![0.0],
        alpha: vec![WIDTH],
    };
    let axis = Axis {
        min: -2.0,
        max: 2.0,
        n: 256,
    };
    let mut grid = Wavepacket::new(&model(slope), &[axis], &packet, 0.05)
        .and_then(|w| w.with_field(&dipole, pulse_of(&example)))
        .unwrap();
    grid.run_to(example.dynamics.time).unwrap();
    let exact = grid.observe().adiabatic[1] / whole;
    let over = held(spread).over_the_packet() / whole;
    let one = held(spread).one_child(82.5) / whole;
    eprintln!("grid {exact:.4}; held: over the packet {over:.4}, into one child {one:.4}");
    for c in [&example, &crude] {
        let mode = c.dynamics.mode;
        let mut rows = vec![];
        for (dt, substeps) in [
            (5.0, 4),
            (5.0, 32),
            (2.5, 4),
            (1.875, 4),
            (0.9375, 4),
            (0.375, 4),
        ] {
            let fine = [0.0, slope].map(|slope| aims(c, slope, dt, substeps, None));
            rows.push(fine);
            let x = 0.5 * gap * dt;
            eprintln!(
                "{mode:?}, dt {dt}, {substeps} substeps: flat {:.4} (sinc⁴ {:.4}), linear {:.4}",
                fine[0],
                (x.sin() / x).powi(4),
                fine[1]
            );
        }
        let fine = rows[rows.len() - 1];
        for [flat, linear] in &rows {
            assert!(*flat >= 0.95, "{rows:?}");
            assert!((linear / fine[1] - 1.0).abs() <= 0.05, "{rows:?}");
        }
        assert!((fine[0] - 1.0).abs() < 0.02, "{}", fine[0]);
        assert!((fine[1] / exact - 1.0).abs() < 0.05, "{fine:?}, {exact}");
    }
    let [with, without] =
        [Some(Siblings::default()), None].map(|s| aims(&example, slope, 5.0, 4, s));
    assert_eq!(with, without);
    assert!((over / exact - 1.0).abs() < 0.05, "{over}, {exact}");
    assert!(exact < 0.8, "{exact}");
}

/// #6845's rows: `examples/ethylene_pulse.toml` at its amplitude, a tenth of
/// it and ten times it. The TBFs feel no field and the child joins at the
/// pulse's first point in each, so the rows share their evaluations.
///
/// Held here: the norm within 1e-10; the population at a tenth of the
/// amplitude a hundredth within 5 %; one child; and the population within 20 %
/// of first order over the packet's density. #6845 asks for 20 % of first order
/// at the centre's geometry alone, and that does not hold: it is printed, and
/// `the_pulse_on_a_linear_model_of_ethylene` shows why no basis would.
#[test]
#[ignore = "by hand: ethylene under a 4 fs pulse (#6845), about 20 minutes of PySCF"]
fn a_pulse_excites_ethylene_from_s0() {
    let pyscf = backend("a_pulse_excites_ethylene_from_s0").unwrap();
    let config = Config::parse(&pulse_example(), &examples()).unwrap();
    let mut kept = Kept::new(SaCasscf::new(pyscf, config.problem(), settings()));
    let start = config.start(0).unwrap().gaussian;
    let want = aims::Want {
        gradients: vec![0, 1],
        dipoles: true,
        ..aims::Want::default()
    };
    let (point, _) = kept.evaluate(&start.centre, &want, None).unwrap();
    let field = config.field.unwrap();
    let gap = point.energies[1] - point.energies[0];
    let [f0, f1] = [0, 1].map(|i| point.gradient(i).unwrap());
    let spread = f0.iter().zip(f1).zip(&start.width);
    let spread = spread.map(|((a, b), w)| (a - b).powi(2) / (4.0 * w));
    let spread = spread.sum::<f64>().sqrt();
    let along = point.dipoles.iter().flatten().zip(field.polarisation);
    let mu = along.map(|(m, p)| p * m[0][1]).sum::<f64>().abs();
    eprintln!("gap {gap:.8}, |mu| {mu:.8} along the pulse, spread of the gap {spread:.8}");
    for (a, b) in [(gap, PLANAR.0), (mu, PLANAR.1), (spread, PLANAR.2)] {
        assert!((a / b - 1.0).abs() < 1e-5, "{a} against {b}");
    }

    let mut row = |by: f64| {
        let mut c = config.clone();
        c.field.as_mut().unwrap().amplitude *= by;
        let held = Held {
            pulse: c.field.unwrap().pulse(),
            mu,
            gap,
            spread,
        };
        let (centre, packet) = (held.at_the_centre(), held.over_the_packet());
        let made = over(&mut kept, &c);
        let s1 = made.populations(2)[1];
        eprintln!(
            "amplitude × {by}: S1 {s1:.6e}; first order at the centre {centre:.6e}, ratio {:.4}; \
             over the packet {packet:.6e}, ratio {:.4}; norm drift {:.1e}; {} evaluations so far",
            s1 / centre,
            s1 / packet,
            made.norm_drift,
            kept.made.len()
        );
        for s in &made.spawns {
            eprintln!("  {}", crate::analysis::spawn_line(s));
        }
        (s1, packet, made.norm_drift, made.spawns.len())
    };
    let (one, tenth, _) = (row(1.0), row(0.1), row(10.0));
    for (s1, theory, drift, spawns) in [one, tenth] {
        assert!((s1 / theory - 1.0).abs() <= 0.2, "{s1} against {theory}");
        assert!(drift <= 1e-10, "{drift}");
        assert_eq!(spawns, 1);
    }
    let ratio = one.0 / tenth.0;
    eprintln!("S1 over S1 at a tenth: {ratio:.4}");
    assert!((ratio / 100.0 - 1.0).abs() <= 0.05, "{ratio}");
}
