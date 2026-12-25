//! The dipole matrices among a converged point's states (README, "The dipole
//! matrices"), and the vertical excitations of an ensemble's samples
//! (README, "Spectrum"): the transition dipoles, the oscillator
//! strengths from the ground state, the absorption band they sum to, and
//! the choice of samples by an energy window (`[sampling] window`).

use std::fmt::Write as _;

use fb_aims::gaussian::Gaussian;
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyList;

use crate::config::Config;
use crate::{
    Converged, Error, Frame, Matrix, ONE_AT_A_TIME, Problem, Pyscf, Settings, Want, fits, python,
    to_numpy,
};

/// How far a state's `⟨S²⟩` may be from the problem's `s(s + 1)`: a state of
/// the next spin is 2 or more off, a spin-pure one 1e-12.
const SPIN: f64 = 1e-6;
/// Electronvolts in one hartree (CODATA 2018).
const ELECTRONVOLT: f64 = 27.211_386_245_988;

impl Pyscf {
    /// `⟨φ_I|μ|φ_J⟩`, a.u., for each of `pairs` between the states of
    /// `point`, `μ = −Σ r` over the electrons: the states' own transition
    /// density with the dipole integrals, no orbital response (README,
    /// "Spectrum"). Each carries the sign of its two CI vectors, and none
    /// depends on the origin, `I ≠ J` being orthogonal.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a pair of one state or past the states, a point
    /// that does not fit `problem`, or a state of a pair whose `⟨S²⟩` is not
    /// the problem's: the dipole between two spins is 0 whatever the
    /// orbitals, so such a pair is refused rather than called dark. And
    /// [`Error::Python`] for anything PySCF raises.
    pub fn transition_dipoles(
        &self,
        problem: &Problem,
        point: &Converged,
        pairs: &[(usize, usize)],
    ) -> Result<Vec<[f64; 3]>, Error> {
        if let Some((i, j)) = pairs
            .iter()
            .find(|(i, j)| i == j || *i.max(j) >= problem.nstates)
        {
            return Err(Error::Input(format!(
                "a transition dipole of states {i} and {j} of {}",
                problem.nstates
            )));
        }
        self.dipole_elements(problem, point, pairs)
    }

    /// `⟨φ_I|μ|φ_J⟩`, a.u., among all of `point`'s states: one symmetric
    /// N × N matrix for each of x, y and z, `μ = Σ_A Z_A R_A − Σ r` about the
    /// centre of nuclear charge. The states' own dipoles are on the diagonal
    /// and [`Pyscf::transition_dipoles`]' off it, all unrelaxed, with no
    /// orbital response. An element off the diagonal carries the sign of its
    /// two CI vectors ([`Pyscf::dipoles_following`]).
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a point that does not fit `problem`, or a state
    /// whose `⟨S²⟩` is not the problem's, as [`Pyscf::transition_dipoles`];
    /// [`Error::Python`] for anything PySCF raises.
    pub fn dipoles(&self, problem: &Problem, point: &Converged) -> Result<[Matrix; 3], Error> {
        let n = problem.nstates;
        let pairs: Vec<(usize, usize)> = (0..n).flat_map(|i| (i..n).map(move |j| (i, j))).collect();
        let elements = self.dipole_elements(problem, point, &pairs)?;
        Ok(std::array::from_fn(|k| {
            let mut data = vec![0.0; n * n];
            for (&(i, j), d) in pairs.iter().zip(&elements) {
                data[i * n + j] = d[k];
                data[j * n + i] = d[k];
            }
            Matrix {
                rows: n,
                cols: n,
                data,
            }
        }))
    }

    /// [`Pyscf::dipoles`] of `point` with each state's row and column
    /// multiplied by its sign in the overlap with `previous`
    /// ([`Overlap::signs`](crate::Overlap::signs) of [`Pyscf::between`], in
    /// [`Frame::Follow`]): the stack in the signs of `previous`'s CI vectors,
    /// whatever signs PySCF gave `point`'s. Along a trajectory those are the
    /// last point's as PySCF gave them, so there the signs are multiplied up
    /// from the first point and applied to [`Pyscf::dipoles`], or `previous`
    /// is kept one point.
    ///
    /// # Errors
    ///
    /// As [`Pyscf::dipoles`] and [`Pyscf::between`].
    pub fn dipoles_following(
        &self,
        problem: &Problem,
        previous: &Converged,
        point: &Converged,
    ) -> Result<[Matrix; 3], Error> {
        let signs = self
            .between(problem, Frame::Follow, previous, point)?
            .signs();
        let mut stack = self.dipoles(problem, point)?;
        for m in &mut stack {
            for (at, x) in m.data.iter_mut().enumerate() {
                *x *= signs[at / m.cols] * signs[at % m.cols];
            }
        }
        Ok(stack)
    }

    /// `⟨φ_I|μ|φ_J⟩` for each of `pairs`, of states below `nstates`, once
    /// `point` fits and each state's `⟨S²⟩` is the problem's.
    fn dipole_elements(
        &self,
        problem: &Problem,
        point: &Converged,
        pairs: &[(usize, usize)],
    ) -> Result<Vec<[f64; 3]>, Error> {
        fits(problem, point)?;
        let natom = problem.symbols.len();
        let alpha = (problem.nelecas + problem.two_s) / 2;
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let (spins, dipoles) = Python::attach(|py| {
            let call = || -> PyResult<(Vec<f64>, Vec<f64>)> {
                let ci = PyList::empty(py);
                for c in &point.ci {
                    ci.append(to_numpy(py, c)?)?;
                }
                let args = (
                    problem.symbols.clone(),
                    problem.basis.as_str(),
                    problem.charge,
                    problem.ncas,
                    (alpha, problem.nelecas - alpha),
                    PyArray1::from_slice(py, &point.geometry).reshape([natom, 3])?,
                    to_numpy(py, &point.mo)?,
                    ci,
                    pairs.to_vec(),
                );
                let out = self.module.bind(py).getattr("dipoles")?.call1(args)?;
                let spins = out.get_item(0)?;
                let spins = spins.extract::<PyReadonlyArray1<'_, f64>>()?;
                let dipoles = out.get_item(1)?;
                let dipoles = dipoles.extract::<PyReadonlyArray2<'_, f64>>()?;
                debug_assert_eq!(dipoles.shape(), [pairs.len(), 3]);
                Ok((spins.as_slice()?.to_vec(), dipoles.as_slice()?.to_vec()))
            };
            call().map_err(|e| python(py, e))
        })?;
        let s = 0.5 * problem.two_s as f64;
        if let Some(i) = pairs
            .iter()
            .flat_map(|&(i, j)| [i, j])
            .find(|&i| (spins[i] - s * (s + 1.0)).abs() > SPIN)
        {
            return Err(Error::Input(format!(
                "state {i} has <S²> = {:.6}, not {}: no transition dipole to another spin",
                spins[i],
                s * (s + 1.0)
            )));
        }
        Ok(dipoles
            .chunks_exact(3)
            .map(|d| [d[0], d[1], d[2]])
            .collect())
    }
}

/// The excitations out of the ground state at one geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct Vertical {
    /// `(E_J − E_0, f_0J)` for J = 1 up, hartree and the oscillator strength
    /// `f = ⅔ (E_J − E_0) |⟨φ_0|μ|φ_J⟩|²`.
    pub transitions: Vec<(f64, f64)>,
}

/// The excitations at `geometry`, from a cold start: one CASSCF, no gradient.
///
/// # Errors
///
/// As [`Pyscf::evaluate`] and [`Pyscf::dipoles`].
pub fn vertical(
    pyscf: &Pyscf,
    problem: &Problem,
    settings: &Settings,
    geometry: &[f64],
) -> Result<Vertical, Error> {
    let point = pyscf.evaluate(problem, settings, geometry, &Want::default(), None)?;
    let dipoles = pyscf.dipoles(problem, &point.converged)?;
    Ok(Vertical {
        transitions: (1..problem.nstates)
            .map(|j| {
                let gap = point.energies[j] - point.energies[0];
                let square = dipoles.iter().map(|m| m.data[j] * m.data[j]).sum::<f64>();
                (gap, 2.0 / 3.0 * gap * square)
            })
            .collect(),
    })
}

/// An absorption band on an even grid of energies.
#[derive(Clone, Debug, PartialEq)]
pub struct Band {
    /// The first energy, hartree.
    pub low: f64,
    /// The spacing, hartree.
    pub step: f64,
    /// The strength per hartree at each.
    pub values: Vec<f64>,
}

/// The nuclear-ensemble sum `S(E) = (1/n) Σ_samples Σ_J f_0J g(E − (E_J −
/// E_0))` over `samples`' transitions, `g` the Gaussian of integral 1 and
/// standard deviation `broadening`: its integral is the samples' mean total
/// strength. The grid runs six deviations past the outermost transitions,
/// four points a deviation.
///
/// # Panics
///
/// If there is no transition or `broadening` is not positive.
pub fn band(samples: &[Vertical], broadening: f64) -> Band {
    assert!(broadening > 0.0, "a broadening of {broadening}");
    let all = || samples.iter().flat_map(|v| &v.transitions);
    assert!(all().next().is_some(), "a band of no transition");
    let low = all().map(|x| x.0).fold(f64::INFINITY, f64::min) - 6.0 * broadening;
    let high = all().map(|x| x.0).fold(f64::NEG_INFINITY, f64::max) + 6.0 * broadening;
    let step = 0.25 * broadening;
    let height = 1.0 / (broadening * std::f64::consts::TAU.sqrt() * samples.len() as f64);
    let values = (0..=((high - low) / step).ceil() as usize)
        .map(|k| {
            let e = low + k as f64 * step;
            all()
                .map(|(gap, f)| f * height * (-0.5 * ((e - gap) / broadening).powi(2)).exp())
                .sum()
        })
        .collect();
    Band { low, step, values }
}

impl Band {
    /// The grid's sum, `∫ S dE`.
    pub fn integral(&self) -> f64 {
        self.step * self.values.iter().sum::<f64>()
    }
}

/// Whether a sample is one `[sampling] window` takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Choice {
    Accepted,
    /// Its excitation energy is outside the window.
    Outside,
    /// Inside, and its strength lost the draw.
    Dark,
}

/// What `aims spectrum` prints: samples `first .. first + count` of
/// `config`'s ensemble, their excitations and, with a window, whether each
/// is taken; then the band of those that converged, broadened by `broadening`.
pub fn report(
    config: &Config,
    settings: &Settings,
    first: u64,
    count: u64,
    broadening: f64,
) -> Result<String, String> {
    let pyscf = Pyscf::new().map_err(|e| format!("PySCF: {e}"))?;
    let problem = config.problem();
    table(config, first..first + count, broadening, |g| {
        vertical(&pyscf, &problem, settings, &g.centre)
    })
}

/// [`report`] with each sample's excitations given by `at`.
fn table(
    config: &Config,
    samples: std::ops::Range<u64>,
    broadening: f64,
    mut at: impl FnMut(&Gaussian) -> Result<Vertical, Error>,
) -> Result<String, String> {
    let window = config.sampling.window;
    let mut out = String::from("# samples: index");
    for j in 1..config.system.states {
        let _ = write!(out, " gap[0->{j}]/hartree strength[0->{j}]");
    }
    if window.is_some() {
        out.push_str(" choice");
    }
    out.push('\n');
    let mut all = vec![];
    for index in samples {
        let start = config.start(index).map_err(|e| e.to_string())?;
        let v = match at(&start.gaussian) {
            Ok(v) => v,
            Err(e @ Error::NotConverged { .. }) => {
                let _ = writeln!(out, "# {index}: left out: {e}");
                continue;
            }
            Err(e) => return Err(format!("sample {index}: {e}")),
        };
        let _ = write!(out, "{index}");
        for (gap, f) in &v.transitions {
            let _ = write!(out, " {gap:.8} {f:.6e}");
        }
        if window.is_some() {
            // Named, not fatal: this table is where `strength` is chosen.
            match config.choice(index, &v) {
                Ok(c) => {
                    let _ = write!(out, " {c:?}");
                }
                Err(_) => out.push_str(" above-sampling.strength"),
            }
        }
        out.push('\n');
        all.push(v);
    }
    if all.is_empty() {
        return Err("no sample converged".into());
    }
    let band = band(&all, broadening);
    let strengths = all.iter().flat_map(|v| &v.transitions).map(|x| x.1);
    let _ = writeln!(
        out,
        "\n# band of {} samples, each transition a Gaussian of standard deviation {broadening:e} \
         hartree: integral {:.8}, mean total strength {:.8}\n# E/hartree E/eV strength/hartree^-1",
        all.len(),
        band.integral(),
        strengths.sum::<f64>() / all.len() as f64
    );
    for (k, s) in band.values.iter().enumerate() {
        let e = band.low + k as f64 * band.step;
        let _ = writeln!(out, "{e:.6} {:.4} {s:.6e}", e * ELECTRONVOLT);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::ffi::CString;
    use std::path::Path;

    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    use super::*;
    use crate::{Matrix, ethylene};

    /// The gap of two CI vectors' pair in a uniform field, from energies
    /// alone: the Hamiltonian `h + F r_k` in their span, at their orbitals,
    /// diagonalised by the module's `_ritz`.
    const FIELD: &str = r#"
from pyscf import mcscf, scf

def gap(module, symbols, basis, ncas, nelec, geometry, mo, ci, k, field):
    mol = module._molecule(symbols, geometry, basis)
    h = scf.hf.get_hcore(mol) + field * mol.intor_symmetric("int1e_r")[k]
    mc = mcscf.CASSCF(scf.RHF(mol), ncas, nelec)
    mc.get_hcore = lambda *_: h
    _, w = module._ritz(mc, mo, ci, ci[0].shape)
    return float(w[1] - w[0])
"#;

    /// #6230: `|⟨φ_0|μ_k|φ_1⟩|²` against state energies in a field, at
    /// ethylene twisted by 30° (seed 6230), k = x, y, z. The pair is held at
    /// its field-free orbitals and CI vectors, as the unrelaxed dipole holds
    /// it, so its Hamiltonian in the field is `[[0, −Fμ], [−Fμ, Δ + Fδ]]` up
    /// to a shift, whose gap is `g(F)² = (Δ + Fδ)² + 4F²μ²` at every F:
    /// `4μ² = [g(F)² + g(−F)² − 2Δ²]/2F² − ([g(F)² − g(−F)²]/4FΔ)²` with no
    /// stencil error. What is left is the energies' rounding, about
    /// `ε|E| = 2e-14` hartree (|E| = 78) in g and `Δ 2e-14 / F²` in μ²,
    /// 2e-12 at F = 0.05 and Δ = 0.3; the bar takes 50 times that for the
    /// sums behind an energy.
    ///
    /// The dipole changes sign with either state's CI vector, its square not
    /// at all, and moving the molecule by up to 10 bohr along each axis
    /// changes it by under the issue's 1e-9. A triplet put in the place of
    /// the excited singlet is refused by name.
    #[test]
    fn transition_dipole_against_energies_in_a_field() {
        let pyscf = match Pyscf::new() {
            Err(err) if std::env::var_os("FB_AIMS_PYSCF_SKIP").is_some() => {
                eprintln!("SKIP transition_dipole_against_energies_in_a_field: {err}");
                return;
            }
            made => made.unwrap(),
        };
        let problem = ethylene::problem();
        let x = ethylene::twisted(30.0, 6230, 0.05);
        let settings = Settings::default();
        let point = pyscf
            .evaluate(&problem, &settings, &x, &Want::default(), None)
            .unwrap();
        let (energies, point) = (point.energies, point.converged);
        let of = |p: &Converged| pyscf.transition_dipoles(&problem, p, &[(0, 1)]).unwrap()[0];
        let mu = of(&point);

        const F: f64 = 0.05;
        let gap = |k: usize, field: f64| -> f64 {
            Python::attach(|py| {
                let code = CString::new(FIELD).unwrap();
                let field_module = PyModule::from_code(py, &code, c"field.py", c"field").unwrap();
                let ci = PyList::empty(py);
                for c in &point.ci {
                    ci.append(to_numpy(py, c).unwrap()).unwrap();
                }
                let xyz = PyArray1::from_slice(py, &x).reshape([6, 3]).unwrap();
                let args = (
                    pyscf.module.bind(py),
                    problem.symbols.clone(),
                    problem.basis.as_str(),
                    2,
                    (1, 1),
                    xyz,
                    to_numpy(py, &point.mo).unwrap(),
                    ci,
                    k,
                    field,
                );
                let gap = field_module.getattr("gap").unwrap().call1(args).unwrap();
                gap.extract().unwrap()
            })
        };
        for (k, mu) in mu.iter().enumerate() {
            let (zero, plus, minus) = (gap(k, 0.0), gap(k, F), gap(k, -F));
            assert!((zero - (energies[1] - energies[0])).abs() < 1e-11);
            let (p, m) = (plus * plus, minus * minus);
            let slope = (p - m) / (4.0 * F * zero);
            let square = 0.25 * ((p + m - 2.0 * zero * zero) / (2.0 * F * F) - slope * slope);
            let bar = 50.0 * zero * f64::EPSILON * energies[0].abs() / (F * F);
            eprintln!(
                "axis {k}: μ² {:.12e}, from energies {square:.12e}, error {:.1e}, bar {bar:.1e}",
                mu * mu,
                (square - mu * mu).abs()
            );
            assert!((square - mu * mu).abs() <= bar);
        }
        assert!(mu.iter().any(|m| m.abs() > 0.1), "{mu:?}");

        let mut flipped = point.clone();
        flipped.ci[1].data.iter_mut().for_each(|c| *c = -*c);
        assert_eq!(of(&flipped).map(|m| -m), mu);
        assert_eq!(of(&flipped).map(|m| m * m), mu.map(|m| m * m));
        let mut moved = point.clone();
        let shift = [10.0, -7.0, 3.0];
        for (i, r) in moved.geometry.iter_mut().enumerate() {
            *r += shift[i % 3];
        }
        for (a, b) in of(&moved).iter().zip(&mu) {
            eprintln!("origin moved: {:.1e}", (a - b).abs());
            assert!((a - b).abs() <= 1e-9, "{a} against {b}");
        }

        let mut triplet = point.clone();
        let half = std::f64::consts::FRAC_1_SQRT_2;
        triplet.ci[1] = Matrix {
            rows: 2,
            cols: 2,
            data: vec![0.0, half, -half, 0.0],
        };
        let why = pyscf
            .transition_dipoles(&problem, &triplet, &[(0, 1)])
            .unwrap_err()
            .to_string();
        assert!(why.contains("state 1 has <S²> = 2.000000, not 0"), "{why}");
        for pair in [(1, 1), (0, 2)] {
            assert!(matches!(
                pyscf.transition_dipoles(&problem, &point, &[pair]),
                Err(Error::Input(_))
            ));
        }
    }

    /// Excitations of made-up samples, by draws of `seed`.
    fn made_up(seed: u64, samples: usize) -> Vec<Vertical> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        (0..samples)
            .map(|_| Vertical {
                transitions: (0..3)
                    .map(|_| (rng.random_range(0.2..0.4), rng.random_range(0.0..0.8)))
                    .collect(),
            })
            .collect()
    }

    /// The band's integral is the mean of the samples' strengths, within the
    /// grid's error: the Gaussian's tails past six deviations, 2e-9 of the
    /// whole, the sum over a grid of a quarter deviation being exact beside
    /// it. One line's band is its Gaussian.
    #[test]
    fn the_band_integrates_to_the_strengths() {
        for (seed, broadening) in [(1, 1e-3), (2, 2e-3), (3, 2e-2)] {
            let samples = made_up(seed, 40);
            let all = samples.iter().flat_map(|v| &v.transitions);
            let mean = all.map(|x| x.1).sum::<f64>() / 40.0;
            let integral = band(&samples, broadening).integral();
            println!(
                "{broadening}: {integral} against {mean}, off {:e}",
                integral - mean
            );
            assert!((integral / mean - 1.0).abs() < 2e-9);
        }
        let line = Vertical {
            transitions: vec![(0.3, 0.5)],
        };
        let b = band(&[line], 0.01);
        let (k, peak) = (24, 0.5 / (0.01 * std::f64::consts::TAU.sqrt()));
        assert!((b.low + k as f64 * b.step - 0.3).abs() < 1e-14);
        assert!((b.values[k] / peak - 1.0).abs() < 1e-12);
        assert!((b.values[k + 4] / peak - (-0.5_f64).exp()).abs() < 1e-12);
    }

    fn config(keys: &str) -> Result<Config, crate::config::Error> {
        let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
        let text = std::fs::read_to_string(examples.join("ethylene.toml")).unwrap();
        let text = text.replace("\n[sampling]\n", &format!("\n[sampling]\n{keys}\n"));
        Config::parse(&text, &examples)
    }

    /// The choice is fixed by the seed, the index and the sample's own gap
    /// and strength: the same twice and whatever else is chosen, another
    /// seed's differs. Of 4000 samples inside the window at strength f a
    /// share `f/strength` is taken, within 5 standard errors. One whose
    /// strength is above `sampling.strength` is refused by name, and a
    /// window or a strength out of range at the parse.
    #[test]
    fn a_window_chooses_the_same_samples_again() {
        let c = config("window = [0.25, 0.35]\nstrength = 0.8").unwrap();
        let samples = made_up(6230, 300);
        let chosen = |c: &Config| -> Vec<Choice> {
            (0..300)
                .map(|i| c.choice(i, &samples[i as usize]).unwrap())
                .collect()
        };
        let first = chosen(&c);
        assert_eq!(chosen(&c), first);
        assert_eq!(c.choice(17, &samples[17]).unwrap(), first[17]);
        for (v, choice) in samples.iter().zip(&first) {
            let inside = (0.25..=0.35).contains(&v.transitions[0].0);
            assert_eq!(*choice == Choice::Outside, !inside);
        }
        for some in [Choice::Accepted, Choice::Outside, Choice::Dark] {
            assert!(first.iter().filter(|c| **c == some).count() > 30);
        }
        let mut other = c.clone();
        other.sampling.seed += 1;
        assert_ne!(chosen(&other), first);

        let line = |f: f64| Vertical {
            transitions: vec![(0.3, f)],
        };
        for f in [0.0, 0.2, 0.6, 0.8] {
            let taken = (0..4000)
                .filter(|&i| c.choice(i, &line(f)).unwrap() == Choice::Accepted)
                .count();
            let (p, n) = (f / 0.8, 4000.0_f64);
            let off = taken as f64 / n - p;
            println!("strength {f}: {taken} of 4000, expected {}", p * n);
            assert!(off.abs() <= 5.0 * (p * (1.0 - p) / n).sqrt());
        }
        let why = c.choice(3, &line(0.81)).unwrap_err().to_string();
        assert!(
            why.contains("sample 3") && why.contains("sampling.strength = 0.8"),
            "{why}"
        );

        for (keys, name) in [
            ("window = [0.3, 0.2]", "sampling.window"),
            ("window = [0.3, inf]", "sampling.window"),
            ("window = [-0.1, 0.2]", "sampling.window"),
            ("window = [0.1, 0.2]\nstrength = 0.0", "sampling.strength"),
        ] {
            let why = config(keys).unwrap_err().to_string();
            assert!(why.contains(name), "{keys}: {why}");
        }
    }

    /// With no window every sample is taken, and the window changes no
    /// sample: index i's start is, to the bit, the Hessian's Wigner sample i
    /// (`fb_aims::initial`), with one and without. The draw is not one the
    /// Wigner sample's first deviates, on the same stream, are made of.
    #[test]
    fn a_window_leaves_the_samples_as_they_are() {
        let (plain, windowed) = (config("").unwrap(), config("window = [0.2, 0.4]").unwrap());
        assert_eq!(plain.sampling.window, None);
        let hessian = fb_aims::hessian::Hessian::load(&plain.sampling.hessian).unwrap();
        let modes = fb_aims::initial::NormalModes::new(&hessian).unwrap();
        let dark = Vertical {
            transitions: vec![(9.0, 0.0)],
        };
        for i in 0..20 {
            let sample = modes.sample(plain.sampling.seed, i);
            for c in [&plain, &windowed] {
                let g = c.start(i).unwrap().gaussian;
                assert_eq!(
                    (&g.centre, &g.momentum),
                    (&sample.positions, &sample.momenta)
                );
            }
            assert_eq!(plain.choice(i, &dark).unwrap(), Choice::Accepted);
            assert_eq!(windowed.choice(i, &dark).unwrap(), Choice::Outside);
        }
        let (n, mut product) = (4000, 0.0);
        for i in 0..n {
            let mut rng = ChaCha8Rng::seed_from_u64(plain.sampling.seed);
            rng.set_stream(i);
            product += (rng.random::<f64>() - 0.5) * (plain.window_draw(i) - 0.5);
        }
        // The product of two independent uniforms has deviation 1/12.
        let correlation = 12.0 * product / n as f64;
        assert!(correlation.abs() < 5.0 / (n as f64).sqrt(), "{correlation}");
    }

    /// The printed table over made-up excitations: a sample that does not
    /// converge is left out by name and the rest are chosen and summed.
    #[test]
    fn a_table_names_what_it_leaves_out() {
        let c = config("window = [0.25, 0.35]\nstrength = 0.5").unwrap();
        let mut k = 0;
        let out = table(&c, 5..9, 2e-3, |_| {
            k += 1;
            match k {
                2 => Err(Error::NotConverged { iterations: 100 }),
                3 => Ok(Vertical {
                    transitions: vec![(0.3, 0.7)],
                }),
                4 => Ok(Vertical {
                    transitions: vec![(0.4, 0.3)],
                }),
                _ => Ok(Vertical {
                    transitions: vec![(0.3, 0.5)],
                }),
            }
        })
        .unwrap();
        for line in [
            "# samples: index gap[0->1]/hartree strength[0->1] choice",
            "5 0.30000000 5.000000e-1 Accepted",
            "7 0.30000000 7.000000e-1 above-sampling.strength",
            "8 0.40000000 3.000000e-1 Outside",
        ] {
            assert!(out.lines().any(|l| l == line), "no line {line:?}: {out}");
        }
        assert!(out.contains("# 6: left out: the CASSCF did not converge"));
        assert!(out.contains("# band of 3 samples") && out.contains("integral 0.50000000,"));
    }
}
