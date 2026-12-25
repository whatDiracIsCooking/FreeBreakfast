//! One state's Cartesian Hessian by central differences of its gradient,
//! written in fb-aims' Hessian file format (README, "The Hessian").
//!
//! [`central_differences`] takes the gradient as a parameter, so the same
//! routine runs over PySCF's RHF gradient for its check and over the
//! SA-CASSCF gradient ([`of_state`]) for the initial conditions. The masses
//! are PySCF's isotope-averaged table in daltons times
//! [`ELECTRON_MASSES_PER_DALTON`]. Atomic units: bohr, electron masses,
//! hartree/bohr².

use std::ffi::CString;
use std::fmt::Write as _;
use std::path::Path;

use fb_aims::hessian::Hessian;
use fb_aims::initial::{self, NormalModes};
use numpy::PyReadonlyArray1;
use pyo3::prelude::*;

use crate::{Error, Problem, Pyscf, Settings, Want, minimum};

/// The masses, the optimiser, and the RHF gradient and Hessian of the check,
/// compiled in.
const MODULE: &str = include_str!("hessian.py");

/// Electron masses per dalton, `m_u / m_e`: CODATA 2018's electron mass,
/// 5.485 799 090 65e-4 u, inverted. PySCF's `nist.AMU2AU`, from the same
/// CODATA, agrees within 3e-10 relative.
pub const ELECTRON_MASSES_PER_DALTON: f64 = 1_822.888_486_209;

/// The step the binary and the tests take, bohr.
pub const STEP: f64 = 5e-3;

/// A Hessian by differences: the symmetrised matrix with its molecule, and
/// how far the differences were from symmetric before.
#[derive(Clone, Debug)]
pub struct Differenced {
    /// The geometry, masses and symmetrised Hessian, `(H + Hᵀ) / 2`.
    pub hessian: Hessian,
    /// `max |H_ij − H_ji|` of the differences, hartree/bohr².
    pub asymmetry: f64,
    /// The largest length of the gradient on an atom at the geometry itself,
    /// hartree/bohr ([`of_mean`]'s; `None` where no one took it).
    pub gradient: Option<f64>,
}

/// Wavenumbers per hartree, cm⁻¹.
const WAVENUMBER: f64 = 219_474.631_363;

/// The 3N × 3N matrix whose row `i` is `(g(x + h e_i) − g(x − h e_i)) / 2h`,
/// `∂g_j/∂x_i` at `[i·3N + j]`, unsymmetrised: 6N calls of `gradient`, which
/// returns 3N values at the geometry it is given.
///
/// # Errors
///
/// The first error `gradient` returns.
///
/// # Panics
///
/// If `gradient` returns other than 3N values.
pub fn central_differences<E>(
    geometry: &[f64],
    h: f64,
    mut gradient: impl FnMut(&[f64]) -> Result<Vec<f64>, E>,
) -> Result<Vec<f64>, E> {
    let d = geometry.len();
    let mut matrix = Vec::with_capacity(d * d);
    for i in 0..d {
        let mut moved = geometry.to_vec();
        moved[i] = geometry[i] + h;
        let plus = gradient(&moved)?;
        moved[i] = geometry[i] - h;
        let minus = gradient(&moved)?;
        assert!(
            plus.len() == d && minus.len() == d,
            "a gradient of {d} values"
        );
        matrix.extend(plus.iter().zip(&minus).map(|(p, m)| (p - m) / (2.0 * h)));
    }
    Ok(matrix)
}

impl Differenced {
    /// `raw`, a [`central_differences`] matrix, symmetrised, with its molecule.
    ///
    /// # Panics
    ///
    /// If `raw` is not 3N × 3N for `geometry`'s 3N coordinates.
    pub fn new(symbols: Vec<String>, masses: Vec<f64>, geometry: Vec<f64>, raw: &[f64]) -> Self {
        let d = geometry.len();
        assert_eq!(raw.len(), d * d, "a 3N × 3N matrix");
        let mut asymmetry = 0.0_f64;
        let mut matrix = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                let (a, b) = (raw[i * d + j], raw[j * d + i]);
                asymmetry = asymmetry.max((a - b).abs());
                matrix[i * d + j] = 0.5 * (a + b);
            }
        }
        Self {
            hessian: Hessian {
                symbols,
                masses,
                geometry,
                matrix,
            },
            asymmetry,
            gradient: None,
        }
    }

    /// The gradient, the asymmetry and every mass-weighted eigenvalue, as text.
    pub fn report(&self) -> String {
        let mut out = String::new();
        if let Some(g) = self.gradient {
            let _ = writeln!(
                out,
                "largest gradient on an atom at the geometry: {g:.2e} hartree/bohr"
            );
        }
        let _ = writeln!(
            out,
            "asymmetry before symmetrising: {:.2e} hartree/bohr²\n\
             mass-weighted eigenvalues (ω², hartree²), ascending:",
            self.asymmetry
        );
        for w2 in mass_weighted_eigenvalues(&self.hessian) {
            let wavenumber = w2.signum() * w2.abs().sqrt() * WAVENUMBER;
            let _ = writeln!(out, "  {w2:>12.4e}   {wavenumber:>9.1} cm⁻¹");
        }
        out
    }

    /// The normal modes the sampler would draw from, or its own refusal of an
    /// imaginary one, naming it: the geometry is then no minimum.
    pub fn modes(&self) -> Result<NormalModes, initial::Error> {
        NormalModes::new(&self.hessian)
    }

    /// The Hessian written to `path`, whatever its modes, then [`modes`]: a
    /// file with an imaginary mode is there to be looked at, refused here by
    /// name and by the sampler again.
    ///
    /// [`modes`]: Self::modes
    pub fn save(&self, path: &Path) -> Result<NormalModes, String> {
        self.hessian.save(path).map_err(|e| e.to_string())?;
        self.modes().map_err(|e| {
            format!(
                "{}: {e}: the geometry is no minimum, and no sample is drawn from this file",
                path.display()
            )
        })
    }
}

/// State `state`'s Hessian at `geometry` by [`central_differences`] of
/// step `h`: one cold call at `geometry`, then 6N gradient calls, each warm
/// from that call's orbitals and CI vectors.
///
/// # Errors
///
/// The first call's error.
pub fn of_state(
    pyscf: &Pyscf,
    problem: &Problem,
    settings: &Settings,
    geometry: &[f64],
    state: usize,
    h: f64,
) -> Result<Differenced, Error> {
    of_mean(pyscf, problem, settings, geometry, &[state], h)
}

/// [`of_state`] of the mean of `states`' energies. Over all N states of the
/// average the mean energy is the electronic Hamiltonian's trace over N, so
/// its Hessian holds none of the curvature their mixing gives each surface,
/// `2 Σ_J (E_I − E_J) d_IJ d_IJᵀ`, which sums to zero over I: it is the
/// curvature common to the states that mode `Crude` takes
/// (`experimental/aims/note.md`, "A common curvature").
///
/// # Errors
///
/// The first call's error.
///
/// # Panics
///
/// If `states` is empty.
pub fn of_mean(
    pyscf: &Pyscf,
    problem: &Problem,
    settings: &Settings,
    geometry: &[f64],
    states: &[usize],
    h: f64,
) -> Result<Differenced, Error> {
    assert!(!states.is_empty(), "the mean of no state");
    let masses = masses(pyscf, &problem.symbols)?;
    let want = Want {
        gradients: states.to_vec(),
        ..Want::default()
    };
    let reference = pyscf.evaluate(problem, settings, geometry, &want, None)?;
    let raw = central_differences(geometry, h, |x| {
        let point = pyscf.evaluate(problem, settings, x, &want, Some(&reference.converged))?;
        let mean =
            |k: usize| point.gradients.iter().map(|(_, g)| g[k]).sum::<f64>() / states.len() as f64;
        Ok::<_, Error>((0..x.len()).map(mean).collect())
    })?;
    let at: Vec<f64> = (0..geometry.len())
        .map(|k| reference.gradients.iter().map(|(_, g)| g[k]).sum::<f64>() / states.len() as f64)
        .collect();
    Ok(Differenced {
        gradient: Some(minimum::largest(&at)),
        ..Differenced::new(problem.symbols.clone(), masses, geometry.to_vec(), &raw)
    })
}

/// Each atom's mass in electron masses: PySCF's isotope-averaged
/// `elements.MASSES` times [`ELECTRON_MASSES_PER_DALTON`].
///
/// # Errors
///
/// [`Error::Python`] if PySCF does not know a symbol.
pub fn masses(_pyscf: &Pyscf, symbols: &[String]) -> Result<Vec<f64>, Error> {
    let daltons = call(|module| {
        module
            .getattr("masses")?
            .call1((symbols.to_vec(),))?
            .extract::<PyReadonlyArray1<'_, f64>>()?
            .as_slice()
            .map(<[f64]>::to_vec)
            .map_err(PyErr::from)
    })?;
    Ok(daltons
        .into_iter()
        .map(|m| m * ELECTRON_MASSES_PER_DALTON)
        .collect())
}

/// The eigenvalues of the mass-weighted symmetric part,
/// `(H_ij + H_ji) / 2√(m_i m_j)`, ascending, hartree² (`ω²`): all 3N, the
/// rigid motions' near-zero ones included.
///
/// # Panics
///
/// If the lengths are not N, 3N and 9N².
pub fn mass_weighted_eigenvalues(hessian: &Hessian) -> Vec<f64> {
    let d = hessian.geometry.len();
    assert!(
        hessian.masses.len() * 3 == d && hessian.matrix.len() == d * d,
        "N masses, 3N coordinates, a 3N × 3N Hessian"
    );
    let w: Vec<f64> = (0..d).map(|i| hessian.masses[i / 3].sqrt()).collect();
    let m = &hessian.matrix;
    let weighted = (0..d * d)
        .map(|k| {
            let (i, j) = (k / d, k % d);
            0.5 * (m[i * d + j] + m[j * d + i]) / (w[i] * w[j])
        })
        .collect();
    eigenvalues(weighted, d)
}

/// The eigenvalues of the symmetric `n × n` matrix `a`, ascending, by
/// cyclic Jacobi rotations (the matrices here are 3N ≤ ~30).
fn eigenvalues(mut a: Vec<f64>, n: usize) -> Vec<f64> {
    let norm: f64 = a.iter().map(|x| x * x).sum();
    for _sweep in 0..100 {
        let off: f64 = (0..n * n)
            .filter(|k| k / n != k % n)
            .map(|k| a[k] * a[k])
            .sum();
        if off <= 1e-30 * norm {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (kp, kq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * kp - s * kq;
                    a[k * n + q] = s * kp + c * kq;
                }
                for k in 0..n {
                    let (pk, qk) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * pk - s * qk;
                    a[q * n + k] = s * pk + c * qk;
                }
            }
        }
    }
    let mut diagonal: Vec<f64> = (0..n).map(|i| a[i * n + i]).collect();
    diagonal.sort_by(f64::total_cmp);
    diagonal
}

/// `f` on this module's Python, one call at a time in the process (as
/// [`Pyscf::evaluate`]). The module is compiled on each call: it is small,
/// and this makes no PySCF call in the hot loop.
fn call<T>(f: impl FnOnce(&Bound<'_, PyModule>) -> PyResult<T>) -> Result<T, Error> {
    let _one = crate::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    Python::attach(|py| {
        module(py)
            .and_then(|module| f(&module))
            .map_err(|e| crate::python(py, e))
    })
}

pub(crate) fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let code = CString::new(MODULE).expect("the module holds no NUL");
    PyModule::from_code(py, &code, c"hessian.py", c"fb_aims_pyscf_hessian")
}

/// Ethylene's S0 minimum in SA-2-CASSCF(2,2)/6-31G* at
/// [`Settings::default`]'s tolerances, in [`crate::ethylene::geometry`]'s
/// layout and atom order, bohr (README, "The Hessian"). Made by hand once:
/// scipy's BFGS over the three D2h coordinates (the carbons' `z`, the
/// hydrogens' `y` and `z`) from `ethylene::geometry`, PySCF's state-0
/// gradient chained onto them, to a largest Cartesian gradient of 7.9e-12
/// hartree/bohr, E₀ = −78.049 758 024 570 hartree.
pub fn ethylene_s0() -> Vec<f64> {
    let (c, y, z) = (
        1.267_909_605_398_075_8,
        1.730_191_567_439_587_1,
        2.332_838_780_230_07,
    );
    vec![
        0.0, 0.0, c, //
        0.0, 0.0, -c, //
        0.0, y, z, //
        0.0, -y, z, //
        0.0, y, -z, //
        0.0, -y, -z,
    ]
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray2};
    use pyo3::types::PyDict;

    use super::*;
    use crate::ethylene;

    const THREADS: usize = 2;

    /// As `crate::tests`' backend: a missing PySCF fails the test, unless
    /// `FB_AIMS_PYSCF_SKIP=1` (README, "Telling a skipped run").
    fn backend(test: &str) -> Option<Pyscf> {
        match Pyscf::new() {
            Ok(pyscf) => Some(pyscf),
            Err(err) if std::env::var_os("FB_AIMS_PYSCF_SKIP").is_some() => {
                eprintln!("SKIP {test}: PySCF is not importable: {err}");
                None
            }
            Err(err) => panic!(
                "{test} needs PySCF, which is not importable (set FB_AIMS_PYSCF_SKIP=1 to skip): {err}"
            ),
        }
    }

    /// Water near its STO-3G minimum, bohr.
    const WATER: [f64; 9] = [0.0, 0.0, -0.1243, 0.0, 1.4320, 0.9864, 0.0, -1.4320, 0.9864];

    /// PySCF's RHF `function` (`rhf_gradient` or `rhf_hessian`) of water
    /// STO-3G at `x`, flattened. The SCF is held to 1e-13 hartree and an
    /// orbital gradient of 1e-10, so a gradient's error divided by `2h` is
    /// far below the bar.
    fn rhf(function: &str, x: &[f64]) -> Result<Vec<f64>, Error> {
        call(|module| {
            let py = module.py();
            let settings = PyDict::new(py);
            settings.set_item("threads", THREADS)?;
            settings.set_item("conv_tol", 1e-13)?;
            settings.set_item("conv_tol_grad", 1e-10)?;
            let xyz = PyArray1::from_slice(py, x).reshape([x.len() / 3, 3])?;
            let out =
                module
                    .getattr(function)?
                    .call1((["O", "H", "H"], "sto-3g", xyz, settings))?;
            let out = out.extract::<PyReadonlyArray2<'_, f64>>()?;
            Ok(out.as_slice()?.to_vec())
        })
    }

    /// A linear field `g = M x` with `M` not symmetric: row `i` of the
    /// differences is column `i` of `M`, exactly, and the asymmetry and the
    /// symmetric part are `M`'s.
    #[test]
    fn differences_of_a_linear_field() {
        let d = 3;
        let m: Vec<f64> = (0..d * d).map(|k| (k * k) as f64 - 2.0).collect();
        let raw = central_differences(&[0.3, -0.2, 0.1], 0.25, |x| {
            Ok::<_, ()>(
                (0..d)
                    .map(|r| (0..d).map(|c| m[r * d + c] * x[c]).sum())
                    .collect(),
            )
        })
        .unwrap();
        for i in 0..d {
            for j in 0..d {
                assert!((raw[i * d + j] - m[j * d + i]).abs() < 1e-12);
            }
        }
        let symbol = vec!["X".to_owned()];
        let out = Differenced::new(symbol, vec![1.0], vec![0.3, -0.2, 0.1], &raw);
        // M's largest |M_ij − M_ji| is |(2² − 2) − (6² − 2)| = 32, at (0, 2).
        assert!((out.asymmetry - 32.0).abs() < 1e-12);
        assert!((out.hessian.matrix[2] - 0.5 * (m[2] + m[6])).abs() < 1e-12);
    }

    /// The tridiagonal (1, 2, 1) matrix's eigenvalues, 2 − √2, 2 and 2 + √2.
    #[test]
    fn jacobi_eigenvalues() {
        let a = vec![2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 2.0];
        let r = 2.0_f64.sqrt();
        for (got, want) in eigenvalues(a, 3).iter().zip([2.0 - r, 2.0, 2.0 + r]) {
            assert!((got - want).abs() < 1e-14, "{got} against {want}");
        }
    }

    /// The routine over PySCF's RHF gradient of water STO-3G, h = 2.5e-3
    /// bohr, against PySCF's analytic RHF Hessian, within 1e-5 hartree/bohr².
    ///
    /// The bar is the stencil's: the central difference of the gradient is
    /// off by `h²/6 · ∂⁴E` along the displaced coordinate. The issue set
    /// h = 5e-3, but the worst entry, O z,z, has `∂⁴E ≈ 3.3` hartree/bohr⁴
    /// (measured), so its error there was 1.37e-5, over the bar. At
    /// h = 2.5e-3 the estimate is `h²/6 · 3.3 ≈ 3.4e-6`. The measured worst,
    /// scaling as h² (the CPHF tolerance, 1e-8 or 1e-14, moved it in the
    /// ninth digit):
    ///
    /// | h | worst | asymmetry |
    /// |---|---|---|
    /// | 1e-2 | 5.48e-5 | 3.5e-5 |
    /// | 5e-3 | 1.37e-5 | 8.8e-6 |
    /// | 2.5e-3 | 3.42e-6 | 2.2e-6 |
    /// | 1.25e-3 | 8.6e-7 | 5.6e-7 |
    ///
    /// The SCF's term is below 1e-8 at its tolerances. The worst is printed
    /// beside the bar.
    #[test]
    fn rhf_water_against_analytic() {
        let Some(pyscf) = backend("rhf_water_against_analytic") else {
            return;
        };
        const H: f64 = 2.5e-3;
        const BAR: f64 = 1e-5;
        let symbols: Vec<String> = ["O", "H", "H"].map(str::to_owned).to_vec();
        let masses = masses(&pyscf, &symbols).unwrap();
        let raw = central_differences(&WATER, H, |x| rhf("rhf_gradient", x)).unwrap();
        let out = Differenced::new(symbols, masses, WATER.to_vec(), &raw);
        let analytic = rhf("rhf_hessian", &WATER).unwrap();
        let mut worst = 0.0_f64;
        for (k, (got, want)) in out.hessian.matrix.iter().zip(&analytic).enumerate() {
            let error = (got - want).abs();
            worst = worst.max(error);
            assert!(
                error <= BAR,
                "entry {k}: by differences {got}, analytic {want}"
            );
        }
        eprintln!(
            "RHF water/STO-3G, h = {H:e}: worst {worst:.2e} hartree/bohr², bar {BAR:.0e}, \
             asymmetry {:.2e} (estimate h²/6 · 3.3 = {:.1e})",
            out.asymmetry,
            H * H / 6.0 * 3.3
        );
    }

    /// Ethylene's S0 Hessian at [`ethylene_s0`], h = 5e-3 bohr: the
    /// differences' asymmetry under 1e-5 hartree/bohr², six mass-weighted
    /// eigenvalues under 1e-5 hartree² in magnitude and the other twelve
    /// positive; and the written file reads back into fb-aims' normal modes.
    ///
    /// The asymmetry bar is the stencil's: `h²/6` times the difference of two
    /// fourth derivatives of the order of 1. At a minimum the rigid motions'
    /// eigenvalues are the gradient's (7.9e-12 hartree/bohr) over a mass and
    /// a lever arm, about 1e-15, plus the asymmetry over a mass of ~2e4; the
    /// softest vibration, ethylene's CH₂ wag near 830 cm⁻¹, is ω² ≈ 1.4e-5,
    /// so the bar of 1e-5 parts the two.
    #[test]
    #[ignore = "37 SA-CASSCF gradient calls, about 150 s: cargo test --release --locked -- --ignored"]
    fn ethylene_s0_hessian() {
        let Some(pyscf) = backend("ethylene_s0_hessian") else {
            return;
        };
        let settings = Settings {
            threads: THREADS,
            ..Settings::default()
        };
        let began = Instant::now();
        let out = of_state(
            &pyscf,
            &ethylene::problem(),
            &settings,
            &ethylene_s0(),
            0,
            STEP,
        )
        .unwrap();
        let wall = began.elapsed().as_secs_f64();
        let squares = mass_weighted_eigenvalues(&out.hessian);
        eprintln!(
            "ethylene S0, h = {STEP:e}: {wall:.1} s, asymmetry {:.2e}, ω² = {}",
            out.asymmetry,
            squares
                .iter()
                .map(|w2| format!("{w2:.3e}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        assert!(out.asymmetry < 1e-5, "asymmetry {:e}", out.asymmetry);
        // Six near zero, and the twelve others above the bar, so positive.
        let small = squares.iter().filter(|w2| w2.abs() < 1e-5).count();
        let positive = squares.iter().filter(|w2| **w2 >= 1e-5).count();
        assert_eq!((small, positive), (6, 12), "ω² = {squares:?}");
        let back = Hessian::read(&out.hessian.write()).unwrap();
        assert_eq!(back, out.hessian);
        assert_eq!(NormalModes::new(&back).unwrap().frequencies().len(), 12);
    }
}
