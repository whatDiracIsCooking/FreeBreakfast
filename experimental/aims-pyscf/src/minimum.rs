//! One state's stationary point near a start, by geomeTRIC over the
//! SA-CASSCF gradient of [`Pyscf::evaluate`] (README, "A minimum and its
//! Hessian for any `[system]`"). It has a low gradient and nothing more:
//! whether it is a minimum is the Hessian's to say
//! ([`crate::hessian::Differenced::modes`]).

use std::sync::{Arc, Mutex};

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyCFunction, PyDict, PyTuple};

use crate::{Converged, Error, Problem, Pyscf, Settings, Want, hessian};

/// geomeTRIC's convergence criteria, every one of which a step must meet: its
/// own defaults over a thousand. At a force constant of 0.05 hartree/bohr², a
/// soft bend's, a gradient of `gmax` leaves the geometry 1e-5 bohr off, and a
/// Hessian entry about that much times a third derivative of 0.1 to 1: at or
/// under the differences' own error, 1e-5 hartree/bohr² ([`hessian::STEP`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerance {
    /// The energy's last change, hartree.
    pub energy: f64,
    /// The root mean square over the atoms of the gradient's length on each,
    /// and the largest, hartree/bohr.
    pub grms: f64,
    pub gmax: f64,
    /// The same of the last displacement, ångström.
    pub drms: f64,
    pub dmax: f64,
}

impl Default for Tolerance {
    fn default() -> Self {
        Self {
            energy: 1e-9,
            grms: 3e-7,
            gmax: 4.5e-7,
            drms: 1.2e-6,
            dmax: 1.8e-6,
        }
    }
}

/// The most geometries [`of_state`] takes before it gives up.
pub const STEPS: usize = 100;

/// A stationary point.
#[derive(Clone, Debug)]
pub struct Stationary {
    /// 3N coordinates, bohr, in the atoms' order.
    pub geometry: Vec<f64>,
    /// The state energies there, hartree, from a cold start.
    pub energies: Vec<f64>,
    /// The largest length of the gradient on an atom there, hartree/bohr,
    /// from that cold start.
    pub gradient: f64,
    /// The gradient calls made, that one and the retries included.
    pub calls: usize,
}

/// The largest length of `gradient`, 3 values an atom, on one atom.
pub fn largest(gradient: &[f64]) -> f64 {
    let on = |g: &[f64]| g.iter().map(|x| x * x).sum::<f64>().sqrt();
    gradient.chunks_exact(3).map(on).fold(0.0, f64::max)
}

/// What the optimiser's calls leave behind them.
#[derive(Default)]
struct Calls {
    made: usize,
    last: Option<Converged>,
}

/// State `state`'s stationary point reached from `start` within
/// `tolerance`, `each` told every point: the call's number, the state's
/// energy and the largest length of its gradient. The first call is cold,
/// each later one warm from the last (a warm one that stalls made again
/// cold), and the end is made again cold: what is returned is what a new
/// process finds at that geometry, and a cold gradient over
/// `tolerance.gmax` is an error, the calls having followed another solution
/// than the cold start's.
///
/// # Errors
///
/// [`Error::Input`] for a state or start that does not fit, an optimisation
/// still going after [`STEPS`] and a cold end that is not stationary;
/// [`Error::Python`] for a failed call or geomeTRIC's own error.
pub fn of_state(
    pyscf: &Pyscf,
    problem: &Problem,
    settings: &Settings,
    start: &[f64],
    state: usize,
    tolerance: Tolerance,
    each: impl Fn(usize, f64, f64) + Send + Sync + 'static,
) -> Result<Stationary, Error> {
    let natom = problem.symbols.len();
    if start.len() != 3 * natom || state >= problem.nstates {
        return Err(Error::Input(format!(
            "state {state} of {} at a geometry of {} values for {natom} atoms",
            problem.nstates,
            start.len()
        )));
    }
    let calls = Arc::new(Mutex::new(Calls::default()));
    let point = {
        let (calls, problem, settings) = (calls.clone(), problem.clone(), settings.clone());
        let pyscf = pyscf.again();
        move |x: &[f64]| -> Result<(f64, Vec<f64>), Error> {
            let want = Want {
                gradients: vec![state],
                ..Want::default()
            };
            let mut calls = calls.lock().unwrap_or_else(|e| e.into_inner());
            calls.made += 1;
            let made = pyscf.evaluate(&problem, &settings, x, &want, calls.last.as_ref());
            let point = match made {
                Err(Error::NotConverged { .. }) if calls.last.is_some() => {
                    calls.made += 1;
                    pyscf.evaluate(&problem, &settings, x, &want, None)?
                }
                made => made?,
            };
            let gradient = point.gradients.into_iter().next().expect("one asked").1;
            each(calls.made, point.energies[state], largest(&gradient));
            calls.last = Some(point.converged);
            Ok((point.energies[state], gradient))
        }
    };
    let (converged, geometry) = Python::attach(|py| {
        drive(py, problem, start, tolerance, point).map_err(|e| crate::python(py, e))
    })?;
    if !converged {
        return Err(Error::Input(format!(
            "not at a stationary point after {STEPS} geometries"
        )));
    }
    let want = Want {
        gradients: vec![state],
        ..Want::default()
    };
    let cold = pyscf.evaluate(problem, settings, &geometry, &want, None)?;
    let gradient = largest(&cold.gradients[0].1);
    if gradient > tolerance.gmax {
        return Err(Error::Input(format!(
            "from the RHF the gradient at the optimised geometry is {gradient:.2e} hartree/bohr, \
             over {:.1e}: the optimiser's calls, each from the last, followed another CASSCF \
             solution",
            tolerance.gmax
        )));
    }
    let made = calls.lock().unwrap_or_else(|e| e.into_inner()).made;
    Ok(Stationary {
        geometry,
        energies: cold.energies,
        gradient,
        calls: made + 1,
    })
}

/// `hessian.py`'s `stationary` over `point`: whether it converged, and its
/// last geometry. Not under `crate::ONE_AT_A_TIME`, which each call of
/// `point` takes itself; the interpreter is let go before it is waited for,
/// since the thread that holds it waits for the interpreter.
fn drive(
    py: Python<'_>,
    problem: &Problem,
    start: &[f64],
    tolerance: Tolerance,
    point: impl Fn(&[f64]) -> Result<(f64, Vec<f64>), Error> + Send + Sync + 'static,
) -> PyResult<(bool, Vec<f64>)> {
    let natom = problem.symbols.len();
    let call = move |args: &Bound<'_, PyTuple>,
                     _: Option<&Bound<'_, PyDict>>|
          -> PyResult<(f64, Py<PyArray2<f64>>)> {
        let py = args.py();
        let x = flat(&args.get_item(0)?)?;
        let (energy, gradient) = py
            .detach(|| point(&x))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let gradient = PyArray1::from_vec(py, gradient).reshape([natom, 3])?;
        Ok((energy, gradient.unbind()))
    };
    let criteria = PyDict::new(py);
    criteria.set_item("convergence_energy", tolerance.energy)?;
    criteria.set_item("convergence_grms", tolerance.grms)?;
    criteria.set_item("convergence_gmax", tolerance.gmax)?;
    criteria.set_item("convergence_drms", tolerance.drms)?;
    criteria.set_item("convergence_dmax", tolerance.dmax)?;
    let out = hessian::module(py)?.getattr("stationary")?.call1((
        problem.symbols.clone(),
        problem.charge,
        PyArray1::from_slice(py, start).reshape([natom, 3])?,
        PyCFunction::new_closure(py, None, None, call)?,
        criteria,
        STEPS,
    ))?;
    Ok((out.get_item(0)?.extract()?, flat(&out.get_item(1)?)?))
}

fn flat(array: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let array = array.extract::<PyReadonlyArray2<'_, f64>>()?;
    Ok(array.as_slice()?.to_vec())
}
