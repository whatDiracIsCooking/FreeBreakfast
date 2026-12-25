//! State-averaged CASSCF energies, the asked states' gradients, derivative
//! couplings and the state overlap with a carried point from PySCF, run
//! in-process through PyO3; and over them `fb_aims`' `Electronic`
//! ([`electronic::SaCasscf`]), or over worker processes that each hold one
//! ([`pool::Pool`]).
//!
//! The conventions are `experimental/aims`': states are numbered from 0 in
//! ascending energy, the derivative coupling is `d_IJ = ⟨φ_I|∇φ_J⟩` (so
//! `d_JI = −d_IJ`), and the state overlap is
//! `O_IJ = ⟨φ_I(R_carried)|φ_J(R)⟩`. No state's sign is fixed: the caller
//! aligns.
//!
//! The PySCF call sequence is one small Python module (`sa_casscf.py`),
//! compiled in and called by [`Pyscf::evaluate`]; every setting is passed
//! from here ([`Problem`], [`Settings`]), and the arrays that come back are
//! owned on this side ([`Matrix`], [`Converged`]). Atomic units.

use std::ffi::CString;
use std::fmt;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

pub mod analysis;
pub mod config;
pub mod electronic;
pub mod ensemble;
pub mod ethylene;
pub mod geometry;
pub mod hessian;
pub mod minimum;
pub mod pool;
pub mod spawning;
pub mod spectrum;
pub mod trajectory;

/// The PySCF call sequence, compiled in.
const MODULE: &str = include_str!("sa_casscf.py");

/// Held across each PySCF call, so that calls are made one at a time in the
/// process whichever [`Pyscf`] makes them: PySCF releases the GIL inside its
/// C code, so the GIL alone would let two calls overlap.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// The modules loaded so far: each [`Pyscf`] loads its own, under its own
/// name, so that its [`Pyscf::calls`] counts its calls alone (a second
/// load under one name re-executes the first module's object).
static LOADED: AtomicUsize = AtomicUsize::new(0);

/// The molecule and the state-averaged active space.
#[derive(Clone, Debug)]
pub struct Problem {
    /// One element symbol per atom, in the geometry's order.
    pub symbols: Vec<String>,
    /// The orbital basis, by a name PySCF knows.
    pub basis: String,
    /// The molecule's net charge.
    pub charge: i32,
    /// Active orbitals.
    pub ncas: usize,
    /// Active electrons.
    pub nelecas: usize,
    /// 2S of the states (0 for singlets), held by PySCF's spin penalty.
    pub two_s: usize,
    /// States averaged, with equal weights.
    pub nstates: usize,
}

impl Problem {
    /// The level by name: `SA-2-CASSCF(2,2)/6-31g*`, electrons then orbitals.
    pub fn level(&self) -> String {
        format!(
            "SA-{}-CASSCF({},{})/{}",
            self.nstates, self.nelecas, self.ncas, self.basis
        )
    }
}

/// How a start's orbitals are carried onto a new geometry's basis, before
/// they are orthonormalised in its metric (README, "The start").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Carry {
    /// The same coefficients, each AO having moved with its atom.
    Follow,
    /// Each old orbital's least-squares image in the new basis, through the
    /// cross-geometry overlap: `S⁻¹ S(new, old) C_old`.
    Overlap,
}

/// Where a point's states live when they are set beside another geometry's:
/// what the state overlap holds fixed, and so which derivative coupling
/// ([`Point::couplings`]) is its derivative (README, "Orbitals that follow
/// the nuclei").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Frame {
    /// In space: the raw overlap `C_aᵀ S(a, b) C_b`, which falls as the
    /// atomic orbitals move apart with their atoms, and the full coupling.
    Space,
    /// On the nuclei: `C_aᵀ S_a^½ Dᵀ S_b^½ C_b`, each point's orbitals in
    /// its own Löwdin-orthonormalised atomic orbitals, D turning their axes
    /// by the rotation that best fits a's atoms onto b's, mass-weighted; and
    /// the coupling that is this overlap's derivative
    /// (`experimental/aims/note.md`, "Orbitals that follow the nuclei").
    /// Neither changes when either molecule is translated or rotated.
    Follow,
}

/// Every setting of a call. `Default` is the set the acceptance tests and
/// the probe use (README, "Settings").
#[derive(Clone, Debug)]
pub struct Settings {
    /// How a start's orbitals reach the new basis.
    pub carry: Carry,
    /// The frame of the couplings and of the overlap with the carried point.
    pub frame: Frame,
    /// PySCF's own threads (`lib.num_threads`). numpy's and scipy's BLAS do not
    /// follow it: theirs are `OMP_NUM_THREADS`, read as numpy is loaded, so set
    /// for the process (#7101).
    pub threads: usize,
    /// The cold start's RHF energy tolerance.
    pub scf_conv_tol: f64,
    /// The CASSCF energy tolerance.
    pub conv_tol: f64,
    /// The CASSCF orbital-gradient tolerance.
    pub conv_tol_grad: f64,
    /// The CI eigensolver's tolerance.
    pub ci_conv_tol: f64,
    /// The augmented-Hessian solver's tolerance.
    pub ah_conv_tol: f64,
    /// The augmented-Hessian residual at which a micro step is taken.
    pub ah_start_tol: f64,
    /// The augmented-Hessian solver's iteration cap.
    pub ah_max_cycle: usize,
    /// The CASSCF's macro-iteration cap.
    pub max_cycle_macro: usize,
    /// The SA orbital+CI gradient norm the Newton polish after PySCF's
    /// CASSCF reaches (README, "Settings").
    pub polish_tol: f64,
    /// The polish's step cap; a point that does not reach `polish_tol` in
    /// it is not converged.
    pub polish_max_cycle: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            carry: Carry::Follow,
            frame: Frame::Space,
            threads: 1,
            scf_conv_tol: 1e-12,
            conv_tol: 1e-10,
            conv_tol_grad: 1e-7,
            ci_conv_tol: 1e-12,
            ah_conv_tol: 1e-14,
            ah_start_tol: 1e-4,
            ah_max_cycle: 60,
            max_cycle_macro: 100,
            polish_tol: 1e-10,
            polish_max_cycle: 4,
        }
    }
}

/// A dense row-major matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

/// What a call computes beyond the state energies. `Default` asks for the
/// energies alone.
#[derive(Clone, Debug, Default)]
pub struct Want<'a> {
    /// The states whose gradients are wanted, one kernel per distinct state.
    pub gradients: Vec<usize>,
    /// The ordered pairs `(I, J)` whose couplings `d_IJ` are wanted.
    pub couplings: Vec<(usize, usize)>,
    /// The carried point the state overlap is taken against.
    pub overlap: Option<&'a Converged>,
}

/// The state overlap of two points.
#[derive(Clone, Debug, PartialEq)]
pub struct Overlap {
    /// `O_IJ = ⟨φ_I(R_a)|φ_J(R_b)⟩`: the carried point's states by the
    /// current ones, or [`Pyscf::between`]'s first by its second.
    pub states: Matrix,
    /// The largest element of the MO overlap's core–active blocks: how far
    /// the core and the active space have mixed between the two points,
    /// folded in exactly (README, "The state overlap").
    pub core_active: f64,
    /// `states`' singular values, descending: 1 each where the two points'
    /// N states span one space, less by what each has outside the other's.
    pub singular: Vec<f64>,
}

impl Overlap {
    /// The sign of each diagonal element: what each of the second point's
    /// states is multiplied by to follow the first's. Where a diagonal is
    /// near 0, the two states having changed places, it says nothing.
    pub fn signs(&self) -> Vec<f64> {
        let o = &self.states;
        (0..o.rows)
            .map(|i| o.data[i * o.cols + i].signum())
            .collect()
    }
}

/// A converged point's orbitals and CI vectors, the next call's start and a
/// later call's carried point.
#[derive(Clone, Debug, PartialEq)]
pub struct Converged {
    /// The geometry they belong to, bohr, `3 · natom`.
    pub geometry: Vec<f64>,
    /// The MO coefficients, AO by MO.
    pub mo: Matrix,
    /// One CI vector per state, alpha strings by beta strings.
    pub ci: Vec<Matrix>,
}

/// One call's result.
#[derive(Clone, Debug)]
pub struct Point {
    /// The `nstates` state energies, hartree, ascending.
    pub energies: Vec<f64>,
    /// `(I, ∇E_I)` for each wanted state, in [`Want::gradients`]' order,
    /// hartree/bohr, `3 · natom`.
    pub gradients: Vec<(usize, Vec<f64>)>,
    /// `(I, J, d_IJ)` for each wanted pair, in [`Want::couplings`]' order,
    /// 1/bohr, `3 · natom`.
    pub couplings: Vec<(usize, usize, Vec<f64>)>,
    /// The state overlap with [`Want::overlap`], if one was asked.
    pub overlap: Option<Overlap>,
    /// The converged orbitals and CI vectors.
    pub converged: Converged,
    /// CASSCF macro iterations.
    pub iterations: usize,
    /// The call's wall time, the gradient's included.
    pub wall: Duration,
}

/// The PySCF calls a [`Pyscf`]'s module has made since [`Pyscf::new`], by
/// kind: what a test reads to see that nothing unasked was computed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Calls {
    /// SA-CASSCF solves, one per [`Pyscf::evaluate`] that reached PySCF.
    pub casscf: usize,
    /// Gradient kernels, one per distinct wanted state.
    pub gradients: usize,
    /// Coupling kernels, one per unordered wanted pair.
    pub couplings: usize,
    /// State overlaps with a carried point.
    pub overlaps: usize,
}

/// Why a call returned no point.
#[derive(Debug)]
pub enum Error {
    /// The interpreter, an import or a PySCF call raised; the traceback.
    Python(String),
    /// The CASSCF stopped at its iteration cap; at 0 iterations, the RHF a
    /// cold one starts from did.
    NotConverged { iterations: usize },
    /// An argument does not fit the problem.
    Input(String),
    /// A worker process of [`pool::Pool`] could not be started, died or
    /// answered out of protocol; the message names it.
    Worker(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Python(trace) => write!(f, "python: {trace}"),
            Self::NotConverged { iterations: 0 } => {
                write!(f, "the RHF behind the cold start did not converge")
            }
            Self::NotConverged { iterations } => {
                write!(
                    f,
                    "the CASSCF did not converge in {iterations} macro iterations"
                )
            }
            Self::Input(what) => write!(f, "input: {what}"),
            Self::Worker(what) => write!(f, "{what}"),
        }
    }
}

impl std::error::Error for Error {}

fn python(py: Python<'_>, err: PyErr) -> Error {
    let trace = err
        .traceback(py)
        .and_then(|t| t.format().ok())
        .unwrap_or_default();
    Error::Python(format!("{trace}{err}"))
}

/// The venv whose `site-packages` the interpreter is given: `VIRTUAL_ENV` at
/// run time, else the build interpreter's venv (`build.rs`).
fn venv() -> Option<String> {
    std::env::var("VIRTUAL_ENV")
        .ok()
        .filter(|v| !v.is_empty())
        .or_else(|| Some(env!("FB_AIMS_PYSCF_BUILD_VENV").to_owned()).filter(|v| !v.is_empty()))
}

/// The embedded interpreter with PySCF imported and the call module loaded.
pub struct Pyscf {
    module: Py<PyModule>,
}

impl Pyscf {
    /// Starts the interpreter (once per process), adds the venv's
    /// `site-packages`, and imports PySCF through the call module.
    ///
    /// # Errors
    ///
    /// [`Error::Python`] if PySCF or numpy cannot be imported.
    pub fn new() -> Result<Self, Error> {
        let code = CString::new(MODULE).expect("the module holds no NUL");
        Python::attach(|py| {
            let load = || -> PyResult<Py<PyModule>> {
                if let Some(venv) = venv() {
                    let version = py.version_info();
                    let site = format!(
                        "{venv}/lib/python{}.{}/site-packages",
                        version.major, version.minor
                    );
                    py.import("site")?.call_method1("addsitedir", (site,))?;
                }
                let name = format!("sa_casscf_{}", LOADED.fetch_add(1, Ordering::Relaxed));
                let name = CString::new(name).expect("the name holds no NUL");
                let module = PyModule::from_code(py, &code, c"sa_casscf.py", &name)?;
                Ok(module.unbind())
            };
            load()
                .map(|module| Self { module })
                .map_err(|e| python(py, e))
        })
    }

    /// The same interpreter and module, held twice.
    pub(crate) fn again(&self) -> Self {
        Python::attach(|py| Self {
            module: self.module.clone_ref(py),
        })
    }

    /// The PySCF calls this interpreter's module has made, by kind.
    ///
    /// # Errors
    ///
    /// [`Error::Python`] if the module's count cannot be read.
    pub fn calls(&self) -> Result<Calls, Error> {
        Python::attach(|py| {
            let read = || -> PyResult<Calls> {
                let calls = self.module.bind(py).getattr("CALLS")?;
                let count = |key: &str| -> PyResult<usize> { calls.get_item(key)?.extract() };
                Ok(Calls {
                    casscf: count("casscf")?,
                    gradients: count("gradient")?,
                    couplings: count("coupling")?,
                    overlaps: count("overlap")?,
                })
            };
            read().map_err(|e| python(py, e))
        })
    }

    /// One SA-CASSCF point at `geometry` (bohr, `3 · natom`): the state
    /// energies, what `want` asks for, and the converged orbitals and CI
    /// vectors.
    ///
    /// With `start` the CASSCF starts from its orbitals, carried onto this
    /// geometry's basis by `settings.carry` and orthonormalised, and its CI
    /// vectors, and no RHF is run; without it, from the RHF orbitals.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a geometry, state, pair, start or carried point
    /// that does not fit the problem, or a coupling of a state with itself; [`Error::NotConverged`] at the iteration cap, and
    /// [`Error::Python`] for anything PySCF raises.
    pub fn evaluate(
        &self,
        problem: &Problem,
        settings: &Settings,
        geometry: &[f64],
        want: &Want<'_>,
        start: Option<&Converged>,
    ) -> Result<Point, Error> {
        let natom = problem.symbols.len();
        if geometry.len() != 3 * natom {
            return Err(Error::Input(format!(
                "a geometry of {} values for {natom} atoms",
                geometry.len()
            )));
        }
        let pairs = want.couplings.iter().flat_map(|&(i, j)| [i, j]);
        if let Some(state) = want
            .gradients
            .iter()
            .copied()
            .chain(pairs)
            .find(|&s| s >= problem.nstates)
        {
            return Err(Error::Input(format!(
                "state {state} of {} states",
                problem.nstates
            )));
        }
        if let Some(&(i, _)) = want.couplings.iter().find(|(i, j)| i == j) {
            return Err(Error::Input(format!("a coupling of state {i} with itself")));
        }
        for point in [start, want.overlap].into_iter().flatten() {
            fits(problem, point)?;
        }
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let began = Instant::now();
        let (point, ok) = Python::attach(|py| {
            self.call(py, problem, settings, geometry, want, start)
                .map_err(|e| python(py, e))
        })?;
        if !ok {
            return Err(Error::NotConverged {
                iterations: point.iterations,
            });
        }
        Ok(Point {
            converged: Converged {
                geometry: geometry.to_vec(),
                ..point.converged
            },
            wall: began.elapsed(),
            ..point
        })
    }

    /// The state overlap `O_IJ = ⟨φ_I(a)|φ_J(b)⟩` of two converged points in
    /// `frame`, with the signs each point's states have. No CASSCF is run.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a point that does not fit the problem, and
    /// [`Error::Python`] for anything PySCF raises.
    pub fn between(
        &self,
        problem: &Problem,
        frame: Frame,
        a: &Converged,
        b: &Converged,
    ) -> Result<Overlap, Error> {
        fits(problem, a)?;
        fits(problem, b)?;
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        Python::attach(|py| {
            let call = || {
                let args = (
                    problem.symbols.clone(),
                    problem.basis.as_str(),
                    problem.charge,
                    problem.ncas,
                    problem.nelecas,
                    problem.two_s,
                    frame_name(frame),
                    point_to_python(py, a)?,
                    point_to_python(py, b)?,
                );
                let between = self.module.bind(py).getattr("between")?;
                overlap_from_python(&between.call1(args)?)
            };
            call().map_err(|e| python(py, e))
        })
    }

    /// Whether `point`'s active orbitals are the π ones of the atoms `centres`
    /// (from 0): the least and the largest share an orbital of the active space
    /// has in those atoms' p functions along the normal of the plane through each
    /// one's three nearest atoms, in Löwdin-orthonormal AOs. Near 1 both for a π
    /// and its π*; the least near 0 once a σ or σ* orbital is among them. No
    /// rotation among the active orbitals changes either.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a point that does not fit the problem, a centre it
    /// does not have or a molecule of fewer than four atoms;
    /// [`Error::Python`] for anything PySCF raises.
    pub fn pi_share(
        &self,
        problem: &Problem,
        point: &Converged,
        centres: &[usize],
    ) -> Result<(f64, f64), Error> {
        fits(problem, point)?;
        let natom = problem.symbols.len();
        if natom < 4 || centres.iter().any(|&a| a >= natom) {
            return Err(Error::Input(format!(
                "the pi orbitals of atoms {centres:?} of {natom}: each needs three neighbours"
            )));
        }
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        Python::attach(|py| {
            let call = || {
                let args = (
                    problem.symbols.clone(),
                    problem.basis.as_str(),
                    problem.charge,
                    problem.ncas,
                    problem.nelecas,
                    PyArray1::from_slice(py, &point.geometry).reshape([natom, 3])?,
                    to_numpy(py, &point.mo)?,
                    centres.to_vec(),
                );
                self.module
                    .bind(py)
                    .getattr("pi_share")?
                    .call1(args)?
                    .extract()
            };
            call().map_err(|e| python(py, e))
        })
    }

    /// The PySCF call: the point (its geometry and wall time left to the
    /// caller) and whether the CASSCF converged.
    fn call(
        &self,
        py: Python<'_>,
        problem: &Problem,
        settings: &Settings,
        geometry: &[f64],
        want: &Want<'_>,
        start: Option<&Converged>,
    ) -> PyResult<(Point, bool)> {
        let natom = problem.symbols.len();
        let xyz = PyArray1::from_slice(py, geometry).reshape([natom, 3])?;
        let options = PyDict::new(py);
        let carry = match settings.carry {
            Carry::Follow => "follow",
            Carry::Overlap => "overlap",
        };
        // PyO3 takes no more than twelve arguments.
        options.set_item("charge", problem.charge)?;
        options.set_item("carry", carry)?;
        options.set_item("frame", frame_name(settings.frame))?;
        options.set_item("threads", settings.threads)?;
        options.set_item("scf_conv_tol", settings.scf_conv_tol)?;
        options.set_item("conv_tol", settings.conv_tol)?;
        options.set_item("conv_tol_grad", settings.conv_tol_grad)?;
        options.set_item("ci_conv_tol", settings.ci_conv_tol)?;
        options.set_item("ah_conv_tol", settings.ah_conv_tol)?;
        options.set_item("ah_start_tol", settings.ah_start_tol)?;
        options.set_item("ah_max_cycle", settings.ah_max_cycle)?;
        options.set_item("max_cycle_macro", settings.max_cycle_macro)?;
        options.set_item("polish_tol", settings.polish_tol)?;
        options.set_item("polish_max_cycle", settings.polish_max_cycle)?;
        let point = |point: Option<&Converged>| point.map(|p| point_to_python(py, p)).transpose();
        let args = (
            problem.symbols.clone(),
            problem.basis.as_str(),
            problem.ncas,
            problem.nelecas,
            problem.nstates,
            problem.two_s,
            want.gradients.clone(),
            want.couplings.clone(),
            xyz,
            options,
            point(start)?,
            point(want.overlap)?,
        );
        let out = self.module.bind(py).getattr("evaluate")?.call1(args)?;
        let item = |key: &str| out.get_item(key);
        let converged: bool = item("converged")?.extract()?;
        let iterations: usize = item("iterations")?.extract()?;
        let energies = item("energies")?
            .extract::<PyReadonlyArray1<'_, f64>>()?
            .as_slice()?
            .to_vec();
        let flat = |array: &Bound<'_, PyAny>| -> PyResult<Vec<f64>> {
            Ok(array
                .extract::<PyReadonlyArray2<'_, f64>>()?
                .as_slice()?
                .to_vec())
        };
        let gradients = item("gradients")?
            .try_iter()?
            .zip(&want.gradients)
            .map(|(g, &state)| Ok((state, flat(&g?)?)))
            .collect::<PyResult<Vec<_>>>()?;
        let couplings = item("couplings")?
            .try_iter()?
            .zip(&want.couplings)
            .map(|(d, &(i, j))| Ok((i, j, flat(&d?)?)))
            .collect::<PyResult<Vec<_>>>()?;
        let overlap = item("overlap")?;
        let overlap = if overlap.is_none() {
            None
        } else {
            Some(overlap_from_python(&overlap)?)
        };
        let mo = from_numpy(&item("mo")?)?;
        let ci = item("ci")?
            .try_iter()?
            .map(|c| from_numpy(&c?))
            .collect::<PyResult<Vec<_>>>()?;
        Ok((
            Point {
                energies,
                gradients,
                couplings,
                overlap,
                converged: Converged {
                    geometry: Vec::new(),
                    mo,
                    ci,
                },
                iterations,
                wall: Duration::ZERO,
            },
            converged,
        ))
    }
}

/// Whether `point` is of `problem`'s atoms and states.
fn fits(problem: &Problem, point: &Converged) -> Result<(), Error> {
    if point.geometry.len() != 3 * problem.symbols.len() || point.ci.len() != problem.nstates {
        return Err(Error::Input(
            "a start or carried point of another molecule or state count".to_owned(),
        ));
    }
    Ok(())
}

fn frame_name(frame: Frame) -> &'static str {
    match frame {
        Frame::Space => "space",
        Frame::Follow => "follow",
    }
}

fn point_to_python<'py>(py: Python<'py>, point: &Converged) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    let xyz = PyArray1::from_slice(py, &point.geometry).reshape([point.geometry.len() / 3, 3])?;
    dict.set_item("geometry", xyz)?;
    dict.set_item("mo", to_numpy(py, &point.mo)?)?;
    let ci = PyList::empty(py);
    for c in &point.ci {
        ci.append(to_numpy(py, c)?)?;
    }
    dict.set_item("ci", ci)?;
    Ok(dict)
}

fn overlap_from_python(overlap: &Bound<'_, PyAny>) -> PyResult<Overlap> {
    Ok(Overlap {
        states: from_numpy(&overlap.get_item("states")?)?,
        core_active: overlap.get_item("core_active")?.extract()?,
        singular: overlap.get_item("singular")?.extract()?,
    })
}

fn to_numpy<'py>(py: Python<'py>, m: &Matrix) -> PyResult<Bound<'py, PyAny>> {
    Ok(PyArray1::from_slice(py, &m.data)
        .reshape([m.rows, m.cols])?
        .into_any())
}

fn from_numpy(array: &Bound<'_, PyAny>) -> PyResult<Matrix> {
    let array = array.extract::<PyReadonlyArray2<'_, f64>>()?;
    let [rows, cols] = [array.shape()[0], array.shape()[1]];
    Ok(Matrix {
        rows,
        cols,
        data: array.as_slice()?.to_vec(),
    })
}

#[cfg(test)]
mod tests;
