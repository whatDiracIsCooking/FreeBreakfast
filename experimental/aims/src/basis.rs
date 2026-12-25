//! A set of trajectory basis functions and their amplitudes (`note.md` §3, §5 to §8).
//!
//! A [`Basis`] holds TBFs ([`Tbf`]) and their complex amplitudes `c`. Each
//! [`Basis::step`] moves every TBF, assembles at the step's two ends the
//! overlap `S`, the Hamiltonian `H` and the right-acting time derivative `Ṡ`,
//! and advances `c` by the midpoint exponential of `M = S⁻¹ (H − i Ṡ)`, or
//! by [`Basis::with_substeps`]'s substeps of `M` interpolated across the step,
//! or by a unitary step in the orthonormal coordinates of `S`, [`Propagator`]. The
//! coupling between TBFs on different states is one of three forms,
//! [`Coupling`], and the pair elements are taken at the centroid, from the
//! two TBFs' own centres, or by quadrature over the pair's product, [`Elements`]
//! (mode [`Coupling::Crude`] has its own, [`crate::crude`]). No spawning here:
//! [`Basis::add`] places a new TBF with zero amplitude, which is all a spawn
//! needs of the basis.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;
use std::ops::{Index, IndexMut};
use std::sync::Arc;

use num_complex::Complex64;

use crate::crude::{self, Expansion};
use crate::electronic::{self, Electronic, Overlaps, Point, Request, Want};
use crate::field::{Light, Pulse};
use crate::gaussian::Pair;
use crate::initial::{jacobi, rotate};
use crate::quadrature::{self, Nodes};
use crate::trajectory::{self, Drift, Flip, ROOT_FLIP, Tbf, exchanged, relabel};

/// Below this smallest eigenvalue of `S` a step is refused: `S⁻¹` would
/// amplify rounding by more than 1e8 (`note.md` §8).
pub const ILL_CONDITIONED: f64 = 1e-8;

/// Below this `|O_KK|` between a TBF and a centroid the centroid's sign is
/// refused, not guessed: more than π/3 of rotation (`note.md` §6).
pub const CENTROID_SIGN: f64 = 0.5;

/// How a pair's electronic elements are integrated over `χ_i* χ_j` (`note.md` §5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elements {
    /// The zeroth-order saddle point: each quantity at the pair's centroid
    /// (on the diagonal, the TBF's own point). The baseline.
    Centroid,
    /// Each element from what the two TBFs hold at their own centres, with
    /// no call at the centroid (#5421): a same-state pair on I takes
    /// `½ (E_I(R_i) + E_I(R_j))` for `E_I(R_c)`, and a pair on states I, J
    /// in mode [`Coupling::Vector`] takes `½ (d_IJ(R_i) + d_IJ(R_j))` for
    /// `d_IJ(R_c)`, each `d` the one its TBF stores, in that TBF's sign
    /// convention (a child's continues its parent's from the spawn point).
    /// Mode [`Coupling::Overlap`]'s coupling is centre-only already. A
    /// potential takes `½ (W_IJ(R_i) + W_IJ(R_j))` for `W_IJ(R_c)`. No
    /// centroid history is kept and [`Basis::with_screen`] does not apply.
    Centres,
    /// Gauss–Hermite quadrature over the pair's product Gaussian, at least
    /// this many nodes a coordinate (odd), more as the pair's momentum
    /// difference needs ([`quadrature::rule_size`]), one evaluation a node.
    /// A pair whose overlap is below [`SCREEN`], or that would need more
    /// than [`quadrature::MAX_NODES`] a coordinate, keeps the centroid's element.
    Quadrature(usize),
}

/// Below this `|S^χ_ij|` a pair keeps the centroid's element under
/// [`Elements::Quadrature`]: its elements are that small against the others.
pub const SCREEN: f64 = 1e-6;

/// The `|S^χ_ij|` below which a pair skips its centroid call under
/// [`Elements::Centroid`] when [`Basis::with_screen`] asks for it (#5190):
/// a real backend's centroid call costs a TBF's step.
pub const CENTROID_SCREEN: f64 = 1e-3;

/// The form of the derivative coupling between two TBFs on different states.
/// A potential coupling ([`Point::potential`]) adds `S^χ W_IJ` to `H` beside
/// modes `Vector` and `Overlap`, `W` by the [`Elements`], and beside mode
/// `Crude` its own element, [`crude::operator`] (`experimental/aims/note.md` §8),
/// which a field's dipole takes too (§9).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coupling {
    /// `−S^χ Σ_k d_IJ,k(R_c) w_k / m_k`, `d` from one evaluation at the pair's centroid (`note.md` §6).
    Vector,
    /// `−(i/2) S^χ (τ̄⁽ⁱ⁾_IJ + τ̄⁽ʲ⁾_IJ)`, from each TBF's step overlap by
    /// norm-preserving interpolation; no coupling vector is asked for (`note.md` §7).
    Overlap,
    /// Every element, same-state ones too, by [`crate::crude`]: each TBF's
    /// electronic function is its state frozen at its own centre, and a pair
    /// takes the state overlap between its two centres
    /// (`experimental/aims/note.md` §1). `S` couples the states. A TBF stores
    /// its coupling to every other state that has one
    /// ([`Electronic::derivative_coupled`]); no pair is evaluated, and no two
    /// TBFs need a shared sign convention. Stepped by
    /// [`Basis::step_overlapping`].
    Crude,
}

/// How a step advances the amplitudes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Propagator {
    /// `exp(−i Δt S⁻¹ (H − i Ṡ))` on `c` itself: the norm drifts at the
    /// integrator's order, and a step is refused once `S`'s smallest
    /// eigenvalue is under [`ILL_CONDITIONED`].
    #[default]
    Midpoint,
    /// A unitary step on `S^{1/2} c`, the amplitudes in the orthonormal
    /// coordinates of `S` (`experimental/aims/note.md`, "Propagator"). The
    /// directions of `S` whose eigenvalue is at most `cut` are projected
    /// out, and what they held of the norm is lost and reported
    /// ([`Step::projected`]), never renormalised. No step is refused for
    /// `S`'s condition. `cut` is an eigenvalue of an `S` of unit diagonal:
    /// far above its rounding, `ε` times the count of TBFs, which `H` in
    /// those coordinates carries magnified by `1/cut`.
    Orthonormal { cut: f64 },
}

/// What a step under [`Propagator::Orthonormal`] did not carry.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Projection {
    /// The directions of the TBFs' span left out, at most their count less one.
    pub directions: usize,
    /// The norm `c†Sc` lost with them over the step.
    pub norm: f64,
}

/// Why a step was refused. The basis is left as it was.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// TBF `index` could not be stepped.
    Tbf {
        index: usize,
        error: trajectory::Error,
    },
    /// The backend refused a pair's call: a centroid's or a node's
    /// evaluation, or in mode [`Coupling::Crude`] the overlap of two TBFs' points.
    Electronic(electronic::Error),
    /// At the centroid of TBFs `pair`, `state` overlaps its reference by
    /// `overlap`: the first TBF's point, below [`CENTROID_SIGN`] in
    /// magnitude, or the centroid's last point, below [`ROOT_FLIP`].
    CentroidSign {
        pair: (usize, usize),
        state: usize,
        overlap: f64,
    },
    /// Under [`Propagator::Midpoint`], `S`'s smallest eigenvalue is below
    /// [`ILL_CONDITIONED`].
    IllConditioned { smallest: f64 },
    /// The field has this component, and the backend returned no dipole along it.
    NoDipole { component: usize },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Tbf { index, error } => write!(f, "TBF {index}: {error}"),
            Error::Electronic(e) => write!(f, "pair refused: {e}"),
            Error::CentroidSign {
                pair,
                state,
                overlap,
            } => write!(
                f,
                "centroid of TBFs {pair:?}: state {state} overlaps its reference by {overlap:e}"
            ),
            Error::IllConditioned { smallest } => {
                write!(f, "S is ill-conditioned: smallest eigenvalue {smallest:e}")
            }
            Error::NoDipole { component } => write!(
                f,
                "a field along component {component}, of which the backend returned no dipole"
            ),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Tbf { error, .. } => Some(error),
            Error::Electronic(e) => Some(e),
            _ => None,
        }
    }
}

impl From<electronic::Error> for Error {
    fn from(e: electronic::Error) -> Self {
        Error::Electronic(e)
    }
}

/// A dense square complex matrix, row major.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    pub(crate) n: usize,
    pub(crate) data: Vec<Complex64>,
}

impl Matrix {
    pub(crate) fn zeros(n: usize) -> Self {
        Matrix {
            n,
            data: vec![Complex64::new(0.0, 0.0); n * n],
        }
    }

    fn identity(n: usize) -> Self {
        let mut m = Matrix::zeros(n);
        for i in 0..n {
            m[(i, i)] = Complex64::new(1.0, 0.0);
        }
        m
    }

    /// The number of rows (and columns).
    pub fn dim(&self) -> usize {
        self.n
    }

    /// The largest `|A_ij − A_ji*|`: zero for a Hermitian matrix.
    pub fn hermiticity(&self) -> f64 {
        let mut worst = 0.0_f64;
        for i in 0..self.n {
            for j in 0..self.n {
                worst = worst.max((self[(i, j)] - self[(j, i)].conj()).norm());
            }
        }
        worst
    }

    /// The eigenvalues of the Hermitian part, ascending.
    pub fn eigenvalues(&self) -> Vec<f64> {
        Spectrum::new(self).values
    }

    /// The largest `|A_ij|`.
    pub fn max_abs(&self) -> f64 {
        self.data.iter().map(|x| x.norm()).fold(0.0, f64::max)
    }

    /// The rows and columns `of`.
    fn block(&self, of: &[usize]) -> Self {
        let mut out = Matrix::zeros(of.len());
        for (a, &i) in of.iter().enumerate() {
            for (b, &j) in of.iter().enumerate() {
                out[(a, b)] = self[(i, j)];
            }
        }
        out
    }

    /// One row and column more, the identity's.
    fn grown(&self) -> Self {
        let mut m = Matrix::identity(self.n + 1);
        for i in 0..self.n {
            for j in 0..self.n {
                m[(i, j)] = self[(i, j)];
            }
        }
        m
    }

    fn mul(&self, other: &Matrix) -> Matrix {
        let n = self.n;
        let mut out = Matrix::zeros(n);
        for i in 0..n {
            for k in 0..n {
                let a = self[(i, k)];
                if a == Complex64::new(0.0, 0.0) {
                    continue;
                }
                for j in 0..n {
                    out[(i, j)] += a * other[(k, j)];
                }
            }
        }
        out
    }

    pub(crate) fn apply(&self, v: &[Complex64]) -> Vec<Complex64> {
        (0..self.n)
            .map(|i| (0..self.n).map(|j| self[(i, j)] * v[j]).sum())
            .collect()
    }

    fn combine(&self, a: Complex64, other: &Matrix, b: Complex64) -> Matrix {
        Matrix {
            n: self.n,
            data: self
                .data
                .iter()
                .zip(&other.data)
                .map(|(x, y)| a * x + b * y)
                .collect(),
        }
    }

    fn adjoint(&self) -> Matrix {
        let mut out = Matrix::zeros(self.n);
        for i in 0..self.n {
            for j in 0..self.n {
                out[(i, j)] = self[(j, i)].conj();
            }
        }
        out
    }

    /// The 1-norm, the largest column sum of `|A_ij|`.
    fn norm1(&self) -> f64 {
        (0..self.n)
            .map(|j| (0..self.n).map(|i| self[(i, j)].norm()).sum::<f64>())
            .fold(0.0, f64::max)
    }
}

impl Index<(usize, usize)> for Matrix {
    type Output = Complex64;
    fn index(&self, (i, j): (usize, usize)) -> &Complex64 {
        &self.data[i * self.n + j]
    }
}

impl IndexMut<(usize, usize)> for Matrix {
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut Complex64 {
        &mut self.data[i * self.n + j]
    }
}

/// An `S` and its inverse on the span [`Basis::projection`] keeps.
pub(crate) type Inverse = (Matrix, Matrix);

/// `S`, `H` and `Ṡ` at one end of a step, and `S`'s smallest eigenvalue.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrices {
    /// `S_ij = δ_{I_i I_j} ⟨χ_i|χ_j⟩`; in mode [`Coupling::Crude`]
    /// `O_{I_i I_j}` for the `δ`, and `Ṡ`'s and `H`'s are [`crude::Elements`]'.
    pub s: Matrix,
    /// `H_ij` by the basis's [`Elements`] and [`Coupling`], a field's part at
    /// this end's time.
    pub h: Matrix,
    /// `Ṡ_ij = δ_{I_i I_j} ⟨χ_i|∂_t χ_j⟩`.
    pub sdot: Matrix,
    /// The smallest eigenvalue of `S`.
    pub smallest: f64,
}

/// What one step assembled: the matrices at its two ends.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    /// At `t_n`. In mode [`Coupling::Overlap`] its coupling uses this step's `τ̄`.
    pub start: Matrices,
    /// At `t_{n+1}`, likewise.
    pub end: Matrices,
    /// The amplitude step's substeps ([`Basis::with_substeps`]).
    pub substeps: usize,
    /// What [`Propagator::Orthonormal`] left out; zero under [`Propagator::Midpoint`].
    pub projected: Projection,
}

/// The run's measures of the near-singular terms (#4962).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Record {
    /// The largest `|d_IJ|` a centroid's or a node's evaluation returned, or
    /// under [`Elements::Centres`] a pair's element took; 0 in modes
    /// [`Coupling::Overlap`] and [`Coupling::Crude`].
    pub largest_coupling: f64,
    /// The smallest eigenvalue of `S` at any step's end; infinite before the first step.
    pub smallest_eigenvalue: f64,
    /// Under [`Elements::Quadrature`]: the pair-ends above [`SCREEN`] that
    /// kept the centroid's element because they would need more than [`quadrature::MAX_NODES`].
    pub fallbacks: usize,
    /// Under [`Elements::Quadrature`]: the pair-ends whose node signs could
    /// not all be fixed (a node's `|O_KK|` below its threshold, as near the
    /// cone's intersection), which kept the centroid's coupling element (a TBF's
    /// own density: no averaged coupling; its energy needs no sign).
    pub unsigned: usize,
    /// Under [`Elements::Centroid`]: the pairs at a step's end that skipped
    /// their centroid call, or in mode [`Coupling::Crude`] their overlap,
    /// `|S^χ_ij|` below [`Basis::with_screen`]'s threshold.
    pub screened: usize,
}

/// One centroid's electronic history under [`Elements::Centroid`] (#5190):
/// its last evaluation's geometry, the backend's `Carried` there (the next
/// call's start and the overlap's reference), the signs that map that
/// point's states onto the bra's convention, and the element's input
/// there in that convention: the energy of a same-state pair; of another
/// its `d_IJ`, empty if it needs none, and its `W_IJ`, if the backend has one;
/// of every pair its `μ_IJ` along a field, if there is one.
#[derive(Clone, Debug)]
pub(crate) struct Centroid<C> {
    pub(crate) geometry: Vec<f64>,
    pub(crate) carried: C,
    pub(crate) signs: Vec<f64>,
    pub(crate) value: Vec<f64>,
    pub(crate) potential: Option<f64>,
    pub(crate) dipole: Option<f64>,
}

/// The centroids' histories, keyed by the pair `(i, j)`, `i < j`.
pub(crate) type Centroids<C> = HashMap<(usize, usize), Centroid<C>>;

/// One pair's nodes followed along a run (mode `Overlap` under quadrature):
/// each node's carried state and the signs that put it in the bra's convention.
#[derive(Clone, Debug)]
pub(crate) struct Path<C> {
    /// The rule's node count a coordinate; a path continues only at the same counts.
    pub(crate) counts: Vec<usize>,
    pub(crate) carried: Vec<C>,
    pub(crate) signs: Vec<Vec<f64>>,
}

/// What [`Elements::Quadrature`] adds to one end.
#[derive(Clone, Debug)]
pub(crate) struct Quad<C> {
    /// Keyed by the pair `(i, j)`, `i ≤ j`; `(i, i)` is TBF i's own.
    pub(crate) paths: HashMap<(usize, usize), Path<C>>,
    /// Mode `Overlap`: the node weights at this end of each cross pair built by nodes.
    pub(crate) weights: HashMap<(usize, usize), Vec<Complex64>>,
    /// Mode `Overlap`, at a step's end: the step's `τ̄_IJ` along each node's path.
    pub(crate) tau: HashMap<(usize, usize), Vec<f64>>,
    /// `averaged[i][J]`: TBF i's coupling to state J averaged over `|χ_i|²`, if known.
    pub(crate) averaged: Vec<Vec<Option<f64>>>,
    pub(crate) fallbacks: usize,
    pub(crate) unsigned: usize,
}

/// The step-independent parts of one end's matrices.
#[derive(Clone, Debug)]
pub(crate) struct Pieces<C> {
    pub(crate) s: Matrix,
    /// The same-state elements of `H`, zero elsewhere.
    pub(crate) same: Matrix,
    pub(crate) sdot: Matrix,
    /// Between states: the element of `H` (modes `Vector` and `Crude`) or
    /// `S^χ_ij` (mode `Overlap`).
    pub(crate) cross: Matrix,
    pub(crate) smallest: f64,
    pub(crate) largest_coupling: f64,
    pub(crate) quad: Option<Quad<C>>,
    /// Under [`Elements::Centroid`]: each evaluated pair's history after this end.
    pub(crate) centroids: Centroids<C>,
    /// The pairs that skipped their centroid call here.
    pub(crate) screened: usize,
    /// The elements of `H` of the potential coupling, `⟨χ_i|W_IJ|χ_j⟩`
    /// between states and zero elsewhere, in mode `Crude`
    /// [`crude::operator`]'s, if the backend has one.
    pub(crate) potential: Option<Matrix>,
    /// `⟨χ_i|μ_IJ|χ_j⟩` along the field, on every pair, in mode `Crude`
    /// [`crude::operator`]'s, if there is a field:
    /// `H` takes `−ε(t)` times it, at the amplitude step's own times.
    pub(crate) dipole: Option<Matrix>,
}

/// `τ̄_IJ` over a step of `dt` from its sign-fixed state overlap `U` by
/// norm-preserving interpolation, `atan2(U_IJ − U_JI, U_II + U_JJ) / dt`
/// (`note.md` §7): the step's mean `⟨φ_I|∂_t φ_J⟩`, exactly antisymmetric in I, J.
pub fn npi(u: &[Vec<f64>], i: usize, j: usize, dt: f64) -> f64 {
    (u[i][j] - u[j][i]).atan2(u[i][i] + u[j][j]) / dt
}

/// Which end of a step a centroid's evaluation is at.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum End {
    /// The step's start, the TBFs' current points.
    Now,
    /// The step's end, the points the TBFs have just stepped to.
    Next,
}

/// What a call of a [`Basis::step_named`] is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Scope {
    /// TBF `i`'s step to its next point.
    Tbf(usize),
    /// The centroid of TBFs `i < j` at one end.
    Pair(usize, usize, End),
}

/// A backend told which TBF or pair each call is for: the run's cache keys
/// its points by it.
pub(crate) trait Named: Electronic {
    /// The scope of the calls that follow, until told `None`.
    fn name(&mut self, scope: Option<Scope>);

    /// [`Named::name`] for the calls of `scope` after its one in a batch.
    fn again(&mut self, _: Scope) {}

    /// [`Electronic::evaluate_batch`], each request with its scope.
    fn evaluate_named(
        &mut self,
        asked: &[(Scope, Request<'_, Self::Carried>)],
    ) -> Vec<Result<(Point, Self::Carried), electronic::Error>> {
        let requests: Vec<_> = asked.iter().map(|&(_, r)| r).collect();
        self.evaluate_batch(&requests)
    }

    /// [`Overlaps::between`] for the pair last named, bra's point first.
    /// Refused unless the implementation has a backend that gives it, so
    /// that every other mode steps over any [`Electronic`].
    fn between(
        &mut self,
        _: &Self::Carried,
        _: &Self::Carried,
    ) -> Result<Vec<Vec<f64>>, electronic::Error> {
        Err(electronic::Error::Backend(
            "mode Crude needs the overlap of two points (Basis::step_overlapping)".to_string(),
        ))
    }
}

/// A backend that ignores the names: [`Basis::step`]'s.
struct Unnamed<'a, E>(&'a mut E);

impl<E: Electronic> Electronic for Unnamed<'_, E> {
    type Carried = E::Carried;

    fn evaluate(
        &mut self,
        geometry: &[f64],
        want: &Want,
        carried: Option<&Self::Carried>,
    ) -> Result<(Point, Self::Carried), electronic::Error> {
        self.0.evaluate(geometry, want, carried)
    }

    fn evaluate_batch(
        &mut self,
        requests: &[Request<'_, Self::Carried>],
    ) -> Vec<Result<(Point, Self::Carried), electronic::Error>> {
        self.0.evaluate_batch(requests)
    }

    fn derivative_coupled(&self, i: usize, j: usize) -> bool {
        self.0.derivative_coupled(i, j)
    }
}

impl<E: Electronic> Named for Unnamed<'_, E> {
    fn name(&mut self, _: Option<Scope>) {}
}

/// What [`Electronic::evaluate_batch`] owes.
pub(crate) const ANSWERED: &str = "the backend answered each request before its first error";

/// [`Unnamed`] with the backend's overlaps: [`Basis::step_overlapping`]'s.
struct Overlapping<'a, E>(&'a mut E);

impl<E: Electronic> Electronic for Overlapping<'_, E> {
    type Carried = E::Carried;

    fn evaluate(
        &mut self,
        geometry: &[f64],
        want: &Want,
        carried: Option<&Self::Carried>,
    ) -> Result<(Point, Self::Carried), electronic::Error> {
        self.0.evaluate(geometry, want, carried)
    }

    fn evaluate_batch(
        &mut self,
        requests: &[Request<'_, Self::Carried>],
    ) -> Vec<Result<(Point, Self::Carried), electronic::Error>> {
        self.0.evaluate_batch(requests)
    }

    fn derivative_coupled(&self, i: usize, j: usize) -> bool {
        self.0.derivative_coupled(i, j)
    }
}

impl<E: Overlaps> Named for Overlapping<'_, E> {
    fn name(&mut self, _: Option<Scope>) {}

    fn between(
        &mut self,
        a: &Self::Carried,
        b: &Self::Carried,
    ) -> Result<Vec<Vec<f64>>, electronic::Error> {
        self.0.between(a, b)
    }
}

/// TBFs, their amplitudes, and the coupling form; generic over the backend's carried state `C`.
#[derive(Clone, Debug)]
pub struct Basis<C> {
    pub(crate) tbfs: Vec<Tbf<C>>,
    pub(crate) amplitudes: Vec<Complex64>,
    pub(crate) mode: Coupling,
    pub(crate) elements: Elements,
    /// Under [`Elements::Centroid`], the `|S^χ_ij|` below which a pair
    /// skips its centroid call; 0, none.
    pub(crate) screen: f64,
    /// The centroids' histories at the TBFs' current points.
    pub(crate) centroids: Centroids<C>,
    /// The last step's end, reused as the next step's start.
    pub(crate) cache: Option<Pieces<C>>,
    pub(crate) record: Record,
    /// The amplitude step's substeps ([`Basis::with_substeps`]); 1, the midpoint exponential.
    pub(crate) substeps: usize,
    pub(crate) propagator: Propagator,
    /// Mode `Crude`, while `cache` is empty: `S` at the current points as
    /// last assembled, an added TBF's rows those of a function apart. The
    /// populations read it, where an added TBF still has no amplitude.
    pub(crate) coupled: Option<Matrix>,
    /// Mode `Crude`'s common curvature ([`Basis::with_curvature`]), D × D.
    pub(crate) curvature: Option<Vec<f64>>,
    pub(crate) flip: Flip,
    pub(crate) light: Option<Light>,
    /// Under [`Propagator::Orthonormal`], the last step's end's.
    pub(crate) spectrum: Option<Arc<Known>>,
}

impl<C: Clone> Basis<C> {
    /// The basis of `tbfs` with amplitudes `amplitudes`, coupled by `mode`.
    ///
    /// # Panics
    ///
    /// If there are no TBFs, the two lengths differ, or the TBFs' masses differ.
    pub fn new(tbfs: Vec<Tbf<C>>, amplitudes: Vec<Complex64>, mode: Coupling) -> Self {
        assert!(!tbfs.is_empty(), "a basis needs a TBF");
        assert_eq!(tbfs.len(), amplitudes.len(), "one amplitude per TBF");
        assert!(
            tbfs.iter().all(|t| t.masses() == tbfs[0].masses()),
            "the same masses for every TBF"
        );
        Basis {
            tbfs,
            amplitudes,
            mode,
            elements: Elements::Centroid,
            screen: 0.0,
            centroids: HashMap::new(),
            cache: None,
            record: Record {
                largest_coupling: 0.0,
                smallest_eigenvalue: f64::INFINITY,
                fallbacks: 0,
                unsigned: 0,
                screened: 0,
            },
            substeps: 1,
            propagator: Propagator::Midpoint,
            coupled: None,
            curvature: None,
            flip: Flip::Refuse,
            light: None,
            spectrum: None,
        }
    }

    /// The basis with its pair elements integrated by `elements`.
    ///
    /// # Panics
    ///
    /// If a quadrature's node count is even or zero; under
    /// [`Elements::Centres`] in mode [`Coupling::Vector`], if the basis holds
    /// more than one TBF: nothing relates two initial TBFs' sign conventions,
    /// which that mode's coupling element averages; or in mode
    /// [`Coupling::Crude`], whose elements are its own, if `elements` is not
    /// the default [`Elements::Centroid`].
    pub fn with_elements(mut self, elements: Elements) -> Self {
        if let Elements::Quadrature(n) = elements {
            assert!(
                n % 2 == 1,
                "an odd node count, so that the centroid is a node"
            );
        }
        assert!(
            !(elements == Elements::Centres
                && self.mode == Coupling::Vector
                && self.tbfs.len() > 1),
            "Elements::Centres in mode Vector takes one initial TBF, not {}: \
             nothing relates their sign conventions",
            self.tbfs.len()
        );
        assert!(
            self.mode != Coupling::Crude || elements == Elements::Centroid,
            "mode Crude has its own elements: {elements:?} does not apply"
        );
        self.elements = elements;
        self.forget();
        self
    }

    /// How the pair elements are integrated.
    pub fn elements(&self) -> Elements {
        self.elements
    }

    /// The basis whose crude elements take every state to curve by `k` about
    /// each TBF's centre, row-major D × D in hartree/bohr² (`note.md` §5 of
    /// `experimental/aims`): a molecule's ground-state Hessian stands for
    /// all its states'. Only its symmetric part counts. The TBFs move as
    /// they do without it.
    ///
    /// # Panics
    ///
    /// If the mode is not [`Coupling::Crude`], or `k` is not D × D finite numbers.
    pub fn with_curvature(mut self, k: Vec<f64>) -> Self {
        assert!(
            self.mode == Coupling::Crude,
            "a common curvature is mode Crude's, not {:?}'s",
            self.mode
        );
        let d = self.tbfs[0].gaussian().dim();
        assert!(
            k.len() == d * d && k.iter().all(|x| x.is_finite()),
            "a curvature of {} numbers, not {d} by {d} finite ones",
            k.len()
        );
        self.curvature = Some(k);
        self.forget();
        self
    }

    /// The common curvature, if there is one.
    pub fn curvature(&self) -> Option<&[f64]> {
        self.curvature.as_deref()
    }

    /// The basis whose amplitude step is `substeps` exponentials (#5422):
    /// `M` interpolated linearly across the step, `M(s) = (1 − s) M_n + s M_{n+1}`,
    /// substep `j` applying `exp(−i (Δt/n) M(s_j))` at its midpoint
    /// `s_j = (j + ½)/n`. No electronic evaluation is added: `M` is
    /// interpolated, not `S`, `H` and `Ṡ`, so 1 (the default) is the
    /// midpoint exponential to the bit. Magnus's commutator term falls as
    /// `1/n²`; what the interpolant misses of a curved `M` does not
    /// ([`Step::drift_bound`]).
    /// A field's part is interpolated without the
    /// turn it makes at the gap, which the substeps resolve (`note.md` §9).
    ///
    /// # Panics
    ///
    /// If `substeps` is 0.
    pub fn with_substeps(mut self, substeps: usize) -> Self {
        assert!(substeps >= 1, "at least one substep");
        self.substeps = substeps;
        self
    }

    /// The amplitude step's substeps.
    pub fn substeps(&self) -> usize {
        self.substeps
    }

    /// The basis whose amplitude step is `propagator`'s; under
    /// [`Propagator::Orthonormal`] the generator in the orthonormal
    /// coordinates is what [`Basis::with_substeps`] interpolates.
    ///
    /// # Panics
    ///
    /// If a cut is not between 0 and 1, both excluded (an `S` of unit
    /// diagonal always has an eigenvalue of 1 or more).
    pub fn with_propagator(mut self, propagator: Propagator) -> Self {
        if let Propagator::Orthonormal { cut } = propagator {
            assert!(cut > 0.0 && cut < 1.0, "a cut of {cut:e}");
        }
        self.propagator = propagator;
        self
    }

    /// The basis under the field `ε(t)` of `pulse` along `polarisation`, one
    /// number per component of the backend's dipoles, from t = 0: `H` gains
    /// `−Σ_c μ^c_IJ ε_c(t)` on every pair, same-state ones too, and the
    /// amplitude step takes `ε` at each of its substeps' midpoints. The TBFs
    /// were placed asking for their dipoles ([`electronic::Lit`]).
    ///
    /// # Panics
    ///
    /// If a number of the pulse or the polarisation is not finite, or the
    /// pulse's duration not positive.
    pub(crate) fn with_field(mut self, (pulse, polarisation): (Pulse, [f64; 3])) -> Self {
        if let Err(e) = pulse.check() {
            panic!("{e}");
        }
        assert!(
            polarisation.iter().all(|x| x.is_finite()),
            "a polarisation of {polarisation:?}"
        );
        self.light = Some(Light {
            pulse,
            polarisation,
            time: 0.0,
        });
        self.forget();
        self
    }

    /// The field, if there is one.
    pub(crate) fn field(&self) -> Option<(Pulse, [f64; 3])> {
        self.light.map(|l| (l.pulse, l.polarisation))
    }

    /// The next step starts at `time`, for the field alone.
    pub(crate) fn stand(&mut self, time: f64) {
        if let Some(l) = &mut self.light {
            l.time = time;
        }
    }

    /// How a step advances the amplitudes.
    pub fn propagator(&self) -> Propagator {
        self.propagator
    }

    /// The basis whose steps handle a root flip as `flip` says, a TBF's and a
    /// centroid's. Under [`Flip::Follow`] a TBF that went whole into another
    /// state is one on that state from the step's end on, with its amplitude.
    /// In mode [`Coupling::Crude`] its electronic function, and so `S`, is
    /// continuous through that. In the others the function follows r and `S`
    /// is 0 between states, so `S`'s elements with the other TBFs jump.
    pub fn with_flip(mut self, flip: Flip) -> Self {
        self.flip = flip;
        self
    }

    /// How a step handles a root flip.
    pub fn flip(&self) -> Flip {
        self.flip
    }

    /// The basis whose pairs skip their centroid call under
    /// [`Elements::Centroid`] where `|S^χ_ij| < threshold` ([`CENTROID_SCREEN`]
    /// is the backends' value; the default, 0, skips none). A skipped
    /// same-state pair takes `½ (E_I(R_i) + E_I(R_j))` for `E_I(R_c)`, the
    /// two TBFs' own potentials (an energy left out would shift the element
    /// by `E S^χ_ij`, not small: `E` is the total energy); a skipped pair
    /// on different states in mode [`Coupling::Vector`] has no coupling
    /// element, and a potential takes `½ (W_IJ(R_i) + W_IJ(R_j))`, which the
    /// TBFs hold. Its centroid's history is dropped, so that a pair coming
    /// back over the threshold starts again from its bra. Counted in
    /// [`Record::screened`]; no effect under [`Elements::Quadrature`],
    /// which screens at [`SCREEN`], or [`Elements::Centres`], which makes no
    /// pair call. In mode [`Coupling::Crude`] the call skipped is the
    /// overlap's, and the pair's `S`, `H` and `Ṡ` are all 0, as those of two
    /// functions apart.
    ///
    /// # Panics
    ///
    /// If `threshold` is negative or not finite.
    pub fn with_screen(mut self, threshold: f64) -> Self {
        assert!(
            threshold.is_finite() && threshold >= 0.0,
            "a screen of {threshold:e}"
        );
        self.screen = threshold;
        self.forget();
        self
    }

    /// Drops the matrices at the current points, but for the `S` that mode
    /// `Crude`'s populations read.
    fn forget(&mut self) {
        let dropped = self.cache.take();
        if self.mode == Coupling::Crude
            && let Some(p) = dropped
        {
            self.coupled = Some(p.s);
        }
    }

    /// Assembles the matrices at the TBFs' current points, which the next
    /// step then starts from. In mode [`Coupling::Crude`]
    /// [`Basis::populations`] and [`Basis::norm`] need it of a basis of
    /// several TBFs that has not been stepped; the other modes and a basis
    /// already assembled have nothing to do.
    pub fn prepare<E: Overlaps<Carried = C>>(&mut self, electronic: &mut E) -> Result<(), Error> {
        self.prepare_named(&mut Overlapping(electronic))
    }

    /// [`Basis::prepare`], each pair's overlap named to `electronic`.
    pub(crate) fn prepare_named<E: Electronic<Carried = C> + Named>(
        &mut self,
        electronic: &mut E,
    ) -> Result<(), Error> {
        if self.mode == Coupling::Crude && self.cache.is_none() {
            self.cache = Some(self.crude_pieces(electronic, End::Now)?);
        }
        Ok(())
    }

    /// Keeps the TBFs `kept` (ascending) of the basis whose `S` is `s`, their
    /// amplitudes and their pairs' centroid histories; the matrices are
    /// assembled again at the next step.
    pub(crate) fn retain(&mut self, kept: &[usize], s: &Matrix) {
        let new: HashMap<usize, usize> = kept.iter().enumerate().map(|(k, &i)| (i, k)).collect();
        self.tbfs = kept.iter().map(|&i| self.tbfs[i].clone()).collect();
        self.amplitudes = kept.iter().map(|&i| self.amplitudes[i]).collect();
        // `kept` is ascending, so a pair's lower index stays the lower.
        self.centroids = std::mem::take(&mut self.centroids)
            .into_iter()
            .filter_map(|((i, j), c)| Some(((*new.get(&i)?, *new.get(&j)?), c)))
            .collect();
        self.cache = None;
        self.coupled = (self.mode == Coupling::Crude).then(|| s.block(kept));
    }

    /// The norm of the projection of a normalized function onto the span of
    /// the basis, `√(s† S⁻¹ s)` with `s_i = ⟨ψ_i|ψ⟩`: at most 1. The
    /// span leaves out the directions the step does: those of `S`'s
    /// eigenvalues under [`ILL_CONDITIONED`], or under
    /// [`Propagator::Orthonormal`]'s cut. In mode [`Coupling::Crude`] it
    /// panics as [`Basis::populations`].
    ///
    /// `held` is the last `S` asked of and its inverse on that span, made anew where
    /// this basis's `S` is another: a point's would-be children are many and
    /// its diagonalization dear.
    pub(crate) fn projection(&self, s: &[Complex64], held: &mut Option<Inverse>) -> f64 {
        let cut = match self.propagator {
            Propagator::Midpoint => ILL_CONDITIONED,
            Propagator::Orthonormal { cut } => cut,
        };
        let overlap = self.overlap();
        if held.as_ref().is_none_or(|(of, _)| *of != *overlap) {
            let known = Known::of(self.spectrum.clone(), &overlap);
            let inverse = (known.spectrum).function(|x| if x > cut { 1.0 / x } else { 0.0 });
            *held = Some((overlap.into_owned(), inverse));
        }
        let inverse = &held.as_ref().expect("made above").1;
        let square: f64 = (s.iter().zip(inverse.apply(s)))
            .map(|(a, b)| (a.conj() * b).re)
            .sum();
        square.max(0.0).sqrt()
    }

    /// Under [`Elements::Quadrature`], TBF `tbf`'s coupling to `state`
    /// averaged over its own density at its current point: `|Σ_k ⟨χ|d_IJ,k|χ⟩ P_k/m_k|`
    /// in mode `Vector`, `|Σ_k W_k τ̄_k|` over the last step in mode
    /// `Overlap`. `None` under [`Elements::Centroid`] or [`Elements::Centres`], or before a step has
    /// assembled the current point.
    pub fn averaged_strength(&self, tbf: usize, state: usize) -> Option<f64> {
        self.cache
            .as_ref()?
            .quad
            .as_ref()?
            .averaged
            .get(tbf)?
            .get(state)
            .copied()
            .flatten()
    }

    /// Adds `tbf` with zero amplitude (a spawned child); the basis is rebuilt from now on.
    ///
    /// # Panics
    ///
    /// If its masses are not the basis's.
    pub fn add(&mut self, tbf: Tbf<C>) {
        assert_eq!(
            tbf.masses(),
            self.tbfs[0].masses(),
            "the same masses for every TBF"
        );
        self.forget();
        if self.mode == Coupling::Crude && self.coupled.is_none() && self.tbfs.len() == 1 {
            self.coupled = Some(Matrix::identity(1));
        }
        self.coupled = self.coupled.take().map(|s| s.grown());
        self.tbfs.push(tbf);
        self.amplitudes.push(Complex64::new(0.0, 0.0));
    }

    /// The TBFs, in the order of the amplitudes.
    pub fn tbfs(&self) -> &[Tbf<C>] {
        &self.tbfs
    }

    /// The amplitudes `c`.
    pub fn amplitudes(&self) -> &[Complex64] {
        &self.amplitudes
    }

    /// The coupling form.
    pub fn mode(&self) -> Coupling {
        self.mode
    }

    /// The largest centroid coupling and the smallest eigenvalue of `S` so far.
    pub fn record(&self) -> Record {
        self.record
    }

    /// The norm `c† S c`.
    ///
    /// # Panics
    ///
    /// As [`Basis::populations`].
    pub fn norm(&self) -> f64 {
        self.populations(self.states()).iter().sum::<f64>()
    }

    /// `Σ_{i,j on J} c_i* S_ij c_j` for each state J below `states`, not
    /// divided by the norm. In mode [`Coupling::Crude`], where `S` couples the
    /// states, the Mulliken share `Σ_{i on J} Re c_i* (S c)_i`, which is the
    /// same sum where it does not; a share can be slightly negative.
    ///
    /// # Panics
    ///
    /// In mode [`Coupling::Crude`], if `S` of several TBFs has not been
    /// assembled ([`Basis::prepare`]).
    pub fn populations(&self, states: usize) -> Vec<f64> {
        let mut out = vec![0.0; states];
        if self.mode == Coupling::Crude {
            let sc = self.coupled().apply(&self.amplitudes);
            for ((t, c), x) in self.tbfs.iter().zip(&self.amplitudes).zip(sc) {
                if t.state() < states {
                    out[t.state()] += (c.conj() * x).re;
                }
            }
            return out;
        }
        for (i, ti) in self.tbfs.iter().enumerate() {
            for (j, tj) in self.tbfs.iter().enumerate() {
                if ti.state() == tj.state() && ti.state() < states {
                    let s = Pair::new(ti.gaussian(), tj.gaussian()).overlap();
                    out[ti.state()] += (self.amplitudes[i].conj() * s * self.amplitudes[j]).re;
                }
            }
        }
        out
    }

    /// `S` at the current points, 0 between states but in mode
    /// [`Coupling::Crude`]; panics as [`Basis::populations`].
    pub fn overlap(&self) -> Cow<'_, Matrix> {
        if self.mode == Coupling::Crude {
            return self.coupled();
        }
        let mut s = Matrix::zeros(self.tbfs.len());
        for (i, a) in self.tbfs.iter().enumerate() {
            for (j, b) in self.tbfs.iter().enumerate() {
                if a.state() == b.state() {
                    s[(i, j)] = Pair::new(a.gaussian(), b.gaussian()).overlap();
                }
            }
        }
        Cow::Owned(s)
    }

    /// Mode `Crude`'s `S` at the current points; one TBF's is 1.
    fn coupled(&self) -> Cow<'_, Matrix> {
        let n = self.tbfs.len();
        let known = self.cache.as_ref().map(|p| &p.s).or(self.coupled.as_ref());
        match known.filter(|s| s.n == n) {
            Some(s) => Cow::Borrowed(s),
            None if n == 1 => Cow::Owned(Matrix::identity(1)),
            None => panic!("mode Crude: S of {n} TBFs is not assembled (Basis::prepare)"),
        }
    }

    fn states(&self) -> usize {
        self.tbfs.iter().map(|t| t.state() + 1).max().unwrap_or(0)
    }

    /// One step of `dt`: every TBF moves (`note.md` §4), then `c` advances by
    /// `exp(−i Δt ½ (M_n + M_{n+1})) c` with `M = S⁻¹ (H − i Ṡ)` (§8), or by
    /// [`Basis::with_substeps`]'s substeps, or by [`Basis::with_propagator`]'s
    /// step. On an error the basis is left as it was; in mode
    /// [`Coupling::Crude`] a basis of several TBFs always gives one here,
    /// and is stepped by [`Basis::step_overlapping`].
    ///
    /// # Panics
    ///
    /// If the backend did not return what it was asked for: a stepped TBF's
    /// overlap (mode [`Coupling::Overlap`]), or a centroid's overlap and
    /// coupling (mode [`Coupling::Vector`]).
    pub fn step<E: Electronic<Carried = C>>(
        &mut self,
        electronic: &mut E,
        dt: f64,
    ) -> Result<Step, Error> {
        self.step_named(&mut Unnamed(electronic), dt)
    }

    /// [`Basis::step`] over a backend with [`Overlaps`], in any mode. In mode
    /// [`Coupling::Crude`] each pair takes one overlap at the step's end, and
    /// one at its start where [`Basis::prepare`] or the last step has not
    /// left it.
    ///
    /// # Panics
    ///
    /// As [`Basis::step`], and in mode [`Coupling::Crude`] if a TBF does not
    /// store its coupling to every other state that has one
    /// ([`crate::run::couplings`], [`Electronic::derivative_coupled`]).
    pub fn step_overlapping<E: Overlaps<Carried = C>>(
        &mut self,
        electronic: &mut E,
        dt: f64,
    ) -> Result<Step, Error> {
        self.step_named(&mut Overlapping(electronic), dt)
    }

    /// [`Basis::step`], naming to `electronic` the TBF or the pair each
    /// evaluation at a TBF's centre or a centroid is for (the run's cache).
    pub(crate) fn step_named<E: Electronic<Carried = C> + Named>(
        &mut self,
        electronic: &mut E,
        dt: f64,
    ) -> Result<Step, Error> {
        let start = match self.cache.take() {
            Some(p) => p,
            None => self.pieces_now(electronic, None, &self.centroids, dt, End::Now)?,
        };
        if self.refuses(start.smallest) {
            let smallest = start.smallest;
            self.cache = Some(start);
            return Err(Error::IllConditioned { smallest });
        }
        let saved = self.tbfs.clone();
        let end = self.advance(electronic, dt, &start);
        let end = match end {
            Ok(end) => end,
            Err(e) => {
                self.tbfs = saved;
                self.cache = Some(start);
                return Err(e);
            }
        };

        let tau = (self.mode == Coupling::Overlap).then(|| self.step_couplings(dt));
        let node_tau = end.quad.as_ref().map(|q| &q.tau);
        let states = |tbfs: &[Tbf<C>]| tbfs.iter().map(|t| t.state()).collect::<Vec<_>>();
        let (from, to) = (states(&saved), states(&self.tbfs));
        // The step's couplings by the labels the states have at its start.
        let before = tau.clone().map(|mut tau| {
            for (tau, pair) in tau.iter_mut().zip(from.iter().zip(&to)) {
                let (&i, &j) = pair;
                tau.swap(i, j);
                tau.iter_mut().for_each(|row| row.swap(i, j));
            }
            tau
        });
        let (mut start_m, mut end_m) = (
            assemble(&start, &from, before.as_deref(), node_tau),
            assemble(&end, &to, tau.as_deref(), node_tau),
        );
        let drive = self.light.map(|l| {
            Drive::new(
                &l,
                [(&start, &saved), (&end, &self.tbfs)],
                dt,
                self.substeps,
            )
        });
        let drive = drive.as_ref();
        let c = &self.amplitudes;
        let (c, projected) = match self.propagator {
            Propagator::Midpoint => {
                let (m0, m1) = (generator(&start_m), generator(&end_m));
                let field =
                    drive.map(|d| d.within(|d0| solve(&start_m.s, d0), |d1| solve(&end_m.s, d1)));
                let c = exponentials(&m0, &m1, dt, self.substeps, c.clone(), field.as_deref());
                (c, Projection::default())
            }
            Propagator::Orthonormal { cut } => {
                let ends = (&start_m, &end_m, &mut self.spectrum);
                orthonormal(ends, cut, dt, self.substeps, c, drive)
            }
        };
        self.amplitudes = c;
        if let (Some(l), Some(Drive { ends: [d0, d1], .. })) = (&mut self.light, drive) {
            for (m, d, t) in [(&mut start_m, d0, l.time), (&mut end_m, d1, l.time + dt)] {
                m.h = add(&m.h, d, -l.pulse.at(t));
            }
            l.time += dt;
        }
        self.record.largest_coupling = self
            .record
            .largest_coupling
            .max(start.largest_coupling)
            .max(end.largest_coupling);
        self.record.smallest_eigenvalue = self
            .record
            .smallest_eigenvalue
            .min(start.smallest)
            .min(end.smallest);
        if let Some(q) = &end.quad {
            self.record.fallbacks += q.fallbacks;
            self.record.unsigned += q.unsigned;
        }
        self.record.screened += end.screened;
        self.centroids = end.centroids.clone();
        self.cache = Some(end);
        Ok(Step {
            start: start_m,
            end: end_m,
            substeps: self.substeps,
            projected,
        })
    }

    /// Whether [`Propagator::Midpoint`] refuses an `S` of this smallest eigenvalue.
    fn refuses(&self, smallest: f64) -> bool {
        self.propagator == Propagator::Midpoint && smallest < ILL_CONDITIONED
    }

    /// Steps every TBF, their evaluations one batch, and assembles the new
    /// end; on an error the caller restores.
    fn advance<E: Electronic<Carried = C> + Named>(
        &mut self,
        electronic: &mut E,
        dt: f64,
        start: &Pieces<C>,
    ) -> Result<Pieces<C>, Error> {
        let drifts: Vec<Drift> = self.tbfs.iter().map(|t| t.drift(dt)).collect();
        let asked: Vec<_> = (self.tbfs.iter().zip(&drifts).enumerate())
            .map(|(index, (t, d))| (Scope::Tbf(index), t.request(d)))
            .collect();
        let mut flipped = vec![];
        let mut made = electronic.evaluate_named(&asked).into_iter();
        for (index, (t, drift)) in self.tbfs.iter_mut().zip(drifts).enumerate() {
            let state = t.state();
            let made = made.next().expect(ANSWERED);
            electronic.again(Scope::Tbf(index));
            let stepped = made
                .map_err(trajectory::Error::from)
                .and_then(|made| t.arrive(electronic, drift, made, dt, self.flip));
            electronic.name(None);
            stepped.map_err(|error| Error::Tbf { index, error })?;
            if t.state() != state {
                flipped.push(index);
            }
        }
        // A pair's history is on its two states and in its bra's convention:
        // one with a flipped TBF starts again from its bra.
        let mut kept = Cow::Borrowed(start);
        if !flipped.is_empty() {
            let keeps = |(i, j): &(usize, usize)| !flipped.contains(i) && !flipped.contains(j);
            let start = kept.to_mut();
            start.centroids.retain(|pair, _| keeps(pair));
            if let Some(quad) = &mut start.quad {
                quad.paths.retain(|pair, _| keeps(pair));
            }
        }
        let start = &*kept;
        let end = self.pieces_now(electronic, Some(start), &start.centroids, dt, End::Next)?;
        if self.refuses(end.smallest) {
            return Err(Error::IllConditioned {
                smallest: end.smallest,
            });
        }
        Ok(end)
    }

    /// The step-independent parts at the TBFs' current points, by the mode.
    /// Under quadrature `previous` is the step's start, whose node paths the
    /// end continues; under the centroid, `history` the centroids' last points.
    fn pieces_now<E: Electronic<Carried = C> + Named>(
        &self,
        electronic: &mut E,
        previous: Option<&Pieces<C>>,
        history: &Centroids<C>,
        dt: f64,
        end: End,
    ) -> Result<Pieces<C>, Error> {
        if self.mode == Coupling::Crude {
            return self.crude_pieces(electronic, end);
        }
        pieces(
            &self.tbfs,
            (
                (self.mode, self.elements, self.screen, self.flip),
                self.light.as_ref(),
            ),
            electronic,
            previous,
            history,
            dt,
            end,
        )
    }

    /// Mode `Crude`'s matrices at the TBFs' current points
    /// ([`crude::elements`]): one overlap a pair, named to `electronic` as
    /// the pair's, unless the screen skips it.
    fn crude_pieces<E: Electronic<Carried = C> + Named>(
        &self,
        electronic: &mut E,
        end: End,
    ) -> Result<Pieces<C>, Error> {
        let light = self.light.as_ref();
        let mut dipole = no_dipole(&self.tbfs, light)?;
        for t in &self.tbfs {
            let (i, point) = (t.state(), t.point());
            for k in (0..point.energies.len()).filter(|&k| k != i) {
                assert!(
                    point.coupling(i, k).is_some() || !electronic.derivative_coupled(i, k),
                    "a TBF on {i} stores d_{i}{k}"
                );
            }
        }
        let mut potential = no_potential(&self.tbfs);
        let n = self.tbfs.len();
        let (mut s, mut same, mut sdot, mut cross) = (
            Matrix::zeros(n),
            Matrix::zeros(n),
            Matrix::zeros(n),
            Matrix::zeros(n),
        );
        let mut screened = 0;
        for i in 0..n {
            for j in i..n {
                let (ti, tj) = (&self.tbfs[i], &self.tbfs[j]);
                let (si, sj) = (ti.state(), tj.state());
                let states = 0..ti.signs().len();
                // `O` in the two TBFs' conventions: the bra's row, the ket's column.
                let (row, column): (Vec<f64>, Vec<f64>) = if i == j {
                    let unit = |k| f64::from(k == si);
                    states.map(|k| (unit(k), unit(k))).unzip()
                } else {
                    let chi = Pair::new(ti.gaussian(), tj.gaussian()).overlap();
                    if chi.norm() < self.screen {
                        screened += 1;
                        continue;
                    }
                    electronic.name(Some(Scope::Pair(i, j, end)));
                    let o = electronic.between(ti.carried(), tj.carried());
                    electronic.name(None);
                    let o = o?;
                    let (a, b) = (ti.signs(), tj.signs());
                    states
                        .map(|k| (a[si] * o[si][k] * b[k], a[k] * o[k][sj] * b[sj]))
                        .unzip()
                };
                let [bra, ket] = [ti, tj].map(|t| Expansion {
                    curvature: self.curvature.as_deref(),
                    ..Expansion::of(t)
                });
                let m = ti.masses();
                let e = crude::elements(bra, ket, &row, &column, m, &tj.motion());
                let h = if si == sj { &mut same } else { &mut cross };
                (s[(i, j)], h[(i, j)], sdot[(i, j)]) = (e.s, e.h, e.sdot);
                let chi = Pair::new(ti.gaussian(), tj.gaussian()).overlap();
                if let Some(potential) = &mut potential {
                    let [bra, ket] = [ti, tj].map(|t| {
                        let w = t.point().potential.as_ref();
                        &w.expect("the backend returned what was wanted")[t.state()]
                    });
                    let element = crude::operator(bra, ket, &row, &column, chi);
                    hermitian(potential, (i, j), element);
                }
                if let (Some(dipole), Some(light)) = (&mut dipole, light) {
                    // Each TBF's own row of `μ`, its state's moment in it.
                    let [bra, ket] = [ti, tj].map(|t| {
                        let mu = |k| light.dipole(t.point(), t.state(), k);
                        let row = (0..row.len()).map(|k| mu(k).expect("a TBF's dipoles"));
                        row.collect::<Vec<f64>>()
                    });
                    let element = crude::operator(&bra, &ket, &row, &column, chi);
                    hermitian(dipole, (i, j), element);
                }
                if i != j {
                    // S and H are Hermitian; Ṡ is not.
                    (s[(j, i)], h[(j, i)]) = (e.s.conj(), e.h.conj());
                    let back = crude::elements(ket, bra, &column, &row, m, &ti.motion());
                    sdot[(j, i)] = back.sdot;
                }
            }
        }
        let smallest = smallest_eigenvalue(&s);
        Ok(Pieces {
            s,
            same,
            sdot,
            cross,
            smallest,
            largest_coupling: 0.0,
            quad: None,
            centroids: Centroids::new(),
            screened,
            potential,
            dipole,
        })
    }

    /// Per TBF, the step's `τ̄_IJ` for every pair of states.
    fn step_couplings(&self, dt: f64) -> Vec<Vec<Vec<f64>>> {
        self.tbfs
            .iter()
            .map(|t| {
                let u = t
                    .point()
                    .overlap
                    .as_ref()
                    .expect("a stepped TBF carries its step's overlap");
                (0..u.len())
                    .map(|i| (0..u.len()).map(|j| npi(u, i, j, dt)).collect())
                    .collect()
            })
            .collect()
    }
}

/// `M = S⁻¹ (H − iṠ)` at one end.
fn generator(m: &Matrices) -> Matrix {
    let rhs =
        m.h.combine(Complex64::new(1.0, 0.0), &m.sdot, Complex64::new(0.0, -1.0));
    solve(&m.s, rhs)
}

/// A field over one amplitude step: its elements at the step's two ends as
/// assembled, whatever the mode, and `ε` at each substep's midpoint.
#[derive(Clone, Debug)]
struct Drive {
    ends: [Matrix; 2],
    /// How far the phase of each pair's overlap turns over the step.
    turns: Vec<f64>,
    strengths: Vec<f64>,
}

impl Drive {
    /// Over the step of `dt` from `light`'s time in `substeps`, between two
    /// ends of the same TBFs.
    fn new<C>(light: &Light, ends: [(&Pieces<C>, &[Tbf<C>]); 2], dt: f64, substeps: usize) -> Self {
        let dipole = |(p, _): (&Pieces<C>, _)| {
            p.dipole
                .clone()
                .expect("the dipole's elements, under a field")
        };
        let at = |j| light.time + (j as f64 + 0.5) / substeps as f64 * dt;
        Drive {
            ends: ends.map(dipole),
            turns: turns(ends.map(|(_, tbfs)| tbfs)),
            strengths: (0..substeps).map(|j| light.pulse.at(at(j))).collect(),
        }
    }

    /// The field's part of the generator, `−ε D`, at each substep's midpoint
    /// (`note.md` §9): the ends' elements without the turn of their pair's
    /// overlap, interpolated linearly, and turned as far as the overlap has
    /// by the midpoint. `start` and `end` take a matrix over the TBFs into
    /// the generator's coordinates at each end.
    fn within(
        &self,
        start: impl Fn(Matrix) -> Matrix,
        end: impl Fn(Matrix) -> Matrix,
    ) -> Vec<Matrix> {
        let [d0, d1] = &self.ends;
        // `by` of the step's turn put on `d`'s elements.
        let turned = |d: &Matrix, by: f64| {
            let data = d.data.iter().zip(&self.turns);
            Matrix {
                n: d.n,
                data: data.map(|(x, t)| x * Complex64::cis(by * t)).collect(),
            }
        };
        let n = self.strengths.len() as f64;
        (self.strengths.iter().enumerate())
            .map(|(j, &e)| {
                if e == 0.0 {
                    return Matrix::zeros(d0.n);
                }
                let s = (j as f64 + 0.5) / n;
                let (a, b) = (start(turned(d0, s)), end(turned(d1, s - 1.0)));
                a.combine((-e * (1.0 - s)).into(), &b, (-e * s).into())
            })
            .collect()
    }
}

/// How far the phase of each pair's overlap turns between two ends of the same
/// TBFs, row major and antisymmetric.
fn turns<C>(ends: [&[Tbf<C>]; 2]) -> Vec<f64> {
    let n = ends[0].len();
    let mut turns = vec![0.0; n * n];
    for i in 0..n {
        for j in i + 1..n {
            let [from, to] =
                ends.map(|tbfs| Pair::new(tbfs[i].gaussian(), tbfs[j].gaussian()).phase());
            (turns[i * n + j], turns[j * n + i]) = (to - from, from - to);
        }
    }
    turns
}

/// `c` through the exponentials of `substeps` midpoints of the generator
/// interpolated linearly from `m0` to `m1` over `dt`, a field's part at each
/// midpoint ([`Drive::within`]) added.
fn exponentials(
    m0: &Matrix,
    m1: &Matrix,
    dt: f64,
    substeps: usize,
    mut c: Vec<Complex64>,
    field: Option<&[Matrix]>,
) -> Vec<Complex64> {
    let n = substeps as f64;
    let h = dt / n;
    for j in 0..substeps {
        let s = (j as f64 + 0.5) / n;
        let mut a = m0.combine(
            Complex64::new(0.0, -(h * (1.0 - s))),
            m1,
            Complex64::new(0.0, -(h * s)),
        );
        if let Some(field) = field {
            let one = Complex64::new(1.0, 0.0);
            a = a.combine(one, &field[j], Complex64::new(0.0, -h));
        }
        c = expm(&a).apply(&c);
    }
    c
}

/// `S`'s square root and inverse square root on the span of its
/// eigenvectors above the cut, both zero on the rest, whose dimension is
/// `rank`.
struct Frame {
    root: Matrix,
    inverse: Matrix,
    rank: usize,
}

impl Frame {
    fn new(spectrum: &Spectrum, cut: f64) -> Self {
        let above = |x: f64| x > cut;
        Frame {
            root: spectrum.function(|x| if above(x) { x.sqrt() } else { 0.0 }),
            inverse: spectrum.function(|x| if above(x) { 1.0 / x.sqrt() } else { 0.0 }),
            rank: spectrum.count(above),
        }
    }

    /// `X (H − (i/2)(Ṡ − Ṡ†)) X`, `X` the inverse root: Hermitian, the
    /// generator in these coordinates carried along by [`orthonormal`]'s `T`.
    fn generator(&self, m: &Matrices) -> Matrix {
        let half = Complex64::new(0.0, -0.5);
        let turning = m.sdot.combine(half, &m.sdot.adjoint(), -half);
        self.within(&add(&m.h, &turning, 1.0))
    }

    /// `X h X` of a Hermitian `h`, its Hermitian part.
    fn within(&self, h: &Matrix) -> Matrix {
        let half = Complex64::new(0.5, 0.0);
        let g = self.inverse.mul(h).mul(&self.inverse);
        g.combine(half, &g.adjoint(), half)
    }
}

/// Below this singular value of the ends' `½ (X_1 S_0^{1/2} + S_1^{1/2} X_0)`
/// a direction is not carried from one to the other. Without a cut each is
/// `½ (σ + 1/σ) ≥ 1`; a direction dropped at one end alone has 0.
const CARRIED: f64 = 0.5;

/// The step of [`Propagator::Orthonormal`] on `c` between the two ends'
/// matrices, `S` and `H` any Hermitian matrices, `Ṡ` with `dS/dt = Ṡ + Ṡ†`
/// (`experimental/aims/note.md`, "Propagator").
///
/// The coordinates are `b = S^{1/2} c` at each end, and `T`, the unitary
/// factor of the ends' `½ (X_1 S_0^{1/2} + S_1^{1/2} X_0)`, carries them from
/// the start's to the end's without turning them. The end's Hermitian
/// generator brought back by `T` is what is interpolated with the start's.
/// Where the cut drops directions `T` is a partial isometry, and the part of
/// `b` it does not carry is lost.
///
/// The third of `ends` is the last step's end where that is this one's start,
/// and becomes this one's.
fn orthonormal(
    (start, end, known): (&Matrices, &Matrices, &mut Option<Arc<Known>>),
    cut: f64,
    dt: f64,
    substeps: usize,
    c: &[Complex64],
    drive: Option<&Drive>,
) -> (Vec<Complex64>, Projection) {
    let norm = |v: &[Complex64]| v.iter().map(|x| x.norm_sqr()).sum::<f64>();
    let half = Complex64::new(0.5, 0.0);
    let begun = Known::of(known.take(), &start.s);
    let at_start = &begun.spectrum;
    let f0 = Frame::new(at_start, cut);
    let f1 = Frame::new(&known.insert(Known::of(None, &end.s)).spectrum, cut);
    let mut b = f0.root.apply(c);
    // What a TBF added since the last step, or the first basis, puts under the cut.
    let mut lost = if f0.rank < c.len() {
        let under = at_start.function(|x| if x > cut { 0.0 } else { x.max(0.0).sqrt() });
        norm(&under.apply(c))
    } else {
        0.0
    };

    let m = f1
        .inverse
        .mul(&f0.root)
        .combine(half, &f1.root.mul(&f0.inverse), half);
    let squares = Spectrum::new(&m.adjoint().mul(&m));
    let carried = |x: f64| x > CARRIED * CARRIED;
    let t = m.mul(&squares.function(|x| if carried(x) { 1.0 / x.sqrt() } else { 0.0 }));
    let back = t.adjoint();
    let rank = squares.count(carried);

    let mut g0 = f0.generator(start);
    let g1 = back.mul(&f1.generator(end)).mul(&t);
    let mut field =
        drive.map(|d| d.within(|d0| f0.within(&d0), |d1| back.mul(&f1.within(&d1)).mul(&t)));
    if rank < f0.rank {
        let kept = back.mul(&t);
        g0 = kept.mul(&g0).mul(&kept);
        for element in field.iter_mut().flatten() {
            *element = kept.mul(element).mul(&kept);
        }
        let whole = b;
        b = kept.apply(&whole);
        let dropped: Vec<_> = whole.iter().zip(&b).map(|(x, y)| x - y).collect();
        lost += norm(&dropped);
    }
    let b = exponentials(&g0, &g1, dt, substeps, b, field.as_deref());
    let projected = Projection {
        directions: c.len() - rank,
        norm: lost,
    };
    (f1.inverse.apply(&t.apply(&b)), projected)
}

impl Step {
    /// The step's share of the leading-order bound on the drift of `c†Sc`
    /// under [`Propagator::Midpoint`]
    /// (`note.md` §8), and its `M_n` for the next step's call. The midpoint
    /// exponential misses Magnus's `(Δt²/12)[M_n, M_{n+1}]`, `n²` times less
    /// over `n` substeps (each misses `(Δt/n)²/12` of the commutator of its
    /// ends, `[M_n, M_{n+1}]/n`) and, given the
    /// previous step's `M_{n−1}` as `previous`, the trapezoid's
    /// `(Δt/12)(M_{n+1} − 2M_n + M_{n−1})`, which no substep reduces (the
    /// interpolant is linear); an error `δc` moves `c†Sc` by at
    /// most `2 ‖S‖ ‖c‖ ‖δc‖`, each norm bounded by the 1-norm. `c2` is `Σ|c_i|²`
    /// before the step. Pass no `previous` across a change of the basis. A
    /// field counts at the steps' ends, so a carrier the steps do not resolve
    /// is not bounded.
    pub fn drift_bound(&self, previous: Option<&Matrix>, c2: f64, dt: f64) -> (f64, Matrix) {
        let (m0, m1) = (generator(&self.start), generator(&self.end));
        let one = Complex64::new(1.0, 0.0);
        let commutator = m0.mul(&m1).combine(one, &m1.mul(&m0), -one);
        let n = self.substeps as f64;
        let mut local = dt * dt / (12.0 * n * n) * commutator.norm1();
        if let Some(p) = previous.filter(|p| p.dim() == m0.dim()) {
            let curvature = m1
                .combine(one, &m0, Complex64::new(-2.0, 0.0))
                .combine(one, p, one);
            local += dt / 12.0 * curvature.norm1();
        }
        (2.0 * self.end.s.norm1() * c2 * local, m0)
    }
}

/// [`pieces`] and [`quadrature_pieces`] are not called in mode `Crude`.
fn crude_elsewhere() -> ! {
    unreachable!("mode Crude is assembled by Basis::crude_pieces")
}

/// The step-independent parts of `S`, `H` and `Ṡ` at the TBFs' current
/// points, by `((mode, elements, screen, flip), light)`; under quadrature,
/// `previous` is the step's start, whose node paths the end continues.
///
/// Under the centroid each evaluated pair's call starts from its centroid's
/// history (`history`, its last point) or, for a pair with none, from its
/// bra's point, the lower index's (#5190); its states' signs continue that
/// history's by the overlap's diagonal ([`ROOT_FLIP`]) or are the bra's by
/// it ([`CENTROID_SIGN`]). A pair whose history is at this very centroid
/// (the step's start rebuilt after [`Basis::add`]) takes its value there
/// and makes no call.
///
/// The pairs' calls are one batch, made before any element.
///
/// Under [`Elements::Centres`] no pair makes a call: each element comes
/// from its two TBFs' own points ([`centres_coupling`]).
fn pieces<C: Clone, E: Electronic<Carried = C> + Named>(
    tbfs: &[Tbf<C>],
    ((mode, elements, screen, flip), light): ((Coupling, Elements, f64, Flip), Option<&Light>),
    electronic: &mut E,
    previous: Option<&Pieces<C>>,
    history: &Centroids<C>,
    dt: f64,
    end: End,
) -> Result<Pieces<C>, Error> {
    if let Elements::Quadrature(n) = elements {
        return quadrature_pieces(tbfs, (mode, flip, light), n, electronic, previous, dt);
    }
    let n = tbfs.len();
    let m = tbfs[0].masses();
    let (mut s, mut same, mut sdot, mut cross) = (
        Matrix::zeros(n),
        Matrix::zeros(n),
        Matrix::zeros(n),
        Matrix::zeros(n),
    );
    let mut largest_coupling = 0.0_f64;
    let mut centroids = Centroids::new();
    let mut screened = 0;
    let centres = elements == Elements::Centres;
    let mut potential = no_potential(tbfs);
    let mut dipole = no_dipole(tbfs, light)?;
    let derivative = |electronic: &E, i: usize, j: usize| {
        i != j && mode == Coupling::Vector && electronic.derivative_coupled(i, j)
    };
    let coupled = potential.is_some() || light.is_some();
    let mut calls = Vec::with_capacity(n * (n + 1) / 2);
    for i in 0..n {
        for j in i..n {
            let (ti, tj) = (&tbfs[i], &tbfs[j]);
            let (si, sj) = (ti.state(), tj.state());
            let d = derivative(electronic, si, sj);
            let asks = !centres && i != j && (si == sj || d || coupled);
            let pair = Pair::new(ti.gaussian(), tj.gaussian());
            let skip = asks && pair.overlap().norm() < screen;
            screened += usize::from(skip);
            calls.push(if asks && !skip {
                let want = if si == sj {
                    energy_want(light)
                } else {
                    pair_want((si, sj), d, light)
                };
                Call::at(pair.centroid(), want, history.get(&(i, j)), ti, flip)
            } else {
                Call::None
            });
        }
    }
    let pairs = (0..n).flat_map(|i| (i..n).map(move |j| (i, j)));
    let asked: Vec<_> = (pairs.zip(&calls))
        .filter_map(|((i, j), call)| Some((Scope::Pair(i, j, end), call.request()?)))
        .collect();
    let mut made = if asked.is_empty() {
        vec![]
    } else {
        electronic.evaluate_named(&asked)
    }
    .into_iter();
    let mut calls = calls.into_iter();
    for i in 0..n {
        for j in i..n {
            let (ti, tj) = (&tbfs[i], &tbfs[j]);
            let (si, sj) = (ti.state(), tj.state());
            let call = calls.next().expect("a call or none for each pair");
            let orders: &[(usize, usize)] = if i == j { &[(i, i)] } else { &[(i, j), (j, i)] };
            if si == sj {
                // §5: on the diagonal the centroid is the TBF's own centre.
                let (energy, mu) = match call {
                    Call::None if i == j => (ti.potential(), centres_dipole(light, ti, tj)),
                    Call::None => (
                        0.5 * (ti.potential() + tj.potential()),
                        centres_dipole(light, ti, tj),
                    ),
                    Call::Kept(here) => {
                        centroids.insert((i, j), here.clone());
                        (here.value[0], here.dipole)
                    }
                    Call::Evaluate { centroid, from, .. } => {
                        let (point, carried) = made.next().expect(ANSWERED)?;
                        let energy = point.energies[si];
                        let mu = light.and_then(|l| l.dipole(&point, si, si));
                        centroids.insert(
                            (i, j),
                            Centroid {
                                geometry: centroid,
                                carried,
                                signs: from.signs.to_vec(),
                                value: vec![energy],
                                potential: None,
                                dipole: mu,
                            },
                        );
                        (energy, mu)
                    }
                };
                for &(a, b) in orders {
                    let pair = Pair::new(tbfs[a].gaussian(), tbfs[b].gaussian());
                    s[(a, b)] = pair.overlap();
                    same[(a, b)] = pair.kinetic(m) + energy * pair.overlap();
                    sdot[(a, b)] = pair.time_derivative(&tbfs[b].motion());
                }
                place(&mut dipole, (i, j), mu, s[(i, j)]);
                continue;
            }
            let at = match call {
                Call::None => None,
                Call::Kept(here) => Some(here.clone()),
                Call::Evaluate {
                    centroid,
                    want,
                    from,
                } => {
                    let made = made.next().expect(ANSWERED)?;
                    let at = signed_centroid((si, sj), from, centroid, (&want, light), made);
                    Some(at.map_err(|e| e.at((i, j)))?)
                }
            };
            // `d_IJ`, empty where the pair takes none, `W_IJ` and `μ_IJ`.
            let (d, w, mu) = match at {
                None => (
                    if centres && derivative(electronic, si, sj) {
                        centres_coupling(ti, tj)
                    } else {
                        vec![]
                    },
                    centres_potential(ti, tj),
                    centres_dipole(light, ti, tj),
                ),
                Some(at) => {
                    let of = (at.value.clone(), at.potential, at.dipole);
                    centroids.insert((i, j), at);
                    of
                }
            };
            let overlap = Pair::new(ti.gaussian(), tj.gaussian()).overlap();
            place(&mut potential, (i, j), w, overlap);
            place(&mut dipole, (i, j), mu, overlap);
            match mode {
                Coupling::Vector if d.is_empty() => {}
                Coupling::Vector => {
                    largest_coupling =
                        largest_coupling.max(d.iter().map(|x| x * x).sum::<f64>().sqrt());
                    for (&(a, b), sign) in orders.iter().zip([1.0, -1.0]) {
                        // d_JI = −d_IJ for the other triangle.
                        let pair = Pair::new(tbfs[a].gaussian(), tbfs[b].gaussian());
                        let dw: Complex64 = d
                            .iter()
                            .zip(pair.gradient())
                            .zip(m)
                            .map(|((x, g), m)| sign * x * g / m)
                            .sum();
                        cross[(a, b)] = -dw;
                    }
                }
                Coupling::Crude => crude_elsewhere(),
                Coupling::Overlap => {
                    for &(a, b) in orders {
                        cross[(a, b)] = Pair::new(tbfs[a].gaussian(), tbfs[b].gaussian()).overlap();
                    }
                }
            }
        }
    }
    let smallest = smallest_eigenvalue(&s);
    Ok(Pieces {
        s,
        same,
        sdot,
        cross,
        smallest,
        largest_coupling,
        quad: None,
        centroids,
        screened,
        potential,
        dipole,
    })
}

/// `½ (d_IJ(R_i) + d_IJ(R_j))`, I = `bra`'s state and J = `ket`'s, each
/// `d` its TBF's own in its TBF's convention: the ket stores `d_JI = −d_IJ`.
///
/// # Panics
///
/// If either TBF does not store its coupling to the other's state, as
/// [`crate::run::couplings`] has it store in mode [`Coupling::Vector`].
fn centres_coupling<C>(bra: &Tbf<C>, ket: &Tbf<C>) -> Vec<f64> {
    let (i, j) = (bra.state(), ket.state());
    let stored = |t: &Tbf<C>, a, b| {
        t.point()
            .coupling(a, b)
            .unwrap_or_else(|| panic!("a TBF on {a} stores d_{a}{b}"))
            .to_vec()
    };
    stored(bra, i, j)
        .iter()
        .zip(stored(ket, j, i))
        .map(|(x, y)| 0.5 * (x - y))
        .collect()
}

/// A centroid refusal before the pair is known.
enum CentroidError {
    Electronic(electronic::Error),
    Sign { state: usize, overlap: f64 },
}

impl CentroidError {
    fn at(self, pair: (usize, usize)) -> Error {
        match self {
            CentroidError::Electronic(e) => Error::Electronic(e),
            CentroidError::Sign { state, overlap } => Error::CentroidSign {
                pair,
                state,
                overlap,
            },
        }
    }
}

/// The point a centroid's call starts from and is sign-fixed against.
#[derive(Clone, Copy)]
struct Reference<'a, C> {
    carried: &'a C,
    /// The signs mapping `carried`'s states onto the bra's convention.
    signs: &'a [f64],
    /// The least `|O_KK|` taken as a sign.
    threshold: f64,
    /// Whether a state that went whole into another is continued by it.
    flip: Flip,
}

impl<'a, C> Reference<'a, C> {
    /// The bra's own point, at [`CENTROID_SIGN`] (`note.md` §6).
    fn bra(bra: &'a Tbf<C>, flip: Flip) -> Self {
        Reference {
            carried: bra.carried(),
            signs: bra.signs(),
            threshold: CENTROID_SIGN,
            flip,
        }
    }
}

/// What a pair's elements ask at its centroid.
enum Call<'a, C> {
    /// Nothing: they need no centroid, or the screen skips it.
    None,
    /// Nothing new: the pair's history is at this very centroid.
    Kept(&'a Centroid<C>),
    /// An evaluation for `want`, from `from`.
    Evaluate {
        centroid: Vec<f64>,
        want: Want,
        from: Reference<'a, C>,
    },
}

impl<'a, C> Call<'a, C> {
    /// The call for `want` at `centroid` of a pair of `bra`'s, whose history is `kept`.
    fn at(
        centroid: Vec<f64>,
        want: Want,
        kept: Option<&'a Centroid<C>>,
        bra: &'a Tbf<C>,
        flip: Flip,
    ) -> Self {
        let from = match kept {
            Some(here) if here.geometry == centroid => return Call::Kept(here),
            Some(c) => Reference {
                carried: &c.carried,
                signs: &c.signs,
                threshold: ROOT_FLIP,
                flip,
            },
            None => Reference::bra(bra, flip),
        };
        Call::Evaluate {
            centroid,
            want,
            from,
        }
    }

    /// The evaluation, if one is to be made.
    fn request(&self) -> Option<Request<'_, C>> {
        match self {
            Call::Evaluate {
                centroid,
                want,
                from,
            } => Some(Request {
                geometry: centroid,
                want,
                carried: Some(from.carried),
            }),
            _ => None,
        }
    }
}

/// What a pair on states I and J takes at its centroid, by its own evaluation,
/// which carries `from`'s `Carried`: `d_IJ`, if `derivative`, `W_IJ`, if the
/// backend has one, and `μ_IJ` along `light`; as [`signed_centroid`].
fn centroid_coupling<C, E: Electronic<Carried = C>>(
    pair: (usize, usize),
    from: Reference<'_, C>,
    centroid: &[f64],
    (derivative, light): (bool, Option<&Light>),
    electronic: &mut E,
) -> Result<Centroid<C>, CentroidError> {
    let want = pair_want(pair, derivative, light);
    let made = electronic
        .evaluate(centroid, &want, Some(from.carried))
        .map_err(CentroidError::Electronic)?;
    signed_centroid(pair, from, centroid.to_vec(), (&want, light), made)
}

/// The centroid of a pair on states I and J from its evaluation `made` for
/// `want` ([`pair_want`]) against `from`'s `Carried`: `d_IJ(R_c)`,
/// `W_IJ(R_c)` and `μ_IJ(R_c)` along `light` in the bra's convention
/// (`note.md` §6), with the centroid's `Carried` and signs. The centroid's
/// state K is `s_K sign(O_KK)` times the backend's, `s` `from`'s signs; states
/// I and J must overlap `from`'s by its threshold. Under [`Flip::Follow`] a
/// state that went whole into another between the two points is the other
/// here, `O_KL` for `O_KK`.
fn signed_centroid<C>(
    (i, j): (usize, usize),
    from: Reference<'_, C>,
    geometry: Vec<f64>,
    (want, light): (&Want, Option<&Light>),
    (mut point, carried): (Point, C),
) -> Result<Centroid<C>, CentroidError> {
    let o = point
        .overlap
        .take()
        .expect("the backend returned the wanted overlap");
    let pair = match from.flip {
        Flip::Refuse => None,
        Flip::Follow => [i, j].iter().find_map(|&k| Some((k, exchanged(&o, k)?))),
    };
    for k in [i, j] {
        let x = o[relabel(k, pair)][k];
        if x.abs() < from.threshold {
            return Err(CentroidError::Sign {
                state: k,
                overlap: x,
            });
        }
    }
    let signs: Vec<f64> = (0..o.len())
        .map(|k| (relabel(k, pair), k))
        .map(|(l, k)| from.signs[l] * o[l][k].signum())
        .collect();
    point.sign(&signs);
    let value = if want.couplings.contains(&(i, j)) {
        point
            .coupling(i, j)
            .expect("the backend returned the wanted coupling")
            .to_vec()
    } else {
        vec![]
    };
    Ok(Centroid {
        geometry,
        carried,
        signs,
        value,
        dipole: light.and_then(|l| l.dipole(&point, i, j)),
        potential: point.potential.map(|w| w[i][j]),
    })
}

/// What a pair on states I ≠ J asks at a point: `d_IJ` if `derivative`, the
/// potential if the backend has one, the dipoles under a field, and the
/// overlap that fixes its signs.
fn pair_want(pair: (usize, usize), derivative: bool, light: Option<&Light>) -> Want {
    Want {
        gradients: vec![],
        couplings: if derivative { vec![pair] } else { vec![] },
        overlap: true,
        potential: true,
        dipoles: light.is_some(),
    }
}

/// What a pair on one state asks: its energy, and its dipole under a field.
fn energy_want(light: Option<&Light>) -> Want {
    Want {
        dipoles: light.is_some(),
        ..Want::default()
    }
}

/// The potential's elements before any is taken: zero, or none if the
/// backend has no potential, as the TBFs' own points tell.
fn no_potential<C>(tbfs: &[Tbf<C>]) -> Option<Matrix> {
    let has = tbfs.iter().any(|t| t.point().potential.is_some());
    has.then(|| Matrix::zeros(tbfs.len()))
}

/// The dipole's elements before any is taken, none without a field; refused
/// if a TBF's point has no dipole along the field.
fn no_dipole<C>(tbfs: &[Tbf<C>], light: Option<&Light>) -> Result<Option<Matrix>, Error> {
    let Some(light) = light else { return Ok(None) };
    match tbfs.iter().find_map(|t| light.missing(t.point())) {
        Some(component) => Err(Error::NoDipole { component }),
        None => Ok(Some(Matrix::zeros(tbfs.len()))),
    }
}

/// The pair's zeroth-order element of `h`, if there is one: `value`, which
/// the backend was asked for, times the pair's `overlap`.
fn place(h: &mut Option<Matrix>, key: (usize, usize), value: Option<f64>, overlap: Complex64) {
    if let Some(h) = h {
        hermitian(
            h,
            key,
            value.expect("the backend returned what was wanted") * overlap,
        );
    }
}

/// `h_ij = element` and `h_ji` its conjugate.
fn hermitian(h: &mut Matrix, (i, j): (usize, usize), element: Complex64) {
    h[(i, j)] = element;
    h[(j, i)] = element.conj();
}

/// `½ (W_IJ(R_i) + W_IJ(R_j))`, I = `bra`'s state and J = `ket`'s, each `W`
/// its TBF's own in its TBF's convention, if the backend has one.
fn centres_potential<C>(bra: &Tbf<C>, ket: &Tbf<C>) -> Option<f64> {
    let (i, j) = (bra.state(), ket.state());
    let [a, b] = [bra, ket].map(|t| t.point().potential.as_ref().map(|w| w[i][j]));
    Some(0.5 * (a? + b?))
}

/// [`centres_potential`] of the dipole along `light`, if there is one; of a
/// TBF with itself its own.
fn centres_dipole<C>(light: Option<&Light>, bra: &Tbf<C>, ket: &Tbf<C>) -> Option<f64> {
    let (i, j) = (bra.state(), ket.state());
    let [a, b] = [bra, ket].map(|t| light?.dipole(t.point(), i, j));
    Some(0.5 * (a? + b?))
}

/// Nodes evaluated in the bra's convention: each node's point re-signed
/// (its couplings, potential and dipoles by `σ_I σ_J`), its carried state and its signs `σ`.
struct Evaluated<C> {
    points: Vec<Point>,
    /// Whether every node's sign was fixed; if not, only the energies stand.
    signed: bool,
    path: Path<C>,
    /// Along a continued path: each node's sign-fixed step overlap `U`.
    steps: Option<Vec<Vec<Vec<f64>>>>,
}

/// Evaluates `nodes` for `want` (which asks for the overlap). With no
/// `previous` path the signs are fixed by a chain from `bra` (`note.md` §5,
/// #5009): node 0, the centroid, against the bra's carried state as the
/// centroid's call is ([`CENTROID_SIGN`]), each other node against its parent
/// node, one rule step nearer ([`ROOT_FLIP`]). Given the step's start as
/// `previous` (at the same node counts), each node is evaluated against its
/// own carried state there, continuing its path, and its step overlap is
/// returned. A sign past its threshold leaves the nodes unsigned, not guessed.
fn evaluate_nodes<C: Clone, E: Electronic<Carried = C>>(
    electronic: &mut E,
    bra: &Tbf<C>,
    nodes: &Nodes,
    want: &Want,
    previous: Option<&Path<C>>,
) -> Result<Evaluated<C>, electronic::Error> {
    let count = nodes.points.len();
    let previous = previous.filter(|p| p.counts == nodes.counts);
    let mut points = Vec::with_capacity(count);
    let mut carried: Vec<C> = Vec::with_capacity(count);
    let mut signs: Vec<Vec<f64>> = Vec::with_capacity(count);
    let mut steps = previous.map(|_| Vec::with_capacity(count));
    let mut signed = true;
    let bra_signs = bra.signs().to_vec();
    for k in 0..count {
        let (against, base, threshold) = match previous {
            Some(p) => (&p.carried[k], &p.signs[k], ROOT_FLIP),
            None if k == 0 => (bra.carried(), &bra_signs, CENTROID_SIGN),
            None => (
                &carried[nodes.parent[k]],
                &signs[nodes.parent[k]],
                ROOT_FLIP,
            ),
        };
        let (mut point, c) = electronic.evaluate(&nodes.points[k], want, Some(against))?;
        let o = point
            .overlap
            .take()
            .expect("the backend returned the wanted overlap");
        signed &= (0..o.len()).all(|i| o[i][i].abs() >= threshold);
        let sigma: Vec<f64> = (0..o.len()).map(|i| base[i] * o[i][i].signum()).collect();
        if let Some(steps) = steps.as_mut() {
            let u: Vec<Vec<f64>> = o
                .iter()
                .zip(base)
                .map(|(row, bi)| row.iter().zip(&sigma).map(|(x, sj)| bi * x * sj).collect())
                .collect();
            steps.push(u);
        }
        point.sign(&sigma);
        points.push(point);
        carried.push(c);
        signs.push(sigma);
    }
    Ok(Evaluated {
        points,
        signed,
        path: Path {
            counts: nodes.counts.clone(),
            carried,
            signs,
        },
        steps,
    })
}

/// `Σ_k weights[k] f(points[k])`.
fn integrate(
    weights: &[Complex64],
    points: &[Point],
    f: impl Fn(&Point) -> Complex64,
) -> Complex64 {
    weights.iter().zip(points).map(|(w, p)| w * f(p)).sum()
}

/// [`pieces`] under [`Elements::Quadrature`] with at least `n` nodes a coordinate.
fn quadrature_pieces<C: Clone, E: Electronic<Carried = C>>(
    tbfs: &[Tbf<C>],
    (mode, flip, light): (Coupling, Flip, Option<&Light>),
    n: usize,
    electronic: &mut E,
    previous: Option<&Pieces<C>>,
    dt: f64,
) -> Result<Pieces<C>, Error> {
    let count = tbfs.len();
    let m = tbfs[0].masses();
    let states = tbfs[0].point().energies.len();
    let (mut s, mut same, mut sdot, mut cross) = (
        Matrix::zeros(count),
        Matrix::zeros(count),
        Matrix::zeros(count),
        Matrix::zeros(count),
    );
    let mut quad = Quad {
        paths: HashMap::new(),
        weights: HashMap::new(),
        tau: HashMap::new(),
        averaged: vec![vec![None; states]; count],
        fallbacks: 0,
        unsigned: 0,
    };
    let previous_path = |key: &(usize, usize)| {
        previous
            .and_then(|p| p.quad.as_ref())
            .and_then(|q| q.paths.get(key))
    };
    let mut largest_coupling = 0.0_f64;
    let mut potential = no_potential(tbfs);
    let mut dipole = no_dipole(tbfs, light)?;

    // Each TBF's own density: its potential and its averaged coupling.
    for (i, t) in tbfs.iter().enumerate() {
        let st = t.state();
        let g = t.gaussian();
        let nodes = quadrature::nodes(g, g, n).expect("a TBF's own density has ΔP = 0");
        // The states whose coupling to `st` the mode takes from `d` or `τ̄`.
        let others: Vec<usize> = (0..states)
            .filter(|&j| j != st && electronic.derivative_coupled(st, j))
            .collect();
        let want = Want {
            gradients: vec![],
            couplings: match mode {
                Coupling::Vector => others.iter().map(|&j| (st, j)).collect(),
                Coupling::Crude => crude_elsewhere(),
                Coupling::Overlap => vec![],
            },
            overlap: true,
            potential: false,
            dipoles: light.is_some(),
        };
        let key = (i, i);
        // Mode `Vector` fixes every node's sign from the TBF afresh; mode
        // `Overlap` follows each node's path, whose step overlap it needs.
        let continued = match mode {
            Coupling::Vector => None,
            Coupling::Crude => crude_elsewhere(),
            Coupling::Overlap => previous_path(&key),
        };
        let evaluated = evaluate_nodes(electronic, t, &nodes, &want, continued)?;
        let energy = integrate(&nodes.weights, &evaluated.points, |p| p.energies[st].into());
        let mu = |p: &Point| light?.dipole(p, st, st);
        node_element(&mut dipole, key, &nodes, &evaluated.points, mu);
        if evaluated.signed {
            for &j in &others {
                quad.averaged[i][j] = match mode {
                    Coupling::Vector => {
                        let v = integrate(&nodes.weights, &evaluated.points, |p| {
                            let d = p.coupling(st, j).expect("the wanted coupling");
                            d.iter()
                                .zip(&g.momentum)
                                .zip(m)
                                .map(|((d, p), m)| d * p / m)
                                .sum::<f64>()
                                .into()
                        });
                        Some(v.norm())
                    }
                    Coupling::Crude => crude_elsewhere(),
                    Coupling::Overlap => evaluated.steps.as_ref().map(|u| {
                        nodes
                            .weights
                            .iter()
                            .zip(u)
                            .map(|(w, u)| w * npi(u, st, j, dt))
                            .sum::<Complex64>()
                            .norm()
                    }),
                };
            }
            quad.paths.insert(key, evaluated.path);
        } else {
            quad.unsigned += 1;
        }
        let pair = Pair::new(g, g);
        s[(i, i)] = pair.overlap();
        same[(i, i)] = pair.kinetic(m) + energy;
        sdot[(i, i)] = pair.time_derivative(&t.motion());
    }

    for i in 0..count {
        for j in i + 1..count {
            let (ti, tj) = (&tbfs[i], &tbfs[j]);
            let (si, sj) = (ti.state(), tj.state());
            let (gi, gj) = (ti.gaussian(), tj.gaussian());
            let overlap = Pair::new(gi, gj).overlap();
            let nodes = if overlap.norm() >= SCREEN {
                let nodes = quadrature::nodes(gi, gj, n);
                quad.fallbacks += usize::from(nodes.is_none());
                nodes
            } else {
                None
            };
            let key = (i, j);
            if si == sj {
                let want = energy_want(light);
                let mut at = |r: &[f64]| Ok(electronic.evaluate(r, &want, None)?.0);
                let mu = |p: &Point| light?.dipole(p, si, si);
                let energy = match &nodes {
                    Some(nodes) => {
                        let points = nodes.points.iter().map(|r| at(r));
                        let points = points.collect::<Result<Vec<Point>, electronic::Error>>()?;
                        node_element(&mut dipole, key, nodes, &points, mu);
                        integrate(&nodes.weights, &points, |p| p.energies[si].into())
                    }
                    None => {
                        let point = at(&Pair::new(gi, gj).centroid())?;
                        place(&mut dipole, key, mu(&point), overlap);
                        overlap * point.energies[si]
                    }
                };
                for (a, b, e) in [(i, j, energy), (j, i, energy.conj())] {
                    let pair = Pair::new(tbfs[a].gaussian(), tbfs[b].gaussian());
                    s[(a, b)] = pair.overlap();
                    same[(a, b)] = pair.kinetic(m) + e;
                    sdot[(a, b)] = pair.time_derivative(&tbfs[b].motion());
                }
                continue;
            }
            let derivative = mode == Coupling::Vector && electronic.derivative_coupled(si, sj);
            let mut by_nodes = false;
            let mut elements_done = false;
            // The potential's element and the dipole's, over signed nodes.
            let mut elements = |nodes: &Nodes, points: &[Point]| {
                let w = |p: &Point| Some(p.potential.as_ref()?[si][sj]);
                node_element(&mut potential, key, nodes, points, w);
                let mu = |p: &Point| light?.dipole(p, si, sj);
                node_element(&mut dipole, key, nodes, points, mu);
            };
            if let Some(nodes) = &nodes {
                match mode {
                    Coupling::Vector => {
                        let want = pair_want((si, sj), derivative, light);
                        let evaluated = evaluate_nodes(electronic, ti, nodes, &want, None)?;
                        by_nodes = evaluated.signed;
                        if evaluated.signed {
                            elements(nodes, &evaluated.points);
                        }
                        if evaluated.signed && derivative {
                            // −Σ_k (1/m_k) ⟨χ_i| d_k ∂_k + ½∂_k d_k |χ_j⟩, the
                            // Hermitian form: Σ_k d_k(r) ½[(∂_k χ_j)/χ_j −
                            // conj((∂_k χ_i)/χ_i)] / m_k, each k's node sum
                            // divided by its mass.
                            let mut hk = vec![Complex64::new(0.0, 0.0); m.len()];
                            for ((w, r), p) in nodes
                                .weights
                                .iter()
                                .zip(&nodes.points)
                                .zip(&evaluated.points)
                            {
                                let d = p.coupling(si, sj).expect("the wanted coupling");
                                largest_coupling = largest_coupling
                                    .max(d.iter().map(|x| x * x).sum::<f64>().sqrt());
                                for (k, sum) in hk.iter_mut().enumerate() {
                                    let (a, b) = (gi.width[k], gj.width[k]);
                                    let half = 0.5
                                        * Complex64::new(
                                            -2.0 * b * (r[k] - gj.centre[k])
                                                + 2.0 * a * (r[k] - gi.centre[k]),
                                            gi.momentum[k] + gj.momentum[k],
                                        );
                                    *sum += w * (d[k] * half);
                                }
                            }
                            let h: Complex64 = hk.iter().zip(m).map(|(h, m)| h / m).sum();
                            cross[(i, j)] = -h;
                            cross[(j, i)] = -h.conj();
                        }
                    }
                    Coupling::Crude => crude_elsewhere(),
                    Coupling::Overlap => {
                        let want = pair_want((si, sj), false, light);
                        let evaluated =
                            evaluate_nodes(electronic, ti, nodes, &want, previous_path(&key))?;
                        quad.unsigned += usize::from(!evaluated.signed);
                        if evaluated.signed {
                            elements(nodes, &evaluated.points);
                            elements_done = true;
                            if let Some(u) = &evaluated.steps {
                                quad.tau
                                    .insert(key, u.iter().map(|u| npi(u, si, sj, dt)).collect());
                            }
                            quad.paths.insert(key, evaluated.path);
                            quad.weights.insert(key, nodes.weights.clone());
                        }
                        // Without the step's node path, the step form below stands.
                    }
                }
                quad.unsigned += usize::from(mode == Coupling::Vector && !by_nodes);
            }
            if by_nodes {
                continue;
            }
            // No node: the centroid's `d_IJ`, `W_IJ` and `μ_IJ`.
            let mut d = vec![];
            let wanted = potential.is_some() || light.is_some();
            if derivative || (wanted && !elements_done) {
                let (from, centroid) = (Reference::bra(ti, flip), Pair::new(gi, gj).centroid());
                let asked = (derivative, light);
                let made = centroid_coupling((si, sj), from, &centroid, asked, electronic)
                    .map_err(|e| e.at(key))?;
                place(&mut potential, key, made.potential, overlap);
                place(&mut dipole, key, made.dipole, overlap);
                d = made.value;
            }
            match mode {
                Coupling::Vector if d.is_empty() => {}
                Coupling::Vector => {
                    largest_coupling =
                        largest_coupling.max(d.iter().map(|x| x * x).sum::<f64>().sqrt());
                    for (&(a, b), sign) in [(i, j), (j, i)].iter().zip([1.0, -1.0]) {
                        let pair = Pair::new(tbfs[a].gaussian(), tbfs[b].gaussian());
                        let dw: Complex64 = d
                            .iter()
                            .zip(pair.gradient())
                            .zip(m)
                            .map(|((x, g), m)| sign * x * g / m)
                            .sum();
                        cross[(a, b)] = -dw;
                    }
                }
                Coupling::Crude => crude_elsewhere(),
                Coupling::Overlap => {
                    for (a, b) in [(i, j), (j, i)] {
                        cross[(a, b)] = Pair::new(tbfs[a].gaussian(), tbfs[b].gaussian()).overlap();
                    }
                }
            }
        }
    }
    let smallest = smallest_eigenvalue(&s);
    Ok(Pieces {
        s,
        same,
        sdot,
        cross,
        smallest,
        largest_coupling,
        quad: Some(quad),
        centroids: Centroids::new(),
        screened: 0,
        potential,
        dipole,
    })
}

/// The pair's element of `h`, if there is one: `Σ_k W_k f(r_k)` over its
/// nodes, all signed, of what the backend was asked for.
fn node_element(
    h: &mut Option<Matrix>,
    key: (usize, usize),
    nodes: &Nodes,
    points: &[Point],
    f: impl Fn(&Point) -> Option<f64>,
) {
    if let Some(h) = h {
        let element = integrate(&nodes.weights, points, |p| {
            f(p).expect("the backend returned what was wanted").into()
        });
        hermitian(h, key, element);
    }
}

/// `a + x b`.
fn add(a: &Matrix, b: &Matrix, x: f64) -> Matrix {
    a.combine(Complex64::new(1.0, 0.0), b, Complex64::new(x, 0.0))
}

/// One end's matrices, the TBFs on `states` there; in mode `Overlap` (`tau`
/// given) the derivative coupling is the step's. The potential's elements join
/// `H` last; a field's, which are in time, not here ([`Drive`]).
fn assemble<C>(
    p: &Pieces<C>,
    states: &[usize],
    tau: Option<&[Vec<Vec<f64>>]>,
    node_tau: Option<&HashMap<(usize, usize), Vec<f64>>>,
) -> Matrices {
    let n = states.len();
    let mut h = p.same.clone();
    for a in 0..n {
        for b in 0..n {
            let (sa, sb) = (states[a], states[b]);
            if sa == sb {
                continue;
            }
            // Under quadrature, mode `Overlap`: −i Σ_k W_k τ̄_k, the lower
            // index the bra, the other triangle its conjugate.
            let key = (a.min(b), a.max(b));
            let nodes = p
                .quad
                .as_ref()
                .and_then(|q| q.weights.get(&key))
                .zip(node_tau.and_then(|t| t.get(&key)));
            if let Some((w, t)) = nodes {
                let element: Complex64 = Complex64::new(0.0, -1.0)
                    * w.iter().zip(t).map(|(w, t)| w * t).sum::<Complex64>();
                h[(a, b)] = if a < b { element } else { element.conj() };
                continue;
            }
            h[(a, b)] = match tau {
                None => p.cross[(a, b)],
                // §7: −(i/2) S^χ_ab (τ̄⁽ᵃ⁾_IJ + τ̄⁽ᵇ⁾_IJ).
                Some(tau) => {
                    Complex64::new(0.0, -0.5) * p.cross[(a, b)] * (tau[a][sa][sb] + tau[b][sa][sb])
                }
            };
        }
    }
    if let Some(potential) = &p.potential {
        h = add(&h, potential, 1.0);
    }
    // INVARIANT: each element below the diagonal is built from its mirror's
    // inputs (the same pair, `d_JI = −d_IJ`, the conjugate node sum), so
    // `H − H†` is rounding alone.
    debug_assert!(
        h.hermiticity() <= 1e-14 * h.max_abs(),
        "H is not Hermitian: {:e} against {:e}",
        h.hermiticity(),
        h.max_abs()
    );
    Matrices {
        s: p.s.clone(),
        h,
        sdot: p.sdot.clone(),
        smallest: p.smallest,
    }
}

/// `S⁻¹ B` by Gaussian elimination with partial pivoting.
fn solve(s: &Matrix, mut b: Matrix) -> Matrix {
    let n = s.n;
    let mut a = s.clone();
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&x, &y| a[(x, col)].norm().total_cmp(&a[(y, col)].norm()))
            .unwrap_or(col);
        for k in 0..n {
            a.data.swap(col * n + k, pivot * n + k);
            b.data.swap(col * n + k, pivot * n + k);
        }
        let inv = 1.0 / a[(col, col)];
        for row in col + 1..n {
            let f = a[(row, col)] * inv;
            if f == Complex64::new(0.0, 0.0) {
                continue;
            }
            for k in col..n {
                let x = a[(col, k)];
                a[(row, k)] -= f * x;
            }
            for k in 0..n {
                let x = b[(col, k)];
                b[(row, k)] -= f * x;
            }
        }
    }
    for col in (0..n).rev() {
        let inv = 1.0 / a[(col, col)];
        for k in 0..n {
            b[(col, k)] *= inv;
        }
        for row in 0..col {
            let f = a[(row, col)];
            for k in 0..n {
                let x = b[(col, k)];
                b[(row, k)] -= f * x;
            }
        }
    }
    b
}

/// `exp(A)` by scaling and squaring of a Taylor series: `A` scaled to a
/// 1-norm at most ½, where 24 terms leave `0.5²⁵/25! ≈ 2e-33`.
fn expm(a: &Matrix) -> Matrix {
    let norm = a.norm1();
    let squarings = if norm > 0.5 {
        (norm / 0.5).log2().ceil() as u32
    } else {
        0
    };
    let scale = 0.5_f64.powi(squarings as i32);
    let scaled = a.combine(Complex64::new(scale, 0.0), a, Complex64::new(0.0, 0.0));
    let mut sum = Matrix::identity(a.n);
    let mut term = Matrix::identity(a.n);
    for k in 1..=24 {
        term = term.mul(&scaled);
        let inv = Complex64::new(1.0 / k as f64, 0.0);
        term.data.iter_mut().for_each(|x| *x *= inv);
        sum = sum.combine(Complex64::new(1.0, 0.0), &term, Complex64::new(1.0, 0.0));
    }
    for _ in 0..squarings {
        sum = sum.mul(&sum);
    }
    sum
}

/// The real symmetric embedding `[[Re, −Im], [Im, Re]]` of a Hermitian
/// matrix, 2n × 2n: its spectrum is the matrix's, each eigenvalue twice, and
/// a function of it is the embedding of that function of the matrix.
fn embedding(s: &Matrix) -> Vec<f64> {
    let n = s.n;
    let m = 2 * n;
    let mut a = vec![0.0; m * m];
    for i in 0..n {
        for j in 0..n {
            let x = s[(i, j)];
            a[i * m + j] = x.re;
            a[(i + n) * m + j + n] = x.re;
            a[i * m + j + n] = -x.im;
            a[(i + n) * m + j] = x.im;
        }
    }
    a
}

/// A Hermitian matrix's eigenvalues and eigenvectors, held as its
/// [`embedding`]'s, for functions of it.
#[derive(Debug)]
pub(crate) struct Spectrum {
    n: usize,
    /// The eigenvalues, ascending.
    values: Vec<f64>,
    /// The embedding's eigenvectors, 2n × 2n; columns `2k` and `2k + 1` are `values[k]`'s.
    vectors: Vec<f64>,
}

impl Spectrum {
    /// Of `a`'s Hermitian part.
    pub(crate) fn new(a: &Matrix) -> Self {
        let half = Complex64::new(0.5, 0.0);
        let (twice, vectors) = jacobi(embedding(&a.combine(half, &a.adjoint(), half)), 2 * a.n);
        Spectrum {
            n: a.n,
            // The two copies differ by rounding: one value, so that no
            // function tells them apart.
            values: twice.chunks_exact(2).map(|x| 0.5 * (x[0] + x[1])).collect(),
            vectors,
        }
    }

    /// `f` of the matrix.
    pub(crate) fn function(&self, f: impl Fn(f64) -> f64) -> Matrix {
        let (n, m) = (self.n, 2 * self.n);
        let f: Vec<f64> = self.values.iter().map(|&x| f(x)).collect();
        let element = |i: usize, j: usize| -> f64 {
            (0..m)
                .map(|k| f[k / 2] * self.vectors[i * m + k] * self.vectors[j * m + k])
                .sum()
        };
        let mut out = Matrix::zeros(n);
        for i in 0..n {
            for j in i..n {
                let x = Complex64::new(
                    0.5 * (element(i, j) + element(i + n, j + n)),
                    0.5 * (element(i + n, j) - element(i, j + n)),
                );
                out[(i, j)] = x;
                out[(j, i)] = x.conj();
            }
        }
        out
    }

    /// How many eigenvalues `f` holds of.
    pub(crate) fn count(&self, f: impl Fn(f64) -> bool) -> usize {
        self.values.iter().filter(|&&x| f(x)).count()
    }
}

/// An `S` with its spectrum.
#[derive(Debug)]
pub(crate) struct Known {
    s: Matrix,
    spectrum: Spectrum,
}

impl Known {
    /// `s`'s: `held` if that is of the same numbers.
    fn of(held: Option<Arc<Known>>, s: &Matrix) -> Arc<Known> {
        held.filter(|k| k.s == *s).unwrap_or_else(|| {
            Arc::new(Known {
                s: s.clone(),
                spectrum: Spectrum::new(s),
            })
        })
    }
}

/// The smallest eigenvalue of a Hermitian matrix: cyclic Jacobi on its
/// [`embedding`].
fn smallest_eigenvalue(s: &Matrix) -> f64 {
    let m = 2 * s.n;
    let mut a = embedding(s);
    let scale: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    for _sweep in 0..100 {
        let off: f64 = (0..m)
            .flat_map(|p| (0..m).filter(move |&q| q != p).map(move |q| (p, q)))
            .map(|(p, q)| a[p * m + q] * a[p * m + q])
            .sum::<f64>()
            .sqrt();
        if off <= 1e-15 * scale {
            break;
        }
        for p in 0..m {
            for q in p + 1..m {
                let apq = a[p * m + q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (a[q * m + q] - a[p * m + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let sn = t * c;
                rotate(&mut a, m, (p, q), (c, sn));
            }
        }
    }
    (0..m).map(|k| a[k * m + k]).fold(f64::INFINITY, f64::min)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::checkpoint;
    use crate::electronic::{Eigenvectors, Lit, Persist, Signs, Surrogate};
    use crate::field::Envelope;
    use crate::gaussian::Gaussian;
    use crate::lvc::{LvcSurrogate, Vectors};
    use crate::model::{Cut, Diabatic, Lvc};
    use crate::run::{Counted, Evaluations};
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    const LOWER: usize = 0;
    const UPPER: usize = 1;
    /// The milestone's width.
    const ALPHA: f64 = 0.5;

    fn gaussian(x: f64, p: f64) -> Gaussian {
        Gaussian::new(vec![x], vec![p], 0.0, vec![ALPHA])
    }

    /// TBF A on the upper state at `x0` with P = 20 and TBF B on the lower
    /// state, each offset by a seeded draw (±0.25 bohr, ±1 momentum), B
    /// placed in A's convention as a child would be. `c = (1, 0)`.
    fn two(cut: Cut, x0: f64, mode: Coupling, seed: u64) -> (Surrogate<Cut>, Basis<Eigenvectors>) {
        let (s, a, b) = placed(cut, x0, seed);
        let c = vec![Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)];
        (s, Basis::new(vec![a, b], c, mode))
    }

    /// [`two`]'s TBFs, A then B, B placed with A's `Carried` and signs.
    fn placed(
        cut: Cut,
        x0: f64,
        seed: u64,
    ) -> (Surrogate<Cut>, Tbf<Eigenvectors>, Tbf<Eigenvectors>) {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut draw =
            || -> (f64, f64) { (rng.random_range(-0.25..0.25), rng.random_range(-1.0..1.0)) };
        let mut s = Surrogate::new(cut, Signs::Seeded(seed));
        let m = &[cut.mass()];
        let (dx, dp) = draw();
        let a = Tbf::new(&mut s, gaussian(x0 + dx, 20.0 + dp), UPPER, m, vec![]).unwrap();
        let (dx, dp) = draw();
        let b = Tbf::continuing(
            &mut s,
            gaussian(x0 + dx, 20.0 + dp),
            LOWER,
            m,
            vec![],
            a.carried(),
            a.signs(),
        )
        .unwrap();
        (s, a, b)
    }

    /// `σ_0 σ_1`, which maps the signs-off model's `d_01` onto TBF `t`'s convention.
    fn convention(cut: Cut, t: &Tbf<Eigenvectors>) -> f64 {
        let mut off = Surrogate::new(cut, Signs::Off);
        let want = Want {
            overlap: true,
            ..Want::default()
        };
        let (p, _) = off
            .evaluate(&t.gaussian().centre, &want, Some(t.carried()))
            .unwrap();
        let o = p.overlap.unwrap();
        (0..2).map(|k| t.signs()[k] * o[k][k].signum()).product()
    }

    fn d01(off: &mut Surrogate<Cut>, x: f64) -> f64 {
        let want = Want {
            couplings: vec![(0, 1)],
            ..Want::default()
        };
        off.evaluate(&[x], &want, None)
            .unwrap()
            .0
            .coupling(0, 1)
            .unwrap()[0]
    }

    /// `∫ d_01 · Ṙ dt` along the path's chords (the TBF moving at constant
    /// velocity between its points), by composite Simpson at a sub-step of at
    /// most 2e-3 bohr. On the narrow spike (peak 5, half width 0.1 bohr)
    /// `|d''''| ≲ 24·5/0.1⁴ = 1.2e6`, so Simpson's `h⁴/180 |d''''|` over the
    /// spike's 0.2 bohr is `1.6e-11/180 · 1.2e6 · 0.2 ≈ 2e-8`, 1.5e-8 of the
    /// ≈ 1.4 rad: the reference is good to 60 times the issue's 1e-6.
    fn chord_integral(cut: Cut, path: &[f64]) -> f64 {
        let mut off = Surrogate::new(cut, Signs::Off);
        let mut total = 0.0;
        for w in path.windows(2) {
            let (a, b) = (w[0], w[1]);
            let k = 2 * (((b - a).abs() / 4e-3).ceil() as usize).max(1);
            let h = (b - a) / k as f64;
            let mut sum = d01(&mut off, a) + d01(&mut off, b);
            for q in 1..k {
                let weight = if q % 2 == 1 { 4.0 } else { 2.0 };
                sum += weight * d01(&mut off, a + q as f64 * h);
            }
            total += sum * h / 3.0;
        }
        total
    }

    /// Runs `steps` steps of `dt`; returns, for TBF A, its path and
    /// `Σ Δt τ̄_01` (mode `Overlap`'s coupling), checking at both ends of
    /// every step that `H` is Hermitian within the issue's 1e-12 and the norm.
    fn run(
        s: &mut Surrogate<Cut>,
        basis: &mut Basis<Eigenvectors>,
        dt: f64,
        steps: usize,
        norm_bar: f64,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let n0 = basis.norm();
        let mut path = vec![basis.tbfs()[0].gaussian().centre[0]];
        let mut momenta = vec![basis.tbfs()[0].gaussian().momentum[0]];
        let mut rotations = vec![];
        for _ in 0..steps {
            let step = basis.step(s, dt).unwrap();
            for m in [&step.start, &step.end] {
                assert!(m.h.hermiticity() <= 1e-12, "{}", m.h.hermiticity());
            }
            let a = &basis.tbfs()[0];
            path.push(a.gaussian().centre[0]);
            momenta.push(a.gaussian().momentum[0]);
            rotations.push(dt * npi(a.point().overlap.as_ref().unwrap(), 0, 1, dt));
            let drift = (basis.norm() - n0).abs();
            assert!(drift <= norm_bar, "norm drift {drift:e}");
        }
        (path, momenta, rotations)
    }

    /// With two TBFs on different states `S = 1` exactly (the cross-state
    /// block is zero and `S^χ_ii = 1`), and `H − iṠ` is Hermitian: its diagonal
    /// is the real `α/2m` (`note.md` §4) and its off-diagonal pair is `H`'s.
    /// So `M` is Hermitian and the midpoint exponential unitary, and the
    /// integrator's estimate of the norm's drift is zero; what is left is
    /// rounding, about `ε` per step from the exponential, 2e-14 over 200
    /// steps. The bar is 1e-12.
    const UNITARY_BAR: f64 = 1e-12;

    /// The wide cut's passage, x from −4 to about +4 at Δt = 2 (50 steps across
    /// the spike's 100 a.u.), in both modes: `H` Hermitian, the norm conserved,
    /// and (a) on TBF A the time integral of mode `Overlap`'s `τ̄_01` equals
    /// that of `d_01 · Ṙ` within the issue's 1e-6 relative.
    #[test]
    fn wide_passage() {
        for mode in [Coupling::Vector, Coupling::Overlap] {
            let (mut s, mut basis) = two(Cut::WIDE, -4.0, mode, 41);
            let sigma = convention(Cut::WIDE, &basis.tbfs()[0]);
            let (path, _, rotations) = run(&mut s, &mut basis, 2.0, 400, UNITARY_BAR);
            let npi_integral: f64 = rotations.iter().sum();
            let dv = sigma * chord_integral(Cut::WIDE, &path);
            let rel = (npi_integral - dv).abs() / dv.abs();
            println!("wide {mode:?}: Σ Δt τ̄ = {npi_integral:.12}, ∫ d·v = {dv:.12}, rel {rel:e}");
            assert!(rel <= 1e-6, "{npi_integral} against {dv}");
            if mode == Coupling::Vector {
                assert!(basis.record().largest_coupling > 0.5);
            } else {
                assert_eq!(basis.record().largest_coupling, 0.0);
            }
            assert_eq!(basis.record().smallest_eigenvalue, 1.0);
            // The passage moved amplitude onto B, little: A and B part in
            // momentum and position, so their overlap, and their coupling, is small.
            let pop = basis.populations(2);
            println!("  populations {pop:?}");
            assert!(pop[LOWER] > 0.0, "{pop:?}");
        }
    }

    /// The narrow cut at Δt = 100, five times the spike's full width of 20 a.u.
    /// (`note.md`, "Scales"): A moves about 1 bohr a step, and with its start
    /// at x ≈ −4.5 one step straddles the spike and rotates the states by more
    /// than 1 rad (checked, so the test is in the regime it is for). Mode
    /// `Overlap`'s integral still holds the 1e-6 bar against `d · Ṙ` along
    /// the same path's chords; the time-trapezoid of `d_01 · P/m` at A's own
    /// points at this step, what the step gives of `d · v`, is printed, not gated.
    #[test]
    fn narrow_passage_at_five_spike_widths() {
        let cut = Cut::NARROW;
        let dt = 100.0;
        let (mut s, mut basis) = two(cut, -4.5, Coupling::Overlap, 42);
        let sigma = convention(cut, &basis.tbfs()[0]);
        let (path, momenta, rotations) = run(&mut s, &mut basis, dt, 9, UNITARY_BAR);
        let largest = rotations.iter().map(|x| x.abs()).fold(0.0, f64::max);
        assert!(largest > 1.0, "largest step rotation {largest}");
        let npi_integral: f64 = rotations.iter().sum();
        let dv = sigma * chord_integral(cut, &path);
        let rel = (npi_integral - dv).abs() / dv.abs();
        let mut off = Surrogate::new(cut, Signs::Off);
        let m = cut.mass();
        let f: Vec<f64> = path
            .iter()
            .zip(&momenta)
            .map(|(x, p)| sigma * d01(&mut off, *x) * p / m)
            .collect();
        let trapezoid: f64 = f.windows(2).map(|w| 0.5 * dt * (w[0] + w[1])).sum();
        println!(
            "narrow Δt = {dt}: path {path:?}\n  largest step rotation {largest:.4} rad\n  \
             Σ Δt τ̄ = {npi_integral:.12}, ∫ d·v (chords) = {dv:.12}, rel {rel:e}\n  \
             d·v by the trapezoid at Δt = {dt}: {trapezoid:.6} ({:+.1}%)",
            100.0 * (trapezoid - dv) / dv
        );
        assert!(rel <= 1e-6, "{npi_integral} against {dv}");
    }

    /// `M = S⁻¹ (H − iṠ)` at one end.
    fn generator(m: &Matrices) -> Matrix {
        let rhs =
            m.h.combine(Complex64::new(1.0, 0.0), &m.sdot, Complex64::new(0.0, -1.0));
        solve(&m.s, rhs)
    }

    /// Two TBFs as [`two`] makes them, and at t = 40 a.u. a third added on the
    /// upper state 0.4 bohr ahead of A in A's convention, with zero amplitude as
    /// a spawn's child (#4961). `S` is then not the identity (`S^χ ≈ 0.96`
    /// between A and it) and `M` not Hermitian. Returns the largest drift of
    /// `c†Sc` over the passage and the integrator's estimate of it.
    ///
    /// The estimate (`note.md` §8): with `A = −iM` linear over a step, the
    /// midpoint exponential misses Magnus's second term,
    /// `(Δt²/12) [M_n, M_{n+1}]`, and the trapezoid average of a curved `M`
    /// misses `(Δt/12)(M_{n+1} − 2M_n + M_{n−1})`. An error `δc` in `c` changes
    /// `c†Sc` by at most `2 ‖S‖ ‖c‖ ‖δc‖`; the 1-norm bounds the 2-norm of
    /// each. Summed over the steps it bounds the drift to leading order.
    fn drift(mode: Coupling, dt: f64) -> (f64, f64) {
        let (mut s, mut basis) = two(Cut::WIDE, -4.0, mode, 45);
        basis.amplitudes = vec![Complex64::new(0.8, 0.0), Complex64::new(0.0, 0.6)];
        let n0 = basis.norm();
        let steps = (800.0 / dt).round() as usize;
        let mut estimate = 0.0;
        let mut previous: Option<Matrix> = None;
        let mut worst = 0.0_f64;
        for n in 0..steps {
            if n == (40.0 / dt).round() as usize {
                let a = &basis.tbfs()[0];
                let mut g = a.gaussian().clone();
                g.centre[0] += 0.4;
                let m = a.masses();
                let child =
                    Tbf::continuing(&mut s, g, UPPER, m, vec![], a.carried(), a.signs()).unwrap();
                let before = basis.norm();
                basis.add(child);
                assert_eq!(basis.amplitudes()[2], Complex64::new(0.0, 0.0));
                assert_eq!(basis.norm(), before, "a zero amplitude adds no norm");
                previous = None;
            }
            let c2: f64 = basis.amplitudes().iter().map(|x| x.norm_sqr()).sum();
            let step = basis.step(&mut s, dt).unwrap();
            for m in [&step.start, &step.end] {
                assert!(m.h.hermiticity() <= 1e-12, "{}", m.h.hermiticity());
            }
            let (m0, m1) = (generator(&step.start), generator(&step.end));
            let one = Complex64::new(1.0, 0.0);
            let commutator = m0.mul(&m1).combine(one, &m1.mul(&m0), -one);
            let mut local = dt * dt / 12.0 * commutator.norm1();
            if let Some(p) = &previous {
                let curvature = m1
                    .combine(one, &m0, Complex64::new(-2.0, 0.0))
                    .combine(one, p, one);
                local += dt / 12.0 * curvature.norm1();
            }
            estimate += 2.0 * step.end.s.norm1() * c2 * local;
            previous = Some(m0);
            worst = worst.max((basis.norm() - n0).abs());
        }
        assert!(basis.record().smallest_eigenvalue < 0.1);
        (worst, estimate)
    }

    /// Mode `Crude` on the wide cut from t = 0: a TBF for each `(state, x)` of
    /// `at` at P = 20, each placed alone, so that no two share a sign
    /// convention, their amplitudes `amplitudes` on the model's own
    /// continuous states whatever signs the backend drew.
    pub(crate) fn crude(
        signs: Signs,
        at: &[(usize, f64)],
        amplitudes: &[Complex64],
    ) -> (Counted<Surrogate<Cut>>, Basis<Eigenvectors>) {
        let mut s = Counted::new(Surrogate::new(Cut::WIDE, signs));
        let m = [Cut::WIDE.mass()];
        let (mut tbfs, mut c) = (vec![], vec![]);
        for (&(state, x), a) in at.iter().zip(amplitudes) {
            let pairs = crate::run::couplings(state, 2, Coupling::Crude);
            let t = Tbf::new(&mut s, gaussian(x, 20.0), state, &m, pairs).unwrap();
            let own = crate::model::diagonalize(&Cut::WIDE.w(&[x])).1;
            c.push(a * (own[0][state] * t.carried().0[0][state]).signum());
            tbfs.push(t);
        }
        (s, Basis::new(tbfs, c, Coupling::Crude))
    }

    /// Two TBFs on the upper state and one on the lower, all overlapping, close
    /// enough to the spike (half width 0.5 bohr) to reach it before the
    /// surfaces have parted their momenta, 0.02 a.u. an a.u. of time.
    pub(crate) const THREE: [(usize, f64); 3] = [(UPPER, -1.2), (LOWER, -1.0), (UPPER, -0.8)];
    pub(crate) const AMPLITUDES: [Complex64; 3] = [
        Complex64::new(0.8, 0.0),
        Complex64::new(0.0, 0.6),
        Complex64::new(-0.3, 0.1),
    ];

    /// `S`, `H` and `Ṡ` between `i` and `j` integrated in the cut's diabatic
    /// basis, where a linear `W`'s integral is `W(0) S^χ + W' ⟨x⟩`, and a
    /// state moves as its mixing angle does: `v̇ = θ' ẋ (−v_1, v_0)` for
    /// either state, `θ = ½ atan2(λb, κx)`.
    fn closed(i: &Tbf<Eigenvectors>, j: &Tbf<Eigenvectors>) -> [Complex64; 3] {
        let cut = Cut::WIDE;
        let pair = Pair::new(i.gaussian(), j.gaussian());
        let (chi, x) = (pair.overlap(), pair.position()[0]);
        let vector = |t: &Tbf<Eigenvectors>| {
            [0, 1].map(|a| t.signs()[t.state()] * t.carried().0[a][t.state()])
        };
        let (u, v) = (vector(i), vector(j));
        let (w0, w1) = (cut.w(&[0.0]), cut.grad_w(&[0.0])[0]);
        let (z, c) = (
            cut.cone.kappa * j.gaussian().centre[0],
            cut.cone.lambda * cut.b,
        );
        let turning = -0.5 * cut.cone.kappa * c / (z * z + c * c) * j.motion().velocity[0];
        let dot = u[0] * v[0] + u[1] * v[1];
        let mut h = dot * pair.kinetic(&[cut.mass()]);
        for a in 0..2 {
            for b in 0..2 {
                h += u[a] * v[b] * (w0[a][b] * chi + w1[a][b] * x);
            }
        }
        let rate = turning * (u[1] * v[0] - u[0] * v[1]);
        let sdot = dot * pair.time_derivative(&j.motion()) + rate * chi;
        [dot * chi, h, sdot]
    }

    /// The cut's `W` is linear, so in mode `Crude` every element at both ends
    /// of every step of the passage, `Ṡ`'s among them, is the closed-form
    /// integral ([`closed`]) within 1e-12 (#6220; rounding, the elements of
    /// order 0.1 and `S`'s of 1), the backend's signs random. Each TBF makes
    /// one evaluation a step and each pair one overlap a step's end, the
    /// first start's among them: no centroid is evaluated.
    #[test]
    fn crude_elements_are_exact_on_the_cut() {
        const STEPS: usize = 400;
        for at in [&THREE[..2], &THREE] {
            let (mut s, mut basis) = crude(Signs::Seeded(6220), at, &AMPLITUDES);
            let n = at.len();
            let mut worst = 0.0_f64;
            for _ in 0..STEPS {
                let before = basis.tbfs().to_vec();
                let step = basis.step_overlapping(&mut s, 2.0).unwrap();
                for (m, tbfs) in [(&step.start, &before[..]), (&step.end, basis.tbfs())] {
                    for (i, j) in (0..n).flat_map(|i| (0..n).map(move |j| (i, j))) {
                        let made = [m.s[(i, j)], m.h[(i, j)], m.sdot[(i, j)]];
                        for (x, y) in made.iter().zip(closed(&tbfs[i], &tbfs[j])) {
                            worst = worst.max((x - y).norm());
                        }
                    }
                }
            }
            println!("{n} TBFs: worst {worst:e}, {:?}", s.count);
            assert!(worst <= 1e-12, "{worst:e}");
            let pairs = n * (n - 1) / 2;
            let count = Evaluations {
                total: n * (STEPS + 1),
                coupling: n * (STEPS + 1),
                overlaps: pairs * (STEPS + 1),
            };
            assert_eq!(s.count, count);
        }
    }

    /// #6235: three TBFs over the three states of a seeded [`Lvc`] in two
    /// coordinates, its `K` a full matrix given to the basis: `S` and `H` at
    /// both ends of every step are the closed-form integrals in the model's
    /// diabatic basis within 1e-12 of `H`'s largest element, the backend's
    /// signs random. The orthonormal step keeps the norm. The TBFs do not see
    /// `K`, and a basis read back from a checkpoint's field steps on to the bit.
    #[test]
    fn a_common_curvature_is_exact_on_the_lvc_model() {
        let mut rng = ChaCha8Rng::seed_from_u64(6235);
        let mut matrix = |n: usize, scale: f64| {
            let mut m = vec![vec![0.0; n]; n];
            for (a, b) in (0..n).flat_map(|a| (0..=a).map(move |b| (a, b))) {
                m[a][b] = scale * rng.random_range(-1.0..1.0);
                m[b][a] = m[a][b];
            }
            m
        };
        let mut k = matrix(2, 0.02);
        k[0][0] += 0.04;
        k[1][1] += 0.06;
        let w1 = [matrix(3, 0.02), matrix(3, 0.02)];
        let model = Lvc::new(vec![1800.0, 3000.0], &k, &matrix(3, 0.05), &w1).unwrap();
        let mut s = LvcSurrogate::new(model.clone(), Signs::Seeded(6236));
        let tbfs = [([-0.5, 0.2], 2), ([-0.2, 0.0], 1), ([-0.3, 0.5], 2)].map(|(r, state)| {
            let g = Gaussian::new(r.to_vec(), vec![8.0, -5.0], 0.0, vec![5.0, 8.0]);
            let pairs = crate::run::couplings(state, 3, Coupling::Crude);
            Tbf::new(&mut s, g, state, model.masses(), pairs).unwrap()
        });
        let plain = Basis::new(tbfs.to_vec(), AMPLITUDES.to_vec(), Coupling::Crude)
            .with_propagator(Propagator::Orthonormal { cut: 1e-8 });
        let mut basis = plain.clone().with_curvature(model.k().to_vec());
        basis.prepare(&mut s).unwrap();
        let n0 = basis.norm();

        // u†[T + ½⟨rᵀKr⟩ + W0 + Σ_k W1_k ⟨r_k⟩]v, u and v the two states'
        // diabatic components in the TBFs' signs.
        let integral = |i: &Tbf<Vectors>, j: &Tbf<Vectors>| {
            let pair = Pair::new(i.gaussian(), j.gaussian());
            let component =
                |t: &Tbf<Vectors>, a| t.signs()[t.state()] * t.carried().0[a * 3 + t.state()];
            let (mut dot, mut h) = (0.0, Complex64::new(0.0, 0.0));
            for a in 0..3 {
                dot += component(i, a) * component(j, a);
                for b in 0..3 {
                    let mut w = model.w0()[a * 3 + b] * pair.overlap();
                    for (m, x) in model.w1().iter().zip(pair.position()) {
                        w += m[a * 3 + b] * x;
                    }
                    h += component(i, a) * component(j, b) * w;
                }
            }
            let scalar = pair.kinetic(model.masses()) + 0.5 * pair.quadratic(&[0.0; 2], model.k());
            [dot * pair.overlap(), h + dot * scalar]
        };
        let (mut worst, mut drift) = (0.0_f64, 0.0_f64);
        for _ in 0..200 {
            let before = basis.tbfs().to_vec();
            let step = basis.step_overlapping(&mut s, 2.0).unwrap();
            for (m, tbfs) in [(&step.start, &before[..]), (&step.end, basis.tbfs())] {
                for (i, j) in (0..3).flat_map(|i| (0..3).map(move |j| (i, j))) {
                    let [x, h] = integral(&tbfs[i], &tbfs[j]);
                    let off = (m.s[(i, j)] - x).norm();
                    worst = worst.max(off.max((m.h[(i, j)] - h).norm() / m.h.max_abs()));
                }
            }
            drift = drift.max((basis.norm() - n0).abs());
        }
        println!("worst {worst:e}, norm drift {drift:e}");
        assert!(worst <= 1e-12, "{worst:e}");
        assert!(drift <= 1e-12, "{drift:e}");

        let mut s = LvcSurrogate::new(model.clone(), Signs::Seeded(1));
        let mut plain = plain;
        for _ in 0..200 {
            plain.step_overlapping(&mut s, 2.0).unwrap();
        }
        for (a, b) in plain.tbfs().iter().zip(basis.tbfs()) {
            assert_eq!(a.gaussian(), b.gaussian());
        }

        let put = |v: &Vectors| s.carried_out(v);
        let mut w = checkpoint::Writer::new(&put);
        w.field("basis", &basis);
        let body = w.finish();
        let get = |b: &[u8]| s.carried_in(b);
        let mut back: Basis<Vectors> = checkpoint::Reader::new(&body, &get).field("basis").unwrap();
        assert_eq!(back.curvature(), Some(model.k()));
        let go = |b: &mut Basis<Vectors>| {
            let mut s = LvcSurrogate::new(model.clone(), Signs::Seeded(2));
            b.step_overlapping(&mut s, 2.0).unwrap();
            b.amplitudes().to_vec()
        };
        assert_eq!(go(&mut back), go(&mut basis));
    }

    /// #6235, the phase: in one harmonic well `½ K r²` a TBF of the ground
    /// state's width `α = ½ √(K m)` is the exact coherent state, whose
    /// amplitude, the classical action being the TBF's own phase, is
    /// `exp(−iωt/2)`: half the zero point from the kinetic energy and half
    /// from `K` on the diagonal of `H`. It is so at every step to rounding,
    /// `Ṡ` taking away what the TBF's phase and centre carry.
    #[test]
    fn the_curvature_completes_the_zero_point() {
        let (m, omega) = (1800.0_f64, 0.01_f64);
        let k = m * omega * omega;
        let model = Lvc::new(vec![m], &[vec![k]], &[vec![0.0]], &[vec![vec![0.0]]]).unwrap();
        let mut s = LvcSurrogate::new(model, Signs::Seeded(6237));
        let g = Gaussian::new(vec![0.4], vec![5.0], 0.0, vec![0.5 * m * omega]);
        let t = Tbf::new(&mut s, g, 0, &[m], vec![]).unwrap();
        let one = vec![Complex64::new(1.0, 0.0)];
        let mut basis = Basis::new(vec![t], one, Coupling::Crude).with_curvature(vec![k]);
        for n in 1..=100 {
            basis.step_overlapping(&mut s, 4.0).unwrap();
            let exact = Complex64::new(0.0, -0.5 * omega * 4.0 * f64::from(n)).exp();
            let off = (basis.amplitudes()[0] - exact).norm();
            assert!(off <= 1e-12, "step {n}: {off:e}");
        }
    }

    /// A curvature is refused by a mode whose elements have no place for it.
    #[test]
    #[should_panic(expected = "a common curvature is mode Crude's, not Vector's")]
    fn only_the_crude_elements_take_a_curvature() {
        let (_, basis) = two(Cut::WIDE, -0.3, Coupling::Vector, 6238);
        let _ = basis.with_curvature(vec![0.0]);
    }

    /// Mode `Crude`'s norm through the passage: under the midpoint exponential
    /// its drift is within the sum of [`Step::drift_bound`] and falls by 4
    /// when Δt halves (within 10%, as [`norm_drift_is_within_the_integrators_estimate`]);
    /// under the orthonormal step it is rounding, the 1e-12 over 160 steps of
    /// [`the_orthonormal_step_is_second_order_and_unitary`] here over 400, so
    /// `dS/dt = Ṡ + Ṡ†` is all either needs of the coupled `S`.
    #[test]
    fn crude_norm_drift_is_the_integrators() {
        let passage = |dt: f64, propagator| {
            let (mut s, basis) = crude(Signs::Seeded(6221), &THREE, &AMPLITUDES);
            let mut basis = basis.with_propagator(propagator);
            basis.prepare(&mut s).unwrap();
            let n0 = basis.norm();
            let (mut drift, mut bound, mut previous) = (0.0_f64, 0.0, None);
            for _ in 0..(800.0 / dt) as usize {
                let c2 = basis.amplitudes().iter().map(|x| x.norm_sqr()).sum();
                let step = basis.step_overlapping(&mut s, dt).unwrap();
                let (local, m0) = step.drift_bound(previous.as_ref(), c2, dt);
                bound += local;
                previous = Some(m0);
                drift = drift.max((basis.norm() - n0).abs());
            }
            (drift, bound)
        };
        let drifts = [2.0, 1.0, 0.5].map(|dt| {
            let (drift, bound) = passage(dt, Propagator::Midpoint);
            println!("Δt = {dt}: drift {drift:e}, bound {bound:e}");
            assert!(drift <= bound, "{drift:e} against {bound:e}");
            drift
        });
        for w in drifts.windows(2) {
            let ratio = w[0] / w[1];
            assert!((ratio - 4.0).abs() <= 0.4, "order: ratio {ratio}");
        }
        let (drift, _) = passage(2.0, Propagator::Orthonormal { cut: 1e-8 });
        println!("orthonormal: drift {drift:e}");
        assert!(drift <= 2.5e-12, "{drift:e}");
    }

    /// Mode `Crude`'s populations through the passage do not depend on the
    /// signs the backend draws at each call, within 1e-12 (#6220), the
    /// initial TBFs sharing no convention.
    #[test]
    fn crude_populations_do_not_see_the_signs() {
        let go = |signs| {
            let (mut s, mut basis) = crude(signs, &THREE, &AMPLITUDES);
            (0..400)
                .map(|_| {
                    basis.step_overlapping(&mut s, 2.0).unwrap();
                    basis.populations(2)
                })
                .collect::<Vec<_>>()
        };
        let plain = go(Signs::Off);
        let lower = || plain.iter().map(|p| p[LOWER]);
        let (least, most) = (
            lower().fold(f64::MAX, f64::min),
            lower().fold(f64::MIN, f64::max),
        );
        println!("lower population between {least:.4} and {most:.4}");
        assert!(most - least > 0.05, "a passage moves the populations");
        for seed in 0..4 {
            let mut worst = 0.0_f64;
            for (a, b) in plain
                .iter()
                .flatten()
                .zip(go(Signs::Seeded(seed)).iter().flatten())
            {
                worst = worst.max((a - b).abs());
            }
            println!("seed {seed}: apart by {worst:e}");
            assert!(worst <= 1e-12, "{worst:e}");
        }
    }

    /// Mode `Crude`'s screen: a pair under it makes no overlap call and its
    /// elements are 0, a pair over it is the unscreened one, and the count is
    /// recorded.
    #[test]
    fn the_crude_screen_skips_the_overlap() {
        let far = [(UPPER, -4.0), (LOWER, -3.8), (UPPER, 4.0)];
        let step = |screen| {
            let (mut s, basis) = crude(Signs::Off, &far, &AMPLITUDES);
            let mut basis = basis.with_screen(screen);
            let step = basis.step_overlapping(&mut s, 2.0).unwrap();
            (step, s.count.overlaps, basis.record().screened)
        };
        let (all, calls, none) = step(0.0);
        assert_eq!((calls, none), (6, 0));
        let (near, calls, screened) = step(CENTROID_SCREEN);
        assert_eq!((calls, screened), (2, 2));
        for (a, b) in [(&all.start, &near.start), (&all.end, &near.end)] {
            for (x, y) in [(&a.s, &b.s), (&a.h, &b.h), (&a.sdot, &b.sdot)] {
                assert_eq!((x[(0, 1)], x[(1, 0)]), (y[(0, 1)], y[(1, 0)]));
                assert_eq!(y[(0, 2)].norm() + y[(2, 1)].norm(), 0.0);
                assert!(x[(0, 2)].norm() > 0.0);
            }
        }
    }

    /// Mode `Crude` over a backend whose overlaps the step cannot reach, a
    /// basis of several TBFs: refused by name, the basis as it was. A TBF
    /// added with no amplitude leaves the norm and the populations, and
    /// [`Basis::prepare`] saves the next step its start's overlaps.
    #[test]
    fn crude_needs_the_overlaps_and_keeps_its_populations() {
        let (mut s, mut basis) = crude(Signs::Seeded(6222), &THREE, &AMPLITUDES);
        let e = basis.step(&mut s, 2.0).unwrap_err().to_string();
        assert!(e.contains("mode Crude needs the overlap"), "{e}");
        assert_eq!(basis.tbfs()[0].gaussian().centre, vec![-1.2]);
        basis.prepare(&mut s).unwrap();
        let before = (basis.norm(), basis.populations(2));
        assert!((before.1.iter().sum::<f64>() - before.0).abs() < 1e-15);
        // Mulliken: Re c_i* (S c)_i, against the closed-form S.
        let mut lower = 0.0;
        for (j, c) in basis.amplitudes().iter().enumerate() {
            let x = closed(&basis.tbfs()[1], &basis.tbfs()[j])[0];
            lower += (basis.amplitudes()[1].conj() * x * c).re;
        }
        assert!((lower - before.1[LOWER]).abs() < 1e-14);
        basis.step_overlapping(&mut s, 2.0).unwrap();
        assert_eq!(s.count.overlaps, 6);
        let before = (basis.norm(), basis.populations(2));
        basis.add(basis.tbfs()[0].clone().with_momentum(vec![22.0]));
        assert_eq!((basis.norm(), basis.populations(2)), before);
        basis.prepare(&mut s).unwrap();
        assert_eq!(s.count.overlaps, 12);
        assert!((basis.norm() - before.0).abs() < 1e-15);

        // One TBF needs no assembly, nor does it with a child just added.
        let (_, mut one) = crude(Signs::Off, &THREE[..1], &AMPLITUDES);
        let norm = one.norm();
        assert!((norm - 0.64).abs() < 1e-15);
        one.add(one.tbfs()[0].clone().with_momentum(vec![22.0]));
        assert_eq!(one.norm(), norm);
    }

    /// Mode `Crude`'s elements are its own: any [`Elements`] but the default
    /// is refused by name.
    #[test]
    #[should_panic(expected = "mode Crude has its own elements: Centres does not apply")]
    fn crude_refuses_other_elements() {
        let (_, basis) = crude(Signs::Off, &THREE, &AMPLITUDES);
        let _ = basis.with_elements(Elements::Centres);
    }

    /// The norm with a non-trivial `S`, at Δt = 2 and 1: within the
    /// integrator's estimate ([`drift`]), and second order, the drift falling
    /// by 4 when Δt halves. The next term of the drift is relatively
    /// `O((Δt/τ)²)`, τ ≥ 50 a.u. the shortest time over which `M` changes (the
    /// wide spike's half width), so 4 within 10% holds it with room.
    #[test]
    fn norm_drift_is_within_the_integrators_estimate() {
        for mode in [Coupling::Vector, Coupling::Overlap] {
            let (coarse, estimate) = drift(mode, 2.0);
            let (fine, fine_estimate) = drift(mode, 1.0);
            println!(
                "{mode:?}: drift {coarse:e} (estimate {estimate:e}) at Δt = 2, \
                 {fine:e} (estimate {fine_estimate:e}) at Δt = 1"
            );
            assert!(coarse <= estimate && fine <= fine_estimate);
            let ratio = coarse / fine;
            assert!((ratio - 4.0).abs() <= 0.4, "order: ratio {ratio}");
        }
    }

    /// In mode `Vector`, two TBFs on different states at one point (centroid =
    /// that point, `w = iP`, `S^χ = 1`) couple by `H_AB = −(1/m) d_10 · iP =
    /// i d_01 · P/m` in A's convention, though the centroid's call draws its
    /// own signs: the centroid's sign fix (`note.md` §6) recovers A's
    /// convention, whose `d_01` A stores. The same numbers up to sign, so the
    /// bar is rounding, 1e-15 relative.
    #[test]
    fn vector_coupling_is_in_the_bra_convention() {
        let mut s = Surrogate::new(Cut::WIDE, Signs::Seeded(43));
        let m = Cut::WIDE.mass();
        let g = gaussian(-0.3, 20.0);
        for _ in 0..8 {
            let a = Tbf::new(&mut s, g.clone(), UPPER, &[m], vec![(0, 1)]).unwrap();
            let b = Tbf::continuing(
                &mut s,
                g.clone(),
                LOWER,
                &[m],
                vec![],
                a.carried(),
                a.signs(),
            )
            .unwrap();
            let d = a.point().coupling(0, 1).unwrap()[0];
            let c = vec![Complex64::new(1.0, 0.0); 2];
            let mut basis = Basis::new(vec![a, b], c, Coupling::Vector);
            let step = basis.step(&mut s, 1e-3).unwrap();
            let expected = Complex64::new(0.0, d * 20.0 / m);
            let h = step.start.h[(0, 1)];
            assert!(
                (h - expected).norm() <= 1e-15 * expected.norm(),
                "{h} against {expected}"
            );
        }
    }

    /// Two TBFs on one state at the same point make `S` singular: refused, the
    /// basis unchanged.
    #[test]
    fn an_ill_conditioned_overlap_is_refused() {
        let mut s = Surrogate::new(Cut::WIDE, Signs::Seeded(44));
        let m = &[Cut::WIDE.mass()];
        let a = Tbf::new(&mut s, gaussian(-4.0, 20.0), UPPER, m, vec![]).unwrap();
        let b = a.clone();
        let c = vec![Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)];
        let mut basis = Basis::new(vec![a, b], c.clone(), Coupling::Overlap);
        let Err(Error::IllConditioned { smallest }) = basis.step(&mut s, 2.0) else {
            panic!("a singular S was not refused");
        };
        assert!(smallest.abs() < ILL_CONDITIONED, "{smallest}");
        assert_eq!(basis.amplitudes(), c.as_slice());
        assert_eq!(basis.tbfs()[0].gaussian().centre, vec![-4.0]);
    }

    const I: Complex64 = Complex64::new(0.0, 1.0);

    /// A seeded complex matrix, each part in ±1.
    fn random(n: usize, rng: &mut ChaCha8Rng) -> Matrix {
        let mut m = Matrix::zeros(n);
        for x in &mut m.data {
            *x = Complex64::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0));
        }
        m
    }

    /// Moving functions with a known answer: the columns of `Φ(t)` in the
    /// orthonormal basis of a space the size of the set, where the
    /// Hamiltonian is the constant `h`, so that `Φ c` is `exp(−i h t)` of
    /// its start whenever the columns span the space. The matrices are the
    /// definitions, `Φ†Φ`, `Φ†hΦ` and `Φ†Φ̇`, dense and complex.
    struct Moving {
        h: Matrix,
        /// `Φ(t) = 1 + p[0] sin t + p[1] sin 2t`, then `bend`.
        p: [Matrix; 2],
        /// The last column becomes the first plus this function of time and
        /// its derivative times the last basis vector.
        bend: Option<fn(f64) -> (f64, f64)>,
    }

    impl Moving {
        fn new(n: usize, seed: u64, bend: Option<fn(f64) -> (f64, f64)>) -> Self {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let (half, some) = (Complex64::new(0.5, 0.0), Complex64::new(0.15, 0.0));
            let x = random(n, &mut rng);
            let mut p = || {
                let x = random(n, &mut rng);
                x.combine(some, &x, 0.0 * some)
            };
            Moving {
                h: x.combine(half, &x.adjoint(), half),
                p: [p(), p()],
                bend,
            }
        }

        fn functions(&self, t: f64) -> (Matrix, Matrix) {
            let n = self.h.n;
            let real = |x: f64| Complex64::new(x, 0.0);
            let sum = |a: f64, b: f64| self.p[0].combine(real(a), &self.p[1], real(b));
            let one = real(1.0);
            let mut phi = Matrix::identity(n).combine(one, &sum(t.sin(), (2.0 * t).sin()), one);
            let mut rate = sum(t.cos(), 2.0 * (2.0 * t).cos());
            if let Some(f) = self.bend {
                let (x, dx) = f(t);
                for i in 0..n {
                    let last = f64::from(i == n - 1);
                    phi[(i, n - 1)] = phi[(i, 0)] + last * x;
                    rate[(i, n - 1)] = rate[(i, 0)] + last * dx;
                }
            }
            (phi, rate)
        }

        fn at(&self, t: f64) -> Matrices {
            let (phi, rate) = self.functions(t);
            let bra = phi.adjoint();
            let s = bra.mul(&phi);
            Matrices {
                smallest: smallest_eigenvalue(&s),
                s,
                h: bra.mul(&self.h).mul(&phi),
                sdot: bra.mul(&rate),
            }
        }

        /// `steps` steps to t = 2 from the seeded `ψ`'s own coordinates:
        /// `Φ c` at the end, `exp(−2ih) ψ`, and every step's projection and
        /// norm `c†Sc` after it.
        fn run(
            &self,
            cut: f64,
            steps: usize,
        ) -> (Vec<Complex64>, Vec<Complex64>, Vec<(Projection, f64)>) {
            let n = self.h.n;
            let dt = 2.0 / steps as f64;
            let x = random(n, &mut ChaCha8Rng::seed_from_u64(1));
            let mut c: Vec<_> = (0..n).map(|i| x[(i, 0)]).collect();
            // A column that repeats the first starts with the first's amplitude.
            if self.bend.is_some() {
                c[n - 1] = c[0];
            }
            let psi = self.functions(0.0).0.apply(&c);
            let mut log = vec![];
            let mut start = self.at(0.0);
            for k in 1..=steps {
                let end = self.at(k as f64 * dt);
                let ends = (&start, &end, &mut None);
                let (next, projected) = orthonormal(ends, cut, dt, 1, &c, None);
                c = next;
                let sc = end.s.apply(&c);
                let norm = c.iter().zip(&sc).map(|(a, b)| (a.conj() * b).re).sum();
                log.push((projected, norm));
                start = end;
            }
            let u = expm(&self.h.combine(-2.0 * I, &self.h, 0.0 * I));
            (self.functions(2.0).0.apply(&c), u.apply(&psi), log)
        }
    }

    fn distance(a: &[Complex64], b: &[Complex64]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).norm_sqr())
            .sum::<f64>()
            .sqrt()
    }

    /// The step of [`Propagator::Orthonormal`] on a dense complex `S`, `H`
    /// and `Ṡ` whose wavefunction is known ([`Moving`]): the error falls
    /// by 4 when Δt halves (the bar, 3 to 5), so the transport between a
    /// step's ends is right to the step's order, and the norm is kept.
    /// Rounding is `ε` times the operations on an element, some 1e3 a step
    /// for four functions, not all of one sign: 1e-12 of the norm over the
    /// 160 steps. With a fifth function that repeats the first (`S`
    /// singular at every step), the same holds of its four.
    #[test]
    fn the_orthonormal_step_is_second_order_and_unitary() {
        for repeated in [false, true] {
            let mut moving = Moving::new(4, 6210, None);
            if repeated {
                // The same four functions in five dimensions, and the first again.
                let four = moving;
                let wide = |m: &Matrix| {
                    let mut out = Matrix::zeros(5);
                    for i in 0..4 {
                        for j in 0..4 {
                            out[(i, j)] = m[(i, j)];
                        }
                    }
                    out
                };
                moving = Moving {
                    h: wide(&four.h),
                    p: [wide(&four.p[0]), wide(&four.p[1])],
                    bend: Some(|_| (0.0, 0.0)),
                };
            }
            let mut errors = vec![];
            for steps in [20, 40, 80, 160] {
                let (made, exact, log) = moving.run(1e-8, steps);
                errors.push(distance(&made, &exact));
                let n0 = exact.iter().map(|x| x.norm_sqr()).sum::<f64>();
                for (projected, norm) in log {
                    assert_eq!(projected.directions, usize::from(repeated));
                    assert!(projected.norm <= 1e-20, "{projected:?}");
                    assert!((norm - n0).abs() <= 1e-12 * n0, "{norm} against {n0}");
                }
            }
            println!("repeated {repeated}: errors {errors:?}");
            for w in errors.windows(2) {
                let ratio = w[0] / w[1];
                assert!((3.0..=5.0).contains(&ratio), "{errors:?}: ratio {ratio}");
            }
        }
    }

    /// A function that comes to repeat another and parts from it again: its
    /// direction goes under the cut and comes back. The norm falls by what
    /// the steps report and by nothing else, within the rounding of
    /// `c†Sc` at this cut (`ε/cut` = 2e-13 a step, 100 steps: 1e-11); it is lost
    /// in one step, and the direction comes back with no norm.
    #[test]
    fn a_direction_under_the_cut_takes_its_norm_with_it() {
        let moving = Moving::new(3, 6211, Some(|t| ((t - 1.0).powi(2), 2.0 * (t - 1.0))));
        let (_, exact, log) = moving.run(1e-3, 100);
        let n0 = exact.iter().map(|x| x.norm_sqr()).sum::<f64>();
        let mut kept = n0;
        for (projected, norm) in &log {
            kept -= projected.norm;
            assert!((norm - kept).abs() <= 1e-11 * n0, "{norm} against {kept}");
        }
        let losses: Vec<_> = log.iter().filter(|x| x.0.norm > 1e-12).collect();
        let out = log.iter().filter(|x| x.0.directions == 1).count();
        println!("norm {n0} to {kept}, {out} steps of 100 without the direction");
        assert_eq!(losses.len(), 1, "{losses:?}");
        assert!(losses[0].0.norm > 1e-3 * n0, "{losses:?}");
        assert!(out > 10 && log[0].0.directions == 0 && log[99].0.directions == 0);
    }

    /// Three TBFs on the wide cut, two on the upper state 0.4 bohr apart, to
    /// t = 400 across the spike: the two propagators have one limit, so
    /// their amplitudes differ by a term that falls by 4 when Δt halves
    /// (the bar, 3 to 5), in both modes. The TBFs do not depend on the
    /// propagator, so only the amplitude step's error is in it.
    #[test]
    fn the_propagators_agree_at_second_order() {
        for mode in [Coupling::Vector, Coupling::Overlap] {
            let mut apart = vec![];
            for dt in [4.0, 2.0, 1.0] {
                let go = |propagator| {
                    let (mut s, mut basis) = two(Cut::WIDE, -4.0, mode, 45);
                    let a = &basis.tbfs()[0];
                    let mut g = a.gaussian().clone();
                    g.centre[0] += 0.4;
                    let m = a.masses();
                    let near = Tbf::continuing(&mut s, g, UPPER, m, vec![], a.carried(), a.signs())
                        .unwrap();
                    basis.add(near);
                    basis.amplitudes = vec![
                        Complex64::new(0.8, 0.0),
                        Complex64::new(0.0, 0.6),
                        Complex64::new(-0.3, 0.1),
                    ];
                    let mut basis = basis.with_propagator(propagator);
                    for _ in 0..(400.0 / dt) as usize {
                        basis.step(&mut s, dt).unwrap();
                    }
                    basis
                };
                let midpoint = go(Propagator::Midpoint);
                let unitary = go(Propagator::Orthonormal { cut: 1e-8 });
                apart.push(distance(midpoint.amplitudes(), unitary.amplitudes()));
            }
            println!("{mode:?}: apart {apart:?}");
            for w in apart.windows(2) {
                let ratio = w[0] / w[1];
                assert!((3.0..=5.0).contains(&ratio), "{apart:?}: ratio {ratio}");
            }
        }
    }

    /// The quadrature's elements (#5009) against a dense quadrature of the
    /// same integrals on the signs-off surrogate, at seeded triples: A and B on
    /// the upper state, C on the lower, B and C in A's convention, drawn on
    /// the wide cut across the spike and on the cone about (8, 0). The cone's
    /// sign convention jumps on the negative x axis, where the adiabatic states
    /// have no single-valued gauge, and the 31-node rule's nodes reach 7 bohr
    /// from the centroid: about (8, 0) none reaches it, and the chain's signs are
    /// the signs-off model's. The diagonals, A–B's energy element and A–C's and B–C's
    /// coupling element (the Hermitian form), the latter mapped onto A's
    /// convention by its `σ_0 σ_1`.
    ///
    /// The bar is the rule's truncation, estimated by the two finer rules:
    /// twice the larger of `|Q_7 − Q_15|` and `|Q_7 − Q_31|`, plus 1e-12 of the
    /// element's size for rounding, and the test asserts that estimate's
    /// premise, that `Q_31` is within half of it of the dense value. Two, not the
    /// next rule alone: the spike makes the integrand analytic only in a strip
    /// `|Im t| < τ = b√c`, where Gauss–Hermite converges as `e^{−2τ√(2n)}` and
    /// not monotonically, so one finer rule can agree with `Q_7` by chance
    /// (seed 101's (1, 1): `|Q_7 − Q_31|` = 1e-8 against an error of 1.5e-7).
    /// The narrow cut (τ = 0.1) is left out: there even `Q_31` is no estimate
    /// of `Q_7`'s error (seed 200's diagonal energy is 3e-5 off at 31 nodes
    /// and 1e-5 from `Q_7`), and the cut's `n=15` and `n=31` rows measure what
    /// that costs the populations instead. The dense quadrature is the
    /// trapezoid rule, whose error on an integrand analytic in a strip of
    /// half-width τ goes as `e^{−2πτ/h}` (on the wide cut τ = 0.5 and
    /// h = 0.002, on the cone τ ≈ 8 and h = 0.05), over ±8 bohr, where
    /// `|χ_i χ_j|` has fallen by e^{−64}.
    #[test]
    fn quadrature_elements_match_a_dense_quadrature() {
        fn dense(
            bra: &Gaussian,
            ket: &Gaussian,
            h: f64,
            half: usize,
            mut f: impl FnMut(&[f64]) -> Complex64,
        ) -> Complex64 {
            let centre = Pair::new(bra, ket).centroid();
            let d = centre.len();
            let side = 2 * half + 1;
            let mut total = Complex64::new(0.0, 0.0);
            for flat in 0..side.pow(d as u32) {
                let r: Vec<f64> = (0..d)
                    .map(|k| {
                        centre[k] + h * ((flat / side.pow(k as u32)) % side) as f64
                            - h * half as f64
                    })
                    .collect();
                total += bra.value(&r).conj() * ket.value(&r) * f(&r);
            }
            total * h.powi(d as i32)
        }

        fn check<M: Diabatic + Clone>(model: M, centre: &[f64], seed: u64, h: f64, half: usize) {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let d = centre.len();
            let draw = |rng: &mut ChaCha8Rng| {
                let mut p = vec![0.0; d];
                p[0] = 20.0;
                Gaussian::new(
                    centre
                        .iter()
                        .map(|c| c + rng.random_range(-0.25..0.25))
                        .collect(),
                    p.iter().map(|p| p + rng.random_range(-1.0..1.0)).collect(),
                    rng.random_range(-3.0..3.0),
                    vec![ALPHA; d],
                )
            };
            let masses = vec![model.mass(); d];
            let m = &masses[..];
            let mut s = Surrogate::new(model.clone(), Signs::Seeded(seed));
            let (ga, gb, gc) = (draw(&mut rng), draw(&mut rng), draw(&mut rng));
            let a = Tbf::new(&mut s, ga.clone(), UPPER, m, vec![]).unwrap();
            let b = Tbf::continuing(&mut s, gb.clone(), UPPER, m, vec![], a.carried(), a.signs())
                .unwrap();
            let c = Tbf::continuing(&mut s, gc.clone(), LOWER, m, vec![], a.carried(), a.signs())
                .unwrap();
            let elements = |n: usize, s: &mut Surrogate<M>| {
                let amplitudes = vec![Complex64::new(1.0, 0.0); 3];
                let mut basis = Basis::new(
                    vec![a.clone(), b.clone(), c.clone()],
                    amplitudes,
                    Coupling::Vector,
                )
                .with_elements(Elements::Quadrature(n));
                basis.step(s, 1e-9).unwrap().start.h
            };
            let (q7, q15, q31) = (
                elements(7, &mut s),
                elements(15, &mut s),
                elements(31, &mut s),
            );

            let mut off = Surrogate::new(model.clone(), Signs::Off);
            let want = Want {
                couplings: vec![(0, 1)],
                overlap: true,
                ..Want::default()
            };
            let (p, _) = off.evaluate(&ga.centre, &want, Some(a.carried())).unwrap();
            let o = p.overlap.unwrap();
            let sigma: f64 = (0..2).map(|k| a.signs()[k] * o[k][k].signum()).product();
            let plain = Want {
                couplings: vec![(0, 1)],
                ..Want::default()
            };
            let mut point = |r: &[f64]| off.evaluate(r, &plain, None).unwrap().0;
            let tbfs = [(&a, &ga), (&b, &gb), (&c, &gc)];
            for (i, j) in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)] {
                let ((ti, gi), (tj, gj)) = (tbfs[i], tbfs[j]);
                let pair = Pair::new(gi, gj);
                let exact = if ti.state() == tj.state() {
                    pair.kinetic(m)
                        + dense(gi, gj, h, half, |r| point(r).energies[ti.state()].into())
                } else {
                    // H_ij = −(1/m) ⟨χ_i| d_10 · ½[(∂χ_j)/χ_j − conj((∂χ_i)/χ_i)] |χ_j⟩.
                    -sigma / m[0]
                        * dense(gi, gj, h, half, |r| {
                            let p = point(r);
                            let d01 = p.coupling(0, 1).unwrap();
                            (0..d)
                                .map(|k| {
                                    -d01[k]
                                        * 0.5
                                        * Complex64::new(
                                            -2.0 * gj.width[k] * (r[k] - gj.centre[k])
                                                + 2.0 * gi.width[k] * (r[k] - gi.centre[k]),
                                            gi.momentum[k] + gj.momentum[k],
                                        )
                                })
                                .sum()
                        })
                };
                let spread = (q7[(i, j)] - q15[(i, j)])
                    .norm()
                    .max((q7[(i, j)] - q31[(i, j)]).norm());
                let floor = 1e-12 * exact.norm();
                assert!(
                    (q31[(i, j)] - exact).norm() <= 0.5 * spread + floor,
                    "seed {seed} ({i}, {j}): the premise, Q31 {} dense {exact} spread {spread:e}",
                    q31[(i, j)]
                );
                assert!(
                    (q7[(i, j)] - exact).norm() <= 2.0 * spread + floor,
                    "seed {seed} ({i}, {j}): Q7 {} dense {exact} bar {:e}",
                    q7[(i, j)],
                    2.0 * spread + floor
                );
            }
        }

        for seed in 0..3 {
            check(Cut::WIDE, &[0.0], 100 + seed, 0.002, 4000);
            check(
                crate::model::Cone::STANDARD,
                &[8.0, 0.0],
                300 + seed,
                0.05,
                160,
            );
        }
    }

    /// #5421, the coincident limit: two TBFs at one centre with momenta 20
    /// and 15, the second continuing the first's convention as a child at
    /// its spawn point does, on one state and on two (mode `Vector`). The
    /// centroid is the shared centre, so [`Elements::Centres`]'s `S`, `H`
    /// and `Ṡ` pieces are [`Elements::Centroid`]'s within 1e-14 relative:
    /// the centroid's own rounding and the two `d`s' (each a stored value
    /// against the centroid's call, the same numbers up to sign).
    #[test]
    fn centres_are_the_centroid_at_one_centre() {
        let mut s = Surrogate::new(Cut::WIDE, Signs::Seeded(45));
        let m = Cut::WIDE.mass();
        for state in [UPPER, LOWER] {
            let a = Tbf::new(
                &mut s,
                gaussian(-0.3, 20.0),
                UPPER,
                &[m],
                vec![(UPPER, LOWER)],
            );
            let a = a.unwrap();
            let b = Tbf::continuing(
                &mut s,
                gaussian(-0.3, 15.0),
                state,
                &[m],
                vec![(state, 1 - state)],
                a.carried(),
                a.signs(),
            )
            .unwrap();
            let tbfs = [a, b];
            let mut at = |elements| {
                let modes = ((Coupling::Vector, elements, 0.0, Flip::Refuse), None);
                let none = HashMap::new();
                pieces(
                    &tbfs,
                    modes,
                    &mut Unnamed(&mut s),
                    None,
                    &none,
                    1.0,
                    End::Now,
                )
                .unwrap()
            };
            let (centres, centroid) = (at(Elements::Centres), at(Elements::Centroid));
            assert!(centres.centroids.is_empty());
            let close = |x: &Matrix, y: &Matrix| {
                x.data
                    .iter()
                    .zip(&y.data)
                    .all(|(x, y)| (x - y).norm() <= 1e-14 * y.norm())
            };
            assert!(close(&centres.s, &centroid.s));
            assert!(close(&centres.sdot, &centroid.sdot));
            assert!(
                close(&centres.same, &centroid.same),
                "{:?} against {:?}",
                centres.same,
                centroid.same
            );
            assert!(
                close(&centres.cross, &centroid.cross),
                "{:?} against {:?}",
                centres.cross,
                centroid.cross
            );
            let off = if state == UPPER {
                centroid.same[(0, 1)]
            } else {
                centroid.cross[(0, 1)]
            };
            assert!(off.norm() > 0.0, "the pair's element is not zero");
        }
    }

    /// #5421: under [`Elements::Centres`] in mode `Vector`, a basis of two
    /// initial TBFs is refused by name: nothing relates their conventions.
    #[test]
    #[should_panic(expected = "Elements::Centres in mode Vector takes one initial TBF, not 2")]
    fn centres_refuse_two_initial_tbfs_in_mode_vector() {
        let (_, basis) = two(Cut::WIDE, -0.3, Coupling::Vector, 46);
        let _ = basis.with_elements(Elements::Centres);
    }

    /// Three diabatic states in two coordinates of unequal masses, each a block
    /// of its own, on linear surfaces 0.02 apart, with a potential
    /// `W_IJ = w0 + slope · r` of seeded entries between them.
    fn diabats(rng: &mut ChaCha8Rng, slope: f64) -> LvcSurrogate {
        let mut symmetric = |diagonal: f64, off: f64| -> Vec<Vec<f64>> {
            let mut entry = |i: usize, j: usize| match i == j {
                true => diagonal * i as f64 + 0.001 * rng.random_range(-1.0..1.0),
                false => off * rng.random_range(-1.0..1.0),
            };
            let low: Vec<Vec<f64>> = (0..3)
                .map(|i| (0..=i).map(|j| entry(i, j)).collect())
                .collect();
            (0..3)
                .map(|i| (0..3).map(|j| low[i.max(j)][i.min(j)]).collect())
                .collect()
        };
        let w0 = symmetric(0.02, 0.01);
        let w1 = [symmetric(0.0, slope), symmetric(0.0, slope)];
        let k = [vec![0.004, 0.001], vec![0.001, 0.002]];
        let model = Lvc::new(vec![1800.0, 600.0], &k, &w0, &w1).unwrap();
        LvcSurrogate::new(model, Signs::Seeded(rng.random()))
            .with_blocks(&[vec![0], vec![1], vec![2]])
            .unwrap()
    }

    /// `count` seeded TBFs within ±0.4 bohr and ±2 of momentum of one another
    /// (at one momentum if `together`), TBF i on state `i mod 3`, each continuing
    /// the first's convention, in a basis that began with the first.
    fn drawn(
        s: &mut Counted<LvcSurrogate>,
        rng: &mut ChaCha8Rng,
        (count, together): (usize, bool),
        (mode, elements): (Coupling, Elements),
    ) -> Basis<Vectors> {
        let masses = s.inner.model().masses().to_vec();
        let mut draw = |i: usize| {
            let spread = if together { 0.0 } else { 2.0 };
            let mut two = |half: f64| [half, half].map(|h| h * rng.random_range(-1.0..1.0));
            let (r, p, w) = (two(0.4), two(1.0), two(0.2));
            let p = [10.0, -5.0].iter().zip(p).map(|(x, y)| x + spread * y);
            let width = w.iter().map(|w| ALPHA + w).collect();
            Gaussian::new(r.to_vec(), p.collect(), 0.3 * i as f64, width)
        };
        // The states of its own block.
        let inside = |state: usize| {
            let others = (0..3).filter(|&k| k != state && mode != Coupling::Overlap);
            let coupled = others.filter(|&k| Electronic::derivative_coupled(s, state, k));
            coupled.map(|k| (state, k)).collect::<Vec<_>>()
        };
        let stored: Vec<_> = (0..3).map(inside).collect();
        let first = Tbf::new(&mut Lit(s), draw(0), 0, &masses, stored[0].clone()).unwrap();
        let one = vec![Complex64::new(1.0, 0.0)];
        let mut basis = Basis::new(vec![first.clone()], one, mode).with_elements(elements);
        for i in 1..count {
            let (g, state) = (draw(i), i % 3);
            let t = first.followed(s, g, state, stored[state].clone()).unwrap();
            basis.add(t);
        }
        basis
    }

    /// `W_IJ(r)` of diabatic states I and J in TBF `t`'s convention.
    fn diabatic(s: &LvcSurrogate, t: &Tbf<Vectors>, (i, j): (usize, usize), r: &[f64]) -> f64 {
        let sign = |k: usize| t.signs()[k] * t.carried().0[4 * k];
        sign(i) * sign(j) * s.model().w(r)[3 * i + j]
    }

    /// The potential's elements at zeroth order, at 600 seeded pairs:
    /// `S W(R_c)` under `Centroid` and `S ½[W(R_i) + W(R_j)]` under `Centres`
    /// (which a centroid's call skipped by the screen falls back to). With a
    /// constant `W` both are `S W` within the issue's 1e-14 relative; with a
    /// linear one, within 1e-14 of `|S|` times the 0.03 its terms add to. No
    /// `d_IJ` is asked for, and a step makes one evaluation a TBF, and under
    /// `Centroid` one a pair at each end it assembles.
    #[test]
    fn potential_elements_at_the_centroid_and_the_centres() {
        let mut rng = ChaCha8Rng::seed_from_u64(6828);
        let (mut worst, mut moved) = ([0.0_f64; 2], 0.0_f64);
        for trial in 0..600 {
            let mode = [Coupling::Vector, Coupling::Overlap][trial % 2];
            let (elements, screen, calls) = [
                (Elements::Centroid, 0.0, 4),
                (Elements::Centres, 0.0, 2),
                (Elements::Centroid, 2.0, 2),
            ][trial / 2 % 3];
            let constant = trial < 300;
            let model = diabats(&mut rng, if constant { 0.0 } else { 0.01 });
            let mut s = Counted::new(model);
            let mut basis =
                drawn(&mut s, &mut rng, (2, false), (mode, elements)).with_screen(screen);
            let before = s.count.total;
            let [a, b] = [basis.tbfs()[0].clone(), basis.tbfs()[1].clone()];
            let h = basis.step(&mut s, 1e-9).unwrap().start.h;
            assert_eq!((s.count.total - before, s.count.coupling), (calls, 0));

            let pair = Pair::new(a.gaussian(), b.gaussian());
            let at = |r: &[f64]| diabatic(&s.inner, &a, (0, 1), r);
            let centroid = at(&pair.centroid());
            let centres = 0.5 * (at(&a.gaussian().centre) + at(&b.gaussian().centre));
            let w = if calls == 4 { centroid } else { centres };
            let scale = pair.overlap().norm() * if constant { w.abs() } else { 0.03 };
            let error = (h[(0, 1)] - w * pair.overlap()).norm();
            worst[usize::from(!constant)] = worst[usize::from(!constant)].max(error / scale);
            if !constant {
                moved = moved.max((centroid - centres).abs());
            }
        }
        println!("constant, linear: {worst:?} relative; the two rules up to {moved:e} apart");
        assert!(worst.iter().all(|&x| x <= 1e-14), "{worst:?}");
        assert!(moved > 1e-4, "the two rules differ: {moved:e}");
    }

    /// A linear `W_IJ` under quadrature against `⟨χ_i|w0 + w1·r|χ_j⟩ = w0 S +
    /// Σ_k w1_k ⟨r_k⟩`, the pair's first moment, within the issue's 1e-12
    /// (absolute; the elements are up to about 0.01), 50 seeded pairs a mode
    /// and a rule.
    ///
    /// An n-node rule is exact on a linear function at one momentum, whatever
    /// n ≥ 2 (every rule here is odd, so 3 is the first). A momentum difference
    /// puts `e^{iωt}` beside it, which no finite rule integrates exactly:
    /// 31 nodes hold it, and with fewer the bar gains the rule's own
    /// [`quadrature::truncation`] of each coordinate, `|S| e^{ω²/4}` times it,
    /// on `W`'s terms.
    #[test]
    fn a_linear_potential_by_quadrature_is_the_closed_form() {
        let mut rng = ChaCha8Rng::seed_from_u64(6829);
        for (n, together) in [(3, true), (5, true), (31, false), (3, false), (7, false)] {
            let (mut worst, mut largest) = (0.0_f64, 0.0_f64);
            for trial in 0..100 {
                let mode = [Coupling::Vector, Coupling::Overlap][trial % 2];
                let mut s = Counted::new(diabats(&mut rng, 0.01));
                let modes = (mode, Elements::Quadrature(n));
                let mut basis = drawn(&mut s, &mut rng, (2, together), modes);
                let [a, b] = [basis.tbfs()[0].clone(), basis.tbfs()[1].clone()];
                let h = basis.step(&mut s, 1e-9).unwrap().start.h[(0, 1)];
                assert_eq!((basis.record().fallbacks, basis.record().unsigned), (0, 0));
                assert_eq!(s.count.coupling, 0);

                let (gi, gj) = (a.gaussian(), b.gaussian());
                let pair = Pair::new(gi, gj);
                let w = |r: &[f64]| diabatic(&s.inner, &a, (0, 1), r);
                let w0 = w(&[0.0; 2]);
                let w1 = [w(&[1.0, 0.0]) - w0, w(&[0.0, 1.0]) - w0];
                let moments = pair.position();
                let exact = w0 * pair.overlap() + w1[0] * moments[0] + w1[1] * moments[1];
                let mut bar = 1e-12;
                if n != 31 {
                    // Both coordinates' factors to first order in the rule's
                    // error, and the product of the two errors with it.
                    let nodes = quadrature::nodes(gi, gj, n).unwrap();
                    let c = [0, 1].map(|k| gi.width[k] + gj.width[k]);
                    let omega =
                        [0, 1].map(|k| (gj.momentum[k] - gi.momentum[k]).abs() / c[k].sqrt());
                    let error = |k: usize, j| {
                        (0.25 * omega[k] * omega[k]).exp()
                            * quadrature::truncation(omega[k], nodes.counts[k], j)
                    };
                    let centre = w(&pair.centroid()).abs();
                    let (e, f) = ([error(0, 0), error(1, 0)], [error(0, 1), error(1, 1)]);
                    let both = e[0] + e[1] + e[0] * e[1];
                    let slopes: f64 = (0..2)
                        .map(|k| {
                            let l = 1 - k;
                            let first = f[k] * (1.0 + e[l]) + 0.5 * omega[k] * e[l];
                            w1[k].abs() * first / c[k].sqrt()
                        })
                        .sum();
                    bar += pair.overlap().norm() * (centre * both + slopes);
                }
                let error = (h - exact).norm();
                assert!(error <= bar, "n {n}: {h} against {exact}, bar {bar:e}");
                worst = worst.max(error);
                largest = largest.max(exact.norm());
            }
            println!("n {n}, one momentum {together}: {worst:e}, elements to {largest:e}");
            assert!(largest > 1e-3);
        }
    }

    /// States 0 and 1 one block, 2 another, five TBFs over the three, 20 steps
    /// of 5 a.u., every mode, every `Elements` it takes: `H` is Hermitian within 1e-14
    /// of its largest element at both ends of each step, a pair inside the block
    /// has its derivative coupling, one across the potential, and no `d` across
    /// is asked for (the backend would refuse it). A checkpoint of the basis
    /// steps on to the same bits.
    #[test]
    fn h_is_hermitian_with_a_potential() {
        for mode in [Coupling::Vector, Coupling::Overlap, Coupling::Crude] {
            for elements in [
                Elements::Centroid,
                Elements::Centres,
                Elements::Quadrature(3),
            ] {
                if mode == Coupling::Crude && elements != Elements::Centroid {
                    continue;
                }
                let mut rng = ChaCha8Rng::seed_from_u64(6830);
                let model = diabats(&mut rng, 0.004)
                    .with_blocks(&[vec![0, 1], vec![2]])
                    .unwrap();
                let mut s = Counted::new(model);
                let mut basis = drawn(&mut s, &mut rng, (5, false), (mode, elements));
                let mut worst = 0.0_f64;
                let mut largest = [0.0_f64; 3];
                for _ in 0..20 {
                    let step = basis.step_overlapping(&mut s, 5.0).unwrap();
                    for h in [&step.start.h, &step.end.h] {
                        worst = worst.max(h.hermiticity() / h.max_abs());
                        for (x, ij) in largest.iter_mut().zip([(0, 1), (0, 2), (1, 2)]) {
                            *x = x.max(h[ij].norm());
                        }
                    }
                }
                println!("{mode:?} {elements:?}: {worst:e}, elements to {largest:?}");
                assert!(largest[0] > 1e-7, "the derivative coupling: {largest:?}");
                assert!(largest[1] > 1e-6, "the potential: {largest:?}");
                assert!(largest[2] > 1e-6, "the potential: {largest:?}");
                assert!(worst <= 1e-14, "{mode:?} {elements:?}: {worst:e}");
                assert_eq!(basis.record().unsigned, 0);

                let put = |v: &Vectors| s.carried_out(v);
                let mut w = checkpoint::Writer::new(&put);
                w.field("basis", &basis);
                let body = w.finish();
                let get = |b: &[u8]| s.carried_in(b);
                let mut back: Basis<Vectors> =
                    checkpoint::Reader::new(&body, &get).field("basis").unwrap();
                let again = back.step_overlapping(&mut s.clone(), 5.0).unwrap();
                assert_eq!(again, basis.step_overlapping(&mut s, 5.0).unwrap());
                assert_eq!(back.amplitudes(), basis.amplitudes());
            }
        }
    }

    /// Two TBFs that are one Gaussian on two flat degenerate states with a
    /// constant `W`: `S^χ = 1` throughout, so state 1 holds `sin²(Wt)`, here over
    /// two periods. The bar is the midpoint rule's, `steps × (W dt)³ / 12`.
    #[test]
    fn a_constant_potential_turns_the_populations() {
        let (w, dt) = (0.01, 2.0);
        for mode in [Coupling::Vector, Coupling::Overlap, Coupling::Crude] {
            for elements in [
                Elements::Centroid,
                Elements::Centres,
                Elements::Quadrature(3),
            ] {
                if mode == Coupling::Crude && elements != Elements::Centroid {
                    continue;
                }
                let flat = [vec![0.0; 2], vec![0.0; 2]];
                let w0 = [vec![0.1, w], vec![w, 0.1]];
                let model = Lvc::new(vec![1800.0], &[vec![0.0]], &w0, &[flat.to_vec()]).unwrap();
                let mut s = LvcSurrogate::new(model, Signs::Seeded(6831))
                    .with_blocks(&[vec![0], vec![1]])
                    .unwrap();
                let g = gaussian(0.2, 15.0);
                let m = &[1800.0];
                let a = Tbf::new(&mut s, g.clone(), 0, m, vec![]).unwrap();
                let (c, signs) = (a.carried().clone(), a.signs().to_vec());
                let b = Tbf::continuing(&mut s, g, 1, m, vec![], &c, &signs).unwrap();
                let mut basis = Basis::new(vec![a], vec![Complex64::new(1.0, 0.0)], mode)
                    .with_elements(elements)
                    .with_propagator(Propagator::Orthonormal { cut: 1e-8 });
                basis.add(b);
                let mut worst = 0.0_f64;
                for n in 1..=320 {
                    basis.step_overlapping(&mut s, dt).unwrap();
                    let exact = (w * n as f64 * dt).sin().powi(2);
                    let error = (basis.populations(2)[1] - exact).abs();
                    let bar = n as f64 * (w * dt).powi(3) / 12.0;
                    assert!(error <= bar, "step {n}: {error:e} of {bar:e}");
                    worst = worst.max(error);
                }
                println!("{mode:?} {elements:?}: {worst:e}");
            }
        }
    }

    /// Mode `Crude`'s matrices over three diabats with a constant `W` between them
    /// (#7070), at 40 draws of four TBFs, their centres, momenta and widths seeded,
    /// against `Elements::Quadrature(31)`'s `⟨χ_i|W_IJ|χ_j⟩` and energies: the
    /// states turn between no two centres and the model's one `K` is given, so
    /// that the crude elements are exact, and what is left is the quadrature's
    /// error, within the issue's 1e-9. The TBFs of the crude basis each have
    /// the signs of a call of their own, those of the other one convention; each
    /// element differs by its two TBFs' own states' signs and no more.
    #[test]
    fn crude_potential_elements_are_the_quadratures() {
        let mut rng = ChaCha8Rng::seed_from_u64(7070);
        let (mut worst, mut largest) = ([0.0_f64; 3], 0.0_f64);
        for _ in 0..40 {
            let mut s = Counted::new(diabats(&mut rng, 0.0));
            let modes = (Coupling::Vector, Elements::Quadrature(31));
            let mut exact = drawn(&mut s, &mut rng, (4, false), modes);
            let masses = s.inner.model().masses().to_vec();
            let own = |s: &mut Counted<LvcSurrogate>, t: &Tbf<Vectors>| {
                Tbf::new(s, t.gaussian().clone(), t.state(), &masses, vec![]).unwrap()
            };
            let tbfs: Vec<_> = exact.tbfs().iter().map(|t| own(&mut s, t)).collect();
            // A block of one state is its diabatic state, times this.
            let sign = |t: &Tbf<Vectors>| t.signs()[t.state()] * t.carried().0[4 * t.state()];
            let signs: Vec<f64> = (exact.tbfs().iter().zip(&tbfs))
                .map(|(a, b)| sign(a) * sign(b))
                .collect();
            let c = exact.amplitudes().to_vec();
            let mut basis =
                Basis::new(tbfs, c, Coupling::Crude).with_curvature(s.inner.model().k().to_vec());
            let e = exact.step(&mut s, 1e-9).unwrap().start;
            assert_eq!((exact.record().fallbacks, exact.record().unsigned), (0, 0));
            let (total, overlaps) = (s.count.total, s.count.overlaps);
            let m = basis.step_overlapping(&mut s, 1e-9).unwrap().start;
            // The four TBFs' steps, and an overlap a pair at either end.
            assert_eq!(s.count.total - total, 4);
            assert_eq!(s.count.overlaps - overlaps, 12);
            for (i, j) in (0..4).flat_map(|i| (0..4).map(move |j| (i, j))) {
                let sign = signs[i] * signs[j];
                let off = [(&e.s, &m.s), (&e.h, &m.h), (&e.sdot, &m.sdot)]
                    .map(|(e, m)| (sign * m[(i, j)] - e[(i, j)]).norm());
                (0..3).for_each(|k| worst[k] = worst[k].max(off[k]));
                if exact.tbfs()[i].state() != exact.tbfs()[j].state() {
                    largest = largest.max(e.h[(i, j)].norm());
                }
            }
        }
        println!("S, H, Ṡ off by {worst:?}, the potential's elements to {largest:e}");
        assert!(worst.iter().all(|&x| x <= 1e-9), "{worst:?}");
        assert!(largest > 1e-3, "{largest:e}");
    }

    /// A potential of zeros is none, to the bit: the same three diabats as one
    /// block and as three, five TBFs, 20 steps in mode `Crude`.
    #[test]
    fn a_crude_potential_of_zeros_is_none() {
        let w0: Vec<Vec<f64>> = (0..3)
            .map(|i| {
                (0..3)
                    .map(|j| if i == j { 0.02 * i as f64 } else { 0.0 })
                    .collect()
            })
            .collect();
        let slope = |x: f64| -> Vec<Vec<f64>> {
            let of = |i, j| if i == j { x * (i as f64 - 0.7) } else { 0.0 };
            (0..3).map(|i| (0..3).map(|j| of(i, j)).collect()).collect()
        };
        let k = [vec![0.004, 0.001], vec![0.001, 0.002]];
        let w1 = [slope(0.002), slope(-0.001)];
        let model = Lvc::new(vec![1800.0, 600.0], &k, &w0, &w1).unwrap();
        let ran = |blocks: &[Vec<usize>]| {
            let s = LvcSurrogate::new(model.clone(), Signs::Seeded(7071));
            let mut s = Counted::new(s.with_blocks(blocks).unwrap());
            let mut rng = ChaCha8Rng::seed_from_u64(7072);
            let modes = (Coupling::Crude, Elements::Centroid);
            let mut basis = drawn(&mut s, &mut rng, (5, false), modes);
            let has = basis.tbfs()[0].point().potential.is_some();
            assert_eq!(has, blocks.len() > 1);
            let steps: Vec<Step> = (0..20)
                .map(|_| basis.step_overlapping(&mut s, 5.0).unwrap())
                .collect();
            (steps, basis.amplitudes().to_vec())
        };
        assert_eq!(ran(&[vec![0], vec![1], vec![2]]), ran(&[vec![0, 1, 2]]));
    }

    fn pulse(amplitude: f64, envelope: Envelope, omega: f64) -> Pulse {
        Pulse {
            amplitude,
            envelope,
            omega,
            centre: 0.0,
            phase: 0.0,
        }
    }

    /// Two flat surfaces `gap` apart with dipoles `mu`, one block each if
    /// `apart`, and one Gaussian on each, the lower one's amplitude 1, under
    /// `field`.
    fn flat(
        gap: f64,
        mu: &[Vec<Vec<f64>>],
        apart: bool,
        (mode, elements): (Coupling, Elements),
        field: (Pulse, [f64; 3]),
    ) -> (LvcSurrogate, Basis<Vectors>) {
        let none = vec![vec![0.0; 2]; 2];
        let w0 = [vec![0.1, 0.0], vec![0.0, 0.1 + gap]];
        let model = Lvc::new(vec![1800.0], &[vec![0.0]], &w0, &[none]).unwrap();
        let blocks = if apart {
            vec![vec![0], vec![1]]
        } else {
            vec![vec![0, 1]]
        };
        let mut s = LvcSurrogate::new(model, Signs::Seeded(6840))
            .with_blocks(&blocks)
            .and_then(|s| s.with_dipole(mu))
            .unwrap();
        let pairs = |i: usize| match mode {
            Coupling::Vector | Coupling::Crude if !apart => vec![(i, 1 - i)],
            _ => vec![],
        };
        let g = gaussian(0.2, 15.0);
        let a = Tbf::new(&mut Lit(&mut s), g.clone(), 0, &[1800.0], pairs(0)).unwrap();
        let b = a.followed(&mut s, g, 1, pairs(1)).unwrap();
        let mut basis = Basis::new(vec![a], vec![Complex64::new(1.0, 0.0)], mode)
            .with_elements(elements)
            .with_field(field);
        basis.add(b);
        (s, basis)
    }

    /// #6840's closed form: two flat surfaces Δ apart under a constant field, a
    /// TBF on each at one centre. The two Gaussians stay one, so state 1 holds
    /// Rabi's `4V²/Ω² sin²(Ωt/2)`, `Ω² = Δ'² + 4V²`, with `V` the transition
    /// dipole's part (component 0) and `Δ'` the gap the states' own dipoles
    /// (component 1) leave: 0.002 of Δ = 0.003. Bar 1e-8, over one cycle, in
    /// 20000 steps and in 4 of 5000 substeps, whose element turns by 2 radians a
    /// step (#6976).
    ///
    /// The error is the amplitude step's: the element between the two turns by
    /// `Δ h` a substep, whose midpoint overstates it by `(Δ h)²/24` = 7e-9 of
    /// itself, and the population by twice that, 4e-9. A line across the step
    /// would keep `sinc²(Δ dt / 2)` = 0.71 of it in the 4.
    #[test]
    fn a_constant_field_on_flat_surfaces_is_rabis_formula() {
        let mu = [
            vec![vec![0.0, 0.8], vec![0.8, 0.0]],
            vec![vec![0.5, 0.0], vec![0.0, 1.5]],
        ];
        let field = (pulse(1e-3, Envelope::Constant, 0.0), [0.75, 1.0, 0.0]);
        let (gap, v): (f64, f64) = (0.002, 6e-4);
        let rabi = gap.hypot(2.0 * v);
        let modes = [
            (Coupling::Vector, Elements::Centroid, Propagator::Midpoint),
            (Coupling::Overlap, Elements::Centres, Propagator::Midpoint),
            (
                Coupling::Overlap,
                Elements::Centroid,
                Propagator::Orthonormal { cut: 1e-8 },
            ),
            (Coupling::Crude, Elements::Centroid, Propagator::Midpoint),
            (
                Coupling::Crude,
                Elements::Centroid,
                Propagator::Orthonormal { cut: 1e-8 },
            ),
        ];
        let of = |of| [(20_000, 1), (4, 5_000)].map(|steps| (of, steps));
        for ((mode, elements, propagator), (steps, substeps)) in modes.into_iter().flat_map(of) {
            let dt = std::f64::consts::TAU / rabi / f64::from(steps);
            let (mut s, basis) = flat(gap + 0.001, &mu, false, (mode, elements), field);
            let mut basis = basis.with_propagator(propagator).with_substeps(substeps);
            let (mut worst, mut top) = (0.0_f64, 0.0_f64);
            for n in 1..=steps {
                basis.step_overlapping(&mut s, dt).unwrap();
                let exact = (2.0 * v / rabi * (0.5 * rabi * f64::from(n) * dt).sin()).powi(2);
                let p = basis.populations(2);
                worst = worst
                    .max((p[1] - exact).abs())
                    .max((p[0] + exact - 1.0).abs());
                top = top.max(p[1]);
            }
            println!(
                "{mode:?} {elements:?} {propagator:?}, {steps} steps of {substeps}: {worst:e} \
                 off, up to {top:.4}"
            );
            assert!(top > 0.2, "{top}");
            assert!(worst <= 1e-8, "{mode:?} {elements:?}: {worst:e}");
        }
    }

    /// The turn taken out is the overlap's, not the two `γ`'s alone, whose
    /// kinetic energies the momenta's part takes back (`note.md` §9). Two free
    /// Gaussians of momenta 15 and 19 on surfaces 0.05 apart, over 40 a.u.: their
    /// overlap turns by the gap alone, 2 radians to 1e-12, where the phases turn
    /// by another 1.5, and an element that is that overlap is off at the midpoint
    /// by no more than its size changes over the step.
    #[test]
    fn the_turn_taken_out_is_the_overlaps() {
        let (gap, dt) = (0.05, 40.0);
        let mu = [vec![vec![0.0, 1.0], vec![1.0, 0.0]]];
        let light = (pulse(1.0, Envelope::Constant, 0.0), [1.0, 0.0, 0.0]);
        let of = (Coupling::Overlap, Elements::Centres);
        let (mut s, basis) = flat(gap, &mu, true, of, light);
        let a = basis.tbfs[0].clone();
        let b = a.followed(&mut s, gaussian(0.2, 19.0), 1, vec![]).unwrap();
        let mut at = vec![vec![a, b]];
        for _ in 0..2 {
            let mut tbfs = at[at.len() - 1].clone();
            for t in &mut tbfs {
                t.step(&mut s, 0.5 * dt).unwrap();
            }
            at.push(tbfs);
        }
        let turns = turns([&at[0], &at[2]]);
        assert!((turns[1] + gap * dt).abs() <= 1e-12, "{turns:?}");
        let phase = |k: usize| at[k][1].gaussian().phase - at[k][0].gaussian().phase;
        let alone = phase(2) - phase(0);
        assert!((alone - turns[1]).abs() > 1.5, "{alone}");

        let overlap = |k: usize| Pair::new(at[k][0].gaussian(), at[k][1].gaussian()).overlap();
        let element = |k| {
            let mut m = Matrix::zeros(2);
            hermitian(&mut m, (0, 1), overlap(k));
            m
        };
        let drive = Drive {
            ends: [element(0), element(2)],
            turns,
            strengths: vec![1.0],
        };
        let got = drive.within(|d| d, |d| d);
        assert!(got[0].hermiticity() <= 1e-15);
        let (error, change) = (
            (got[0][(0, 1)] + overlap(1)).norm(),
            (overlap(2).norm() - overlap(0).norm()).abs(),
        );
        println!("{error:e} off, of a change of {change:e}; the phases turn by {alone}");
        assert!(change < 1e-2 && error <= change, "{error:e}, {change:e}");
    }

    /// On two degenerate flat surfaces the generators at all times commute, so
    /// state 1 holds `sin²(μ Σ_j h ε(t_j))` over the substeps' midpoints `t_j`,
    /// to rounding (1e-12), whatever the step: here 20 a.u. of a carrier whose
    /// period is 31, in 1 and in 4 substeps, stopped a quarter into the pulse.
    /// The two are apart, and a field read at a step's ends or its middle alone
    /// is neither; each `Elements`, mode and propagator.
    #[test]
    fn each_substep_reads_the_field_at_its_own_midpoint() {
        let mu = [vec![vec![0.3, 0.8], vec![0.8, 0.3]]];
        let light = Pulse {
            centre: 400.0,
            ..pulse(0.01, Envelope::SinSquared { duration: 800.0 }, 0.2)
        };
        let dt = 20.0;
        let area = |substeps: usize| -> f64 {
            let h = dt / substeps as f64;
            let at = |j| h * light.at((j as f64 + 0.5) * h);
            0.8 * (0..11 * substeps).map(at).sum::<f64>()
        };
        let apart = (area(1).sin().powi(2) - area(4).sin().powi(2)).abs();
        assert!(apart > 1e-3, "{apart:e}");
        for mode in [Coupling::Vector, Coupling::Overlap, Coupling::Crude] {
            for elements in [
                Elements::Centroid,
                Elements::Centres,
                Elements::Quadrature(3),
            ] {
                if mode == Coupling::Crude && elements != Elements::Centroid {
                    continue;
                }
                for propagator in [Propagator::Midpoint, Propagator::Orthonormal { cut: 1e-8 }] {
                    for substeps in [1, 4] {
                        let of = (mode, elements);
                        let (mut s, basis) = flat(0.0, &mu, true, of, (light, [1.0, 0.0, 0.0]));
                        let mut basis = basis.with_substeps(substeps).with_propagator(propagator);
                        for _ in 0..11 {
                            basis.step_overlapping(&mut s, dt).unwrap();
                        }
                        let (got, exact) = (basis.populations(2)[1], area(substeps).sin().powi(2));
                        let error = (got - exact).abs();
                        assert!(
                            error <= 1e-12,
                            "{of:?} {propagator:?} {substeps}: {error:e}"
                        );
                    }
                }
            }
        }
    }

    /// What a field adds to `H`: `−ε(t) S^χ_ij Σ_c μ^c_IJ e_c`, `μ` at the
    /// centroid or the mean of the two centres (which a screened centroid
    /// falls back to), on every pair and the diagonal, at both ends' own times.
    /// Five TBFs over three states of two blocks whose dipoles turn with r, 40
    /// seeded bases; and under quadrature at one momentum, with blocks of one
    /// state, whose dipole is constant. Within 1e-14 of the element's terms:
    /// `H` is up to 0.3 there, its difference taken. `H` stays Hermitian, and
    /// no pair asks for more evaluations but one of two states that made none.
    #[test]
    fn the_fields_elements_are_the_dipoles() {
        let mu = [
            vec![
                vec![0.5, 0.1, -0.7],
                vec![0.1, -0.2, 0.3],
                vec![-0.7, 0.3, 0.9],
            ],
            vec![
                vec![0.1, 0.4, 0.2],
                vec![0.4, -0.6, 0.3],
                vec![0.2, 0.3, 0.6],
            ],
        ];
        let along = [0.6, -0.8, 0.0];
        let light = Pulse {
            phase: 0.4,
            ..pulse(0.05, Envelope::Constant, 0.3)
        };
        let mut rng = ChaCha8Rng::seed_from_u64(6842);
        let mut worst = 0.0_f64;
        let mut turned = 0.0_f64;
        for trial in 0..40 {
            let mode = [Coupling::Vector, Coupling::Overlap][trial % 2];
            let (elements, screen, blocks) = [
                (Elements::Centroid, 0.0, vec![vec![0, 1], vec![2]]),
                (Elements::Centres, 0.0, vec![vec![0, 1], vec![2]]),
                (Elements::Centroid, 2.0, vec![vec![0, 1], vec![2]]),
                (
                    Elements::Quadrature(3),
                    0.0,
                    vec![vec![0], vec![1], vec![2]],
                ),
            ][trial / 2 % 4]
                .clone();
            let node = matches!(elements, Elements::Quadrature(_));
            let model = diabats(&mut rng, 0.004)
                .with_blocks(&blocks)
                .and_then(|s| s.with_dipole(&mu))
                .unwrap();
            let mut s = Counted::new(model);
            let dark = drawn(&mut s, &mut rng, (5, node), (mode, elements)).with_screen(screen);
            let mut lit = dark.clone().with_field((light, along));
            lit.stand(7.0);
            let mut dark = dark;
            let before = lit.tbfs().to_vec();
            let mut other = s.clone();
            let with = lit.step(&mut s, 2.0).unwrap();
            let without = dark.step(&mut other, 2.0).unwrap();
            assert_eq!(
                s.count, other.count,
                "the potential's calls are the field's"
            );
            for (tbfs, h, h0, t) in [
                (&before[..], &with.start.h, &without.start.h, 7.0),
                (lit.tbfs(), &with.end.h, &without.end.h, 9.0),
            ] {
                assert!(h.hermiticity() <= 1e-14 * h.max_abs());
                // `μ_IJ(r)` in TBF 0's convention, which all follow.
                let mut dipole = |i: usize, j: usize, r: &[f64]| {
                    let want = Want {
                        overlap: true,
                        dipoles: true,
                        ..Want::default()
                    };
                    let (mut p, _) = s.evaluate(r, &want, Some(tbfs[0].carried())).unwrap();
                    let o = p.overlap.take().unwrap();
                    let sign = |k: usize| tbfs[0].signs()[k] * o[k][k].signum();
                    p.sign(&[sign(0), sign(1), sign(2)]);
                    let of = p.dipoles.unwrap();
                    turned = turned.max((of[0][0][0] - mu[0][0][0]).abs());
                    along[0] * of[0][i][j] + along[1] * of[1][i][j]
                };
                for (a, ta) in tbfs.iter().enumerate() {
                    for (b, tb) in tbfs.iter().enumerate() {
                        let (i, j) = (ta.state(), tb.state());
                        let pair = Pair::new(ta.gaussian(), tb.gaussian());
                        let m = if elements == Elements::Centroid && screen == 0.0 {
                            dipole(i, j, &pair.centroid())
                        } else {
                            let at = |t: &Tbf<Vectors>| t.gaussian().centre.clone();
                            0.5 * (dipole(i, j, &at(ta)) + dipole(i, j, &at(tb)))
                        };
                        let exact = -light.at(t) * m * pair.overlap();
                        let error = (h[(a, b)] - h0[(a, b)] - exact).norm();
                        worst = worst.max(error);
                    }
                }
            }
        }
        println!("{worst:e}; the dipoles turn by up to {turned}");
        assert!(turned > 1e-3, "{turned:e}");
        assert!(worst <= 1e-14, "{worst:e}");
    }

    /// What a field adds to `H` in mode `Crude` (#7076), `−ε(t)` times the integral
    /// of a constant dipole with a moment of each state and two components: five
    /// TBFs' centres, momenta, widths and signs seeded, 40 draws, over three states
    /// in blocks of three, of two and of one, at both ends' own times. Against
    /// Gauss–Hermite nodes over each pair's product, the two states frozen at their
    /// own centres, within the issue's 1e-9: the element is exact, two TBFs on one
    /// state and one with itself among them. `H` stays Hermitian, `S` and `Ṡ` are
    /// the run's without the field to the bit, and so are the calls. Not the
    /// centres' mean of `μ_IJ`, which leaves out the turn between them, nor the
    /// states' own moments left out.
    #[test]
    fn a_crude_basis_under_a_field_is_the_quadratures() {
        use crate::quadrature::nodes;
        let mu = [
            vec![
                vec![0.5, 0.1, -0.7],
                vec![0.1, -0.2, 0.3],
                vec![-0.7, 0.3, 0.9],
            ],
            vec![
                vec![0.1, 0.4, 0.2],
                vec![0.4, -0.6, 0.3],
                vec![0.2, 0.3, 0.6],
            ],
        ];
        let along = [0.6, -0.8, 0.0];
        let light = Pulse {
            phase: 0.4,
            ..pulse(0.05, Envelope::Constant, 0.3)
        };
        let mut rng = ChaCha8Rng::seed_from_u64(7076);
        let (mut worst, mut mean, mut moments) = (0.0_f64, 0.0_f64, 0.0_f64);
        for trial in 0..40 {
            let blocks = [
                vec![vec![0, 1, 2]],
                vec![vec![0, 1], vec![2]],
                vec![vec![0], vec![1], vec![2]],
            ][trial % 3]
                .clone();
            let model = diabats(&mut rng, 0.004)
                .with_blocks(&blocks)
                .and_then(|s| s.with_dipole(&mu))
                .unwrap();
            let mut s = Counted::new(model);
            let modes = (Coupling::Crude, Elements::Centroid);
            let mut dark = drawn(&mut s, &mut rng, (5, false), modes);
            let mut lit = dark.clone().with_field((light, along));
            lit.stand(7.0);
            let before = lit.tbfs().to_vec();
            let mut other = s.clone();
            let with = lit.step_overlapping(&mut s, 2.0).unwrap();
            let without = dark.step_overlapping(&mut other, 2.0).unwrap();
            assert_eq!(s.count, other.count);
            for (tbfs, m, m0, t) in [
                (&before[..], &with.start, &without.start, 7.0),
                (lit.tbfs(), &with.end, &without.end, 9.0),
            ] {
                assert!(m.h.hermiticity() <= 1e-14 * m.h.max_abs());
                assert_eq!((&m.s.data, &m.sdot.data), (&m0.s.data, &m0.sdot.data));
                // A TBF's state K in the model's basis, with the TBF's sign.
                let state = |t: &Tbf<Vectors>, k: usize| -> [f64; 3] {
                    std::array::from_fn(|a| t.signs()[k] * t.carried().0[3 * a + k])
                };
                // `Σ_c e_c ⟨u|μ^c|v⟩` over the diabatic components.
                let moment = |u: &[f64; 3], v: &[f64; 3]| -> f64 {
                    (0..18)
                        .map(|n| (n / 9, n / 3 % 3, n % 3))
                        .map(|(c, a, b)| along[c] * u[a] * mu[c][a][b] * v[b])
                        .sum()
                };
                for (a, ta) in tbfs.iter().enumerate() {
                    for (b, tb) in tbfs.iter().enumerate() {
                        let (i, j) = (ta.state(), tb.state());
                        let (u, v) = (state(ta, i), state(tb, j));
                        let chi: Complex64 = nodes(ta.gaussian(), tb.gaussian(), 31)
                            .expect("the pairs overlap")
                            .weights
                            .iter()
                            .sum();
                        let field = -light.at(t) * chi;
                        let added = m.h[(a, b)] - m0.h[(a, b)];
                        worst = worst.max((added - field * moment(&u, &v)).norm());
                        let centres = 0.5 * (moment(&u, &state(ta, j)) + moment(&state(tb, i), &v));
                        mean = mean.max((added - field * centres).norm());
                        let none = |t: &Tbf<Vectors>| {
                            let own = state(t, t.state());
                            0.5 * moment(&own, &own)
                                * u.iter().zip(&v).map(|(x, y)| x * y).sum::<f64>()
                        };
                        moments = moments.max((field * (none(ta) + none(tb))).norm());
                    }
                }
            }
        }
        println!("{worst:e} off, by the centres' mean {mean:e}, without the moments {moments:e}");
        assert!(worst <= 1e-9, "{worst:e}");
        assert!(mean > 1e-4, "the states turn: {mean:e}");
        assert!(moments > 1e-3, "{moments:e}");
    }

    /// A field along a component the backend has no dipole of is refused by
    /// name, with none at all too, in mode `Crude` as well; a pulse of no
    /// duration panics.
    #[test]
    fn a_field_needs_its_dipoles() {
        let mu = [vec![vec![0.0, 1.0], vec![1.0, 0.0]]];
        let light = pulse(0.01, Envelope::Constant, 0.0);
        let modes = (Coupling::Overlap, Elements::Centroid);
        let (mut s, basis) = flat(0.01, &mu, false, modes, (light, [1.0, 0.0, 1.0]));
        let refused = basis.clone().step(&mut s, 1.0).unwrap_err();
        assert_eq!(refused, Error::NoDipole { component: 2 });
        assert!(refused.to_string().contains("component 2"), "{refused}");
        let mut bare = Surrogate::new(Cut::WIDE, Signs::Off);
        let along = [0.0, 1.0, 0.0];
        for (mode, error) in [
            (Coupling::Overlap, Error::NoDipole { component: 1 }),
            (Coupling::Crude, Error::NoDipole { component: 1 }),
        ] {
            let pairs = crate::run::couplings(0, 2, mode);
            let lit = &mut Lit(&mut bare);
            let t = Tbf::new(lit, gaussian(0.2, 1.0), 0, &[2000.0], pairs).unwrap();
            let one = vec![Complex64::new(1.0, 0.0)];
            let mut basis = Basis::new(vec![t], one, mode).with_field((light, along));
            assert_eq!(basis.step_overlapping(&mut bare, 1.0).unwrap_err(), error);
        }
        let none = Pulse {
            envelope: Envelope::SinSquared { duration: 0.0 },
            ..light
        };
        let made = std::panic::catch_unwind(|| basis.with_field((none, along)));
        assert!(made.is_err());
    }
}
