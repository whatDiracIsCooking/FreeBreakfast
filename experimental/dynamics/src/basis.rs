//! A set of trajectory basis functions and their amplitudes (`note.md` §3, §5 to §8).
//!
//! A [`Basis`] holds TBFs ([`Tbf`]) and their complex amplitudes `c`. Each
//! [`Basis::step`] moves every TBF, assembles at the step's two ends the
//! overlap `S`, the Hamiltonian `H` and the right-acting time derivative `Ṡ`,
//! and advances `c` by the midpoint exponential of `M = S⁻¹ (H − i Ṡ)`. The
//! coupling between TBFs on different states is one of two forms,
//! [`Coupling`], or in the third mode, [`Coupling::Hybrid`] (`note.md` §10),
//! every element is taken through each TBF's tracked diabats instead. In
//! modes `Vector` and `Overlap` the pair elements are taken at the centroid
//! or by quadrature over the pair's product, [`Elements`]. No spawning here:
//! [`Basis::add`] and [`Basis::add_from`] place a new TBF with zero
//! amplitude, which is all a spawn needs of the basis.

use std::collections::HashMap;
use std::fmt;
use std::ops::{Index, IndexMut};
use std::sync::Arc;

use num_complex::Complex64;
use rayon::ThreadPool;
use rayon::prelude::*;

use crate::diabatic::{self, Diabats, Frame};
use crate::electronic::{self, Electronic, Point, Want};
use crate::gaussian::{Gaussian, Motion, Pair};
use crate::quadrature::{self, Nodes};
use crate::trajectory::{self, ROOT_FLIP, Tbf};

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

/// The form of the coupling between two TBFs on different states.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coupling {
    /// `−(1/m) S^χ d_IJ(R_c) · w`, `d` from one evaluation at the pair's centroid (`note.md` §6).
    Vector,
    /// `−(i/2) S^χ (τ̄⁽ⁱ⁾_IJ + τ̄⁽ʲ⁾_IJ)`, from each TBF's step overlap by
    /// norm-preserving interpolation; no coupling vector is asked for (`note.md` §7).
    Overlap,
    /// Adiabatic TBFs coupled through the diabats (`note.md` §10): each TBF's
    /// electronic function is its state at its own centre written in its
    /// tracked diabats, `S`, `H` and `Ṡ` take the electronic overlap
    /// `[Ũ(R_i) Ũ(R_j)ᵀ]_{I_i I_j}`, and `Ṡ` each TBF's step generator.
    /// No centroid evaluation and no coupling vector. Built by [`Basis::hybrid`].
    Hybrid,
}

/// Why a step was refused. The basis is left as it was.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// TBF `index` could not be stepped.
    Tbf {
        index: usize,
        error: trajectory::Error,
    },
    /// The backend refused a centroid evaluation.
    Electronic(electronic::Error),
    /// At the centroid of TBFs `pair`, `state` overlaps the first TBF's by `overlap`,
    /// below [`CENTROID_SIGN`] in magnitude.
    CentroidSign {
        pair: (usize, usize),
        state: usize,
        overlap: f64,
    },
    /// `S`'s smallest eigenvalue is below [`ILL_CONDITIONED`].
    IllConditioned { smallest: f64 },
    /// TBF `index`'s diabats could not be taken or tracked (mode [`Coupling::Hybrid`]).
    Diabats {
        index: usize,
        error: diabatic::Error,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Tbf { index, error } => write!(f, "TBF {index}: {error}"),
            Error::Electronic(e) => write!(f, "centroid evaluation refused: {e}"),
            Error::CentroidSign {
                pair,
                state,
                overlap,
            } => write!(
                f,
                "centroid of TBFs {pair:?}: state {state} overlaps the first TBF's by {overlap:e}"
            ),
            Error::IllConditioned { smallest } => {
                write!(f, "S is ill-conditioned: smallest eigenvalue {smallest:e}")
            }
            Error::Diabats { index, error } => write!(f, "TBF {index}'s diabats: {error}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Tbf { error, .. } => Some(error),
            Error::Electronic(e) => Some(e),
            Error::Diabats { error, .. } => Some(error),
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
    n: usize,
    data: Vec<Complex64>,
}

impl Matrix {
    fn zeros(n: usize) -> Self {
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

    /// The largest `|A_ij|`.
    pub fn max_abs(&self) -> f64 {
        self.data.iter().map(|x| x.norm()).fold(0.0, f64::max)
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

    fn apply(&self, v: &[Complex64]) -> Vec<Complex64> {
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

/// `S`, `H` and `Ṡ` at one end of a step, and `S`'s smallest eigenvalue.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrices {
    /// `S_ij = δ_{I_i I_j} ⟨χ_i|χ_j⟩`; in mode [`Coupling::Hybrid`]
    /// `e_ij ⟨χ_i|χ_j⟩`, `e_ij` the electronic overlap (`note.md` §10).
    pub s: Matrix,
    /// `H_ij` by the basis's [`Elements`] and [`Coupling`].
    pub h: Matrix,
    /// `Ṡ_ij = δ_{I_i I_j} ⟨χ_i|∂_t χ_j⟩`; in mode [`Coupling::Hybrid`] with
    /// the electronic factor's derivative too.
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
}

/// The run's measures of the near-singular terms (#4962).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Record {
    /// The largest `|d_IJ|` a centroid's or a node's evaluation returned; 0
    /// in modes [`Coupling::Overlap`] and [`Coupling::Hybrid`].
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
}

/// One pair's nodes followed along a run (mode `Overlap` under quadrature):
/// each node's carried state and the signs that put it in the bra's convention.
#[derive(Clone, Debug)]
struct Path<C> {
    /// The rule's node count a coordinate; a path continues only at the same counts.
    counts: Vec<usize>,
    carried: Vec<C>,
    signs: Vec<Vec<f64>>,
}

/// What [`Elements::Quadrature`] adds to one end.
#[derive(Clone, Debug)]
struct Quad<C> {
    /// Keyed by the pair `(i, j)`, `i ≤ j`; `(i, i)` is TBF i's own.
    paths: HashMap<(usize, usize), Path<C>>,
    /// Mode `Overlap`: the node weights at this end of each cross pair built by nodes.
    weights: HashMap<(usize, usize), Vec<Complex64>>,
    /// Mode `Overlap`, at a step's end: the step's `τ̄_IJ` along each node's path.
    tau: HashMap<(usize, usize), Vec<f64>>,
    /// `averaged[i][J]`: TBF i's coupling to state J averaged over `|χ_i|²`, if known.
    averaged: Vec<Vec<Option<f64>>>,
    fallbacks: usize,
    unsigned: usize,
}

/// The step-independent parts of one end's matrices.
#[derive(Clone, Debug)]
struct Pieces<C> {
    s: Matrix,
    /// The same-state elements of `H`, zero elsewhere.
    same: Matrix,
    sdot: Matrix,
    /// Between states: the coupling element (mode `Vector`) or `S^χ_ij`
    /// (mode `Overlap`); in mode `Hybrid` `S^χ_ij` for every pair, `same`
    /// all of `H` and `sdot` the nuclear part `e_ij ⟨χ_i|∂_t χ_j⟩`.
    cross: Matrix,
    smallest: f64,
    largest_coupling: f64,
    /// Mode `Hybrid`: each TBF's `Ũ` at this end; empty otherwise.
    tilde: Vec<Vec<f64>>,
    quad: Option<Quad<C>>,
}

/// Mode `Hybrid`'s state: where the diabats come from, the pool the pair
/// loops run on, and each TBF's frame.
#[derive(Clone, Debug)]
struct Hybrid<C> {
    diabats: Diabats<C>,
    pool: Arc<ThreadPool>,
    frames: Vec<Frame>,
}

/// `τ̄_IJ` over a step of `dt` from its sign-fixed state overlap `U` by
/// norm-preserving interpolation, `atan2(U_IJ − U_JI, U_II + U_JJ) / dt`
/// (`note.md` §7): the step's mean `⟨φ_I|∂_t φ_J⟩`, exactly antisymmetric in I, J.
pub fn npi(u: &[Vec<f64>], i: usize, j: usize, dt: f64) -> f64 {
    (u[i][j] - u[j][i]).atan2(u[i][i] + u[j][j]) / dt
}

/// TBFs, their amplitudes, and the coupling form; generic over the backend's carried state `C`.
#[derive(Clone, Debug)]
pub struct Basis<C> {
    tbfs: Vec<Tbf<C>>,
    amplitudes: Vec<Complex64>,
    mode: Coupling,
    elements: Elements,
    /// The last step's end, reused as the next step's start.
    cache: Option<Pieces<C>>,
    record: Record,
    /// Mode `Hybrid` only.
    hybrid: Option<Hybrid<C>>,
}

impl<C: Clone> Basis<C> {
    /// The basis of `tbfs` with amplitudes `amplitudes`, coupled by `mode`.
    ///
    /// # Panics
    ///
    /// If there are no TBFs, the two lengths differ, the TBFs' masses differ,
    /// or `mode` is [`Coupling::Hybrid`] (built by [`Basis::hybrid`]).
    pub fn new(tbfs: Vec<Tbf<C>>, amplitudes: Vec<Complex64>, mode: Coupling) -> Self {
        assert!(
            mode != Coupling::Hybrid,
            "a hybrid basis is built by Basis::hybrid"
        );
        Self::build(tbfs, amplitudes, mode)
    }

    fn build(tbfs: Vec<Tbf<C>>, amplitudes: Vec<Complex64>, mode: Coupling) -> Self {
        assert!(!tbfs.is_empty(), "a basis needs a TBF");
        assert_eq!(tbfs.len(), amplitudes.len(), "one amplitude per TBF");
        assert!(
            tbfs.iter().all(|t| t.mass() == tbfs[0].mass()),
            "one mass for every TBF"
        );
        Basis {
            tbfs,
            amplitudes,
            mode,
            elements: Elements::Centroid,
            cache: None,
            record: Record {
                largest_coupling: 0.0,
                smallest_eigenvalue: f64::INFINITY,
                fallbacks: 0,
                unsigned: 0,
            },
            hybrid: None,
        }
    }

    /// The basis of `tbfs` with amplitudes `amplitudes` in mode
    /// [`Coupling::Hybrid`] (`note.md` §10), its diabats from `diabats` and
    /// its pair loops on `pool`. `parents[k]` is `None` for a TBF that starts
    /// a convention (its fresh `U` as it comes), or the earlier TBF `p` whose
    /// `Carried` and signs TBF `k` was placed with (`Tbf::continuing`): its
    /// `U` is then `p`'s carried to its centre by the alignment.
    ///
    /// # Panics
    ///
    /// As [`Basis::new`], and if `parents` is not one per TBF, a parent is
    /// not an earlier TBF, or a TBF with a parent has no overlap.
    pub fn hybrid(
        tbfs: Vec<Tbf<C>>,
        amplitudes: Vec<Complex64>,
        parents: &[Option<usize>],
        diabats: Diabats<C>,
        pool: Arc<ThreadPool>,
    ) -> Result<Self, Error> {
        assert_eq!(parents.len(), tbfs.len(), "one parent entry per TBF");
        let mut frames: Vec<Frame> = Vec::with_capacity(tbfs.len());
        for (index, (t, parent)) in tbfs.iter().zip(parents).enumerate() {
            let frame = match *parent {
                None => Frame::first(&diabats, t),
                Some(p) => {
                    assert!(p < index, "a parent is an earlier TBF");
                    Frame::continuing(&diabats, &frames[p], tbfs[p].signs(), t)
                }
            };
            frames.push(frame.map_err(|error| Error::Diabats { index, error })?);
        }
        let mut basis = Self::build(tbfs, amplitudes, Coupling::Hybrid);
        basis.hybrid = Some(Hybrid {
            diabats,
            pool,
            frames,
        });
        Ok(basis)
    }

    /// The basis with its pair elements integrated by `elements`.
    ///
    /// # Panics
    ///
    /// If a quadrature's node count is even or zero, or the basis is in mode
    /// [`Coupling::Hybrid`] and `elements` is a quadrature: that mode
    /// evaluates nothing between TBFs (each element is its TBFs' own energies
    /// and tracked diabats, `note.md` §10), so there is nothing to integrate.
    pub fn with_elements(mut self, elements: Elements) -> Self {
        if let Elements::Quadrature(n) = elements {
            assert!(
                n % 2 == 1,
                "an odd node count, so that the centroid is a node"
            );
            assert!(
                self.mode != Coupling::Hybrid,
                "Elements::Quadrature does not apply to Coupling::Hybrid"
            );
        }
        self.elements = elements;
        self.cache = None;
        self
    }

    /// How the pair elements are integrated.
    pub fn elements(&self) -> Elements {
        self.elements
    }

    /// Under [`Elements::Quadrature`], TBF `tbf`'s coupling to `state`
    /// averaged over its own density at its current point: `|⟨χ|d_IJ|χ⟩ · P/m|`
    /// in mode `Vector`, `|Σ_k W_k τ̄_k|` over the last step in mode
    /// `Overlap`. `None` under [`Elements::Centroid`], or before a step has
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
    /// If its mass is not the basis's, or the basis is in mode
    /// [`Coupling::Hybrid`], whose TBFs are added by [`Basis::add_from`].
    pub fn add(&mut self, tbf: Tbf<C>) {
        assert!(
            self.hybrid.is_none(),
            "a hybrid basis adds by Basis::add_from"
        );
        self.push(tbf);
    }

    fn push(&mut self, tbf: Tbf<C>) {
        assert_eq!(tbf.mass(), self.tbfs[0].mass(), "one mass for every TBF");
        self.tbfs.push(tbf);
        self.amplitudes.push(Complex64::new(0.0, 0.0));
        self.cache = None;
    }

    /// Adds `tbf`, placed with TBF `parent`'s `Carried` and signs
    /// (`Tbf::continuing`), with zero amplitude. In mode
    /// [`Coupling::Hybrid`] its `U` is `parent`'s carried to its centre by
    /// the alignment (`note.md` §10); in the other modes this is
    /// [`Basis::add`]. On an error the basis is left as it was.
    ///
    /// # Panics
    ///
    /// If its mass is not the basis's, `parent` is not a TBF of the basis,
    /// or (mode `Hybrid`) `tbf` has no overlap.
    pub fn add_from(&mut self, tbf: Tbf<C>, parent: usize) -> Result<(), Error> {
        let index = self.tbfs.len();
        let parent_tbf = &self.tbfs[parent];
        if let Some(h) = &mut self.hybrid {
            let frame = Frame::continuing(&h.diabats, &h.frames[parent], parent_tbf.signs(), &tbf)
                .map_err(|error| Error::Diabats { index, error })?;
            h.frames.push(frame);
        }
        self.push(tbf);
        Ok(())
    }

    /// Adds `tbf` with zero amplitude and `frame` as its tracked diabats, in
    /// mode [`Coupling::Hybrid`]: a spawned child carried back along its own
    /// path, its frame carried with it by the caller (`spawn::back_propagate`).
    ///
    /// # Panics
    ///
    /// If its mass is not the basis's, or the basis is not in mode `Hybrid`.
    pub fn add_with_frame(&mut self, tbf: Tbf<C>, frame: Frame) {
        let h = self
            .hybrid
            .as_mut()
            .expect("a frame is added to a hybrid basis");
        h.frames.push(frame);
        self.push(tbf);
    }

    /// Where the diabats come from, in mode [`Coupling::Hybrid`]; `None` otherwise.
    pub fn diabats(&self) -> Option<&Diabats<C>> {
        self.hybrid.as_ref().map(|h| &h.diabats)
    }

    /// Each TBF's tracked diabats, in mode [`Coupling::Hybrid`]; `None` otherwise.
    pub fn frames(&self) -> Option<&[Frame]> {
        self.hybrid.as_ref().map(|h| h.frames.as_slice())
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
    pub fn norm(&self) -> f64 {
        self.populations(self.states()).iter().sum::<f64>()
    }

    /// `Σ_{i,j on J} c_i* S_ij c_j` for each state J below `states`, not divided by the norm.
    /// In mode [`Coupling::Hybrid`], whose `S` couples states, the Mulliken
    /// share `Σ_{i on J} Re(c_i* (S c)_i)` instead (`note.md` §10), which is
    /// the same where `S` is block diagonal and sums to `c† S c`.
    pub fn populations(&self, states: usize) -> Vec<f64> {
        let mut out = vec![0.0; states];
        if let Some(h) = &self.hybrid {
            let tilde: Vec<&[f64]> = h.frames.iter().map(|f| f.tilde.as_slice()).collect();
            let sc = hybrid_overlap(&self.tbfs, &tilde).apply(&self.amplitudes);
            for (i, t) in self.tbfs.iter().enumerate() {
                if t.state() < states {
                    out[t.state()] += (self.amplitudes[i].conj() * sc[i]).re;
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

    fn states(&self) -> usize {
        self.tbfs.iter().map(|t| t.state() + 1).max().unwrap_or(0)
    }

    /// One step of `dt`: every TBF moves (`note.md` §4), then `c` advances by
    /// `exp(−i Δt ½ (M_n + M_{n+1})) c` with `M = S⁻¹ (H − i Ṡ)` (§8). On an
    /// error the basis is left as it was.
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
        let start = match self.cache.take() {
            Some(p) => p,
            None => self.pieces_now(electronic, None, dt)?,
        };
        if start.smallest < ILL_CONDITIONED {
            let smallest = start.smallest;
            self.cache = Some(start);
            return Err(Error::IllConditioned { smallest });
        }
        let saved = self.tbfs.clone();
        let saved_frames = self.hybrid.as_ref().map(|h| h.frames.clone());
        let end = self.advance(electronic, dt, &start);
        let end = match end {
            Ok(end) => end,
            Err(e) => {
                self.tbfs = saved;
                if let (Some(h), Some(f)) = (&mut self.hybrid, saved_frames) {
                    h.frames = f;
                }
                self.cache = Some(start);
                return Err(e);
            }
        };

        let (start_m, end_m) = match (self.mode, &self.hybrid) {
            (Coupling::Hybrid, Some(h)) => {
                let generators: Vec<&[f64]> = h
                    .frames
                    .iter()
                    .map(|f| {
                        f.generator
                            .as_deref()
                            .expect("a stepped frame has its generator")
                    })
                    .collect();
                (
                    assemble_hybrid(&start, &self.tbfs, &generators, &h.pool),
                    assemble_hybrid(&end, &self.tbfs, &generators, &h.pool),
                )
            }
            (mode, _) => {
                let tau = (mode == Coupling::Overlap).then(|| self.step_couplings(dt));
                let node_tau = end.quad.as_ref().map(|q| &q.tau);
                (
                    assemble(&start, &self.tbfs, tau.as_deref(), node_tau),
                    assemble(&end, &self.tbfs, tau.as_deref(), node_tau),
                )
            }
        };
        let mid = generator(&start_m).combine(
            Complex64::new(0.0, -0.5 * dt),
            &generator(&end_m),
            Complex64::new(0.0, -0.5 * dt),
        );
        self.amplitudes = expm(&mid).apply(&self.amplitudes);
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
        self.cache = Some(end);
        Ok(Step {
            start: start_m,
            end: end_m,
        })
    }

    /// Steps every TBF and assembles the new end; on an error the caller restores.
    fn advance<E: Electronic<Carried = C>>(
        &mut self,
        electronic: &mut E,
        dt: f64,
        start: &Pieces<C>,
    ) -> Result<Pieces<C>, Error> {
        let before: Vec<Vec<f64>> = self.tbfs.iter().map(|t| t.signs().to_vec()).collect();
        for (index, t) in self.tbfs.iter_mut().enumerate() {
            t.step(electronic, dt)
                .map_err(|error| Error::Tbf { index, error })?;
        }
        if let Some(h) = &mut self.hybrid {
            let mut frames = Vec::with_capacity(self.tbfs.len());
            for (index, ((t, f), b)) in self.tbfs.iter().zip(&h.frames).zip(&before).enumerate() {
                frames.push(
                    f.step(&h.diabats, b, t, dt)
                        .map_err(|error| Error::Diabats { index, error })?,
                );
            }
            h.frames = frames;
        }
        let end = self.pieces_now(electronic, Some(start), dt)?;
        if end.smallest < ILL_CONDITIONED {
            return Err(Error::IllConditioned {
                smallest: end.smallest,
            });
        }
        Ok(end)
    }

    /// The step-independent parts at the TBFs' current points, by the mode.
    /// Under quadrature `previous` is the step's start, whose node paths the end continues.
    fn pieces_now<E: Electronic<Carried = C>>(
        &self,
        electronic: &mut E,
        previous: Option<&Pieces<C>>,
        dt: f64,
    ) -> Result<Pieces<C>, Error> {
        match &self.hybrid {
            Some(h) => {
                let tilde: Vec<&[f64]> = h.frames.iter().map(|f| f.tilde.as_slice()).collect();
                Ok(hybrid_pieces(&self.tbfs, &tilde, &h.pool))
            }
            None => pieces(
                &self.tbfs,
                self.mode,
                self.elements,
                electronic,
                previous,
                dt,
            ),
        }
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

impl Step {
    /// The step's share of the leading-order bound on the drift of `c†Sc`
    /// (`note.md` §8), and its `M_n` for the next step's call. The midpoint
    /// exponential misses Magnus's `(Δt²/12)[M_n, M_{n+1}]` and, given the
    /// previous step's `M_{n−1}` as `previous`, the trapezoid's
    /// `(Δt/12)(M_{n+1} − 2M_n + M_{n−1})`; an error `δc` moves `c†Sc` by at
    /// most `2 ‖S‖ ‖c‖ ‖δc‖`, each norm bounded by the 1-norm. `c2` is `Σ|c_i|²`
    /// before the step. Pass no `previous` across a change of the basis.
    pub fn drift_bound(&self, previous: Option<&Matrix>, c2: f64, dt: f64) -> (f64, Matrix) {
        let (m0, m1) = (generator(&self.start), generator(&self.end));
        let one = Complex64::new(1.0, 0.0);
        let commutator = m0.mul(&m1).combine(one, &m1.mul(&m0), -one);
        let mut local = dt * dt / 12.0 * commutator.norm1();
        if let Some(p) = previous.filter(|p| p.dim() == m0.dim()) {
            let curvature = m1
                .combine(one, &m0, Complex64::new(-2.0, 0.0))
                .combine(one, p, one);
            local += dt / 12.0 * curvature.norm1();
        }
        (2.0 * self.end.s.norm1() * c2 * local, m0)
    }
}

/// The step-independent parts of `S`, `H` and `Ṡ` at the TBFs' current
/// points; under quadrature, `previous` is the step's start, whose node paths
/// the end continues.
fn pieces<C: Clone, E: Electronic<Carried = C>>(
    tbfs: &[Tbf<C>],
    mode: Coupling,
    elements: Elements,
    electronic: &mut E,
    previous: Option<&Pieces<C>>,
    dt: f64,
) -> Result<Pieces<C>, Error> {
    if let Elements::Quadrature(n) = elements {
        return quadrature_pieces(tbfs, mode, n, electronic, previous, dt);
    }
    let n = tbfs.len();
    let m = tbfs[0].mass();
    let (mut s, mut same, mut sdot, mut cross) = (
        Matrix::zeros(n),
        Matrix::zeros(n),
        Matrix::zeros(n),
        Matrix::zeros(n),
    );
    let mut largest_coupling = 0.0_f64;
    for i in 0..n {
        for j in i..n {
            let (ti, tj) = (&tbfs[i], &tbfs[j]);
            let (si, sj) = (ti.state(), tj.state());
            let centroid = Pair::new(ti.gaussian(), tj.gaussian()).centroid();
            let orders: &[(usize, usize)] = if i == j { &[(i, i)] } else { &[(i, j), (j, i)] };
            if si == sj {
                // §5: on the diagonal the centroid is the TBF's own centre.
                let energy = if i == j {
                    ti.potential()
                } else {
                    electronic
                        .evaluate(&centroid, &Want::default(), None)?
                        .0
                        .energies[si]
                };
                for &(a, b) in orders {
                    let pair = Pair::new(tbfs[a].gaussian(), tbfs[b].gaussian());
                    s[(a, b)] = pair.overlap();
                    same[(a, b)] = pair.kinetic(m) + energy * pair.overlap();
                    sdot[(a, b)] = pair.time_derivative(&tbfs[b].motion());
                }
                continue;
            }
            match mode {
                Coupling::Vector => {
                    let d = centroid_coupling(ti, &centroid, sj, electronic)
                        .map_err(|e| e.at((i, j)))?;
                    largest_coupling =
                        largest_coupling.max(d.iter().map(|x| x * x).sum::<f64>().sqrt());
                    for (&(a, b), sign) in orders.iter().zip([1.0, -1.0]) {
                        // d_JI = −d_IJ for the other triangle.
                        let pair = Pair::new(tbfs[a].gaussian(), tbfs[b].gaussian());
                        let dw: Complex64 = d
                            .iter()
                            .zip(pair.gradient())
                            .map(|(x, g)| sign * x * g)
                            .sum();
                        cross[(a, b)] = -dw / m;
                    }
                }
                Coupling::Overlap => {
                    for &(a, b) in orders {
                        cross[(a, b)] = Pair::new(tbfs[a].gaussian(), tbfs[b].gaussian()).overlap();
                    }
                }
                Coupling::Hybrid => unreachable!("a hybrid basis assembles by hybrid_pieces"),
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
        tilde: vec![],
        quad: None,
    })
}

/// What mode `Hybrid`'s pair loop reads of one TBF, free of the backend's `C`.
struct Plain<'a> {
    gaussian: &'a Gaussian,
    state: usize,
    potential: f64,
    motion: Motion,
    tilde: &'a [f64],
}

fn plain<'a, C>(tbfs: &'a [Tbf<C>], tilde: &[&'a [f64]]) -> Vec<Plain<'a>> {
    tbfs.iter()
        .zip(tilde)
        .map(|(t, u)| Plain {
            gaussian: t.gaussian(),
            state: t.state(),
            potential: t.potential(),
            motion: t.motion(),
            tilde: u,
        })
        .collect()
}

/// `e_ij = [Ũ_i Ũ_jᵀ]_{I_i I_j}` (`note.md` §10), summed in one order so that `e_ji = e_ij`.
fn electronic_overlap(a: &Plain, b: &Plain) -> f64 {
    let n = (a.tilde.len() as f64).sqrt() as usize;
    (0..n)
        .map(|k| a.tilde[a.state * n + k] * b.tilde[b.state * n + k])
        .sum()
}

/// The pairs `i ≤ j` of `n`, row by row.
fn upper(n: usize) -> Vec<(usize, usize)> {
    (0..n).flat_map(|i| (i..n).map(move |j| (i, j))).collect()
}

/// Mode `Hybrid`'s `S` alone, at the TBFs' points with diabats `tilde`.
fn hybrid_overlap<C>(tbfs: &[Tbf<C>], tilde: &[&[f64]]) -> Matrix {
    let p = plain(tbfs, tilde);
    let mut s = Matrix::zeros(p.len());
    for (i, j) in upper(p.len()) {
        let x =
            electronic_overlap(&p[i], &p[j]) * Pair::new(p[i].gaussian, p[j].gaussian).overlap();
        s[(i, j)] = x;
        s[(j, i)] = x.conj();
    }
    s
}

/// Mode `Hybrid`'s parts of one end (`note.md` §10), the pair loop on `pool`:
/// `S_ij = e_ij S^χ_ij`, `H_ij = e_ij [T_ij + ½ (E_{I_i}(R_i) + E_{I_j}(R_j)) S^χ_ij]`,
/// the nuclear `e_ij ⟨χ_i|∂_t χ_j⟩`, and `S^χ_ij` for the electronic part of
/// `Ṡ`. One element per unordered pair, the other triangle by the conjugate,
/// so `S` and `H` are Hermitian exactly. No backend call.
fn hybrid_pieces<C>(tbfs: &[Tbf<C>], tilde: &[&[f64]], pool: &ThreadPool) -> Pieces<C> {
    let n = tbfs.len();
    let m = tbfs[0].mass();
    let p = plain(tbfs, tilde);
    let pairs = upper(n);
    let elements: Vec<[Complex64; 5]> = pool.install(|| {
        pairs
            .par_iter()
            .map(|&(i, j)| {
                let (a, b) = (&p[i], &p[j]);
                let e = electronic_overlap(a, b);
                let pair = Pair::new(a.gaussian, b.gaussian);
                let chi = pair.overlap();
                let h = e * (pair.kinetic(m) + 0.5 * (a.potential + b.potential) * chi);
                let forward = e * pair.time_derivative(&b.motion);
                let backward = e * Pair::new(b.gaussian, a.gaussian).time_derivative(&a.motion);
                [e * chi, h, chi, forward, backward]
            })
            .collect()
    });
    let (mut s, mut h, mut sdot, mut cross) = (
        Matrix::zeros(n),
        Matrix::zeros(n),
        Matrix::zeros(n),
        Matrix::zeros(n),
    );
    for (&(i, j), [sx, hx, chi, forward, backward]) in pairs.iter().zip(elements) {
        s[(i, j)] = sx;
        s[(j, i)] = sx.conj();
        h[(i, j)] = hx;
        h[(j, i)] = hx.conj();
        cross[(i, j)] = chi;
        cross[(j, i)] = chi.conj();
        sdot[(i, j)] = forward;
        if i != j {
            sdot[(j, i)] = backward;
        }
    }
    let smallest = smallest_eigenvalue(&s);
    Pieces {
        s,
        same: h,
        sdot,
        cross,
        smallest,
        largest_coupling: 0.0,
        tilde: tilde.iter().map(|u| u.to_vec()).collect(),
        quad: None,
    }
}

/// Mode `Hybrid`'s matrices at one end from the step's generators `G_j`
/// (`note.md` §10): `Ṡ_ij` gains `S^χ_ij [Ũ_i Ũ_jᵀ G_j]_{I_i I_j}`, the
/// ordered-pair loop on `pool`.
fn assemble_hybrid<C>(
    p: &Pieces<C>,
    tbfs: &[Tbf<C>],
    generators: &[&[f64]],
    pool: &ThreadPool,
) -> Matrices {
    let n = tbfs.len();
    let states: Vec<usize> = tbfs.iter().map(|t| t.state()).collect();
    // The parts the parallel loop reads, free of the backend's `C`.
    let (tilde, chi) = (&p.tilde, &p.cross);
    let electronic: Vec<Complex64> = pool.install(|| {
        (0..n * n)
            .into_par_iter()
            .map(|ab| {
                let (a, b) = (ab / n, ab % n);
                let (ua, ub, g) = (&tilde[a], &tilde[b], generators[b]);
                let ns = (ua.len() as f64).sqrt() as usize;
                // [Ũ_a Ũ_bᵀ]_{I_a K} G_b[K, I_b], summed over K.
                let x: f64 = (0..ns)
                    .map(|kk| {
                        let row: f64 = (0..ns)
                            .map(|c| ua[states[a] * ns + c] * ub[kk * ns + c])
                            .sum();
                        row * g[kk * ns + states[b]]
                    })
                    .sum();
                chi[(a, b)] * x
            })
            .collect()
    });
    let mut sdot = p.sdot.clone();
    for (ab, x) in electronic.into_iter().enumerate() {
        sdot[(ab / n, ab % n)] += x;
    }
    Matrices {
        s: p.s.clone(),
        h: p.same.clone(),
        sdot,
        smallest: p.smallest,
    }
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

/// `d_IJ(R_c)`, I = `bra`'s state and J = `state`, in `bra`'s convention
/// (`note.md` §6): the centroid's call carries `bra`'s `Carried`, and the
/// centroid's state K is `s_K sign(O_KK)` times the backend's, `s` the bra's signs.
fn centroid_coupling<C, E: Electronic<Carried = C>>(
    bra: &Tbf<C>,
    centroid: &[f64],
    state: usize,
    electronic: &mut E,
) -> Result<Vec<f64>, CentroidError> {
    let (i, j) = (bra.state(), state);
    let want = Want {
        gradients: vec![],
        couplings: vec![(i, j)],
        overlap: true,
    };
    let (point, _) = electronic
        .evaluate(centroid, &want, Some(bra.carried()))
        .map_err(CentroidError::Electronic)?;
    let o = point
        .overlap
        .as_ref()
        .expect("the backend returned the wanted overlap");
    let mut sign = 1.0;
    for k in [i, j] {
        if o[k][k].abs() < CENTROID_SIGN {
            return Err(CentroidError::Sign {
                state: k,
                overlap: o[k][k],
            });
        }
        sign *= bra.signs()[k] * o[k][k].signum();
    }
    let d = point
        .coupling(i, j)
        .expect("the backend returned the wanted coupling");
    Ok(d.iter().map(|x| sign * x).collect())
}

/// Nodes evaluated in the bra's convention: each node's point re-signed
/// (its couplings by `σ_I σ_J`), its carried state and its signs `σ`.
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
        for (i, j, d) in &mut point.couplings {
            let s = sigma[*i] * sigma[*j];
            d.iter_mut().for_each(|x| *x *= s);
        }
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
    mode: Coupling,
    n: usize,
    electronic: &mut E,
    previous: Option<&Pieces<C>>,
    dt: f64,
) -> Result<Pieces<C>, Error> {
    // Mode `Hybrid` assembles by `hybrid_pieces`, and `Basis::with_elements`
    // refuses it a quadrature; its arms below are `Overlap`'s, never taken.
    let count = tbfs.len();
    let m = tbfs[0].mass();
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

    // Each TBF's own density: its potential and its averaged coupling.
    for (i, t) in tbfs.iter().enumerate() {
        let st = t.state();
        let g = t.gaussian();
        let nodes = quadrature::nodes(g, g, n).expect("a TBF's own density has ΔP = 0");
        let others: Vec<usize> = (0..states).filter(|&j| j != st).collect();
        let want = Want {
            gradients: vec![],
            couplings: match mode {
                Coupling::Vector => others.iter().map(|&j| (st, j)).collect(),
                Coupling::Overlap | Coupling::Hybrid => vec![],
            },
            overlap: true,
        };
        let key = (i, i);
        // Mode `Vector` fixes every node's sign from the TBF afresh; mode
        // `Overlap` follows each node's path, whose step overlap it needs.
        let continued = match mode {
            Coupling::Vector => None,
            Coupling::Overlap | Coupling::Hybrid => previous_path(&key),
        };
        let evaluated = evaluate_nodes(electronic, t, &nodes, &want, continued)?;
        let energy = integrate(&nodes.weights, &evaluated.points, |p| p.energies[st].into());
        if evaluated.signed {
            for &j in &others {
                quad.averaged[i][j] = match mode {
                    Coupling::Vector => {
                        let v = integrate(&nodes.weights, &evaluated.points, |p| {
                            let d = p.coupling(st, j).expect("the wanted coupling");
                            d.iter()
                                .zip(&g.momentum)
                                .map(|(d, p)| d * p / m)
                                .sum::<f64>()
                                .into()
                        });
                        Some(v.norm())
                    }
                    Coupling::Overlap | Coupling::Hybrid => evaluated.steps.as_ref().map(|u| {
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
                let energy = match &nodes {
                    Some(nodes) => nodes
                        .points
                        .iter()
                        .zip(&nodes.weights)
                        .map(|(r, w)| {
                            Ok(w * electronic.evaluate(r, &Want::default(), None)?.0.energies[si])
                        })
                        .sum::<Result<Complex64, electronic::Error>>()?,
                    None => {
                        let centroid = Pair::new(gi, gj).centroid();
                        overlap
                            * electronic
                                .evaluate(&centroid, &Want::default(), None)?
                                .0
                                .energies[si]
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
            let mut by_nodes = false;
            if let Some(nodes) = &nodes {
                match mode {
                    Coupling::Vector => {
                        let want = Want {
                            gradients: vec![],
                            couplings: vec![(si, sj)],
                            overlap: true,
                        };
                        let evaluated = evaluate_nodes(electronic, ti, nodes, &want, None)?;
                        if evaluated.signed {
                            // −(1/m) ⟨χ_i| d·∇ + ½∇·d |χ_j⟩, the Hermitian form:
                            // d(r) · ½[(∂χ_j)/χ_j − conj((∂χ_i)/χ_i)].
                            let mut h = Complex64::new(0.0, 0.0);
                            for ((w, r), p) in nodes
                                .weights
                                .iter()
                                .zip(&nodes.points)
                                .zip(&evaluated.points)
                            {
                                let d = p.coupling(si, sj).expect("the wanted coupling");
                                largest_coupling = largest_coupling
                                    .max(d.iter().map(|x| x * x).sum::<f64>().sqrt());
                                let dw: Complex64 = (0..r.len())
                                    .map(|k| {
                                        let (a, b) = (gi.width[k], gj.width[k]);
                                        let half = 0.5
                                            * Complex64::new(
                                                -2.0 * b * (r[k] - gj.centre[k])
                                                    + 2.0 * a * (r[k] - gi.centre[k]),
                                                gi.momentum[k] + gj.momentum[k],
                                            );
                                        d[k] * half
                                    })
                                    .sum();
                                h += w * dw;
                            }
                            cross[(i, j)] = -h / m;
                            cross[(j, i)] = -h.conj() / m;
                            by_nodes = true;
                        }
                    }
                    Coupling::Overlap | Coupling::Hybrid => {
                        let want = Want {
                            overlap: true,
                            ..Want::default()
                        };
                        let evaluated =
                            evaluate_nodes(electronic, ti, nodes, &want, previous_path(&key))?;
                        quad.unsigned += usize::from(!evaluated.signed);
                        if evaluated.signed {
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
            match mode {
                Coupling::Vector => {
                    let centroid = Pair::new(gi, gj).centroid();
                    let d =
                        centroid_coupling(ti, &centroid, sj, electronic).map_err(|e| e.at(key))?;
                    largest_coupling =
                        largest_coupling.max(d.iter().map(|x| x * x).sum::<f64>().sqrt());
                    for (&(a, b), sign) in [(i, j), (j, i)].iter().zip([1.0, -1.0]) {
                        let pair = Pair::new(tbfs[a].gaussian(), tbfs[b].gaussian());
                        let dw: Complex64 = d
                            .iter()
                            .zip(pair.gradient())
                            .map(|(x, g)| sign * x * g)
                            .sum();
                        cross[(a, b)] = -dw / m;
                    }
                }
                Coupling::Overlap | Coupling::Hybrid => {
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
        tilde: vec![],
        quad: Some(quad),
    })
}

/// One end's matrices; in mode `Overlap` (`tau` given) the coupling is the step's.
fn assemble<C>(
    p: &Pieces<C>,
    tbfs: &[Tbf<C>],
    tau: Option<&[Vec<Vec<f64>>]>,
    node_tau: Option<&HashMap<(usize, usize), Vec<f64>>>,
) -> Matrices {
    let n = tbfs.len();
    let mut h = p.same.clone();
    for a in 0..n {
        for b in 0..n {
            let (sa, sb) = (tbfs[a].state(), tbfs[b].state());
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

/// The smallest eigenvalue of a Hermitian matrix: cyclic Jacobi on its real
/// symmetric embedding `[[Re, −Im], [Im, Re]]`, whose spectrum is the
/// matrix's, each eigenvalue twice.
fn smallest_eigenvalue(s: &Matrix) -> f64 {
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
                for k in 0..m {
                    let (akp, akq) = (a[k * m + p], a[k * m + q]);
                    a[k * m + p] = c * akp - sn * akq;
                    a[k * m + q] = sn * akp + c * akq;
                }
                for k in 0..m {
                    let (apk, aqk) = (a[p * m + k], a[q * m + k]);
                    a[p * m + k] = c * apk - sn * aqk;
                    a[q * m + k] = sn * apk + c * aqk;
                }
            }
        }
    }
    (0..m).map(|k| a[k * m + k]).fold(f64::INFINITY, f64::min)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::electronic::{Eigenvectors, Signs, Surrogate};
    use crate::gaussian::Gaussian;
    use crate::model::{Cut, Diabatic};
    use crate::property::Property;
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
        let m = cut.mass();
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
                let m = a.mass();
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
            let a = Tbf::new(&mut s, g.clone(), UPPER, m, vec![(0, 1)]).unwrap();
            let b = Tbf::continuing(&mut s, g.clone(), LOWER, m, vec![], a.carried(), a.signs())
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
        let m = Cut::WIDE.mass();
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

    fn pool(threads: usize) -> Arc<ThreadPool> {
        Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap(),
        )
    }

    /// [`two`] in mode `Hybrid` at `ε = 0` (#5003's property): B's `U` is A's
    /// carried to B's centre by the alignment.
    fn hybrid_two(
        cut: Cut,
        x0: f64,
        seed: u64,
        threads: usize,
    ) -> (Surrogate<Cut>, Basis<Eigenvectors>) {
        let (s, a, b) = placed(cut, x0, seed);
        let c = vec![Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)];
        let diabats = Diabats::new(Property::standard(0.0));
        let basis = Basis::hybrid(vec![a, b], c, &[None, Some(0)], diabats, pool(threads)).unwrap();
        (s, basis)
    }

    /// `H` and `S` Hermitian within 1e-12 and `S`'s diagonal 1 within 1e-12.
    fn check_hermitian(m: &Matrices) {
        assert!(m.h.hermiticity() <= 1e-12, "H: {:e}", m.h.hermiticity());
        assert!(m.s.hermiticity() <= 1e-12, "S: {:e}", m.s.hermiticity());
        for i in 0..m.s.dim() {
            let d = (m.s[(i, i)] - Complex64::new(1.0, 0.0)).norm();
            assert!(d <= 1e-12, "S_{i}{i} off 1 by {d:e}");
        }
    }

    /// The hybrid mode's two TBFs through the wide cut's passage, as
    /// [`drift`] runs the other modes (amplitudes `(0.8, 0.6i)`, 800 a.u.):
    /// at both ends of every step `H` and `S` Hermitian and `S`'s diagonal 1
    /// within 1e-12; returns the largest drift of `c†Sc` and the
    /// integrator's estimate of it ([`Step::drift_bound`]). `S` is not 1
    /// here: `e_AB` couples the two states.
    fn hybrid_drift(dt: f64) -> (f64, f64) {
        let (mut s, mut basis) = hybrid_two(Cut::WIDE, -4.0, 45, 2);
        basis.amplitudes = vec![Complex64::new(0.8, 0.0), Complex64::new(0.0, 0.6)];
        let n0 = basis.norm();
        let steps = (800.0 / dt).round() as usize;
        let (mut estimate, mut worst) = (0.0, 0.0_f64);
        let mut previous: Option<Matrix> = None;
        let mut largest_cross = 0.0_f64;
        for _ in 0..steps {
            let c2: f64 = basis.amplitudes().iter().map(|x| x.norm_sqr()).sum();
            let step = basis.step(&mut s, dt).unwrap();
            check_hermitian(&step.start);
            check_hermitian(&step.end);
            largest_cross = largest_cross.max(step.end.s[(0, 1)].norm());
            let (bound, m0) = step.drift_bound(previous.as_ref(), c2, dt);
            estimate += bound;
            previous = Some(m0);
            worst = worst.max((basis.norm() - n0).abs());
        }
        assert!(
            largest_cross > 1e-3,
            "S couples the states: {largest_cross:e}"
        );
        (worst, estimate)
    }

    /// The norm in mode `Hybrid` within the integrator's estimate at Δt = 2
    /// and 1 (#4960's bar for the other two modes), and second order, the
    /// drift falling by 4 within 10% when Δt halves, as there.
    #[test]
    fn hybrid_norm_is_within_the_integrators_estimate() {
        let (coarse, estimate) = hybrid_drift(2.0);
        let (fine, fine_estimate) = hybrid_drift(1.0);
        println!(
            "Hybrid: drift {coarse:e} (estimate {estimate:e}) at Δt = 2, \
             {fine:e} (estimate {fine_estimate:e}) at Δt = 1, ratio {:.3}",
            coarse / fine
        );
        assert!(coarse <= estimate && fine <= fine_estimate);
        let ratio = coarse / fine;
        assert!((ratio - 4.0).abs() <= 0.4, "order: ratio {ratio}");
    }

    /// For one TBF the hybrid mode's along-trajectory coupling, `G_01` of
    /// its frame, is #5003's `(Ũ Ũ̇ᵀ)_01` of [`diabatic::passage`] from the
    /// same start, sign seed and property: the same numbers, at `ε = 0` and
    /// `ε = 0.05`.
    #[test]
    fn hybrid_coupling_of_one_tbf_is_the_quasi_diabatic_one() {
        let start = diabatic::Initial {
            x: -4.0,
            p: 20.0,
            seed: 5003,
        };
        let (dt, steps) = (2.0, 400);
        for eps in [0.0, 0.05] {
            let property = Property::standard(eps);
            let reference = diabatic::passage(Cut::WIDE, property, start, dt, steps).unwrap();
            let mut s = Surrogate::new(Cut::WIDE, Signs::Seeded(start.seed));
            let m = Cut::WIDE.mass();
            let a = Tbf::new(&mut s, gaussian(start.x, start.p), UPPER, m, vec![(0, 1)]).unwrap();
            let mut basis = Basis::hybrid(
                vec![a],
                vec![Complex64::new(1.0, 0.0)],
                &[None],
                Diabats::new(property),
                pool(1),
            )
            .unwrap();
            let mut ours = Vec::with_capacity(steps);
            for _ in 0..steps {
                basis.step(&mut s, dt).unwrap();
                ours.push(basis.frames().unwrap()[0].generator.as_ref().unwrap()[1]);
            }
            assert_eq!(ours, reference.generator, "ε = {eps}");
        }
    }

    /// The hybrid assembly on a 1-thread and a 4-thread pool: every step's
    /// matrices and the amplitudes identical.
    #[test]
    fn hybrid_assembly_is_independent_of_thread_count() {
        let (mut s1, mut one) = hybrid_two(Cut::WIDE, -4.0, 46, 1);
        let (mut s4, mut four) = hybrid_two(Cut::WIDE, -4.0, 46, 4);
        for _ in 0..400 {
            let a = one.step(&mut s1, 2.0).unwrap();
            let b = four.step(&mut s4, 2.0).unwrap();
            assert_eq!(a, b);
            assert_eq!(one.amplitudes(), four.amplitudes());
        }
    }

    /// The final populations of [`two`]'s TBFs (seed 41, `c = (1, 0)`)
    /// after the wide cut's passage (400 steps of Δt = 2) in the three
    /// modes: reported, not gated (the bar against the grid is #5005's).
    /// Beside the Mulliken share ([`Basis::populations`]) the same-state
    /// block `Σ_{i,j on J} c_i* S_ij c_j` of the final `S`.
    #[test]
    fn hybrid_populations_beside_the_other_modes() {
        for mode in [Coupling::Vector, Coupling::Overlap, Coupling::Hybrid] {
            let (mut s, mut basis) = if mode == Coupling::Hybrid {
                hybrid_two(Cut::WIDE, -4.0, 41, 2)
            } else {
                two(Cut::WIDE, -4.0, mode, 41)
            };
            let n0 = basis.norm();
            for _ in 0..399 {
                basis.step(&mut s, 2.0).unwrap();
            }
            let step = basis.step(&mut s, 2.0).unwrap();
            let norm = basis.norm();
            let pop: Vec<f64> = basis.populations(2).iter().map(|p| p / norm).collect();
            let c = basis.amplitudes();
            let block: Vec<f64> = (0..2)
                .map(|j| {
                    let on: Vec<usize> = (0..2).filter(|&i| basis.tbfs()[i].state() == j).collect();
                    on.iter()
                        .flat_map(|&a| on.iter().map(move |&b| (a, b)))
                        .map(|(a, b)| (c[a].conj() * step.end.s[(a, b)] * c[b]).re / norm)
                        .sum()
                })
                .collect();
            println!(
                "{mode:?}: populations {pop:?} (same-state block {block:?}), norm drift {:e}, \
                 |S_AB| {:e}",
                (norm - n0).abs(),
                step.end.s[(0, 1)].norm()
            );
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
            let m = model.mass();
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
                    -sigma / m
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
}
