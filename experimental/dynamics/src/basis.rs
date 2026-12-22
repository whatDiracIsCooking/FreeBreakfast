//! A set of trajectory basis functions and their amplitudes (`note.md` §3, §5 to §8).
//!
//! A [`Basis`] holds TBFs ([`Tbf`]) and their complex amplitudes `c`. Each
//! [`Basis::step`] moves every TBF, assembles at the step's two ends the
//! overlap `S`, the Hamiltonian `H` and the right-acting time derivative `Ṡ`,
//! and advances `c` by the midpoint exponential of `M = S⁻¹ (H − i Ṡ)`. The
//! coupling between TBFs on different states is one of two forms,
//! [`Coupling`]. No spawning here: [`Basis::add`] places a new TBF with zero
//! amplitude, which is all a spawn needs of the basis.

use std::fmt;
use std::ops::{Index, IndexMut};

use num_complex::Complex64;

use crate::electronic::{self, Electronic, Want};
use crate::gaussian::Pair;
use crate::trajectory::{self, Tbf};

/// Below this smallest eigenvalue of `S` a step is refused: `S⁻¹` would
/// amplify rounding by more than 1e8 (`note.md` §8).
pub const ILL_CONDITIONED: f64 = 1e-8;

/// Below this `|O_KK|` between a TBF and a centroid the centroid's sign is
/// refused, not guessed: more than π/3 of rotation (`note.md` §6).
pub const CENTROID_SIGN: f64 = 0.5;

/// The form of the coupling between two TBFs on different states.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coupling {
    /// `−(1/m) S^χ d_IJ(R_c) · w`, `d` from one evaluation at the pair's centroid (`note.md` §6).
    Vector,
    /// `−(i/2) S^χ (τ̄⁽ⁱ⁾_IJ + τ̄⁽ʲ⁾_IJ)`, from each TBF's step overlap by
    /// norm-preserving interpolation; no coupling vector is asked for (`note.md` §7).
    Overlap,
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
    /// `S_ij = δ_{I_i I_j} ⟨χ_i|χ_j⟩`.
    pub s: Matrix,
    /// `H_ij` by the saddle-point evaluation and the basis's [`Coupling`].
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
}

/// The run's measures of the near-singular terms (#4962).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Record {
    /// The largest `|d_IJ|` a centroid evaluation returned; 0 in mode [`Coupling::Overlap`].
    pub largest_coupling: f64,
    /// The smallest eigenvalue of `S` at any step's end; infinite before the first step.
    pub smallest_eigenvalue: f64,
}

/// The step-independent parts of one end's matrices.
#[derive(Clone, Debug)]
struct Pieces {
    s: Matrix,
    /// The same-state elements of `H`, zero elsewhere.
    same: Matrix,
    sdot: Matrix,
    /// Between states: the coupling element (mode `Vector`) or `S^χ_ij` (mode `Overlap`).
    cross: Matrix,
    smallest: f64,
    largest_coupling: f64,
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
    /// The last step's end, reused as the next step's start.
    cache: Option<Pieces>,
    record: Record,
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
            tbfs.iter().all(|t| t.mass() == tbfs[0].mass()),
            "one mass for every TBF"
        );
        Basis {
            tbfs,
            amplitudes,
            mode,
            cache: None,
            record: Record {
                largest_coupling: 0.0,
                smallest_eigenvalue: f64::INFINITY,
            },
        }
    }

    /// Adds `tbf` with zero amplitude (a spawned child); the basis is rebuilt from now on.
    ///
    /// # Panics
    ///
    /// If its mass is not the basis's.
    pub fn add(&mut self, tbf: Tbf<C>) {
        assert_eq!(tbf.mass(), self.tbfs[0].mass(), "one mass for every TBF");
        self.tbfs.push(tbf);
        self.amplitudes.push(Complex64::new(0.0, 0.0));
        self.cache = None;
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
    pub fn populations(&self, states: usize) -> Vec<f64> {
        let mut out = vec![0.0; states];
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
            None => pieces(&self.tbfs, self.mode, electronic)?,
        };
        if start.smallest < ILL_CONDITIONED {
            let smallest = start.smallest;
            self.cache = Some(start);
            return Err(Error::IllConditioned { smallest });
        }
        let saved = self.tbfs.clone();
        let end = self.advance(electronic, dt);
        let end = match end {
            Ok(end) => end,
            Err(e) => {
                self.tbfs = saved;
                self.cache = Some(start);
                return Err(e);
            }
        };

        let tau = match self.mode {
            Coupling::Vector => None,
            Coupling::Overlap => Some(self.step_couplings(dt)),
        };
        let start_m = assemble(&start, &self.tbfs, tau.as_deref());
        let end_m = assemble(&end, &self.tbfs, tau.as_deref());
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
    ) -> Result<Pieces, Error> {
        for (index, t) in self.tbfs.iter_mut().enumerate() {
            t.step(electronic, dt)
                .map_err(|error| Error::Tbf { index, error })?;
        }
        let end = pieces(&self.tbfs, self.mode, electronic)?;
        if end.smallest < ILL_CONDITIONED {
            return Err(Error::IllConditioned {
                smallest: end.smallest,
            });
        }
        Ok(end)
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

/// The step-independent parts of `S`, `H` and `Ṡ` at the TBFs' current points.
fn pieces<C, E: Electronic<Carried = C>>(
    tbfs: &[Tbf<C>],
    mode: Coupling,
    electronic: &mut E,
) -> Result<Pieces, Error> {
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
    })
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

/// One end's matrices; in mode `Overlap` (`tau` given) the coupling is the step's.
fn assemble<C>(p: &Pieces, tbfs: &[Tbf<C>], tau: Option<&[Vec<Vec<f64>>]>) -> Matrices {
    let n = tbfs.len();
    let mut h = p.same.clone();
    for a in 0..n {
        for b in 0..n {
            let (sa, sb) = (tbfs[a].state(), tbfs[b].state());
            if sa == sb {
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
        let c = vec![Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)];
        (s, Basis::new(vec![a, b], c, mode))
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
}
