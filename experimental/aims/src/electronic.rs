//! The one way the dynamics sees electronic structure: [`Electronic`], and the
//! closed-form [`Surrogate`] over the model that implements it.
//!
//! States are numbered from 0 in ascending energy. The derivative coupling of
//! a pair is `d_IJ = ⟨φ_I|∇φ_J⟩`, so `d_JI = −d_IJ`; it changes sign with
//! either state's sign. The state overlap against a carried point is
//! `O_IJ = ⟨φ_I(R_carried)|φ_J(R)⟩`.
//!
//! A backend may leave blocks of states undiagonalised against each other (two
//! spins). Two states of different blocks have no `d_IJ`
//! ([`Electronic::derivative_coupled`]) but a potential, `W_IJ =
//! ⟨φ_I|Ĥ_el|φ_J⟩` ([`Point::potential`]), and the energies ascend within a
//! block, not over all states.

use std::fmt;

use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::model::{Diabatic, Mat2, diagonalize};

/// What one evaluation is asked for, beyond the energies (always returned).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Want {
    /// The states whose energy gradients are wanted.
    pub gradients: Vec<usize>,
    /// The ordered pairs `(I, J)` whose derivative-coupling vectors `d_IJ` are wanted.
    pub couplings: Vec<(usize, usize)>,
    /// Whether the state overlap with the carried point is wanted.
    pub overlap: bool,
    /// Whether the potential coupling between the states is wanted; a backend
    /// that has none returns none.
    pub potential: bool,
    /// Whether the dipoles are wanted, as a field needs them; a backend that
    /// has none returns none.
    pub dipoles: bool,
}

impl Want {
    /// Whether this can be asked at `geometry` of a model of `dim` coordinates
    /// and `states` states, with a carried point or without.
    pub(crate) fn check(
        &self,
        geometry: &[f64],
        dim: usize,
        states: usize,
        carried: bool,
    ) -> Result<(), Error> {
        if geometry.len() != dim {
            return Err(Error::Geometry {
                expected: dim,
                got: geometry.len(),
            });
        }
        let check = |state: usize| {
            if state < states {
                Ok(())
            } else {
                Err(Error::State { state, states })
            }
        };
        for &s in &self.gradients {
            check(s)?;
        }
        for &(i, j) in &self.couplings {
            check(i)?;
            check(j)?;
            if i == j {
                return Err(Error::Pair { state: i });
            }
        }
        if self.overlap && !carried {
            return Err(Error::NoCarried);
        }
        Ok(())
    }
}

/// One evaluation's result: the energies of all N states and what [`Want`] asked for.
#[derive(Clone, Debug, PartialEq)]
pub struct Point {
    /// The N adiabatic energies, ascending within each block of states.
    pub energies: Vec<f64>,
    /// `gradients[I]` is `∇E_I` if state I's gradient was wanted.
    pub gradients: Vec<Option<Vec<f64>>>,
    /// `(I, J, d_IJ)` for each wanted pair, in the order of [`Want::couplings`].
    pub couplings: Vec<(usize, usize, Vec<f64>)>,
    /// `overlap[I][J] = ⟨φ_I(R_carried)|φ_J(R)⟩`, if wanted.
    pub overlap: Option<Vec<Vec<f64>>>,
    /// `potential[I][J] = W_IJ`, hartree, if wanted and the backend has one:
    /// real, symmetric, of zero diagonal (the energies are apart). It changes
    /// sign with either state's sign.
    pub potential: Option<Vec<Vec<f64>>>,
    /// `dipoles[c][I][J] = ⟨φ_I|μ_c|φ_J⟩` in e·bohr, one matrix per component of
    /// the field, if wanted and the backend has them: real, symmetric, the
    /// states' own dipoles on the diagonal. An element off it changes sign with
    /// either state's sign.
    pub dipoles: Option<Vec<Vec<Vec<f64>>>>,
}

impl Point {
    /// `∇E_I`, if it was wanted.
    pub fn gradient(&self, state: usize) -> Option<&[f64]> {
        self.gradients.get(state)?.as_deref()
    }

    /// `d_IJ` for the pair exactly as it was wanted (`(J, I)` is not looked up).
    pub fn coupling(&self, i: usize, j: usize) -> Option<&[f64]> {
        self.couplings
            .iter()
            .find(|(a, b, _)| (*a, *b) == (i, j))
            .map(|(_, _, d)| d.as_slice())
    }

    /// Each state I multiplied by `signs[I]`: the couplings, the potential
    /// and the dipoles follow. The overlap, which has another point's states
    /// too, does not.
    pub(crate) fn sign(&mut self, signs: &[f64]) {
        for (i, j, d) in &mut self.couplings {
            let s = signs[*i] * signs[*j];
            d.iter_mut().for_each(|x| *x *= s);
        }
        let matrices = self.dipoles.iter_mut().flatten().chain(&mut self.potential);
        for matrix in matrices {
            for (row, si) in matrix.iter_mut().zip(signs) {
                row.iter_mut().zip(signs).for_each(|(x, sj)| *x *= si * sj);
            }
        }
    }
}

/// Why an evaluation was refused.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// The geometry has the wrong number of coordinates.
    Geometry { expected: usize, got: usize },
    /// A wanted state is not one of the N.
    State { state: usize, states: usize },
    /// A coupling of a state with itself was wanted.
    Pair { state: usize },
    /// The overlap was wanted with no carried point.
    NoCarried,
    /// A derivative coupling was wanted between states of two blocks, which
    /// have a potential instead.
    AcrossBlocks { i: usize, j: usize },
    /// A coupling was wanted between two states closer than the surrogate resolves.
    Degenerate { i: usize, j: usize, gap: f64 },
    /// The backend's electronic structure stopped at its iteration cap; at 0,
    /// what it starts from without a carried point did.
    NotConverged { iterations: usize },
    /// The backend failed otherwise (a solver raised, a carried point of
    /// another system); its own message.
    Backend(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Geometry { expected, got } => {
                write!(f, "geometry has {got} coordinates, the model {expected}")
            }
            Error::State { state, states } => {
                write!(f, "state {state} wanted of {states} states")
            }
            Error::Pair { state } => write!(f, "coupling of state {state} with itself wanted"),
            Error::NoCarried => write!(f, "state overlap wanted with no carried point"),
            Error::AcrossBlocks { i, j } => write!(
                f,
                "derivative coupling of states {i} and {j} wanted across two blocks, \
                 which a potential couples"
            ),
            Error::Degenerate { i, j, gap } => {
                write!(
                    f,
                    "coupling of states {i} and {j} wanted at a gap of {gap:e}"
                )
            }
            Error::NotConverged { iterations: 0 } => {
                write!(f, "electronic structure's own start not converged")
            }
            Error::NotConverged { iterations } => {
                write!(
                    f,
                    "electronic structure not converged in {iterations} iterations"
                )
            }
            Error::Backend(what) => write!(f, "backend: {what}"),
        }
    }
}

impl std::error::Error for Error {}

/// One evaluation of an [`Electronic::evaluate_batch`]: the arguments of
/// [`Electronic::evaluate`], all it depends on.
#[derive(Debug)]
pub struct Request<'a, C> {
    /// Where the states are wanted.
    pub geometry: &'a [f64],
    /// What is wanted there.
    pub want: &'a Want,
    /// The point to start from, and to take the overlap against.
    pub carried: Option<&'a C>,
}

// Derived, both would ask `C: Copy`.
impl<C> Clone for Request<'_, C> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<C> Copy for Request<'_, C> {}

/// Electronic structure as the dynamics sees it.
pub trait Electronic {
    /// What a trajectory basis function carries between its evaluations; opaque to the dynamics.
    type Carried;

    /// The states at `geometry`, with what `want` asks for; the overlap is
    /// taken against `carried`, the [`Electronic::Carried`] an earlier call returned.
    fn evaluate(
        &mut self,
        geometry: &[f64],
        want: &Want,
        carried: Option<&Self::Carried>,
    ) -> Result<(Point, Self::Carried), Error>;

    /// Whether states I and J, I ≠ J, have a `d_IJ`: not if they are of two
    /// blocks. The dynamics asks for no `d_IJ` of a pair this denies. A
    /// wrapper passes its backend's answer on.
    fn derivative_coupled(&self, _i: usize, _j: usize) -> bool {
        true
    }

    /// The answers to `requests`, none of which depends on another: answer k
    /// is request k's, in whatever order they were made. The answers may end
    /// at the first error, and nothing after it is read; without an error
    /// there is one a request.
    ///
    /// By default one [`Electronic::evaluate`] after another, up to the first
    /// error. A backend that runs several at once overrides it, and one that
    /// wraps another forwards it.
    fn evaluate_batch(
        &mut self,
        requests: &[Request<'_, Self::Carried>],
    ) -> Vec<Result<(Point, Self::Carried), Error>> {
        let mut made = Vec::with_capacity(requests.len());
        for r in requests {
            made.push(self.evaluate(r.geometry, r.want, r.carried));
            if made.last().is_some_and(Result::is_err) {
                break;
            }
        }
        made
    }
}

/// A backend whose every call asks for the dipoles too: what places a TBF
/// under a field, before there is a point to tell that there is one.
pub(crate) struct Lit<'a, E>(pub(crate) &'a mut E);

impl<E: Electronic> Electronic for Lit<'_, E> {
    type Carried = E::Carried;

    fn evaluate(
        &mut self,
        geometry: &[f64],
        want: &Want,
        carried: Option<&Self::Carried>,
    ) -> Result<(Point, Self::Carried), Error> {
        let want = Want {
            dipoles: true,
            ..want.clone()
        };
        self.0.evaluate(geometry, &want, carried)
    }

    fn evaluate_batch(
        &mut self,
        requests: &[Request<'_, Self::Carried>],
    ) -> Vec<Result<(Point, Self::Carried), Error>> {
        let lit = |r: &Request<'_, E::Carried>| Want {
            dipoles: true,
            ..r.want.clone()
        };
        let wants: Vec<Want> = requests.iter().map(lit).collect();
        let asked = requests.iter().zip(&wants);
        let asked: Vec<_> = asked.map(|(r, want)| Request { want, ..*r }).collect();
        self.0.evaluate_batch(&asked)
    }

    fn derivative_coupled(&self, i: usize, j: usize) -> bool {
        self.0.derivative_coupled(i, j)
    }
}

/// A backend that can overlap the states of any two points it carried. Its
/// own trait, so that a backend without it still runs every mode that needs none.
pub trait Overlaps: Electronic {
    /// `O_IJ = ⟨φ_I(a)|φ_J(b)⟩` over all N states, with the signs each point's
    /// evaluation returned; no electronic structure is solved.
    fn between(&mut self, a: &Self::Carried, b: &Self::Carried) -> Result<Vec<Vec<f64>>, Error>;
}

/// A backend whose run can be checkpointed ([`crate::run::start`],
/// [`crate::run::resume`]): its [`Electronic::Carried`] as bytes out and
/// bytes in, and its own state, if it has any that later calls depend on
/// (a generator, a counter). The dynamics treats the bytes as opaque; a
/// value read back must be the one written to the bit, since the resumed
/// run is the uninterrupted one exactly.
pub trait Persist: Electronic {
    /// `carried` as bytes.
    fn carried_out(&self, carried: &Self::Carried) -> Vec<u8>;

    /// The carried state [`Persist::carried_out`] wrote as `bytes`, or why not.
    fn carried_in(&self, bytes: &[u8]) -> Result<Self::Carried, String>;

    /// The backend's own state; by default none.
    fn state_out(&self) -> Vec<u8> {
        vec![]
    }

    /// Restores the state [`Persist::state_out`] wrote, or says why not; by
    /// default it takes only none.
    fn state_in(&mut self, bytes: &[u8]) -> Result<(), String> {
        if bytes.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "{} bytes of state for a backend with none",
                bytes.len()
            ))
        }
    }
}

/// Whether the surrogate multiplies each eigenvector by a random sign per call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Signs {
    /// The model's own continuous convention ([`diagonalize`]).
    Off,
    /// A sign per state per call, drawn from a generator with this seed.
    Seeded(u64),
}

impl Signs {
    /// The generator the signs are drawn from, if any are.
    pub(crate) fn generator(self) -> Option<ChaCha8Rng> {
        match self {
            Signs::Off => None,
            Signs::Seeded(seed) => Some(ChaCha8Rng::seed_from_u64(seed)),
        }
    }
}

/// A sign generator's state as bytes: its seed, stream and word position;
/// none with [`Signs::Off`].
pub(crate) fn signs_out(rng: &Option<ChaCha8Rng>) -> Vec<u8> {
    let Some(rng) = rng else {
        return vec![];
    };
    let mut out = rng.get_seed().to_vec();
    out.extend(rng.get_stream().to_le_bytes());
    out.extend(rng.get_word_pos().to_le_bytes());
    out
}

/// Restores the generator [`signs_out`] wrote, or says why not.
pub(crate) fn signs_in(rng: &mut Option<ChaCha8Rng>, bytes: &[u8]) -> Result<(), String> {
    match (rng, bytes.len()) {
        (None, 0) => Ok(()),
        (Some(rng), 56) => {
            let seed: [u8; 32] = bytes[..32].try_into().unwrap();
            *rng = ChaCha8Rng::from_seed(seed);
            rng.set_stream(u64::from_le_bytes(bytes[32..40].try_into().unwrap()));
            rng.set_word_pos(u128::from_le_bytes(bytes[40..].try_into().unwrap()));
            Ok(())
        }
        (None, n) => Err(format!(
            "{n} bytes of sign state for a surrogate with signs off"
        )),
        (Some(_), n) => Err(format!("{n} bytes of sign state, not 56")),
    }
}

/// The surrogate's carried state: the eigenvectors as columns,
/// `0[component][state]`, with the signs that call drew.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Eigenvectors(pub Mat2);

/// Below this gap (hartree) a coupling is refused: `d_IJ` would exceed `|∇W|` by 1e12.
pub(crate) const DEGENERATE_GAP: f64 = 1e-12;

/// The two-state model behind [`Electronic`], with a real code's arbitrary state signs.
#[derive(Clone, Debug)]
pub struct Surrogate<M> {
    model: M,
    rng: Option<ChaCha8Rng>,
}

impl<M: Diabatic> Surrogate<M> {
    /// The surrogate of `model`, its signs as `signs` says.
    pub fn new(model: M, signs: Signs) -> Self {
        Surrogate {
            model,
            rng: signs.generator(),
        }
    }

    /// The model it evaluates.
    pub fn model(&self) -> &M {
        &self.model
    }
}

fn column(v: &Mat2, j: usize) -> [f64; 2] {
    [v[0][j], v[1][j]]
}

/// `O_IJ = ⟨a_I|b_J⟩` of two points' eigenvectors.
fn overlap(a: &Mat2, b: &Mat2) -> Vec<Vec<f64>> {
    (0..2)
        .map(|i| {
            (0..2)
                .map(|j| {
                    let (a, b) = (column(a, i), column(b, j));
                    a[0] * b[0] + a[1] * b[1]
                })
                .collect()
        })
        .collect()
}

fn bilinear(a: [f64; 2], m: &Mat2, b: [f64; 2]) -> f64 {
    a[0] * (m[0][0] * b[0] + m[0][1] * b[1]) + a[1] * (m[1][0] * b[0] + m[1][1] * b[1])
}

impl<M: Diabatic> Electronic for Surrogate<M> {
    type Carried = Eigenvectors;

    fn evaluate(
        &mut self,
        geometry: &[f64],
        want: &Want,
        carried: Option<&Eigenvectors>,
    ) -> Result<(Point, Eigenvectors), Error> {
        const N: usize = 2;
        want.check(geometry, self.model.dim(), N, carried.is_some())?;

        let (energies, mut v) = diagonalize(&self.model.w(geometry));
        if let Some(rng) = &mut self.rng {
            let flips: [bool; N] = [rng.random(), rng.random()];
            for row in &mut v {
                for (x, &flip) in row.iter_mut().zip(&flips) {
                    if flip {
                        *x = -*x;
                    }
                }
            }
        }
        let dw = self.model.grad_w(geometry);
        let element = |i: usize, j: usize| -> Vec<f64> {
            dw.iter()
                .map(|m| bilinear(column(&v, i), m, column(&v, j)))
                .collect()
        };

        let mut gradients = vec![None; N];
        for &s in &want.gradients {
            gradients[s] = Some(element(s, s));
        }
        let mut couplings = Vec::with_capacity(want.couplings.len());
        for &(i, j) in &want.couplings {
            let gap = energies[j] - energies[i];
            if gap.abs() < DEGENERATE_GAP {
                return Err(Error::Degenerate { i, j, gap });
            }
            let d = element(i, j).into_iter().map(|x| x / gap).collect();
            couplings.push((i, j, d));
        }
        let overlap = match (want.overlap, carried) {
            (true, Some(Eigenvectors(c))) => Some(overlap(c, &v)),
            _ => None,
        };
        let point = Point {
            energies: energies.to_vec(),
            gradients,
            couplings,
            overlap,
            potential: None,
            dipoles: None,
        };
        Ok((point, Eigenvectors(v)))
    }
}

impl<M: Diabatic> Overlaps for Surrogate<M> {
    fn between(
        &mut self,
        Eigenvectors(a): &Eigenvectors,
        Eigenvectors(b): &Eigenvectors,
    ) -> Result<Vec<Vec<f64>>, Error> {
        Ok(overlap(a, b))
    }
}

/// The eigenvectors as their four floats' bits, row major, little endian;
/// the state, the sign generator's seed, stream and word position (none
/// with [`Signs::Off`]).
impl<M: Diabatic> Persist for Surrogate<M> {
    fn carried_out(&self, Eigenvectors(v): &Eigenvectors) -> Vec<u8> {
        v.iter().flatten().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn carried_in(&self, bytes: &[u8]) -> Result<Eigenvectors, String> {
        if bytes.len() != 32 {
            return Err(format!("{} bytes of eigenvectors, not 32", bytes.len()));
        }
        let x = |k: usize| f64::from_le_bytes(bytes[8 * k..8 * k + 8].try_into().unwrap());
        Ok(Eigenvectors([[x(0), x(1)], [x(2), x(3)]]))
    }

    fn state_out(&self) -> Vec<u8> {
        signs_out(&self.rng)
    }

    fn state_in(&mut self, bytes: &[u8]) -> Result<(), String> {
        signs_in(&mut self.rng, bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Cone, Cut};

    /// Geometries uniform in [-3, 3]², at least 0.5 bohr from the intersection.
    fn geometries(seed: u64, count: usize) -> Vec<[f64; 2]> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            let r = [rng.random_range(-3.0..3.0), rng.random_range(-3.0..3.0)];
            if f64::hypot(r[0], r[1]) >= 0.5 {
                out.push(r);
            }
        }
        out
    }

    fn all() -> Want {
        Want {
            gradients: vec![0, 1],
            couplings: vec![(0, 1)],
            ..Want::default()
        }
    }

    fn cones() -> [Cone; 2] {
        [
            Cone::STANDARD,
            Cone {
                k: 0.002,
                ..Cone::STANDARD
            },
        ]
    }

    /// (a) `∇E_I` against a central difference of `E_I`, h = 1e-4.
    ///
    /// Bar 1e-8 hartree/bohr: the difference's truncation is `h²/6 |∂³E|`, and
    /// `E = ½k r² ± ρ` with `ρ = |(κx, λy)|` has `|∂³ρ| ≲ 3 κ / r²` at κ = λ, so
    /// `h²/6 · 3·0.01/0.25 = 2e-10` at r ≥ 0.5; the rounding is
    /// `ε |E| / h ≈ 1e-16 · 0.05 / 1e-4 = 5e-14`. The bar holds both with room.
    #[test]
    fn gradients_match_central_differences() {
        let h = 1e-4;
        for cone in cones() {
            let mut s = Surrogate::new(cone, Signs::Seeded(11));
            for r in geometries(1, 200) {
                let (p, _) = s.evaluate(&r, &all(), None).unwrap();
                for state in 0..2 {
                    let g = p.gradient(state).unwrap();
                    for k in 0..2 {
                        let (mut a, mut b) = (r, r);
                        a[k] += h;
                        b[k] -= h;
                        let ea = s.evaluate(&a, &Want::default(), None).unwrap().0.energies;
                        let eb = s.evaluate(&b, &Want::default(), None).unwrap().0.energies;
                        let fd = (ea[state] - eb[state]) / (2.0 * h);
                        assert!(
                            (g[k] - fd).abs() <= 1e-8,
                            "state {state} k {k} at {r:?}: {} against {fd}",
                            g[k]
                        );
                    }
                }
            }
        }
    }

    /// (a) `d_01` against a central difference of the sign-aligned eigenvectors,
    /// `⟨φ_0(R)|(φ_1(R+h) − φ_1(R−h))/2h⟩`, h = 1e-4.
    ///
    /// Bar 1e-6 relative: the mixing angle's derivatives scale as `1/r` per
    /// order, so the truncation is about `(h/r)²/6 ≈ 7e-9` relative at r ≥ 0.5;
    /// the rounding is `ε/h` against `|d| ≥ 1/(2·4.3)`, about 1e-11 relative.
    #[test]
    fn couplings_match_central_differences() {
        let h = 1e-4;
        let dot = |a: [f64; 2], b: [f64; 2]| a[0] * b[0] + a[1] * b[1];
        for cone in cones() {
            let mut s = Surrogate::new(cone, Signs::Seeded(12));
            for r in geometries(2, 200) {
                let (p, Eigenvectors(v)) = s.evaluate(&r, &all(), None).unwrap();
                let d = p.coupling(0, 1).unwrap();
                let norm = d[0].hypot(d[1]);
                let mut err = 0.0_f64;
                for k in 0..2 {
                    let mut aligned = [[0.0; 2]; 2];
                    for (slot, sign) in [(0, 1.0), (1, -1.0)] {
                        let mut q = r;
                        q[k] += sign * h;
                        let (_, Eigenvectors(u)) = s.evaluate(&q, &Want::default(), None).unwrap();
                        let mut c = column(&u, 1);
                        if dot(c, column(&v, 1)) < 0.0 {
                            c = [-c[0], -c[1]];
                        }
                        aligned[slot] = c;
                    }
                    let dphi = [
                        (aligned[0][0] - aligned[1][0]) / (2.0 * h),
                        (aligned[0][1] - aligned[1][1]) / (2.0 * h),
                    ];
                    err = err.hypot(d[k] - dot(column(&v, 0), dphi));
                }
                assert!(err <= 1e-6 * norm, "at {r:?}: |d| = {norm}, error {err}");
            }
        }
    }

    /// The overlap against a carried point 1e-3 bohr away recovers the drawn
    /// signs: aligned by the overlap's diagonal, the eigenvectors agree within
    /// 1e-2. They differ by the states' rotation, `|d| · 1e-3 ≤ 1e-3 / (2·0.5)`
    /// at r ≥ 0.5, so 1e-2 holds it tenfold, while a missed flip is off by 2.
    #[test]
    fn overlap_recovers_the_drawn_signs() {
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let want = Want {
            overlap: true,
            ..Want::default()
        };
        let mut s = Surrogate::new(Cone::STANDARD, Signs::Seeded(13));
        let mut flips = 0;
        for r in geometries(4, 500) {
            let angle: f64 = rng.random_range(0.0..std::f64::consts::TAU);
            let q = [r[0] + 1e-3 * angle.cos(), r[1] + 1e-3 * angle.sin()];
            let (_, carried) = s.evaluate(&r, &Want::default(), None).unwrap();
            let (p, Eigenvectors(u)) = s.evaluate(&q, &want, Some(&carried)).unwrap();
            let o = p.overlap.unwrap();
            for j in 0..2 {
                let sign = o[j][j].signum();
                if sign < 0.0 {
                    flips += 1;
                }
                for (row, carried_row) in u.iter().zip(&carried.0) {
                    let diff = (sign * row[j] - carried_row[j]).abs();
                    assert!(diff <= 1e-2, "state {j} at {r:?}: {diff}");
                }
            }
        }
        // The signs were drawn: about half of the 1000 states flipped.
        assert!((300..700).contains(&flips), "{flips} flips");
    }

    /// `between(a, b)` at seeded pairs of points, up to 8 bohr apart and each
    /// with its own drawn signs: `between(b, a)`'s transpose to the bit (the
    /// same products in the same order), and the overlap `evaluate` returns at
    /// `b` against `a` within the issue's 1e-14 (rounding of an O(1) sum).
    #[test]
    fn between_is_the_evaluated_overlap() {
        let want = Want {
            overlap: true,
            ..Want::default()
        };
        for cone in cones() {
            let mut s = Surrogate::new(cone, Signs::Seeded(16));
            for (ra, rb) in geometries(8, 200).iter().zip(geometries(9, 200)) {
                let (_, a) = s.evaluate(ra, &Want::default(), None).unwrap();
                let (p, b) = s.evaluate(&rb, &want, Some(&a)).unwrap();
                let evaluated = p.overlap.unwrap();
                let (ab, ba) = (s.between(&a, &b).unwrap(), s.between(&b, &a).unwrap());
                for i in 0..2 {
                    for j in 0..2 {
                        assert_eq!(ab[i][j].to_bits(), ba[j][i].to_bits());
                        let diff = (ab[i][j] - evaluated[i][j]).abs();
                        assert!(diff <= 1e-14, "({i}, {j}) at {ra:?}, {rb:?}: {diff:e}");
                    }
                }
            }
        }
    }

    /// A surrogate restored from another's state draws the same signs, and
    /// its carried state reads back to the bit.
    #[test]
    fn persisted_state_continues_the_signs() {
        let mut a = Surrogate::new(Cone::STANDARD, Signs::Seeded(15));
        for r in geometries(6, 7) {
            a.evaluate(&r, &Want::default(), None).unwrap();
        }
        let mut b = Surrogate::new(Cone::STANDARD, Signs::Seeded(99));
        b.state_in(&a.state_out()).unwrap();
        for r in geometries(7, 20) {
            let (_, va) = a.evaluate(&r, &Want::default(), None).unwrap();
            let (_, vb) = b.evaluate(&r, &Want::default(), None).unwrap();
            assert_eq!(va, vb);
            assert_eq!(b.carried_in(&a.carried_out(&va)).unwrap(), va);
        }
        assert!(b.carried_in(&[0; 31]).is_err());
        let mut off = Surrogate::new(Cone::STANDARD, Signs::Off);
        assert!(off.state_in(&a.state_out()).is_err());
        assert!(off.state_in(&off.state_out()).is_ok());
    }

    /// The drawn signs are switchable: off, the eigenvectors are the model's own.
    #[test]
    fn signs_off_is_the_model_convention() {
        let mut s = Surrogate::new(Cone::STANDARD, Signs::Off);
        for r in geometries(5, 50) {
            let (_, Eigenvectors(v)) = s.evaluate(&r, &Want::default(), None).unwrap();
            assert_eq!(v, diagonalize(&Cone::STANDARD.w(&r)).1);
        }
    }

    /// On the cut the gap at x = 0 is `2 λ b`; W there is `λ b σx`, whose
    /// eigenvalues `±|λ b|` are one `hypot` of an exact zero, so 1e-14 is rounding.
    #[test]
    fn cut_gap_is_two_lambda_b() {
        for cut in [Cut::WIDE, Cut::NARROW] {
            let mut s = Surrogate::new(cut, Signs::Seeded(14));
            let (p, _) = s.evaluate(&[0.0], &all(), None).unwrap();
            let gap = p.energies[1] - p.energies[0];
            assert!(
                (gap - cut.gap()).abs() <= 1e-14,
                "{gap} against {}",
                cut.gap()
            );
        }
        assert!((Cut::WIDE.gap() - 0.01).abs() <= 1e-15);
        assert!((Cut::NARROW.gap() - 0.002).abs() <= 1e-15);
    }

    #[test]
    fn refusals() {
        let mut s = Surrogate::new(Cone::STANDARD, Signs::Off);
        let none = Want::default();
        assert_eq!(
            s.evaluate(&[0.0], &none, None).unwrap_err(),
            Error::Geometry {
                expected: 2,
                got: 1
            }
        );
        let state = Want {
            gradients: vec![2],
            ..Want::default()
        };
        assert_eq!(
            s.evaluate(&[1.0, 1.0], &state, None).unwrap_err(),
            Error::State {
                state: 2,
                states: 2
            }
        );
        let pair = Want {
            couplings: vec![(1, 1)],
            ..Want::default()
        };
        assert_eq!(
            s.evaluate(&[1.0, 1.0], &pair, None).unwrap_err(),
            Error::Pair { state: 1 }
        );
        let overlap = Want {
            overlap: true,
            ..Want::default()
        };
        assert_eq!(
            s.evaluate(&[1.0, 1.0], &overlap, None).unwrap_err(),
            Error::NoCarried
        );
        assert!(matches!(
            s.evaluate(&[0.0, 0.0], &all(), None).unwrap_err(),
            Error::Degenerate { i: 0, j: 1, .. }
        ));
    }
}
