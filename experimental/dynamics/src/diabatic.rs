//! The deciding experiment on the model: the quasi-diabatic coupling
//! `(U U̇ᵀ)_01` against the exact `d_01 · v` along one TBF's passage.
//!
//! At each point of a TBF's path (#4959's [`Tbf`]) the property of
//! [`crate::property`] is taken in the backend's adiabatic basis, with the
//! signs it drew, and maximized by `fb-diabatization-toy`'s [`Stack`]: its
//! `U` (column A is diabat A's coefficients on the adiabats). The `U`s are
//! aligned along the path by the toy's [`track`] with the backend's state
//! overlap between consecutive points, and carried into the TBF's continuous
//! sign convention, `Ũ = S U` with `S` the TBF's signs.
//!
//! With `ψ = φ Ũ` the diabats and `φ` the adiabats, `ψ̇ = 0` (exact diabats)
//! is `τ = φᵀ φ̇ = Ũ Ũ̇ᵀ`, so `(Ũ Ũ̇ᵀ)_01 = d_01 · v`. Over a step the
//! left side is taken as the principal generator of `Ũ_n Ũ_{n+1}ᵀ`
//! ([`track::generator`] of the transposes), whose time integral telescopes
//! into the diabats' total turn on the adiabats; the right side is
//! integrated along each step's chord at a sub-step that resolves the spike.

use std::fmt;

use fb_diabatization_toy::track::{self, Path, PathError};
use fb_diabatization_toy::{Options, Stack};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::ThreadPool;
use rayon::prelude::*;

use crate::electronic::{Eigenvectors, Signs, Surrogate};
use crate::gaussian::Gaussian;
use crate::model::{Cut, Diabatic, Mat2, diagonalize};
use crate::property::Property;
use crate::trajectory::{self, Tbf};

/// The TBF's state: the upper one, as #4961's wavepacket starts.
const UPPER: usize = 1;
/// The milestone's width; it does not enter the motion.
const ALPHA: f64 = 0.5;
/// The reference's largest sub-step along a chord (bohr): on the narrow
/// spike (peak 5, half width 0.1 bohr) composite Simpson's error is about
/// 2e-8 over the spike, 1.5e-8 of its ≈ 1.4 rad (as `basis.rs`'s test).
const SUB_STEP: f64 = 2e-3;

/// Why a passage could not be run.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// The TBF could not be placed or stepped.
    Trajectory(trajectory::Error),
    /// The property's stack was refused or its maximization did not converge.
    Maximize(fb_diabatization_toy::Error),
    /// The `U`s could not be aligned along the path.
    Track(PathError),
    /// The step's `Ũ_n Ũ_{n+1}ᵀ` has no principal generator.
    Generator { step: usize, error: track::Error },
    /// A TBF's fresh `U` could not be aligned to the one it continues, or
    /// its step's `Ũ_n Ũ_{n+1}ᵀ` has no principal generator (the hybrid
    /// mode's [`Frame`]).
    Frame(track::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Trajectory(e) => write!(f, "trajectory: {e}"),
            Error::Maximize(e) => write!(f, "maximization: {e}"),
            Error::Track(e) => write!(f, "tracking at point {}: {:?}", e.point, e.error),
            Error::Generator { step, error } => write!(f, "generator of step {step}: {error:?}"),
            Error::Frame(e) => write!(f, "diabatic frame: {e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<trajectory::Error> for Error {
    fn from(e: trajectory::Error) -> Self {
        Error::Trajectory(e)
    }
}

impl From<fb_diabatization_toy::Error> for Error {
    fn from(e: fb_diabatization_toy::Error) -> Self {
        Error::Maximize(e)
    }
}

/// One initial condition: the TBF's centre and momentum on the cut, and the
/// seed of its backend's signs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Initial {
    pub x: f64,
    pub p: f64,
    pub seed: u64,
}

/// A seeded set of `count` initial conditions about `x0` with `P = 20`:
/// `x0 ± 0.25` bohr, `20 ± 1`, and a sign seed each.
pub fn initial_conditions(seed: u64, count: usize, x0: f64) -> Vec<Initial> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..count)
        .map(|_| Initial {
            x: x0 + rng.random_range(-0.25..0.25),
            p: 20.0 + rng.random_range(-1.0..1.0),
            seed: rng.random(),
        })
        .collect()
}

/// One passage: per point, and per step between point `n` and `n + 1`.
#[derive(Clone, Debug, PartialEq)]
pub struct Passage {
    /// The points' times, from 0.
    pub times: Vec<f64>,
    /// The TBF's centre x at each point.
    pub centres: Vec<f64>,
    /// `d_01 · P/m` at each point, in the TBF's convention.
    pub dv: Vec<f64>,
    /// Per step: `(Ũ Ũ̇ᵀ)_01`, the principal generator of `Ũ_n Ũ_{n+1}ᵀ` over Δt.
    pub generator: Vec<f64>,
    /// Per step: `∫ d_01 · v dt` along the step's chord, the reference.
    pub step_dv: Vec<f64>,
    /// Per step: the tracking's residual diabatic coupling, `K_01` of
    /// `U_nᵀ O U_{n+1} = exp(K Δt)` (zero for exact diabats).
    pub residual_coupling: Vec<f64>,
    /// Per point: `V U`, the tracked diabats on the model's diabatic basis
    /// (row-major; independent of the backend's signs).
    pub diabats: Vec<[f64; 4]>,
    /// Per point: `W = Uᵀ E U`, row-major.
    pub w: Vec<[f64; 4]>,
}

impl Passage {
    /// `Σ Δt (Ũ Ũ̇ᵀ)_01` over the passage.
    pub fn integral_generator(&self) -> f64 {
        self.generator
            .iter()
            .zip(self.times.windows(2))
            .map(|(g, t)| g * (t[1] - t[0]))
            .sum()
    }

    /// `∫ d_01 · v dt` over the passage.
    pub fn integral_dv(&self) -> f64 {
        self.step_dv.iter().sum()
    }

    /// The two running integrals at each point, from 0 at the first.
    pub fn running(&self) -> (Vec<f64>, Vec<f64>) {
        let mut g = vec![0.0];
        let mut d = vec![0.0];
        for (n, t) in self.times.windows(2).enumerate() {
            g.push(g[n] + self.generator[n] * (t[1] - t[0]));
            d.push(d[n] + self.step_dv[n]);
        }
        (g, d)
    }

    /// The pointwise residual: the largest over the steps of
    /// `|(Ũ Ũ̇ᵀ)_01 − (∫_step d_01 · v dt)/Δt|`.
    pub fn largest_residual(&self) -> f64 {
        self.generator
            .iter()
            .zip(&self.step_dv)
            .zip(self.times.windows(2))
            .map(|((g, d), t)| (g - d / (t[1] - t[0])).abs())
            .fold(0.0, f64::max)
    }
}

/// `U` at a point: the maximum of the one-matrix stack of `property` in the
/// adiabatic basis `v`, from the identity. Row-major 2×2.
pub fn u_at(property: &Property, r: &[f64], v: &Eigenvectors) -> Result<Vec<f64>, Error> {
    let stack = Stack::new(2, vec![property.adiabatic(r, v)], vec![1.0])?;
    Ok(stack.maximize(None, Options::default())?.u)
}

/// `(Ũ Ũ̇ᵀ)_01` over a step of `dt`: the principal generator of
/// `Ũ_n Ũ_{n+1}ᵀ`, which is [`track::generator`] of `Ũ_nᵀ` and `Ũ_{n+1}ᵀ`
/// with the identity overlap.
pub fn step_generator(earlier: &[f64], later: &[f64], dt: f64) -> Result<f64, track::Error> {
    Ok(generator_matrix(2, earlier, later, dt)?[1])
}

/// The whole `n×n` `G = Ũ Ũ̇ᵀ` over a step of `dt`, row-major: the principal
/// generator of `Ũ_n Ũ_{n+1}ᵀ`, as [`step_generator`] takes its `G_01`.
/// Antisymmetric; `Ũ_{n+1} = exp(−G dt) Ũ_n`.
pub fn generator_matrix(
    n: usize,
    earlier: &[f64],
    later: &[f64],
    dt: f64,
) -> Result<Vec<f64>, track::Error> {
    track::generator(n, &transpose(n, earlier), &transpose(n, later), None, dt)
}

fn transpose(n: usize, u: &[f64]) -> Vec<f64> {
    let mut t = vec![0.0; u.len()];
    for r in 0..n {
        for c in 0..n {
            t[c * n + r] = u[r * n + c];
        }
    }
    t
}

/// `Ũ = S U`: row I of `U` (adiabat I's coefficients on the diabats) times
/// the TBF's sign `s_I` of the backend's state I.
pub fn carry(u: &[f64], signs: &[f64]) -> Vec<f64> {
    let n = signs.len();
    let mut out = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            out[r * n + c] = signs[r] * u[r * n + c];
        }
    }
    out
}

/// The backend's raw state overlap `O_IJ = s_I U_IJ s'_J` from a sign-fixed
/// one `fixed` between a point with signs `before` and one with `after`,
/// row-major.
pub fn raw_overlap(before: &[f64], fixed: &[Vec<f64>], after: &[f64]) -> Vec<f64> {
    let n = before.len();
    let mut raw = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            raw[i * n + j] = before[i] * fixed[i][j] * after[j];
        }
    }
    raw
}

/// `U` at a centre from the property and the backend's carried state there.
pub type UAt<C> = fn(&Property, &[f64], &C) -> Result<Vec<f64>, Error>;

/// What a hybrid basis (`basis::Coupling::Hybrid`, `note.md` §10) takes its
/// diabats from: the property, and `u` the `U` at a centre from the
/// backend's carried state there (for the surrogate, [`u_at`]).
pub struct Diabats<C> {
    pub property: Property,
    pub u: UAt<C>,
}

impl<C> Clone for Diabats<C> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<C> Copy for Diabats<C> {}

impl<C> fmt::Debug for Diabats<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Diabats")
            .field("property", &self.property)
            .finish_non_exhaustive()
    }
}

impl Diabats<Eigenvectors> {
    /// The surrogate's: `U` by [`u_at`].
    pub fn new(property: Property) -> Self {
        Diabats { property, u: u_at }
    }
}

impl<C> Diabats<C> {
    /// The fresh `U` at `tbf`'s centre, from the identity.
    pub fn at(&self, tbf: &Tbf<C>) -> Result<Vec<f64>, Error> {
        (self.u)(&self.property, &tbf.gaussian().centre, tbf.carried())
    }
}

/// One TBF's tracked diabats in the hybrid mode (`note.md` §10).
#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    /// The aligned `U` on the backend's states as it returned them at the
    /// TBF's point (row-major; column A is diabat A).
    pub u: Vec<f64>,
    /// `Ũ = S U`, on the TBF's own states.
    pub tilde: Vec<f64>,
    /// The last step's `G = Ũ Ũ̇ᵀ` ([`generator_matrix`]), row-major; `None`
    /// before the TBF's first step.
    pub generator: Option<Vec<f64>>,
}

impl Frame {
    /// The frame of a TBF that starts a convention: its fresh `U` as it
    /// comes, as a path's point 0 (`track::track`).
    pub fn first<C>(diabats: &Diabats<C>, tbf: &Tbf<C>) -> Result<Frame, Error> {
        let u = diabats.at(tbf)?;
        Ok(Frame {
            tilde: carry(&u, tbf.signs()),
            u,
            generator: None,
        })
    }

    /// The frame of `tbf`, whose point was sign-fixed against the point of
    /// `from` (signs `from_signs`): its fresh `U` aligned to `from`'s by
    /// `track::align` with the backend's raw overlap between the two. A TBF
    /// placed by hand, or a spawned child, continues its parent this way.
    ///
    /// # Panics
    ///
    /// If `tbf`'s point has no overlap (it was placed by `Tbf::new`).
    pub fn continuing<C>(
        diabats: &Diabats<C>,
        from: &Frame,
        from_signs: &[f64],
        tbf: &Tbf<C>,
    ) -> Result<Frame, Error> {
        let fixed = tbf
            .point()
            .overlap
            .as_ref()
            .expect("a continuing point has its overlap");
        let raw = raw_overlap(from_signs, fixed, tbf.signs());
        let fresh = diabats.at(tbf)?;
        let n = from_signs.len();
        let aligned = track::align(n, &from.u, &fresh, Some(&raw), track::Options::default())
            .map_err(Error::Frame)?;
        Ok(Frame {
            tilde: carry(&aligned.u, tbf.signs()),
            u: aligned.u,
            generator: None,
        })
    }

    /// The frame after `tbf`'s step of `dt` from this one (the TBF's signs
    /// `before` the step): [`Frame::continuing`] and the step's `G`.
    pub fn step<C>(
        &self,
        diabats: &Diabats<C>,
        before: &[f64],
        tbf: &Tbf<C>,
        dt: f64,
    ) -> Result<Frame, Error> {
        let mut next = Frame::continuing(diabats, self, before, tbf)?;
        let n = before.len();
        next.generator =
            Some(generator_matrix(n, &self.tilde, &next.tilde, dt).map_err(Error::Frame)?);
        Ok(next)
    }
}

/// `d_01` of the signs-off model at x on the cut. On a cut `W₁₂ = λ b` never
/// vanishes, so [`diagonalize`]'s convention is continuous along it.
fn d01_off(cut: &Cut, x: f64) -> f64 {
    let r = [x];
    let (e, v) = diagonalize(&cut.w(&r));
    let dw = cut.grad_w(&r)[0];
    let mut s = 0.0;
    for p in 0..2 {
        for q in 0..2 {
            s += v[p][0] * dw[p][q] * v[q][1];
        }
    }
    s / (e[1] - e[0])
}

/// `∫_a^b d_01 dx` of the signs-off model by composite Simpson at a sub-step
/// of at most [`SUB_STEP`].
fn chord(cut: &Cut, a: f64, b: f64) -> f64 {
    let k = 2 * (((b - a).abs() / (2.0 * SUB_STEP)).ceil() as usize).max(1);
    let h = (b - a) / k as f64;
    let mut sum = d01_off(cut, a) + d01_off(cut, b);
    for q in 1..k {
        let weight = if q % 2 == 1 { 4.0 } else { 2.0 };
        sum += weight * d01_off(cut, a + q as f64 * h);
    }
    sum * h / 3.0
}

/// `σ_0 σ_1`: the sign that maps the signs-off model's `d_01` onto the
/// convention of a TBF whose backend eigenvectors at `x` are `v`, with signs `s`.
fn convention(cut: &Cut, x: f64, v: &Mat2, s: &[f64]) -> f64 {
    let (_, off) = diagonalize(&cut.w(&[x]));
    (0..2)
        .map(|k| s[k] * (v[0][k] * off[0][k] + v[1][k] * off[1][k]).signum())
        .product()
}

/// One TBF's passage of `cut` from `initial`, `steps` steps of `dt` on the
/// upper state, with the quasi-diabats of `property`.
pub fn passage(
    cut: Cut,
    property: Property,
    initial: Initial,
    dt: f64,
    steps: usize,
) -> Result<Passage, Error> {
    let mut s = Surrogate::new(cut, Signs::Seeded(initial.seed));
    let mass = cut.mass();
    let g = Gaussian::new(vec![initial.x], vec![initial.p], 0.0, vec![ALPHA]);
    let mut tbf = Tbf::new(&mut s, g, UPPER, mass, vec![(0, 1)])?;

    let mut times = Vec::with_capacity(steps + 1);
    let mut centres = Vec::with_capacity(steps + 1);
    let mut dv = Vec::with_capacity(steps + 1);
    let mut vs = Vec::with_capacity(steps + 1);
    let mut signs = Vec::with_capacity(steps + 1);
    let mut energies = Vec::with_capacity(steps + 1);
    let mut overlaps = Vec::with_capacity(steps);
    let mut record = |tbf: &Tbf<Eigenvectors>, n: usize| {
        let gauss = tbf.gaussian();
        let point = tbf.point();
        times.push(n as f64 * dt);
        centres.push(gauss.centre[0]);
        let d = point.coupling(0, 1).expect("the TBF stores d_01")[0];
        dv.push(d * gauss.momentum[0] / mass);
        vs.push(*tbf.carried());
        signs.push(tbf.signs().to_vec());
        energies.push([point.energies[0], point.energies[1]]);
    };
    record(&tbf, 0);
    for n in 1..=steps {
        let before = tbf.signs().to_vec();
        tbf.step(&mut s, dt)?;
        let fixed = tbf
            .point()
            .overlap
            .as_ref()
            .expect("a step's point has the step overlap");
        // The TBF's overlap is `s_i O_ij s'_j`; the backend's raw one is back.
        overlaps.push(raw_overlap(&before, fixed, tbf.signs()));
        record(&tbf, n);
    }

    let fresh = vs
        .iter()
        .zip(&centres)
        .map(|(v, x)| u_at(&property, &[*x], v))
        .collect::<Result<Vec<_>, _>>()?;
    let path = Path {
        n: 2,
        times: times.clone(),
        us: fresh,
        overlaps: Some(overlaps),
    };
    let tracked = track::track(&path, track::Options::default()).map_err(Error::Track)?;

    let mut generator = Vec::with_capacity(steps);
    for n in 0..steps {
        let a = carry(&tracked.us[n], &signs[n]);
        let b = carry(&tracked.us[n + 1], &signs[n + 1]);
        generator
            .push(step_generator(&a, &b, dt).map_err(|error| Error::Generator { step: n, error })?);
    }
    let sigma = convention(&cut, centres[0], &vs[0].0, &signs[0]);
    let step_dv = centres
        .windows(2)
        .map(|w| sigma * chord(&cut, w[0], w[1]))
        .collect();
    let residual_coupling = tracked.generators.iter().map(|k| k[1]).collect();
    let mut diabats = Vec::with_capacity(steps + 1);
    let mut w = Vec::with_capacity(steps + 1);
    for ((u, v), e) in tracked.us.iter().zip(&vs).zip(&energies) {
        let v = &v.0;
        let mut d = [0.0; 4];
        let mut wd = [0.0; 4];
        for r in 0..2 {
            for c in 0..2 {
                d[r * 2 + c] = (0..2).map(|q| v[r][q] * u[q * 2 + c]).sum();
                wd[r * 2 + c] = (0..2).map(|q| u[q * 2 + r] * e[q] * u[q * 2 + c]).sum();
            }
        }
        diabats.push(d);
        w.push(wd);
    }
    Ok(Passage {
        times,
        centres,
        dv,
        generator,
        step_dv,
        residual_coupling,
        diabats,
        w,
    })
}

/// [`passage`] from each of `initials` at once on the caller's `pool`.
/// Result `i` is initial condition `i`'s, whatever the pool's thread count:
/// each passage runs alone, with its own backend, and is collected by index.
pub fn passages(
    pool: &ThreadPool,
    cut: Cut,
    property: Property,
    initials: &[Initial],
    dt: f64,
    steps: usize,
) -> Vec<Result<Passage, Error>> {
    pool.install(|| {
        initials
            .par_iter()
            .map(|&initial| passage(cut, property, initial, dt, steps))
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The resolving runs: Δt = 2 a.u. (0.02 bohr a step at v = 0.01, fifty
    /// steps across the wide spike's half width and ten across the narrow
    /// one's), 400 steps, x from −4 to about +4.
    const DT: f64 = 2.0;
    const STEPS: usize = 400;
    const START: Initial = Initial {
        x: -4.0,
        p: 20.0,
        seed: 5003,
    };
    /// The issue's four values of ε.
    const EPSILONS: [f64; 4] = [0.0, 0.01, 0.05, 0.2];

    /// The issue's 1e-6 relative bar on the two integrals.
    fn relative(p: &Passage) -> f64 {
        (p.integral_generator() - p.integral_dv()).abs() / p.integral_dv().abs()
    }

    fn report(name: &str, eps: f64, p: &Passage) {
        println!(
            "{name} ε = {eps}: ∫(UU̇ᵀ)_01 = {:.10}, ∫d·v = {:.10}, difference {:+.3e}, \
             largest pointwise residual {:.3e}, largest |K_01| {:.3e}",
            p.integral_generator(),
            p.integral_dv(),
            p.integral_generator() - p.integral_dv(),
            p.largest_residual(),
            p.residual_coupling
                .iter()
                .map(|k| k.abs())
                .fold(0.0, f64::max),
        );
    }

    /// The signed permutation nearest `d`, row-major.
    fn signed_permutation(d: &[f64; 4]) -> [f64; 4] {
        if d[0].abs() >= d[1].abs() {
            [d[0].signum(), 0.0, 0.0, d[3].signum()]
        } else {
            [0.0, d[1].signum(), d[2].signum(), 0.0]
        }
    }

    /// (a) and (b) at ε = 0 along a resolving passage of `cut`: the two
    /// integrals within 1e-6 relative, and `W = Uᵀ E U` the model's `W`
    /// in the tracked diabats `P` (a signed permutation, fixed at point 0
    /// and the same at every point) within 1e-10. `U` maximizes a property
    /// that is `μ₀ σz` in the model's diabats, so `V U` is a signed
    /// permutation to the maximizer's rounding, ~1e-15; `W` is then exact to
    /// rounding, 1e-10 holding it with room.
    fn exact_at_zero_epsilon(cut: Cut, name: &str) {
        let p = passage(cut, Property::standard(0.0), START, DT, STEPS).unwrap();
        report(name, 0.0, &p);
        assert!(relative(&p) <= 1e-6, "{name}: relative {:e}", relative(&p));
        assert!(p.integral_dv().abs() > 1.0, "the passage crosses the spike");
        let perm = signed_permutation(&p.diabats[0]);
        for (n, ((d, w), x)) in p.diabats.iter().zip(&p.w).zip(&p.centres).enumerate() {
            let model = cut.w(&[*x]);
            for r in 0..2 {
                for c in 0..2 {
                    assert!((d[r * 2 + c] - perm[r * 2 + c]).abs() <= 1e-10, "point {n}");
                    let tracked: f64 = (0..2)
                        .map(|a| {
                            (0..2)
                                .map(|b| perm[a * 2 + r] * model[a][b] * perm[b * 2 + c])
                                .sum::<f64>()
                        })
                        .sum();
                    let err = (w[r * 2 + c] - tracked).abs();
                    assert!(err <= 1e-10, "{name} point {n} W[{r}][{c}]: {err:e}");
                }
            }
        }
    }

    #[test]
    fn wide_passage_at_zero_epsilon() {
        exact_at_zero_epsilon(Cut::WIDE, "wide Δt = 2");
    }

    #[test]
    fn narrow_passage_at_zero_epsilon() {
        exact_at_zero_epsilon(Cut::NARROW, "narrow Δt = 2");
    }

    /// (a) on the narrow cut at Δt = 100, five times the spike's full width
    /// of 20 a.u.: from x = −4.5 one step straddles the spike and turns the
    /// adiabats by more than 1 rad (checked), and the two integrals still
    /// agree within 1e-6 relative, the step's generator being the exact turn
    /// of exact diabats on the adiabats.
    #[test]
    fn narrow_passage_at_five_spike_widths() {
        let start = Initial { x: -4.5, ..START };
        let p = passage(Cut::NARROW, Property::standard(0.0), start, 100.0, 9).unwrap();
        report("narrow Δt = 100", 0.0, &p);
        let largest = p.step_dv.iter().map(|x| x.abs()).fold(0.0, f64::max);
        assert!(largest > 1.0, "largest step turn {largest}");
        assert!(relative(&p) <= 1e-6, "relative {:e}", relative(&p));
    }

    /// For ε > 0 the maximizing diabats are the model's turned by
    /// `β = ½ atan2(ε g_x, μ₀)`, so `Ũ_n Ũ_{n+1}ᵀ` turns by the adiabats'
    /// turn and `±Δβ`, and the integrals differ by `±(β_end − β_start)`. As
    /// `|atan a − atan b| ≤ |a − b|`, the first-order estimate
    /// `½ ε |g_x(x_end) − g_x(x_start)| / μ₀` bounds it, plus the
    /// reference's 1e-6 relative; reported for the four ε on both cuts.
    #[test]
    fn difference_is_under_the_first_order_estimate() {
        let runs = [
            (Cut::WIDE, "wide Δt = 2", START, DT, STEPS),
            (Cut::NARROW, "narrow Δt = 2", START, DT, STEPS),
            (
                Cut::NARROW,
                "narrow Δt = 100",
                Initial { x: -4.5, ..START },
                100.0,
                9,
            ),
        ];
        for (cut, name, start, dt, steps) in runs {
            for eps in EPSILONS {
                let property = Property::standard(eps);
                let p = passage(cut, property, start, dt, steps).unwrap();
                report(name, eps, &p);
                let (a, b) = (p.centres[0], *p.centres.last().unwrap());
                let estimate = 0.5 * eps * (property.gx(&[b]) - property.gx(&[a])).abs()
                    / property.mu0
                    + 1e-6 * p.integral_dv().abs();
                let diff = (p.integral_generator() - p.integral_dv()).abs();
                println!("  estimate {estimate:.3e}");
                assert!(
                    diff <= estimate,
                    "{name} ε = {eps}: {diff:e} > {estimate:e}"
                );
            }
        }
    }

    /// The seeded set on a 1-thread and a 4-thread pool: identical.
    #[test]
    fn seeded_set_is_independent_of_thread_count() {
        let pool = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
        };
        let initials = initial_conditions(5003, 8, -4.0);
        for cut in [Cut::WIDE, Cut::NARROW] {
            let property = Property::standard(0.05);
            let one = passages(&pool(1), cut, property, &initials, DT, STEPS);
            let four = passages(&pool(4), cut, property, &initials, DT, STEPS);
            assert_eq!(one, four);
            for (initial, r) in initials.iter().zip(&one) {
                let p = r.as_ref().unwrap();
                assert_eq!(p, &passage(cut, property, *initial, DT, STEPS).unwrap());
            }
        }
    }
}
