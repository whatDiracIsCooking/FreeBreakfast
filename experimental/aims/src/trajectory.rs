//! One trajectory basis function (TBF) on one adiabatic surface (`note.md` §4).
//!
//! A [`Tbf`] holds its frozen [`Gaussian`], the state it lives on, the
//! backend's [`Electronic::Carried`] of its current point with the signs that
//! map that point's states onto the TBF's own convention, and the sign-fixed
//! [`Point`] there. [`Tbf::step`] is one velocity-Verlet step on `E_I`, one
//! evaluation at the new centre against the carried point, and sign fixing:
//! the sign of each state at the new point is the sign of the overlap's
//! diagonal, so everything the TBF stores is continuous along the path.

use std::fmt;

use crate::electronic::{self, Electronic, Point, Want};
use crate::gaussian::{Gaussian, Motion};

/// Below this `|O_JJ|` a step is a root flip: a rotation past `acos 0.1 ≈ 84°`,
/// where the sign of state J is no longer decided (`note.md` §4).
pub const ROOT_FLIP: f64 = 0.1;

/// Why a TBF could not be placed or stepped.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// The backend refused the evaluation.
    Electronic(electronic::Error),
    /// The overlap's diagonal element of `state` was below [`ROOT_FLIP`] in magnitude.
    RootFlip { state: usize, overlap: f64 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Electronic(e) => write!(f, "evaluation refused: {e}"),
            Error::RootFlip { state, overlap } => write!(
                f,
                "root flip: state {state} overlaps its carried self by {overlap:e}"
            ),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Electronic(e) => Some(e),
            Error::RootFlip { .. } => None,
        }
    }
}

impl From<electronic::Error> for Error {
    fn from(e: electronic::Error) -> Self {
        Error::Electronic(e)
    }
}

/// One trajectory basis function, generic over the backend's carried state `C`.
#[derive(Clone, Debug)]
pub struct Tbf<C> {
    pub(crate) gaussian: Gaussian,
    pub(crate) state: usize,
    pub(crate) masses: Vec<f64>,
    pub(crate) couplings: Vec<(usize, usize)>,
    pub(crate) carried: C,
    pub(crate) signs: Vec<f64>,
    pub(crate) point: Point,
}

impl<C> Tbf<C> {
    /// A TBF at `gaussian`'s centre on `state`, its convention the backend's
    /// signs at this first point; it stores `d_IJ` for each pair of `couplings`
    /// at every point. `masses[k]` is the mass of coordinate k.
    ///
    /// # Panics
    ///
    /// If `masses` does not have one entry per coordinate, or a mass is not
    /// positive and finite.
    pub fn new<E: Electronic<Carried = C>>(
        electronic: &mut E,
        gaussian: Gaussian,
        state: usize,
        masses: &[f64],
        couplings: Vec<(usize, usize)>,
    ) -> Result<Self, Error> {
        check_masses(masses, &gaussian);
        let want = want(state, &couplings, false);
        let (point, carried) = electronic.evaluate(&gaussian.centre, &want, None)?;
        let signs = vec![1.0; point.energies.len()];
        Ok(Self {
            gaussian,
            state,
            masses: masses.to_vec(),
            couplings,
            carried,
            signs,
            point,
        })
    }

    /// A TBF at `gaussian`'s centre on `state` whose convention continues that
    /// of another point: `carried` and `signs` as [`Tbf::carried`] and
    /// [`Tbf::signs`] gave them (a spawned child takes its parent's). The new
    /// point is sign-fixed against them as a step's is.
    ///
    /// # Panics
    ///
    /// As [`Tbf::new`].
    pub fn continuing<E: Electronic<Carried = C>>(
        electronic: &mut E,
        gaussian: Gaussian,
        state: usize,
        masses: &[f64],
        couplings: Vec<(usize, usize)>,
        carried: &C,
        signs: &[f64],
    ) -> Result<Self, Error> {
        check_masses(masses, &gaussian);
        let want = want(state, &couplings, true);
        let (raw, carried) = electronic.evaluate(&gaussian.centre, &want, Some(carried))?;
        let (point, signs) = fix_signs(raw, signs)?;
        Ok(Self {
            gaussian,
            state,
            masses: masses.to_vec(),
            couplings,
            carried,
            signs,
            point,
        })
    }

    /// One velocity-Verlet step of `dt` on `E_I`, the phase advanced by the
    /// trapezoid rule on `L = Σ_k P_k²/2m_k − E_I` (`note.md` §4). On an error the
    /// TBF is left as it was.
    ///
    /// # Panics
    ///
    /// If the backend does not return the gradient of the TBF's state, or the
    /// overlap, that it was asked for.
    pub fn step<E: Electronic<Carried = C>>(
        &mut self,
        electronic: &mut E,
        dt: f64,
    ) -> Result<(), Error> {
        let half: Vec<f64> = self
            .gaussian
            .momentum
            .iter()
            .zip(self.gradient())
            .map(|(p, g)| p - 0.5 * dt * g)
            .collect();
        let centre: Vec<f64> = self
            .gaussian
            .centre
            .iter()
            .zip(&half)
            .zip(&self.masses)
            .map(|((r, p), m)| r + dt * p / m)
            .collect();
        let want = want(self.state, &self.couplings, true);
        let (raw, carried) = electronic.evaluate(&centre, &want, Some(&self.carried))?;
        let (point, signs) = fix_signs(raw, &self.signs)?;
        let gradient = point
            .gradient(self.state)
            .expect("the backend returned the wanted gradient");
        let momentum: Vec<f64> = half
            .iter()
            .zip(gradient)
            .map(|(p, g)| p - 0.5 * dt * g)
            .collect();
        let before = self.lagrangian();
        self.gaussian.centre = centre;
        self.gaussian.momentum = momentum;
        self.carried = carried;
        self.signs = signs;
        self.point = point;
        self.gaussian.phase += 0.5 * dt * (before + self.lagrangian());
        Ok(())
    }

    /// The same TBF with its momentum replaced: its point, which does not
    /// depend on the momentum, is kept (a spawned child's momentum is
    /// adjusted after its start's evaluation, `note.md` §9).
    pub fn with_momentum(mut self, momentum: Vec<f64>) -> Self {
        self.gaussian.momentum = momentum;
        self
    }

    /// The frozen Gaussian: centre, momentum, phase and widths.
    pub fn gaussian(&self) -> &Gaussian {
        &self.gaussian
    }

    /// The adiabatic state the TBF lives on.
    pub fn state(&self) -> usize {
        self.state
    }

    /// The mass of each coordinate.
    pub fn masses(&self) -> &[f64] {
        &self.masses
    }

    /// The backend's carried state of the current point, as it returned it.
    pub fn carried(&self) -> &C {
        &self.carried
    }

    /// `signs[J]` maps the backend's state J at the current point onto the
    /// TBF's convention: the TBF's state is `signs[J] φ_J`.
    pub fn signs(&self) -> &[f64] {
        &self.signs
    }

    /// The current point in the TBF's convention: the energies, the gradient
    /// of its state, `d_IJ` for each stored pair, and as `overlap` the step's
    /// `U_IJ = ⟨φ_I(R_n)|φ_J(R_{n+1})⟩` (positive diagonal; `None` at a
    /// [`Tbf::new`] point, which has no previous one).
    pub fn point(&self) -> &Point {
        &self.point
    }

    /// `E_I` at the centre.
    pub fn potential(&self) -> f64 {
        self.point.energies[self.state]
    }

    /// The classical energy `Σ_k P_k²/2m_k + E_I`.
    pub fn energy(&self) -> f64 {
        self.kinetic() + self.potential()
    }

    /// The rates of the centre, momentum and phase, for [`crate::gaussian::Pair::time_derivative`].
    pub fn motion(&self) -> Motion {
        Motion {
            velocity: self
                .gaussian
                .momentum
                .iter()
                .zip(&self.masses)
                .map(|(p, m)| p / m)
                .collect(),
            force: self.gradient().iter().map(|g| -g).collect(),
            phase_rate: self.lagrangian(),
        }
    }

    fn gradient(&self) -> &[f64] {
        self.point
            .gradient(self.state)
            .expect("the backend returned the wanted gradient")
    }

    fn kinetic(&self) -> f64 {
        let p = &self.gaussian.momentum;
        p.iter()
            .zip(&self.masses)
            .map(|(x, m)| x * x / (2.0 * m))
            .sum()
    }

    fn lagrangian(&self) -> f64 {
        self.kinetic() - self.potential()
    }
}

fn check_masses(masses: &[f64], gaussian: &Gaussian) {
    assert_eq!(masses.len(), gaussian.dim(), "one mass per coordinate");
    assert!(
        masses.iter().all(|m| m.is_finite() && *m > 0.0),
        "masses must be positive: {masses:?}"
    );
}

fn want(state: usize, couplings: &[(usize, usize)], overlap: bool) -> Want {
    Want {
        gradients: vec![state],
        couplings: couplings.to_vec(),
        overlap,
    }
}

/// The raw point re-signed into the convention `signs` carries, and the new signs.
fn fix_signs(mut point: Point, signs: &[f64]) -> Result<(Point, Vec<f64>), Error> {
    let raw = point
        .overlap
        .take()
        .expect("the backend returned the wanted overlap");
    let mut next = Vec::with_capacity(signs.len());
    for (j, (row, s)) in raw.iter().zip(signs).enumerate() {
        let o = row[j];
        if o.abs() < ROOT_FLIP {
            return Err(Error::RootFlip {
                state: j,
                overlap: o,
            });
        }
        next.push(s * o.signum());
    }
    let fixed = raw
        .iter()
        .zip(signs)
        .map(|(row, si)| row.iter().zip(&next).map(|(o, sj)| si * o * sj).collect())
        .collect();
    for (i, j, d) in &mut point.couplings {
        let s = next[*i] * next[*j];
        d.iter_mut().for_each(|x| *x *= s);
    }
    point.overlap = Some(fixed);
    Ok((point, next))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::electronic::{Eigenvectors, Signs, Surrogate};
    use crate::model::{Cone, Cut, Diabatic};

    /// The tests' TBFs are on the upper state, as #4961's wavepacket starts.
    const UPPER: usize = 1;
    /// The width is the milestone's α = 0.5; it does not enter the motion.
    const ALPHA: f64 = 0.5;
    /// The time step: 0.02 bohr a step at v = 0.01, fifty steps across the wide
    /// spike's half width and 25 across the closest approach's radius.
    const DT: f64 = 2.0;
    /// 400 steps of 2 a.u. at v ≈ 0.01: x from −4 to +4.
    const STEPS: usize = 400;

    /// A TBF at the model's one mass on every coordinate.
    fn tbf<M: Diabatic>(
        s: &mut Surrogate<M>,
        centre: Vec<f64>,
        momentum: Vec<f64>,
    ) -> Tbf<Eigenvectors> {
        let masses = vec![s.model().mass(); centre.len()];
        tbf_at(s, centre, momentum, &masses)
    }

    fn tbf_at<M: Diabatic>(
        s: &mut Surrogate<M>,
        centre: Vec<f64>,
        momentum: Vec<f64>,
        masses: &[f64],
    ) -> Tbf<Eigenvectors> {
        let width = vec![ALPHA; centre.len()];
        let g = Gaussian::new(centre, momentum, 0.0, width);
        Tbf::new(s, g, UPPER, masses, vec![(0, 1)]).unwrap()
    }

    /// The wide cut from x = −4 with P = 20, through the spike at x = 0.
    fn wide(signs: Signs) -> (Surrogate<Cut>, Tbf<Eigenvectors>) {
        let mut s = Surrogate::new(Cut::WIDE, signs);
        let t = tbf(&mut s, vec![-4.0], vec![20.0]);
        (s, t)
    }

    /// The cone, on a path whose closest approach to the intersection is 0.5
    /// bohr: (0, 0.5) with P = (20, 0) is a turning point of ρ (P ⟂ R), and a
    /// minimum (ρ̈ = v²/ρ + |∇E|/m > 0 on the upper surface), so the path is
    /// that point run back STEPS/2 steps, its momentum then negated.
    fn cone(signs: Signs) -> (Surrogate<Cone>, Tbf<Eigenvectors>) {
        let m = Cone::STANDARD.mass;
        cone_at(signs, &[m, m])
    }

    /// [`cone`]'s path at the masses `masses`, through the same turning point
    /// (`P ⟂ R` there whatever the masses, since `Ṙ ∥ P` when `P = (P_x, 0)`).
    fn cone_at(signs: Signs, masses: &[f64]) -> (Surrogate<Cone>, Tbf<Eigenvectors>) {
        let mut back = Surrogate::new(Cone::STANDARD, Signs::Off);
        let mut t = tbf_at(&mut back, vec![0.0, 0.5], vec![-20.0, 0.0], masses);
        for _ in 0..STEPS / 2 {
            t.step(&mut back, DT).unwrap();
        }
        let g = t.gaussian();
        let momentum = g.momentum.iter().map(|p| -p).collect();
        let mut s = Surrogate::new(Cone::STANDARD, signs);
        let t = tbf_at(&mut s, g.centre.clone(), momentum, masses);
        (s, t)
    }

    /// The TBF at each of the path's STEPS + 1 points.
    fn path<M: Diabatic>(
        s: &mut Surrogate<M>,
        mut t: Tbf<Eigenvectors>,
        dt: f64,
    ) -> Vec<Tbf<Eigenvectors>> {
        let mut out = vec![t.clone()];
        for _ in 0..STEPS {
            t.step(s, dt).unwrap();
            out.push(t.clone());
        }
        out
    }

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    /// Velocity Verlet's energy excursion at step `dt` against its
    /// leading-order estimate (`note.md` §4; Hairer, Lubich & Wanner 2006, IX.8): with the mass
    /// matrix `M = diag(m_k)` and `v = M⁻¹P`, the shadow Hamiltonian differs
    /// from `H` by `Δt² H₂`, with `|H₂| ≤ |vᵀ∇∇E v|/12 + ∇Eᵀ M⁻¹ ∇E/24`
    /// (at one mass, `|Pᵀ∇∇E P|/(12m²) + |∇E|²/(24m)`), so
    /// `|E_n − E_0| ≤ 2 Δt² max|H₂|` up to `O(Δt⁴)`, here a relative
    /// `(Δt v/ρ)² ≈ 2e-3` at ρ ≥ 0.5 (at `m_y = 500` the y speed is up to 4
    /// times the one-mass path's, and ρ stays above 0.5 less). `vᵀ∇∇E v` is a
    /// central difference of the gradient along `v̂`, h = 1e-5 (truncation
    /// `(h/ρ)²` relative, 4e-10) of `probe`, the TBF's own surfaces.
    pub(crate) fn check_energy<E: Electronic>(mut probe: E, dt: f64, points: &[Tbf<E::Carried>]) {
        let h = 1e-5;
        let state = points[0].state();
        let want = Want {
            gradients: vec![state],
            ..Want::default()
        };
        let mut h2 = 0.0_f64;
        for t in points {
            let (r, m) = (&t.gaussian().centre, t.masses());
            let v = t.motion().velocity;
            let norm = dot(&v, &v).sqrt();
            let mut grad = |sign: f64| {
                let q: Vec<f64> = r
                    .iter()
                    .zip(&v)
                    .map(|(r, v)| r + sign * h * v / norm)
                    .collect();
                let (point, _) = probe.evaluate(&q, &want, None).unwrap();
                point.gradient(state).unwrap().to_vec()
            };
            let (gp, gm) = (grad(1.0), grad(-1.0));
            let curvature: f64 = (0..v.len())
                .map(|k| (gp[k] - gm[k]) / (2.0 * h) * v[k] / norm)
                .sum::<f64>()
                * norm
                * norm;
            let g = t.point().gradient(state).unwrap();
            let g2: f64 = g.iter().zip(m).map(|(g, m)| g * g / m).sum();
            h2 = h2.max(curvature.abs() / 12.0 + g2 / 24.0);
        }
        let bar = 2.0 * dt * dt * h2;
        let e0 = points[0].energy();
        let excursion = points
            .iter()
            .map(|t| (t.energy() - e0).abs())
            .fold(0.0, f64::max);
        println!("excursion {excursion:e}, bar {bar:e}");
        assert!(excursion <= bar, "excursion {excursion:e} over bar {bar:e}");
        // The estimate is the excursion's own order, not a loose bound.
        assert!(
            excursion >= 1e-3 * bar,
            "excursion {excursion:e}, bar {bar:e}"
        );
    }

    #[test]
    fn energy_is_conserved_on_the_wide_cut() {
        let (mut s, t) = wide(Signs::Seeded(21));
        let points = path(&mut s, t, DT);
        assert!(points.last().unwrap().gaussian().centre[0] > 3.5);
        check_energy(Surrogate::new(Cut::WIDE, Signs::Off), DT, &points);
    }

    #[test]
    fn energy_is_conserved_past_the_cone() {
        let (mut s, t) = cone(Signs::Seeded(22));
        let points = path(&mut s, t, DT);
        // The closest approach is the turning point the path was built through,
        // reached at step STEPS/2 within the time reversal's 1e-9.
        let rho: Vec<f64> = points
            .iter()
            .map(|t| t.gaussian().centre[0].hypot(t.gaussian().centre[1]))
            .collect();
        let min = rho.iter().cloned().fold(f64::INFINITY, f64::min);
        assert!((min - 0.5).abs() <= 1e-9, "closest approach {min}");
        assert!((rho[STEPS / 2] - 0.5).abs() <= 1e-9);
        check_energy(Surrogate::new(Cone::STANDARD, Signs::Off), DT, &points);
    }

    /// The cone's path at a different mass on each coordinate, (2000, 500):
    /// the energy is conserved within the same Verlet estimate, which now
    /// weights each coordinate by its own mass. The path passes the
    /// intersection: it starts and ends at x < −1 and x > 1.
    #[test]
    fn energy_is_conserved_past_the_cone_at_unequal_masses() {
        let (mut s, t) = cone_at(Signs::Seeded(29), &[2000.0, 500.0]);
        let points = path(&mut s, t, DT);
        let x = |t: &Tbf<Eigenvectors>| t.gaussian().centre[0];
        assert!(x(&points[0]) < -1.0 && x(points.last().unwrap()) > 1.0);
        check_energy(Surrogate::new(Cone::STANDARD, Signs::Off), DT, &points);
    }

    /// (a) Sign tracking: with the surrogate's random signs the stored `d_01`
    /// equals, at every step, the one of a surrogate with signs off, times one
    /// sign fixed at the first point. Exactly: the gradient `cᵀ∇W c` does not
    /// change under `c → −c` in floating point, so both paths are the same bit
    /// for bit, and a re-signed `d` is a negation, which is exact. The signs-off
    /// convention is continuous on both paths (it breaks only at y = 0, x < 0,
    /// and both stay at y ≥ 0.5).
    fn check_tracking(seeded: Vec<Tbf<Eigenvectors>>, off: Vec<Tbf<Eigenvectors>>) {
        let d = |t: &Tbf<Eigenvectors>| t.point().coupling(0, 1).unwrap().to_vec();
        let global = d(&seeded[0])[0].signum() * d(&off[0])[0].signum();
        let mut redrawn = 0;
        for (n, (a, b)) in seeded.iter().zip(&off).enumerate() {
            assert_eq!(a.gaussian(), b.gaussian(), "step {n}");
            let want: Vec<f64> = d(b).iter().map(|x| global * x).collect();
            assert_eq!(d(a), want, "step {n}");
            if n > 0 && a.signs() != seeded[n - 1].signs() {
                redrawn += 1;
            }
        }
        // The test is not empty: the backend's signs changed at most steps.
        assert!(redrawn > STEPS / 2, "{redrawn} redrawn");
    }

    #[test]
    fn tracked_coupling_matches_signs_off_on_the_wide_cut() {
        let (mut s, t) = wide(Signs::Seeded(23));
        let seeded = path(&mut s, t, DT);
        let (mut s, t) = wide(Signs::Off);
        check_tracking(seeded, path(&mut s, t, DT));
    }

    #[test]
    fn tracked_coupling_matches_signs_off_past_the_cone() {
        let (mut s, t) = cone(Signs::Seeded(24));
        let seeded = path(&mut s, t, DT);
        let (mut s, t) = cone(Signs::Off);
        check_tracking(seeded, path(&mut s, t, DT));
    }

    /// Velocity Verlet is time-reversible: forward STEPS, the momentum negated,
    /// STEPS more return the start within the issue's 1e-9 (the rounding of
    /// 800 steps of O(1) numbers is about 1e-13).
    fn check_reversal<M: Diabatic>(mut s: Surrogate<M>, start: Tbf<Eigenvectors>) {
        let mut t = path(&mut s, start.clone(), DT).pop().unwrap();
        let g = t.gaussian().clone();
        let momentum = g.momentum.iter().map(|p| -p).collect();
        t = Tbf::continuing(
            &mut s,
            Gaussian::new(g.centre, momentum, g.phase, g.width),
            UPPER,
            t.masses(),
            vec![(0, 1)],
            t.carried(),
            t.signs(),
        )
        .unwrap();
        let back = path(&mut s, t, DT).pop().unwrap();
        let (a, b) = (start.gaussian(), back.gaussian());
        for k in 0..a.dim() {
            assert!((a.centre[k] - b.centre[k]).abs() <= 1e-9, "{a:?} {b:?}");
            assert!((a.momentum[k] + b.momentum[k]).abs() <= 1e-9, "{a:?} {b:?}");
        }
    }

    #[test]
    fn time_reversal_on_the_wide_cut() {
        let (s, t) = wide(Signs::Seeded(25));
        check_reversal(s, t);
    }

    #[test]
    fn time_reversal_past_the_cone() {
        let (s, t) = cone(Signs::Seeded(26));
        check_reversal(s, t);
    }

    /// The narrow cut's mixing angle is `θ = ½ atan2(λb, κx)`, so one step from
    /// x₀ to x₁ rotates the states by `θ(x₀) − θ(x₁)`; `U_00 = cos` of it.
    fn narrow_step(x0: f64, dt: f64) -> (Result<(), Error>, Tbf<Eigenvectors>) {
        let mut s = Surrogate::new(Cut::NARROW, Signs::Seeded(27));
        // v = 0.02: P = 40.
        let mut t = tbf(&mut s, vec![x0], vec![40.0]);
        let result = t.step(&mut s, dt);
        (result, t)
    }

    /// A step across the narrow spike from x = −0.5 to about +0.5 rotates the
    /// states by about `π/2 − atan(0.2) ≈ 1.37` rad, past π/4: the overlap's
    /// largest element is off the diagonal, yet `|U_00| ≈ 0.2 > 0.1`, so it is
    /// a large step, accepted (#4960's coarse step on the narrow cut).
    #[test]
    fn a_large_rotation_is_accepted() {
        let (result, t) = narrow_step(-0.5, 50.0);
        result.unwrap();
        let u = t.point().overlap.as_ref().unwrap();
        assert!(u[0][0] > ROOT_FLIP && u[1][1] > ROOT_FLIP, "{u:?}");
        assert!(u[0][1].abs() > u[0][0], "{u:?}");
        // Two real states: U is the rotation [[cos, −sin], [sin, cos]] to rounding.
        assert!((u[0][0] - u[1][1]).abs() <= 1e-14 && (u[0][1] + u[1][0]).abs() <= 1e-14);
        assert!((u[0][0].acos() - 1.37).abs() < 0.02, "{}", u[0][0].acos());
    }

    /// A step from x = −2 to about +2 rotates the states by
    /// `π/2 − atan(0.05) ≈ 1.52` rad, `|O_00| ≈ 0.05 < 0.1`: a root flip,
    /// refused, the TBF unchanged.
    #[test]
    fn a_root_flip_is_refused() {
        let (result, t) = narrow_step(-2.0, 200.0);
        let Err(Error::RootFlip { state, overlap }) = result else {
            panic!("{result:?}");
        };
        assert_eq!(state, 0);
        assert!(
            overlap.abs() < ROOT_FLIP && overlap.abs() > 0.03,
            "{overlap}"
        );
        assert_eq!(t.gaussian().centre, vec![-2.0]);
        assert!(t.point().overlap.is_none());
    }

    /// The phase advances by the trapezoid rule on the Lagrangian
    /// `L = P²/2m − E_I` at the step's two ends (`note.md` §4); 1e-15 is the
    /// rounding of one sum of numbers below 0.2.
    #[test]
    fn phase_advances_by_the_lagrangian() {
        let (mut s, mut t) = wide(Signs::Off);
        let before = t.motion().phase_rate;
        t.step(&mut s, DT).unwrap();
        let after = t.motion().phase_rate;
        let expected = 0.5 * DT * (before + after);
        assert!((t.gaussian().phase - expected).abs() <= 1e-15 * expected.abs().max(1.0));
        // L = P²/2m − E_1 = 0.1 − 0.04 at the start.
        assert!((before - (0.1 - (0.04f64.powi(2) + 0.005f64.powi(2)).sqrt())).abs() < 1e-15);
    }

    /// A child placed with its parent's carried state and signs shares the
    /// parent's convention: at the parent's own centre its `d_01` is the
    /// parent's, though the backend redraws its signs (#4961's spawn).
    #[test]
    fn a_continuing_tbf_keeps_the_convention() {
        let (mut s, t) = wide(Signs::Seeded(28));
        let mut parent = t;
        for _ in 0..STEPS / 2 {
            parent.step(&mut s, DT).unwrap();
        }
        let mut children = 0;
        for _ in 0..8 {
            let child = Tbf::continuing(
                &mut s,
                parent.gaussian().clone(),
                0,
                parent.masses(),
                vec![(0, 1)],
                parent.carried(),
                parent.signs(),
            )
            .unwrap();
            assert_eq!(child.point().coupling(0, 1), parent.point().coupling(0, 1));
            let u = child.point().overlap.as_ref().unwrap();
            // The same states at the same point: the identity, to the rounding of `cos² + sin²`.
            for (i, row) in u.iter().enumerate() {
                for (j, x) in row.iter().enumerate() {
                    let id = if i == j { 1.0 } else { 0.0 };
                    assert!((x - id).abs() <= 1e-15, "{u:?}");
                }
            }
            if child.carried() != parent.carried() {
                children += 1;
            }
        }
        assert!(children > 0, "the backend never redrew a sign");
    }
}
