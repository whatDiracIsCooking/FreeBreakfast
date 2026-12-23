//! Spawning (`note.md` §9): when a TBF's coupling to another state passes a
//! maximum, a child on that state at the parent's point.
//!
//! [`strength`] is the coupling a TBF watches, [`is_maximum`] the criterion
//! on three consecutive values, and [`child`] the child itself: the parent's
//! centre, phase, `Carried` and signs, zero amplitude (the basis gives it
//! that), and a momentum changed along a [`Direction`] so that the classical
//! energy is the parent's ([`adjust`]). The run loop that applies them is
//! [`crate::run`].
//!
//! In mode [`Coupling::Hybrid`] (`note.md` §10, §11) the coupling watched is
//! the parent's quasi-diabatic `|G_IJ|`, `G = Ũ Ũ̇ᵀ` of its last step, and a
//! child, placed in its parent's convention, takes the parent's `U` at the
//! spawn point ([`back_propagate`] carries it along the child's way back).

use crate::basis::{Coupling, npi};
use crate::diabatic::{self, Diabats, Frame};
use crate::electronic::{Electronic, Want};
use crate::gaussian::{Gaussian, Pair};
use crate::trajectory::{self, Tbf};

/// No TBF already on the child's state may overlap the would-be child above
/// this, `|S^χ|` (`note.md` §9; Ben-Nun & Martínez 2002).
pub const OVERLAP_CAP: f64 = 0.6;

/// The direction along which a child's momentum is changed (`note.md` §9).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    /// `d̂_IJ(R)`, from one extra evaluation at the spawn, the one that asks
    /// for a coupling vector.
    Coupling,
    /// `(∇E_J − ∇E_I) / |·|`: `∇E_I` is the parent's at its point and `∇E_J`
    /// the child's start's, so no extra evaluation.
    GradientDifference,
    /// `P̂`: a rescaling of the momentum, no extra evaluation.
    Momentum,
}

/// When and how a TBF spawns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spawning {
    /// `Λ_spawn`: a maximum of the coupling below this makes no child (a.u.⁻¹).
    pub threshold: f64,
    /// The direction of the child's momentum change.
    pub direction: Direction,
    /// Whether the first child of a coupling region is propagated back on its
    /// own surface to where the parent's `Λ` first exceeded the threshold, and
    /// the basis rebuilt from there (`note.md` §9). Off: it joins at the maximum.
    pub back_propagation: bool,
    /// Whether, after that first child, the parent spawns again onto the same
    /// state at every point where its `Λ` is still above the threshold and no
    /// TBF on the state overlaps the would-be child above [`OVERLAP_CAP`].
    pub repeated: bool,
}

impl Spawning {
    /// The package's defaults (`note.md` §9): `Λ_spawn = 1e-3` a.u.⁻¹,
    /// back-propagation and repeated spawning on, along `direction`.
    pub fn new(direction: Direction) -> Self {
        Spawning {
            threshold: 1e-3,
            direction,
            back_propagation: true,
            repeated: true,
        }
    }
}

/// What one spawn made.
#[derive(Clone, Debug, PartialEq)]
pub struct Spawn {
    /// The time of the parent's point the child was made at: the maximum, or
    /// for a repeated spawn the current point.
    pub time: f64,
    /// The time the child joined the basis: [`Spawn::time`] less its back-propagation.
    pub joined: f64,
    /// The parent's index in the basis.
    pub parent: usize,
    /// The child's index in the basis.
    pub child: usize,
    /// The child's state.
    pub state: usize,
    /// The child's classical energy less the parent's at the spawn.
    pub energy_error: f64,
    /// The child's back-propagation (zero steps if none).
    pub back: Back,
}

/// A back-propagation's length and its classical energy against velocity
/// Verlet's estimate (`note.md` §4).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Back {
    /// The number of steps of `−dt`.
    pub steps: usize,
    /// The largest `|E_k − E_spawn|` along the way.
    pub energy_excursion: f64,
    /// `2 Δt² max (|Pᵀ∇∇E P|/(12m²) + |∇E|²/(24m))` along the way, `Pᵀ∇∇E P`
    /// by a central difference of the gradient along `P̂` (h = 1e-5 bohr): the
    /// leading-order bound on the excursion (#4959).
    pub verlet_bar: f64,
}

/// Why no child was made, though the criterion held.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Refusal {
    /// No real momentum change along the direction conserves the energy
    /// (or the direction has zero length).
    Frustrated,
    /// A TBF already on the state overlaps the would-be child by this, above [`OVERLAP_CAP`].
    Overlapped(f64),
}

/// `Λ_IJ` of `tbf` (on I) towards `state` J at its current point
/// (`note.md` §9): `|τ̄_IJ|` over the step that ended there in mode
/// [`Coupling::Overlap`], `|d_IJ · P/m|` in mode [`Coupling::Vector`], and
/// in mode [`Coupling::Hybrid`] `|G_IJ|`, `G = Ũ Ũ̇ᵀ` of the step that ended
/// there, from `frame`, the TBF's tracked diabats (`Basis::frames`;
/// `note.md` §11). `None` where the point does not carry it: in modes
/// `Overlap` and `Hybrid` a point with no step behind it (or, `Hybrid`, no
/// frame), in mode `Vector` a TBF that does not store `d_IJ`.
pub fn strength<C>(
    tbf: &Tbf<C>,
    frame: Option<&Frame>,
    state: usize,
    mode: Coupling,
    dt: f64,
) -> Option<f64> {
    let i = tbf.state();
    match mode {
        Coupling::Overlap => {
            let u = tbf.point().overlap.as_ref()?;
            Some(npi(u, i, state, dt).abs())
        }
        Coupling::Hybrid => {
            let g = frame?.generator.as_ref()?;
            let n = tbf.signs().len();
            Some(g[i * n + state].abs())
        }
        Coupling::Vector => {
            let d = tbf.point().coupling(i, state)?;
            let m = tbf.mass();
            let dv: f64 = d
                .iter()
                .zip(&tbf.gaussian().momentum)
                .map(|(x, p)| x * p / m)
                .sum();
            Some(dv.abs())
        }
    }
}

/// `Λ_{n−1} < Λ_n ≥ Λ_{n+1}` and `Λ_n > threshold`, for `[Λ_{n−1}, Λ_n, Λ_{n+1}]`.
pub fn is_maximum(history: [f64; 3], threshold: f64) -> bool {
    let [before, at, after] = history;
    before < at && at >= after && at > threshold
}

/// `P' = P + β u` with `P'·P'/2m = P·P/2m + excess`, `u` a unit vector, by the
/// root of smaller `|β|`: `β = −P·u + sign(P·u) √((P·u)² + 2m excess)`,
/// `sign(0) = +1` (`note.md` §9). `None` when the discriminant is negative,
/// a frustrated spawn.
pub fn adjust(momentum: &[f64], u: &[f64], mass: f64, excess: f64) -> Option<Vec<f64>> {
    let pu: f64 = momentum.iter().zip(u).map(|(p, x)| p * x).sum();
    let discriminant = pu * pu + 2.0 * mass * excess;
    if discriminant < 0.0 {
        return None;
    }
    let sign = if pu < 0.0 { -1.0 } else { 1.0 };
    let beta = -pu + sign * discriminant.sqrt();
    Some(momentum.iter().zip(u).map(|(p, x)| p + beta * x).collect())
}

/// The unit vector along `v`, `None` at zero length.
fn unit(v: &[f64]) -> Option<Vec<f64>> {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    (norm > 0.0).then(|| v.iter().map(|x| x / norm).collect())
}

/// The child of `parent` on `state` (`note.md` §9), storing `d` for each pair
/// of `couplings`: at the parent's centre, with its phase, widths, `Carried`
/// and signs, the momentum [`adjust`]ed along `direction`. Not made, with the
/// reason, when frustrated or when one of `others` (the TBFs already on
/// `state`) overlaps it above [`OVERLAP_CAP`].
///
/// The child's start is one evaluation at the centre, sign-fixed against the
/// parent's point (`Tbf::continuing`). With [`Direction::GradientDifference`]
/// and [`Direction::Momentum`] it is made first: it gives `E_J` and `∇E_J`,
/// and the parent's point `E_I` and `∇E_I`, so nothing more is asked of the
/// backend. [`Direction::Coupling`] first makes one extra evaluation for
/// `d_IJ` (and the energies), and the start only once the child is made.
///
/// # Panics
///
/// If the backend does not return what an evaluation asked for.
pub fn child<C, E: Electronic<Carried = C>>(
    electronic: &mut E,
    parent: &Tbf<C>,
    state: usize,
    direction: Direction,
    couplings: Vec<(usize, usize)>,
    others: &[&Gaussian],
) -> Result<Result<Tbf<C>, Refusal>, trajectory::Error> {
    let i = parent.state();
    let g = parent.gaussian();
    let mass = parent.mass();
    let place = |electronic: &mut E, couplings: Vec<(usize, usize)>| {
        Tbf::continuing(
            electronic,
            g.clone(),
            state,
            mass,
            couplings,
            parent.carried(),
            parent.signs(),
        )
    };
    let (u, excess, start) = match direction {
        Direction::Coupling => {
            // The direction's sign does not matter (`β u` is even in `u`),
            // so no carried point is needed.
            let want = Want {
                couplings: vec![(i, state)],
                ..Want::default()
            };
            let (point, _) = electronic.evaluate(&g.centre, &want, None)?;
            let d = point.coupling(i, state).expect("the wanted coupling");
            let excess = point.energies[i] - point.energies[state];
            (unit(d), excess, None)
        }
        Direction::GradientDifference | Direction::Momentum => {
            let start = place(electronic, couplings.clone())?;
            let u = if direction == Direction::Momentum {
                unit(&g.momentum)
            } else {
                let gi = parent
                    .point()
                    .gradient(i)
                    .expect("a TBF stores its gradient");
                let gj = start
                    .point()
                    .gradient(state)
                    .expect("a TBF stores its gradient");
                let diff: Vec<f64> = gj.iter().zip(gi).map(|(a, b)| a - b).collect();
                unit(&diff)
            };
            let excess = parent.potential() - start.potential();
            (u, excess, Some(start))
        }
    };
    let Some(momentum) = u.and_then(|u| adjust(&g.momentum, &u, mass, excess)) else {
        return Ok(Err(Refusal::Frustrated));
    };
    let gaussian = Gaussian::new(g.centre.clone(), momentum.clone(), g.phase, g.width.clone());
    let largest = others
        .iter()
        .map(|o| Pair::new(o, &gaussian).overlap().norm())
        .fold(0.0, f64::max);
    if largest > OVERLAP_CAP {
        return Ok(Err(Refusal::Overlapped(largest)));
    }
    let start = match start {
        Some(start) => start,
        None => place(electronic, couplings)?,
    };
    Ok(Ok(start.with_momentum(momentum)))
}

/// Velocity Verlet's `|H₂|` at `tbf`'s point (`note.md` §4).
fn shadow_term<C, E: Electronic<Carried = C>>(
    electronic: &mut E,
    tbf: &Tbf<C>,
) -> Result<f64, trajectory::Error> {
    const H: f64 = 1e-5;
    let (r, p, m) = (&tbf.gaussian().centre, &tbf.gaussian().momentum, tbf.mass());
    let g = tbf
        .point()
        .gradient(tbf.state())
        .expect("a TBF stores its gradient");
    let g2: f64 = g.iter().map(|x| x * x).sum();
    let norm = p.iter().map(|x| x * x).sum::<f64>().sqrt();
    let mut curvature = 0.0;
    if norm > 0.0 {
        let want = Want {
            gradients: vec![tbf.state()],
            ..Want::default()
        };
        let mut along = |sign: f64| -> Result<f64, trajectory::Error> {
            let q: Vec<f64> = r
                .iter()
                .zip(p)
                .map(|(r, p)| r + sign * H * p / norm)
                .collect();
            let (point, _) = electronic.evaluate(&q, &want, None)?;
            let gq = point.gradient(tbf.state()).expect("the wanted gradient");
            Ok(gq.iter().zip(p).map(|(x, p)| x * p / norm).sum())
        };
        curvature = (along(1.0)? - along(-1.0)?) / (2.0 * H) * norm * norm;
    }
    Ok(curvature.abs() / (12.0 * m * m) + g2 / (24.0 * m))
}

/// A TBF's tracked diabats on its way back: where they come from, and the frame.
pub type Carry<'a, C> = Option<(&'a Diabats<C>, Frame)>;

/// Why a back-propagation stopped.
#[derive(Clone, Debug, PartialEq)]
pub enum BackError {
    /// The TBF could not be stepped.
    Trajectory(trajectory::Error),
    /// Its frame could not be carried (mode [`Coupling::Hybrid`]).
    Diabats(diabatic::Error),
}

impl std::fmt::Display for BackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BackError::Trajectory(e) => write!(f, "{e}"),
            BackError::Diabats(e) => write!(f, "diabats: {e}"),
        }
    }
}

impl std::error::Error for BackError {}

impl From<trajectory::Error> for BackError {
    fn from(e: trajectory::Error) -> Self {
        BackError::Trajectory(e)
    }
}

/// `tbf` propagated back `steps` steps of `dt` on its own surface (velocity
/// Verlet with `−dt`, its phase and sign convention tracked as forward), and
/// its classical energy along the way against the estimate. With `frame`
/// (mode [`Coupling::Hybrid`]) its tracked diabats are carried along the same
/// steps by the alignment a forward step makes (`Frame::continuing`), and
/// returned with no generator: the run's next forward step makes the first.
pub fn back_propagate<C, E: Electronic<Carried = C>>(
    electronic: &mut E,
    mut tbf: Tbf<C>,
    frame: Carry<'_, C>,
    steps: usize,
    dt: f64,
) -> Result<(Tbf<C>, Back, Option<Frame>), BackError> {
    let e0 = tbf.energy();
    let mut h2 = shadow_term(electronic, &tbf)?;
    let mut excursion = 0.0_f64;
    let (diabats, mut frame) = match frame {
        Some((d, f)) => (Some(d), Some(f)),
        None => (None, None),
    };
    for _ in 0..steps {
        let before = tbf.signs().to_vec();
        tbf.step(electronic, -dt)?;
        if let (Some(d), Some(f)) = (diabats, &frame) {
            frame = Some(Frame::continuing(d, f, &before, &tbf).map_err(BackError::Diabats)?);
        }
        excursion = excursion.max((tbf.energy() - e0).abs());
        h2 = h2.max(shadow_term(electronic, &tbf)?);
    }
    let back = Back {
        steps,
        energy_excursion: excursion,
        verlet_bar: 2.0 * dt * dt * h2,
    };
    Ok((tbf, back, frame))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::electronic::{Signs, Surrogate};
    use crate::model::{Cone, Diabatic};
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    /// At 200 seeded points of the cone, for each direction and both ways
    /// (down, where a child always exists, and up, where it may be
    /// frustrated), a child's classical energy equals its parent's. `β` is
    /// solved from the two energies at the point and the child's kinetic
    /// energy is `|P + βu|²/2m`, so the error is rounding in `|P|² ≈ 400`,
    /// a few ε·400/2m ≈ 1e-17; the issue's bar is 1e-10.
    #[test]
    fn child_energy_is_the_parents() {
        let cone = Cone::STANDARD;
        let mut s = Surrogate::new(cone, Signs::Seeded(51));
        let mut rng = ChaCha8Rng::seed_from_u64(52);
        let (mut made, mut frustrated) = (0, 0);
        for _ in 0..200 {
            let r = vec![rng.random_range(-3.0..3.0), rng.random_range(0.2..2.0)];
            let p = vec![rng.random_range(-25.0..25.0), rng.random_range(-25.0..25.0)];
            for from in [1, 0] {
                let g = Gaussian::new(r.clone(), p.clone(), 0.3, vec![0.5, 0.5]);
                let parent = Tbf::new(&mut s, g, from, cone.mass(), vec![]).unwrap();
                for direction in [
                    Direction::Coupling,
                    Direction::GradientDifference,
                    Direction::Momentum,
                ] {
                    match child(&mut s, &parent, 1 - from, direction, vec![], &[]).unwrap() {
                        Ok(c) => {
                            made += 1;
                            let err = c.energy() - parent.energy();
                            assert!(err.abs() <= 1e-10, "{direction:?}: {err:e}");
                            assert_eq!(c.gaussian().centre, parent.gaussian().centre);
                            assert_eq!(c.gaussian().phase, parent.gaussian().phase);
                            assert_eq!(c.state(), 1 - from);
                        }
                        Err(Refusal::Frustrated) => {
                            assert_eq!(from, 0, "a downward spawn is never frustrated");
                            frustrated += 1;
                        }
                        Err(r) => panic!("{r:?}"),
                    }
                }
            }
        }
        println!("{made} children, {frustrated} frustrated");
        assert!(frustrated > 0 && made > 600);
    }

    /// On a 1D point the three directions are ±x̂ and give the same child
    /// momentum (`note.md` §9), to rounding.
    #[test]
    fn directions_agree_in_one_dimension() {
        let cut = crate::model::Cut::WIDE;
        let mut s = Surrogate::new(cut, Signs::Seeded(53));
        let g = Gaussian::new(vec![0.07], vec![21.0], 0.0, vec![0.5]);
        let parent = Tbf::new(&mut s, g, 1, cut.mass(), vec![]).unwrap();
        let p: Vec<f64> = [
            Direction::Coupling,
            Direction::GradientDifference,
            Direction::Momentum,
        ]
        .into_iter()
        .map(|d| {
            let c = child(&mut s, &parent, 0, d, vec![], &[]).unwrap().unwrap();
            c.gaussian().momentum[0]
        })
        .collect();
        assert!(
            (p[0] - p[1]).abs() <= 1e-12 && (p[0] - p[2]).abs() <= 1e-12,
            "{p:?}"
        );
    }

    /// A TBF already on the state at the would-be child's point refuses it.
    #[test]
    fn an_overlapping_child_is_refused() {
        let cut = crate::model::Cut::WIDE;
        let mut s = Surrogate::new(cut, Signs::Seeded(54));
        let g = Gaussian::new(vec![0.0], vec![20.0], 0.0, vec![0.5]);
        let parent = Tbf::new(&mut s, g, 1, cut.mass(), vec![]).unwrap();
        let first = child(&mut s, &parent, 0, Direction::Momentum, vec![], &[])
            .unwrap()
            .unwrap();
        let again = child(
            &mut s,
            &parent,
            0,
            Direction::Momentum,
            vec![],
            &[first.gaussian()],
        )
        .unwrap();
        assert!(
            matches!(again, Err(Refusal::Overlapped(o)) if o > 0.99),
            "{again:?}"
        );
    }

    #[test]
    fn maximum_criterion() {
        assert!(is_maximum([1.0, 2.0, 2.0], 1.5));
        assert!(!is_maximum([1.0, 2.0, 2.0], 2.5));
        assert!(!is_maximum([2.0, 2.0, 1.0], 1.0));
        assert!(!is_maximum([1.0, 2.0, 3.0], 1.0));
    }
}
