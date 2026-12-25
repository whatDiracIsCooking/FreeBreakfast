//! Spawning (`note.md` §9): when a TBF's coupling to another state passes a
//! maximum, a child on that state at the parent's point.
//!
//! [`strength`] is the coupling a TBF watches, towards a state a potential
//! couples it to [`potential_strength`], [`is_maximum`] the criterion
//! on three consecutive values, and [`child`] the child itself: the parent's
//! centre, phase, `Carried` and signs, zero amplitude (the basis gives it
//! that), and a momentum changed along a [`Direction`] so that the classical
//! energy is the parent's ([`adjust`]). The run loop that applies them is
//! [`crate::run`].

use crate::basis::{Coupling, npi};
use crate::electronic::{self, Electronic, Want};
use crate::gaussian::{Gaussian, Pair};
use crate::refine::{self, Halt, Refine, Rejections, Trigger};
use crate::trajectory::{self, Flip, Tbf};

/// No TBF already on the child's state may overlap the would-be child above
/// this, `|S^χ|` (`note.md` §9; Ben-Nun & Martínez 2002). In mode
/// [`Coupling::Crude`], whose `S` couples the states, the whole basis may
/// not: the child's projection onto its span, `√(s† S⁻¹ s)`, is held to it.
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

/// Where along its back-propagation a first child is held to [`OVERLAP_CAP`]
/// (#6832). One that is not propagated back, a repeated child among them, is
/// tested at the spawn under each.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Tested {
    /// At the spawn, before its back-propagation.
    #[default]
    Spawn,
    /// At the region's start, where it would join, and there alone.
    Entry,
    /// At every point of the run from the spawn back to the region's start,
    /// by the largest overlap; the spawn first, which spares a child refused
    /// there its back-propagation.
    Path,
}

/// The children made beside the first of a region whose coupling is a potential
/// (#6927): `each_side` of them either way of its momentum, along the difference
/// of the two states' forces at the spawn, the direction it parts from its
/// parent in, each the overlap `|S^χ|` of its neighbours from the next.
///
/// They have the first child's centre, phase and state and not its energy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Beside {
    pub each_side: usize,
    /// Between 0 and 1, both left out.
    pub overlap: f64,
}

impl Beside {
    /// The step `Δ` between neighbours along the unit vector `u`, where
    /// `|S^χ| = exp(−Δ² Σ_k u_k²/8α_k)` is the overlap.
    fn step(&self, u: &[f64], width: &[f64]) -> f64 {
        let c: f64 = u.iter().zip(width).map(|(u, a)| u * u / (8.0 * a)).sum();
        (-self.overlap.ln() / c).sqrt()
    }

    /// `child`'s neighbours, the nearest first, each with its offset in
    /// momentum; `parent` is at the same centre. None where the forces are equal:
    /// there one child does not part from its parent.
    pub(crate) fn of<C: Clone>(&self, parent: &Tbf<C>, child: &Tbf<C>) -> Vec<(f64, Tbf<C>)> {
        let (from, to) = (&parent.motion().force, &child.motion().force);
        let apart: Vec<f64> = to.iter().zip(from).map(|(a, b)| a - b).collect();
        let Some(u) = unit(&apart) else {
            return vec![];
        };
        let step = self.step(&u, &child.gaussian().width);
        let offsets = (1..=self.each_side).flat_map(|k| [-1.0, 1.0].map(|s| s * k as f64 * step));
        let p = &child.gaussian().momentum;
        offsets
            .map(|q| {
                let moved = p.iter().zip(&u).map(|(p, u)| p + q * u).collect();
                (q, child.clone().with_momentum(moved))
            })
            .collect()
    }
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
    /// The most TBFs the basis may hold: a spawn that would join a basis
    /// of this many is refused, [`Refusal::Capped`], before any evaluation.
    pub cap: usize,
    /// In mode [`Coupling::Crude`], whether a child is held to
    /// [`OVERLAP_CAP`] by its projection onto the span of the whole basis
    /// (#6232) or, false, by its nuclear overlap with each TBF on its own
    /// state, the other modes' test (#6238): there TBFs on another state
    /// refuse none.
    pub span: bool,
    /// Where a first child is held to that rule.
    pub tested: Tested,
    /// A child, with its changed momentum, whose overlap with its parent at the
    /// spawn is under this is refused, [`Refusal::Apart`]; none is by default.
    pub parent_floor: Option<f64>,
    /// The threshold of a pair of states that [`electronic::Point::potential`]
    /// couples, dimensionless: a maximum of `|W_IJ| / |E_I − E_J|` below this
    /// makes no child. `None`, the default: a potential makes none at all.
    ///
    /// Of a field too ([`crate::run::Settings::field`]), `W_IJ` then
    /// `Σ_c μ^c_IJ ε_c` with the carrier left out: with it a TBF makes a child
    /// a state by the pulse ([`crate::run::run`]).
    pub potential_threshold: Option<f64>,
    /// The children made with the first of each region that is a potential's,
    /// where one is too few; none by default. A field's child, a repeated one and
    /// one by a `d_IJ` have none.
    pub beside: Option<Beside>,
    /// What a child is held to in place of [`OVERLAP_CAP`], up to 1; `None`,
    /// the default, that (#7072).
    pub overlap_cap: Option<f64>,
    /// The most children [`Spawning::repeated`] makes in one coupling region,
    /// beside its first; `None`, the default, as many as the overlap allows.
    pub repeats: Option<usize>,
}

/// [`Spawning::new`]'s cap on the number of TBFs (#5190).
pub const CAP: usize = 20;

impl Spawning {
    /// The package's defaults (`note.md` §9): `Λ_spawn = 1e-3` a.u.⁻¹,
    /// back-propagation and repeated spawning on, along `direction`, at
    /// most [`CAP`] TBFs.
    pub fn new(direction: Direction) -> Self {
        Spawning {
            threshold: 1e-3,
            direction,
            back_propagation: true,
            repeated: true,
            cap: CAP,
            span: true,
            tested: Tested::Spawn,
            parent_floor: None,
            potential_threshold: None,
            beside: None,
            overlap_cap: None,
            repeats: None,
        }
    }

    /// The overlap a child is refused above.
    pub(crate) fn most_overlap(&self) -> f64 {
        self.overlap_cap.unwrap_or(OVERLAP_CAP)
    }

    /// What a coupling must pass towards a state that has a `d_IJ` with the
    /// TBF's own, or (`by_potential`) a potential: there no value does without
    /// a [`Spawning::potential_threshold`].
    pub(crate) fn threshold_of(&self, by_potential: bool) -> f64 {
        match by_potential {
            true => self.potential_threshold.unwrap_or(f64::INFINITY),
            false => self.threshold,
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
    /// The child's classical energy less the parent's at the spawn: rounding, but
    /// for a child made under a field ([`crate::run::Settings::field`]), whose is
    /// the gap, the photon's, and one made [`Spawn::beside`] another.
    pub energy_error: f64,
    /// The child's back-propagation (zero steps if none).
    pub back: Back,
    /// `τ_D` ([`crate::selection::decoherence_time`]) from the parent's
    /// force at [`Spawn::time`] and the child's start's, there before any
    /// back-propagation: infinite at equal forces.
    pub decoherence: f64,
    /// Of a child made by [`Spawning::beside`], its momentum less the first
    /// child's along the forces' difference.
    pub beside: Option<f64>,
}

/// A back-propagation's length and its classical energy against velocity
/// Verlet's estimate (`note.md` §4).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Back {
    /// The number of steps back: the run's own between the spawn and the
    /// region's start, each a step of `−dt` or, in a coupling region
    /// ([`Refine::coupling`]), of one of its substeps.
    pub steps: usize,
    /// The largest `|E_k − E_spawn|` along the way.
    pub energy_excursion: f64,
    /// `2 Δt² max (|vᵀ∇∇E v|/12 + ∇Eᵀ M⁻¹ ∇E/24)` along the way, with
    /// `M = diag(m_k)` and `v = M⁻¹P` (at one mass, `|Pᵀ∇∇E P|/(12m²) +
    /// |∇E|²/(24m)`), `vᵀ∇∇E v` by a central difference of the gradient
    /// along `v̂` (h = 1e-5 bohr), `Δt` the largest step back: the
    /// leading-order bound on the excursion (#4959).
    pub verlet_bar: f64,
}

/// Why no child was made, though the criterion held.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Refusal {
    /// No real momentum change along the direction conserves the energy
    /// (or the direction has zero length).
    Frustrated,
    /// A TBF already on the state, or in mode [`Coupling::Crude`] under
    /// [`Spawning::span`] the span of the basis, overlaps the would-be child
    /// at the spawn by this, above [`OVERLAP_CAP`].
    Overlapped(f64),
    /// The basis the child would join holds this many TBFs, [`Spawning::cap`].
    Capped(usize),
    /// [`Refusal::Overlapped`]'s test at the region's start, [`Tested::Entry`].
    AtEntry(f64),
    /// The largest of [`Refusal::Overlapped`]'s test over the points of the
    /// back-propagation, the spawn's own passed, [`Tested::Path`].
    OnPath(f64),
    /// The child overlaps its parent by this, under [`Spawning::parent_floor`].
    Apart(f64),
}

/// `Λ_IJ` of `tbf` (on I) towards `state` J at its current point
/// (`note.md` §9): `|τ̄_IJ|` over the step that ended there in mode
/// [`Coupling::Overlap`] and `|Σ_k d_IJ,k P_k/m_k|` in modes
/// [`Coupling::Vector`] and [`Coupling::Crude`].
/// `None` where the point does not carry it: in mode `Overlap` a point with
/// no step behind it, in the others a TBF that does not store `d_IJ`.
pub fn strength<C>(tbf: &Tbf<C>, state: usize, mode: Coupling, dt: f64) -> Option<f64> {
    let i = tbf.state();
    match mode {
        Coupling::Overlap => {
            let u = tbf.point().overlap.as_ref()?;
            Some(npi(u, i, state, dt).abs())
        }
        Coupling::Vector | Coupling::Crude => {
            let d = tbf.point().coupling(i, state)?;
            let dv: f64 = d
                .iter()
                .zip(&tbf.gaussian().momentum)
                .zip(tbf.masses())
                .map(|((x, p), m)| x * p / m)
                .sum();
            Some(dv.abs())
        }
    }
}

/// The strength of a potential coupling, `|W_IJ| / |E_I − E_J|` at the current
/// point of `tbf` (on I), J = `state`: dimensionless, the first-order mixing of
/// the two, and for a constant `W_IJ` greatest where the gap is least. Infinite
/// at no gap, 0 at no `W_IJ`; `None` if the point has no potential.
pub fn potential_strength<C>(tbf: &Tbf<C>, state: usize) -> Option<f64> {
    let (point, i) = (tbf.point(), tbf.state());
    let w = point.potential.as_ref()?[i][state].abs();
    let gap = (point.energies[i] - point.energies[state]).abs();
    Some(if w == 0.0 { 0.0 } else { w / gap })
}

/// `Λ_{n−1} < Λ_n ≥ Λ_{n+1}` and `Λ_n > threshold`, for `[Λ_{n−1}, Λ_n, Λ_{n+1}]`.
pub fn is_maximum(history: [f64; 3], threshold: f64) -> bool {
    let [before, at, after] = history;
    before < at && at >= after && at > threshold
}

/// `P' = P + β u` with `Σ_k P'_k²/2m_k = Σ_k P_k²/2m_k + excess`, `u` a
/// unit vector and `masses[k]` the mass `m_k` of coordinate k, by the root of
/// smaller `|β|` of `½ a β² + b β − m₀ excess = 0`, in the mass ratios
/// `r_k = m₀/m_k` to `m₀ = m_0`, the first coordinate's: `a = Σ_k r_k u_k²`,
/// `b = Σ_k r_k P_k u_k`, `β = (−b + sign(b) √(b² + 2a m₀ excess)) / a`,
/// `sign(0) = +1` (`note.md` §9, there at one mass). At one mass every
/// `r_k` is exactly 1, and in one coordinate this is the note's
/// `β = −P·u + sign(P·u) √((P·u)² + 2m excess)` operation for operation.
/// `None` when the discriminant is negative, a frustrated spawn.
///
/// # Panics
///
/// If `u` or `masses` does not have one entry per coordinate of `momentum`.
pub fn adjust(momentum: &[f64], u: &[f64], masses: &[f64], excess: f64) -> Option<Vec<f64>> {
    assert_eq!(u.len(), momentum.len(), "u and momentum lengths");
    assert_eq!(masses.len(), momentum.len(), "one mass per coordinate");
    let (m0, r) = ratios(masses);
    let (mut a, mut b) = (0.0, 0.0);
    for ((p, x), r) in momentum.iter().zip(u).zip(&r) {
        a += x * x * r;
        b += p * x * r;
    }
    let discriminant = b * b + 2.0 * a * m0 * excess;
    if discriminant < 0.0 {
        return None;
    }
    let sign = if b < 0.0 { -1.0 } else { 1.0 };
    let beta = (-b + sign * discriminant.sqrt()) / a;
    Some(momentum.iter().zip(u).map(|(p, x)| p + beta * x).collect())
}

/// The first mass `m₀` and the ratios `m₀/m_k`, exactly 1 at one mass.
fn ratios(masses: &[f64]) -> (f64, Vec<f64>) {
    let m0 = masses[0];
    (m0, masses.iter().map(|m| m0 / m).collect())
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
/// `d_IJ` (and the energies), and the start only once the child is made; it is
/// refused by the backend where the two states have none. That evaluation has
/// no carried point, and one more, from the parent's, where the backend does
/// not converge without (`NotConverged`, #7128).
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
    let refuse = |_: &mut E, child: &Gaussian| {
        let largest = nearest(others, child);
        Ok((largest > OVERLAP_CAP).then_some(Refusal::Overlapped(largest)))
    };
    child_apart(
        electronic,
        parent,
        state,
        Some(direction),
        couplings,
        refuse,
    )
}

/// The largest `|S^χ|` of `child` with one of `others`, 0 with none.
pub(crate) fn nearest(others: &[&Gaussian], child: &Gaussian) -> f64 {
    others
        .iter()
        .map(|o| Pair::new(o, child).overlap().norm())
        .fold(0.0, f64::max)
}

/// [`child`], refused where `refuse` of its Gaussian says so. With no
/// direction its momentum is its parent's and its energy not matched.
pub(crate) fn child_apart<C, E: Electronic<Carried = C>>(
    electronic: &mut E,
    parent: &Tbf<C>,
    state: usize,
    direction: Option<Direction>,
    couplings: Vec<(usize, usize)>,
    refuse: impl FnOnce(&mut E, &Gaussian) -> Result<Option<Refusal>, electronic::Error>,
) -> Result<Result<Tbf<C>, Refusal>, trajectory::Error> {
    let i = parent.state();
    let g = parent.gaussian();
    let masses = parent.masses();
    let place = |electronic: &mut E, couplings: Vec<(usize, usize)>| {
        parent.followed(electronic, g.clone(), state, couplings)
    };
    let along = |u: Option<Vec<f64>>, excess| adjust(&g.momentum, &u?, masses, excess);
    let (momentum, start) = match direction {
        None => (Some(g.momentum.clone()), None),
        Some(Direction::Coupling) => {
            // The direction's sign does not matter (`β u` is even in `u`),
            // so no carried point is needed.
            let want = Want {
                couplings: vec![(i, state)],
                ..Want::default()
            };
            let (point, _) = match electronic.evaluate(&g.centre, &want, None) {
                Err(electronic::Error::NotConverged { .. }) => {
                    electronic.evaluate(&g.centre, &want, Some(parent.carried()))?
                }
                made => made?,
            };
            let d = point.coupling(i, state).expect("the wanted coupling");
            let excess = point.energies[i] - point.energies[state];
            (along(unit(d), excess), None)
        }
        Some(direction) => {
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
            (along(u, excess), Some(start))
        }
    };
    let Some(momentum) = momentum else {
        return Ok(Err(Refusal::Frustrated));
    };
    let gaussian = Gaussian::new(g.centre.clone(), momentum.clone(), g.phase, g.width.clone());
    if let Some(refusal) = refuse(electronic, &gaussian)? {
        return Ok(Err(refusal));
    }
    let start = match start {
        Some(start) => start,
        None => place(electronic, couplings)?,
    };
    Ok(Ok(start.with_momentum(momentum)))
}

/// Velocity Verlet's `|H₂|` at `tbf`'s point (`note.md` §4), in [`adjust`]'s
/// mass ratios: `|ṽᵀ∇∇E ṽ|/(12m₀²) + Σ_k r_k (∂_k E)²/(24m₀)`, `ṽ_k = r_k P_k`
/// (so `ṽ = m₀ v`), which at one mass is `|Pᵀ∇∇E P|/(12m²) + |∇E|²/(24m)`
/// operation for operation. The two gradients beside the point are warm from
/// it: a cold SCF may land on another solution than the TBF's, or on none
/// (#7078).
fn shadow_term<C, E: Electronic<Carried = C>>(
    electronic: &mut E,
    tbf: &Tbf<C>,
) -> Result<f64, trajectory::Error> {
    const H: f64 = 1e-5;
    let r = &tbf.gaussian().centre;
    let (m, ratio) = ratios(tbf.masses());
    let v: Vec<f64> = tbf
        .gaussian()
        .momentum
        .iter()
        .zip(&ratio)
        .map(|(p, q)| p * q)
        .collect();
    let g = tbf
        .point()
        .gradient(tbf.state())
        .expect("a TBF stores its gradient");
    let g2: f64 = g.iter().zip(&ratio).map(|(x, q)| x * x * q).sum();
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let mut curvature = 0.0;
    if norm > 0.0 {
        let want = Want {
            gradients: vec![tbf.state()],
            ..Want::default()
        };
        let mut along = |sign: f64| -> Result<f64, trajectory::Error> {
            let q: Vec<f64> = r
                .iter()
                .zip(&v)
                .map(|(r, v)| r + sign * H * v / norm)
                .collect();
            let (point, _) = electronic.evaluate(&q, &want, Some(tbf.carried()))?;
            let gq = point.gradient(tbf.state()).expect("the wanted gradient");
            Ok(gq.iter().zip(&v).map(|(x, v)| x * v / norm).sum())
        };
        curvature = (along(1.0)? - along(-1.0)?) / (2.0 * H) * norm * norm;
    }
    Ok(curvature.abs() / (12.0 * m * m) + g2 / (24.0 * m))
}

/// `tbf` propagated back `steps` steps of `dt` on its own surface (velocity
/// Verlet with `−dt`, its phase and sign convention tracked as forward), and
/// its classical energy along the way against the estimate.
pub fn back_propagate<C: Clone, E: Electronic<Carried = C>>(
    electronic: &mut E,
    tbf: Tbf<C>,
    steps: usize,
    dt: f64,
) -> Result<(Tbf<C>, Back), trajectory::Error> {
    let grid: Vec<(f64, usize)> = (0..steps).map(|k| (-(k as f64) * dt, 0)).collect();
    let mut none = Rejections::default();
    let whole = (None, Flip::Refuse);
    back_refined(electronic, tbf, &grid, dt, whole, &mut none, |_| {}).map_err(|h| match h {
        Halt::Failed(e) => e,
        Halt::Floor(_) => unreachable!("an unrefined back-propagation has no floor"),
    })
}

/// [`back_propagate`] over the run's own steps back from the spawn: each of
/// `steps`, `(from, level)`, is the step of `−dt / 2^level` from the time
/// `from` (a step of the grid at level 0, a substep of an interval taken in
/// a coupling region above it, [`Refine::coupling`]), refined by `refine`
/// as the run's ([`refine::interval`], the floor `dt / 2^levels` the run's
/// and `least` counted from the grid's step): a substep is refused by the
/// backend's `NotConverged`, a root flip, or an energy change over its
/// estimate, counted in `rejections`. The estimate ([`Back::verlet_bar`])
/// is taken at the run's points, its `Δt` the largest of `steps`. `reached`
/// is shown the TBF at the end of each of `steps`. `flip` is the run's.
pub(crate) fn back_refined<C: Clone, E: Electronic<Carried = C>>(
    electronic: &mut E,
    mut tbf: Tbf<C>,
    steps: &[(f64, usize)],
    dt: f64,
    (refine, flip): (Option<&Refine>, Flip),
    rejections: &mut Rejections,
    mut reached: impl FnMut(&Tbf<C>),
) -> Result<(Tbf<C>, Back), Halt<trajectory::Error>> {
    let e0 = tbf.energy();
    let mut h2 = shadow_term(electronic, &tbf).map_err(Halt::Failed)?;
    let mut excursion = 0.0_f64;
    let mut largest = 0.0_f64;
    for &(from, level) in steps {
        let h = dt / (1_u64 << level) as f64;
        largest = largest.max(h);
        match refine {
            None => tbf.step_with(electronic, -h, flip).map_err(Halt::Failed)?,
            Some(r) => {
                let r = Refine {
                    levels: r.levels.saturating_sub(level),
                    least: r.least.saturating_sub(level),
                    ..*r
                };
                refine::interval(&r, from, -h, &mut tbf, rejections, |t, _, _, h| {
                    let before = t.clone();
                    match t.step_with(electronic, h, flip) {
                        Ok(()) => Ok(
                            refine::energy_refused(&r, &before, t, h).then_some(Trigger::Energy)
                        ),
                        Err(e) => refine::tbf_trigger(&e).map(Some).ok_or(e),
                    }
                })?;
            }
        }
        excursion = excursion.max((tbf.energy() - e0).abs());
        h2 = h2.max(shadow_term(electronic, &tbf).map_err(Halt::Failed)?);
        reached(&tbf);
    }
    let back = Back {
        steps: steps.len(),
        energy_excursion: excursion,
        verlet_bar: 2.0 * largest * largest * h2,
    };
    Ok((tbf, back))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::electronic::{Point, Signs, Surrogate};
    use crate::lvc::LvcSurrogate;
    use crate::model::{Cone, Diabatic, Lvc};
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    /// At 200 seeded points of the cone, for each direction and both ways
    /// (down, where a child always exists, and up, where it may be
    /// frustrated), a child's classical energy equals its parent's within
    /// `bar`, at the masses `masses`. `β` is solved from the two energies at
    /// the point and the child's kinetic energy is `Σ_k (P + βu)_k²/2m_k`,
    /// so the error is rounding in `P_k² ≤ 625`, a few ε·625/2m_k: about
    /// 1e-16 at m_k = 500.
    fn check_child_energy(masses: &[f64], bar: f64) {
        let cone = Cone::STANDARD;
        let mut s = Surrogate::new(cone, Signs::Seeded(51));
        let mut rng = ChaCha8Rng::seed_from_u64(52);
        let (mut made, mut frustrated) = (0, 0);
        for _ in 0..200 {
            let r = vec![rng.random_range(-3.0..3.0), rng.random_range(0.2..2.0)];
            let p = vec![rng.random_range(-25.0..25.0), rng.random_range(-25.0..25.0)];
            for from in [1, 0] {
                let g = Gaussian::new(r.clone(), p.clone(), 0.3, vec![0.5, 0.5]);
                let parent = Tbf::new(&mut s, g, from, masses, vec![]).unwrap();
                for direction in [
                    Direction::Coupling,
                    Direction::GradientDifference,
                    Direction::Momentum,
                ] {
                    match child(&mut s, &parent, 1 - from, direction, vec![], &[]).unwrap() {
                        Ok(c) => {
                            made += 1;
                            let err = c.energy() - parent.energy();
                            assert!(err.abs() <= bar, "{direction:?}: {err:e}");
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

    /// At the cone's one mass, the issue's bar is 1e-10.
    #[test]
    fn child_energy_is_the_parents() {
        let m = Cone::STANDARD.mass;
        check_child_energy(&[m, m], 1e-10);
    }

    /// At a different mass on each coordinate, (2000, 500), within 1e-12.
    #[test]
    fn child_energy_is_the_parents_at_unequal_masses() {
        check_child_energy(&[2000.0, 500.0], 1e-12);
    }

    /// A backend that converges from a carried point alone.
    struct WarmOnly<E>(E);

    impl<E: Electronic> Electronic for WarmOnly<E> {
        type Carried = E::Carried;

        fn evaluate(
            &mut self,
            geometry: &[f64],
            want: &Want,
            carried: Option<&E::Carried>,
        ) -> Result<(Point, E::Carried), electronic::Error> {
            if carried.is_none() {
                return Err(electronic::Error::NotConverged { iterations: 0 });
            }
            self.0.evaluate(geometry, want, carried)
        }
    }

    /// Where the direction's evaluation does not converge from nothing it is
    /// made from the parent's point, and the child is the same to the bit
    /// (#7128).
    #[test]
    fn a_direction_not_converged_is_asked_from_the_parent() {
        let cone = Cone::STANDARD;
        let mut s = Surrogate::new(cone, Signs::Off);
        let g = Gaussian::new(vec![0.7, 0.9], vec![11.0, -6.0], 0.3, vec![0.5, 0.5]);
        let parent = Tbf::new(&mut s, g, 1, &[cone.mass, cone.mass], vec![]).unwrap();
        let along = Direction::Coupling;
        let cold = child(&mut s, &parent, 0, along, vec![], &[]).unwrap();
        let mut warm_only = WarmOnly(s);
        let warm = child(&mut warm_only, &parent, 0, along, vec![], &[]).unwrap();
        let (cold, warm) = (cold.unwrap(), warm.unwrap());
        assert_eq!(cold.gaussian(), warm.gaussian());
    }

    /// On a 1D point the three directions are ±x̂ and give the same child
    /// momentum (`note.md` §9), to rounding.
    #[test]
    fn directions_agree_in_one_dimension() {
        let cut = crate::model::Cut::WIDE;
        let mut s = Surrogate::new(cut, Signs::Seeded(53));
        let g = Gaussian::new(vec![0.07], vec![21.0], 0.0, vec![0.5]);
        let parent = Tbf::new(&mut s, g, 1, &[cut.mass()], vec![]).unwrap();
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
        let parent = Tbf::new(&mut s, g, 1, &[cut.mass()], vec![]).unwrap();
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

    /// Children beside another are its neighbours' overlap apart along the
    /// forces' difference, at unequal widths and masses too, and there are none
    /// where the forces are equal.
    #[test]
    fn children_beside_one_overlap_by_what_was_asked() {
        let rule = Beside {
            each_side: 2,
            overlap: 0.7,
        };
        let mut s = Surrogate::new(Cone::STANDARD, Signs::Seeded(6927));
        let g = Gaussian::new(vec![0.7, 0.4], vec![12.0, -5.0], 0.3, vec![0.5, 2.0]);
        let parent = Tbf::new(&mut s, g, 1, &[2000.0, 500.0], vec![]).unwrap();
        let made = child(&mut s, &parent, 0, Direction::Momentum, vec![], &[]);
        let first = made.unwrap().unwrap();
        let mut row: Vec<(f64, Tbf<_>)> = rule.of(&parent, &first);
        assert!(row[0].0.abs() < row[2].0.abs());
        row.push((0.0, first.clone()));
        row.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert_eq!(row.len(), 5);
        for w in row.windows(2) {
            let (a, b) = (w[0].1.gaussian(), w[1].1.gaussian());
            let x = Pair::new(a, b).overlap().norm();
            assert!((x - 0.7).abs() <= 1e-12, "{x}");
            assert_eq!((&a.centre, a.phase), (&b.centre, b.phase));
        }
        let force = |t: &Tbf<_>| t.motion().force;
        let along: Vec<f64> = (force(&first).iter().zip(&force(&parent)))
            .map(|(a, b)| a - b)
            .collect();
        let (a, b) = (row[0].1.gaussian(), row[4].1.gaussian());
        let moved = [0, 1].map(|k| b.momentum[k] - a.momentum[k]);
        let cross = moved[0] * along[1] - moved[1] * along[0];
        assert!(cross.abs() <= 1e-12 && moved[0] * along[0] > 0.0);
        assert!(rule.of(&parent, &parent).is_empty());
    }

    #[test]
    fn maximum_criterion() {
        assert!(is_maximum([1.0, 2.0, 2.0], 1.5));
        assert!(!is_maximum([1.0, 2.0, 2.0], 2.5));
        assert!(!is_maximum([2.0, 2.0, 1.0], 1.0));
        assert!(!is_maximum([1.0, 2.0, 3.0], 1.0));
    }

    /// The potential's strength is `|W| / gap` at the TBF's centre from either
    /// state, whatever the states' signs: infinite where the gap is 0 and 0
    /// where `W` is, at no gap too; a point with no potential has none.
    #[test]
    fn a_potentials_strength_is_the_coupling_over_the_gap() {
        let at = |w: f64, x: f64, blocks: &[Vec<usize>], state: usize, seed: u64| {
            let w0 = [vec![0.0, w], vec![w, 0.0]];
            let w1 = [vec![0.01, 0.0], vec![0.0, -0.01]];
            let model = Lvc::new(vec![2000.0], &[vec![0.0]], &w0, &[w1.to_vec()]).unwrap();
            let s = LvcSurrogate::new(model, Signs::Seeded(seed));
            let mut s = s.with_blocks(blocks).unwrap();
            let g = Gaussian::new(vec![x], vec![20.0], 0.0, vec![0.5]);
            let t = Tbf::new(&mut s, g, state, &[2000.0], vec![]).unwrap();
            potential_strength(&t, 1 - state)
        };
        let two = [vec![0], vec![1]];
        for seed in 0..8 {
            for state in [0, 1] {
                let l = at(0.005, -0.5, &two, state, seed).unwrap();
                assert!((l - 0.5).abs() <= 1e-15, "{l}");
                assert_eq!(at(0.005, 0.0, &two, state, seed), Some(f64::INFINITY));
                assert_eq!(at(0.0, 0.0, &two, state, seed), Some(0.0));
                assert_eq!(at(0.005, -0.5, &[vec![0, 1]], state, seed), None);
            }
        }
    }
}
