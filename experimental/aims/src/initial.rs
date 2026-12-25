//! Molecular initial conditions: normal modes from a Hessian, a harmonic
//! Wigner sample of them at a temperature, and the frozen-Gaussian widths by
//! element.
//!
//! [`NormalModes::new`] mass-weights the symmetric part of a
//! [`Hessian`](crate::hessian::Hessian), `H_ij / √(m_i m_j)`, and diagonalizes
//! it in the complement of the rigid motions: three translations and one
//! rotation about each principal axis whose moment of inertia is not zero
//! (three, or two for a linear geometry, decided by [`LINEAR`] from the
//! inertia tensor and never by counting small eigenvalues). The rigid
//! motions are thus dropped by construction, not by picking eigenvalues.
//!
//! [`NormalModes::sample`] draws each mode's normal coordinate and momentum
//! from the thermal state's Wigner distribution, normal with
//! `σ_q² = coth(ω/2kT) / 2ω` and `σ_p² = (ω/2) coth(ω/2kT)`, at 0 K (the
//! default) the ground state's `1/2ω` and `ω/2`; a frozen mode
//! ([`NormalModes::frozen`]) has `q = p_q = 0`. It takes them back to
//! Cartesian positions
//! `x = x₀ + M^{-½} L q` and momenta `p = M^{½} L p_q`. These carry no net
//! linear momentum, and no angular momentum at the reference geometry (the
//! Eckart condition), by orthogonality to the rigid motions; the angular
//! momentum the displacement adds (second order) is removed at the sampled
//! geometry, `p_i −= m_i ω × r_i` with `I ω = J`, so a sample does not rotate.
//! For a linear reference only the components across its axis are removed:
//! the axial one is the bending modes' vibrational angular momentum.
//!
//! [`swarm`] expands one wavepacket over several Gaussians, placed by a
//! [`Placement`], for a coherent start ([`crate::run::swarm`]).

use std::fmt;

use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::basis::{Matrix, Spectrum};
use crate::gaussian::{Gaussian, Pair};
use crate::hessian::Hessian;

/// A geometry is linear when its smallest principal moment of inertia is
/// below `LINEAR` times its largest: a bend of a hundredth of a degree is
/// far above it, a straight line written to sixteen digits far below.
pub const LINEAR: f64 = 1e-6;

/// Boltzmann's constant, hartree per kelvin (CODATA 2018).
pub const BOLTZMANN: f64 = 3.166_811_563_455_6e-6;

/// Why a molecule's normal modes or widths, or a swarm, were refused.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// The Hessian's lengths or masses are inconsistent.
    Shape(String),
    /// Mode `mode` (0-based, in ascending order of `ω²`) has `ω² ≤ 0`.
    Imaginary { mode: usize, omega_squared: f64 },
    /// Mode `mode` (0-based) was to be frozen, past the `modes` there are.
    NoMode { mode: usize, modes: usize },
    /// The width table holds no width for this element.
    UnknownElement(String),
    /// A swarm holds `captured` of its packet, under the `floor` asked for.
    Captured { captured: f64, floor: f64 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Shape(e) => write!(f, "normal modes: {e}"),
            Error::Imaginary {
                mode,
                omega_squared,
            } => write!(
                f,
                "normal mode {mode} has an imaginary frequency: ω² = {omega_squared:e} hartree²"
            ),
            Error::NoMode { mode, modes } => {
                write!(f, "no normal mode {mode} to freeze: {modes} modes, from 0")
            }
            Error::Captured { captured, floor } => write!(
                f,
                "the swarm holds {captured:.6} of the packet, under the floor {floor:.6}"
            ),
            Error::UnknownElement(s) => write!(f, "no frozen-Gaussian width for element {s:?}"),
        }
    }
}

impl std::error::Error for Error {}

/// A molecule's vibrational normal modes about its reference geometry, and
/// the ensemble [`NormalModes::sample`] draws from: 0 K and no mode frozen
/// until [`NormalModes::at_temperature`] and [`NormalModes::frozen`].
#[derive(Clone, Debug)]
pub struct NormalModes {
    geometry: Vec<f64>,
    /// One mass per atom.
    masses: Vec<f64>,
    /// `ω` per mode, ascending, in hartree.
    frequencies: Vec<f64>,
    /// The mass-weighted modes, 3N × modes, row-major: `l[i * modes + k]`.
    l: Vec<f64>,
    /// The reference's axis if it is linear.
    axis: Option<[f64; 3]>,
    /// Kelvin.
    temperature: f64,
    /// Per mode, whether a sample leaves it at its minimum.
    frozen: Vec<bool>,
}

/// One initial condition: Cartesian positions (bohr) and momenta.
#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    /// 3N positions, atom by atom.
    pub positions: Vec<f64>,
    /// 3N momenta, atom by atom.
    pub momenta: Vec<f64>,
}

impl Sample {
    /// A zero-phase frozen Gaussian at this sample, with `widths` (one per
    /// coordinate, the run's [`Widths::per_coordinate`]).
    ///
    /// # Panics
    ///
    /// As [`Gaussian::new`].
    pub fn gaussian(&self, widths: &[f64]) -> Gaussian {
        Gaussian::new(
            self.positions.clone(),
            self.momenta.clone(),
            0.0,
            widths.to_vec(),
        )
    }
}

impl NormalModes {
    /// The normal modes of `hessian`; an imaginary mode is an error naming it.
    pub fn new(hessian: &Hessian) -> Result<Self, Error> {
        let n = hessian.symbols.len();
        let d = 3 * n;
        if n == 0
            || hessian.masses.len() != n
            || hessian.geometry.len() != d
            || hessian.matrix.len() != d * d
        {
            return Err(Error::Shape(format!(
                "{n} symbols, {} masses, {} coordinates, {} Hessian entries",
                hessian.masses.len(),
                hessian.geometry.len(),
                hessian.matrix.len()
            )));
        }
        if !hessian.masses.iter().all(|m| m.is_finite() && *m > 0.0) {
            return Err(Error::Shape("a mass is not positive".into()));
        }
        let masses = &hessian.masses;
        let centred = centred(&hessian.geometry, masses);

        // The rigid motions, orthonormal in mass-weighted coordinates.
        let mut rigid: Vec<Vec<f64>> = vec![];
        let total: f64 = masses.iter().sum();
        for c in 0..3 {
            let mut v = vec![0.0; d];
            for (a, m) in masses.iter().enumerate() {
                v[3 * a + c] = (m / total).sqrt();
            }
            rigid.push(v);
        }
        let (moments, axes) = jacobi(inertia(&centred, masses), 3);
        let largest = moments[2];
        let mut axis = None;
        for k in 0..3 {
            let e = [axes[k], axes[3 + k], axes[6 + k]];
            if moments[k] <= LINEAR * largest {
                axis = Some(e);
                continue;
            }
            let mut v = vec![0.0; d];
            for (a, m) in masses.iter().enumerate() {
                let w = cross(e, [centred[3 * a], centred[3 * a + 1], centred[3 * a + 2]]);
                for c in 0..3 {
                    v[3 * a + c] = w[c] * (m / moments[k]).sqrt();
                }
            }
            rigid.push(v);
        }
        if largest == 0.0 {
            axis = None;
        }

        // An orthonormal basis of their complement: the eigenvectors of
        // the projector 1 − Σ v vᵀ with eigenvalue 1 (the others are 0).
        let mut projector = vec![0.0; d * d];
        for i in 0..d {
            projector[i * d + i] = 1.0;
        }
        for v in &rigid {
            for i in 0..d {
                for j in 0..d {
                    projector[i * d + j] -= v[i] * v[j];
                }
            }
        }
        let (ones, b) = jacobi(projector, d);
        let keep: Vec<usize> = (0..d).filter(|&k| ones[k] > 0.5).collect();
        let modes = keep.len();

        // The mass-weighted Hessian's symmetric part, in that basis.
        let weight: Vec<f64> = (0..d).map(|i| masses[i / 3].sqrt()).collect();
        let h = |i: usize, j: usize| {
            0.5 * (hessian.matrix[i * d + j] + hessian.matrix[j * d + i]) / (weight[i] * weight[j])
        };
        let mut hb = vec![0.0; d * modes];
        for i in 0..d {
            for (col, &k) in keep.iter().enumerate() {
                hb[i * modes + col] = (0..d).map(|j| h(i, j) * b[j * d + k]).sum();
            }
        }
        let mut reduced = vec![0.0; modes * modes];
        for (r, &k) in keep.iter().enumerate() {
            for c in 0..modes {
                reduced[r * modes + c] = (0..d).map(|i| b[i * d + k] * hb[i * modes + c]).sum();
            }
        }
        let (squares, u) = jacobi(reduced, modes);
        if let Some(mode) = squares.iter().position(|w2| w2.is_nan() || *w2 <= 0.0) {
            return Err(Error::Imaginary {
                mode,
                omega_squared: squares[mode],
            });
        }
        let mut l = vec![0.0; d * modes];
        for i in 0..d {
            for k in 0..modes {
                l[i * modes + k] = keep
                    .iter()
                    .enumerate()
                    .map(|(r, &kb)| b[i * d + kb] * u[r * modes + k])
                    .sum();
            }
        }
        Ok(Self {
            geometry: hessian.geometry.clone(),
            masses: masses.clone(),
            frequencies: squares.iter().map(|w2| w2.sqrt()).collect(),
            l,
            axis,
            temperature: 0.0,
            frozen: vec![false; modes],
        })
    }

    /// These modes sampled at `temperature` kelvin.
    ///
    /// # Panics
    ///
    /// If `temperature` is negative or not finite.
    pub fn at_temperature(mut self, temperature: f64) -> Self {
        assert!(
            temperature.is_finite() && temperature >= 0.0,
            "temperature {temperature:e} K"
        );
        self.temperature = temperature;
        self
    }

    /// These modes with `modes` (0-based, ascending in `ω`) alone left at
    /// their minimum, `q = p_q = 0`; one past the mode count is an error.
    /// The other modes' draws are the ones they have with none frozen.
    pub fn frozen(mut self, modes: &[usize]) -> Result<Self, Error> {
        self.frozen.fill(false);
        let count = self.frozen.len();
        for &mode in modes {
            *self
                .frozen
                .get_mut(mode)
                .ok_or(Error::NoMode { mode, modes: count })? = true;
        }
        Ok(self)
    }

    /// Each mode's `ω`, ascending, in hartree: 3N − 6 of them, or 3N − 5 for
    /// a linear geometry.
    pub fn frequencies(&self) -> &[f64] {
        &self.frequencies
    }

    /// Mode `k`'s mass-weighted unit vector, 3N entries.
    pub fn mode(&self, k: usize) -> Vec<f64> {
        let modes = self.frequencies.len();
        (0..self.geometry.len())
            .map(|i| self.l[i * modes + k])
            .collect()
    }

    /// One mass per coordinate, 3N entries, for [`crate::trajectory::Tbf`].
    pub fn coordinate_masses(&self) -> Vec<f64> {
        self.masses.iter().flat_map(|m| [*m; 3]).collect()
    }

    /// Whether the reference geometry is linear (by [`LINEAR`]).
    pub fn is_linear(&self) -> bool {
        self.axis.is_some()
    }

    /// Initial condition `index` of the set drawn with `seed`: ChaCha8 seeded
    /// by `seed` on stream `index`, so it depends on the two alone, not on
    /// how many samples are drawn or in what order. The temperature scales
    /// the same deviates and a frozen mode's are drawn and dropped, so the
    /// samples of one index at two temperatures are correlated.
    pub fn sample(&self, seed: u64, index: u64) -> Sample {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        rng.set_stream(index);
        let modes = self.frequencies.len();
        let mut q = Vec::with_capacity(modes);
        let mut pq = Vec::with_capacity(modes);
        for (&w, &frozen) in self.frequencies.iter().zip(&self.frozen) {
            // 1 at 0 K, which leaves the ground state's draws to the bit.
            let thermal = if frozen {
                0.0
            } else {
                thermal(w, self.temperature).sqrt()
            };
            q.push(normal(&mut rng) / (2.0 * w).sqrt() * thermal);
            pq.push(normal(&mut rng) * (w / 2.0).sqrt() * thermal);
        }
        let d = self.geometry.len();
        let mut positions = self.geometry.clone();
        let mut momenta = vec![0.0; d];
        for i in 0..d {
            let s = self.masses[i / 3].sqrt();
            let row = &self.l[i * modes..(i + 1) * modes];
            positions[i] += row.iter().zip(&q).map(|(l, q)| l * q).sum::<f64>() / s;
            momenta[i] = row.iter().zip(&pq).map(|(l, p)| l * p).sum::<f64>() * s;
        }
        self.remove_rotation(&positions, &mut momenta);
        Sample { positions, momenta }
    }

    /// Removes the angular momentum of `momenta` at `positions` (across the
    /// axis only, for a linear reference).
    fn remove_rotation(&self, positions: &[f64], momenta: &mut [f64]) {
        let r = centred(positions, &self.masses);
        let j = angular_momentum(&r, momenta);
        let inertia = inertia(&r, &self.masses);
        let omega = match self.axis {
            None => {
                if self.masses.len() < 2 {
                    return;
                }
                let (moments, axes) = jacobi(inertia, 3);
                let mut omega = [0.0; 3];
                for k in 0..3 {
                    let e = [axes[k], axes[3 + k], axes[6 + k]];
                    let jk = dot(e, j) / moments[k];
                    for c in 0..3 {
                        omega[c] += jk * e[c];
                    }
                }
                omega
            }
            Some(axis) => {
                // ω in the plane across the axis, solving the plane's 2 × 2 block.
                let u = unit(cross(axis, pick_across(axis)));
                let v = cross(axis, u);
                let apply = |x: [f64; 3]| {
                    let mut y = [0.0; 3];
                    for a in 0..3 {
                        for b in 0..3 {
                            y[a] += inertia[a * 3 + b] * x[b];
                        }
                    }
                    y
                };
                let (iu, iv) = (apply(u), apply(v));
                let (a, b, c) = (dot(u, iu), dot(u, iv), dot(v, iv));
                let (ju, jv) = (dot(u, j), dot(v, j));
                let det = a * c - b * b;
                let (x, y) = ((c * ju - b * jv) / det, (a * jv - b * ju) / det);
                [0, 1, 2].map(|k| x * u[k] + y * v[k])
            }
        };
        for (a, m) in self.masses.iter().enumerate() {
            let w = cross(omega, [r[3 * a], r[3 * a + 1], r[3 * a + 2]]);
            for c in 0..3 {
                momenta[3 * a + c] -= m * w[c];
            }
        }
    }
}

/// Frozen-Gaussian widths `α` (bohr⁻², in `exp(−α (x − R)²)`) by element.
///
/// [`Widths::default`] is Thompson, Punwong and Martínez's table (Chem.
/// Phys. 370, 70 (2010)) for H, C, N and O; [`Widths::set`] overrides or adds
/// one for a run.
#[derive(Clone, Debug, PartialEq)]
pub struct Widths {
    table: Vec<(String, f64)>,
}

impl Default for Widths {
    fn default() -> Self {
        Self {
            table: [("H", 4.7), ("C", 22.7), ("N", 19.0), ("O", 12.2)]
                .map(|(s, a)| (s.to_string(), a))
                .to_vec(),
        }
    }
}

impl Widths {
    /// Sets element `symbol`'s width to `alpha`.
    ///
    /// # Panics
    ///
    /// If `alpha` is not positive and finite.
    pub fn set(&mut self, symbol: &str, alpha: f64) {
        assert!(alpha.is_finite() && alpha > 0.0, "width {alpha:e}");
        match self.table.iter_mut().find(|(s, _)| s == symbol) {
            Some(entry) => entry.1 = alpha,
            None => self.table.push((symbol.to_string(), alpha)),
        }
    }

    /// Element `symbol`'s width, if the table has one.
    pub fn of(&self, symbol: &str) -> Option<f64> {
        self.table.iter().find(|(s, _)| s == symbol).map(|e| e.1)
    }

    /// One width per coordinate for atoms `symbols`: the run's widths, the
    /// same for every TBF.
    pub fn per_coordinate(&self, symbols: &[String]) -> Result<Vec<f64>, Error> {
        let mut out = Vec::with_capacity(3 * symbols.len());
        for s in symbols {
            let a = self.of(s).ok_or_else(|| Error::UnknownElement(s.clone()))?;
            out.extend([a; 3]);
        }
        Ok(out)
    }
}

/// Where a swarm's members sit around a packet. The first `n` members of a
/// placement are the first `n` of any larger one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Placement {
    /// Draws from the packet's own Wigner distribution, per coordinate
    /// normal with standard deviations `scale/(2√α)` in position and
    /// `scale √α` in momentum: 1 is the packet's, and less keeps the members
    /// closer, which many coordinates need (a member at scale 1 overlaps the
    /// packet by `e^{−D/4}` or so). ChaCha8 seeded by `seed` on stream `index`.
    Wigner { seed: u64, index: u64, scale: f64 },
    /// The packet itself, then the points of a square lattice of phase space
    /// about it by their distance: a step is `spacing/√α` in position or
    /// `2 spacing √α` in momentum, either an overlap of `exp(−spacing²/2)`
    /// between neighbours. At one distance the order is by coordinate, each
    /// one's position before its momentum and `+` before `−`.
    Lattice { spacing: f64 },
}

impl Placement {
    /// The first `n` members about `packet`, with its widths and phase.
    ///
    /// # Panics
    ///
    /// If the scale or the spacing is not positive and finite.
    pub fn members(&self, packet: &Gaussian, n: usize) -> Vec<Gaussian> {
        let d = packet.dim();
        // A member `x` position and `p` momentum units from the packet per coordinate.
        let at = |step: f64, x: &dyn Fn(usize) -> f64, p: &dyn Fn(usize) -> f64| {
            let mut g = packet.clone();
            for k in 0..d {
                let a = packet.width[k].sqrt();
                g.centre[k] += step * x(k) / (2.0 * a);
                g.momentum[k] += step * p(k) * a;
            }
            g
        };
        let positive = |x: f64| assert!(x.is_finite() && x > 0.0, "a placement's step of {x:e}");
        match *self {
            Placement::Wigner { seed, index, scale } => {
                positive(scale);
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                rng.set_stream(index);
                (0..n)
                    .map(|_| {
                        let z: Vec<_> = (0..d)
                            .map(|_| [normal(&mut rng), normal(&mut rng)])
                            .collect();
                        at(scale, &|k| z[k][0], &|k| z[k][1])
                    })
                    .collect()
            }
            Placement::Lattice { spacing } => {
                positive(spacing);
                let mut points = vec![];
                for shell in 0.. {
                    lattice_shell(shell, &mut vec![0; 2 * d], 0, n, &mut points);
                    if points.len() == n {
                        break;
                    }
                }
                points
                    .iter()
                    .map(|z| {
                        at(2.0 * spacing, &|k| z[2 * k] as f64, &|k| {
                            z[2 * k + 1] as f64
                        })
                    })
                    .collect()
            }
        }
    }
}

/// Appends to `out`, up to `n` in all, the integer points of squared
/// distance `left` in the coordinates of `point` from `k` on.
fn lattice_shell(left: i64, point: &mut Vec<i64>, k: usize, n: usize, out: &mut Vec<Vec<i64>>) {
    if left == 0 {
        if out.len() < n {
            out.push(point.clone());
        }
        return;
    }
    if k == point.len() {
        return;
    }
    for m in (0..=left.isqrt()).rev() {
        for x in if m == 0 { vec![0] } else { vec![m, -m] } {
            if out.len() == n {
                return;
            }
            point[k] = x;
            lattice_shell(left - m * m, point, k + 1, n, out);
        }
    }
    point[k] = 0;
}

/// A wavepacket expanded over several Gaussians ([`swarm`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Swarm {
    /// The Gaussians.
    pub members: Vec<Gaussian>,
    /// Their amplitudes.
    pub amplitudes: Vec<Complex64>,
    /// The fraction of the packet the amplitudes hold, their own norm `c†Sc`.
    pub captured: f64,
    /// The directions of the members' span above `cut`, those the amplitudes lie in.
    pub directions: usize,
    /// The eigenvalue of `S` at or under which a direction is left out.
    pub cut: f64,
}

/// `packet` projected onto the span of `members`: `c = S⁻¹ ⟨χ_i|ψ_0⟩`
/// (`experimental/aims/note.md`, "A coherent start"), refused if they hold
/// less than `floor` of it.
///
/// `S⁻¹` leaves out the directions of `S` whose eigenvalue is at most `cut`,
/// as [`crate::basis::Propagator::Orthonormal`] will at the first step: near
/// or exact duplicates are no refusal, and `captured` counts nothing that
/// step would drop. With no direction left out a member that is the packet
/// takes the whole of it; with some, the packet's projection is spread over
/// the dependent members.
///
/// More members never hold less while none of their directions is left out;
/// where the cut takes one, `captured` can fall by up to
/// `2 √(cut ‖c‖² (1 − captured))`, `c` the smaller swarm's.
///
/// # Panics
///
/// If there are no members, one has not `packet`'s coordinates, or `cut` is
/// not between 0 and 1, both excluded.
pub fn swarm(
    packet: &Gaussian,
    members: Vec<Gaussian>,
    cut: f64,
    floor: f64,
) -> Result<Swarm, Error> {
    let n = members.len();
    assert!(n > 0, "a swarm needs a member");
    assert!(cut > 0.0 && cut < 1.0, "a cut of {cut:e}");
    let mut s = Matrix::zeros(n);
    for i in 0..n {
        for j in 0..n {
            s[(i, j)] = Pair::new(&members[i], &members[j]).overlap();
        }
    }
    let onto: Vec<_> = members
        .iter()
        .map(|g| Pair::new(g, packet).overlap())
        .collect();
    let spectrum = Spectrum::new(&s);
    // The root applied twice: the inverse formed as one matrix would carry
    // rounding of `1/cut`, not of its root.
    let inverse_root = spectrum.function(|x| if x > cut { 1.0 / x.sqrt() } else { 0.0 });
    let mut amplitudes = inverse_root.apply(&inverse_root.apply(&onto));
    let norm: f64 = amplitudes
        .iter()
        .zip(s.apply(&amplitudes))
        .map(|(c, sc)| (c.conj() * sc).re)
        .sum();
    // A projection's norm is at most 1: what is over it is rounding.
    let captured = norm.min(1.0);
    if norm > 1.0 {
        let scale = 1.0 / norm.sqrt();
        amplitudes.iter_mut().for_each(|c| *c *= scale);
    }
    if captured < floor {
        return Err(Error::Captured { captured, floor });
    }
    Ok(Swarm {
        members,
        amplitudes,
        captured,
        directions: spectrum.count(|x| x > cut),
        cut,
    })
}

/// `coth(ω / 2kT)`, the factor of a mode's thermal Wigner variances over the
/// ground state's: exactly 1 at 0 K and, `tanh` saturating, wherever
/// `ω ≫ kT`.
fn thermal(omega: f64, temperature: f64) -> f64 {
    if temperature == 0.0 {
        return 1.0;
    }
    1.0 / (omega / (2.0 * BOLTZMANN * temperature)).tanh()
}

/// A standard normal deviate, by Box–Muller.
fn normal(rng: &mut ChaCha8Rng) -> f64 {
    let u1 = 1.0 - rng.random::<f64>();
    let u2 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// `x` less its centre of mass, atom by atom.
fn centred(x: &[f64], masses: &[f64]) -> Vec<f64> {
    let total: f64 = masses.iter().sum();
    let mut com = [0.0; 3];
    for (a, m) in masses.iter().enumerate() {
        for c in 0..3 {
            com[c] += m * x[3 * a + c] / total;
        }
    }
    x.iter().enumerate().map(|(i, v)| v - com[i % 3]).collect()
}

/// The inertia tensor of centred positions `r`, row-major 3 × 3.
fn inertia(r: &[f64], masses: &[f64]) -> Vec<f64> {
    let mut t = vec![0.0; 9];
    for (a, m) in masses.iter().enumerate() {
        let x = &r[3 * a..3 * a + 3];
        let rr = dot([x[0], x[1], x[2]], [x[0], x[1], x[2]]);
        for i in 0..3 {
            for j in 0..3 {
                t[i * 3 + j] += m * (if i == j { rr } else { 0.0 } - x[i] * x[j]);
            }
        }
    }
    t
}

/// `Σ_a r_a × p_a`.
fn angular_momentum(r: &[f64], p: &[f64]) -> [f64; 3] {
    let mut j = [0.0; 3];
    for (x, q) in r.chunks(3).zip(p.chunks(3)) {
        let w = cross([x[0], x[1], x[2]], [q[0], q[1], q[2]]);
        for c in 0..3 {
            j[c] += w[c];
        }
    }
    j
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn unit(a: [f64; 3]) -> [f64; 3] {
    let n = dot(a, a).sqrt();
    a.map(|x| x / n)
}

/// A Cartesian axis well away from `axis`.
fn pick_across(axis: [f64; 3]) -> [f64; 3] {
    let k = (0..3)
        .min_by(|&i, &j| axis[i].abs().total_cmp(&axis[j].abs()))
        .unwrap_or(0);
    let mut e = [0.0; 3];
    e[k] = 1.0;
    e
}

/// Columns `p < q` of the row-major n × n `a`, then its rows, turned by the
/// cosine `c` and the sine `s`.
pub(crate) fn rotate(a: &mut [f64], n: usize, (p, q): (usize, usize), (c, s): (f64, f64)) {
    for row in a.chunks_exact_mut(n) {
        let (x, y) = (row[p], row[q]);
        row[p] = c * x - s * y;
        row[q] = s * x + c * y;
    }
    rotate_rows(a, n, (p, q), (c, s));
}

fn rotate_rows(a: &mut [f64], n: usize, (p, q): (usize, usize), (c, s): (f64, f64)) {
    let (above, below) = a.split_at_mut(q * n);
    for (x, y) in above[p * n..(p + 1) * n].iter_mut().zip(&mut below[..n]) {
        (*x, *y) = (c * *x - s * *y, s * *x + c * *y);
    }
}

/// The eigenvalues, ascending, and unit eigenvectors (column `k` of the
/// row-major n × n result, its largest component positive) of the
/// symmetric matrix `a`, by cyclic Jacobi rotations.
pub(crate) fn jacobi(mut a: Vec<f64>, n: usize) -> (Vec<f64>, Vec<f64>) {
    // Row `k` is eigenvector `k` until the end: a rotation of two rows is made on
    // contiguous numbers.
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let scale: f64 = a.iter().map(|x| x * x).sum();
    for _ in 0..100 {
        let off: f64 = (0..n)
            .flat_map(|p| (p + 1..n).map(move |q| (p, q)))
            .map(|(p, q)| a[p * n + q] * a[p * n + q])
            .sum();
        if off <= 1e-32 * scale {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = if theta.abs() > 1e150 {
                    0.5 / theta
                } else {
                    theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                rotate(&mut a, n, (p, q), (c, s));
                rotate_rows(&mut v, n, (p, q), (c, s));
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[i * n + i].total_cmp(&a[j * n + j]));
    let values = order.iter().map(|&k| a[k * n + k]).collect();
    let mut vectors = vec![0.0; n * n];
    for (col, &k) in order.iter().enumerate() {
        let big = (0..n)
            .map(|i| v[k * n + i])
            .fold(0.0_f64, |m, x| if x.abs() > m.abs() { x } else { m });
        let sign = if big < 0.0 { -1.0 } else { 1.0 };
        for i in 0..n {
            vectors[i * n + col] = sign * v[k * n + i];
        }
    }
    (values, vectors)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A seeded random positive-definite 3N × 3N Hessian, `0.5 B Bᵀ / 3N +
    /// 0.05`, B uniform in (−1, 1): not translation or rotation invariant,
    /// which the projection makes irrelevant.
    fn model(symbols: &[&str], masses: &[f64], geometry: Vec<f64>, seed: u64) -> Hessian {
        let d = geometry.len();
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let b: Vec<f64> = (0..d * d).map(|_| rng.random_range(-1.0..1.0)).collect();
        let mut matrix = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                let bb: f64 = (0..d).map(|k| b[i * d + k] * b[j * d + k]).sum();
                matrix[i * d + j] = 0.5 * bb / d as f64 + if i == j { 0.05 } else { 0.0 };
            }
        }
        Hessian {
            symbols: symbols.iter().map(|s| s.to_string()).collect(),
            masses: masses.to_vec(),
            geometry,
            matrix,
        }
    }

    const O: f64 = 29156.945697766;
    const C: f64 = 21868.661757;
    const N: f64 = 25526.042225;
    const H: f64 = 1837.152646;

    /// A bent four-atom molecule, unequal masses.
    fn bent() -> Hessian {
        model(
            &["O", "C", "N", "H"],
            &[O, C, N, H],
            vec![
                0.0, 0.0, 0.0, 2.3, 0.0, 0.1, 3.1, 2.0, -0.4, -1.1, -1.5, 0.7,
            ],
            5187,
        )
    }

    /// The solver's pairs satisfy `A v = λ v`, orthonormally.
    #[test]
    fn jacobi_diagonalizes_a_symmetric_matrix() {
        let n = 9;
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let x = rng.random_range(-1.0..1.0);
                a[i * n + j] = x;
                a[j * n + i] = x;
            }
        }
        let (values, vectors) = jacobi(a.clone(), n);
        for k in 0..n {
            for i in 0..n {
                let av: f64 = (0..n).map(|j| a[i * n + j] * vectors[j * n + k]).sum();
                assert!((av - values[k] * vectors[i * n + k]).abs() < 1e-13);
            }
            for l in 0..n {
                let vv: f64 = (0..n)
                    .map(|i| vectors[i * n + k] * vectors[i * n + l])
                    .sum();
                assert!((vv - if k == l { 1.0 } else { 0.0 }).abs() < 1e-13);
            }
        }
    }

    /// A linear triatomic drops five rigid modes, a bent one six, whatever
    /// the Hessian's own small eigenvalues.
    #[test]
    fn linear_drops_five_bent_drops_six() {
        let line = model(
            &["O", "C", "O"],
            &[O, C, O],
            vec![0.3, -0.2, -2.2, 0.3, -0.2, 0.0, 0.3, -0.2, 2.3],
            1,
        );
        let modes = NormalModes::new(&line).unwrap();
        assert!(modes.is_linear());
        assert_eq!(modes.frequencies().len(), 4);
        let bent = model(
            &["O", "H", "H"],
            &[O, H, H],
            vec![0.0, 0.0, -0.124, 0.0, 1.43, 0.98, 0.0, -1.43, 0.98],
            2,
        );
        let modes = NormalModes::new(&bent).unwrap();
        assert!(!modes.is_linear());
        assert_eq!(modes.frequencies().len(), 3);
    }

    /// A Hessian with a negative direction is refused, naming the mode.
    #[test]
    fn imaginary_mode_is_an_error() {
        let mut h = bent();
        // Lower the softest mode's ω² below zero: H − (ω₀² + ε) M^{½} l lᵀ M^{½}.
        let modes = NormalModes::new(&h).unwrap();
        let w0 = modes.frequencies()[0];
        let l = modes.mode(0);
        let d = h.geometry.len();
        for i in 0..d {
            for j in 0..d {
                let s = (h.masses[i / 3] * h.masses[j / 3]).sqrt();
                h.matrix[i * d + j] -= 2.0 * w0 * w0 * s * l[i] * l[j];
            }
        }
        let e = NormalModes::new(&h).unwrap_err();
        assert!(matches!(e, Error::Imaginary { mode: 0, omega_squared } if omega_squared < 0.0));
        assert!(e.to_string().contains("normal mode 0"));
    }

    /// The acceptance run: 20000 samples of a seeded random positive-definite
    /// Hessian at unequal masses. Each mode's position and momentum variance
    /// is within 5 standard errors of `1/(2ω)` and `ω/2`, the standard error
    /// of a variance σ² over n normal draws being `σ² √(2/(n − 1))`; each
    /// cross-mode covariance (of q, p and q with p, in units of the two
    /// σs) within 5 of its standard error `1/√n` of zero. Every sample has
    /// net linear and angular momentum under 1e-10.
    #[test]
    fn wigner_sample_has_the_harmonic_moments() {
        let h = bent();
        let modes = NormalModes::new(&h).unwrap();
        let w = modes.frequencies().to_vec();
        let k = w.len();
        assert_eq!(k, 6);
        let d = h.geometry.len();
        let l: Vec<Vec<f64>> = (0..k).map(|j| modes.mode(j)).collect();
        let n = 20000;
        // Per sample: q_j / σ_q and p_j / σ_p, 2k standardized values.
        let mut z = vec![vec![0.0; 2 * k]; n];
        for (s, row) in z.iter_mut().enumerate() {
            let sample = modes.sample(42, s as u64);
            let x = &sample.positions;
            let p = &sample.momenta;
            for c in 0..3 {
                let net: f64 = (0..h.masses.len()).map(|a| p[3 * a + c]).sum();
                assert!(net.abs() < 1e-10, "linear momentum {net:e}");
            }
            let j = angular_momentum(&centred(x, &h.masses), p);
            assert!(j.iter().all(|c| c.abs() < 1e-10), "angular momentum {j:?}");
            for m in 0..k {
                let mut q = 0.0;
                let mut pq = 0.0;
                for i in 0..d {
                    let sm = h.masses[i / 3].sqrt();
                    q += l[m][i] * sm * (x[i] - h.geometry[i]);
                    pq += l[m][i] * p[i] / sm;
                }
                row[m] = q * (2.0 * w[m]).sqrt();
                row[k + m] = pq / (w[m] / 2.0).sqrt();
            }
        }
        let nf = n as f64;
        let mean: Vec<f64> = (0..2 * k)
            .map(|a| z.iter().map(|r| r[a]).sum::<f64>() / nf)
            .collect();
        let cov = |a: usize, b: usize| {
            z.iter()
                .map(|r| (r[a] - mean[a]) * (r[b] - mean[b]))
                .sum::<f64>()
                / (nf - 1.0)
        };
        let variance_bound = 5.0 * (2.0 / (nf - 1.0)).sqrt();
        let covariance_bound = 5.0 / nf.sqrt();
        for a in 0..2 * k {
            let v = cov(a, a);
            assert!(
                (v - 1.0).abs() < variance_bound,
                "variance {a}: {v} against 1 ± {variance_bound}"
            );
            for b in a + 1..2 * k {
                let c = cov(a, b);
                assert!(
                    c.abs() < covariance_bound,
                    "covariance {a},{b}: {c} against 0 ± {covariance_bound}"
                );
            }
        }
    }

    /// `sample`'s normal coordinates and momenta, `(q_k, p_k)` per mode.
    fn normal_coordinates(h: &Hessian, modes: &NormalModes, sample: &Sample) -> Vec<(f64, f64)> {
        (0..modes.frequencies().len())
            .map(|k| {
                let l = modes.mode(k);
                let (mut q, mut p) = (0.0, 0.0);
                for (i, l) in l.iter().enumerate() {
                    let s = h.masses[i / 3].sqrt();
                    q += l * s * (sample.positions[i] - h.geometry[i]);
                    p += l * sample.momenta[i] / s;
                }
                (q, p)
            })
            .collect()
    }

    /// #6216's acceptance: 20000 draws at 300 K, each mode's variances within
    /// 5 standard errors (`σ² √(2/(n − 1))`) of `coth(ω/2kT) / 2ω` and
    /// `(ω/2) coth(ω/2kT)`, the closed form written with exponentials here.
    /// The three softest modes' `coth` is over 5 standard errors above 1, so
    /// a 0 K sample would fail.
    #[test]
    fn thermal_sample_has_the_closed_form_s_variances() {
        let h = bent();
        let modes = NormalModes::new(&h).unwrap().at_temperature(300.0);
        let n = 20000;
        let draws: Vec<Vec<(f64, f64)>> = (0..n)
            .map(|s| normal_coordinates(&h, &modes, &modes.sample(6216, s)))
            .collect();
        let nf = n as f64;
        let bound = 5.0 * (2.0 / (nf - 1.0)).sqrt();
        let variance = |x: &dyn Fn(&(f64, f64)) -> f64, k: usize| {
            let mean = draws.iter().map(|d| x(&d[k])).sum::<f64>() / nf;
            draws.iter().map(|d| (x(&d[k]) - mean).powi(2)).sum::<f64>() / (nf - 1.0)
        };
        for (k, w) in modes.frequencies().iter().enumerate() {
            let boltzmann = (-w / (3.166_811_563e-6 * 300.0)).exp();
            let coth = (1.0 + boltzmann) / (1.0 - boltzmann);
            assert!(k > 2 || coth > 1.0 + bound, "mode {k}: coth {coth}");
            let q = variance(&|d| d.0, k) / (coth / (2.0 * w));
            let p = variance(&|d| d.1, k) / (w / 2.0 * coth);
            println!("mode {k}: coth {coth:.4}, variances over closed form {q:.5} {p:.5}");
            assert!((q - 1.0).abs() < bound, "mode {k}: q {q} ± {bound}");
            assert!((p - 1.0).abs() < bound, "mode {k}: p {p} ± {bound}");
        }
    }

    /// At 0 K the factor is 1, so a sample is the ground state's to the bit;
    /// it is 1 too where `ω/2kT` is large or overflows, at least 1 and
    /// finite between, and `σ_q²` meets its classical limit `kT/ω²` within the
    /// next term of its expansion, `1/(12 kT)`.
    #[test]
    fn thermal_factor_has_both_limits() {
        let ground = NormalModes::new(&bent()).unwrap();
        for zero in [0.0, -0.0, 1e-3, f64::from_bits(1)] {
            let cold = ground.clone().at_temperature(zero);
            assert_eq!(cold.sample(42, 5), ground.sample(42, 5));
        }
        for w in [1e-12, 1e-3, 0.02, 10.0] {
            for t in [f64::from_bits(1), 1e-300, 1e-3, 300.0, 1e200] {
                let c = thermal(w, t);
                assert!(c.is_finite() && c >= 1.0, "ω {w:e}, T {t:e}: {c:e}");
            }
        }
        for (w, t) in [(1e-4, 300.0), (1e-3, 3e3), (0.02, 1e5)] {
            let kt = BOLTZMANN * t;
            let over = thermal(w, t) / (2.0 * w) - kt / (w * w);
            let next = 1.0 / (12.0 * kt);
            println!(
                "ω {w:e}, T {t:e}: σ_q² − kT/ω² is {:.6} of 1/12kT",
                over / next
            );
            assert!(over > 0.0 && over < next, "ω {w:e}, T {t:e}: {over:e}");
        }
    }

    /// A frozen mode stays at its minimum, exactly in position and in
    /// momentum up to the rotation's removal, the others' positions as with
    /// none frozen; all frozen is the reference at rest; a mode past the
    /// count is refused by name.
    #[test]
    fn frozen_modes_stay_at_their_minimum() {
        let h = bent();
        let modes = NormalModes::new(&h).unwrap().at_temperature(300.0);
        let some = modes.clone().frozen(&[0, 4]).unwrap();
        let free = normal_coordinates(&h, &modes, &modes.sample(1, 0));
        let held = normal_coordinates(&h, &some, &some.sample(1, 0));
        for (k, w) in modes.frequencies().iter().enumerate() {
            let q = if k == 0 || k == 4 { 0.0 } else { free[k].0 };
            assert!((held[k].0 - q).abs() < 1e-12, "mode {k}: {}", held[k].0);
            if q == 0.0 {
                // Second order in the displacement: far under σ_p.
                let p = held[k].1 / (w / 2.0).sqrt();
                assert!(p.abs() < 0.1, "mode {k}: p {p} σ_p");
            }
        }
        let rest = modes.clone().frozen(&[0, 1, 2, 3, 4, 5]).unwrap();
        let s = rest.sample(1, 0);
        assert_eq!(s.positions, h.geometry);
        assert!(s.momenta.iter().all(|p| *p == 0.0));
        let e = modes.frozen(&[2, 6]).unwrap_err();
        assert_eq!(e, Error::NoMode { mode: 6, modes: 6 });
        assert!(e.to_string().contains("no normal mode 6"));
    }

    /// The seed and index alone fix a sample, and different indices differ.
    #[test]
    fn sample_depends_on_seed_and_index_alone() {
        let modes = NormalModes::new(&bent()).unwrap();
        let a = modes.sample(7, 3);
        let _ = modes.sample(7, 2);
        assert_eq!(modes.sample(7, 3), a);
        assert_ne!(modes.sample(7, 4), a);
        assert_ne!(modes.sample(8, 3), a);
    }

    /// The default table is the cited one; an override and an addition
    /// take; an element with no width is refused by name; every TBF gets
    /// the same per-coordinate widths.
    #[test]
    fn widths_table_and_override() {
        let mut widths = Widths::default();
        assert_eq!(widths.of("H"), Some(4.7));
        assert_eq!(widths.of("C"), Some(22.7));
        assert_eq!(widths.of("N"), Some(19.0));
        assert_eq!(widths.of("O"), Some(12.2));
        let symbols: Vec<String> = ["O", "H", "S"].map(String::from).to_vec();
        assert_eq!(
            widths.per_coordinate(&symbols),
            Err(Error::UnknownElement("S".into()))
        );
        widths.set("H", 6.0);
        widths.set("S", 16.7);
        let per = widths.per_coordinate(&symbols).unwrap();
        assert_eq!(per, vec![12.2, 12.2, 12.2, 6.0, 6.0, 6.0, 16.7, 16.7, 16.7]);
        let modes = NormalModes::new(&model(
            &["O", "H", "S"],
            &[O, H, 58000.0],
            vec![0.0, 0.0, 0.0, 1.8, 0.0, 0.0, -0.5, 2.6, 0.0],
            3,
        ))
        .unwrap();
        let g = modes.sample(1, 0).gaussian(&per);
        assert_eq!(g.width, per);
        assert_eq!(modes.sample(1, 1).gaussian(&per).width, per);
    }

    fn packet(d: usize) -> Gaussian {
        Gaussian::new(
            (0..d).map(|k| -4.0 + k as f64).collect(),
            (0..d).map(|k| 20.0 - 7.0 * k as f64).collect(),
            0.3,
            (0..d).map(|k| 0.5 + 0.7 * k as f64).collect(),
        )
    }

    /// Swarms of 1 to 15 members in one and two coordinates: lattices from
    /// strongly overlapping to the complete one's spacing (`√π`), and 5
    /// seeded draws at three scales.
    fn growing(cut: f64) -> Vec<(Gaussian, Vec<Swarm>)> {
        let mut out = vec![];
        for d in [1, 2] {
            let p = packet(d);
            let lattices = [0.3, 0.7, 1.0, 1.77].map(|spacing| Placement::Lattice { spacing });
            let draws = (0..15).map(|k| Placement::Wigner {
                seed: 6222,
                index: k,
                scale: [0.3, 1.0, 1.5][k as usize % 3],
            });
            for placement in lattices.into_iter().chain(draws) {
                let all = placement.members(&p, 15);
                let grown = (1..=15)
                    .map(|n| {
                        assert_eq!(placement.members(&p, n), all[..n]);
                        swarm(&p, all[..n].to_vec(), cut, 0.0).unwrap()
                    })
                    .collect();
                out.push((p.clone(), grown));
            }
        }
        out
    }

    /// `Σ_ij c_i* c_j S_ij f(i, j)`'s real part.
    fn mean(s: &Swarm, f: impl Fn(&Pair) -> Complex64) -> f64 {
        let mut sum = Complex64::new(0.0, 0.0);
        for (a, x) in s.amplitudes.iter().zip(&s.members) {
            for (b, y) in s.amplitudes.iter().zip(&s.members) {
                let pair = Pair::new(x, y);
                sum += a.conj() * b * pair.overlap() * f(&pair);
            }
        }
        sum.re
    }

    /// `(Σ|c_i|)²`: `ε` times this is the rounding of `c†Sc`.
    fn size(s: &Swarm) -> f64 {
        s.amplitudes.iter().map(|c| c.norm()).sum::<f64>().powi(2)
    }

    /// The captured fraction is the amplitudes' own `c†Sc` to its rounding
    /// (80 of phase in an overlap's exponent, 1e-14 of [`size`]) and never
    /// over 1. It does not fall as members are added while the cut takes no
    /// direction, within the issue's 1e-12 at a cut of 1e-6, and where it
    /// takes one by no more than [`swarm`]'s bound, which some do.
    #[test]
    fn the_captured_fraction_is_the_amplitudes_norm() {
        for cut in [1e-6, 1e-4] {
            let (mut falls, mut largest) = (0, 0.0_f64);
            for (_, grown) in growing(cut) {
                for (k, s) in grown.iter().enumerate() {
                    let norm = mean(s, |_| Complex64::new(1.0, 0.0));
                    assert!(
                        (norm - s.captured).abs() <= 1e-14 * size(s),
                        "{norm}: {s:?}"
                    );
                    assert!(s.captured <= 1.0);
                    let Some(before) = k.checked_sub(1).map(|k| &grown[k]) else {
                        continue;
                    };
                    let fall = before.captured - s.captured;
                    if s.directions == s.members.len() {
                        assert!(fall <= 1e-12, "{fall:e}");
                    } else {
                        let c2: f64 = before.amplitudes.iter().map(|c| c.norm_sqr()).sum();
                        let bound = 2.0 * (cut * c2 * (1.0 - s.captured)).sqrt();
                        assert!(fall <= bound + 1e-12, "{fall:e} over {bound:e}");
                        falls += usize::from(fall > 1e-12);
                        largest = largest.max(fall);
                    }
                }
            }
            println!("cut {cut:e}: {falls} falls, the largest {largest:e}");
            assert!(falls > 0);
        }
    }

    /// The means of position and momentum over the swarm, divided by its
    /// norm `f`, lie within `√(1 − f) (Δ' + √f Δ)` of the packet's, `Δ` the
    /// packet's spread and `Δ'` the swarm's about the packet's mean
    /// (`note.md`, "A coherent start"), and from `f` = 0.97 up within the
    /// issue's `2 √(1 − f) Δ`.
    #[test]
    fn a_swarm_s_means_approach_the_packet_s() {
        let (mut close, mut under) = (0, 0.0_f64);
        for (p, grown) in growing(1e-6) {
            for s in &grown {
                let (f, root) = (s.captured, (1.0 - s.captured).sqrt());
                for k in 0..p.dim() {
                    let (a, r0, p0) = (p.width[k], p.centre[k], p.momentum[k]);
                    let r = |x: &Pair| x.position()[k] / x.overlap() - r0;
                    let q = |x: &Pair| {
                        -Complex64::i() * x.gradient()[k] / x.overlap() - Complex64::new(p0, 0.0)
                    };
                    for (off, square, spread) in [
                        (
                            mean(s, r),
                            mean(s, |x| r(x).powi(2) + 0.25 / a),
                            0.5 / a.sqrt(),
                        ),
                        (mean(s, q), mean(s, |x| q(x).powi(2) + a), a.sqrt()),
                    ] {
                        let off = (off / f).abs();
                        // The rounding of the sum, its terms up to 30 of the mean.
                        let noise = 3e-13 * size(s);
                        let bound = root * ((square / f).sqrt() + f.sqrt() * spread);
                        assert!(off <= bound + noise, "{off:e} over {bound:e} at f = {f}");
                        if f >= 0.97 {
                            assert!(off <= 2.0 * root * spread + noise, "{off:e} at f = {f}");
                            close += 1;
                        } else if off > 2.0 * root * spread {
                            under = under.max(f);
                        }
                    }
                }
            }
        }
        println!("{close} means at f >= 0.97; 2 √(1 − f) Δ last passed at f = {under}");
        assert!(close > 100);
    }

    /// A swarm holding the packet, wherever in it, puts the whole packet on
    /// that member within the issue's 1e-10, and one holding it twice
    /// shares it between the two and drops their difference. One that holds
    /// under the floor is refused with what it holds.
    #[test]
    fn a_swarm_holding_the_packet_is_the_packet() {
        let p = packet(2);
        let draws = |n| {
            Placement::Wigner {
                seed: 6223,
                index: 0,
                scale: 1.0,
            }
            .members(&p, n)
        };
        for at in 0..8 {
            let mut members = draws(7);
            members.insert(at, p.clone());
            let s = swarm(&p, members, 1e-8, 1.0 - 1e-10).unwrap();
            assert_eq!(s.directions, 8);
            for (k, c) in s.amplitudes.iter().enumerate() {
                let expected = f64::from(k == at);
                assert!((c - expected).norm() <= 1e-10, "{k}: {c}");
            }
        }
        let mut twice = draws(3);
        twice.extend([p.clone(), p.clone()]);
        let s = swarm(&p, twice, 1e-8, 1.0 - 1e-10).unwrap();
        assert_eq!(s.directions, 4);
        for (c, expected) in s.amplitudes.iter().zip([0.0, 0.0, 0.0, 0.5, 0.5]) {
            assert!((c - expected).norm() <= 1e-10, "{c}");
        }
        let held = swarm(&p, draws(1), 1e-8, 0.0).unwrap().captured;
        assert_eq!(
            swarm(&p, draws(1), 1e-8, 0.999),
            Err(Error::Captured {
                captured: held,
                floor: 0.999
            })
        );
    }

    /// The lattice's first points, by shells: the packet, one step in
    /// position and in momentum, the corners, two steps; its neighbours
    /// overlap by `exp(−spacing²/2)`.
    #[test]
    fn the_lattice_grows_by_shells() {
        let p = packet(1);
        let a = p.width[0].sqrt();
        let members = Placement::Lattice { spacing: 0.8 }.members(&p, 13);
        let steps: Vec<_> = members
            .iter()
            .map(|g| {
                let x = (g.centre[0] - p.centre[0]) * a / 0.8;
                let y = (g.momentum[0] - p.momentum[0]) / (1.6 * a);
                (x.round() as i64, y.round() as i64)
            })
            .collect();
        let shells = [
            vec![(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)],
            vec![(1, 1), (1, -1), (-1, 1), (-1, -1)],
            vec![(2, 0), (-2, 0), (0, 2), (0, -2)],
        ]
        .concat();
        assert_eq!(steps, shells);
        for g in &members[1..5] {
            let s = Pair::new(&p, g).overlap().norm();
            assert!((s - (-0.32_f64).exp()).abs() <= 1e-14, "{s}");
        }
    }
}
