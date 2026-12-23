//! The numerically exact reference: a two-component wavepacket on a grid,
//! propagated by the Strang split operator in the model's diabatic basis.
//!
//! One step of length `dt` is half a kinetic step in momentum space, the 2×2
//! potential step `exp(−i W(r) dt)` in closed form at each grid point, and half
//! a kinetic step (Feit, Fleck & Steiger 1982). The FFTs are `rustfft`'s. The
//! grid is periodic: [`Axis`] holds `n` points `min + j·dx`, `dx = (max − min)/n`,
//! and a run whose packet puts more than [`EDGE_POPULATION`] in the outer
//! [`EDGE_FRACTION`] of any axis is refused, since a wrapped packet is a wrong
//! reference.
//!
//! The initial state is a Gaussian on one adiabatic state (`note.md` §1's `χ`
//! with `γ = 0`) times that state's eigenvector, its sign aligned at every point
//! with the eigenvector at the packet's centre. A real adiabatic state cannot be
//! smooth all the way round the cone's intersection; the aligned one jumps on the
//! ray from the intersection pointing away from the centre, where a packet whose
//! centre is d from the intersection has a density below `exp(−2α d²)`.
//!
//! Points are stored row-major: in 2D the index of `(x_i, y_j)` is `i·n_y + j`.

use std::fmt;
use std::sync::Arc;

use num_complex::Complex64;
use rustfft::{Fft, FftPlanner};

use crate::model::{Diabatic, Mat2, diagonalize};

/// The outer fraction of each axis, at either end, that the packet must stay out of.
pub const EDGE_FRACTION: f64 = 0.05;

/// The most population allowed in the outer [`EDGE_FRACTION`] of the grid.
pub const EDGE_POPULATION: f64 = 1e-8;

/// One periodic grid axis: `n` points `min + j·(max − min)/n`, `j = 0 … n−1`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Axis {
    /// The first point.
    pub min: f64,
    /// One spacing past the last point (the period's end).
    pub max: f64,
    /// The number of points.
    pub n: usize,
}

impl Axis {
    /// The spacing `(max − min)/n`.
    pub fn spacing(&self) -> f64 {
        (self.max - self.min) / self.n as f64
    }

    /// Point `j`.
    pub fn point(&self, j: usize) -> f64 {
        self.min + j as f64 * self.spacing()
    }

    /// The angular wavenumber of FFT index `j`: `2π/L · j` below `n/2`, `2π/L · (j − n)` from it.
    fn wavenumber(&self, j: usize) -> f64 {
        let l = self.max - self.min;
        let j = if j < self.n / 2 {
            j as f64
        } else {
            j as f64 - self.n as f64
        };
        2.0 * std::f64::consts::PI / l * j
    }
}

/// The initial wavepacket: a Gaussian of `note.md` §1 on one adiabatic state.
#[derive(Clone, Debug, PartialEq)]
pub struct Packet {
    /// The adiabatic state, 0 (lower) or 1 (upper).
    pub state: usize,
    /// The centre, one entry per coordinate.
    pub centre: Vec<f64>,
    /// The mean momentum, one entry per coordinate.
    pub momentum: Vec<f64>,
    /// The width `α` of `exp(−α (r − R)²)`, one entry per coordinate; the
    /// density's standard deviation is `1/(2√α)`.
    pub alpha: Vec<f64>,
}

/// What the grid reports at one time. Every expectation is over both components.
#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    /// The time.
    pub time: f64,
    /// `⟨ψ|ψ⟩`.
    pub norm: f64,
    /// `⟨ψ|T + W|ψ⟩` of the grid Hamiltonian.
    pub energy: f64,
    /// `⟨ψ|p_k²/2m|ψ⟩`, one entry per coordinate.
    pub kinetic: Vec<f64>,
    /// The adiabatic populations, `Σ_r |c_I(r)ᵀ ψ(r)|² dV`, lower first.
    pub adiabatic: [f64; 2],
    /// The diabatic populations, `Σ_r |ψ_c(r)|² dV`.
    pub diabatic: [f64; 2],
    /// `⟨r_k⟩ / ⟨ψ|ψ⟩`.
    pub mean: Vec<f64>,
    /// `⟨r_k²⟩ / ⟨ψ|ψ⟩ − mean_k²`.
    pub variance: Vec<f64>,
}

/// Why a grid run was refused.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// The grid's dimension is not the model's, or not 1 or 2.
    Dimension { model: usize, grid: usize },
    /// An axis with fewer than 4 points, or bounds that are not finite with `max > min`.
    Axis { axis: usize },
    /// The packet's state is not 0 or 1, a vector has the wrong length, or a width is not positive.
    Packet,
    /// The time step is not positive and finite.
    Step { dt: f64 },
    /// A requested time is before the current one, or not a whole number of steps after it.
    Time { time: f64, now: f64, dt: f64 },
    /// The packet reached the grid's edge.
    Edge { time: f64, population: f64 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Dimension { model, grid } => {
                write!(f, "grid has {grid} axes, the model {model} coordinates")
            }
            Error::Axis { axis } => write!(f, "axis {axis} has under 4 points or bad bounds"),
            Error::Packet => write!(f, "packet state, lengths or widths are invalid"),
            Error::Step { dt } => write!(f, "time step {dt} is not positive and finite"),
            Error::Time { time, now, dt } => write!(
                f,
                "time {time} is not a whole number of steps of {dt} at or after {now}"
            ),
            Error::Edge { time, population } => write!(
                f,
                "population {population:e} in the grid's outer edge at t = {time}"
            ),
        }
    }
}

impl std::error::Error for Error {}

/// The FFT plans of one axis, forward and inverse.
struct Plans {
    forward: Arc<dyn Fft<f64>>,
    inverse: Arc<dyn Fft<f64>>,
}

/// A two-component wavepacket on a 1D or 2D grid, stepped by the Strang split operator.
pub struct Wavepacket {
    axes: Vec<Axis>,
    mass: f64,
    dt: f64,
    time: f64,
    /// The volume element `Π dx_k`.
    dv: f64,
    /// The diabatic components, row-major.
    psi: [Vec<Complex64>; 2],
    /// `W(r)` at each point.
    w: Vec<Mat2>,
    /// The model's eigenvectors at each point, `v[component][state]`.
    vectors: Vec<Mat2>,
    /// `p_k²` at each FFT index, one vector per axis (the full product grid's are sums).
    wavenumber2: Vec<Vec<f64>>,
    /// `exp(−i k² dt / 4m)` at each FFT index of the full grid: half a kinetic step.
    half_kinetic: Vec<Complex64>,
    /// `exp(−i W dt)` at each point, `[u00, u01, u11]` (symmetric).
    potential: Vec<[Complex64; 3]>,
    /// The indices of the points in the outer edge.
    edge: Vec<usize>,
    plans: Vec<Plans>,
    scratch: Vec<Complex64>,
    transpose: Vec<Complex64>,
}

impl Wavepacket {
    /// `packet` on `axes`, under `model`, to be stepped by `dt`. Refused if the
    /// initial packet already reaches the edge.
    pub fn new<M: Diabatic>(
        model: &M,
        axes: &[Axis],
        packet: &Packet,
        dt: f64,
    ) -> Result<Wavepacket, Error> {
        let dim = axes.len();
        if dim != model.dim() || !(1..=2).contains(&dim) {
            return Err(Error::Dimension {
                model: model.dim(),
                grid: dim,
            });
        }
        for (k, a) in axes.iter().enumerate() {
            let spans = a.min.is_finite() && a.max.is_finite() && a.max > a.min;
            if a.n < 4 || !spans {
                return Err(Error::Axis { axis: k });
            }
        }
        if packet.state > 1
            || packet.centre.len() != dim
            || packet.momentum.len() != dim
            || packet.alpha.len() != dim
            || !packet.alpha.iter().all(|&a| a.is_finite() && a > 0.0)
        {
            return Err(Error::Packet);
        }
        if !(dt > 0.0 && dt.is_finite()) {
            return Err(Error::Step { dt });
        }

        let mass = model.mass();
        let points: usize = axes.iter().map(|a| a.n).product();
        let dv: f64 = axes.iter().map(Axis::spacing).product();
        let coordinates = |index: usize| -> Vec<f64> {
            match axes {
                [a] => vec![a.point(index)],
                [a, b] => vec![a.point(index / b.n), b.point(index % b.n)],
                _ => unreachable!("dimension checked above"),
            }
        };

        let mut w = Vec::with_capacity(points);
        let mut vectors = Vec::with_capacity(points);
        for index in 0..points {
            let wr = model.w(&coordinates(index));
            vectors.push(diagonalize(&wr).1);
            w.push(wr);
        }

        // The initial state: the Gaussian times the aligned eigenvector of `state`.
        let s = packet.state;
        let centre_vector = diagonalize(&model.w(&packet.centre)).1;
        let mut psi = [
            vec![Complex64::new(0.0, 0.0); points],
            vec![Complex64::new(0.0, 0.0); points],
        ];
        for index in 0..points {
            let r = coordinates(index);
            let mut exponent = Complex64::new(0.0, 0.0);
            for (k, rk) in r.iter().enumerate() {
                let u = rk - packet.centre[k];
                exponent += Complex64::new(-packet.alpha[k] * u * u, packet.momentum[k] * u);
            }
            let g = exponent.exp();
            let v = &vectors[index];
            let dot = v[0][s] * centre_vector[0][s] + v[1][s] * centre_vector[1][s];
            let sign = if dot < 0.0 { -1.0 } else { 1.0 };
            psi[0][index] = g * (sign * v[0][s]);
            psi[1][index] = g * (sign * v[1][s]);
        }
        let norm: f64 = psi.iter().flatten().map(Complex64::norm_sqr).sum::<f64>() * dv;
        let scale = 1.0 / norm.sqrt();
        for c in psi.iter_mut().flatten() {
            *c *= scale;
        }

        let wavenumber2: Vec<Vec<f64>> = axes
            .iter()
            .map(|a| {
                (0..a.n)
                    .map(|j| {
                        let k = a.wavenumber(j);
                        k * k
                    })
                    .collect()
            })
            .collect();
        let half_kinetic = (0..points)
            .map(|index| {
                let k2: f64 = match &wavenumber2[..] {
                    [a] => a[index],
                    [a, b] => a[index / b.len()] + b[index % b.len()],
                    _ => unreachable!("dimension checked above"),
                };
                Complex64::new(0.0, -k2 * dt / (4.0 * mass)).exp()
            })
            .collect();
        let potential = w.iter().map(|wr| potential_step(wr, dt)).collect();

        let mut edge = Vec::new();
        let band = |a: &Axis, j: usize| {
            let nb = (EDGE_FRACTION * a.n as f64).ceil() as usize;
            j < nb || j >= a.n - nb
        };
        for index in 0..points {
            let outer = match axes {
                [a] => band(a, index),
                [a, b] => band(a, index / b.n) || band(b, index % b.n),
                _ => unreachable!("dimension checked above"),
            };
            if outer {
                edge.push(index);
            }
        }

        let mut planner = FftPlanner::new();
        let plans: Vec<Plans> = axes
            .iter()
            .map(|a| Plans {
                forward: planner.plan_fft_forward(a.n),
                inverse: planner.plan_fft_inverse(a.n),
            })
            .collect();
        let scratch_len = plans
            .iter()
            .flat_map(|p| {
                [
                    p.forward.get_inplace_scratch_len(),
                    p.inverse.get_inplace_scratch_len(),
                ]
            })
            .max()
            .unwrap_or(0);

        let packet = Wavepacket {
            axes: axes.to_vec(),
            mass,
            dt,
            time: 0.0,
            dv,
            psi,
            w,
            vectors,
            wavenumber2,
            half_kinetic,
            potential,
            edge,
            plans,
            scratch: vec![Complex64::new(0.0, 0.0); scratch_len],
            transpose: if dim == 2 {
                vec![Complex64::new(0.0, 0.0); points]
            } else {
                Vec::new()
            },
        };
        packet.check_edge()?;
        Ok(packet)
    }

    /// The current time; it starts at 0.
    pub fn time(&self) -> f64 {
        self.time
    }

    /// The grid's axes.
    pub fn axes(&self) -> &[Axis] {
        &self.axes
    }

    /// The coordinates of point `index` (row-major).
    pub fn point(&self, index: usize) -> Vec<f64> {
        match &self.axes[..] {
            [a] => vec![a.point(index)],
            [a, b] => vec![a.point(index / b.n), b.point(index % b.n)],
            _ => unreachable!("dimension checked at construction"),
        }
    }

    /// The diabatic components at each point, row-major.
    pub fn components(&self) -> &[Vec<Complex64>; 2] {
        &self.psi
    }

    /// One Strang step, `T/2 · V · T/2`; refused if the packet then reaches the edge.
    pub fn step(&mut self) -> Result<(), Error> {
        self.kinetic_half();
        for (index, u) in self.potential.iter().enumerate() {
            let (a, b) = (self.psi[0][index], self.psi[1][index]);
            self.psi[0][index] = u[0] * a + u[1] * b;
            self.psi[1][index] = u[1] * a + u[2] * b;
        }
        self.kinetic_half();
        self.time += self.dt;
        self.check_edge()
    }

    /// Steps to `time`, which must be a whole number of steps at or after the current time.
    pub fn run_to(&mut self, time: f64) -> Result<(), Error> {
        let span = (time - self.time) / self.dt;
        let steps = span.round();
        if !steps.is_finite() || steps < 0.0 || (span - steps).abs() > 1e-9 * span.abs().max(1.0) {
            return Err(Error::Time {
                time,
                now: self.time,
                dt: self.dt,
            });
        }
        let start = self.time;
        for n in 1..=steps as usize {
            self.step()?;
            // Times as multiples of dt from the start, so a long run does not drift.
            self.time = start + n as f64 * self.dt;
        }
        Ok(())
    }

    /// The observables at the current time.
    pub fn observe(&mut self) -> Snapshot {
        let dim = self.axes.len();
        let points = self.w.len();
        let mut diabatic = [0.0; 2];
        let mut adiabatic = [0.0; 2];
        let mut potential = 0.0;
        let mut first = vec![0.0; dim];
        let mut second = vec![0.0; dim];
        for index in 0..points {
            let (a, b) = (self.psi[0][index], self.psi[1][index]);
            let (pa, pb) = (a.norm_sqr(), b.norm_sqr());
            diabatic[0] += pa;
            diabatic[1] += pb;
            let v = &self.vectors[index];
            for (state, pop) in adiabatic.iter_mut().enumerate() {
                *pop += (a * v[0][state] + b * v[1][state]).norm_sqr();
            }
            let w = &self.w[index];
            potential += w[0][0] * pa + w[1][1] * pb + 2.0 * w[0][1] * (a.conj() * b).re;
            let r = self.point(index);
            for k in 0..dim {
                first[k] += r[k] * (pa + pb);
                second[k] += r[k] * r[k] * (pa + pb);
            }
        }
        let norm = (diabatic[0] + diabatic[1]) * self.dv;

        // ⟨p_k²⟩ by Parseval: Σ_r |ψ|² dV = (dV/N) Σ_k |ψ̃|².
        let mut kinetic = vec![0.0; dim];
        for c in 0..2 {
            let mut buffer = self.psi[c].clone();
            self.fft(&mut buffer, false);
            for (index, z) in buffer.iter().enumerate() {
                let p = z.norm_sqr();
                match &self.wavenumber2[..] {
                    [a] => kinetic[0] += a[index] * p,
                    [a, b] => {
                        kinetic[0] += a[index / b.len()] * p;
                        kinetic[1] += b[index % b.len()] * p;
                    }
                    _ => unreachable!("dimension checked at construction"),
                }
            }
        }
        let fft_scale = self.dv / points as f64 / (2.0 * self.mass);
        for t in &mut kinetic {
            *t *= fft_scale;
        }

        let mean: Vec<f64> = first.iter().map(|f| f * self.dv / norm).collect();
        let variance = second
            .iter()
            .zip(&mean)
            .map(|(s, m)| s * self.dv / norm - m * m)
            .collect();
        Snapshot {
            time: self.time,
            norm,
            energy: kinetic.iter().sum::<f64>() + potential * self.dv,
            kinetic,
            adiabatic: adiabatic.map(|p| p * self.dv),
            diabatic: diabatic.map(|p| p * self.dv),
            mean,
            variance,
        }
    }

    /// The density on adiabatic `state` at each point, `|c_I(r)ᵀ ψ(r)|²`, row-major.
    pub fn adiabatic_density(&self, state: usize) -> Vec<f64> {
        self.vectors
            .iter()
            .enumerate()
            .map(|(index, v)| {
                (self.psi[0][index] * v[0][state] + self.psi[1][index] * v[1][state]).norm_sqr()
            })
            .collect()
    }

    fn check_edge(&self) -> Result<(), Error> {
        let population: f64 = self
            .edge
            .iter()
            .map(|&i| self.psi[0][i].norm_sqr() + self.psi[1][i].norm_sqr())
            .sum::<f64>()
            * self.dv;
        if population > EDGE_POPULATION {
            Err(Error::Edge {
                time: self.time,
                population,
            })
        } else {
            Ok(())
        }
    }

    fn kinetic_half(&mut self) {
        let points = self.w.len() as f64;
        for c in 0..2 {
            let mut buffer = std::mem::take(&mut self.psi[c]);
            self.fft(&mut buffer, false);
            for (z, f) in buffer.iter_mut().zip(&self.half_kinetic) {
                *z *= f;
            }
            self.fft(&mut buffer, true);
            for z in &mut buffer {
                *z /= points;
            }
            self.psi[c] = buffer;
        }
    }

    /// The unnormalized FFT over every axis, in place.
    fn fft(&mut self, buffer: &mut [Complex64], inverse: bool) {
        let pick = |p: &Plans| {
            if inverse {
                Arc::clone(&p.inverse)
            } else {
                Arc::clone(&p.forward)
            }
        };
        match &self.axes[..] {
            [_] => pick(&self.plans[0]).process_with_scratch(buffer, &mut self.scratch),
            [a, b] => {
                // Rows (y, contiguous), then columns (x) through a transpose.
                pick(&self.plans[1]).process_with_scratch(buffer, &mut self.scratch);
                let (nx, ny) = (a.n, b.n);
                for i in 0..nx {
                    for j in 0..ny {
                        self.transpose[j * nx + i] = buffer[i * ny + j];
                    }
                }
                pick(&self.plans[0]).process_with_scratch(&mut self.transpose, &mut self.scratch);
                for i in 0..nx {
                    for j in 0..ny {
                        buffer[i * ny + j] = self.transpose[j * nx + i];
                    }
                }
            }
            _ => unreachable!("dimension checked at construction"),
        }
    }
}

/// `exp(−i W dt)` of a real symmetric 2×2 `W` in closed form, `[u00, u01, u11]`.
///
/// With `W = a·1 + h σz + c σx` and `ρ = √(h² + c²)`,
/// `exp(−i W dt) = e^{−i a dt} (cos ρdt · 1 − i sin(ρdt)/ρ · (h σz + c σx))`.
fn potential_step(w: &Mat2, dt: f64) -> [Complex64; 3] {
    let a = 0.5 * (w[0][0] + w[1][1]);
    let h = 0.5 * (w[0][0] - w[1][1]);
    let c = w[0][1];
    let rho = h.hypot(c);
    let cos = (rho * dt).cos();
    // sin(ρ dt)/ρ, which tends to dt as ρ → 0.
    let sinc = if rho * dt < 1e-8 {
        dt
    } else {
        (rho * dt).sin() / rho
    };
    let phase = Complex64::new(0.0, -a * dt).exp();
    [
        phase * Complex64::new(cos, -sinc * h),
        phase * Complex64::new(0.0, -sinc * c),
        phase * Complex64::new(cos, sinc * h),
    ]
}

/// Runs `packet` from t = 0 and reports at each of `times` (ascending, whole numbers of `dt`).
pub fn run<M: Diabatic>(
    model: &M,
    axes: &[Axis],
    packet: &Packet,
    dt: f64,
    times: &[f64],
) -> Result<Vec<Snapshot>, Error> {
    let mut wavepacket = Wavepacket::new(model, axes, packet, dt)?;
    times
        .iter()
        .map(|&t| {
            wavepacket.run_to(t)?;
            Ok(wavepacket.observe())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Cone, Cut};

    /// The cut's grid: [−16, 16) bohr in 640 points, dx = 0.05, so p reaches
    /// ±π/dx = ±63, well past the passage's 15–24 plus three widths `3√α`; the
    /// edge band starts at |x| = 14.4, past where the fast part is at t = 900.
    const CUT_AXIS: Axis = Axis {
        min: -16.0,
        max: 16.0,
        n: 640,
    };

    /// #4961's initial packet: the upper state at x = −4, momentum 20, α = 0.5.
    fn cut_packet() -> Packet {
        Packet {
            state: 1,
            centre: vec![-4.0],
            momentum: vec![20.0],
            alpha: vec![0.5],
        }
    }

    fn free(mass: f64) -> Cone {
        Cone {
            mass,
            k: 0.0,
            kappa: 0.0,
            lambda: 0.0,
        }
    }

    /// The free Gaussian's width, `σ(t)² = σ₀² + (t / 2mσ₀)²`, `σ₀² = 1/(4α)`.
    /// Bar 1e-8 relative: with W = 0 the split is exact and the FFT's grid holds
    /// the packet in position and momentum (both tails below e⁻²⁵ at the grid's
    /// edge and Nyquist), so only rounding separates the grid from the formula.
    #[test]
    fn free_gaussian_width_follows_the_analytic_spread() {
        let wide = Axis {
            min: -30.0,
            max: 30.0,
            n: 1024,
        };
        let cases = [
            // The cut's packet, moving.
            (2000.0, CUT_AXIS, -4.0, 20.0, [0.0, 200.0, 400.0, 800.0]),
            // A light one at rest, whose σ² grows fivefold.
            (200.0, wide, 0.0, 0.0, [0.0, 100.0, 200.0, 400.0]),
        ];
        for (mass, axis, x0, p0, times) in cases {
            let cut = Cut {
                cone: free(mass),
                b: 0.5,
            };
            let packet = Packet {
                state: 0,
                centre: vec![x0],
                momentum: vec![p0],
                alpha: vec![0.5],
            };
            let snaps = run(&cut, &[axis], &packet, 10.0, &times).unwrap();
            let s0: f64 = 1.0 / (4.0 * 0.5);
            for s in &snaps {
                let expected = s0 + (s.time / (2.0 * mass * s0.sqrt())).powi(2);
                let rel = (s.variance[0] - expected).abs() / expected;
                assert!(
                    rel < 1e-8,
                    "m {mass} t {}: σ² {} vs {expected}",
                    s.time,
                    s.variance[0]
                );
                let centre = x0 + p0 * s.time / mass;
                assert!(
                    (s.mean[0] - centre).abs() < 1e-8,
                    "t {}: ⟨x⟩ {}",
                    s.time,
                    s.mean[0]
                );
            }
        }
    }

    /// The same in 2D, each coordinate spreading on its own. Bar as above.
    #[test]
    fn free_gaussian_in_two_dimensions() {
        let axis = Axis {
            min: -16.0,
            max: 16.0,
            n: 128,
        };
        let packet = Packet {
            state: 1,
            centre: vec![-1.0, 0.5],
            momentum: vec![2.0, -1.0],
            alpha: vec![0.5, 0.8],
        };
        let mass = 200.0;
        let snaps = run(
            &free(mass),
            &[axis, axis],
            &packet,
            10.0,
            &[0.0, 100.0, 200.0],
        )
        .unwrap();
        for s in &snaps {
            for k in 0..2 {
                let s0 = 1.0 / (4.0 * packet.alpha[k]);
                let expected = s0 + (s.time / (2.0 * mass * s0.sqrt())).powi(2);
                let rel = (s.variance[k] - expected).abs() / expected;
                assert!(
                    rel < 1e-8,
                    "k {k} t {}: σ² {} vs {expected}",
                    s.time,
                    s.variance[k]
                );
                let centre = packet.centre[k] + packet.momentum[k] * s.time / mass;
                assert!((s.mean[k] - centre).abs() < 1e-8);
            }
        }
    }

    /// The Strang estimate of the energy's change between two times.
    ///
    /// The step is `exp(−i H̃ dt)` with `H̃ = H − dt² ([V,[V,T]]/12 − [T,[T,V]]/24) + O(dt⁴)`
    /// (the symmetric Baker–Campbell–Hausdorff series), so `⟨H̃⟩` is conserved and
    /// `⟨H⟩` moves by `dt²/12 · Δ⟨[V,[V,T]]⟩`. With W linear in r (k = 0) `∂W` is
    /// constant: `[T,[T,V]] = 0` and
    /// `[V,[V,T]] = (i/m) Σ_k [W, ∂_k W] p_k − (Σ_k (∂_k W)²)/m`. The second term is
    /// `(κ² + λ²)/m · 1` on the cone (`κ²/m` on the cut), a constant that drops out
    /// of a difference. The first is `(2κλ/m) σy (y p_x − x p_y)` on the cone, and
    /// `(2κλb/m) σy p` on the cut. By Cauchy–Schwarz `|⟨σy y p_x⟩| ≤ ‖yψ‖ ‖p_x ψ‖`,
    /// with `‖p_k ψ‖ = √(2m T_k)` and `‖r_k ψ‖ = √(N (var_k + mean_k²))`, so each
    /// time contributes at most `(dt²/12)(2κλ/m) B(t)`, with `B` that product sum.
    /// The `dt⁴` remainder carries one more commutator with W, a factor
    /// `dt²·|W|·(…)/30` smaller, below 1e-3 of the bar at these dt.
    fn strang_bar(cone: &Cone, b: Option<f64>, dt: f64, s: &Snapshot) -> f64 {
        let m = cone.mass;
        let norm_p = |k: usize| (2.0 * m * s.kinetic[k]).sqrt();
        let norm_r = |k: usize| (s.norm * (s.variance[k] + s.mean[k] * s.mean[k])).sqrt();
        let product = match b {
            Some(b) => b * norm_p(0) * s.norm.sqrt(),
            None => norm_r(1) * norm_p(0) + norm_r(0) * norm_p(1),
        };
        dt * dt / 12.0 * 2.0 * cone.kappa * cone.lambda / m * product
    }

    /// Norm and energy over the passage of the wide cut, x = −4 to beyond +4.
    ///
    /// Norm bar 1e-10: every factor of the step is unitary (a phase in momentum
    /// space, a 2×2 unitary at each point), so only rounding moves it, about
    /// 1e-16 a step over 900 steps. Energy bar: [`strang_bar`] at t and at 0,
    /// about 1e-7 at dt = 1.
    #[test]
    fn norm_and_energy_are_conserved_over_the_wide_passage() {
        let cut = Cut::WIDE;
        let dt = 1.0;
        let times: Vec<f64> = (0..=9).map(|i| 100.0 * i as f64).collect();
        let snaps = run(&cut, &[CUT_AXIS], &cut_packet(), dt, &times).unwrap();
        let s0 = &snaps[0];
        assert!((s0.norm - 1.0).abs() < 1e-12);
        assert!((s0.adiabatic[1] - 1.0).abs() < 1e-12, "{:?}", s0.adiabatic);
        for s in &snaps {
            assert!(
                (s.norm - s0.norm).abs() < 1e-10,
                "t {}: norm {}",
                s.time,
                s.norm
            );
            let bar = strang_bar(&cut.cone, Some(cut.b), dt, s)
                + strang_bar(&cut.cone, Some(cut.b), dt, s0);
            let de = (s.energy - s0.energy).abs();
            assert!(de < bar, "t {}: ΔE {de:e} over the bar {bar:e}", s.time);
            let sum = s.adiabatic[0] + s.adiabatic[1];
            assert!((sum - s.norm).abs() < 1e-12);
        }
        // The packet crossed: at t = 900 almost nothing is left near the intersection.
        let last = snaps.last().unwrap();
        assert!(last.mean[0] > 3.0, "⟨x⟩ = {}", last.mean[0]);
    }

    /// With λ = 0 the diabats do not couple, so each diabatic population is
    /// constant. Bar 1e-10: the potential step is then diagonal, the kinetic
    /// step acts on each component alone, and only rounding mixes nothing.
    #[test]
    fn diabats_do_not_mix_without_coupling() {
        let cut = Cut {
            cone: Cone {
                lambda: 0.0,
                ..Cone::STANDARD
            },
            b: 0.5,
        };
        let times: Vec<f64> = (0..=8).map(|i| 100.0 * i as f64).collect();
        let snaps = run(&cut, &[CUT_AXIS], &cut_packet(), 1.0, &times).unwrap();
        let d0 = snaps[0].diabatic;
        // At x < 0 the upper state of the uncoupled cut is diabat 1.
        assert!(d0[1] > 1.0 - 1e-6, "{d0:?}");
        for s in &snaps {
            for (now, start) in s.diabatic.iter().zip(&d0) {
                assert!(
                    (now - start).abs() < 1e-10,
                    "t {}: {:?}",
                    s.time,
                    s.diabatic
                );
            }
        }
    }

    /// A packet that runs into the edge is refused, at the step it gets there,
    /// and so is one that starts there.
    #[test]
    fn edge_is_refused() {
        let cut = Cut::WIDE;
        let small = Axis {
            min: -10.0,
            max: 10.0,
            n: 256,
        };
        match run(&cut, &[small], &cut_packet(), 1.0, &[0.0, 1500.0]) {
            Err(Error::Edge { time, population }) => {
                assert!(time > 0.0 && time < 1500.0 && population > EDGE_POPULATION);
            }
            other => panic!("expected an edge refusal, got {other:?}"),
        }
        let at_edge = Packet {
            centre: vec![-8.5],
            ..cut_packet()
        };
        assert!(matches!(
            Wavepacket::new(&cut, &[small], &at_edge, 1.0),
            Err(Error::Edge { .. })
        ));
        assert!(matches!(
            run(&cut, &[small], &cut_packet(), 1.0, &[0.5]),
            Err(Error::Time { .. })
        ));
    }

    /// The cone's approach and passage, 2D, from x = −4 (so the aligned initial
    /// state's sign jump, on the ray x > 0, y = 0, sits where the density is
    /// below e⁻¹⁶): norm within 1e-10 (as on the cut) and energy within
    /// [`strang_bar`]; the populations sum to the norm, and the lower-state
    /// density sums to the lower population.
    #[test]
    fn cone_passage_conserves_norm_and_energy() {
        let cone = Cone::STANDARD;
        // x: dx = 0.083, p to ±38; y: dy = 0.19, p to ±16 (the packet's p_y stays within ±3).
        let axes = [
            Axis {
                min: -10.0,
                max: 10.0,
                n: 240,
            },
            Axis {
                min: -6.0,
                max: 6.0,
                n: 64,
            },
        ];
        let packet = Packet {
            state: 1,
            centre: vec![-4.0, 0.5],
            momentum: vec![20.0, 0.0],
            alpha: vec![0.5, 0.5],
        };
        let dt = 2.0;
        let mut wp = Wavepacket::new(&cone, &axes, &packet, dt).unwrap();
        let s0 = wp.observe();
        for t in [100.0, 200.0, 300.0, 400.0, 500.0] {
            wp.run_to(t).unwrap();
            let s = wp.observe();
            assert!((s.norm - s0.norm).abs() < 1e-10, "t {t}: norm {}", s.norm);
            let bar = strang_bar(&cone, None, dt, &s) + strang_bar(&cone, None, dt, &s0);
            let de = (s.energy - s0.energy).abs();
            assert!(de < bar, "t {t}: ΔE {de:e} over the bar {bar:e}");
            assert!((s.adiabatic[0] + s.adiabatic[1] - s.norm).abs() < 1e-12);
            let dv = axes[0].spacing() * axes[1].spacing();
            let lower: f64 = wp.adiabatic_density(0).iter().sum::<f64>() * dv;
            assert!((lower - s.adiabatic[0]).abs() < 1e-12);
        }
    }

    /// The closed-form potential step is `exp(−i W dt)`: unitary, and its
    /// eigenvalues are `exp(−i E_I dt)` on the model's eigenvectors (1e-14, rounding).
    #[test]
    fn potential_step_is_the_exponential() {
        let w: Mat2 = [[0.03, 0.007], [0.007, -0.01]];
        let dt = 3.0;
        let u = potential_step(&w, dt);
        let (e, v) = diagonalize(&w);
        for state in 0..2 {
            let (a, b) = (v[0][state], v[1][state]);
            let ua = u[0] * a + u[1] * b;
            let ub = u[1] * a + u[2] * b;
            let phase = Complex64::new(0.0, -e[state] * dt).exp();
            assert!((ua - phase * a).norm() < 1e-14 && (ub - phase * b).norm() < 1e-14);
        }
        let zero = potential_step(&[[0.02, 0.0], [0.0, 0.02]], dt);
        assert!((zero[0] - Complex64::new(0.0, -0.06).exp()).norm() < 1e-15);
        assert!(zero[1].norm() < 1e-15);
    }
}
