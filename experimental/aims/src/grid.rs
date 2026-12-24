//! The numerically exact reference: a wavepacket of N components on a grid of
//! one to four coordinates, propagated by the Strang split operator in the
//! model's diabatic basis, the model any [`Lvc`] (a [`crate::model::Cone`] or a
//! [`crate::model::Cut`] among them).
//!
//! One step of length `dt` is half a kinetic step in momentum space, the N×N
//! potential step `exp(−i W(r) dt)` from `W`'s eigenvectors at each grid point,
//! and half a kinetic step (Feit, Fleck & Steiger 1982). The two half steps
//! between consecutive potential steps are taken as one. The FFTs are
//! `rustfft`'s. The grid is periodic: [`Axis`] holds `n` points `min + j·dx`,
//! `dx = (max − min)/n`, and a run whose packet puts more than
//! [`EDGE_POPULATION`] in the outer [`EDGE_FRACTION`] of any axis is refused,
//! since a wrapped packet is a wrong reference.
//!
//! The initial state is a Gaussian on one adiabatic state (`note.md` §1's `χ`
//! with `γ = 0`) times that state's eigenvector, its sign aligned at every point
//! with the eigenvector at the packet's centre. A real adiabatic state cannot be
//! smooth all the way round the cone's intersection; the aligned one jumps on the
//! ray from the intersection pointing away from the centre, where a packet whose
//! centre is d from the intersection has a density below `exp(−2α d²)`.
//! [`Wavepacket::frozen`] starts instead from the Gaussian times the eigenvector
//! at its centre, one constant vector: a vertical excitation, and what a TBF that
//! carries its state frozen at its centre stands for (`experimental/aims/note.md`
//! §1). The two are different states wherever the eigenvector turns under the
//! packet.
//!
//! [`Wavepacket::with_field`] adds a light pulse as `−μ ε(t)`, `μ` a constant
//! matrix in the diabatic basis (Condon): each potential step is then
//! `exp(−i (W(r) − μ ε) dt)` with `ε` at the step's midpoint, which keeps the
//! split's second order.
//!
//! Points are stored row-major, the last coordinate fastest: in 2D the index of
//! `(x_i, y_j)` is `i·n_y + j`. The work runs on the caller's `rayon` pool; every
//! sum is taken over blocks of a fixed size and the blocks added in order, so no
//! result depends on the number of threads.

use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use num_complex::Complex64;
use rayon::prelude::*;
use rustfft::{Fft, FftPlanner};

use crate::field::Pulse;
use crate::initial::jacobi;
use crate::model::{Lvc, diagonalize, symmetric};

/// The most coordinates a grid takes.
pub const MAX_AXES: usize = 4;

/// The most memory, in bytes, a grid may take ([`bytes`]): 4 GiB, which holds
/// two states on 80⁴ points.
pub const MEMORY_CAP: u128 = 4 << 30;

/// The points a block of a point-wise loop holds.
const BLOCK: usize = 4096;

/// The lines a kinetic step gathers at once: one task's work.
const LINES: usize = 32;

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
    /// The adiabatic state, from 0 in ascending energy.
    pub state: usize,
    /// The centre, one entry per coordinate.
    pub centre: Vec<f64>,
    /// The mean momentum, one entry per coordinate.
    pub momentum: Vec<f64>,
    /// The width `α` of `exp(−α (r − R)²)`, one entry per coordinate; the
    /// density's standard deviation is `1/(2√α)`.
    pub alpha: Vec<f64>,
}

/// What the grid reports at one time. Every expectation is over all components.
#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    /// The time.
    pub time: f64,
    /// `⟨ψ|ψ⟩`.
    pub norm: f64,
    /// `⟨ψ|T + W|ψ⟩` of the grid Hamiltonian, a field's `−μ ε` left out.
    pub energy: f64,
    /// `⟨ψ|p_k²/2m_k|ψ⟩`, one entry per coordinate.
    pub kinetic: Vec<f64>,
    /// The adiabatic populations, `Σ_r |c_I(r)ᵀ ψ(r)|² dV`, ascending in energy.
    pub adiabatic: Vec<f64>,
    /// The diabatic populations, `Σ_r |ψ_c(r)|² dV`.
    pub diabatic: Vec<f64>,
    /// `⟨r_k⟩ / ⟨ψ|ψ⟩`.
    pub mean: Vec<f64>,
    /// `⟨r_k²⟩ / ⟨ψ|ψ⟩ − mean_k²`.
    pub variance: Vec<f64>,
}

/// Why a grid run was refused.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// The grid's dimension is not the model's, or not 1 to [`MAX_AXES`].
    Dimension { model: usize, grid: usize },
    /// An axis with fewer than 4 points, or bounds that are not finite with `max > min`.
    Axis { axis: usize },
    /// The packet's state is not one of the model's, a vector has the wrong length, or a width is not positive.
    Packet,
    /// The time step is not positive and finite.
    Step { dt: f64 },
    /// A requested time is before the current one, or not a whole number of steps after it.
    Time { time: f64, now: f64, dt: f64 },
    /// The packet reached the grid's edge.
    Edge { time: f64, population: f64 },
    /// The grid would take `bytes` of memory, over [`MEMORY_CAP`].
    Memory {
        points: Vec<usize>,
        states: usize,
        bytes: u128,
    },
    /// The dipole is not a finite symmetric matrix of the model's states, or
    /// the pulse has a number that is not finite or a duration that is not positive.
    Field { reason: String },
}

const GIB: f64 = (1u64 << 30) as f64;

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
            Error::Memory {
                points,
                states,
                bytes,
            } => write!(
                f,
                "a grid of {points:?} points on {states} states takes {:.1} GiB, over the cap of {:.1}",
                *bytes as f64 / GIB,
                MEMORY_CAP as f64 / GIB
            ),
            Error::Field { reason } => write!(f, "{reason}"),
        }
    }
}

impl std::error::Error for Error {}

/// The memory a grid of `states` states on `axes` takes: at each point, 16
/// bytes for each component, for the kinetic step's scratch and for each
/// element of the symmetric potential step.
pub fn bytes(states: usize, axes: &[Axis]) -> u128 {
    let points = axes
        .iter()
        .fold(1, |p: u128, a| p.saturating_mul(a.n as u128));
    let n = states as u128;
    points
        .saturating_mul(16)
        .saturating_mul(n + 1 + n * (n + 1) / 2)
}

/// One axis of the kinetic step.
struct Line {
    forward: Arc<dyn Fft<f64>>,
    inverse: Arc<dyn Fft<f64>>,
    /// `p_k²` at each FFT index.
    wavenumber2: Vec<f64>,
    /// `exp(−i p_k² dt / 4m_k) / n` at each FFT index: half a kinetic step, and
    /// the FFT pair's normalization.
    half: Vec<Complex64>,
    /// The same for a whole step.
    whole: Vec<Complex64>,
}

/// The field a wavepacket is propagated under.
struct Light {
    /// `μ`, row-major N × N.
    dipole: Vec<f64>,
    pulse: Pulse,
    /// The `ε` that [`Wavepacket::potential`]'s elements hold, once a step has set them.
    held: Option<f64>,
}

/// An N-component wavepacket on a grid, stepped by the Strang split operator.
pub struct Wavepacket {
    model: Lvc,
    axes: Vec<Axis>,
    packet: Packet,
    /// Whether the start's electronic state is the centre's at every point.
    frozen: bool,
    /// What the initial Gaussian is multiplied by to be normalized on the grid.
    scale: f64,
    dt: f64,
    time: f64,
    /// The volume element `Π dx_k`.
    dv: f64,
    /// The diabatic components, row-major.
    psi: Vec<Vec<Complex64>>,
    /// `exp(−i W dt)` at each point (under a field, `exp(−i (W − μ ε) dt)` of
    /// the step last taken), one vector per element `(a, b ≥ a)` in the
    /// order (0, 0), (0, 1), …, (1, 1), ….
    potential: Vec<Vec<Complex64>>,
    field: Option<Light>,
    lines: Vec<Line>,
    scratch: Vec<Complex64>,
}

impl Wavepacket {
    /// `packet` on `axes`, under `model`, to be stepped by `dt`. Refused if the
    /// initial packet already reaches the edge, or, before anything is
    /// allocated, if the grid is over [`MEMORY_CAP`].
    pub fn new<M: Clone + Into<Lvc>>(
        model: &M,
        axes: &[Axis],
        packet: &Packet,
        dt: f64,
    ) -> Result<Wavepacket, Error> {
        Self::build(model.clone().into(), axes, packet, false, dt)
    }

    /// As [`Wavepacket::new`], but the start's electronic state is the
    /// eigenvector at the packet's centre at every point, and not each point's
    /// own.
    pub fn frozen<M: Clone + Into<Lvc>>(
        model: &M,
        axes: &[Axis],
        packet: &Packet,
        dt: f64,
    ) -> Result<Wavepacket, Error> {
        Self::build(model.clone().into(), axes, packet, true, dt)
    }

    fn build(
        model: Lvc,
        axes: &[Axis],
        packet: &Packet,
        frozen: bool,
        dt: f64,
    ) -> Result<Wavepacket, Error> {
        let (dim, n) = (axes.len(), model.states());
        if dim != model.dim() || !(1..=MAX_AXES).contains(&dim) {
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
        if packet.state >= n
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
        let bytes = bytes(n, axes);
        if bytes > MEMORY_CAP {
            return Err(Error::Memory {
                points: axes.iter().map(|a| a.n).collect(),
                states: n,
                bytes,
            });
        }

        let points: usize = axes.iter().map(|a| a.n).product();
        let zeros = || vec![Complex64::new(0.0, 0.0); points];
        let mut potential: Vec<_> = (0..n * (n + 1) / 2).map(|_| zeros()).collect();
        fill(&mut potential, axes, n, dt, |r| model.w(r));

        let mut planner = FftPlanner::new();
        let lines = axes
            .iter()
            .zip(model.masses())
            .map(|(a, m)| {
                let wavenumber2: Vec<f64> = (0..a.n).map(|j| a.wavenumber(j).powi(2)).collect();
                let phase = |dt: f64| {
                    wavenumber2
                        .iter()
                        .map(|k2| Complex64::from_polar(1.0 / a.n as f64, -k2 * dt / (2.0 * m)))
                        .collect()
                };
                Line {
                    forward: planner.plan_fft_forward(a.n),
                    inverse: planner.plan_fft_inverse(a.n),
                    half: phase(0.5 * dt),
                    whole: phase(dt),
                    wavenumber2,
                }
            })
            .collect();

        let mut out = Wavepacket {
            axes: axes.to_vec(),
            packet: packet.clone(),
            frozen,
            scale: 1.0,
            dt,
            time: 0.0,
            dv: axes.iter().map(Axis::spacing).product(),
            psi: (0..n).map(|_| zeros()).collect(),
            potential,
            field: None,
            lines,
            scratch: zeros(),
            model,
        };
        let mut psi = std::mem::take(&mut out.psi);
        let start = out.start();
        blocks(&mut psi)
            .into_par_iter()
            .enumerate()
            .for_each(|(block, mut psi)| {
                let mut r = vec![0.0; dim];
                for i in 0..psi[0].len() {
                    coordinates(axes, block * BLOCK + i, &mut r);
                    for (psi, x) in psi.iter_mut().zip(start(&r)) {
                        psi[i] = x;
                    }
                }
            });
        drop(start);
        out.psi = psi;
        let norm = out.sum(1, |i, _, sums| {
            sums[0] += out.psi.iter().map(|c| c[i].norm_sqr()).sum::<f64>();
        });
        out.scale = 1.0 / norm[0].sqrt();
        let scale = out.scale;
        for c in &mut out.psi {
            c.par_iter_mut().for_each(|z| *z *= scale);
        }
        out.check_edge(0.0)?;
        Ok(out)
    }

    /// The initial state's components at a point.
    fn start(&self) -> impl Fn(&[f64]) -> Vec<Complex64> + Sync + '_ {
        let (n, s) = (self.model.states(), self.packet.state);
        let centre = decompose(&self.model.w(&self.packet.centre), n).1;
        move |r| {
            let mut exponent = Complex64::new(0.0, 0.0);
            for (k, rk) in r.iter().enumerate() {
                let u = rk - self.packet.centre[k];
                let p = self.packet.momentum[k];
                exponent += Complex64::new(-self.packet.alpha[k] * u * u, p * u);
            }
            let g = exponent.exp() * self.scale;
            if self.frozen {
                return (0..n).map(|c| g * centre[c * n + s]).collect();
            }
            let v = decompose(&self.model.w(r), n).1;
            let dot: f64 = (0..n).map(|c| v[c * n + s] * centre[c * n + s]).sum();
            let g = g * if dot < 0.0 { -1.0 } else { 1.0 };
            (0..n).map(|c| g * v[c * n + s]).collect()
        }
    }

    /// This wavepacket started instead from `state`'s diabatic components at
    /// each point, taken as they are and not normalized: a start that is no
    /// [`Packet`], such as a sum of TBFs. [`Wavepacket::autocorrelation`] is
    /// still with the packet.
    ///
    /// # Panics
    ///
    /// If a step has been taken, or `state` gives other than one component a
    /// state.
    pub fn starting_from(
        mut self,
        state: impl Fn(&[f64]) -> Vec<Complex64> + Sync,
    ) -> Result<Wavepacket, Error> {
        assert!(self.time == 0.0, "a start at t = {}", self.time);
        let values: Vec<Vec<Complex64>> = (0..self.scratch.len())
            .into_par_iter()
            .map(|index| state(&self.point(index)))
            .collect();
        for (index, value) in values.iter().enumerate() {
            assert_eq!(value.len(), self.psi.len(), "one component a state");
            for (psi, x) in self.psi.iter_mut().zip(value) {
                psi[index] = *x;
            }
        }
        self.check_edge(0.0)?;
        Ok(self)
    }

    /// This wavepacket under the field of `pulse`: its potential is
    /// `W(r) − dipole × ε(t)`, `dipole` a symmetric N × N matrix in the diabatic
    /// basis, given as rows, the same at every r. The start, the adiabatic
    /// states and [`Snapshot::energy`] stay the field-free model's. While `ε`
    /// changes every step makes the potential step's elements again, in the
    /// same memory.
    pub fn with_field(mut self, dipole: &[Vec<f64>], pulse: Pulse) -> Result<Wavepacket, Error> {
        let refused = |reason| Error::Field { reason };
        pulse.check().map_err(refused)?;
        self.field = Some(Light {
            dipole: symmetric("dipole", dipole, self.model.states()).map_err(refused)?,
            pulse,
            held: None,
        });
        Ok(self)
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
        let mut r = vec![0.0; self.axes.len()];
        coordinates(&self.axes, index, &mut r);
        r
    }

    /// The diabatic components at each point, row-major.
    pub fn components(&self) -> &[Vec<Complex64>] {
        &self.psi
    }

    /// One Strang step, `T/2 · V · T/2`; refused if the packet reaches the edge
    /// ([`Wavepacket::run_to`]).
    pub fn step(&mut self) -> Result<(), Error> {
        self.advance(1)
    }

    /// Steps to `time`, which must be a whole number of steps at or after the
    /// current time. The edge is checked at every step's middle, where the
    /// potential step acts, and at `time`; a packet that was refused there is
    /// left mid-step and is good for nothing more.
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
        self.advance(steps as usize)
    }

    fn advance(&mut self, steps: usize) -> Result<(), Error> {
        if steps == 0 {
            return Ok(());
        }
        // Times as multiples of dt from the start, so a long run does not drift.
        let start = self.time;
        self.kinetic(|line| &line.half);
        for n in 1..=steps {
            let middle = start + (n as f64 - 0.5) * self.dt;
            self.hold_field(middle);
            self.potential();
            self.check_edge(middle)?;
            if n < steps {
                self.kinetic(|line| &line.whole);
            }
        }
        self.kinetic(|line| &line.half);
        self.time = start + steps as f64 * self.dt;
        self.check_edge(self.time)
    }

    /// The observables at the current time.
    pub fn observe(&self) -> Snapshot {
        let (dim, n) = (self.axes.len(), self.model.states());
        // Per point: the N diabatic and N adiabatic populations, ⟨W⟩, r and r².
        let sums = self.sum(2 * n + 1 + 2 * dim, |index, r, sums| {
            let w = self.model.w(r);
            let v = decompose(&w, n).1;
            let mut density = 0.0;
            for a in 0..n {
                let z = self.psi[a][index];
                let p = z.norm_sqr();
                density += p;
                sums[a] += p;
                sums[n + a] += self.on_state(index, &v, a);
                sums[2 * n] += w[a * n + a] * p;
                for b in a + 1..n {
                    sums[2 * n] += 2.0 * w[a * n + b] * (z.conj() * self.psi[b][index]).re;
                }
            }
            for (k, x) in r.iter().enumerate() {
                sums[2 * n + 1 + k] += x * density;
                sums[2 * n + 1 + dim + k] += x * x * density;
            }
        });
        let diabatic = sums[..n].to_vec();
        let norm: f64 = diabatic.iter().sum();
        let kinetic: Vec<f64> = (0..dim).map(|k| self.kinetic_energy(k)).collect();
        let (first, second) = sums[2 * n + 1..].split_at(dim);
        let mean: Vec<f64> = first.iter().map(|f| f / norm).collect();
        Snapshot {
            time: self.time,
            norm,
            energy: kinetic.iter().sum::<f64>() + sums[2 * n],
            kinetic,
            adiabatic: sums[n..2 * n].to_vec(),
            diabatic,
            variance: second
                .iter()
                .zip(&mean)
                .map(|(s, m)| s / norm - m * m)
                .collect(),
            mean,
        }
    }

    /// The autocorrelation function `⟨ψ(0)|ψ(t)⟩` at the current time. The
    /// initial state is made again point by point, not kept.
    pub fn autocorrelation(&self) -> Complex64 {
        let start = self.start();
        let sums = self.sum(2, |index, r, sums| {
            for (a, psi) in start(r).iter().zip(&self.psi) {
                let z = a.conj() * psi[index];
                sums[0] += z.re;
                sums[1] += z.im;
            }
        });
        Complex64::new(sums[0], sums[1])
    }

    /// The density on adiabatic `state` at each point, `|c_I(r)ᵀ ψ(r)|²`, row-major.
    ///
    /// # Panics
    ///
    /// If the model has no such state.
    pub fn adiabatic_density(&self, state: usize) -> Vec<f64> {
        let n = self.model.states();
        assert!(state < n, "state {state} of {n}");
        (0..self.scratch.len())
            .into_par_iter()
            .map(|index| {
                let v = decompose(&self.model.w(&self.point(index)), n).1;
                self.on_state(index, &v, state)
            })
            .collect()
    }

    /// `|c_Iᵀ ψ|²` at point `index`, whose eigenvectors are `v`.
    fn on_state(&self, index: usize, v: &[f64], state: usize) -> f64 {
        let n = self.psi.len();
        (0..n)
            .map(|c| self.psi[c][index] * v[c * n + state])
            .sum::<Complex64>()
            .norm_sqr()
    }

    /// `Σ_r f dV` for `terms` functions at once, `f` adding a point's to its sums.
    fn sum<F>(&self, terms: usize, f: F) -> Vec<f64>
    where
        F: Fn(usize, &[f64], &mut [f64]) + Sync,
    {
        let points = self.scratch.len();
        let blocks: Vec<Vec<f64>> = (0..points.div_ceil(BLOCK))
            .into_par_iter()
            .map(|block| {
                let (mut sums, mut r) = (vec![0.0; terms], vec![0.0; self.axes.len()]);
                for index in block * BLOCK..points.min((block + 1) * BLOCK) {
                    coordinates(&self.axes, index, &mut r);
                    f(index, &r, &mut sums);
                }
                sums
            })
            .collect();
        (0..terms)
            .map(|t| blocks.iter().map(|b| b[t]).sum::<f64>() * self.dv)
            .collect()
    }

    /// Refuses, as of `time`, a packet with too much population in the edge.
    fn check_edge(&self, time: f64) -> Result<(), Error> {
        let bands: Vec<Range<usize>> = self
            .axes
            .iter()
            .map(|a| {
                let outer = (EDGE_FRACTION * a.n as f64).ceil() as usize;
                outer..a.n - outer
            })
            .collect();
        let (last, rest) = bands.split_last().expect("at least one axis");
        let row = self.axes[rest.len()].n;
        let rows: Vec<f64> = (0..self.scratch.len() / row)
            .into_par_iter()
            .with_min_len(BLOCK.div_ceil(row))
            .map(|i| {
                let mut index = i;
                let mut inside = true;
                for (a, band) in self.axes.iter().zip(rest).rev() {
                    inside &= band.contains(&(index % a.n));
                    index /= a.n;
                }
                self.psi
                    .iter()
                    .map(|c| {
                        let c = &c[i * row..(i + 1) * row];
                        let outer = if inside {
                            [&c[..last.start], &c[last.end..]]
                        } else {
                            [c, &[]]
                        };
                        outer
                            .iter()
                            .flat_map(|c| c.iter())
                            .map(Complex64::norm_sqr)
                            .sum::<f64>()
                    })
                    .sum()
            })
            .collect();
        let population = rows.iter().sum::<f64>() * self.dv;
        if population > EDGE_POPULATION {
            Err(Error::Edge { time, population })
        } else {
            Ok(())
        }
    }

    /// Makes the potential step's elements those of the field at `time`, if
    /// there is one and they are not.
    fn hold_field(&mut self, time: f64) {
        let Some(light) = &mut self.field else {
            return;
        };
        let e = light.pulse.at(time);
        if light.held == Some(e) {
            return;
        }
        light.held = Some(e);
        let (n, dipole) = (self.psi.len(), &light.dipole);
        fill(&mut self.potential, &self.axes, n, self.dt, |r| {
            let mut w = self.model.w(r);
            for (w, d) in w.iter_mut().zip(dipole) {
                *w -= d * e;
            }
            w
        });
    }

    /// The potential step: `ψ_a ← Σ_b U_ab ψ_b` at each point.
    fn potential(&mut self) {
        let n = self.psi.len();
        let potential = &self.potential;
        blocks(&mut self.psi)
            .into_par_iter()
            .enumerate()
            .for_each_init(
                || vec![vec![Complex64::new(0.0, 0.0); BLOCK]; n],
                |old, (block, mut psi)| {
                    let len = psi[0].len();
                    for (old, psi) in old.iter_mut().zip(&mut psi) {
                        old[..len].copy_from_slice(psi);
                        psi.fill(Complex64::new(0.0, 0.0));
                    }
                    let mut elements = potential.iter();
                    for a in 0..n {
                        for b in a..n {
                            let u = elements.next().expect("n(n + 1)/2 elements");
                            let u = &u[block * BLOCK..block * BLOCK + len];
                            add_product(psi[a], u, &old[b]);
                            if b > a {
                                add_product(psi[b], u, &old[a]);
                            }
                        }
                    }
                },
            );
    }

    /// A kinetic step: along each axis in turn, every line's FFT, `phase` and
    /// the inverse. A pass moves the axis it works on from first to last, so
    /// that its lines are contiguous; one pass per axis restores the order.
    fn kinetic(&mut self, phase: impl Fn(&Line) -> &Vec<Complex64>) {
        for psi in &mut self.psi {
            for line in &self.lines {
                let phase = phase(line);
                let n = phase.len();
                let (from, to) = (&*psi, &mut self.scratch);
                to.par_chunks_mut(LINES * n).enumerate().for_each_init(
                    || line.scratch(),
                    |scratch, (task, lines)| {
                        gather(from, n, task * LINES, lines);
                        line.forward.process_with_scratch(lines, scratch);
                        for z in lines.chunks_exact_mut(n) {
                            for (z, f) in z.iter_mut().zip(phase) {
                                *z *= f;
                            }
                        }
                        line.inverse.process_with_scratch(lines, scratch);
                    },
                );
                std::mem::swap(psi, &mut self.scratch);
            }
        }
    }

    /// `⟨ψ|p_k²/2m_k|ψ⟩` by Parseval along the axis: `Σ_r |ψ|² = Σ_k |ψ̃|² / n`.
    fn kinetic_energy(&self, axis: usize) -> f64 {
        let line = &self.lines[axis];
        let n = self.axes[axis].n;
        // The axes after this one, and the points one step along it skips.
        let stride: usize = self.axes[axis + 1..].iter().map(|a| a.n).product();
        let per_slab = stride.div_ceil(LINES);
        let slabs = self.scratch.len() / (stride * n);
        let mut total = 0.0;
        for psi in &self.psi {
            let tasks: Vec<f64> = (0..slabs * per_slab)
                .into_par_iter()
                .map_init(
                    || (line.scratch(), vec![Complex64::new(0.0, 0.0); LINES * n]),
                    |(scratch, lines), task| {
                        let slab = task / per_slab;
                        let from = &psi[slab * stride * n..(slab + 1) * stride * n];
                        let first = task % per_slab * LINES;
                        let lines = &mut lines[..LINES.min(stride - first) * n];
                        gather(from, n, first, lines);
                        line.forward.process_with_scratch(lines, scratch);
                        lines
                            .chunks_exact(n)
                            .flat_map(|z| z.iter().zip(&line.wavenumber2))
                            .map(|(z, k2)| k2 * z.norm_sqr())
                            .sum()
                    },
                )
                .collect();
            total += tasks.iter().sum::<f64>();
        }
        total * self.dv / (n as f64 * 2.0 * self.model.masses()[axis])
    }
}

impl Line {
    fn scratch(&self) -> Vec<Complex64> {
        let len = self
            .forward
            .get_inplace_scratch_len()
            .max(self.inverse.get_inplace_scratch_len());
        vec![Complex64::new(0.0, 0.0); len]
    }
}

/// The lines `first`, `first + 1`, … along the first axis, of `n` points, of
/// the row-major `from`, each contiguous in `lines`.
fn gather(from: &[Complex64], n: usize, first: usize, lines: &mut [Complex64]) {
    let count = lines.len() / n;
    for (j, row) in from.chunks_exact(from.len() / n).enumerate() {
        for (i, x) in row[first..first + count].iter().enumerate() {
            lines[i * n + j] = *x;
        }
    }
}

/// `to ← to + u x`, element by element.
fn add_product(to: &mut [Complex64], u: &[Complex64], x: &[Complex64]) {
    for ((to, u), x) in to.iter_mut().zip(u).zip(x) {
        *to += u * x;
    }
}

/// Every vector's `i`-th block of [`BLOCK`] points together, for each i.
fn blocks(vectors: &mut [Vec<Complex64>]) -> Vec<Vec<&mut [Complex64]>> {
    let mut out = vec![];
    for vector in vectors {
        for (i, block) in vector.chunks_mut(BLOCK).enumerate() {
            if i == out.len() {
                out.push(vec![]);
            }
            out[i].push(block);
        }
    }
    out
}

/// The coordinates of point `index` (row-major) of `axes`.
fn coordinates(axes: &[Axis], mut index: usize, r: &mut [f64]) {
    for (r, a) in r.iter_mut().zip(axes).rev() {
        *r = a.point(index % a.n);
        index /= a.n;
    }
}

/// The energies, ascending, and the eigenvectors, row-major with states as
/// columns, of the N × N `w`: for two states the closed form [`diagonalize`],
/// whose choice at a degenerate point the grid's populations keep, for more a
/// cyclic Jacobi.
fn decompose(w: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    match *w {
        [a, b, c, d] => {
            let (e, v) = diagonalize(&[[a, b], [c, d]]);
            (e.to_vec(), v.concat())
        }
        _ => jacobi(w.to_vec(), n),
    }
}

/// `exp(−i W dt) = Σ_I c_I exp(−i E_I dt) c_Iᵀ` of a real symmetric N × N `w`:
/// its elements `(a, b ≥ a)`, row by row.
fn potential_step(w: &[f64], n: usize, dt: f64) -> impl Iterator<Item = Complex64> {
    let (e, v) = decompose(w, n);
    let phases: Vec<Complex64> = e.iter().map(|e| Complex64::cis(-e * dt)).collect();
    (0..n)
        .flat_map(move |a| (a..n).map(move |b| (a, b)))
        .map(move |(a, b)| {
            let terms = phases.iter().enumerate();
            terms.map(|(i, p)| p * (v[a * n + i] * v[b * n + i])).sum()
        })
}

/// Sets `potential` to [`potential_step`]'s elements of the N × N `w(r)` at
/// each point of `axes`.
fn fill(
    potential: &mut [Vec<Complex64>],
    axes: &[Axis],
    n: usize,
    dt: f64,
    w: impl Fn(&[f64]) -> Vec<f64> + Sync,
) {
    blocks(potential)
        .into_par_iter()
        .enumerate()
        .for_each(|(block, mut u)| {
            let mut r = vec![0.0; axes.len()];
            for i in 0..u[0].len() {
                coordinates(axes, block * BLOCK + i, &mut r);
                for (u, x) in u.iter_mut().zip(potential_step(&w(&r), n, dt)) {
                    u[i] = x;
                }
            }
        });
}

/// Runs `packet` from t = 0 and reports at each of `times` (ascending, whole numbers of `dt`).
pub fn run<M: Clone + Into<Lvc>>(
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
    use crate::field::Envelope;
    use crate::model::{Cone, Cut, Diabatic};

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
        let d0 = snaps[0].diabatic.clone();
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
    /// density sums to the lower population. At the end that is the two-state
    /// grid's, as [`populations_are_the_two_state_grids`] has it.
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
        let error = (wp.observe().adiabatic[0] - 0.4966195998637701).abs();
        println!("cone, offset 0.5: {error:e}");
        assert!(error < 1e-10, "{error:e}");
    }

    /// The potential step's elements are `exp(−i W dt)`'s, against its power
    /// series to 30 terms (`‖W dt‖ < 0.2`, so the rest is under 1e-40), for two
    /// states, for three, and where all are degenerate. Bar 1e-14, rounding.
    #[test]
    fn potential_step_is_the_exponential() {
        let dt = 3.0;
        for (n, w) in [
            (2, vec![0.03, 0.007, 0.007, -0.01]),
            (2, vec![0.02, 0.0, 0.0, 0.02]),
            (
                3,
                vec![0.03, 0.007, 0.0, 0.007, -0.01, 0.02, 0.0, 0.02, 0.01],
            ),
            (3, vec![0.02, 0.0, 0.0, 0.0, 0.02, 0.0, 0.0, 0.0, 0.02]),
        ] {
            let mut term: Vec<Complex64> = (0..n * n)
                .map(|i| Complex64::from(if i % (n + 1) == 0 { 1.0 } else { 0.0 }))
                .collect();
            let mut series = term.clone();
            for k in 1..=30 {
                term = (0..n * n)
                    .map(|i| {
                        let w = (0..n).map(|m| term[i / n * n + m] * w[m * n + i % n]);
                        w.sum::<Complex64>() * Complex64::new(0.0, -dt / k as f64)
                    })
                    .collect();
                for (s, t) in series.iter_mut().zip(&term) {
                    *s += t;
                }
            }
            let want = (0..n).flat_map(|a| (a..n).map(move |b| a * n + b));
            let step: Vec<Complex64> = potential_step(&w, n, dt).collect();
            assert_eq!(step.len(), n * (n + 1) / 2);
            for (u, i) in step.iter().zip(want) {
                assert!((u - series[i]).norm() < 1e-14, "{w:?}: {u} {}", series[i]);
            }
        }
        // At a degenerate point it is a phase, to 1e-15.
        let zero: Vec<Complex64> = potential_step(&[0.02, 0.0, 0.0, 0.02], 2, dt).collect();
        assert!((zero[0] - Complex64::new(0.0, -0.06).exp()).norm() < 1e-15);
        assert!(zero[1].norm() < 1e-15);
    }

    /// The lower-state populations are those the two-state grid of one or two
    /// axes gave before it took an `Lvc` (at 716dcd8, printed in full), within
    /// #6224's 1e-10: both cuts at t = 900, and the cone at t = 500 straight
    /// through the intersection, which is one of its points
    /// ([`cone_passage_conserves_norm_and_energy`] holds it at an offset).
    #[test]
    fn populations_are_the_two_state_grids() {
        for (cut, want) in [
            (Cut::WIDE, 0.5149003191799758),
            (Cut::NARROW, 0.9737609884644857),
        ] {
            let s = &run(&cut, &[CUT_AXIS], &cut_packet(), 1.0, &[900.0]).unwrap()[0];
            let error = (s.adiabatic[0] - want).abs();
            println!("{cut:?}: {error:e}");
            assert!(error < 1e-10, "{cut:?}: {}", s.adiabatic[0]);
        }
        let axis = |half: f64, n| Axis {
            min: -half,
            max: half,
            n,
        };
        let packet = Packet {
            state: 1,
            centre: vec![-4.0, 0.0],
            momentum: vec![20.0, 0.0],
            alpha: vec![0.5, 0.5],
        };
        let axes = [axis(10.0, 240), axis(6.0, 64)];
        let s = &run(&Cone::STANDARD, &axes, &packet, 2.0, &[500.0]).unwrap()[0];
        let error = (s.adiabatic[0] - 0.5798417446325315).abs();
        println!("cone: {error:e}");
        assert!(error < 1e-10, "cone: {}", s.adiabatic[0]);
    }

    /// The wide cut with a third state 1 hartree above and uncoupled is the
    /// wide cut, through the N-state eigensolver: #6224's 1e-10 again.
    #[test]
    fn an_uncoupled_third_state_changes_nothing() {
        let two = Lvc::from(Cut::WIDE);
        let widen = |m: &[f64], last: f64| {
            vec![
                vec![m[0], m[1], 0.0],
                vec![m[2], m[3], 0.0],
                vec![0.0, 0.0, last],
            ]
        };
        let three = Lvc::new(
            two.masses().to_vec(),
            &[two.k().to_vec()],
            &widen(two.w0(), 1.0),
            &[widen(&two.w1()[0], 0.0)],
        )
        .unwrap();
        let s = &run(&three, &[CUT_AXIS], &cut_packet(), 1.0, &[900.0]).unwrap()[0];
        assert!((s.adiabatic[0] - 0.5149003191799758).abs() < 1e-10);
        assert!(s.adiabatic[2] < 1e-20, "{:?}", s.adiabatic);
    }

    /// Harmonic oscillators of masses `1/ω_k` and force constants `ω_k` on one
    /// state: `D` coordinates that do not couple, in the units of `ω_0`.
    fn oscillators(omegas: &[f64]) -> Lvc {
        let k: Vec<Vec<f64>> = (0..omegas.len())
            .map(|i| {
                let mut row = vec![0.0; omegas.len()];
                row[i] = omegas[i];
                row
            })
            .collect();
        Lvc::new(
            omegas.iter().map(|w| 1.0 / w).collect(),
            &k,
            &[vec![0.0]],
            &vec![vec![vec![0.0]]; omegas.len()],
        )
        .unwrap()
    }

    /// Three and four oscillators of different masses, their frequencies whole
    /// multiples `j_k` of ω, come back to their start, times `(−1)^Σj_k`, after
    /// one period `T = 2π/ω`, within the splitting error.
    ///
    /// A Strang step of an oscillator is exactly one of another, of frequency
    /// `ω̃ = (2/dt) asin(ω dt/2)`, so after T coordinate k is `δ_k = (ω̃_k − ω_k) T`
    /// ahead, and the distance `‖ψ(T) ∓ ψ(0)‖` is that of `Σ_k δ_k (n_k + ½)`:
    /// for a coherent state of `n̄_k` quanta, `√((Σ δ_k (n̄_k + ½))² + Σ δ_k² n̄_k)`.
    /// The oscillators' own states differ from the grid's by a squeeze of
    /// `(ω_k dt)²/16`, 1e-2 at 32 steps of the fastest, which enters squared; 1 %
    /// is the bar. `δ_k` falls 4 times per halving of
    /// `dt`, to 2 % for the asin's next order. The norm stays within 1e-10.
    #[test]
    fn oscillators_return_after_one_period() {
        // ±5.33 bohr at 18 points: p to ±5.3, and the packet (σ = 0.71, a
        // centre within 0.4) is six σ inside the edge band and Nyquist.
        let axis = Axis {
            min: -5.33,
            max: 5.33,
            n: 18,
        };
        let omega = 0.01;
        let period = std::f64::consts::TAU / omega;
        for multiples in [&[1.0, 2.0, 1.0][..], &[1.0, 2.0, 1.0, 2.0]] {
            let dim = multiples.len();
            let omegas: Vec<f64> = multiples.iter().map(|j| j * omega).collect();
            let packet = Packet {
                state: 0,
                centre: vec![0.3; dim],
                momentum: vec![0.2; dim],
                alpha: vec![0.5; dim],
            };
            let quanta = 0.5 * (0.3_f64.powi(2) + 0.2_f64.powi(2));
            let sign = if multiples.iter().sum::<f64>() % 2.0 == 0.0 {
                1.0
            } else {
                -1.0
            };
            let mut distances = vec![];
            for steps in [32, 64] {
                let dt = period / steps as f64;
                let mut w =
                    Wavepacket::new(&oscillators(&omegas), &vec![axis; dim], &packet, dt).unwrap();
                assert!((w.autocorrelation() - 1.0).norm() < 1e-12);
                w.run_to(period).unwrap();
                let s = w.observe();
                assert!((s.norm - 1.0).abs() < 1e-10, "norm {}", s.norm);
                let distance = (2.0 - 2.0 * sign * w.autocorrelation().re).sqrt();
                let (mut linear, mut spread) = (0.0, 0.0);
                for w in &omegas {
                    let delta = ((2.0 / dt) * (0.5 * w * dt).asin() - w) * period;
                    linear += delta * (quanta + 0.5);
                    spread += delta * delta * quanta;
                }
                let want = (linear * linear + spread).sqrt();
                println!("D = {dim}, {steps} steps: {distance:.4e} against {want:.4e}");
                assert!((distance - want).abs() < 0.01 * want);
                distances.push(distance);
            }
            let ratio = distances[0] / distances[1];
            println!("D = {dim}: ratio {ratio:.4}");
            assert!((ratio - 4.0).abs() < 0.08, "{ratio}");
        }
    }

    /// A light packet crossing coupled states in `x`, with an oscillator on each
    /// other axis: the model, the axes and the packet of `x` at place `at` of `dim`.
    fn crossing(states: usize, dim: usize, at: usize) -> (Lvc, Vec<Axis>, Packet) {
        // The oscillators' packets are their own ground state displaced.
        let bath = Axis {
            min: -4.0,
            max: 4.0,
            n: 16,
        };
        let mut axes = vec![bath; dim];
        axes[at] = Axis {
            min: -12.0,
            max: 12.0,
            n: 80,
        };
        let mut packet = Packet {
            state: 1,
            centre: vec![0.2; dim],
            momentum: vec![0.1; dim],
            alpha: vec![1.0; dim],
        };
        (packet.centre[at], packet.momentum[at], packet.alpha[at]) = (-3.0, 5.0, 0.5);
        // Each axis at its own frequency and mass, `m ω = 2`.
        let omega = |i: usize| 0.01 * (1 + i) as f64;
        let masses = (0..dim)
            .map(|i| if i == at { 50.0 } else { 2.0 / omega(i) })
            .collect();
        let mut k = vec![vec![0.0; dim]; dim];
        for (i, row) in k.iter_mut().enumerate() {
            row[i] = if i == at { 0.0 } else { 2.0 * omega(i) };
        }
        let zero = vec![vec![0.0; states]; states];
        let mut w0 = zero.clone();
        for i in 1..states {
            w0[i][i - 1] = 0.02;
            w0[i - 1][i] = 0.02;
        }
        let mut slope = zero.clone();
        (slope[0][0], slope[1][1]) = (0.02, -0.02);
        let mut w1 = vec![zero; dim];
        w1[at] = slope;
        (Lvc::new(masses, &k, &w0, &w1).unwrap(), axes, packet)
    }

    /// The crossing beside two and three oscillators is the crossing alone: the
    /// Hamiltonian is a sum over the axes and so is each step's splitting, so on
    /// the grid itself the populations are the one-axis run's, each axis's
    /// moments its own, the energy the sum and the autocorrelation the product
    /// of the axes' alone. Bar 1e-10, rounding, and #6224's for the norm.
    #[test]
    fn uncoupled_axes_factor_out() {
        let (dt, t) = (4.0, 48.0);
        for (states, dim, at) in [(3, 3, 1), (2, 4, 2)] {
            let (model, axes, packet) = crossing(states, dim, at);
            let mut w = Wavepacket::new(&model, &axes, &packet, dt).unwrap();
            w.run_to(t).unwrap();
            let s = w.observe();
            let (mut energy, mut overlap) = (0.0, Complex64::from(1.0));
            for (k, axis) in axes.iter().enumerate() {
                let (alone, mut one) = if k == at {
                    let (x, _, _) = crossing(states, 1, 0);
                    (x, packet.clone())
                } else {
                    // `m ω = 2`, so `K = 4/m`.
                    let m = model.masses()[k];
                    let zero = [vec![0.0]];
                    let one = Lvc::new(vec![m], &[vec![4.0 / m]], &zero, &[zero.to_vec()]);
                    (one.unwrap(), packet.clone())
                };
                one.state = if k == at { 1 } else { 0 };
                (one.centre, one.momentum, one.alpha) = (
                    vec![packet.centre[k]],
                    vec![packet.momentum[k]],
                    vec![packet.alpha[k]],
                );
                let mut one = Wavepacket::new(&alone, &[*axis], &one, dt).unwrap();
                one.run_to(t).unwrap();
                let o = one.observe();
                energy += o.energy;
                overlap *= one.autocorrelation();
                assert!((s.mean[k] - o.mean[0]).abs() < 1e-10);
                assert!((s.variance[k] - o.variance[0]).abs() < 1e-10);
                assert!((s.kinetic[k] - o.kinetic[0]).abs() < 1e-10);
                if k == at {
                    println!("{states} states, {dim} axes: {:?}", o.adiabatic);
                    assert!(o.adiabatic.iter().all(|&p| p > 1e-2));
                    let pairs = s.adiabatic.iter().chain(&s.diabatic);
                    for (a, b) in pairs.zip(o.adiabatic.iter().chain(&o.diabatic)) {
                        assert!((a - b).abs() < 1e-10, "{a} against {b}");
                    }
                }
            }
            assert!((s.norm - 1.0).abs() < 1e-10);
            assert!((s.energy - energy).abs() < 1e-10);
            let c = w.autocorrelation();
            assert!((c - overlap).norm() < 1e-10, "{c} against {overlap}");
        }
    }

    /// The frozen start is one constant vector: each component is the first
    /// times the ratio of the centre's eigenvector (1e-14, rounding), so on the
    /// cone, whose states turn under the packet, it is not all on the upper
    /// state; its own autocorrelation starts at 1.
    #[test]
    fn the_frozen_start_is_a_constant_state() {
        let axis = Axis {
            min: -6.0,
            max: 6.0,
            n: 48,
        };
        let packet = Packet {
            state: 1,
            centre: vec![-1.0, 0.5],
            momentum: vec![1.0, 0.0],
            alpha: vec![0.5, 0.5],
        };
        let cone = Cone::STANDARD;
        let w = Wavepacket::frozen(&cone, &[axis; 2], &packet, 1.0).unwrap();
        let v = diagonalize(&crate::model::Diabatic::w(&cone, &packet.centre)).1;
        for (a, b) in w.psi[0].iter().zip(&w.psi[1]) {
            assert!((a * v[1][1] - b * v[0][1]).norm() < 1e-14);
        }
        let s = w.observe();
        assert!((s.norm - 1.0).abs() < 1e-12);
        assert!((s.diabatic[0] - v[0][1] * v[0][1]).abs() < 1e-12);
        assert!(s.adiabatic[0] > 1e-2, "{:?}", s.adiabatic);
        assert!((w.autocorrelation() - 1.0).norm() < 1e-12);
    }

    /// A packet's own components given back as a start, times `i/2`, run as the
    /// packet does: a quarter of its norm, and its populations over the norm
    /// within rounding.
    #[test]
    fn a_given_start_runs_as_the_packet() {
        let new = || Wavepacket::new(&Cut::WIDE, &[CUT_AXIS], &cut_packet(), 1.0).unwrap();
        let mut plain = new();
        let start = plain.components().to_vec();
        let half_i = Complex64::new(0.0, 0.5);
        let at = |r: &[f64]| ((r[0] - CUT_AXIS.min) / CUT_AXIS.spacing()).round() as usize;
        let mut given = new()
            .starting_from(|r| start.iter().map(|c| half_i * c[at(r)]).collect())
            .unwrap();
        plain.run_to(20.0).unwrap();
        given.run_to(20.0).unwrap();
        let (a, b) = (plain.observe(), given.observe());
        assert!((b.norm - 0.25).abs() < 1e-12, "{}", b.norm);
        assert!((a.adiabatic[0] - b.adiabatic[0] / b.norm).abs() < 1e-12);
    }

    /// Two flat surfaces Δ = 0.02 apart under a static field, `V = μ ε`: the
    /// upper population is Rabi's `4V²/Ω² sin²(Ω t / 2)`, `Ω² = Δ² + 4V²`, at
    /// every one of 200 steps of 5, about 5 cycles. Bar 1e-10: the potential is
    /// the same at every r and commutes with the kinetic energy, so the split is
    /// exact and only the steps' rounding is left.
    #[test]
    fn a_static_field_on_flat_surfaces_is_rabis_formula() {
        let (gap, dipole, amplitude) = (0.02, 0.8, 0.01);
        let w0 = [vec![0.0, 0.0], vec![0.0, gap]];
        let flat = [vec![0.0; 2], vec![0.0; 2]];
        let model = Lvc::new(vec![2000.0], &[vec![0.0]], &w0, &[flat.to_vec()]).unwrap();
        let packet = Packet {
            state: 0,
            ..cut_packet()
        };
        let pulse = Pulse {
            amplitude,
            envelope: Envelope::Constant,
            omega: 0.0,
            centre: 0.0,
            phase: 0.0,
        };
        let mut w = Wavepacket::new(&model, &[CUT_AXIS], &packet, 5.0)
            .and_then(|w| w.with_field(&[vec![0.0, dipole], vec![dipole, 0.0]], pulse))
            .unwrap();
        let v = dipole * amplitude;
        let rabi = gap.hypot(2.0 * v);
        let (mut worst, mut top) = (0.0_f64, 0.0_f64);
        for _ in 0..200 {
            w.step().unwrap();
            let s = w.observe();
            let want = (2.0 * v / rabi * (0.5 * rabi * s.time).sin()).powi(2);
            worst = worst.max((s.adiabatic[1] - want).abs());
            top = top.max(want);
        }
        println!("Rabi: {worst:e} off, population up to {top}");
        assert!(top > 0.3, "{top}");
        assert!(worst < 1e-10, "{worst:e}");
    }

    /// The wide cut from its lower state at x = −4 under a sin² pulse over t =
    /// 0 to 200 resonant there: halving dt from 4 and from 2 changes the upper
    /// population by amounts 3.5 to 4.5 apart, the split's and the midpoint
    /// time's second order. `ε` at a step's start instead is a pulse dt/2 late,
    /// a first order, and fails.
    #[test]
    fn a_pulse_keeps_the_second_order() {
        let packet = Packet {
            state: 0,
            ..cut_packet()
        };
        let w = Cut::WIDE.w(&[-4.0]);
        let (e, _) = diagonalize(&w);
        let pulse = Pulse {
            amplitude: 0.01,
            envelope: Envelope::SinSquared { duration: 200.0 },
            omega: e[1] - e[0],
            centre: 100.0,
            phase: 0.0,
        };
        let upper = |dt| {
            let mut w = Wavepacket::new(&Cut::WIDE, &[CUT_AXIS], &packet, dt)
                .and_then(|w| w.with_field(&[vec![0.0, 1.0], vec![1.0, 0.0]], pulse))
                .unwrap();
            w.run_to(200.0).unwrap();
            w.observe().adiabatic[1]
        };
        let [a, b, c] = [4.0, 2.0, 1.0].map(upper);
        let ratio = (a - b) / (b - c);
        println!("upper {a:.8} {b:.8} {c:.8}: ratio {ratio:.3}");
        assert!(c > 0.1, "the pulse moves the population: {c}");
        assert!((3.5..=4.5).contains(&ratio), "{ratio}");
    }

    /// Once a pulse is over a step is the field-free one, to the bit; a dipole
    /// or a pulse that is none is refused, saying why.
    #[test]
    fn a_field_ends_and_is_checked() {
        let new = || Wavepacket::new(&Cut::WIDE, &[CUT_AXIS], &cut_packet(), 1.0).unwrap();
        let mu = [vec![0.0, 1.0], vec![1.0, 0.0]];
        let pulse = Pulse {
            amplitude: 0.01,
            envelope: Envelope::SinSquared { duration: 10.0 },
            omega: 0.08,
            centre: 5.0,
            phase: 0.0,
        };
        let mut lit = new().with_field(&mu, pulse).unwrap();
        lit.run_to(10.0).unwrap();
        let mut dark = new();
        dark.run_to(10.0).unwrap();
        assert!(lit.psi != dark.psi);
        dark.psi.clone_from(&lit.psi);
        lit.run_to(20.0).unwrap();
        dark.run_to(20.0).unwrap();
        assert!(lit.psi == dark.psi);

        let refused = |mu: &[Vec<f64>], pulse| match new().with_field(mu, pulse) {
            Err(Error::Field { reason }) => reason,
            _ => panic!("not refused"),
        };
        assert_eq!(refused(&mu[..1], pulse), "dipole is not 2 by 2");
        let skew = [vec![0.0, 1.0], vec![-1.0, 0.0]];
        assert!(refused(&skew, pulse).contains("not symmetric"));
        let envelope = Envelope::SinSquared { duration: 0.0 };
        assert!(refused(&mu, Pulse { envelope, ..pulse }).contains("duration is 0"));
        let omega = f64::NAN;
        assert!(refused(&mu, Pulse { omega, ..pulse }).contains("omega is NaN"));
    }

    /// The wavepacket and everything read from it are the same to the bit on one
    /// thread and on four.
    #[test]
    fn a_run_is_independent_of_the_thread_count() {
        let (model, axes, packet) = crossing(3, 3, 1);
        let go = |threads| {
            crate::run::pool(threads).install(|| {
                let mut w = Wavepacket::new(&model, &axes, &packet, 2.0).unwrap();
                w.run_to(20.0).unwrap();
                let density = w.adiabatic_density(1);
                (w.observe(), w.autocorrelation(), density, w.psi)
            })
        };
        assert!(go(1) == go(4));
    }

    /// The memory is counted, and a grid over the cap refused with its size
    /// before it is allocated: 128⁴ points on three states would be 40 GiB.
    #[test]
    fn a_grid_over_the_memory_cap_is_refused() {
        let grid = |n| {
            vec![
                Axis {
                    min: -4.0,
                    max: 4.0,
                    n,
                };
                4
            ]
        };
        // Three components, a scratch and six elements, 16 bytes each.
        assert_eq!(bytes(3, &grid(32)), 32_u128.pow(4) * 160);
        assert!(bytes(3, &grid(usize::MAX)) > MEMORY_CAP);
        let (model, _, packet) = crossing(3, 4, 0);
        let refused = Wavepacket::new(&model, &grid(128), &packet, 1.0).err();
        let error = Error::Memory {
            points: vec![128; 4],
            states: 3,
            bytes: 128_u128.pow(4) * 160,
        };
        assert_eq!(refused.as_ref(), Some(&error));
        assert_eq!(
            error.to_string(),
            "a grid of [128, 128, 128, 128] points on 3 states takes 40.0 GiB, over the cap of 4.0"
        );
    }
}
