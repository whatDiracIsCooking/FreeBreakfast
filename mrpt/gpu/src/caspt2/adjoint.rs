//! Computes the CASPT2 energy as a function of the MO-basis integrals and
//! the CI vectors, the orbitals taken as they are.
//!
//! It is one state's E2(h, B, c) ([`energy`]) or a state average's E\[W\],
//! XMS's ([`xms_energy`]), XDW's or RMS's ([`xdw_energy`]);
//! `docs/caspt2_gradient.md`, "The functional", "The multistate functional"
//! and "XDW and RMS".
//!
//! [`energy`] builds every array the classes read from `(h, B, c)` into
//! the caller's `arrays`, runs the classes and the coupled solve over them
//! as [`super::state`] does, and returns the solve with those arrays, from
//! which a reverse pass reads what it differentiates.
//!
//! # The functional
//!
//! ```text
//! f    = F^I + F^A(γ)          (pq|rs) = Σ_L B_L,pq B_L,rs
//! ε_p  = f_pp                  p core or virtual
//! E0   = 2 Σ_i f_ii + Σ_tu f_tu γ_tu
//! E2   = 2 y·V + y·(D + C) y   at (D + Σ + C) y = −V
//! ```
//!
//! - **f is rebuilt from `(h, B, γ)` at every call and never
//!   canonicalized**: ε is its diagonal, not its eigenvalues, f_tu, f_it,
//!   f_ta and f_ia are read whole, and f_ij and f_ab off the diagonal are
//!   read by nothing. A core or virtual rotation moves the value off the
//!   canonical point, where it is [`super::state`]'s.
//! - **c is taken as it is**, any vector over the string sets: the RDMs are
//!   quadratic in it, and the constants of S, A and b stay 1 and E0^act.
//!   **E2 is smooth in c only among the unit vectors of its spin**: off
//!   them a function that is zero as a wavefunction gains a norm and
//!   passes the cut. A root of another spin is its caller's to refuse.
//! - **dm1 and dm2 are `trans_rdm3`'s own**, which equal dm3's traces over
//!   N at every c of N electrons, normalized or not: a reverse pass may
//!   take either.
//! - **E2 is the reported one**, [`Solution::e2`], the shift in it through
//!   y alone; `ipea` is 0, and there is no field for another.
//!
//! # The frozen core
//!
//! The split is by reader (`docs/caspt2_gradient.md`, "Frozen core"): F^I,
//! f and E0 run over the whole core, the first [`Space::frozen`] orbitals
//! frozen; the MO blocks, ε_i, f_it and f_ia the classes read start at the
//! first correlated one.

mod average;
mod average_reverse;
mod dynamic;
mod dynamic_reverse;
mod reverse;
mod stages;

use std::ops::DerefMut;

pub use average::{XmsEnergy, xms_energy};
pub use average_reverse::{AverageBars, AverageForward, AverageReversed, AverageWork, xms_adjoint};
use contracts::debug_requires;
pub use dynamic::{Dynamic, Frames, xdw_energy};
pub(super) use dynamic::{own_frame, turn};
pub use dynamic_reverse::{DynamicForward, DynamicState, xdw_adjoint};
use fb_ci::rdm::Parity;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Result;
use fb_core::{eq, le};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, part};
pub use reverse::{EnergyBars, Forward, Reversed, Seed, energy_adjoint};
use stages::{Stages, inputs_of, orbital_lens, state_lens};

use super::state::stages_scratch;
use super::{Canonical, Inputs, Options, Shift, Solution, Space};

/// The functional's shape: the orbital spaces with the frozen core, and
/// the shift.
///
/// ```
/// use fb_mrpt::caspt2::adjoint::Functional;
/// use fb_mrpt::caspt2::{Shift, Space};
/// use fb_mrpt::integrals::Counts;
///
/// let counts = Counts { aux: 10, core: 2, act: 2, virt: 3 };
/// let f = |frozen| Functional { space: Space { counts, frozen }, shift: Shift::None };
/// // F^I and f are over the frozen core too, the MO blocks are not.
/// assert_eq!(f(1).arrays_len() - f(0).arrays_len(), 2 * (8 * 8 - 7 * 7));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Functional {
    /// The aux functions and the orbitals, the frozen core among them.
    pub space: Space,
    /// The denominators' shift.
    pub shift: Shift,
}

impl Functional {
    /// The device doubles of the arrays [`energy`] writes and [`Built`]
    /// views.
    #[must_use]
    pub fn arrays_len(&self) -> usize {
        let (orbitals, state) = (orbital_lens(&self.space), state_lens(&self.space));
        orbitals.iter().chain(&state).sum()
    }

    /// The `(device, pinned)` doubles of scratch [`energy`] takes over a CI
    /// vector of `n_det` determinants, the RDMs' tiles `width` of them wide
    /// (clamped to `[1, n_det]`): the largest of what the Fock, the RDMs
    /// and the solve take in turn. `lwork` is `syevd`'s work at an order.
    ///
    /// ```
    /// use fb_mrpt::caspt2::adjoint::Functional;
    /// use fb_mrpt::caspt2::{Shift, Space, solve_scratch};
    /// use fb_mrpt::integrals::Counts;
    ///
    /// let space = Space { counts: Counts { aux: 10, core: 2, act: 2, virt: 3 }, frozen: 0 };
    /// let f = Functional { space, shift: Shift::None };
    /// let (device, pinned) = f.energy_scratch(4, 4, |_| Ok(64)).unwrap();
    /// let (solve, host) = solve_scratch(&space, 64).unwrap();
    /// assert!(device >= solve && pinned >= host);
    /// ```
    ///
    /// # Errors
    /// `lwork`'s; `InvalidConfig` for counts past the BLAS's 32-bit
    /// dispatch.
    pub fn energy_scratch(
        &self,
        n_det: usize,
        width: usize,
        lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<(usize, usize)> {
        stages_scratch(&self.space, n_det, width, lwork)
    }
}

/// Where a functional is evaluated: `(h, B)` in the orbitals as they are,
/// and the CI vectors.
#[derive(Clone, Copy)]
pub struct Point<'a> {
    /// The core Hamiltonian, `n_mo²`, symmetric.
    pub h: Part<'a, f64>,
    /// B, `[p][q][Q]` over every orbital, symmetric in p and q.
    pub b: Part<'a, f64>,
    /// The CI vector in the full layout, or an average's roots side by side.
    pub vectors: Part<'a, f64>,
    /// Their swap parity as the caller vouches for it, every root's the
    /// same, or [`Parity::None`].
    pub parity: Parity,
    /// Their α string set, on the device.
    pub alpha: &'a DeviceStringSet<'a>,
    /// Their β string set.
    pub beta: &'a DeviceStringSet<'a>,
}

/// The scratch a call borrows and leaves with nothing in it: the pinned
/// ends, home between reads, and the device's.
pub struct Ends<'a, H, I, S, N> {
    /// The pinned doubles.
    pub host: &'a mut Option<H>,
    /// The eigensolves' flag, pinned: one `i32`, [`xdw_energy`]'s two.
    pub host_info: &'a mut Option<I>,
    /// The device doubles.
    pub scratch: &'a mut S,
    /// The eigensolves' flag on the device: as many.
    pub info: &'a mut N,
}

/// The arrays [`energy`] built at a point, on gpu0, with f's diagonal,
/// f_tu and E0 on the host.
pub struct Built<'a> {
    functional: Functional,
    arrays: Part<'a, f64>,
    /// The whole core's and the virtuals' f_pp, in the orbitals' order, and
    /// f_tu.
    diagonal: Canonical,
    e0: f64,
}

impl Built<'_> {
    /// What the classes, the couplings and the solve read of the point:
    /// [`Inputs::fock`] f as it is, its f_ij and f_ab not zero off the
    /// diagonal, and [`Inputs::canonical`] its diagonal.
    #[must_use]
    pub fn inputs(&self) -> Inputs<'_> {
        inputs_of(
            &self.functional.space,
            &self.arrays,
            &self.diagonal,
            self.e0,
        )
    }
}

/// Evaluates one state's functional at `at` on `gpu`'s stream (the
/// module's): its coupled solve, whose [`Solution::e2`] is the energy and whose
/// amplitudes and bases are every class's, and the arrays it built.
///
/// `arrays` holds [`Functional::arrays_len`] doubles, and `ends`
/// [`Functional::energy_scratch`]'s. The solve stops at `options`: the
/// energy is quadratic in its residual and a derivative first order, so a
/// caller that goes on to differentiate sets a tolerance under the
/// default's (`docs/caspt2_gradient.md`, "The amplitudes' multiplier").
///
/// # Errors
/// [`solve`]'s: a class's refusal, a pole or an amplitude past 1, and a
/// solve still above its tolerance among them; `trans_rdm3`'s and
/// `rdm4_f`'s for a vector not `n_α n_β` long; an enqueue's or a read's
/// failure.
///
/// # Panics
/// If a host end is not home: an earlier read failed and took it.
#[debug_requires(le!(1, f.space.counts.act), "an active space")]
#[debug_requires(
    eq!(at.h.len(), f.space.n_mo().pow(2))
        && eq!(at.b.len(), f.space.n_mo().pow(2) * f.space.counts.aux),
    "h is n_mo², B n_mo² n_aux"
)]
#[debug_requires(
    eq!(at.alpha.n_orbitals(), f.space.counts.act)
        && eq!(at.beta.n_orbitals(), f.space.counts.act)
        && at.alpha.dimensions().is_none(),
    "the strings are a CAS's over the active orbitals"
)]
#[debug_requires(le!(f.arrays_len(), arrays.len()), "arrays holds every array")]
#[track_caller]
pub fn energy<'a, H, I>(
    gpu: &GpuResources,
    f: &Functional,
    at: &Point<'_>,
    options: &Options,
    arrays: &'a mut impl DeviceSliceMut<f64>,
    ends: Ends<'_, H, I, impl DeviceSliceMut<f64>, impl DeviceSliceMut<i32>>,
) -> Result<(Solution, Built<'a>)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let mut stages = Stages {
        gpu,
        f,
        options,
        ends,
    };
    let gamma = stages.rdms(at, arrays)?;
    let diagonal = stages.orbitals(at, &gamma, arrays)?;
    let e0 = diagonal.e0(&gamma);
    let solution = stages.solve(at, &diagonal, e0, arrays)?;
    let built = Built {
        functional: *f,
        arrays: part(arrays, 0, f.arrays_len()),
        diagonal,
        e0,
    };
    Ok((solution, built))
}
