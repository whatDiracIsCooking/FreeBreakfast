//! Computes one state's CASPT2 energy as a function E2(h, B, c) of the
//! MO-basis integrals and the CI vector, the orbitals taken as they are
//! (`docs/caspt2_gradient.md`, "The functional").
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
//! - **c is taken as it is**: any vector over the string sets, of any norm
//!   and spin, since a difference along a CI direction leaves both. The
//!   RDMs are quadratic in it, and the constants of S, A and b stay 1 and
//!   E0^act. A root of another spin is its caller's to refuse.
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

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::{Parity, rdm4_f, trans_rdm3};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, part, part_mut, split_at_mut,
};
use fb_core_gpu::turn_read;
use fb_recipes::einsum::{Block, permute};

use super::solve::down;
use super::state::{slice_blocks, stages_scratch};
use super::{
    Canonical, FockBlock, Inputs, Options, Refilling, Shift, Solution, Space, fock, solve,
};
use crate::integrals::MoBlocks;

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
    /// Each array's doubles, in the order `arrays` holds them: F^I, f and
    /// f_tu; B_aa, B_ca, B_va, B_cv and B_vc; dm1, dm2, dm3 and dm4f.
    fn lens(&self) -> [usize; 12] {
        let (m, a) = (self.space.n_mo(), self.space.counts.act);
        let b = self.space.counts.lens();
        let (dm2, dm3) = (a.pow(4), a.pow(6));
        [
            m * m,
            m * m,
            a * a,
            b.aa,
            b.ca,
            b.va,
            b.cv,
            b.vc,
            a * a,
            dm2,
            dm3,
            dm3,
        ]
    }

    /// The device doubles of the arrays [`energy`] writes and [`Built`]
    /// views.
    #[must_use]
    pub fn arrays_len(&self) -> usize {
        self.lens().iter().sum()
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

/// Where the functional is evaluated: `(h, B)` in the orbitals as they
/// are, and one state's CI vector.
#[derive(Clone, Copy)]
pub struct Point<'a> {
    /// The core Hamiltonian, `n_mo²`, symmetric.
    pub h: Part<'a, f64>,
    /// B, `[p][q][Q]` over every orbital, symmetric in p and q.
    pub b: Part<'a, f64>,
    /// The CI vector in the full layout.
    pub vector: Part<'a, f64>,
    /// Its swap parity as the caller vouches for it, or [`Parity::None`].
    pub parity: Parity,
    /// Its α string set, on the device.
    pub alpha: &'a DeviceStringSet<'a>,
    /// Its β string set.
    pub beta: &'a DeviceStringSet<'a>,
}

/// The scratch a call borrows and leaves with nothing in it: the pinned
/// ends, home between reads, and the device's.
pub struct Ends<'a, H, I, S, N> {
    /// The pinned doubles.
    pub host: &'a mut Option<H>,
    /// The eigensolves' flag, pinned: one `i32`.
    pub host_info: &'a mut Option<I>,
    /// The device doubles.
    pub scratch: &'a mut S,
    /// The eigensolves' flag on the device: one `i32`.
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
        let mut at = 0;
        let [inactive, fock, _, aa, ca, va, cv, vc, dm1, dm2, dm3, dm4f] =
            self.functional.lens().map(|len| {
                at += len;
                part(&self.arrays, at - len, len)
            });
        Inputs {
            space: self.functional.space,
            blocks: MoBlocks { aa, ca, va, cv, vc },
            fock,
            canonical: &self.diagonal,
            inactive,
            e0: self.e0,
            dm1,
            dm2,
            dm3,
            dm4f: Some(dm4f),
            ras: None,
            refilling: Refilling::default(),
        }
    }
}

/// Evaluates the functional at `at` on `gpu`'s stream (the module's): its
/// coupled solve, whose [`Solution::e2`] is the energy and whose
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
    let Ends {
        host,
        host_info,
        scratch,
        info,
    } = ends;
    let (space, lens) = (&f.space, f.lens());
    let sets = (at.alpha, at.beta);
    let (diagonal, e0) = {
        let mut lens = lens.into_iter();
        let mut next = || lens.next().unwrap_or(0);
        let (mut inactive, mut rest) = split_at_mut(arrays, next());
        let (mut whole, mut rest) = split_at_mut(&mut rest, next());
        let (mut f_act, mut rest) = split_at_mut(&mut rest, next());
        let (mut aa, mut rest) = split_at_mut(&mut rest, next());
        let (mut ca, mut rest) = split_at_mut(&mut rest, next());
        let (mut va, mut rest) = split_at_mut(&mut rest, next());
        let (mut cv, mut rest) = split_at_mut(&mut rest, next());
        let (mut vc, mut rest) = split_at_mut(&mut rest, next());
        let (mut dm1, mut rest) = split_at_mut(&mut rest, next());
        let (mut dm2, mut rest) = split_at_mut(&mut rest, next());
        let (mut dm3, mut rest) = split_at_mut(&mut rest, next());
        let mut dm4f = part_mut(&mut rest, 0, next());

        // The orbitals' arrays: F^I, the Fock at γ = 0, and the MO blocks.
        let zero: Vec<f64> = std::iter::repeat_n(0.0, space.counts.act.pow(2)).collect();
        fock_at(gpu, space, at, &zero, &mut inactive, host, scratch)?;
        let blocks = [&mut aa, &mut ca, &mut va, &mut cv, &mut vc];
        slice_blocks(gpu, space, &at.b, blocks)?;

        // The state's RDMs, and f over its own γ.
        trans_rdm3(
            gpu,
            sets,
            (&at.vector, &at.vector),
            (at.parity, at.parity),
            (&mut dm1, &mut dm2, &mut dm3),
            scratch,
        )?;
        let gamma = down(gpu, host, &dm1)?;
        fock_at(gpu, space, at, &gamma, &mut whole, host, scratch)?;
        let diagonal = diagonal_of(space, &down(gpu, host, &whole)?);

        // dm4f over f_tu.
        let into = Block::whole(&[space.counts.act; 2]);
        let from = space.block(FockBlock::Active);
        permute(gpu, 1.0, (&whole, &from), 0.0, (&mut f_act, &into))?;
        rdm4_f(
            gpu,
            sets,
            (&at.vector, at.parity),
            &f_act,
            &mut dm4f,
            scratch,
        )?;
        let e0 = diagonal.e0(&gamma);
        (diagonal, e0)
    };
    let arrays: &'a _ = arrays;
    let built = Built {
        functional: *f,
        arrays: part(arrays, 0, f.arrays_len()),
        diagonal,
        e0,
    };
    let solution = solve(
        gpu,
        &built.inputs(),
        (f.shift, 0.0),
        options,
        host,
        host_info,
        scratch,
        info,
    )?;
    Ok((solution, built))
}

/// [`fock`] of `gamma` at the point `at` into `out`, its density's host end
/// home again.
#[track_caller]
fn fock_at<H>(
    gpu: &GpuResources,
    space: &Space,
    at: &Point<'_>,
    gamma: &[f64],
    out: &mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let end = fb_mcscf::home(host, "caspt2 functional's");
    let up = fock(gpu, space, &at.h, &at.b, gamma, end, out, scratch)?;
    *host = Some(turn_read!(up)?);
    Ok(())
}

/// The core's and the virtuals' diagonal of `f`, `n_mo²`, and its active
/// block.
fn diagonal_of(space: &Space, f: &[f64]) -> Canonical {
    let (m, nc, a) = (space.n_mo(), space.n_core(), space.counts.act);
    let on = |orbitals: std::ops::Range<usize>| orbitals.map(|p| f[p * (m + 1)]).collect();
    Canonical {
        e_core: on(0..nc),
        f_act: (0..a * a)
            .map(|k| f[(nc + k / a) * m + nc + k % a])
            .collect(),
        e_virt: on(nc + a..m),
    }
}
