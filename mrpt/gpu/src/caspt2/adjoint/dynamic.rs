//! Evaluates XDW's and RMS's functional over a state average
//! ([`xdw_energy`]; `docs/caspt2_gradient.md`, "The multistate functional"
//! and "XDW and RMS").
//!
//! ```text
//! H_ĨĨ = (Uᵀ R U)_II       ω = xdw::weights(H, ζ)      D_I = Σ_J ω_IJ γ_J̃
//! h_I  = R_Iᵀ h R_I        B_I,L = R_Iᵀ B_L R_I        f_I = F^I + F^A(D_I) over them
//! ```
//!
//! U is [`xms_energy`](super::xms_energy)'s, over f^SA. Each rotated state
//! then takes the orbitals' stage at its own `(h_I, B_I)` and D_I, ε_I the
//! diagonal of f_I, and its RDMs, its solve and its column of C over those
//! arrays: C_IJ is in the ket J̃'s frame. R_I turns the core and the
//! virtuals alone, so the CI vectors, γ_J̃ and D_I are the same in every
//! frame.
//!
//! **R_I is an input, never a function of the point**: a derivative is at
//! fixed R_I, as the canonical conditions carry its motion.
//! [`Frames::Canonical`] finds each state's at this point and leaves it in
//! `arrays`, from which a second point takes it as [`Frames::Fixed`].

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, PartMut, part,
    part_mut, split_at_mut,
};

use super::average::XmsEnergy;
use super::stages::Stages;
use super::{Ends, Functional, Point};
use crate::caspt2::state::{Turn, turn_b};
use crate::caspt2::{
    Options, Solution, Space, average_dm1, canonicalize, canonicalize_scratch, xdw,
};

/// XDW's form, or RMS's: the average, and each state's own density and
/// frame.
#[derive(Clone, Copy)]
pub struct Dynamic<'a> {
    /// The average's weights, one a root, of any sum; f^SA alone reads them,
    /// and so U.
    pub weights: &'a [f64],
    /// XDW's exponent ζ, or `f64::INFINITY`, RMS.
    pub zeta: f64,
    /// The core and virtual rotations R_I.
    pub frames: Frames<'a>,
}

/// Where the states' frames R_I come from.
#[derive(Clone, Copy)]
pub enum Frames<'a> {
    /// Each state's canonical orbitals at the point, found from its Fock.
    Canonical,
    /// These, `n n_mo²`, one state after another, each column-major with
    /// orbital p of the frame in column p: a rotation of the core and one of
    /// the virtuals, the identity over the active.
    Fixed(Part<'a, f64>),
}

impl Functional {
    /// The device doubles of the arrays [`xdw_energy`] writes over `roots`
    /// roots of `n_det` determinants: [`Functional::xms_arrays_len`]'s, then
    /// every state's R_I, `n_mo²` each as [`Frames::Fixed`] has them, then
    /// the last state's h_I and B_I.
    #[must_use]
    pub fn xdw_arrays_len(&self, roots: usize, n_det: usize) -> usize {
        let mm = self.space.n_mo().pow(2);
        self.xms_arrays_len(roots, n_det) + (roots + 1 + self.space.counts.aux) * mm
    }

    /// The `(device, pinned)` doubles of scratch [`xdw_energy`] takes over
    /// `roots` roots: the larger of [`Functional::xms_scratch`]'s and the
    /// frames'.
    ///
    /// # Errors
    /// [`Functional::xms_scratch`]'s.
    pub fn xdw_scratch(
        &self,
        roots: usize,
        n_det: usize,
        width: usize,
        mut lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<(usize, usize)> {
        let (device, pinned) = self.xms_scratch(roots, n_det, width, &mut lwork)?;
        let (frame, frame_pinned) = self.frame_scratch(lwork)?;
        Ok((device.max(frame), pinned.max(frame_pinned)))
    }

    /// The `(device, pinned)` doubles of scratch a state's frame takes:
    /// [`own_frame`]'s eigensolves past the Fock's, and [`turn`]'s half.
    ///
    /// # Errors
    /// `lwork`'s.
    pub(in crate::caspt2) fn frame_scratch(
        &self,
        lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<(usize, usize)> {
        let mm = self.space.n_mo().pow(2);
        let canonical = 2 * mm + canonicalize_scratch(&self.space, self.space.n_mo(), lwork)?;
        Ok((canonical.max(mm * self.space.counts.aux), mm))
    }
}

/// Evaluates XDW's functional, or RMS's, at `at`, whose vectors are the
/// average's roots side by side, on `gpu`'s stream; returns ω, `n²` with
/// state I's weights in row I, and the rest as
/// [`xms_energy`](super::xms_energy)'s.
///
/// f_I is state I's own Fock, over D_I = Σ_J ω_IJ γ_J̃ and in the frame R_I
/// that `form` gives, a constant of the functional. H_ĨĨ is
/// `heff.reference`'s diagonal, without the nuclear repulsion, which ω does
/// not see.
///
/// `arrays` holds [`Functional::xdw_arrays_len`] doubles and `ends`
/// [`Functional::xdw_scratch`]'s, its two flags' ends two `i32` each.
///
/// # Errors
/// [`xms_energy`](super::xms_energy)'s; a failed eigensolve of
/// [`Frames::Canonical`], under its state's context.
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
#[debug_requires(
    le!(1, form.weights.len()) && eq!(at.vectors.len() % form.weights.len(), 0),
    "one vector a weight"
)]
#[debug_requires(
    le!(
        f.xdw_arrays_len(form.weights.len(), at.vectors.len() / form.weights.len()),
        arrays.len()
    ),
    "arrays holds every array"
)]
#[track_caller]
pub fn xdw_energy<H, I>(
    gpu: &GpuResources,
    f: &Functional,
    at: &Point<'_>,
    form: Dynamic<'_>,
    options: &Options,
    arrays: &mut impl DeviceSliceMut<f64>,
    ends: Ends<'_, H, I, impl DeviceSliceMut<f64>, impl DeviceSliceMut<i32>>,
) -> Result<(Vec<f64>, XmsEnergy)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (n, mm) = (form.weights.len(), f.space.n_mo().pow(2));
    let n_det = at.vectors.len() / n;
    let mut stages = Stages {
        gpu,
        f,
        options,
        ends,
    };
    let (mut arrays, mut rest) = split_at_mut(arrays, f.arrays_len());
    let (mut rotated, mut rest) = split_at_mut(&mut rest, n * n_det);
    let (mut frames, mut rest) = split_at_mut(&mut rest, n * mm);
    let (mut h, mut rest) = split_at_mut(&mut rest, mm);
    let mut b = part_mut(&mut rest, 0, mm * f.space.counts.aux);

    // U, R and the rotated roots over f^SA, then ω and every γ_J̃.
    let average = stages.average(at, form.weights, &mut arrays, &mut rotated)?;
    let omega = xdw::weights(&average.diagonal(), form.zeta);
    let turned = Point {
        vectors: part(&rotated, 0, n * n_det),
        ..*at
    };
    let gammas = stages.gammas(&turned, n)?;

    // Each rotated state in its frame, then its column of C.
    let mut c: Vec<f64> = std::iter::repeat_n(0.0, n * n).collect();
    let mut state = |j: usize| -> Result<Solution> {
        let density = average_dm1(&gammas, &omega[j * n..(j + 1) * n]);
        let mut r = part_mut(&mut frames, j * mm, mm);
        match form.frames {
            Frames::Canonical => stages.canonical_frame(at, &density, &mut h, &mut r)?,
            Frames::Fixed(given) => gpu
                .stream()
                .copy_device(&mut r, &part(&given, j * mm, mm))?,
        }
        let onto = [&mut h, &mut b];
        turn(
            gpu,
            &f.space,
            &r,
            Turn::Into,
            [&at.h, &at.b],
            stages.ends.scratch,
            onto,
        )?;
        let there = Point {
            h: part(&h, 0, mm),
            b: part(&b, 0, b.len()),
            ..*at
        };
        let canonical = stages.orbitals(&there, &density, &mut arrays)?;
        stages.state(at, &rotated, j, &canonical, &mut arrays, &mut c)
    };
    let states = (0..n)
        .map(|j| state(j).map_err(|e: Error| e.with_context(format!("caspt2 state {j}"))))
        .collect::<Result<Vec<_>>>()?;
    Ok((omega, average.energy(states, &c)))
}

impl<H, I, S, N> Stages<'_, H, I, S, N>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    S: DeviceSliceMut<f64>,
    N: DeviceSliceMut<i32>,
{
    /// The canonical core and virtual orbitals of `density`'s Fock at `at`
    /// into `r`, column-major; `fock` holds the Fock.
    #[track_caller]
    fn canonical_frame(
        &mut self,
        at: &Point<'_>,
        density: &[f64],
        fock: &mut impl DeviceSliceMut<f64>,
        r: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let m = self.f.space.n_mo();
        self.fock(at, density, fock)?;
        let (mut c, mut rest) = split_at_mut(self.ends.scratch, m * m);
        let (mut out, mut work) = split_at_mut(&mut rest, m * m);
        fb_recipes::identity(self.gpu, m, &mut c)?;
        let (_, host, host_info) = canonicalize(
            self.gpu,
            &self.f.space,
            m,
            fock,
            &mut c,
            r,
            &mut out,
            &mut work,
            self.ends.info,
            fb_mcscf::home(self.ends.host, "caspt2 functional's"),
            fb_mcscf::home(self.ends.host_info, "the flags'"),
        )?;
        (*self.ends.host, *self.ends.host_info) = (Some(host), Some(host_info));
        Ok(())
    }
}

/// The core and virtual rotation R that makes canonical the Fock of `at`'s
/// one state over its own γ, into `r`, column-major; `arrays` (at least
/// [`Functional::arrays_len`]) holds the state's RDMs and `fock` the Fock
/// after. `ends` holds [`Functional::energy_scratch`]'s and
/// [`Functional::frame_scratch`]'s, the flags' two `i32` each.
///
/// # Errors
/// A failed eigensolve's `Numerical`; an enqueue's or a read's failure.
#[track_caller]
pub(in crate::caspt2) fn own_frame<H, I>(
    gpu: &GpuResources,
    f: &Functional,
    at: &Point<'_>,
    arrays: &mut impl DeviceSliceMut<f64>,
    fock: &mut impl DeviceSliceMut<f64>,
    r: &mut impl DeviceSliceMut<f64>,
    ends: Ends<'_, H, I, impl DeviceSliceMut<f64>, impl DeviceSliceMut<i32>>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let mut stages = Stages {
        gpu,
        f,
        options: &Options::default(),
        ends,
    };
    let gamma = stages.rdms(at, arrays)?;
    stages.canonical_frame(at, &gamma, fock, r)
}

/// Rᵀ x R into `onto`, or at [`Turn::Back`] R x Rᵀ added onto it, of `from`'s
/// two, an `n_mo²` matrix and an `n_mo² n_aux` stack in B's layout, `r`
/// column-major. `half` holds `n_mo² n_aux`.
///
/// # Errors
/// [`turn_b`]'s and [`congruence`](fb_recipes::congruence)'s.
#[track_caller]
pub(in crate::caspt2) fn turn(
    gpu: &GpuResources,
    space: &Space,
    r: &impl DeviceSlice<f64>,
    way: Turn,
    from: [&Part<'_, f64>; 2],
    half: &mut impl DeviceSliceMut<f64>,
    onto: [&mut PartMut<'_, f64>; 2],
) -> Status {
    let m = space.n_mo();
    let [matrix, stack] = onto;
    let (left, right, keep) = match way {
        Turn::Into => (OP_T, OP_N, 0.0),
        Turn::Back => (OP_N, OP_T, 1.0),
    };
    fb_recipes::congruence(
        gpu,
        (m, m, m, m),
        (left, r),
        from[0],
        (right, r),
        (1.0, keep),
        &mut part_mut(half, 0, m * m),
        matrix,
    )?;
    turn_b(gpu, space, from[1], r, way, half, stack)
}
