//! Runs a state average's functional E\[W\] backwards ([`xms_adjoint`]),
//! from its rotated states' solves to its bars on h, B, f^SA and the
//! roots' CI vectors (`docs/caspt2_gradient.md`, "The multistate
//! functional" and "XMS").
//!
//! In order, at a symmetric W over the rotated states:
//!
//! 1. **Each ket J̃** ([`Ket`]): its RDMs and dm4f again, the couplings'
//!    bars at y_J held with `s̄_J = Σ_{I≠J} W_IJ V^(IJ)`, then
//!    [`energy_adjoint`] of `W_JJ E2(y_J) + s̄_J·y_J`. Together they are
//!    the whole of what column J of C owes, onto ỹ̄, F^I, h, Λ and f̄.
//! 2. F^I's bar from the couplings, every ket's sum, onto h and Λ.
//! 3. **The roots** ([`Roots`]): `ȳ += ỹ̄ Uᵀ`, `Ū = 2 R U W + cᵀ ỹ̄` and U's
//!    adjoint, onto f̄'s active block and ȳ.
//!
//! **Three shares are the caller's**, each owed once to a whole gradient:
//! the reference block's, `Σ_IJ V_IJ R_IJ` at [`AverageReversed::mix`]
//! held; Φ's, at z = f̄ and the average's γ; and that Φ's on the weights,
//! `p_r = ⟨𝒲, γ_r⟩`, since E\[W\] reads them through γ_SA alone.
//!
//! The bases turn with their metrics as [`energy_adjoint`]'s do.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::Parity;
use fb_ci::sigma::{Layout, Sigma, SigmaSpans};
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, Part, PartMut, part,
    part_mut, split_at_mut,
};

use super::reverse::inactive_adjoint;
use super::stages::{Stages, inputs_of};
use super::{
    Built, Ends, EnergyBars, Forward, Functional, Point, Reversed, Seed, XmsEnergy, energy_adjoint,
};
use crate::caspt2::xms_adjoint::{
    KetCouplings, KetCouplingsBars, ModelFock, ModelFockBars, couplings_adjoint,
    couplings_adjoint_scratch, model_fock_adjoint, model_fock_adjoint_scratch, rotate_adjoint,
    rotation_adjoint,
};
use crate::caspt2::{Canonical, Options, Solution};

/// What [`xms_energy`](super::xms_energy) left of an average, beside its
/// arrays.
#[derive(Clone, Copy)]
pub struct AverageForward<'a> {
    /// Where it was evaluated, the roots side by side.
    pub at: &'a Point<'a>,
    /// What it returned.
    pub energy: &'a XmsEnergy,
}

/// The bars [`xms_adjoint`] adds onto, on gpu0; the caller zeroes them.
pub struct AverageBars<'a> {
    /// h̄, `n_mo²`, symmetric.
    pub h: PartMut<'a, f64>,
    /// Λ in B's layout, each Λ_L left symmetric whole, what it held among
    /// it.
    pub lambda: PartMut<'a, f64>,
    /// f̄ of f^SA, `n_mo²`, symmetric: every state's and U's, which reads
    /// the active block; the frozen core's rows and columns take nothing.
    pub fock: PartMut<'a, f64>,
    /// ȳ, the roots' CI vectors' layout, raw. Like [`EnergyBars::vector`]
    /// it is the derivative among orthonormal roots of one spin.
    pub vectors: PartMut<'a, f64>,
}

/// What [`xms_adjoint`] works in.
pub struct AverageWork<'a, 'b, H, A, S> {
    /// The arrays [`xms_energy`](super::xms_energy) wrote, its last state's
    /// run written over.
    pub arrays: &'a mut A,
    /// A sigma over the roots' strings, left holding f^SA's f_tu as its
    /// one-body operator.
    pub sigma: &'a mut Sigma<'b>,
    /// The pinned doubles.
    pub host: &'a mut Option<H>,
    /// The device doubles, [`Functional::xms_adjoint_scratch`]'s both.
    pub scratch: &'a mut S,
}

/// What [`xms_adjoint`] reports beside its bars.
#[derive(Clone, Debug, PartialEq)]
pub struct AverageReversed {
    /// V = U W Uᵀ over the input roots, `n²`, symmetric: the density the
    /// reference block R is weighted with, its diagonal the roots' mix and
    /// its off-diagonal the pairs'.
    pub mix: Vec<f64>,
    /// Each rotated state's.
    pub states: Vec<Reversed>,
}

impl Functional {
    /// The `(device, pinned)` doubles of scratch [`xms_adjoint`] takes over
    /// `roots` roots of `n_det` determinants, the RDMs' tiles `width` of
    /// them wide (clamped to `[1, n_det]`), beside `sigma`'s table: ỹ̄ and
    /// F^I's bar, and the most of a state's RDMs, its couplings' adjoint,
    /// [`Functional::energy_adjoint_scratch`]'s and U's.
    ///
    /// ```
    /// use fb_ci::sigma::SigmaSpans;
    /// use fb_ci::strings::StringSet;
    /// use fb_core_gpu::budget::Layout;
    /// use fb_mrpt::caspt2::adjoint::Functional;
    /// use fb_mrpt::caspt2::{Shift, Space};
    /// use fb_mrpt::integrals::Counts;
    ///
    /// let space = Space { counts: Counts { aux: 10, core: 2, act: 2, virt: 3 }, frozen: 0 };
    /// let f = Functional { space, shift: Shift::None };
    /// let set = StringSet::new(2, 1).unwrap();
    /// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
    /// let (device, pinned) = f.xms_adjoint_scratch(3, 4, 4, &sigma).unwrap();
    /// let (one, host) = f.energy_adjoint_scratch(4, 4).unwrap();
    /// // ỹ̄ and F^I's bar beside a state's.
    /// assert!(device >= 3 * 4 + 7 * 7 + one && pinned >= host);
    /// ```
    ///
    /// # Errors
    /// `InvalidConfig` for counts past the BLAS's 32-bit dispatch.
    pub fn xms_adjoint_scratch(
        &self,
        roots: usize,
        n_det: usize,
        width: usize,
        sigma: &SigmaSpans,
    ) -> Result<(usize, usize)> {
        let of_u = model_fock_adjoint_scratch(roots, self.space.counts.act, sigma);
        self.average_scratch(roots, n_det, width, of_u.into())
    }

    /// [`xms_adjoint_scratch`](Self::xms_adjoint_scratch)'s, U's
    /// adjoint taking the `[device, pinned]` doubles `of_u`.
    pub(super) fn average_scratch(
        &self,
        roots: usize,
        n_det: usize,
        width: usize,
        of_u: [usize; 2],
    ) -> Result<(usize, usize)> {
        let small = roots * roots;
        let stages = [
            self.energy_scratch(n_det, width, |_| Ok(0))?,
            self.energy_adjoint_scratch(n_det, width)?,
            couplings_adjoint_scratch(&self.space, n_det, Parity::None)?,
            of_u.into(),
            (small, small),
        ];
        let most = |of: fn(&(usize, usize)) -> usize| stages.iter().map(of).max().unwrap_or(0);
        let held = roots * n_det + self.space.n_mo().pow(2);
        Ok((held + most(|s| s.0), most(|s| s.1)))
    }
}

/// The `[device, pinned]` doubles `model_fock_adjoint` takes over `roots`
/// roots of `sigma`, as [`model_fock_adjoint_scratch`]'s.
pub(super) fn of_u(f: &Functional, roots: usize, sigma: &Sigma<'_>) -> [usize; 2] {
    let small = roots.max(f.space.counts.act).pow(2);
    [
        roots * sigma.dim(Layout::Full) + sigma.scratch_len(Layout::Full).max(small),
        sigma.staging_len().max(small),
    ]
}

/// One ket J̃ of E\[W\]'s couplings and its own solve, over the frame whose
/// orbitals' arrays the call is given.
pub(super) struct Ket<'a> {
    pub(super) gpu: &'a GpuResources,
    pub(super) f: &'a Functional,
    pub(super) options: &'a Options,
    /// The frame's `(h, B)`; its vectors are not read.
    pub(super) at: Point<'a>,
    /// The frame's Fock's diagonal and f_tu.
    pub(super) canonical: &'a Canonical,
    /// The rotated states' CI vectors side by side.
    pub(super) rotated: Part<'a, f64>,
    /// W, `n²`.
    pub(super) weights: &'a [f64],
    /// J.
    pub(super) ket: usize,
    pub(super) solution: &'a Solution,
}

/// The bars a [`Ket`] adds onto: its frame's h̄, Λ and f̄, and its frame's
/// F^I's from the couplings, raw, which the caller takes down
/// ([`inactive_adjoint`]); and ỹ̄ of every rotated state.
pub(super) struct KetBars<'a> {
    pub(super) h: PartMut<'a, f64>,
    pub(super) lambda: PartMut<'a, f64>,
    pub(super) fock: PartMut<'a, f64>,
    pub(super) inactive: PartMut<'a, f64>,
    pub(super) rotated: PartMut<'a, f64>,
}

impl Ket<'_> {
    /// The bars of `W_JJ C_JJ + Σ_{I≠J} W_IJ C_IJ`, `arrays` holding the
    /// frame's orbitals' run and lending the state's.
    #[track_caller]
    pub(super) fn adjoint<H>(
        &self,
        arrays: &mut impl DeviceSliceMut<f64>,
        mut bars: KetBars<'_>,
        host: &mut Option<H>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Reversed>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let (space, n) = (&self.f.space, self.weights.len().isqrt());
        let n_det = self.rotated.len() / n;
        let at = Point {
            vectors: part(&self.rotated, self.ket * n_det, n_det),
            ..self.at
        };
        // No eigensolve runs, so there is no flag's end.
        let mut stages = Stages {
            gpu: self.gpu,
            f: self.f,
            options: self.options,
            ends: Ends {
                host: &mut *host,
                host_info: &mut None::<()>,
                scratch: &mut *scratch,
                info: &mut (),
            },
        };
        let gamma = stages.rdms(&at, arrays)?;
        stages.contracted(&at, arrays)?;
        let built = Built {
            functional: *self.f,
            arrays: part(arrays, 0, self.f.arrays_len()),
            diagonal: self.canonical.clone(),
            e0: self.canonical.e0(&gamma),
        };

        // The couplings first: the state's own reverse symmetrizes Λ.
        let frame = inputs_of(space, arrays, self.canonical, built.e0);
        let couplings = KetCouplings {
            frame: &frame,
            alpha: at.alpha,
            beta: at.beta,
            parity: at.parity,
            rotated: part(&self.rotated, 0, self.rotated.len()),
            weights: self.weights,
            ket: self.ket,
            solution: self.solution,
        };
        let onto = KetCouplingsBars {
            rotated: &mut bars.rotated,
            inactive: &mut bars.inactive,
        };
        let lambda = (&mut bars.lambda, space.frozen);
        let seed = couplings_adjoint(self.gpu, &couplings, onto, lambda, host, scratch)?;

        energy_adjoint(
            self.gpu,
            &Forward {
                at: &at,
                built: &built,
                solution: self.solution,
            },
            &Seed {
                weight: self.weights[self.ket * (n + 1)],
                outside: (n > 1).then_some(&seed.amplitudes),
                dropped: Some(&seed.dropped),
            },
            self.options,
            &mut EnergyBars {
                h: bars.h,
                lambda: bars.lambda,
                fock: bars.fock,
                vector: part_mut(&mut bars.rotated, self.ket * n_det, n_det),
            },
            host,
            scratch,
        )
    }
}

/// The rotation's and the reference block's way back, at the symmetric
/// `weights` over H_ĨJ̃.
pub(super) struct Roots<'a> {
    pub(super) gpu: &'a GpuResources,
    pub(super) f: &'a Functional,
    pub(super) state: &'a AverageForward<'a>,
    /// `n²`: W, and with H̄ on its diagonal where ω is differentiated.
    pub(super) weights: &'a [f64],
}

impl Roots<'_> {
    /// `rotated_bar`, ỹ̄, onto ȳ, and Ū's F̄ onto f^SA's f̄ and ȳ; returns V.
    #[track_caller]
    pub(super) fn adjoint<H>(
        &self,
        rotated_bar: &impl DeviceSlice<f64>,
        fock: &mut PartMut<'_, f64>,
        vectors: &mut PartMut<'_, f64>,
        sigma: &mut Sigma<'_>,
        host: &mut Option<H>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Vec<f64>>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let (gpu, at, energy, w) = (self.gpu, self.state.at, self.state.energy, self.weights);
        let (u, n) = (&energy.rotation, energy.model.len());
        let mut u_bar = rotate_adjoint(gpu, u, &at.vectors, rotated_bar, vectors, host, scratch)?;
        // 2 R U W is 2 U H̃ W, H̃ = Uᵀ R U the forward's.
        let of = |ji: usize, kl: usize| {
            let (j, i, k, l) = (ji / n, ji % n, kl / n, kl % n);
            2.0 * u[j * n + k] * energy.heff.reference[kl] * w[l * n + i]
        };
        for (ji, x) in u_bar.iter_mut().enumerate() {
            *x += (0..n * n).map(|kl| of(ji, kl)).sum::<f64>();
        }
        let seed = rotation_adjoint(&energy.model, u, &u_bar)?;
        let model = ModelFock {
            space: &self.f.space,
            alpha: at.alpha,
            beta: at.beta,
            vectors: part(&at.vectors, 0, at.vectors.len()),
            dm1: &energy.gammas,
            f_act: &energy.canonical.f_act,
        };
        let bars = ModelFockBars { fock, vectors };
        model_fock_adjoint(gpu, sigma, &model, &seed, bars, host, scratch)?;

        // V, each pair of entries one sum.
        let entry = |k: usize, l: usize| -> f64 {
            (0..n * n)
                .map(|ij| u[k * n + ij / n] * w[ij] * u[l * n + ij % n])
                .sum()
        };
        Ok((0..n * n)
            .map(|kl| entry((kl / n).max(kl % n), (kl / n).min(kl % n)))
            .collect())
    }
}

/// Adds the bars of E\[W\] = Σ_IJ W_IJ H_ĨJ̃ at the symmetric `w` onto
/// `bars` (the module's), and returns V = U W Uᵀ with each rotated state's
/// λ.
///
/// `w` is over the rotated states, `n²`, its trace any: an adiabatic
/// state's is its eigenvector's square, a coupling's the pair's symmetric
/// product. The bars are linear in it.
///
/// The derivative of E\[W\] along (h, B, c, w) is that of the bars, of
/// `Σ_IJ V_IJ R_IJ` at V held and of Φ = ⟨f̄, f^SA⟩ at f̄ held.
///
/// The forward's solutions, bases and orbitals' arrays are read as they
/// stand, a state's RDMs and dm4f built again. Each multipliers' solve
/// stops at `options`, as [`energy_adjoint`]'s.
///
/// # Errors
/// `InvalidConfig` for a scratch or a host end under
/// [`Functional::xms_adjoint_scratch`]'s, before anything is enqueued;
/// [`rotation_adjoint`]'s `Numerical` for a degenerate pair of φ;
/// [`energy_adjoint`]'s and [`couplings_adjoint`]'s for a rotated state,
/// which the context names; an enqueue's or a read's failure, the bars then
/// unspecified.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(
    eq!(state.energy.states.len(), state.energy.model.len())
        && eq!(w.len(), state.energy.model.len().pow(2)),
    "a solve a rotated state, and W n × n"
)]
#[debug_requires(
    (0..w.len().isqrt()).all(|i| (0..i).all(|j| {
        (w[i * w.len().isqrt() + j] - w[j * w.len().isqrt() + i]).abs() <= 1e-12
    })),
    "W is symmetric"
)]
#[debug_requires(
    eq!(bars.h.len(), state.at.h.len())
        && eq!(bars.lambda.len(), state.at.b.len())
        && eq!(bars.fock.len(), state.at.h.len())
        && eq!(bars.vectors.len(), state.at.vectors.len()),
    "each bar is its input's length"
)]
#[debug_requires(
    eq!(state.at.vectors.len(), state.energy.model.len() * work.sigma.dim(Layout::Full)),
    "the sigma is over the roots' strings"
)]
#[debug_requires(
    le!(f.arrays_len() + state.at.vectors.len(), work.arrays.len()),
    "arrays is the forward's"
)]
#[track_caller]
pub fn xms_adjoint<H>(
    gpu: &GpuResources,
    f: &Functional,
    state: &AverageForward<'_>,
    w: &[f64],
    options: &Options,
    bars: &mut AverageBars<'_>,
    work: AverageWork<'_, '_, H, impl DeviceSliceMut<f64>, impl DeviceSliceMut<f64>>,
) -> Result<AverageReversed>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let (at, energy, space) = (state.at, state.energy, &f.space);
    let (n, mm, all) = (energy.model.len(), space.n_mo().pow(2), at.vectors.len());
    let AverageWork {
        arrays,
        sigma,
        host,
        scratch,
    } = work;
    let (need, pinned) = f.average_scratch(n, all / n, 1, of_u(f, n, sigma))?;
    let end = host.as_ref().map_or(0, HostSlice::len);
    if scratch.len() < need || end < pinned {
        return Err(Error::config(format!(
            "caspt2 xms_adjoint: its scratch is {} doubles and its host end {end}, under the \
             {need} and {pinned} it takes",
            scratch.len()
        )));
    }
    let (mut arrays, rest) = split_at_mut(arrays, f.arrays_len());
    let (mut rotated_bar, mut scratch) = split_at_mut(scratch, all);
    let (mut inactive_bar, mut scratch) = split_at_mut(&mut scratch, mm);
    gpu.stream().zero(&mut rotated_bar)?;
    gpu.stream().zero(&mut inactive_bar)?;

    let states = (0..n)
        .map(|ket| {
            let onto = KetBars {
                h: part_mut(&mut bars.h, 0, mm),
                lambda: part_mut(&mut bars.lambda, 0, at.b.len()),
                fock: part_mut(&mut bars.fock, 0, mm),
                inactive: part_mut(&mut inactive_bar, 0, mm),
                rotated: part_mut(&mut rotated_bar, 0, all),
            };
            Ket {
                gpu,
                f,
                options,
                at: *at,
                canonical: &energy.canonical,
                rotated: part(&rest, 0, all),
                weights: w,
                ket,
                solution: &energy.states[ket],
            }
            .adjoint(&mut arrays, onto, host, &mut scratch)
            .map_err(|e: Error| e.with_context(format!("caspt2 state {ket}")))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut onto = EnergyBars {
        h: part_mut(&mut bars.h, 0, mm),
        lambda: part_mut(&mut bars.lambda, 0, at.b.len()),
        fock: part_mut(&mut bars.fock, 0, mm),
        vector: part_mut(&mut bars.vectors, 0, all),
    };
    if n > 1 {
        inactive_adjoint(
            gpu,
            space,
            &at.b,
            &inactive_bar,
            &mut onto,
            host,
            &mut scratch,
        )?;
    }
    let roots = Roots {
        gpu,
        f,
        state,
        weights: w,
    };
    let mix = roots.adjoint(
        &rotated_bar,
        &mut onto.fock,
        &mut onto.vector,
        sigma,
        host,
        &mut scratch,
    )?;
    Ok(AverageReversed { mix, states })
}
