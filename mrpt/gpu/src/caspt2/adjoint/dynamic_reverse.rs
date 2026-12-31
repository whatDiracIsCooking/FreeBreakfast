//! Runs XDW's or RMS's functional E\[W\] backwards ([`xdw_adjoint`];
//! `docs/caspt2_gradient.md`, "XDW and RMS").
//!
//! In order, at a symmetric W over the rotated states:
//!
//! 1. **Each state I in its frame**: `(h_I, B_I)` and f_I again, and its
//!    [`Ket`], which is XMS's, onto h̄_I, Λ_I, f̄_I and ỹ̄.
//! 2. **Its Φ_I, the caller's** ([`DynamicState`]): f_I is a function of
//!    (h_I, B_I, D_I) of its own, and only what its bar is at, f̄_I or with
//!    the frame's z^c_I, is known outside. The caller adds Φ_I's bars onto
//!    the state's and returns 𝒲_I, its bar on D_I.
//! 3. h̄_I and Λ_I back by R_I onto h̄ and Λ, and `ω̄_IJ = ⟨𝒲_I, γ_J̃⟩`.
//! 4. ω̄ onto H_ĨĨ, H̄, and [`Roots`], which is XMS's, at `W + diag H̄`.
//!
//! R_I is a constant. One Λ_I is held at a time.
//!
//! **Two shares are left to the caller**: the reference block's, as XMS's,
//! and that of Φ^SA at z = [`AverageBars::fock`], the model Fock's bar on
//! f^SA alone, whose 𝒲 is all E\[W\] owes to the weights.

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::sigma::{Layout, Sigma, SigmaSpans};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, OP_T, Part, PartMut,
    blas_extent, part, part_mut, split_at_mut,
};

use super::average_reverse::{Ket, KetBars, Roots, of_u};
use super::reverse::inactive_adjoint;
use super::stages::{Stages, orbital_lens};
use super::{
    AverageBars, AverageForward, AverageReversed, AverageWork, Ends, EnergyBars, Functional, Point,
    XmsEnergy,
};
use crate::caspt2::xms_adjoint::model_fock_adjoint_scratch;
use crate::caspt2::{Options, xdw};

/// What [`xdw_energy`](super::xdw_energy) was given and left, beside its
/// arrays.
#[derive(Clone, Copy)]
pub struct DynamicForward<'a> {
    /// The functional.
    pub functional: &'a Functional,
    /// Where it was evaluated, the roots side by side.
    pub at: &'a Point<'a>,
    /// ζ, `f64::INFINITY` at RMS.
    pub zeta: f64,
    /// ω, state I's weights in row I.
    pub omega: &'a [f64],
    /// The rest of what it returned.
    pub energy: &'a XmsEnergy,
}

/// One rotated state after its own reverse, where the caller adds Φ_I's
/// share.
pub struct DynamicState<'a, 'b, H> {
    /// I.
    pub state: usize,
    /// h_I and B_I, over the frame's orbitals, and every rotated state's CI
    /// vector.
    pub at: Point<'a>,
    /// ω_I·, the weights of D_I over those vectors.
    pub weights: &'a [f64],
    /// f_I, `n_mo²`.
    pub fock: Part<'a, f64>,
    /// h̄_I, Λ_I and f̄_I over the frame's orbitals, and ỹ̄ of every rotated
    /// state: Φ_I's are added onto all but f̄_I.
    pub bars: AverageBars<'a>,
    /// The call's sigma, to be left with any integrals.
    pub sigma: &'a mut Sigma<'b>,
    /// The call's pinned end, to be left home.
    pub host: &'a mut Option<H>,
    /// Device doubles, [`Functional::xdw_adjoint_scratch`]'s `phi` at
    /// least.
    pub scratch: PartMut<'a, f64>,
}

impl Functional {
    /// The `(device, pinned)` doubles of scratch [`xdw_adjoint`] takes over
    /// `roots` roots of `n_det` determinants, as
    /// [`Functional::xms_adjoint_scratch`]'s: its own, a frame's h̄_I, f̄_I
    /// and Λ_I beside them, and `phi`, what the caller's Φ_I takes of each.
    ///
    /// # Errors
    /// `InvalidConfig` for counts past the BLAS's 32-bit dispatch.
    pub fn xdw_adjoint_scratch(
        &self,
        roots: usize,
        n_det: usize,
        width: usize,
        sigma: &SigmaSpans,
        phi: [usize; 2],
    ) -> Result<(usize, usize)> {
        let of_u = model_fock_adjoint_scratch(roots, self.space.counts.act, sigma);
        self.dynamic_scratch([roots, n_det, width], of_u.into(), phi)
    }

    /// [`xdw_adjoint_scratch`](Self::xdw_adjoint_scratch)'s at `[roots,
    /// n_det, width]`, U's adjoint taking `of_u`.
    fn dynamic_scratch(
        &self,
        [roots, n_det, width]: [usize; 3],
        of_u: [usize; 2],
        phi: [usize; 2],
    ) -> Result<(usize, usize)> {
        let (mm, q) = (self.space.n_mo().pow(2), self.space.counts.aux);
        let (device, pinned) = self.average_scratch(roots, n_det, width, of_u)?;
        // The turns' half, and h's.
        let turns = (q * mm).max(mm);
        let device = device.max(roots * n_det + mm + turns.max(phi[0]));
        Ok((device + (2 + q) * mm, pinned.max(mm).max(phi[1])))
    }
}

/// Every rotated state's γ_J̃ = Σ_KL U_KJ U_LJ γ^KL, `n_act²` each.
fn rotated_dm1(energy: &XmsEnergy) -> Vec<f64> {
    let (n, u) = (energy.model.len(), &energy.rotation);
    let aa = energy.gammas.len() / (n * n);
    (0..n * aa)
        .map(|k| {
            let (j, tu) = (k / aa, k % aa);
            (0..n * n)
                .map(|kl| u[kl / n * n + j] * u[kl % n * n + j] * energy.gammas[kl * aa + tu])
                .sum()
        })
        .collect()
}

/// `Λ_L += R Λ_I,L Rᵀ` for every L, both in B's layout and `r` column-major,
/// by way of `half`: the adjoint of B's turn into a frame.
fn turn_back(
    gpu: &GpuResources,
    counts: [usize; 2],
    framed: &impl DeviceSlice<f64>,
    r: &impl DeviceSlice<f64>,
    lambda: &mut impl DeviceSliceMut<f64>,
    half: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let [m, q] = counts;
    let extent = |x| blas_extent("caspt2 xdw_adjoint: Λ", x);
    let (mi, qi, mq) = (extent(m)?, extent(q)?, extent(m * q)?);
    gpu.gemm(
        OP_N, OP_T, mq, mi, mi, 1.0, framed, mq, r, mi, 0.0, half, mq,
    )?;
    gpu.gemm_strided_batched(
        OP_N,
        OP_T,
        qi,
        mi,
        mi,
        1.0,
        &*half,
        qi,
        i64::from(mq),
        r,
        mi,
        0,
        1.0,
        lambda,
        qi,
        i64::from(mq),
        mi,
    )
}

/// The arrays [`xdw_energy`](super::xdw_energy) wrote, in order.
struct Arrays<'a> {
    /// The orbitals' and a state's runs.
    runs: PartMut<'a, f64>,
    rotated: PartMut<'a, f64>,
    frames: PartMut<'a, f64>,
    h: PartMut<'a, f64>,
    b: PartMut<'a, f64>,
}

impl Arrays<'_> {
    /// `at` in the last state's frame, over the rotated vectors.
    fn framed<'b>(&'b self, at: &Point<'b>) -> Point<'b> {
        Point {
            h: part(&self.h, 0, self.h.len()),
            b: part(&self.b, 0, self.b.len()),
            vectors: part(&self.rotated, 0, self.rotated.len()),
            ..*at
        }
    }
}

/// What a state's reverse adds onto: its frame's bars, and ỹ̄ with F^I's
/// raw bar.
struct Framed<'a> {
    h: PartMut<'a, f64>,
    fock: PartMut<'a, f64>,
    lambda: PartMut<'a, f64>,
    rotated: PartMut<'a, f64>,
    inactive: PartMut<'a, f64>,
}

impl Framed<'_> {
    /// The frame's bars, and ỹ̄.
    fn bars(&mut self) -> AverageBars<'_> {
        let [h, fock, lambda, all] =
            [&self.h, &self.fock, &self.lambda, &self.rotated].map(DeviceSlice::len);
        AverageBars {
            h: part_mut(&mut self.h, 0, h),
            lambda: part_mut(&mut self.lambda, 0, lambda),
            fock: part_mut(&mut self.fock, 0, fock),
            vectors: part_mut(&mut self.rotated, 0, all),
        }
    }
}

/// The states' reverses, each in its frame.
struct States<'a> {
    gpu: &'a GpuResources,
    state: &'a DynamicForward<'a>,
    options: &'a Options,
    /// W.
    weights: &'a [f64],
    /// γ_J̃.
    gammas: &'a [f64],
}

impl States<'_> {
    /// State `i`'s frame into `arrays`: h_I, B_I and the orbitals' run.
    /// Then its solve's and its couplings' bars onto `bars`, whose frame's
    /// are zeroed first.
    #[track_caller]
    fn adjoint<H>(
        &self,
        i: usize,
        arrays: &mut Arrays<'_>,
        bars: &mut Framed<'_>,
        host: &mut Option<H>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<super::Reversed>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let (gpu, f, at) = (self.gpu, self.state.functional, self.state.at);
        let (n, mm) = (self.state.energy.model.len(), at.h.len());
        let aa = self.gammas.len() / n;
        for bar in [
            &mut bars.h,
            &mut bars.fock,
            &mut bars.lambda,
            &mut bars.inactive,
        ] {
            gpu.stream().zero(bar)?;
        }
        let omega = &self.state.omega[i * n..(i + 1) * n];
        let density: Vec<f64> = (0..aa)
            .map(|tu| (0..n).map(|j| omega[j] * self.gammas[j * aa + tu]).sum())
            .collect();
        // No eigensolve runs, so there is no flag's end.
        let mut stages = Stages {
            gpu,
            f,
            options: self.options,
            ends: Ends {
                host: &mut *host,
                host_info: &mut None::<()>,
                scratch: &mut *scratch,
                info: &mut (),
            },
        };
        let r = part(&arrays.frames, i * mm, mm);
        stages.turn(at, &r, &mut arrays.h, &mut arrays.b)?;
        let there = Point {
            h: part(&arrays.h, 0, mm),
            b: part(&arrays.b, 0, at.b.len()),
            ..*at
        };
        let canonical = stages.orbitals(&there, &density, &mut arrays.runs)?;
        let all = bars.rotated.len();
        let onto = KetBars {
            h: part_mut(&mut bars.h, 0, mm),
            lambda: part_mut(&mut bars.lambda, 0, at.b.len()),
            fock: part_mut(&mut bars.fock, 0, mm),
            inactive: part_mut(&mut bars.inactive, 0, mm),
            rotated: part_mut(&mut bars.rotated, 0, all),
        };
        let reversed = Ket {
            gpu,
            f,
            options: self.options,
            at: there,
            canonical: &canonical,
            rotated: part(&arrays.rotated, 0, all),
            weights: self.weights,
            ket: i,
            solution: &self.state.energy.states[i],
        }
        .adjoint(&mut arrays.runs, onto, host, scratch)?;
        if n > 1 {
            let mut onto = EnergyBars {
                h: part_mut(&mut bars.h, 0, mm),
                lambda: part_mut(&mut bars.lambda, 0, at.b.len()),
                fock: part_mut(&mut bars.fock, 0, mm),
                vector: part_mut(&mut bars.rotated, 0, all),
            };
            let raw = &bars.inactive;
            inactive_adjoint(gpu, &f.space, &there.b, raw, &mut onto, host, scratch)?;
        }
        Ok(reversed)
    }

    /// State `i`'s h̄_I and Λ_I back by R_I onto `h` and `lambda`.
    fn back(
        &self,
        r: &impl DeviceSlice<f64>,
        framed: &Framed<'_>,
        h: &mut PartMut<'_, f64>,
        lambda: &mut PartMut<'_, f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let space = &self.state.functional.space;
        let (m, q) = (space.n_mo(), space.counts.aux);
        fb_recipes::congruence(
            self.gpu,
            (m, m, m, m),
            (OP_N, r),
            &framed.h,
            (OP_T, r),
            (1.0, 1.0),
            &mut part_mut(scratch, 0, m * m),
            h,
        )?;
        turn_back(self.gpu, [m, q], &framed.lambda, r, lambda, scratch)
    }
}

/// Adds the bars of XDW's or RMS's E\[W\] = Σ_IJ W_IJ H_ĨJ̃ onto `bars` (the
/// module's), at the symmetric `w` and at the frames R_I held.
///
/// It returns V = U (W + diag H̄) Uᵀ, of W's trace, with each rotated
/// state's λ.
///
/// `phi` runs once a state, in order, with its bars in its frame: it adds
/// those of Φ_I = ⟨z_I, f_I⟩ at a z_I held, f̄_I or f̄_I with the frame's
/// z^c_I, over D_I (`crate::nevpt2::zc::adjoint` at
/// [`DynamicState::weights`]), and returns 𝒲_I, `n_act²`.
///
/// `bars`' f̄ is f^SA's, U's share alone: at z_I = f̄_I the derivative of
/// E\[W\] along (h, B, c, w) is that of the bars, of `Σ_IJ V_IJ R_IJ` at V
/// held and of Φ^SA = ⟨f̄, f^SA⟩ at f̄ held. The bars are linear in `w`.
///
/// `work` is as [`xms_adjoint`](super::xms_adjoint)'s, its arrays
/// [`xdw_energy`](super::xdw_energy)'s, whose R_I are read and whose other
/// runs but the rotated roots' are written over, and its scratch
/// [`Functional::xdw_adjoint_scratch`]'s.
///
/// # Errors
/// `InvalidConfig` for a scratch or a host end under
/// [`Functional::xdw_adjoint_scratch`]'s at no `phi`, before anything is
/// enqueued; [`xms_adjoint`](super::xms_adjoint)'s; `phi`'s, under its
/// state's context.
///
/// # Panics
/// If the host end is not home: an earlier read failed and took it.
#[debug_requires(
    eq!(state.energy.states.len(), state.energy.model.len())
        && eq!(w.len(), state.energy.model.len().pow(2))
        && eq!(state.omega.len(), w.len()),
    "a solve a rotated state, W and ω n × n"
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
    le!(
        state.functional.xdw_arrays_len(
            state.energy.model.len(),
            state.at.vectors.len() / state.energy.model.len()
        ),
        work.arrays.len()
    ),
    "arrays is the forward's"
)]
#[track_caller]
pub fn xdw_adjoint<H>(
    gpu: &GpuResources,
    state: &DynamicForward<'_>,
    w: &[f64],
    options: &Options,
    bars: &mut AverageBars<'_>,
    work: AverageWork<'_, '_, H, impl DeviceSliceMut<f64>, impl DeviceSliceMut<f64>>,
    mut phi: impl FnMut(DynamicState<'_, '_, H>) -> Result<Vec<f64>>,
) -> Result<AverageReversed>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let (f, at, energy) = (state.functional, state.at, state.energy);
    let (n, mm, all) = (energy.model.len(), at.h.len(), at.vectors.len());
    let AverageWork {
        arrays,
        sigma,
        host,
        scratch,
    } = work;
    let (need, pinned) = f.dynamic_scratch([n, all / n, 1], of_u(f, n, sigma), [0; 2])?;
    let end = host.as_ref().map_or(0, HostSlice::len);
    if scratch.len() < need || end < pinned {
        return Err(Error::config(format!(
            "caspt2 xdw_adjoint: its scratch is {} doubles and its host end {end}, under the \
             {need} and {pinned} it takes",
            scratch.len()
        )));
    }
    let (runs, mut rest) = split_at_mut(arrays, f.arrays_len());
    let (rotated, mut rest) = split_at_mut(&mut rest, all);
    let (frames, mut rest) = split_at_mut(&mut rest, n * mm);
    let (h, mut rest) = split_at_mut(&mut rest, mm);
    let mut arrays = Arrays {
        runs,
        rotated,
        frames,
        h,
        b: part_mut(&mut rest, 0, at.b.len()),
    };
    let (rotated, mut rest) = split_at_mut(scratch, all);
    let (h, mut rest) = split_at_mut(&mut rest, mm);
    let (fock, mut rest) = split_at_mut(&mut rest, mm);
    let (inactive, mut rest) = split_at_mut(&mut rest, mm);
    let (lambda, mut scratch) = split_at_mut(&mut rest, at.b.len());
    let mut framed = Framed {
        h,
        fock,
        lambda,
        rotated,
        inactive,
    };
    gpu.stream().zero(&mut framed.rotated)?;

    let gammas = rotated_dm1(energy);
    let states = States {
        gpu,
        state,
        options,
        weights: w,
        gammas: &gammas,
    };
    let [skip, len, ..] = orbital_lens(&f.space);
    let mut one = |i: usize| {
        let reversed = states.adjoint(i, &mut arrays, &mut framed, host, &mut scratch)?;
        let room = scratch.len();
        let own = phi(DynamicState {
            state: i,
            at: arrays.framed(at),
            weights: &state.omega[i * n..(i + 1) * n],
            fock: part(&arrays.runs, skip, len),
            bars: framed.bars(),
            sigma: &mut *sigma,
            host: &mut *host,
            scratch: part_mut(&mut scratch, 0, room),
        })?;
        let r = part(&arrays.frames, i * mm, mm);
        states.back(&r, &framed, &mut bars.h, &mut bars.lambda, &mut scratch)?;
        // ω̄_IJ = ⟨𝒲_I, γ_J̃⟩.
        let row: Vec<f64> = (gammas.chunks(own.len()))
            .map(|g| g.iter().zip(&own).map(|(g, w)| g * w).sum())
            .collect();
        Ok((reversed, row))
    };
    let (reversed, omega_bar): (Vec<_>, Vec<_>) = (0..n)
        .map(|i| one(i).map_err(|e: Error| e.with_context(format!("caspt2 state {i}"))))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .unzip();

    // H_ĨĨ is the reference block's, so H̄ joins W there and nowhere else.
    let diagonal: Vec<f64> = (0..n).map(|i| energy.heff.reference[i * (n + 1)]).collect();
    let mut weights = w.to_vec();
    let bar = xdw::weights_adjoint(&diagonal, state.zeta, &omega_bar.concat());
    (weights.iter_mut().step_by(n + 1).zip(&bar)).for_each(|(w, h)| *w += h);
    let mix = Roots {
        gpu,
        f,
        state: &AverageForward { at, energy },
        weights: &weights,
    }
    .adjoint(
        &framed.rotated,
        &mut bars.fock,
        &mut bars.vectors,
        sigma,
        host,
        &mut scratch,
    )?;
    Ok(AverageReversed {
        mix,
        states: reversed,
    })
}
