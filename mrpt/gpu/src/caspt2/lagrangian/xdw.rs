//! Builds the Lagrangian of XDW- and RMS-CASPT2's E\[W\] over a state
//! average, at fixed and at dynamic weights (`docs/caspt2_gradient.md`,
//! "XDW and RMS", "Dynamic weights").
//!
//! [`Tenants::xdw_forward`] is ω and H_eff once, on tenants [`Spans::xdw`]
//! lays out; [`Tenants::xdw_lagrangian`] then takes any number of W over
//! its rotated states, as XMS's does, each in order:
//!
//! 1. **E\[W\] backwards** ([`xdw_adjoint`]), and inside it, after state I's
//!    own reverse and in its frame R_I, **its own z^c_I and Φ_I**
//!    ([`OwnFocks::inactive`]) over f_I and D_I. It leaves h̄, Λ and ȳ whole
//!    but for f^SA's share, f^SA's bar, U's alone, and V = U (W + diag H̄)
//!    Uᵀ. A coupling's fold ([`FramedMultistate::rotation`]) then adds
//!    d^XMS's bars onto ȳ and f^SA's, after every z^c_I: no f_I reads them.
//! 2. **Φ^SA** ([`Downstream::phi`]) at that bar, with no z^c: f^SA's
//!    inactive blocks define nothing here. At dynamic weights its 𝒲 gives
//!    p_r = ⟨𝒲, γ_r⟩, E\[W\]'s, every Φ's and d^XMS's whole derivative in
//!    w_r: f^SA alone reads a weight, ω, each D_I and each Φ_I through its U.
//! 3. **The multipliers** ([`Downstream::respond`]) at V, ω = tr W and
//!    [`PairRule::Whole`], as XMS's, and at dynamic weights with its mix,
//!    diag V + q + u.
//!
//! W is checked, not V, which H̄ makes no state's.

use contracts::debug_requires;
use fb_ci::rdm::Parity;
use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::Result;
use fb_core::{eq, le};
use fb_core_gpu::budget::{Layout, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_recipes::Parity::Symmetric;

use super::super::adjoint::{
    AverageBars, AverageReversed, AverageWork, Dynamic, DynamicForward, DynamicState, Ends, Frames,
    Functional, Reversed, XmsEnergy, xdw_adjoint, xdw_energy,
};
use super::super::nac::{Rotation, pt2_transition_density_scratch, rotation_bars};
#[cfg(doc)]
use super::Downstream;
use super::{GPU0, Given, Shape, Spans, Tenants, diagonal, functionals};
use crate::coupling::Pair;
use crate::functional::symmetrize as symmetrize_pairs;
use crate::integrals::{BMo, BRead, TILE_BYTES};
use crate::lagrangian::{
    Adjoints, CasPart, FockSeed, OwnBars, OwnFock, OwnFocks, PairRule, Point, Responded, Response,
    Solved, check_w,
};
use crate::zc;

/// The functional E\[W\] [`Tenants::xdw_lagrangian`] is taken of.
#[derive(Clone, Copy)]
pub struct FramedMultistate<'g> {
    /// What the forward was given.
    pub given: Given<'g>,
    /// Its ζ, `f64::INFINITY` RMS's.
    pub zeta: f64,
    /// The ω it returned, `n²`, state I's weights in row I.
    pub omega: &'g [f64],
    /// The rest it returned, the last on these tenants.
    pub energy: &'g XmsEnergy,
    /// W over the rotated states, `n²`, symmetric, of trace 1 or 0.
    pub w: &'g [f64],
    /// [`Multistate::rotation`](super::Multistate::rotation)'s.
    pub rotation: Option<&'g Pair>,
}

/// One rotated state's inactive multipliers, its z^c apart.
#[derive(Clone, Debug)]
pub struct FramedInactive {
    /// ε over every orbital of its frame, f_I's diagonal; the active ones
    /// 0.
    pub epsilon: Vec<f64>,
    /// max |z^c_I| and the smallest inactive gap.
    pub multipliers: zc::Multipliers,
    /// Φ_I = ⟨f̄_I + z^c_I, f_I⟩.
    pub phi: f64,
}

/// What [`Tenants::xdw_lagrangian`] returns beside the sums and the
/// multipliers it leaves.
#[derive(Clone, Debug)]
pub struct FramedLagrangian {
    /// V = U (W + diag H̄) Uᵀ over the input roots, `n²`.
    pub v: Vec<f64>,
    /// tr W, 1 or 0, which is tr V: the core's weight in the mix.
    pub omega: f64,
    /// Each rotated state's amplitudes' multiplier.
    pub reversed: Vec<Reversed>,
    /// Each rotated state's inactive multipliers.
    pub inactive: Vec<FramedInactive>,
    /// Φ^SA = ⟨f̄, f^SA⟩ at f^SA's bar.
    pub phi: f64,
    /// [`MultistateLagrangian::responded`](super::MultistateLagrangian::responded)'s.
    pub responded: Responded,
}

impl Spans {
    /// [`Spans::xms`]'s, for [`Tenants::xdw_forward`],
    /// [`Tenants::xdw_lagrangian`] and a coupling's other functionals: the
    /// states' frames beside its arrays.
    ///
    /// # Errors
    /// [`Spans::new`]'s.
    #[debug_requires(
        eq!(shape.alpha.n_orbitals(), f.space.counts.act)
            && eq!(shape.beta.n_orbitals(), f.space.counts.act),
        "the strings are over the active orbitals"
    )]
    #[debug_requires(!shape.turned, "the states' frames are the functional's own arrays")]
    pub fn xdw(
        device: &mut Layout,
        pinned: &mut Layout,
        f: &Functional,
        shape: &Shape<'_>,
        lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Self> {
        let dim = shape.alpha.count() * shape.beta.count();
        // The downstream's sigma, sized alone.
        let sigma = SigmaSpans::new(&mut Layout::new(), shape.alpha, shape.beta)?;
        let (phi, phi_pinned, _) =
            zc::adjoint_batched_scratch(&Self::orbitals(f, shape), shape.roots, &sigma);
        let phi = [phi, phi_pinned.max(f.space.n_mo().pow(2))];
        let forward = f.xdw_scratch(shape.roots, dim, shape.width, lwork)?;
        let back = f.xdw_adjoint_scratch(shape.roots, dim, shape.width, &sigma, phi)?;
        let density = pt2_transition_density_scratch(&f.space, dim, Parity::None)?;
        let stages = [forward, back, density];
        let most = |of: fn(&(usize, usize)) -> usize| stages.iter().map(of).max().unwrap_or(0);
        let adjoint = [most(|s| s.0), most(|s| s.1)];
        let arrays = f.xdw_arrays_len(shape.roots, dim);
        Self::laid(device, pinned, f, shape, arrays, adjoint)
    }
}

impl Tenants<'_> {
    /// ω and H_eff of XDW at `zeta`, or of RMS at `f64::INFINITY`, over the
    /// CASSCF `point`'s roots at its weights, each rotated state in the
    /// frame its own Fock is canonical in ([`Tenants::frames`]); without the
    /// nuclear repulsion.
    ///
    /// # Errors
    /// [`xdw_energy`]'s.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took a host end
    /// with it.
    #[debug_requires(le!(0.0, zeta), "ζ is not negative")]
    #[track_caller]
    pub fn xdw_forward(
        &mut self,
        held: &mut Held<'_>,
        point: &Point<'_>,
        given: &Given<'_>,
        zeta: f64,
    ) -> Result<(Vec<f64>, XmsEnergy)> {
        let _stage = scope!(info, "states");
        let lent = self.downstream.lend();
        let ends = Ends {
            host: lent.host,
            host_info: &mut self.host_info,
            scratch: lent.scratch,
            info: &mut self.info,
        };
        let form = Dynamic {
            weights: point.weights,
            zeta,
            frames: Frames::Canonical,
        };
        xdw_energy(
            held.gpu(GPU0),
            &self.f,
            &functionals(point, given),
            form,
            given.options,
            &mut self.arrays,
            ends,
        )
    }

    /// The frames R_I of the last [`Tenants::xdw_forward`] over `roots`
    /// roots, `n_mo²` a state, one after another as [`Frames::Fixed`] has
    /// them.
    #[must_use]
    pub fn frames(&self, roots: usize) -> Part<'_, f64> {
        let mm = self.f.space.n_mo().pow(2);
        let dim = self.downstream.y().len() / roots;
        part(&self.arrays, self.f.xms_arrays_len(roots, dim), roots * mm)
    }

    /// E\[W\]'s Lagrangian at the CASSCF `point`, in its canonical orbitals
    /// (the module's steps), after [`Tenants::xdw_forward`] there.
    ///
    /// [`Tenants::xms_lagrangian`]'s outputs, but that `solved`'s inactive
    /// is every rotated state's z^c, `n n_mo²`, one after another, each in
    /// its frame ([`Tenants::frames`]). Any number of W follow one forward.
    ///
    /// # Errors
    /// [`Tenants::xms_lagrangian`]'s, those of [`xdw_adjoint`] and of a
    /// state's z^c naming the state.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took a host end
    /// with it.
    #[debug_requires(
        eq!(of.energy.model.len(), point.weights.len()) && eq!(of.omega.len(), of.w.len()),
        "the forward is of the point's roots"
    )]
    #[debug_requires(
        eq!(of.given.b.len(), self.f.space.counts.aux * self.f.space.n_mo().pow(2)),
        "B is n_mo² n_aux"
    )]
    #[debug_requires(
        eq!(sums.h_bar.len(), self.f.space.n_mo().pow(2))
            && eq!(DeviceSlice::len(&*sums.lambda), of.given.b.len())
            && eq!(sums.x.len(), self.f.space.n_mo().pow(2)),
        "h̄ and X are n_mo², Λ B's length"
    )]
    #[debug_requires(
        eq!(solved.inactive.len(), point.weights.len() * self.f.space.n_mo().pow(2)),
        "a z^c a state"
    )]
    #[track_caller]
    pub fn xdw_lagrangian<
        H: DeviceSliceMut<f64>,
        L: DeviceSliceMut<f64>,
        X: DeviceSliceMut<f64>,
    >(
        &mut self,
        held: &mut Held<'_>,
        point: &Point<'_>,
        of: &FramedMultistate<'_>,
        response: Response<'_, '_, '_, '_>,
        sums: &mut Adjoints<'_, H, &mut L, X>,
        solved: &mut Solved<'_>,
    ) -> Result<FramedLagrangian> {
        let omega = check_w(of.w, point.weights)?;
        self.zero(held, sums)?;
        let (reversed, inactive) = self.framed_states(held, point, of, sums, solved.inactive)?;

        let stage = scope!(info, "the average's Fock");
        let b = BRead::Lent(BMo::Device(of.given.b));
        let bar = part(&self.fock, 0, self.fock.len());
        let weighted = response.dynamic.is_some();
        let (phi, p) = (self.downstream).phi(held, point, b, &bar, weighted, sums)?;
        drop(stage);

        let cas = CasPart {
            v: &reversed.mix,
            omega,
            pairs: PairRule::Whole,
            p: &p,
            column: 0,
        };
        let responded = (self.downstream).respond(held, point, &cas, response, sums, solved)?;
        Ok(FramedLagrangian {
            v: reversed.mix,
            omega,
            reversed: reversed.states,
            inactive,
            phi,
            responded,
        })
    }

    /// The module's step 1 onto `sums` and the tenants' ȳ, zero before, and
    /// f^SA's bar into `fock`: h̄ and Λ exactly symmetric after.
    #[track_caller]
    fn framed_states<H: DeviceSliceMut<f64>, L: DeviceSliceMut<f64>, X: DeviceSliceMut<f64>>(
        &mut self,
        held: &mut Held<'_>,
        point: &Point<'_>,
        of: &FramedMultistate<'_>,
        sums: &mut Adjoints<'_, H, &mut L, X>,
        z_c: &mut [f64],
    ) -> Result<(AverageReversed, Vec<FramedInactive>)> {
        let _stage = scope!(info, "states adjoint");
        let at = functionals(point, &of.given);
        let (mm, all, ci) = (at.h.len(), at.b.len(), at.vectors.len());
        let gpu = held.gpu(GPU0);
        gpu.stream().zero(&mut self.fock)?;
        let mut lent = self.downstream.lend();
        let mut bars = AverageBars {
            h: part_mut(sums.h_bar, 0, mm),
            lambda: part_mut(sums.lambda, 0, all),
            fock: part_mut(&mut self.fock, 0, mm),
            vectors: part_mut(&mut lent.y, 0, ci),
        };
        let forward = DynamicForward {
            functional: &self.f,
            at: &at,
            zeta: of.zeta,
            omega: of.omega,
            energy: of.energy,
        };
        let work = AverageWork {
            arrays: &mut self.arrays,
            sigma: &mut *lent.sigma,
            host: &mut *lent.host,
            scratch: &mut *lent.scratch,
        };
        let (own, act) = (&mut lent.own, self.f.space.counts.act);
        let mut inactive = Vec::new();
        let phi = |state: DynamicState<'_, '_, _>| {
            let onto = &mut z_c[state.state * mm..(state.state + 1) * mm];
            let epsilon = diagonal(state.canonical, act);
            let (one, w) = framed_phi(gpu, own, state, epsilon, onto)?;
            inactive.push(one);
            Ok(w)
        };
        let options = of.given.options;
        let reversed = xdw_adjoint(gpu, &forward, of.w, options, &mut bars, work, phi)?;
        if let Some(pair) = of.rotation {
            let rotation = Rotation {
                space: &self.f.space,
                energy: of.energy,
                pair,
                b: of.given.b,
            };
            let fock = &mut part_mut(&mut self.fock, 0, mm);
            rotation_bars(gpu, point, &rotation, pair.ediff, fock, &mut lent)?;
        }

        // The turns back round the two triangles apart: the derivative pass
        // takes both sums exactly symmetric.
        let (m, half) = (self.f.space.n_mo(), lent.scratch);
        gpu.stream()
            .copy_device(&mut part_mut(half, 0, mm), &part(sums.h_bar, 0, mm))?;
        fb_recipes::symmetrize(gpu, m, (0.5, Symmetric), &part(half, 0, mm), sums.h_bar)?;
        symmetrize_pairs(
            gpu,
            sums.lambda,
            (m, self.f.space.counts.aux),
            half,
            TILE_BYTES,
        )?;
        Ok((reversed, inactive))
    }
}

/// z^c_I and Φ_I of `state` over its `epsilon`, z^c_I into `z_c`; its 𝒲_I
/// beside.
#[track_caller]
fn framed_phi<'a>(
    gpu: &GpuResources,
    own: &mut OwnFocks<'_, 'a>,
    state: DynamicState<'_, '_, PinnedScratch<'a, f64>>,
    epsilon: Vec<f64>,
    z_c: &mut [f64],
) -> Result<(FramedInactive, Vec<f64>)> {
    let AverageBars {
        h,
        lambda,
        fock,
        vectors,
    } = state.bars;
    let of = OwnFock {
        h: state.at.h,
        b: state.at.b,
        strings: (state.at.alpha, state.at.beta),
        weights: state.weights,
        vectors: state.at.vectors,
        epsilon: &epsilon,
        seed: FockSeed {
            fock: state.fock,
            bar: part(&fock, 0, fock.len()),
        },
    };
    let onto = OwnBars {
        h_bar: h,
        lambda,
        y: vectors,
        sigma: state.sigma,
        host: state.host,
        scratch: state.scratch,
    };
    let got = own.inactive(gpu, &of, onto, z_c)?;
    let one = FramedInactive {
        epsilon,
        multipliers: got.multipliers,
        phi: got.phi,
    };
    Ok((one, got.w))
}
