//! Builds the Lagrangian of XMS-CASPT2's E\[W\] over a state average, at
//! fixed and at dynamic weights (`docs/caspt2_gradient.md`, "The multistate
//! functional", "XMS", "Dynamic weights").
//!
//! [`Tenants::xms_forward`] is H_eff once, on tenants [`Spans::xms`] lays
//! out; [`Tenants::xms_lagrangian`] then takes any number of W over its
//! rotated states, a state's ([`state()`]) or a coupling's, each in order:
//!
//! 1. **E\[W\] backwards** ([`xms_adjoint`]): h̄, Λ, f̄ over f^SA and every
//!    root's ȳ, with V = U W Uᵀ.
//! 2. **One z^c and one Φ** ([`Downstream::inactive`]), over f^SA at the
//!    average's roots and weights, at z = f̄ + z^c; and at dynamic weights
//!    p_r = ⟨𝒲, γ_r⟩, E\[W\]'s and Φ's whole derivative in w_r, f^SA being
//!    all that reads a weight; of a coupling's fold
//!    ([`Multistate::rotation`]) d^XMS's with it, f̄ being the sum's.
//! 3. **The multipliers** ([`Downstream::respond`]) at V, ω = tr W and
//!    [`PairRule::Whole`]: V turns with the input roots whatever W is, so
//!    no pair divides by a CASSCF gap. At dynamic weights ([`Response`]'s
//!    `dynamic`) the mix is diag V + q + u.
//!
//! The point is the CASSCF's in its canonical orbitals, f^SA's own frame.

use contracts::debug_requires;
use fb_ci::rdm::Parity;
use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, lt};
use fb_core_gpu::budget::Layout;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;

use super::super::EffectiveHamiltonian;
use super::super::adjoint::{
    AverageBars, AverageForward, AverageWork, Ends, Functional, Reversed, XmsEnergy, xms_adjoint,
    xms_energy,
};
#[cfg(doc)]
use super::super::nac::Folded;
use super::super::nac::{
    Pair, RotatedStates, Rotation, RotationLagrangian, RotationWork, add_transition_density,
    pt2_transition_density, pt2_transition_density_scratch, rotation_bars, rotation_lagrangian,
};
#[cfg(doc)]
use super::Downstream;
use super::{GPU0, Given, Shape, Spans, Tenants, diagonal, functionals};
use crate::nevpt2::adjoint::{BMo, BRead};
use crate::nevpt2::lagrangian::{
    self as downstream, Adjoints, CasPart, FockSeed, FockTerms, Inactive, PairRule, Point,
    Responded, Response, Solved, check_w,
};

/// Returns state `k`'s W = R_k R_kᵀ over the rotated states, `n²`, as
/// [`Tenants::xms_lagrangian`] takes it, and H_eff's smallest gap.
///
/// ```
/// use fb_mrpt::caspt2::effective_hamiltonian;
/// use fb_mrpt::caspt2::lagrangian::state;
///
/// // Two uncoupled states, the upper first.
/// let heff = effective_hamiltonian(&[-1.0, 0.0, 0.0, -1.5], &[1.0, 0.0, 0.0, 1.0], &[0.0; 4]);
/// let (w, gap) = state(&heff, 0).unwrap();
/// assert_eq!((w, gap), (vec![0.0, 0.0, 0.0, 1.0], 0.5));
/// ```
///
/// # Errors
/// `Numerical` naming both states for a state within 1e-8 hartree of
/// another.
#[debug_requires(lt!(k, heff.energies.len()), "one of the states")]
pub fn state(heff: &EffectiveHamiltonian, k: usize) -> Result<(Vec<f64>, f64)> {
    let n = heff.energies.len();
    let columns: Vec<f64> = (0..n * n)
        .map(|at| heff.vectors[at % n * n + at / n])
        .collect();
    downstream::state(&heff.energies, &columns, k)
}

/// The functional E\[W\] [`Tenants::xms_lagrangian`] is taken of.
#[derive(Clone, Copy)]
pub struct Multistate<'g> {
    /// What the forward was given.
    pub given: Given<'g>,
    /// What it returned, the last on these tenants.
    pub energy: &'g XmsEnergy,
    /// W over the rotated states, `n²`, symmetric, of trace 1 or 0.
    pub w: &'g [f64],
    /// A coupling's pair, whose d^XMS at E_Q − E_P the functional is taken
    /// with (`nac`'s "The fold"); `None` for E\[W\] alone.
    pub rotation: Option<&'g Pair>,
}

/// The D^X [`Tenants::transition_density`] writes of a coupling.
#[derive(Clone, Copy)]
pub struct TransitionDensity<'g> {
    /// What the forward at the point returned, the last on these tenants.
    pub energy: &'g XmsEnergy,
    /// Whether it was [`Tenants::xdw_forward`], each state in its frame.
    pub framed: bool,
    /// The states' pair, T̃ its `t`.
    pub pair: &'g Pair,
    /// [`Folded::level`], whose Σ T_MN γ^MN over the input roots joins the
    /// active block; `None` for D^PT2 alone.
    pub level: Option<&'g [f64]>,
}

/// What [`Tenants::xms_lagrangian`] returns beside the sums and the
/// multipliers it leaves.
#[derive(Clone, Debug)]
pub struct MultistateLagrangian {
    /// V = U W Uᵀ over the input roots, `n²`.
    pub v: Vec<f64>,
    /// tr W, 1 or 0: the core's weight in the mix.
    pub omega: f64,
    /// Each rotated state's amplitudes' multiplier.
    pub reversed: Vec<Reversed>,
    /// ε over every orbital, f^SA's diagonal; the active ones 0.
    pub epsilon: Vec<f64>,
    /// max |z^c|, the smallest inactive gap, and Φ.
    pub inactive: Inactive,
    /// The mix the derivative pass takes, the Z-vector's products and
    /// residual, the gate's blocks, and [`Responded::tau`], zero in exact
    /// arithmetic; with [`Multistate::rotation`] it is d^XMS's own τ_sr at
    /// E_Q − E_P, which d^CAS's cancels and no multiplier takes.
    pub responded: Responded,
}

impl Spans {
    /// [`Spans::new`]'s, for [`Tenants::xms_forward`],
    /// [`Tenants::xms_lagrangian`] and a coupling's other functionals over
    /// `shape`'s roots.
    ///
    /// # Errors
    /// [`Spans::new`]'s.
    #[debug_requires(
        eq!(shape.alpha.n_orbitals(), f.space.counts.act)
            && eq!(shape.beta.n_orbitals(), f.space.counts.act),
        "the strings are over the active orbitals"
    )]
    #[debug_requires(!shape.turned, "f^SA is canonical in the point's own orbitals")]
    pub fn xms(
        device: &mut Layout,
        pinned: &mut Layout,
        f: &Functional,
        shape: &Shape<'_>,
        lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Self> {
        let dim = shape.alpha.count() * shape.beta.count();
        // The downstream's sigma, sized alone.
        let sigma = SigmaSpans::new(&mut Layout::new(), shape.alpha, shape.beta)?;
        let forward = f.xms_scratch(shape.roots, dim, shape.width, lwork)?;
        let back = f.xms_adjoint_scratch(shape.roots, dim, shape.width, &sigma)?;
        let density = pt2_transition_density_scratch(&f.space, dim, Parity::None)?;
        let stages = [forward, back, density];
        let most = |of: fn(&(usize, usize)) -> usize| stages.iter().map(of).max().unwrap_or(0);
        let adjoint = [most(|s| s.0), most(|s| s.1)];
        let arrays = f.xms_arrays_len(shape.roots, dim);
        Self::laid(device, pinned, f, shape, arrays, adjoint)
    }
}

impl Tenants<'_> {
    /// H_eff of the CASSCF `point`'s roots at its weights and its
    /// eigenpairs, each rotated state's solve stopped at `given`'s options,
    /// without the nuclear repulsion.
    ///
    /// # Errors
    /// [`xms_energy`]'s, a degenerate pair of the model Fock's among them.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took a host end
    /// with it.
    #[track_caller]
    pub fn xms_forward(
        &mut self,
        held: &mut Held<'_>,
        point: &Point<'_>,
        given: &Given<'_>,
    ) -> Result<XmsEnergy> {
        let _stage = scope!(info, "states");
        let lent = self.downstream.lend();
        let ends = Ends {
            host: lent.host,
            host_info: &mut self.host_info,
            scratch: lent.scratch,
            info: &mut self.info,
        };
        xms_energy(
            held.gpu(GPU0),
            &self.f,
            &functionals(point, given),
            point.weights,
            given.options,
            &mut self.arrays,
            ends,
        )
    }

    /// D^X into `out`, `n_mo²` column-major over `point`'s orbitals, after
    /// the form's forward there: [`pt2_transition_density`] at T̃, and
    /// [`TransitionDensity::level`]'s share.
    ///
    /// # Errors
    /// [`pt2_transition_density`]'s; an upload's or a launch's failure.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took a host end
    /// with it.
    #[debug_requires(
        eq!(of.energy.model.len(), point.weights.len())
            && eq!(of.pair.t.len(), of.energy.rotation.len())
            && of.level.is_none_or(|t| t.len() == of.pair.t.len()),
        "the forward and the pair are of the point's roots"
    )]
    #[debug_requires(eq!(out.len(), self.f.space.n_mo().pow(2)), "D is n_mo × n_mo")]
    #[track_caller]
    pub fn transition_density(
        &mut self,
        held: &mut Held<'_>,
        point: &Point<'_>,
        of: &TransitionDensity<'_>,
        out: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (space, energy) = (&self.f.space, of.energy);
        let (n, all) = (point.weights.len(), point.roots.len());
        // The frames follow the rotated roots, as `Tenants::frames` has them.
        let frames = (self.f.arrays_len() + all, n * space.n_mo().pow(2));
        let (gpu, lent) = (held.gpu(GPU0), self.downstream.lend());
        let states = RotatedStates {
            space,
            alpha: point.strings.0,
            beta: point.strings.1,
            parity: Parity::None,
            rotated: part(&self.arrays, self.f.arrays_len(), all),
            solutions: &energy.states,
            frames: (of.framed).then(|| part(&self.arrays, frames.0, frames.1)),
        };
        pt2_transition_density(gpu, &states, &of.pair.t, out, lent.host, lent.scratch)?;
        match of.level {
            Some(t) => add_transition_density(gpu, space, energy, t, out, lent.host, lent.scratch),
            None => Ok(()),
        }
    }

    /// d^XMS's Lagrangian alone, [`rotation_lagrangian`] on these tenants,
    /// after any form's forward at `point`, which returned `of`'s energy: U
    /// is XMS's in each.
    ///
    /// # Errors
    /// [`rotation_lagrangian`]'s.
    ///
    /// # Panics
    /// [`rotation_lagrangian`]'s.
    #[track_caller]
    pub fn xms_rotation<H: DeviceSliceMut<f64>, L: DeviceSliceMut<f64>, X: DeviceSliceMut<f64>>(
        &mut self,
        held: &mut Held<'_>,
        point: &Point<'_>,
        of: &Rotation<'_>,
        response: Response<'_, '_, '_, '_>,
        sums: &mut Adjoints<'_, H, &mut L, X>,
        solved: &mut Solved<'_>,
    ) -> Result<RotationLagrangian> {
        let work = RotationWork {
            downstream: &mut self.downstream,
            fock: &mut self.fock,
        };
        rotation_lagrangian(held, point, of, work, response, sums, solved)
    }

    /// E\[W\]'s Lagrangian at the CASSCF `point`, in its canonical
    /// orbitals (the module's steps), after
    /// [`Tenants::xms_forward`] there.
    ///
    /// [`Tenants::lagrangian`]'s outputs: `solved` holds every root's z, Θ
    /// a rotating pair and ζ a pair. Any number of W follow one forward.
    ///
    /// # Errors
    /// Before anything is enqueued, `InvalidConfig` for a W whose trace is
    /// neither 1 nor 0, or that is not symmetric to 1e-12 or not finite, and
    /// for a root of no weight. Then
    /// [`xms_adjoint`]'s, and [`Tenants::lagrangian`]'s from z^c on.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took a host end
    /// with it.
    #[debug_requires(
        eq!(of.energy.model.len(), point.weights.len()),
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
    #[track_caller]
    pub fn xms_lagrangian<
        H: DeviceSliceMut<f64>,
        L: DeviceSliceMut<f64>,
        X: DeviceSliceMut<f64>,
    >(
        &mut self,
        held: &mut Held<'_>,
        point: &Point<'_>,
        of: &Multistate<'_>,
        response: Response<'_, '_, '_, '_>,
        sums: &mut Adjoints<'_, H, &mut L, X>,
        solved: &mut Solved<'_>,
    ) -> Result<MultistateLagrangian> {
        let omega = check_w(of.w, point.weights)?;
        let at = functionals(point, &of.given);
        let (mm, all, ci) = (at.h.len(), at.b.len(), at.vectors.len());
        self.zero(held, sums)?;
        let gpu = held.gpu(GPU0);
        gpu.stream().zero(&mut self.fock)?;
        let mut lent = self.downstream.lend();

        let stage = scope!(info, "states adjoint");
        let mut bars = AverageBars {
            h: part_mut(sums.h_bar, 0, mm),
            lambda: part_mut(sums.lambda, 0, all),
            fock: part_mut(&mut self.fock, 0, mm),
            vectors: part_mut(&mut lent.y, 0, ci),
        };
        let forward = AverageForward {
            at: &at,
            energy: of.energy,
        };
        let work = AverageWork {
            arrays: &mut self.arrays,
            sigma: &mut *lent.sigma,
            host: &mut *lent.host,
            scratch: &mut *lent.scratch,
        };
        let options = of.given.options;
        let reversed = xms_adjoint(gpu, &self.f, &forward, of.w, options, &mut bars, work)?;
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
        drop(stage);

        let stage = scope!(info, "inactive multipliers");
        let (canonical, fock) = of.energy.fock(&self.f.space, &self.arrays);
        let epsilon = diagonal(canonical, self.f.space.counts.act);
        let terms = FockTerms {
            epsilon: &epsilon,
            seed: Some(FockSeed {
                fock,
                bar: part(&self.fock, 0, mm),
            }),
            column: 0,
            weighted: response.dynamic.is_some(),
        };
        let b = BRead::Lent(BMo::Device(of.given.b));
        let inactive = (self.downstream).inactive(held, point, b, &terms, sums, solved.inactive)?;
        drop(stage);

        let cas = CasPart {
            v: &reversed.mix,
            omega,
            pairs: PairRule::Whole,
            p: &inactive.p,
            column: 0,
        };
        let responded = (self.downstream).respond(held, point, &cas, response, sums, solved)?;
        Ok(MultistateLagrangian {
            v: reversed.mix,
            omega,
            reversed: reversed.states,
            epsilon,
            inactive,
            responded,
        })
    }
}

#[cfg(test)]
mod tests {
    use fb_core::error_handling::ErrorKind;

    /// A state within 1e-8 hartree of another is refused, naming both, and
    /// a third is not (`docs/caspt2_gradient.md`, "XMS").
    #[test]
    fn a_state_within_the_floor_of_another_is_refused_naming_both() {
        let r = [-1.0, 0.0, 0.0, 0.0, -1.0 + 5e-9, 0.0, 0.0, 0.0, -0.5];
        let u = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let heff = crate::caspt2::effective_hamiltonian(&r, &u, &[0.0; 9]);
        for k in [0, 1] {
            let e = super::state(&heff, k).expect_err("a degenerate pair");
            assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
            assert!(e.to_string().contains("states 0 and 1"), "{e}");
        }
        assert!(super::state(&heff, 2).is_ok());
    }
}
