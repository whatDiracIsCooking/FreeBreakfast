//! `caspt2_response`'s `Output` ([`Caspt2ResponseOutput`]) and its report
//! ([`Caspt2ResponseReport`]); its files are the `files` module's.

use contracts::debug_requires;
use fb_core::error_handling::Result;
use fb_core::lt;
use fb_core_gpu::budget::{Budget, DeviceBuf, HeapBuf};
use fb_core_gpu::device::{DeviceSlice, part};
use fb_mcscf::gradient::MoAdjoint;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mrpt::caspt2::Solution;
use fb_mrpt::caspt2::adjoint::{Reversed, XmsEnergy};
use fb_mrpt::caspt2::lagrangian::{FramedLagrangian, Lagrangian, MultistateLagrangian};
use fb_mrpt::caspt2::nac::RotationLagrangian;
use fb_mrpt::nevpt2::lagrangian::{Inactive, Responded};

use super::average::{Average, gradient_states};
use super::coupling::{self, Coupling};
use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::caspt2::Caspt2Step;
use crate::steps::caspt2::options::Multistate;
use crate::steps::caspt2::tenants::Over;
use crate::steps::casscf::gradient::combined::Combined;
use crate::steps::casscf::gradient::shared::PassAdjoint;

/// Holds the CASPT2 Lagrangian's answer at a CASSCF root or at each
/// multistate state of `[gradient] roots`, in the list's order, then a
/// coupling's.
///
/// Its fields are the multipliers, the extra MO adjoint the derivative
/// pass takes beside them, and the diagnostics. Each holds one entry a
/// functional side by side: the states, then of a coupling h_PQ, or the
/// folded sum in its place, and with `[nac] pieces` d^XMS.
pub struct Caspt2ResponseOutput {
    /// `[caspt2] frozen_core`'s count, `shift` and `imaginary_shift`.
    pub(super) settings: (usize, f64, f64),
    /// Z over the packed pairs and z every root's in the full layout, on
    /// gpu0, as the derivative pass reads them.
    pub(super) z_o: DeviceBuf<f64>,
    pub(super) z_c: DeviceBuf<f64>,
    /// z^c, `n_mo²`, symmetric; of a root of an average in the root's
    /// frame, of an XMS state in the average's, of an XDW or RMS state
    /// each rotated state's in its own, one after another.
    pub(super) zc: HeapBuf<f64>,
    /// E2 + Φ's h̄, `n_mo²`, Λ, `n_aux n_mo²` the aux index fastest, and X,
    /// `n_mo²` column-major.
    pub(super) h_bar: HeapBuf<f64>,
    pub(super) lambda: HeapBuf<f64>,
    pub(super) x: HeapBuf<f64>,
    /// Over an average, the root's part or the states'.
    pub(super) average: Option<Average>,
    /// One a functional.
    pub(super) report: Vec<Caspt2ResponseReport>,
    /// Of a coupling, the pair and its combinations.
    pub(super) coupling: Option<Coupling>,
}

/// The scalars of one functional of a [`Caspt2ResponseOutput`], energies in
/// hartree.
///
/// Of a multistate state W = R_K R_Kᵀ weighs the rotated states: `e_shift`
/// and `classes` are Σ_J W_JJ of theirs, H_eff's couplings not in them, and
/// each solve's residual, `dropped` and `least_denominator` the worst of
/// theirs. Of h_PQ they are the same at W^PQ, of trace 0; of d^XMS, which
/// takes no amplitude, zeros.
#[derive(Clone, Debug, Default)]
pub struct Caspt2ResponseReport {
    /// The CASSCF root's energy; of a multistate state the reference
    /// block's, Σ_IJ W_IJ ⟨Ĩ|H|J̃⟩.
    pub e_casscf: f64,
    /// The Hylleraas value at the shifted amplitudes, the classes' sum.
    pub e_shift: f64,
    /// The second-order energy, unshifted; of a multistate state its
    /// eigenvalue less `e_casscf`.
    pub e2: f64,
    /// Each class's share of `e_shift`, in `fb_mrpt::caspt2::CLASSES`'
    /// order.
    pub classes: [f64; 8],
    /// The functions of each class's basis its cut dropped.
    pub dropped: [usize; 8],
    /// The amplitudes' true residual, and their multiplier's.
    pub solves: [f64; 2],
    /// The smallest unshifted-plus-shift denominator's magnitude.
    pub least_denominator: f64,
    /// Φ = ⟨f̄ + z^c, f⟩; of an XDW or RMS state its rotated states' Φ_I
    /// and Φ^SA summed.
    pub phi: f64,
    /// The largest |z^c_pq|, of every frame.
    pub max_zc: f64,
    /// The smallest inactive |ε_p − ε_q|, of every frame.
    pub min_inactive_gap: f64,
    /// The Z-vector's true residual.
    pub residual: f64,
    /// H̃'s products.
    pub products: usize,
    /// The gate's six blocks: core–core, active–active, virtual–virtual,
    /// active–core, virtual–core, virtual–active; zeros with it off.
    pub asymmetry: [f64; 6],
    /// Over an average, the largest |ζ_sr|.
    pub max_zeta: Option<f64>,
    /// Over an average, the smallest gap between two CASSCF roots.
    pub root_gap: Option<f64>,
    /// Of a multistate state, max |τ_sr| over the pairs of equal weights,
    /// of the largest |ȳ| element: zero but for the CASSCF's own stop.
    pub tau: Option<f64>,
    /// Of a multistate state, H_eff's smallest gap.
    pub heff_gap: Option<f64>,
}

impl Caspt2ResponseReport {
    /// The downstream's scalars, `inactive`'s and `responded`'s; the
    /// energies' and the solves' the caller's.
    fn downstream(inactive: &Inactive, responded: &Responded) -> Self {
        Self {
            phi: inactive.phi,
            max_zc: inactive.multipliers.max_z,
            min_inactive_gap: inactive.multipliers.min_gap,
            residual: responded.residual,
            products: responded.products,
            asymmetry: responded.asymmetry,
            ..Self::default()
        }
    }

    /// `got`'s, over the CASSCF's root at `e_casscf`.
    pub(super) fn new(got: &Lagrangian, e_casscf: f64) -> Self {
        Self {
            e_casscf,
            e_shift: got.solution.e_shift,
            e2: got.solution.e2,
            classes: classes(&got.solution),
            dropped: got.reversed.dropped,
            solves: [got.solution.residual, got.reversed.multipliers.residual],
            least_denominator: got.solution.least_denominator,
            ..Self::downstream(&got.inactive, &got.responded)
        }
    }

    /// d^XMS's.
    pub(super) fn rotation(got: &RotationLagrangian) -> Self {
        Self {
            phi: got.phi,
            residual: got.responded.residual,
            products: got.responded.products,
            asymmetry: got.responded.asymmetry,
            tau: Some(got.responded.tau),
            ..Self::default()
        }
    }

    /// `got`'s at a state's `w` over the rotated states of `energy`, the
    /// nuclear repulsion `e_nuc` in the reference block's.
    pub(super) fn state(
        got: &MultistateLagrangian,
        energy: &XmsEnergy,
        w: &[f64],
        e_nuc: f64,
    ) -> Self {
        let report = Self {
            tau: Some(got.responded.tau),
            ..Self::downstream(&got.inactive, &got.responded)
        };
        report.over(&got.reversed, energy, w, e_nuc)
    }

    /// [`Caspt2ResponseReport::state`]'s of an XDW or RMS state's `got`.
    pub(super) fn framed(
        got: &FramedLagrangian,
        energy: &XmsEnergy,
        w: &[f64],
        e_nuc: f64,
    ) -> Self {
        let report = Self {
            phi: got.phi + got.inactive.iter().map(|i| i.phi).sum::<f64>(),
            max_zc: (got.inactive.iter()).fold(0.0, |m, i| i.multipliers.max_z.max(m)),
            min_inactive_gap: (got.inactive.iter())
                .fold(f64::INFINITY, |m, i| i.multipliers.min_gap.min(m)),
            residual: got.responded.residual,
            products: got.responded.products,
            asymmetry: got.responded.asymmetry,
            tau: Some(got.responded.tau),
            ..Self::default()
        };
        report.over(&got.reversed, energy, w, e_nuc)
    }

    /// `self` with the energies and the amplitudes' scalars at `w` over the
    /// rotated states of `energy`, each one's multiplier in `reversed`.
    fn over(self, reversed: &[Reversed], energy: &XmsEnergy, w: &[f64], e_nuc: f64) -> Self {
        let n = energy.states.len();
        let reference: f64 = (w.iter().zip(&energy.heff.reference))
            .map(|(w, r)| w * r)
            .sum();
        let mut report = Self {
            e_casscf: reference + e_nuc,
            e2: energy.value(w) - reference,
            least_denominator: f64::INFINITY,
            ..self
        };
        for (j, (solution, reversed)) in energy.states.iter().zip(reversed).enumerate() {
            let weight = w[j * (n + 1)];
            report.e_shift += weight * solution.e_shift;
            for (to, class) in report.classes.iter_mut().zip(classes(solution)) {
                *to += weight * class;
            }
            for (to, dropped) in report.dropped.iter_mut().zip(reversed.dropped) {
                *to = dropped.max(*to);
            }
            let solves = [solution.residual, reversed.multipliers.residual];
            for (to, residual) in report.solves.iter_mut().zip(solves) {
                *to = residual.max(*to);
            }
            report.least_denominator = report.least_denominator.min(solution.least_denominator);
        }
        report
    }
}

/// Each class's share of `solution`'s `e_shift`.
fn classes(solution: &Solution) -> [f64; 8] {
    std::array::from_fn(|k| solution.classes[k].contribution)
}

/// The `Output` `mem_budget` allocates over the reference's space and strings.
///
/// # Errors
/// [`Pairs::new`]'s.
pub(super) fn budget(
    shared: &Shared,
    budget: &Budget<'_>,
    Over {
        space, sets, roots, ..
    }: &Over,
) -> Result<Caspt2ResponseOutput> {
    let (n, q) = (shared.dims.n_ao, shared.dims.eri.n_aux);
    let options = shared.options::<Caspt2Step>();
    let count = Pairs::new(n, space.n_core, space.n_act)?.count();
    let dim = sets.0.count() * sets.1.count();
    let states = gradient_states(&shared.config).len() + coupling::functionals(&shared.config);
    Ok(Caspt2ResponseOutput {
        settings: (
            options.frozen(&shared.dims),
            options.shift,
            options.imaginary_shift,
        ),
        z_o: budget.device(GPU0, states * count),
        z_c: budget.device(GPU0, states * roots * dim),
        zc: budget.heap(states * options.zeta().map_or(1, |_| *roots) * n * n),
        h_bar: budget.heap(states * n * n),
        lambda: budget.heap(states * q * n * n),
        x: budget.heap(states * n * n),
        average: Average::budget(shared, budget),
        report: (0..states)
            .map(|_| Caspt2ResponseReport::default())
            .collect(),
        coupling: Coupling::budget(shared, budget, *roots, dim, count),
    })
}

impl Caspt2ResponseOutput {
    /// The k-th functional's energies and diagnostics: a state's, then a
    /// coupling's.
    #[must_use]
    #[debug_requires(lt!(k, self.report.len()), "k is a functional")]
    pub fn report(&self, k: usize) -> &Caspt2ResponseReport {
        &self.report[k]
    }

    /// The frozen core orbitals, the shift and the imaginary shift.
    #[must_use]
    pub fn settings(&self) -> (usize, f64, f64) {
        self.settings
    }

    /// At dynamic weights, each root's Z-vector's true residual; else
    /// empty.
    #[must_use]
    pub fn residuals(&self) -> &[f64] {
        self.average.as_ref().map_or(&[], |a| &a.residuals[..])
    }

    /// Under a multistate form H_eff's eigenvalues, hartree, ascending: a
    /// state's own is its report's `e_casscf + e2`; else empty.
    #[must_use]
    pub fn eigenvalues(&self) -> &[f64] {
        self.average.as_ref().map_or(&[], |a| &a.eigenvalues[..])
    }

    /// Under XDW and RMS ω, the rotated states' dynamic weights, `n²`,
    /// state I's in row I; else empty.
    #[must_use]
    pub fn omega(&self) -> &[f64] {
        self.average.as_ref().map_or(&[], |a| &a.omega[..])
    }

    /// XDW's ζ; none under another form.
    pub(in crate::steps) fn zeta(&self) -> Option<f64> {
        self.average.as_ref().and_then(|a| a.zeta)
    }

    /// `[caspt2] multistate`.
    pub(in crate::steps) fn form(&self) -> Multistate {
        self.average.as_ref().map_or(Multistate::None, |a| a.form)
    }

    /// z^c's place of functional `k`, `n_mo²`, of XDW and RMS a rotated
    /// state each.
    pub(super) fn inactive(&mut self, k: usize) -> &mut [f64] {
        let one = self.zc.len() / self.report.len();
        &mut self.zc[k * one..(k + 1) * one]
    }

    /// Of a coupling, the pair, its combinations and its solves' scalars.
    pub(in crate::steps) fn coupling(&self) -> Option<&Coupling> {
        self.coupling.as_ref()
    }

    /// Of a coupling with `[nac] pieces`, d^CAS's and d^PT2's, which the
    /// derivative pass takes after [`Self::passes`].
    pub(in crate::steps) fn combined(&self) -> Option<&Combined> {
        (self.coupling.as_ref().filter(|k| k.pieces)).map(|k| &k.combined)
    }

    /// The functionals the derivative pass is taken at beside an extra MO
    /// adjoint, each state then a coupling's.
    pub(in crate::steps) fn passes(&self) -> Vec<PassAdjoint<'_>> {
        let average = self.average.as_ref();
        let states = self.report.len();
        let of = |len: usize, k: usize| len / states * k..len / states * (k + 1);
        (0..states)
            .map(|k| {
                let (o, c) = (self.z_o.len() / states, self.z_c.len() / states);
                PassAdjoint {
                    mix: average.map_or(&[1.0], |a| &a.mix[a.at(&a.mix, k)]),
                    pairs: average.map(|a| &a.pairs[a.at(&a.pairs, k)]),
                    z: (part(&self.z_o, k * o, o), part(&self.z_c, k * c, c)),
                    theta: average.map_or(&[], |a| &a.theta[a.at(&a.theta, k)]),
                    extra: MoAdjoint {
                        h_bar: &self.h_bar[of(self.h_bar.len(), k)],
                        lambda: ([None, None], &self.lambda[of(self.lambda.len(), k)]),
                        x: &self.x[of(self.x.len(), k)],
                    },
                }
            })
            .collect()
    }
}
