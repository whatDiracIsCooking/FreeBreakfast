//! `nevpt2_response`'s `Output` ([`Nevpt2ResponseOutput`]), one entry a
//! state, and its accessors; its files are the `files` module's.

use contracts::debug_requires;
use fb_core::lt;
use fb_core_gpu::budget::{Claim, DeviceBuf, HeapBuf};
use fb_core_gpu::device::{DeviceSlice, Part, part};
use fb_mcscf::zvector::rotating_pairs;
use serde::{Deserialize, Serialize};

use fb_ci::strings::StringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::Budget;
use fb_mcscf::orbital_pairs::Pairs;

use super::b_mo;
use super::coupling::Coupling;
use super::dynamic::kept::Kept;
use super::lambda::{self, Lambda};
use super::qd::Qd;
use super::tenants::functional;
use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::casscf::hessian::zeta_of;
use crate::steps::nevpt2::Nevpt2Step;
use crate::steps::nevpt2::options::{Contraction, Perturbers};
use crate::steps::selection::Space;

/// Holds the NEVPT2 Lagrangian's answer, of a one-root CASSCF's state or of
/// each QD state of a state average (`[gradient] roots`, in the list's
/// order).
///
/// Its fields are the multipliers and z^c, the extra MO adjoint (h̄, Λ, X)
/// for the derivative pass, the diagnostics, and of a QD state the mix, ζ's
/// pairs and Θ the pass takes beside them. Each per-state field holds one
/// entry a state side by side, the k-th state's at `k` times one's length,
/// and each accessor that takes `k` reads the k-th state's.
pub struct Nevpt2ResponseOutput {
    pub(super) contraction: Contraction,
    /// `[nevpt2] perturbers`: a QD state's Lagrangian is the uniform
    /// space's under [`Perturbers::Uniform`].
    pub(super) perturbers: Perturbers,
    /// The frozen core orbitals, `[nevpt2] frozen_core`'s count.
    pub(super) frozen: usize,
    /// Z over the packed pairs, unweighted in `gen_g_hop`'s coordinates,
    /// on gpu0, as the derivative pass reads it.
    pub(super) z_o: DeviceBuf<f64>,
    /// z in every root's full layout, side by side, on gpu0.
    pub(super) z_c: DeviceBuf<f64>,
    /// z^c, `n_mo × n_mo` column-major, symmetric.
    pub(in crate::steps::nevpt2) zc: HeapBuf<f64>,
    /// h̄, `n_mo²`, and X, `n_mo²` column-major, on the host, and Λ a
    /// state ([`Lambda`]): E_corr + Φ's, the derivative pass's extra MO
    /// adjoint.
    pub(super) h_bar: HeapBuf<f64>,
    pub(super) lambda: Vec<Lambda>,
    pub(super) x: HeapBuf<f64>,
    /// Λ's two claims on gpu0 ([`lambda::claim`]) until [`lambda::place`]
    /// carves them into the seeds.
    pub(super) claims: Option<[Claim; 2]>,
    /// B in the MO basis's two claims on gpu0 ([`b_mo::claim`]) until
    /// [`b_mo::take`] makes them [`Self::b_mo`].
    pub(super) b_claims: Option<[Claim; 2]>,
    /// B in the MO basis's pieces on gpu0, the corners store and B whole,
    /// each none where nothing was granted; `compute` fills them.
    pub(super) b_mo: [Option<DeviceBuf<f64>>; 2],
    /// Each class's energy, [`Class::ALL`]'s order.
    pub(super) classes: HeapBuf<f64>,
    /// PC's dropped counts, 0 under SC.
    pub(super) dropped: HeapBuf<u64>,
    /// One a state, and one of a coupling alone, whose multipliers are
    /// its own.
    pub(super) report: Vec<Report>,
    /// Each root's Z-vector's residual with dynamic weights, else empty.
    pub(super) residuals: HeapBuf<f64>,
    /// Of a QD state, what the pass takes beside the one root's; none at
    /// one root.
    pub(super) qd: Option<Qd>,
    /// Of a QD coupling, h_PQ's, d^CAS's and d^PT2's ([`super::nac::solves_state`]).
    pub(super) coupling: Option<Coupling>,
    /// Of a QD state with dynamic weights, [`Kept`]; none otherwise.
    pub(super) kept: Option<Kept>,
    /// H̃'s ρ after the step's last solve, every solve's on it; none
    /// where no probe ran, or loaded from a record without it.
    pub(super) rho: Option<f64>,
}

/// The `Output` `mem_budget` allocates over `space` and its strings
/// `sets`, at `contraction`, with each root's residual where the weights
/// are `dynamic`: one state's fields a state (none of a coupling alone),
/// and the QD and coupling parts ([`super::qd::budget`],
/// [`super::coupling::budget`]).
///
/// # Errors
/// [`Pairs::new`]'s and [`super::qd::budget`]'s.
pub(super) fn budget(
    shared: &Shared,
    budget: &Budget<'_>,
    (space, sets): (&Space, &(StringSet, StringSet)),
    (contraction, dynamic): (Contraction, bool),
) -> Result<Nevpt2ResponseOutput> {
    let (n, q, nc, a) = (
        shared.dims.n_ao,
        shared.dims.eri.n_aux,
        space.n_core,
        space.n_act,
    );
    let count = Pairs::new(n, nc, a)?.count();
    let f = functional(shared, space);
    let dim = sets.0.count() * sets.1.count();
    let (r, qd) = super::qd::budget(shared, budget)?;
    let states = qd.as_ref().map_or(1, |q| q.states.len());
    let coupling = super::coupling::budget(shared, budget, (r, dim, count, q));
    // h_PQ's are a coupling's own: a coupling alone's states are empty.
    let state = usize::from(super::nac::solves_state(&shared.config)) * states;
    let seeds = state + usize::from(coupling.is_some());
    Ok(Nevpt2ResponseOutput {
        contraction,
        perturbers: shared.options::<Nevpt2Step>().perturbers,
        frozen: f.frozen,
        z_o: budget.device(GPU0, state * count),
        z_c: budget.device(GPU0, state * r * dim),
        zc: budget.heap(state * n * n),
        h_bar: budget.heap(state * n * n),
        lambda: (0..state).map(|_| Lambda::budget(budget, (q, n))).collect(),
        x: budget.heap(state * n * n),
        claims: Some(lambda::claim(shared, budget, (seeds, nc, (q, n)))),
        b_claims: Some(b_mo::claim(budget, &f, lambda::on_host(shared, seeds))),
        b_mo: [None, None],
        classes: budget.heap(8 * states),
        dropped: budget.heap(8 * states),
        report: (0..states).map(|_| Report::default()).collect(),
        residuals: budget.heap(if dynamic { r } else { 0 }),
        kept: Kept::budget(&shared.config, budget, (r, dim, count)),
        qd,
        coupling,
        rho: None,
    })
}

/// The run's scalars.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub(super) struct Report {
    /// The CASSCF root's energy, hartree.
    pub(super) e_casscf: f64,
    /// The correlation energy, the classes' sum, hartree.
    pub(super) e_corr: f64,
    /// Φ = ⟨z^c, f⟩.
    pub(super) phi: f64,
    /// The largest |z^c_pq|.
    pub(super) max_zc: f64,
    /// The smallest inactive |ε_p − ε_q|.
    pub(super) min_inactive_gap: f64,
    /// The Z-vector's true residual and H̃'s products.
    pub(super) residual: f64,
    pub(super) products: usize,
    /// The gate's six blocks: core–core, active–active, virtual–virtual,
    /// active–core, virtual–core, virtual–active.
    pub(super) asymmetry: [f64; 6],
}

impl Nevpt2ResponseOutput {
    /// The k-th state's elements of `buf`, one entry a state side by side.
    pub(super) fn at<T>(&self, buf: &[T], k: usize) -> std::ops::Range<usize> {
        let one = buf.len() / self.report.len();
        k * one..(k + 1) * one
    }

    /// The contraction differentiated.
    #[must_use]
    pub fn contraction(&self) -> Contraction {
        self.contraction
    }

    /// The correlation energy, hartree, the eight classes' sum.
    #[must_use]
    #[debug_requires(lt!(k, self.report.len()), "k is a state")]
    pub fn correlation_energy(&self, k: usize) -> f64 {
        self.report[k].e_corr
    }

    /// The eight class energies, hartree, [`Class::ALL`]'s order.
    #[must_use]
    #[debug_requires(lt!(k, self.report.len()), "k is a state")]
    pub fn class_energies(&self, k: usize) -> &[f64] {
        &self.classes[self.at(&self.classes, k)]
    }

    /// The Z-vector's true residual and H̃'s products.
    #[must_use]
    #[debug_requires(lt!(k, self.report.len()), "k is a state")]
    pub fn residual(&self, k: usize) -> (f64, usize) {
        (self.report[k].residual, self.report[k].products)
    }

    /// The gate's six blocks' largest |A^L_pq|: core–core, active–active,
    /// virtual–virtual, active–core, virtual–core, virtual–active.
    #[must_use]
    #[debug_requires(lt!(k, self.report.len()), "k is a state")]
    pub fn asymmetry(&self, k: usize) -> [f64; 6] {
        self.report[k].asymmetry
    }

    /// z^c's largest element and the smallest inactive gap it divides by.
    #[must_use]
    #[debug_requires(lt!(k, self.report.len()), "k is a state")]
    pub fn inactive(&self, k: usize) -> (f64, f64) {
        (self.report[k].max_zc, self.report[k].min_inactive_gap)
    }

    /// Z over the packed pairs, and z in every root's full layout, side
    /// by side, on gpu0: every state's, the k-th's from k times one
    /// state's length.
    #[must_use]
    pub fn multipliers(&self) -> (&DeviceBuf<f64>, &DeviceBuf<f64>) {
        (&self.z_o, &self.z_c)
    }

    /// The mix the derivative pass takes, ρ = diag W over the roots of a
    /// QD state, `[1]` at one root.
    #[debug_requires(lt!(k, self.report.len()), "k is a state")]
    pub(crate) fn mix(&self, k: usize) -> &[f64] {
        self.qd
            .as_ref()
            .map_or(&[1.0], |q| &q.mix[self.at(&q.mix, k)])
    }

    /// Of a QD state, ζ's pair matrix ([`Qd`]'s layout); none at one root.
    #[debug_requires(lt!(k, self.report.len()), "k is a state")]
    pub(crate) fn pairs(&self, k: usize) -> Option<&[f64]> {
        self.qd.as_ref().map(|q| &q.pairs[self.at(&q.pairs, k)])
    }

    /// ζ_sr a pair r < s in row order ([`fb_mcscf::zeta_terms`]' layout),
    /// zero where the pair rotates; empty at one root.
    pub(crate) fn zeta(&self, k: usize) -> Vec<f64> {
        let pairs = self.pairs(k).unwrap_or_default();
        zeta_of(pairs, self.mix(k).len())
    }

    /// Of a QD coupling, its part, h_PQ's, d^CAS's and d^PT2's; none
    /// otherwise.
    pub(crate) fn coupling(&self) -> Option<&Coupling> {
        self.coupling.as_ref()
    }

    /// Of a QD coupling, its solves' report: E_Q − E_P, h_PQ's Φ, z^c's
    /// largest and gate, and the three solves' residuals and tolerances
    /// (h_PQ's, d^CAS's, d^PT2's; with `[nac] pieces = false` the folded
    /// solve's, the others zero); none otherwise.
    #[must_use]
    #[expect(
        clippy::type_complexity,
        reason = "the report's fields, as its record names them"
    )]
    pub fn coupling_report(&self) -> Option<(f64, f64, f64, [f64; 6], [[f64; 3]; 2])> {
        self.coupling.as_ref().map(|k| {
            let r = &k.report;
            (
                r.ediff,
                r.phi,
                r.max_zc,
                r.asymmetry,
                [r.residuals, r.tolerances],
            )
        })
    }

    /// H̃'s products over the step's Z-vectors, each state's and a
    /// coupling's, a probe column's not among them: a coupling alone's
    /// report is its h_PQ's, counted once.
    #[must_use]
    pub fn products(&self) -> usize {
        let states: usize = match &self.coupling {
            Some(_) if self.z_o.is_empty() => 0,
            _ => self.report.iter().map(|r| r.products).sum(),
        };
        let coupling = (self.coupling.as_ref()).map_or(0, |k| k.report.products.iter().sum());
        states + coupling
    }

    /// H̃'s ρ, its probe column's Rayleigh quotient, which every solve of
    /// the step shares (`docs/casscf_gradient.md`, "The state-averaged Lagrangian").
    #[must_use]
    pub fn rho(&self) -> Option<f64> {
        self.rho
    }

    /// The start a later step's solves take back
    /// ([`fb_mrpt::nevpt2::lagrangian::Tenants::qd_lagrangian`]'s
    /// `start`): ρ, and each QD column's (Z, z, Θ) as its entry returned
    /// them, each state's in `[gradient] roots`' order, then of a coupling
    /// h_PQ's (with `[nac] pieces = false` the folded column's); Z and z
    /// on gpu0, Θ over the rotating pairs of `weights`, the CASSCF's
    /// ([`rotating_pairs`]). None without ρ or a QD state.
    #[must_use]
    #[debug_requires(
        self.qd.as_ref().is_none_or(|q| weights.len() == q.mix.len() / q.states.len()),
        "a weight a root"
    )]
    #[expect(
        clippy::type_complexity,
        reason = "ρ and each column's start, as the entries take them"
    )]
    pub fn carried(
        &self,
        weights: &[f64],
    ) -> Option<(f64, Vec<(Part<'_, f64>, Part<'_, f64>, Vec<f64>)>)> {
        let (rho, q) = (self.rho?, self.qd.as_ref()?);
        let rotating = |theta: &[f64]| -> Vec<f64> {
            (rotating_pairs(weights).zip(theta))
                .filter_map(|(rotates, t)| rotates.then_some(*t))
                .collect()
        };
        // A coupling alone holds no state's multipliers.
        let states = if self.z_o.is_empty() {
            0
        } else {
            q.states.len()
        };
        let (o, c) = (
            self.z_o.len() / q.states.len(),
            self.z_c.len() / q.states.len(),
        );
        let mut columns: Vec<_> = (0..states)
            .map(|k| {
                (
                    part(&self.z_o, k * o, o),
                    part(&self.z_c, k * c, c),
                    rotating(&q.theta[self.at(&q.theta, k)]),
                )
            })
            .collect();
        columns.extend(self.coupling.as_ref().map(|k| {
            let h = &k.h_pq;
            (
                part(&h.z_o, 0, h.z_o.len()),
                part(&h.z_c, 0, h.z_c.len()),
                rotating(&h.theta),
            )
        }));
        Some((rho, columns))
    }

    /// Of a QD state, Θ every pair r < s; empty at one root.
    #[debug_requires(lt!(k, self.report.len()), "k is a state")]
    pub(crate) fn theta(&self, k: usize) -> &[f64] {
        self.qd
            .as_ref()
            .map_or(&[], |q| &q.theta[self.at(&q.theta, k)])
    }

    /// Of a QD state, what `gradient.json` records of it: the state,
    /// H_eff's eigenvalues, `max_zeta`, `root_gap` and `heff_gap`.
    #[must_use]
    #[debug_requires(lt!(k, self.report.len()), "k is a state")]
    pub fn state(&self, k: usize) -> Option<(usize, &[f64], [f64; 3])> {
        self.qd.as_ref().map(|q| {
            let r = q.report[k];
            (
                q.states.get(k).copied().unwrap_or(0),
                &q.eigenvalues[..],
                [r.max_zeta, r.root_gap, r.heff_gap],
            )
        })
    }

    /// The extra MO adjoint (h̄, Λ, X) the derivative pass reads
    /// (`fb_mcscf::gradient::MoAdjoint`'s layouts).
    #[must_use]
    #[debug_requires(lt!(k, self.report.len()), "k is a state")]
    pub fn adjoint(&self, k: usize) -> fb_mcscf::gradient::MoAdjoint<'_> {
        fb_mcscf::gradient::MoAdjoint {
            h_bar: &self.h_bar[self.at(&self.h_bar, k)],
            lambda: self.lambda[k].read(),
            x: &self.x[self.at(&self.x, k)],
        }
    }

    /// The contraction's and the run's scalars `gradient.json` records:
    /// `e_casscf`, `e_corr`, `max_zc`, `min_inactive_gap` and the gate's
    /// six blocks, and PC's dropped counts (empty under SC).
    #[debug_requires(lt!(k, self.report.len()), "k is a state")]
    pub(crate) fn report(&self, k: usize) -> (f64, f64, f64, f64, [f64; 6], Vec<u64>) {
        let r = &self.report[k];
        let dropped = match self.contraction {
            Contraction::Pc => self.dropped[self.at(&self.dropped, k)].to_vec(),
            Contraction::Sc => Vec::new(),
        };
        (
            r.e_casscf,
            r.e_corr,
            r.max_zc,
            r.min_inactive_gap,
            r.asymmetry,
            dropped,
        )
    }
}
