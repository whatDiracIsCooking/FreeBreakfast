//! What dynamic weights add to `nevpt2_hessian_response`
//! (`docs/nevpt2_hessian.md`, "Dynamic weights"), in a module of its own
//! beside the step's body, which would pass its length's cap with it: the
//! roots' total first derivatives dE_s/dx and the weight slot ẇ^x of each
//! Cartesian ([`Weights::new`]), the slot taken into the coordinates, and
//! the two corrections, `dynamic_first` and `dynamic_second`
//! ([`Weights::corrections_at`], a state's or a coupling pair's), in the
//! coordinates as the product is.

use std::marker::PhantomData;

use fb_core::error_handling::Result;
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::nevpt2::hessian::{Coordinates, dynamic_first, dynamic_second};
use fb_mcscf::nevpt2::hessian_tangents::weight_tangents;

use fb_core_gpu::flow::View;

use super::coordinates::to_cartesian;
use super::qd_product::QdTerms;
use super::response::Nevpt2HessianResponseStep;
use super::weight_slot_off;
use crate::bus::MainBus;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::hessian::corrections_off;
use crate::steps::casscf::hessian::response::CasscfHessianResponseStep;
use crate::steps::densities::Casscf;
use crate::steps::hessian::df::DfHessian;
use crate::steps::nevpt2::response::Nevpt2ResponseStep;

/// A dynamically weighted QD state's weight terms over `n` roots and `x`
/// Cartesians, each `n × x` at `r + n x`: the weights (none in the
/// control with the corrections off, W′ = W″ = 0), the converged roots'
/// energies, each root's total first derivative dE_s/dx = E_s^(x) + V_nn^x
/// + g_s·λ^x, and the weight slot ẇ^x = W′ dE/dx.
pub(super) struct Weights {
    weights: Option<DynamicWeights>,
    energies: Vec<f64>,
    total: Vec<f64>,
    pub(super) w_dot: Vec<f64>,
}

/// Each `n`-row column of a `n × x` stack `v` (`r + n x`) in the
/// coordinates, `n × k` at `r + n i`: Σ_x Q_ix v_x, Q's rows `rows`
/// (`i x + c`).
fn along(rows: &[f64], v: &[f64], n: usize) -> Vec<f64> {
    let x = v.len() / n.max(1);
    let k = rows.len() / x.max(1);
    (0..k * n)
        .map(|at| {
            let (i, r) = (at / n, at % n);
            (0..x).map(|c| rows[i * x + c] * v[r + n * c]).sum()
        })
        .collect()
}

impl Weights {
    /// A QD state's (`quasi`) weight terms at dynamic weights over `x`
    /// Cartesians, from the CASSCF's and its Hessian's steps; none at fixed
    /// weights or one root.
    ///
    /// # Errors
    /// The weights' read and [`Weights::new`]'s.
    pub(super) fn of(
        view: &View<'_, MainBus, Nevpt2HessianResponseStep>,
        quasi: bool,
        x: usize,
    ) -> Result<Option<Weights>> {
        let options = view.shared().options::<CasscfStep>();
        if !(quasi && options.dynamic_weights_beta.is_some()) {
            return Ok(None);
        }
        let (casscf, df) = (
            view.read(CasscfStep),
            view.read(DfHessian::<Casscf>(PhantomData)),
        );
        let cp = view.read(CasscfHessianResponseStep);
        let at = (df.energy_x(), cp.g_lambda());
        Weights::new(options.dynamic_weights()?, casscf.energies(), at, x).map(Some)
    }

    /// The product's weight slot, ẇ along the coordinates whose rows are
    /// `rows`; none in the test builds' controls that drop it or W′, so
    /// the control at W′ = 0 is the fixed-weight product.
    pub(super) fn slot(&self, rows: &[f64]) -> Option<Vec<f64>> {
        (!weight_slot_off() && self.weights.is_some()).then(|| self.w_dot_along(rows))
    }

    /// The weight terms at `[casscf] dynamic_weights_beta` (`dw`, none
    /// where the control turns the corrections off), the roots'
    /// `energies`, `DfHessian<Casscf>`'s E_s^(x) + V_nn^x (`energy_x`, the
    /// field's three past the Cartesians) and `casscf_hessian_response`'s
    /// g_s·λ^x (`g_lambda`), over `x` Cartesians.
    ///
    /// # Errors
    /// [`weight_tangents`]': `Numerical` for a converged weight under its
    /// floor, naming the root, its weight and β.
    pub(super) fn new(
        dw: Option<DynamicWeights>,
        energies: &[f64],
        (energy_x, g_lambda): (&[f64], &[f64]),
        x: usize,
    ) -> Result<Weights> {
        let weights = dw.filter(|_| !corrections_off());
        let n = energies.len();
        let total: Vec<f64> = (0..n * x).map(|at| energy_x[at] + g_lambda[at]).collect();
        #[allow(clippy::disallowed_macros, reason = "ẇ, n × x on the host")]
        let mut w_dot = vec![0.0; n * x];
        weight_tangents(weights, energies, &total, &mut w_dot)?;
        Ok(Weights {
            weights,
            energies: energies.to_vec(),
            total,
            w_dot,
        })
    }

    /// ẇ in the coordinates whose rows are `rows`, `n × k` at `r + n i`.
    pub(super) fn w_dot_along(&self, rows: &[f64]) -> Vec<f64> {
        along(rows, &self.w_dot, self.energies.len())
    }

    /// `dynamic_first` and `dynamic_second` into `parts`' first two
    /// `x × x` blocks, [`Self::corrections_at`] at `nevpt2_response`'s a
    /// and p, `casscf_hessian_response`'s D_x a_r and the product `qd`'s
    /// ṗ.
    ///
    /// # Errors
    /// [`Self::corrections_at`]'s.
    pub(super) fn corrections(
        &self,
        view: &View<'_, MainBus, Nevpt2HessianResponseStep>,
        q: (&Coordinates, bool),
        qd: &QdTerms,
        parts: &mut [f64],
    ) -> Result<()> {
        let (cp, lagrangian) = (
            view.read(CasscfHessianResponseStep),
            view.read(Nevpt2ResponseStep),
        );
        let [p, a, _, _] = lagrangian.weight_terms();
        let at = (a, p, cp.d_a(), qd);
        self.corrections_at(q, at, parts)
    }

    /// `dynamic_first` and `dynamic_second` into `parts`' first two
    /// `x × x` blocks at `(a, p, d_a, qd)`, a state's or a coupling
    /// pair's (`docs/nevpt2_hessian.md`, "Dynamic weights"), in the
    /// coordinates `q` as the product is and back in Cartesians
    /// ([`to_cartesian`]) where `[hessian] coordinates` gave them
    /// (`keyed`), each `k × k` row-major at `i k + j` as the product's
    /// part: H′ from ẇ, D_x a_r (`n × x` at `r + n x`, the field's
    /// columns past them unread) and the product's ṗ along t_j (`qd`'s,
    /// a partnered pair's element (i, j) at its partnered ṗ), and H″ at
    /// b = a + p, `dynamic_first`'s and `dynamic_second`'s
    /// (`fb_mcscf::nevpt2::hessian`). Both zero in the control.
    ///
    /// # Errors
    /// [`dynamic_second`]'s: `Numerical` for a converged weight under its
    /// floor.
    pub(super) fn corrections_at(
        &self,
        (q, keyed): (&Coordinates, bool),
        (a, p, d_a, qd): (&[f64], &[f64], &[f64], &QdTerms),
        parts: &mut [f64],
    ) -> Result<()> {
        let rows = q.rows();
        let (n, x) = (
            self.energies.len(),
            self.total.len() / self.energies.len().max(1),
        );
        let (w_dot, d_a) = (self.w_dot_along(rows), along(rows, &d_a[..n * x], n));
        let k = w_dot.len() / n.max(1);
        #[allow(
            clippy::disallowed_macros,
            reason = "the two k × k corrections on the host"
        )]
        let (mut first, mut second) = (vec![0.0; k * k], vec![0.0; k * k]);
        if self.weights.is_none() || qd.p_dot.len() != n * k {
            parts[..2 * x * x].fill(0.0);
            return Ok(());
        }
        dynamic_first((&w_dot, &d_a, &qd.p_dot), &mut first);
        // A partnered pair's element (i, j) takes ṗ(t_j) partnered with t_i.
        for ((i, j), partnered) in &qd.pair_p_dot {
            let (wi, pj) = (&w_dot[i * n..][..n], &qd.p_dot[j * n..][..n]);
            first[i + k * j] += (0..n).map(|r| wi[r] * (partnered[r] - pj[r])).sum::<f64>();
        }
        let b: Vec<f64> = a.iter().zip(p).map(|(a, p)| a + p).collect();
        let total = along(rows, &self.total, n);
        dynamic_second(self.weights, (&self.energies, &b, &total), &mut second)?;
        // Column-major (i + k j) to the parts' row-major (i k + j), in
        // the first k² of each x × x block.
        for (to, m) in parts.chunks_exact_mut(x * x).zip([first, second]) {
            for (at, v) in to[..k * k].iter_mut().enumerate() {
                *v = m[at / k + k * (at % k)];
            }
        }
        if keyed {
            to_cartesian(q, &mut parts[..2 * x * x]);
        }
        Ok(())
    }
}
