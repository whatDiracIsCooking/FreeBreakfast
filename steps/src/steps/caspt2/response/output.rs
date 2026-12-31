//! `caspt2_response`'s `Output` ([`Caspt2ResponseOutput`]) and its report
//! ([`Caspt2ResponseReport`]); its files are the `files` module's.

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Budget, DeviceBuf, HeapBuf};
use fb_core_gpu::device::{DeviceSlice, part};
use fb_mcscf::gradient::MoAdjoint;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mrpt::caspt2::lagrangian::Lagrangian;

use super::average::Average;
use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::caspt2::Caspt2Step;
use crate::steps::caspt2::tenants::Over;
use crate::steps::casscf::gradient::shared::PassAdjoint;

/// Holds the CASPT2 Lagrangian's answer at a CASSCF root, the only one or
/// one of a state average: the multipliers, the extra MO adjoint the
/// derivative pass takes beside them, and the diagnostics.
pub struct Caspt2ResponseOutput {
    /// `[caspt2] frozen_core`'s count, `shift` and `imaginary_shift`.
    pub(super) settings: (usize, f64, f64),
    /// Z over the packed pairs and z every root's in the full layout, on
    /// gpu0, as the derivative pass reads them.
    pub(super) z_o: DeviceBuf<f64>,
    pub(super) z_c: DeviceBuf<f64>,
    /// z^c, `n_mo²`, symmetric; of a root of an average in the root's
    /// frame.
    pub(super) zc: HeapBuf<f64>,
    /// E2 + Φ's h̄, `n_mo²`, Λ, `n_aux n_mo²` the aux index fastest, and X,
    /// `n_mo²` column-major.
    pub(super) h_bar: HeapBuf<f64>,
    pub(super) lambda: HeapBuf<f64>,
    pub(super) x: HeapBuf<f64>,
    /// Of a root of an average, its part.
    pub(super) average: Option<Average>,
    pub(super) report: Caspt2ResponseReport,
}

/// The scalars of a [`Caspt2ResponseOutput`], energies in hartree.
#[derive(Clone, Debug, Default)]
pub struct Caspt2ResponseReport {
    /// The CASSCF root's energy.
    pub e_casscf: f64,
    /// The Hylleraas value at the shifted amplitudes, the classes' sum.
    pub e_shift: f64,
    /// The second-order energy, unshifted.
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
    /// Φ = ⟨f̄ + z^c, f⟩.
    pub phi: f64,
    /// The largest |z^c_pq|.
    pub max_zc: f64,
    /// The smallest inactive |ε_p − ε_q|.
    pub min_inactive_gap: f64,
    /// The Z-vector's true residual.
    pub residual: f64,
    /// H̃'s products.
    pub products: usize,
    /// The gate's six blocks: core–core, active–active, virtual–virtual,
    /// active–core, virtual–core, virtual–active; zeros with it off.
    pub asymmetry: [f64; 6],
    /// Of a root of an average, the largest |ζ_sr|.
    pub max_zeta: Option<f64>,
    /// Of a root of an average, the smallest gap between two CASSCF roots.
    pub root_gap: Option<f64>,
}

impl Caspt2ResponseReport {
    /// `got`'s, over the CASSCF's root at `e_casscf`.
    pub(super) fn new(got: &Lagrangian, e_casscf: f64) -> Self {
        let mut classes = [0.0; 8];
        for (to, class) in classes.iter_mut().zip(&got.solution.classes) {
            *to = class.contribution;
        }
        Self {
            e_casscf,
            e_shift: got.solution.e_shift,
            e2: got.solution.e2,
            classes,
            dropped: got.reversed.dropped,
            solves: [got.solution.residual, got.reversed.multipliers.residual],
            least_denominator: got.solution.least_denominator,
            phi: got.inactive.phi,
            max_zc: got.inactive.multipliers.max_z,
            min_inactive_gap: got.inactive.multipliers.min_gap,
            residual: got.responded.residual,
            products: got.responded.products,
            asymmetry: got.responded.asymmetry,
            max_zeta: None,
            root_gap: None,
        }
    }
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
    Ok(Caspt2ResponseOutput {
        settings: (
            options.frozen(&shared.dims),
            options.shift,
            options.imaginary_shift,
        ),
        z_o: budget.device(GPU0, count),
        z_c: budget.device(GPU0, roots * sets.0.count() * sets.1.count()),
        zc: budget.heap(n * n),
        h_bar: budget.heap(n * n),
        lambda: budget.heap(q * n * n),
        x: budget.heap(n * n),
        average: Average::budget(shared, budget),
        report: Caspt2ResponseReport::default(),
    })
}

impl Caspt2ResponseOutput {
    /// The energies and the diagnostics.
    #[must_use]
    pub fn report(&self) -> &Caspt2ResponseReport {
        &self.report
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

    /// The functional the derivative pass is taken at.
    pub(in crate::steps) fn pass(&self) -> PassAdjoint<'_> {
        let average = self.average.as_ref();
        PassAdjoint {
            mix: average.map_or(&[1.0], |a| &a.mix[..]),
            pairs: average.map(|a| &a.pairs[..]),
            z: (
                part(&self.z_o, 0, self.z_o.len()),
                part(&self.z_c, 0, self.z_c.len()),
            ),
            theta: average.map_or(&[], |a| &a.theta[..]),
            extra: MoAdjoint {
                h_bar: &self.h_bar,
                lambda: ([None, None], &self.lambda),
                x: &self.x,
            },
        }
    }
}
