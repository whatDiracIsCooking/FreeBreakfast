//! The QD Lagrangian's call, its inputs by role (`docs/nevpt2_gradient.md`,
//! "The QD functional and its Lagrangian", "Steps"): the reference it is
//! taken at ([`Reference`], its roots' CI [`Ci`]), the walk ([`Walk`]), the
//! solve ([`Solve`]), where the answer goes ([`Ends`], Λ's [`LambdaEnd`])
//! and W with its seed ([`Seed`], a walked one [`Walked`]). A state's solve,
//! a coupling's and another step's pair loop each name them once and hand
//! them down.

use fb_basis::BasisSet;
use fb_ci::rdm::Parity;
use fb_ci::strings::DeviceStringSet;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::Part;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::Dynamic;
use fb_mrpt::integrals::{Counts, LambdaRows};
use fb_mrpt::nevpt2::adjoint::BRead;
use fb_mrpt::nevpt2::qd_adjoint::QdAdjoint;

/// The CASSCF roots' CI on gpu0.
#[derive(Clone, Copy)]
pub(in crate::steps::nevpt2) struct Ci<'p> {
    /// The α and β string sets.
    pub(in crate::steps::nevpt2) strings: (&'p DeviceStringSet<'p>, &'p DeviceStringSet<'p>),
    /// The roots' vectors, side by side.
    pub(in crate::steps::nevpt2) vectors: Part<'p, f64>,
    /// The roots' declared parity.
    pub(in crate::steps::nevpt2) parity: Parity,
}

/// The reference a QD Lagrangian is taken at: the manager and its extents,
/// the CASSCF's orbitals, h and B, its roots and their weights.
pub(in crate::steps::nevpt2) struct Reference<'p, 'r, 'b, 'a> {
    pub(in crate::steps::nevpt2) manager: &'p EriManager,
    pub(in crate::steps::nevpt2) dims: &'p EriDims,
    pub(in crate::steps::nevpt2) basis: &'p BasisSet,
    /// The CASSCF's orbitals, on gpu0.
    pub(in crate::steps::nevpt2) c: Part<'p, f64>,
    /// The core Hamiltonian over the AOs, on gpu0.
    pub(in crate::steps::nevpt2) h: Part<'p, f64>,
    /// h over the orbitals, on gpu0.
    pub(in crate::steps::nevpt2) h_mo: Part<'p, f64>,
    /// B over the orbitals, lent on gpu0 or owned on its host end.
    pub(in crate::steps::nevpt2) b: BRead<'r, 'b, PinnedScratch<'a, f64>>,
    pub(in crate::steps::nevpt2) ci: Ci<'p>,
    /// The roots' weights.
    pub(in crate::steps::nevpt2) weights: &'p [f64],
    /// The roots' energies, hartree.
    pub(in crate::steps::nevpt2) energies: &'p [f64],
}

impl<'p, 'b, 'a> Reference<'p, '_, 'b, 'a> {
    /// This reference with B reborrowed, for a call before the last.
    pub(in crate::steps::nevpt2) fn reborrow(&mut self) -> Reference<'p, '_, 'b, 'a> {
        Reference {
            manager: self.manager,
            dims: self.dims,
            basis: self.basis,
            c: self.c,
            h: self.h,
            h_mo: self.h_mo,
            b: self.b.reborrow(),
            ci: self.ci,
            weights: self.weights,
            energies: self.energies,
        }
    }
}

/// The QD walk: which one, and the scratch every walk shares.
pub(in crate::steps::nevpt2) struct Walk<'w, 'l> {
    /// PC's floor, `None` under SC.
    pub(in crate::steps::nevpt2) pc: Option<f64>,
    pub(in crate::steps::nevpt2) counts: &'w Counts,
    /// Whether the perturber space is the uniform one.
    pub(in crate::steps::nevpt2) uniform: bool,
    /// The solver flags' host end.
    pub(in crate::steps::nevpt2) host_info: &'w mut Option<PinnedScratch<'l, i32>>,
    /// The solver flags, on gpu0.
    pub(in crate::steps::nevpt2) info: &'w mut DeviceScratch<'l, i32>,
    /// SC's perturber-long vectors, or PC's U.
    pub(in crate::steps::nevpt2) perturbers: &'w mut [f64],
}

impl<'l> Walk<'_, 'l> {
    /// This walk with its scratch reborrowed, for a call before the last.
    pub(in crate::steps::nevpt2) fn reborrow(&mut self) -> Walk<'_, 'l> {
        Walk {
            pc: self.pc,
            counts: self.counts,
            uniform: self.uniform,
            host_info: &mut *self.host_info,
            info: &mut *self.info,
            perturbers: &mut *self.perturbers,
        }
    }
}

/// The Lagrangian's Z-vector solve.
pub(in crate::steps::nevpt2) struct Solve<'s, 'p, 't> {
    pub(in crate::steps::nevpt2) relaxed: &'s mut RelaxedHessian<'p, 't>,
    /// The preconditioner's diagonal.
    pub(in crate::steps::nevpt2) diagonal: &'s [f64],
    pub(in crate::steps::nevpt2) tolerance: f64,
    /// The column's (Z, z, Θ) the solve starts from.
    pub(in crate::steps::nevpt2) start: Option<(&'s [f64], &'s [f64], &'s [f64])>,
    /// With dynamic weights, the roots' solve.
    pub(in crate::steps::nevpt2) dynamic: Option<&'s Dynamic<'s>>,
}

impl<'p, 't> Solve<'_, 'p, 't> {
    /// This solve with its Hessian reborrowed, for a solve before the last.
    pub(in crate::steps::nevpt2) fn reborrow(&mut self) -> Solve<'_, 'p, 't> {
        Solve {
            relaxed: &mut *self.relaxed,
            diagonal: self.diagonal,
            tolerance: self.tolerance,
            start: self.start,
            dynamic: self.dynamic,
        }
    }
}

/// Where the Lagrangian writes Λ: on gpu0, another step's pair loop's; on
/// the host, a host Λ's; or by its rows, the step's `Output`'s seed's
/// (`Tenants::qd_lagrangian_rows`).
pub(in crate::steps::nevpt2) enum LambdaEnd<'x, 'y> {
    Device(&'x mut DeviceScratch<'y, f64>),
    Host(&'x mut [f64]),
    Rows(LambdaRows<'x>),
}

impl<'x, 'y> LambdaEnd<'x, 'y> {
    /// Λ by its rows, a host Λ's every row on the host; or the device Λ.
    pub(in crate::steps::nevpt2) fn by_rows(
        self,
    ) -> Result<LambdaRows<'x>, &'x mut DeviceScratch<'y, f64>> {
        match self {
            LambdaEnd::Host(lambda) => Ok(lambda.into()),
            LambdaEnd::Rows(lambda) => Ok(lambda),
            LambdaEnd::Device(lambda) => Err(lambda),
        }
    }
}

impl<'x, 'y> From<&'x mut DeviceScratch<'y, f64>> for LambdaEnd<'x, 'y> {
    fn from(lambda: &'x mut DeviceScratch<'y, f64>) -> Self {
        LambdaEnd::Device(lambda)
    }
}

impl<'x> From<&'x mut [f64]> for LambdaEnd<'x, '_> {
    fn from(lambda: &'x mut [f64]) -> Self {
        LambdaEnd::Host(lambda)
    }
}

impl<'x> From<LambdaRows<'x>> for LambdaEnd<'x, '_> {
    fn from(lambda: LambdaRows<'x>) -> Self {
        LambdaEnd::Rows(lambda)
    }
}

/// Where the Lagrangian's answer goes, Λ at `L`: a [`LambdaEnd`], or the
/// one of its forms a call takes.
pub(in crate::steps::nevpt2) struct Ends<'e, 'l, L> {
    /// h̄, on gpu0.
    pub(in crate::steps::nevpt2) h_bar: &'e mut DeviceScratch<'l, f64>,
    pub(in crate::steps::nevpt2) lambda: L,
    /// X, on gpu0.
    pub(in crate::steps::nevpt2) x: &'e mut DeviceScratch<'l, f64>,
    /// z^c.
    pub(in crate::steps::nevpt2) zc: &'e mut [f64],
    /// The orbital multipliers' host end.
    pub(in crate::steps::nevpt2) z_o: &'e mut [f64],
    /// The CI multipliers' host end.
    pub(in crate::steps::nevpt2) z_c: &'e mut [f64],
}

impl<'e, 'l, L> Ends<'e, 'l, L> {
    /// Λ's end out and `lambda` in its place.
    pub(super) fn with<M>(self, lambda: M) -> (L, Ends<'e, 'l, M>) {
        let ends = Ends {
            h_bar: self.h_bar,
            lambda,
            x: self.x,
            zc: self.zc,
            z_o: self.z_o,
            z_c: self.z_c,
        };
        (self.lambda, ends)
    }
}

/// A seed's place among the seeds of a [`Tenants::qd_backwards_rows`] and
/// its answer there.
///
/// [`Tenants::qd_backwards_rows`]: fb_mrpt::nevpt2::lagrangian::Tenants::qd_backwards_rows
pub(in crate::steps::nevpt2) struct Walked {
    pub(in crate::steps::nevpt2) place: usize,
    pub(in crate::steps::nevpt2) answer: QdAdjoint<()>,
}

/// W, what its Lagrangian answers beside the multipliers, and how its walk
/// and its solve are seeded.
pub(in crate::steps::nevpt2) struct Seed<'s> {
    /// W, `n²`.
    pub(in crate::steps::nevpt2) w: &'s [f64],
    /// Θ, the rotating pairs', out.
    pub(in crate::steps::nevpt2) theta: &'s mut [f64],
    /// ζ, every pair r < s, out.
    pub(in crate::steps::nevpt2) zeta: &'s mut [f64],
    /// E\[W\] backwards already walked at W: the Lagrangian is its rest.
    pub(in crate::steps::nevpt2) walked: Option<Walked>,
    /// (e, s): s e, e over the packed pairs, joins the orbital right-hand
    /// side, the folded solve.
    pub(in crate::steps::nevpt2) extra: Option<(&'s [f64], f64)>,
}
