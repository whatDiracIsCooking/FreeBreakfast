//! The loop's tenants for one body, the manager and the CI a solve runs over,
//! and a point's evaluation.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::sigma::Sigma;
use fb_ci::solver::{Roots, Solving};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Status;
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{DeviceSliceMut, Part, part};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceScratch, EriDims, EriManager};
use fb_orbital_opt::trah::Trah;

use super::{GPU0, Options};
use crate::dynamic_weights::DynamicWeights;
use crate::orbital_pairs::Pairs;
use crate::relaxed_hessian::Responding;
use crate::{OP_N, as_i32, canonical, home};

mod layout;
mod point;
mod run;

pub use layout::Spans;

/// What a solve is over.
#[derive(Clone, Copy)]
struct Shape {
    n_ao: usize,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    /// The orbital pairs: a CAS's or a RAS's, RAS1's left out when held.
    pairs: Pairs,
    roots: usize,
    /// A CI vector's length in the full layout.
    dim: usize,
    /// The packed pairs.
    count: usize,
}

/// [`Tenants::canonicalize`]'s tenants: [`canonical::canonicalize`]'s
/// scratch and its two flags, and on the host the energies (`n_mo`) and
/// the flags.
struct Canonical<D, I, H, J> {
    scratch: D,
    info: I,
    h_w: H,
    h_info: J,
}

/// The loop's tenants for one body ([`Spans::carve`]): it solves as often
/// as asked in them.
pub struct Tenants<'a> {
    shape: Shape,
    /// The CI response's share of ‖g‖ ([`Tenants::response_per_gradient`]).
    response_share: f64,
    /// The negative-curvature cut ([`Tenants::negative_curvature_cut`]).
    curvature_cut: bool,
    /// ‖g‖ under which the micro-iterations tighten with fixed weights
    /// ([`Tenants::micro_per_gradient`]); 0, off.
    micro_tail: f64,
    solving: Solving<'a>,
    responding: Responding<'a>,
    trah: Trah<'a>,
    c_accepted: DeviceScratch<'a, f64>,
    start: DeviceScratch<'a, f64>,
    integrals: DeviceScratch<'a, f64>,
    ppaa: DeviceScratch<'a, f64>,
    papa: DeviceScratch<'a, f64>,
    /// γ, then Γ.
    gammas: DeviceScratch<'a, f64>,
    /// F^I, F^A, F and g.
    fock_matrices: [DeviceScratch<'a, f64>; 4],
    fock: DeviceScratch<'a, f64>,
    store: DeviceScratch<'a, f64>,
    kappa: DeviceScratch<'a, f64>,
    exp: DeviceScratch<'a, f64>,
    rotation: DeviceScratch<'a, f64>,
    info: DeviceScratch<'a, i32>,
    rdm: DeviceScratch<'a, f64>,
    rdm1: DeviceScratch<'a, f64>,
    root_gammas: DeviceScratch<'a, f64>,
    active_space: ActiveSpaceScratch<DeviceScratch<'a, f64>>,
    h_slab: PinnedScratch<'a, f64>,
    /// The host ends, home between reads; `None` once a read has failed,
    /// which ends the tenants.
    h_integrals: Option<PinnedScratch<'a, f64>>,
    h_staging: Option<PinnedScratch<'a, f64>>,
    h_hessian: Option<PinnedScratch<'a, f64>>,
    h_fock: Option<PinnedScratch<'a, f64>>,
    h_gradient: Option<PinnedScratch<'a, f64>>,
    h_rotation: Option<PinnedScratch<'a, f64>>,
    h_info: Option<PinnedScratch<'a, i32>>,
    h_out: Option<PinnedScratch<'a, f64>>,
    h_roots: Option<PinnedScratch<'a, f64>>,
    canonical: CanonicalTenants<'a>,
}

/// [`Canonical`] carved: the host ends home between reads.
type CanonicalTenants<'a> = Canonical<
    DeviceScratch<'a, f64>,
    DeviceScratch<'a, i32>,
    Option<PinnedScratch<'a, f64>>,
    Option<PinnedScratch<'a, i32>>,
>;

/// What the manager and the CI a solve runs over are: the caller's, for
/// the whole solve.
struct Over<'o> {
    manager: &'o EriManager,
    dims: &'o EriDims,
    basis: &'o BasisSet,
    h: Part<'o, f64>,
    e_nuc: f64,
    sets: (&'o DeviceStringSet<'o>, &'o DeviceStringSet<'o>),
    /// The held weights, which dynamic ones reset.
    weights: Vec<f64>,
    dynamic: Option<DynamicWeights>,
}

impl Over<'_> {
    /// The largest change of a weight `energies` give over the held ones:
    /// 0 with fixed weights.
    fn weights_change(&self, energies: &[f64]) -> f64 {
        self.dynamic.map_or(0.0, |d| {
            (d.weights(energies).iter().zip(&self.weights))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max)
        })
    }
}

/// A solve's operands, the caller's for the whole solve: what it runs over,
/// the guards, the two sigmas, the orbitals and the CI vectors, and what it
/// stops at.
struct Operands<'r, 'h, 's, 't, C, V> {
    over: Over<'r>,
    held: &'r mut Held<'h>,
    /// H₀'s sigma, which takes each iteration's integrals.
    sigma: &'r mut Sigma<'s>,
    /// H′'s sigma, each product's.
    response: &'r mut Sigma<'t>,
    /// C, `n_ao × n_mo`.
    c: &'r mut C,
    /// The roots' CI vectors in the full layout.
    vectors: &'r mut V,
    options: &'r Options,
}

/// A point's evaluation: the weighted energy, ‖g‖, the roots and the
/// CI's iterations.
struct Point {
    energy: f64,
    norm: f64,
    roots: Roots,
}

/// Where a point's CI starts.
enum Start<'g> {
    /// The caller's guess, or the solver's own: the first point, whose
    /// CI's energies set dynamic weights.
    Guess(Option<Part<'g, f64>>),
    /// The last roots.
    Last,
}

impl Tenants<'_> {
    /// The CI response's stop in each step from here on: `share` of the
    /// point's ‖g‖ ([`response_tolerance_for`]) in place of the C++ tree's
    /// fixed 1e-8, which a share of 0, the default, is (`docs/casscf.md`,
    /// "The response's stop", has 1e-2 measured).
    #[debug_requires(le!(0.0, share) && share.is_finite(), "a finite share of ‖g‖, 0 or more")]
    pub fn response_per_gradient(&mut self, share: f64) {
        self.response_share = share;
    }

    /// The C++ loop's negative-curvature cut in each step from here on, off
    /// by default (`docs/measured/casscf.md`, "Measured", has it measured): a step
    /// along negative curvature, `xᵀH̃x < 0`, is searched again in its
    /// subspace at a quarter of the trust radius unless the last accepted
    /// step's change was within a quarter of its model's and `|gᵀx|` is at
    /// least a tenth of `|xᵀH̃x| / 2`. `gᵀx` is read from the step's Ritz
    /// vector against g, and `xᵀH̃x` is twice the model's change less it,
    /// so the cut takes no product.
    pub fn negative_curvature_cut(&mut self, on: bool) {
        self.curvature_cut = on;
    }

    /// The micro-iterations' stop in each step from here on with fixed
    /// weights: under ‖g‖ `tail`, a tenth of `‖g‖² / tail` in place of
    /// TRAH's tenth of ‖g‖, held at or above `conv_tol_grad`, so the loop's
    /// tail converges quadratically; 1e-3 by default, and 0 is TRAH's own
    /// stop at every step. With dynamic weights the stop is TRAH's own
    /// whatever `tail` is: their tail is the weights' fixed point
    /// (`docs/measured/casscf.md`, "Measured", has both measured).
    #[debug_requires(le!(0.0, tail) && tail.is_finite(), "a finite ‖g‖, 0 or more")]
    pub fn micro_per_gradient(&mut self, tail: f64) {
        self.micro_tail = tail;
    }

    /// The core and the virtual orbitals of a converged solve's `c`
    /// canonicalized in the state-averaged Fock F = F^I + F^A at it,
    /// PySCF's default (`canonicalization = True`, `natorb = False`), by
    /// [`canonical::canonicalize`] on gpu0: each space's columns rotated
    /// to the eigenvectors of F's block over it, by ascending eigenvalue.
    /// The active orbitals are left as optimized, so the CI vectors and
    /// the RDMs stay over them, and the energy with them. `energies` takes
    /// the orbital energies: the eigenvalues for the core and the
    /// virtuals, F's diagonal for the active orbitals. F is the last
    /// point's, which after [`Self::solve`] returns its solution is the
    /// solution's.
    ///
    /// # Errors
    /// A launch's or a read's failure; `Numerical` for a `syevd` flag.
    ///
    /// # Panics
    /// If an earlier read failed, which took a host end with it.
    #[debug_requires(
        eq!(c.len(), self.shape.n_ao * self.shape.n_mo) && eq!(energies.len(), self.shape.n_mo),
        "C is n_ao × n_mo, and an energy an orbital"
    )]
    pub fn canonicalize(
        &mut self,
        held: &mut Held<'_>,
        c: &mut impl DeviceSliceMut<f64>,
        energies: &mut [f64],
    ) -> Status {
        let s = self.shape;
        let m = s.n_mo;
        let gpu = held.gpu(GPU0);
        // In range: `Pairs::new`'s n_mo².
        let mi = as_i32(m)?;
        let Tenants {
            fock_matrices,
            kappa: fock,
            exp: rotation,
            canonical,
            ..
        } = self;
        let [inactive, active, _, _] = &*fock_matrices;
        gpu.geam(
            OP_N,
            OP_N,
            mi,
            mi,
            1.0,
            &part(inactive, 0, m * m),
            mi,
            1.0,
            &part(active, 0, m * m),
            mi,
            fock,
            mi,
        )?;
        let (up, flags) = canonical::canonicalize(
            gpu,
            s.n_ao,
            (m, s.n_core, s.n_act),
            &*fock,
            c,
            rotation,
            &mut canonical.scratch,
            &mut canonical.info,
            home(&mut canonical.h_w, "eigenvalues"),
            home(&mut canonical.h_info, "flags"),
            energies,
        )?;
        canonical.h_info = Some(flags);
        canonical.h_w = Some(turn_read!(up)?);
        Ok(())
    }
}
