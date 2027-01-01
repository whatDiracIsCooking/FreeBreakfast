//! Takes a Lagrangian from its functional's adjoint to the multipliers,
//! for NEVPT2's and CASPT2's alike: the tenants, their layout, and the
//! steps over them.
//!
//! A functional E(h, B, c) gives its adjoint itself, and here follow z^c,
//! Φ = ⟨z^c, f⟩'s adjoint, the right-hand sides, the Z-vector and the
//! symmetry gate. Each part is a child module, and its header holds the
//! section the items' comments cite as the module's:
//!
//! - `spans`: the layout and its carve, [`Spans`].
//! - `steps`: "The downstream", [`Tenants::lend`], [`Tenants::inactive`],
//!   [`Tenants::phi`] and [`Tenants::respond`].
//! - `stages`: the steps' stages, one a right-hand side, a solve or a gate.
//! - `own_fock`: z^c and Φ of a Fock beside the point's, [`OwnFocks`].
//! - `gate`: "The symmetry gate", [`Tenants::gate`].
//! - `w_checks`: a multistate W's refusals, and [`state`], a state's W.

use fb_basis::BasisSet;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, OP_N, OP_T, Part, blas_extent, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_mcscf::relaxed_hessian::{RelaxedHessian, ResponseCounts};
use fb_mcscf::zvector::{BlockTenants, Dynamic, rotating_pairs};
use fb_mcscf::{coupled, home};

use crate::functional::Functional;

pub(crate) mod gate;
mod own_fock;
mod spans;
mod stages;
mod steps;
mod w_checks;

use gate::Gate;
pub use own_fock::{OwnBars, OwnFock, OwnFocks, OwnInactive};
pub use spans::Spans;
pub(crate) use spans::Switches;
pub use steps::{CasPart, FockSeed, FockTerms, Inactive, Lent, PairRule, Responded, Shape};
pub use w_checks::state;
pub(crate) use w_checks::{W_SYMMETRY, check_w, uniform_pairs};

/// The GPU the Lagrangian runs on: the privileged one.
const GPU0: usize = 0;

/// What one Z-vector cost H̃'s CI response, at info: its column's
/// products, every column of H̃ the solve applied (the probe's among
/// them), and the response's block solves, sweeps and sigmas over them,
/// the difference of `relaxed`'s counts `before` and `after` the solve.
pub(crate) fn log_zvector(
    what: &str,
    products: usize,
    before: ResponseCounts,
    after: ResponseCounts,
) {
    let solves = after.solves - before.solves;
    let sweeps = after.sweeps - before.sweeps;
    #[expect(clippy::cast_precision_loss, reason = "counts")]
    let mean = sweeps as f64 / solves.max(1) as f64;
    log::info!(
        "{what}: the Z-vector: {products} products, {} columns of H̃; CI response: solves {solves}  \
         sweeps {sweeps} (mean {mean:.1}, most {})  sigmas {} in the solves + {} for H'c",
        after.columns - before.columns,
        after.most_sweeps,
        after.solve_sigmas - before.solve_sigmas,
        after.derivative_sigmas - before.derivative_sigmas,
    );
}

/// The sums a Lagrangian's steps add onto: a functional's h̄ and Λ, and X.
///
/// Λ is a [`LambdaMo`](crate::functional::LambdaMo).
pub struct Adjoints<'s, H, L, X> {
    /// h̄, `n_mo²` on gpu0.
    pub h_bar: &'s mut H,
    /// Λ, `n_aux n_mo²`, on gpu0 or by its rows.
    pub lambda: L,
    /// X, `n_mo²` column-major on gpu0.
    pub x: &'s mut X,
}

/// The manager's call and the point a Lagrangian is taken at: the
/// orbitals, the core Hamiltonian and Cᵀ h C on gpu0, and the average's
/// roots.
#[derive(Clone, Copy)]
pub struct Point<'p> {
    /// The manager B is transformed by.
    pub manager: &'p EriManager,
    /// Its dimensions.
    pub dims: &'p EriDims,
    /// The orbital basis.
    pub basis: &'p BasisSet,
    /// The orbitals C, `n_ao × n_mo` column-major.
    pub c: Part<'p, f64>,
    /// The core Hamiltonian over the AOs, `n_ao²`.
    pub h_ao: Part<'p, f64>,
    /// Cᵀ h C, `n_mo²`.
    pub h_mo: Part<'p, f64>,
    /// The roots' α and β string sets.
    pub strings: (&'p DeviceStringSet<'p>, &'p DeviceStringSet<'p>),
    /// The roots, unit vectors side by side in the full layout.
    pub roots: Part<'p, f64>,
    /// A weight a root.
    pub weights: &'p [f64],
    /// An energy a root.
    pub energies: &'p [f64],
}

/// The multipliers a Lagrangian writes.
pub struct Solved<'o> {
    /// z^c, `n_mo²`, symmetric.
    pub inactive: &'o mut [f64],
    /// Z over the packed pairs.
    pub z_o: &'o mut [f64],
    /// z, every root's in the full layout.
    pub z_c: &'o mut [f64],
    /// Θ, one a rotating pair.
    pub theta: &'o mut [f64],
    /// ζ, one a pair r < s.
    pub zeta: &'o mut [f64],
}

/// The Z-vector's solve.
pub struct Response<'r, 'h, 'i, 'd> {
    /// H̃ at the weights.
    pub relaxed: &'r mut RelaxedHessian<'h, 'i>,
    /// diag(H) over the packed pairs.
    pub diagonal: &'r [f64],
    /// The bar on the unreduced residual, `[casscf] response_tolerance`.
    pub tolerance: f64,
    /// The dynamic weights' term.
    pub dynamic: Option<&'r Dynamic<'d>>,
    /// An earlier (Z, z, Θ) to start from.
    pub start: Option<(&'r [f64], &'r [f64], &'r [f64])>,
    /// The folded solve's (e, s): s e joins the orbital rows, and no gate.
    pub extra: Option<(&'r [f64], f64)>,
}

/// The downstream's tenants carved from a lease for one body
/// ([`Spans::carve`]).
pub struct Tenants<'a> {
    /// The method its messages name ([`Shape::method`]).
    pub(crate) method: &'static str,
    pub(crate) f: Functional,
    pub(crate) roots: usize,
    /// The seeds E\[W\] backwards takes at once, a ȳ each: one, but for NEVPT2's streamed layout at two.
    pub(crate) seeds: usize,
    pub(crate) dim: usize,
    pub(crate) count: usize,
    pub(crate) overlaps: Option<DeviceScratch<'a, f64>>,
    pub(crate) y: DeviceScratch<'a, f64>,
    pub(crate) a: DeviceScratch<'a, f64>,
    pub(crate) z: DeviceScratch<'a, f64>,
    pub(crate) w_act: DeviceScratch<'a, f64>,
    pub(crate) packed: DeviceScratch<'a, f64>,
    pub(crate) scratch: DeviceScratch<'a, f64>,
    pub(crate) sigma: Sigma<'a>,
    pub(crate) block: BlockTenants<'a>,
    /// [`Spans`]' `coupled`, carved: step 6 takes the coupled solve.
    coupled: Option<(coupled::Tenants<'a>, DeviceScratch<'a, f64>)>,
    pub(crate) host: Option<PinnedScratch<'a, f64>>,
    pub(crate) work: PinnedScratch<'a, f64>,
    /// [`Spans`]' `gated`.
    pub(crate) gated: bool,
    /// Whether a folded solve has said it skips the gate.
    folded: bool,
    pub(crate) gate: Option<Gate<'a>>,
    /// A control for the steps' tests, false when carved: true takes
    /// W′ = 0 in [`Tenants::respond`], q and u zero and the Z-vector
    /// the fixed-weight solve's (no `Dynamic` term in H̃; p and a
    /// still reported), the fixed-weight Lagrangian at the converged
    /// weights, which misses a dynamically weighted reference
    /// (`docs/nevpt2_gradient.md`, "The bars"); its gate's blocks are
    /// returned, not refused.
    #[doc(hidden)]
    pub without_q_and_u: bool,
}

impl Tenants<'_> {
    /// A of the functional and Φ, `n_mo²` column-major on gpu0, A_pq at
    /// `p + n_mo q`, after a Lagrangian.
    #[must_use]
    pub fn a(&self) -> Part<'_, f64> {
        part(&self.a, 0, self.a.len())
    }

    /// ȳ + y^c, raw, every root's CI vector's layout on gpu0, the first
    /// seed's, after a Lagrangian.
    #[must_use]
    pub fn y(&self) -> Part<'_, f64> {
        part(&self.y, 0, self.roots * self.dim)
    }

    /// The coupled solve's refusals, before anything is enqueued, on
    /// tenants laid out with it (`coupled`): `weights` that rotate a pair,
    /// `dynamic` weights or a `start`, none of which it takes
    /// (`fb_mcscf::coupled`, "Not taken").
    pub(crate) fn refuse_coupled(&self, weights: &[f64], dynamic: bool, start: bool) -> Result<()> {
        if self.coupled.is_none() {
            return Ok(());
        }
        let what = if rotating_pairs(weights).any(|r| r) {
            format!("rotation rows, and the weights {weights:?} rotate a pair")
        } else if dynamic {
            "dynamic weights' term".to_owned()
        } else if start {
            "start λ₀".to_owned()
        } else {
            return Ok(());
        };
        Err(Error::config(format!(
            "{} QD Lagrangian: the coupled solve takes no {what}: lay the tenants out for the \
             block solve",
            self.method
        )))
    }

    /// M = Cᵀ ȳ over `roots`, the tenants' ȳ from its root `column`, `n × n`
    /// column-major on the host, M_ij = c_i · ȳ_j: one gemm on gpu0 and one
    /// read.
    fn overlaps(
        &mut self,
        held: &mut Held<'_>,
        roots: &Part<'_, f64>,
        column: usize,
    ) -> Result<Vec<f64>> {
        let (n, dim) = (roots.len() / self.dim, self.dim);
        let overlaps = self
            .overlaps
            .as_mut()
            .expect("the tenants are the QD layout, Spans::qd's");
        let ni = blas_extent(&format!("{} Lagrangian: the roots", self.method), n)?;
        let di = blas_extent(&format!("{} Lagrangian: n_det", self.method), dim)?;
        let gpu = held.gpu(GPU0);
        gpu.gemm(
            OP_T,
            OP_N,
            ni,
            ni,
            di,
            1.0,
            roots,
            di,
            &part(&self.y, column * dim, n * dim),
            di,
            0.0,
            overlaps,
            ni,
        )?;
        let end = home(&mut self.host, "Lagrangian");
        let end = turn_read!(gpu.stream().download(end, &part(overlaps, 0, n * n))?)?;
        let got = end[..n * n].to_vec();
        self.host = Some(end);
        Ok(got)
    }

    /// Gᵀ Z over the roots on the host, `dynamic`'s G against the solve's Z
    /// (`z_o`, over the pairs): Z up into the packed pairs, one gemv on
    /// gpu0 and one read.
    fn along_gradients(
        &mut self,
        held: &mut Held<'_>,
        dynamic: &Dynamic<'_>,
        z_o: &[f64],
    ) -> Result<Vec<f64>> {
        let (n, count) = (self.roots, self.count);
        let ni = blas_extent(&format!("{} Lagrangian: the roots", self.method), n)?;
        let ci = blas_extent(&format!("{} Lagrangian: the pairs", self.method), count)?;
        let gpu = held.gpu(GPU0);
        let mut end = home(&mut self.host, "Lagrangian");
        end[..count].copy_from_slice(z_o);
        end = turn_read!(gpu.stream().upload(&mut self.packed, end)?)?;
        let overlaps = self
            .overlaps
            .as_mut()
            .expect("the tenants are the QD layout, Spans::qd's");
        gpu.gemv(
            OP_T,
            ci,
            ni,
            1.0,
            &dynamic.gradients,
            ci,
            &part(&self.packed, 0, count),
            0.0,
            &mut part_mut(overlaps, 0, n),
        )?;
        let end = turn_read!(gpu.stream().download(end, &part(overlaps, 0, n))?)?;
        let got = end[..n].to_vec();
        self.host = Some(end);
        Ok(got)
    }
}

#[cfg(test)]
mod tests {
    use fb_core::error_handling::ErrorKind;

    use super::check_w;

    /// A QD state within 1e-8 hartree of another is refused, naming both
    /// (`docs/nevpt2_gradient.md`, "The QD functional and its
    /// Lagrangian"): a constructed H_eff spectrum 5e-9 apart.
    #[test]
    fn a_qd_state_within_the_floor_of_another_is_refused_naming_both() {
        let u = [1.0, 0.0, 0.0, 1.0];
        for k in [0, 1] {
            let e = super::state(&[-1.0, -1.0 + 5e-9], &u, k).expect_err("a degenerate pair");
            assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
            assert!(e.to_string().contains("states 0 and 1"), "{e}");
        }
        let (w, gap) = super::state(&[-1.0, -1.0 + 2e-8], &u, 0).unwrap();
        assert_eq!(
            (w.as_slice(), gap > 1e-8),
            (&[1.0, 0.0, 0.0, 0.0][..], true)
        );
    }

    /// The W form's refusals (`docs/nevpt2_gradient.md`, "The QD
    /// functional and its Lagrangian", its rules row's check): each constructed W or weight is
    /// `InvalidConfig`, naming what is wrong; a W of trace 1 and one of
    /// trace 0 are taken at ω 1 and 0.
    #[test]
    fn a_wrong_w_or_weight_is_refused() {
        let weights = [0.5, 0.5];
        let good = [0.6, 0.2, 0.2, 0.4];
        assert_eq!(check_w(&good, &weights).unwrap(), 1.0);
        assert_eq!(check_w(&[0.3, 0.1, 0.1, -0.3], &weights).unwrap(), 0.0);
        let cases: [(&[f64], &[f64], &str); 5] = [
            (&[1.2, 0.2, 0.2, 0.8], &weights, "tr W is 2"),
            (&good[..3], &weights, "W holds 3 elements"),
            (&[0.6, 0.2, 0.2 + 1e-11, 0.4], &weights, "not symmetric"),
            (&[0.6, f64::NAN, f64::NAN, 0.4], &weights, "not finite"),
            (&good, &[1.0 - 1e-9, 1e-9], "under 1e-8"),
        ];
        for (w, weights, why) in cases {
            let e = check_w(w, weights).expect_err(why);
            assert_eq!(e.kind, ErrorKind::InvalidConfig, "{e}");
            assert!(e.to_string().contains(why), "{why}: {e}");
        }
    }
}
