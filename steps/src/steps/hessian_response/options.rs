//! `[scf.response]`, the `hessian_response` step's options
//! ([`HessianResponseTable`]), beside the step, in a module of its own
//! since `hessian_response.rs` is at its length's ceiling, with setup's
//! default of `explicit_orbital_hessian` under `[scf]` or `[mp2]` with
//! `[hessian]` ([`resolve_explicit`]).

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::flow::Step;
use serde::Deserialize;

use crate::bus::{Config, Dims};
use crate::registry::{Entry, Table};
use crate::steps::hessian_response::HessianResponseStep;

/// `[scf.response]`: the CPHF of the closed-shell DF-RHF Hessian's
/// response ([`HessianResponseStep`](crate::HessianResponseStep)), every
/// key at its default when absent (`docs/hessian.md`, "Config"). The
/// response is bound to the SCF's solution, so its table is dotted under
/// `[scf]` (`docs/step.md`, "A key lives with its step"); it is an
/// intermediate, so the table tunes and plans nothing: it is read where
/// `[hessian]` or `[cubic]` plans the response, under the SCF or MP2,, and refused where nothing does. A key out of range is
/// `InvalidConfig` naming it; an unknown key is refused as parsing refuses
/// one, naming it and its line.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Config, HessianResponseStep};
///
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(base, Path::new(".")).unwrap();
/// let table = config.options::<HessianResponseStep>();
/// assert_eq!((table.tolerance, table.max_iterations), (None, 100));
/// assert_eq!(table.explicit_orbital_hessian, None);
/// assert!(table.mo_store_product);
/// assert_eq!(table.moment_derivatives, 1);
/// let text = format!("{base}[scf]\nmax_iterations = 50\n[scf.response]\ntolerance = 1e-8\n");
/// let config = Config::parse(&text, Path::new(".")).unwrap();
/// assert_eq!(config.options::<HessianResponseStep>().tolerance, Some(1e-8));
/// let error = Config::parse(&format!("{base}[hessian]\ntolerance = 1e-8\n"), Path::new("."))
///     .unwrap_err();
/// assert_eq!(
///     error.message,
///     "config:8: [hessian] tolerance is now [scf.response] tolerance"
/// );
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct HessianResponseTable {
    /// The CPHF's absolute tolerance on each column's residual norm,
    /// positive, kept as set. Absent, 1e-6, or a reader's
    /// tighter ceiling ([`ResponseRequest::tolerance`]): the Hessian's
    /// response term and the dipole derivative read U in forms stationary
    /// in the solves, off by at most `4 ‖r^x‖ ‖r^y‖ / λ_min(M)`, 4e-11 at
    /// 1e-6 and a gap of 0.1 hartree, against the 1e-7 and 1e-8 bars
    /// (`docs/hessian.md`, "The bars").
    ///
    /// [`ResponseRequest::tolerance`]: crate::ResponseRequest::tolerance
    pub tolerance: Option<f64>,
    /// The most sweeps a batch of the CPHF takes, at least 1; a column
    /// still above the tolerance after them fails the run with
    /// `MaxIterationsExceeded`, naming the step. Default 100.
    pub max_iterations: usize,
    /// The CPHF's product from the explicit orbital Hessian, its
    /// two-electron part `4 (ai|bj) − (ab|ij) − (aj|bi)` built once from
    /// the MO store into a triangle on the host heap, `(n_vir n_occ)² / 2`
    /// doubles, and each sweep a pass over it, in place of a pass over the
    /// fitted tensor (`docs/hessian.md`, "The explicit orbital Hessian").
    /// Set true, the plan refuses the store past the host cap, naming its
    /// bytes; false, the products are `mo_store_product`'s. Absent, the
    /// default: under `[hessian]`, the SCF's or MP2's, on where the
    /// triangle and the MO store fit the host cap, else off; off under
    /// `[cubic]` alone (`docs/hessian.md`, "Config").
    pub explicit_orbital_hessian: Option<bool>,
    /// The CPHF's products from the MO store: each sweep's `M U` and
    /// G(D_S^x) contracted from its blocks `(ij|Q)`, `(ai|Q)` and `(ab|Q)`,
    /// the vir-occ and occ-occ blocks alone, in place of a J/K pass over
    /// the fitted tensor that forms each density's whole `n_ao²` J and K
    /// (`docs/hessian.md`, "The CPHF's product from the MO store"). The
    /// `mo_store` step, which `hessian_response` asks the plan for, builds
    /// the store for it, about one more packed B on the host heap.
    /// `explicit_orbital_hessian` takes the sweeps' products before it.
    /// Default true: a plan the host cap refuses with the store is refused,
    /// `Allocation` naming the key, the store's bytes and the cap; false,
    /// the fitted passes.
    pub mo_store_product: bool,
    /// The highest order of the moments whose derivatives by the nuclei
    /// the `hessian` step forms, 1 to 3: 1 the dipole's alone, for the IR
    /// intensities; 2 the quadrupole's too and 3 the octupole's, written
    /// to `hessian.json` as `quadrupole_derivative` and
    /// `octupole_derivative` (`docs/hessian.md`, "Intensities"). Each
    /// order's moments are response columns of their own in the last
    /// batch's CPHF, 6 more at 2 and 16 at 3, read in the stationary form
    /// as the dipole's are; the `hessian` step reads the order from the
    /// response's `Output`. Default 1.
    pub moment_derivatives: usize,
    /// Whether the `hessian_response` step reads its files from the run's
    /// input instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `hessian_response` step writes its files at its end;
    /// absent, the step's default, false ([`Config::writes`]).
    pub write: Option<bool>,
}

impl Default for HessianResponseTable {
    fn default() -> Self {
        HessianResponseTable {
            tolerance: None,
            max_iterations: 100,
            explicit_orbital_hessian: None,
            mo_store_product: true,
            moment_derivatives: 1,
            load: false,
            write: None,
        }
    }
}

impl Table for HessianResponseTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Refuse a tolerance that is not a positive finite number, a
    /// `max_iterations` of 0 or a `moment_derivatives` outside 1 to the
    /// moment integrals' highest order, `InvalidConfig` naming the key;
    /// under MP2's `[hessian]` a `moment_derivatives` past 1,
    /// `Unsupported`.
    fn check(&self, config: &Config, _: &Dims) -> Result<()> {
        let at = config
            .tables
            .at(HessianResponseStep::TABLE)
            .unwrap_or_default();
        if let Some(tolerance) = self.tolerance
            && !(tolerance > 0.0 && tolerance.is_finite())
        {
            return Err(Error::config(format!(
                "{at}: [scf.response] tolerance = {tolerance}, which is not a positive finite \
                 number"
            )));
        }
        if self.max_iterations == 0 {
            return Err(Error::config(format!(
                "{at}: [scf.response] max_iterations is at least 1"
            )));
        }
        let most = fb_integrals_host::r_moment::MAX_ORDER;
        if !(1..=most).contains(&self.moment_derivatives) {
            return Err(Error::config(format!(
                "{at}: [scf.response] moment_derivatives = {}, not between 1 (the dipole) and \
                 {most} (the octupole)",
                self.moment_derivatives
            )));
        }
        if crate::steps::mp2::hessian::planned(config) && self.moment_derivatives != 1 {
            return Err(Error::unsupported(format!(
                "{at}: [scf.response] moment_derivatives = {} under [mp2] with [hessian], \
                 which forms no moment's derivative past the dipole's",
                self.moment_derivatives
            )));
        }
        Ok(())
    }
}

/// `[scf.response] explicit_orbital_hessian` unset under `[scf]` or
/// `[mp2]` with `[hessian]`, set by setup at `(n_occ, n_vir, n_aux)` and
/// the host cap: on where the triangle and the MO store fit the cap, else
/// off and the CPHF's products are `mo_store_product`'s
/// (`docs/hessian.md`, "The explicit orbital Hessian"). A product from the
/// store contracts every aux row, `n_aux (1/n_occ + 3/n_vir)` times a
/// sweep over the triangle's multiply-adds, and the triangle's build is
/// `1.5 n_aux` such columns, once. A key set, and any other run's, is
/// left as it is: unset is off there. The cap is the whole host cap, not
/// what the rest of the plan leaves, which setup cannot know: the other
/// host charges are the budget's, made after it, once. A cap that holds
/// the two and not the rest is refused at planning time, naming the key
/// (`docs/hessian.md`, "The explicit orbital Hessian").
pub(crate) fn resolve_explicit(config: &mut Config, dims: &Dims, host_cap: u64) {
    let method = config.method().map(|m| m.name);
    if !(config.written::<crate::Hessian<crate::Scf>>()
        && matches!(method, Some(crate::ScfStep::NAME | crate::Mp2Step::NAME)))
    {
        return;
    }
    let (o, v) = (dims.n_beta, dims.n_ao.saturating_sub(dims.n_beta));
    let fits = super::triangle_fits(super::triangle(dims.eri.n_aux, (o, v)), host_cap);
    (config
        .options_mut::<HessianResponseStep>()
        .explicit_orbital_hessian)
        .get_or_insert(fits);
}
