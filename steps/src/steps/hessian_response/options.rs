//! `[scf.response]`, the `hessian_response` step's options
//! ([`HessianResponseTable`]), beside the step, in a module of its own
//! since `hessian_response.rs` is at its length's ceiling, with setup's
//! default of `explicit_orbital_hessian` under `[scf]` or `[mp2]` with
//! `[hessian]` ([`resolve_explicit`]) and the triangle's sizes the key
//! plans by ([`triangle`], [`store_len`]).

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::flow::Step;
use serde::Deserialize;

use fb_integrals::df_eri::EriManager;

use crate::bus::{Config, Dims, Shared};
use crate::registry::{Entry, Table};
use crate::steps::hessian_response::HessianResponseStep;

/// The `[scf.response]` table configures the CPHF of the closed-shell DF-RHF
/// Hessian's response ([`HessianResponseStep`](crate::HessianResponseStep)).
///
/// Every key is at its default when absent (`docs/hessian.md`, "Config"). The
/// response is bound to the SCF's solution, so its table is dotted under
/// `[scf]` (`docs/step.md`, "A key lives with its step"); it is an
/// intermediate, so the table tunes and plans nothing: it is read where
/// `[hessian]` or `[cubic]` plans the response, under the SCF or MP2, and
/// refused where nothing does. A key out of range is `InvalidConfig` naming
/// it; an unknown key is refused as parsing refuses one, naming it and its
/// line.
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
/// assert_eq!((table.kept_pair_threshold, table.max_kept_pairs), (None, None));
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
    /// the vir-occ and occ-occ blocks alone, in place of a J/K call over
    /// the fitted tensor that forms each density's whole `n_ao²` J and K
    /// (`docs/hessian.md`, "The CPHF's product from the MO store"). The
    /// `mo_store` step, which `hessian_response` asks the plan for, builds
    /// the store for it, about one more packed B on the host heap.
    /// `explicit_orbital_hessian` takes the sweeps' products before it.
    /// Default true: a plan the host cap refuses with the store is refused,
    /// `Allocation` naming the key, the store's bytes and the cap; false,
    /// the fitted passes.
    pub mo_store_product: bool,
    /// τ, the inner-outer CPHF (`docs/hessian.md`, "The solver", "The kept
    /// exchange"): each block's CPHF a flexible conjugate gradient on the
    /// MO store's exact fp64 product, preconditioned by a solve on the
    /// kept exchange, the orbital Hessian with its exchange kept only for
    /// the Pipek-Mezey occupied pairs whose fitted norm reaches τ, in
    /// fp32. Its blocks are held on each GPU at `max_kept_pairs` pairs of
    /// `n_vir²` floats, a plan past the device cap refused naming the key
    /// and their bytes. Absent, off: the plain
    /// solve. Not positive and finite, and beside
    /// `explicit_orbital_hessian = true` or `mo_store_product = false`,
    /// `InvalidConfig`; with it set an unset `explicit_orbital_hessian` is
    /// off. `[eri] fp32_copy` leaves its outer fp64. It pays past the
    /// triangle's host cap on a card whose fp32 rate is within about 5
    /// times its fp64 rate (`docs/hessian.md`, "The kept exchange").
    pub kept_pair_threshold: Option<f64>,
    /// The most occupied pairs the kept exchange holds, at least 1: the
    /// plan holds each GPU's blocks at this many pairs, made before the
    /// localization knows how many τ keeps, and a run whose norms keep
    /// more is refused, `Unsupported`, naming the key and the pairs kept
    /// (`docs/hessian.md`, "The kept exchange"). Absent, every pair,
    /// `n_occ (n_occ + 1) / 2`, the all-pairs bound, which the norms never
    /// pass; past it, the bound. At 0, or without `kept_pair_threshold`,
    /// `InvalidConfig`.
    pub max_kept_pairs: Option<usize>,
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
            kept_pair_threshold: None,
            max_kept_pairs: None,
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
    /// a `kept_pair_threshold` that is not a positive finite number, or
    /// set beside `explicit_orbital_hessian = true` or `mo_store_product =
    /// false`, `InvalidConfig` naming both keys; a `max_kept_pairs` of 0
    /// or without `kept_pair_threshold`, `InvalidConfig`; under MP2's or
    /// CCSD's `[hessian]` a `moment_derivatives` past 1, `Unsupported`.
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
        if let Some(tau) = self.kept_pair_threshold {
            if !(tau > 0.0 && tau.is_finite()) {
                return Err(Error::config(format!(
                    "{at}: [scf.response] kept_pair_threshold = {tau}, which is not a positive \
                     finite number"
                )));
            }
            if self.explicit_orbital_hessian == Some(true) {
                return Err(Error::config(format!(
                    "{at}: [scf.response] kept_pair_threshold = {tau} beside \
                     explicit_orbital_hessian = true: the inner-outer CPHF's outer product is \
                     the MO store's, not the triangle's; set one"
                )));
            }
            if !self.mo_store_product {
                return Err(Error::config(format!(
                    "{at}: [scf.response] kept_pair_threshold = {tau} beside mo_store_product = \
                     false: the inner-outer CPHF's outer product and its kept exchange are the \
                     MO store's"
                )));
            }
        }
        match (self.max_kept_pairs, self.kept_pair_threshold) {
            (Some(0), _) => {
                return Err(Error::config(format!(
                    "{at}: [scf.response] max_kept_pairs is at least 1"
                )));
            }
            (Some(cap), None) => {
                return Err(Error::config(format!(
                    "{at}: [scf.response] max_kept_pairs = {cap} without kept_pair_threshold: \
                     it caps the kept exchange's pairs, which only the threshold keeps"
                )));
            }
            _ => {}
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
        let method = (crate::steps::mp2::hessian::planned(config).then_some("[mp2]")).or(
            (config.written::<crate::steps::ccsd::CcsdStep>()
                && config.written::<crate::Hessian<crate::Scf>>())
            .then_some("[ccsd]"),
        );
        if let Some(method) = method
            && self.moment_derivatives != 1
        {
            return Err(Error::unsupported(format!(
                "{at}: [scf.response] moment_derivatives = {} under {method} with [hessian], \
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
/// off and the CPHF's products are `mo_store_product`'s; off with
/// `kept_pair_threshold` set, whose outer product is the store's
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
    let kept = config
        .options::<HessianResponseStep>()
        .kept_pair_threshold
        .is_some();
    let fits = !kept && triangle_fits(triangle(dims.eri.n_aux, (o, v)), host_cap);
    (config
        .options_mut::<HessianResponseStep>()
        .explicit_orbital_hessian)
        .get_or_insert(fits);
}

/// The explicit orbital Hessian's triangle at `(n_occ, n_vir)` orbitals
/// over `n_aux` aux functions: its doubles, `n_vo (n_vo + 1) / 2` at `n_vo
/// = n_vir n_occ`, its bytes and the bytes of the MO store it is built
/// from ([`EriManager::mo_store_lens`]), each `None` past a `usize`.
pub(crate) fn triangle(n_aux: usize, (o, v): (usize, usize)) -> [Option<usize>; 3] {
    let n_vo = o * v;
    let len = n_vo.checked_mul(n_vo + 1).map(|t| t / 2);
    let mo_store = EriManager::mo_store_lens(n_aux, (o, v))
        .and_then(|l| l.iter().try_fold(0usize, |sum, len| sum.checked_add(*len)));
    let bytes = |len: Option<usize>| len.and_then(|l| l.checked_mul(size_of::<f64>()));
    [len, bytes(len), bytes(mo_store)]
}

/// Whether the triangle and the MO store it is built from fit the host
/// cap together: where `[scf.response] explicit_orbital_hessian` takes the
/// sweeps' products under `[hessian]` with the key unset
/// ([`resolve_explicit`]), and past which the key set refuses.
fn triangle_fits([_, store, blocks]: [Option<usize>; 3], host_cap: u64) -> bool {
    store
        .zip(blocks)
        .and_then(|(s, b)| s.checked_add(b))
        .is_some_and(|both| both as u64 <= host_cap)
}

/// The explicit orbital Hessian's triangle's doubles, with `[scf.response]
/// explicit_orbital_hessian` on; 0 with it off.
///
/// # Errors
/// `Unsupported` for a triangle, with the MO store it is built from,
/// past the host cap, naming the bytes of each and the cap's, so
/// `--budget-only` refuses it before the SCF.
pub(super) fn store_len(shared: &Shared, (o, v): (usize, usize)) -> Result<usize> {
    if shared
        .options::<HessianResponseStep>()
        .explicit_orbital_hessian
        != Some(true)
    {
        return Ok(0);
    }
    let sizes = triangle(shared.dims.eri.n_aux, (o, v));
    match sizes[0] {
        Some(len) if triangle_fits(sizes, shared.host_cap) => Ok(len),
        _ => Err(Error::unsupported(format!(
            "[scf.response] explicit_orbital_hessian: the explicit orbital Hessian of {o} occupied \
             and {v} virtual orbitals takes {} bytes of the host heap and the MO store it is \
             built from {} more, past the host cap's {}; turn the key off, and the CPHF runs \
             over the fitted tensor",
            sizes[1].map_or_else(|| "more than a usize of".to_owned(), |b| b.to_string()),
            sizes[2].map_or_else(|| "more than a usize of".to_owned(), |b| b.to_string()),
            shared.host_cap
        ))),
    }
}
