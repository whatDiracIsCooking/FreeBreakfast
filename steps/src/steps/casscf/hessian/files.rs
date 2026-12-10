//! The `Output`s of `casscf_hessian_response` and `casscf_hessian`, their
//! accessors and their file lists (each step module's "Its files"), which
//! their `Entry::files` return, in a module of their own beside the steps,
//! which would pass their length's cap with them.

use fb_ci::strings::StringSet;
use fb_core::error_handling::Error;
use fb_core_gpu::budget::HeapSlab;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::solve::resolved;
use fb_mcscf::zvector::rotating_pairs;
use serde::Deserialize;
use serde_json::{Value, json};

use super::response::CasscfHessianResponseStep;
use super::sa_response::RESPONSE_TERMS;
use super::sum::CasscfHessianStep;
use crate::bus::{Config, Dims, Shared};
use crate::files::{File, HostArray, read_back};
use crate::registry::Entry;
use crate::steps::casscf::CasscfStep;
use crate::steps::hessian::rows;

/// The CP-CASSCF columns of one root (`docs/casscf_hessian.md`, "The
/// state-specific Hessian", "The state-averaged Hessian"),
///
/// ```text
/// A λ^x = −∂_x g        E_xλ λ^y = G^x_o · λ^y_o + G^x_c · λ^y_c
/// ```
///
/// λ^x a column a coordinate on the host, λ_o over the packed pairs, λ_c
/// unweighted in PySCF's `gen_g_hop` coordinates (`dim` a root, root r's
/// from `r dim`) and at a state average Θ, a pair that rotates at its
/// weights a column; G^x the energy's rows of `casscf_df_hessian`'s
/// right-hand sides. The response, `3 n_atom × 3 n_atom` at
/// `x · 3 n_atom + y` in hartree/bohr², as formed, before any
/// symmetrizing: of one root
/// E_xλ λ^y, of a state average's root its four terms (`terms`, each
/// laid out as the response) summed, L_xλ Λ twice, once transposed. Each
/// column's products of H̃ and unreduced residual, and the probe column's
/// Rayleigh quotient ρ ≥ λ_min(H̃).
pub struct CasscfHessianResponseOutput {
    pub(super) lambda_orbital: HeapSlab<f64>,
    pub(super) lambda_ci: HeapSlab<f64>,
    pub(super) lambda_theta: HeapSlab<f64>,
    pub(super) response: HeapSlab<f64>,
    pub(super) terms: HeapSlab<f64>,
    pub(super) products: HeapSlab<usize>,
    pub(super) residuals: HeapSlab<f64>,
    pub(super) rho: f64,
    /// The columns a batch of the solve takes.
    pub(super) columns: usize,
    pub(super) sets: (StringSet, StringSet),
}

impl CasscfHessianResponseOutput {
    /// The response, `3 n_atom × 3 n_atom` at `x · 3 n_atom + y`: `E_xλ
    /// λ^y` of one root, the four [`Self::terms`] summed of a state
    /// average's, `lxlambda_lambda` with its transpose.
    #[must_use]
    pub fn response(&self) -> &[f64] {
        &self.response
    }

    /// A state average's root's response terms by name, each laid out as
    /// [`Self::response`]: `lxlambda_lambda`, L_xλ λ^y; `root_hessian`,
    /// λ^x · ∇²E_I λ^y; `third`, λ^x · T(·, λ^y, z); `rotation`, the
    /// eliminated pairs' 2 ℋ^x_Is ℋ^y_Is / (E_I − E_s), zero when no pair
    /// holding root I has equal weights. None for one root.
    pub fn terms(&self) -> impl Iterator<Item = (&'static str, &[f64])> {
        let len = self.response.len().max(1);
        RESPONSE_TERMS.into_iter().zip(self.terms.chunks_exact(len))
    }

    /// λ_o, the packed pairs a column; λ_c, `dim × nroots` a column; and
    /// Θ, a rotating pair a column, empty for one root.
    #[must_use]
    pub fn lambda(&self) -> (&[f64], &[f64], &[f64]) {
        (&self.lambda_orbital, &self.lambda_ci, &self.lambda_theta)
    }

    /// Each column's products of H̃, its true residual's among them.
    #[must_use]
    pub fn products(&self) -> &[usize] {
        &self.products
    }

    /// Each column's unreduced residual, in the solve's rows.
    #[must_use]
    pub fn residuals(&self) -> &[f64] {
        &self.residuals
    }

    /// The probe column's Rayleigh quotient, a bound above H̃'s least
    /// eigenvalue.
    #[must_use]
    pub fn rho(&self) -> f64 {
        self.rho
    }

    /// The CP columns a batch of the solve took: the widest whose scratch
    /// is within `[eri] mem_per_gpu`, unset the manager's default.
    #[must_use]
    pub fn columns(&self) -> usize {
        self.columns
    }
}

/// The fields of `casscf_hessian_response.json` a load reads.
#[derive(Deserialize)]
struct Record {
    rho: f64,
    products: Vec<usize>,
    residuals: Vec<f64>,
}

/// The record's name.
const RECORD: &str = "casscf_hessian_response.json";

/// `casscf_hessian_response`'s files (its module's "Its files"), none
/// where `[casscf]` names no space, which setup refuses first.
pub(super) fn response_files(
    config: &Config,
    dims: &Dims,
) -> Vec<File<CasscfHessianResponseOutput>> {
    let n3 = 3 * dims.n_atom;
    let casscf = config.options::<CasscfStep>();
    let Ok(space) = casscf.space(config, dims) else {
        return Vec::new();
    };
    let r = casscf.nroots;
    let (na, nb) = space.electrons;
    let dim: usize = [na, nb]
        .map(|e| StringSet::new(space.n_act, e).map_or(0, |s| s.count()))
        .iter()
        .product();
    let count = Pairs::new(dims.n_ao, space.n_core, space.n_act).map_or(0, |p| p.count());
    let response: HostArray<CasscfHessianResponseOutput> = (|o| &o.response, |o| &mut o.response);
    let orbital: HostArray<CasscfHessianResponseOutput> =
        (|o| &o.lambda_orbital, |o| &mut o.lambda_orbital);
    let ci: HostArray<CasscfHessianResponseOutput> = (|o| &o.lambda_ci, |o| &mut o.lambda_ci);
    let mut files = Vec::from([
        File::<CasscfHessianResponseOutput>::record(
            RECORD,
            |out, _| {
                json!({
                    "rho": out.rho,
                    "products": out.products.to_vec(),
                    "residuals": out.residuals.to_vec(),
                })
            },
            |out, _, record| {
                let r: Record = read_back::<CasscfHessianResponseStep, _>(RECORD, record)?;
                if r.products.len() != out.products.len()
                    || r.residuals.len() != out.residuals.len()
                {
                    return Err(Error::config(format!(
                        "[{}] load = true: '{RECORD}' holds {} columns, not 3 n_atom = {}",
                        CasscfHessianResponseStep::TABLE,
                        r.products.len(),
                        out.products.len()
                    )));
                }
                out.rho = r.rho;
                out.products.copy_from_slice(&r.products);
                out.residuals.copy_from_slice(&r.residuals);
                Ok(())
            },
        ),
        File::host(
            "casscf_response_hessian.npy",
            Vec::from([n3, n3]),
            true,
            response,
        ),
        File::host(
            "casscf_lambda_orbital.npy",
            Vec::from([count, n3]),
            false,
            orbital,
        ),
        File::host("casscf_lambda_ci.npy", Vec::from([dim, r, n3]), false, ci),
    ]);
    if r > 1 {
        let Ok(weights) = resolved(&casscf.weights, r, None) else {
            return files;
        };
        let theta = rotating_pairs(&weights).filter(|&p| p).count();
        let lambda_theta: HostArray<CasscfHessianResponseOutput> =
            (|o| &o.lambda_theta, |o| &mut o.lambda_theta);
        let terms: HostArray<CasscfHessianResponseOutput> = (|o| &o.terms, |o| &mut o.terms);
        files.extend([
            File::host(
                "casscf_lambda_theta.npy",
                Vec::from([theta, n3]),
                false,
                lambda_theta,
            ),
            File::host(
                "casscf_response_terms.npy",
                Vec::from([RESPONSE_TERMS.len(), n3, n3]),
                true,
                terms,
            ),
        ]);
    }
    files
}

/// One root's three parts by name, in the order
/// [`CasscfHessianOutput::terms`] holds them: `hessian.json`'s `terms`
/// keys.
pub(super) const TERMS: [&str; 3] = ["explicit", "connection", "response"];

/// A state average's root's five parts by name, in the order
/// [`CasscfHessianOutput::terms`] holds them: E_xy at the Lagrangian, its
/// z part folded in (the explicit pass takes root I's densities and z's in
/// one call, so the z part has no piece of its own), then the response's
/// four ([`super::sa_response`]'s): `hessian.json`'s `terms` keys.
pub(super) const SA_TERMS: [&str; 5] = [
    "exy",
    "lxlambda_lambda",
    "root_hessian",
    "third",
    "rotation",
];

/// `hessian.json`'s name.
const TOTAL_RECORD: &str = "hessian.json";
/// The Hessian's file, `3 n_atom × 3 n_atom`.
const FILE: &str = "hessian.npy";

/// The CASSCF Hessian of one root on the host and what the run found of
/// it: its parts under `[hessian] terms`, its checks, the root and the
/// weights, of a state average z's record, the CP columns' record and the
/// frequencies.
pub struct CasscfHessianOutput {
    pub(super) total: HeapSlab<f64>,
    pub(super) terms: Option<HeapSlab<f64>>,
    /// The parts' names, [`TERMS`] of one root, [`SA_TERMS`] of a state
    /// average's.
    pub(super) names: &'static [&'static str],
    pub(super) root: usize,
    pub(super) weights: HeapSlab<f64>,
    /// `casscf_response`'s largest true residual and its products, all of
    /// them; none for one root.
    pub(super) z: Option<(f64, usize)>,
    pub(super) frequencies: HeapSlab<f64>,
    pub(super) modes: usize,
    pub(super) projected: f64,
    pub(super) asymmetry: f64,
    pub(super) sum_rule: f64,
    pub(super) energy: f64,
    pub(super) gradient_norm: f64,
    /// The CP columns' products, all of them, largest unreduced residual
    /// and the probe's ρ.
    pub(super) cp: (usize, f64, f64),
}

impl CasscfHessianOutput {
    /// `d²E/dx dy`, `3 n_atom × 3 n_atom` hartree/bohr², element `(x, y)`
    /// at `x 3 n_atom + y`: the parts' sum symmetrized, exactly symmetric.
    #[must_use]
    pub fn total(&self) -> &[f64] {
        &self.total
    }

    /// Under `[hessian] terms`, each part by its name, as summed, before
    /// symmetrizing; none without. Of one root, summing to the total:
    /// `explicit` (the one-electron, nuclear, three-center, metric and the
    /// three cross terms of E_xy), `connection` (E_xy's connection terms,
    /// `−Σ W S^xy` among them) and `response` (E_xλ λ^y). Of a state
    /// average's root: `exy` (E_xy at the Lagrangian, z's part folded in),
    /// `lxlambda_lambda` (L_xλ λ^y, which the total takes with its
    /// transpose), `root_hessian` (λ^x · ∇²E_I λ^y) and `third` (λ^x ·
    /// T(·, λ^y, z)).
    pub fn terms(&self) -> impl Iterator<Item = (&'static str, &[f64])> {
        let len = self.total.len().max(1);
        let names = self.names;
        self.terms
            .iter()
            .flat_map(move |t| names.iter().copied().zip(t.chunks_exact(len)))
    }

    /// The root, 0-based, and `[casscf]`'s weights.
    #[must_use]
    pub fn root(&self) -> (usize, &[f64]) {
        (self.root, &self.weights)
    }

    /// Of a state average's root, `casscf_response`'s largest true
    /// residual `‖H̃ z_o + g_I‖` and its products of H̃, all of them; none
    /// for one root.
    #[must_use]
    pub fn z(&self) -> Option<(f64, usize)> {
        self.z
    }

    /// The internal modes' wavenumbers, cm⁻¹, ascending, an imaginary one
    /// negative: `3 n_atom − 6`, `3 n_atom − 5` for a linear molecule.
    #[must_use]
    pub fn frequencies(&self) -> &[f64] {
        &self.frequencies[..self.modes]
    }

    /// The largest `|H − Hᵀ|` of the parts' sum, which symmetrizing
    /// discards.
    #[must_use]
    pub fn asymmetry(&self) -> f64 {
        self.asymmetry
    }

    /// The largest `|Σ_A H[3 A + k][y]|` of [`Self::total`].
    #[must_use]
    pub fn sum_rule(&self) -> f64 {
        self.sum_rule
    }

    /// The root's energy, hartree, and the CASSCF's ‖g‖, to which the
    /// Hessian is first order.
    #[must_use]
    pub fn energy(&self) -> (f64, f64) {
        (self.energy, self.gradient_norm)
    }
}

/// The fields of `hessian.json` a load reads.
#[derive(Deserialize)]
struct TotalRecord {
    asymmetry: f64,
    sum_rule: f64,
    energy: f64,
    gradient_norm: f64,
    root: usize,
    weights: Vec<f64>,
    z: Option<ZRecord>,
}

/// `hessian.json`'s `z`, a state average's.
#[derive(Deserialize)]
struct ZRecord {
    residual: f64,
    products: usize,
}

/// `hessian.json` and `hessian.npy` (`casscf_hessian`'s module doc's "Its
/// files").
pub(super) fn total_files(dims: &Dims) -> Vec<File<CasscfHessianOutput>> {
    let x = 3 * dims.n_atom;
    let total: HostArray<CasscfHessianOutput> = (|out| &out.total, |out| &mut out.total);
    Vec::from([
        File::<CasscfHessianOutput>::record(TOTAL_RECORD, record, |out, _, record| {
            let r: TotalRecord = read_back::<CasscfHessianStep, _>(TOTAL_RECORD, record)?;
            if r.root != out.root || r.weights.len() != out.weights.len() {
                return Err(Error::config(format!(
                    "[{}] load = true: '{TOTAL_RECORD}' is root {} of {} roots, not [hessian] \
                     root = {} of [casscf]'s {}",
                    CasscfHessianStep::TABLE,
                    r.root,
                    r.weights.len(),
                    out.root,
                    out.weights.len()
                )));
            }
            (out.asymmetry, out.sum_rule) = (r.asymmetry, r.sum_rule);
            (out.energy, out.gradient_norm) = (r.energy, r.gradient_norm);
            out.weights.copy_from_slice(&r.weights);
            out.z = r.z.map(|z| (z.residual, z.products));
            Ok(())
        }),
        File::host(FILE, Vec::from([x, x]), false, total),
    ])
}

/// `hessian.json` from the `Output` (the module doc's "Its files").
fn record(out: &CasscfHessianOutput, shared: &Shared) -> Value {
    let x = 3 * shared.dims.n_atom;
    let (products, residual, rho) = out.cp;
    let mut record = json!({
        "asymmetry": out.asymmetry,
        "sum_rule": out.sum_rule,
        "energy": out.energy,
        "gradient_norm": out.gradient_norm,
        "root": out.root,
        "weights": out.weights.to_vec(),
        "cp": { "products": products, "residual": residual, "rho": rho },
        "frequencies": out.frequencies(),
    });
    if let Some((residual, products)) = out.z {
        record["z"] = json!({ "products": products, "residual": residual });
    }
    if out.terms.is_some() {
        record["terms"] = out
            .terms()
            .map(|(name, t)| (name.to_owned(), rows(t, x)))
            .collect::<serde_json::Map<_, _>>()
            .into();
    }
    record
}
