//! What the cubic's three part steps share (`docs/cubic.md`, "Steps"):
//! their terms are `(3 n_atom)³` at `(x 3 n_atom + y) 3 n_atom + z`, each
//! summed over the splits of its triple where it has them
//! ([`sum_splits`](fb_integrals::df_eri::sum_splits), `fb-integrals`'), and each one of the step's files, a `.npy` of shape
//! `[3 n_atom; 3]` in C order as it is held (`docs/step_files.md`,
//! "Files"), which the generic load and write walk ([`cube_files`]);
//! with them and `[cubic]` ([`CubicTable`]), the `cubic` step's options, here beside
//! what the four share since `cubic.rs` is at its length's ceiling.

use fb_core::error_handling::{Error, Result};
use fb_integrals::df_eri::EriManager;
use serde::Deserialize;

use crate::bus::{Config, Dims};
use crate::files::{File, HostArray};
use crate::registry::{STEPS, Table};
use crate::steps::Entry;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::cubic::sum::refused;
use crate::steps::cubic::Cubic;
use crate::steps::densities::Scf;
use crate::steps::eri::EriStep;
use crate::steps::eri::options::EriMode;
use crate::steps::hessian::ResponseRequest;
use crate::steps::hessian::df::DfHessian;

/// A cubic part step's files, its [`Entry::files`]: each a term of its
/// `Output` by its two accessors, of shape `[3 n_atom; 3]`, written and
/// read in C order as it is held (`docs/step_files.md`, "Files").
pub(crate) fn cube_files<O>(
    dims: &Dims,
    files: impl IntoIterator<Item = (&'static str, HostArray<O>)>,
) -> Vec<File<O>> {
    let x = 3 * dims.n_atom;
    (files.into_iter())
        .map(|(name, term)| File::host(name, Vec::from([x, x, x]), true, term))
        .collect()
}

/// What each of the cubic's steps that reads `hessian_response`'s
/// first-order stacks requests of it (`docs/cubic.md`, "Config"): S^x and
/// `F^[x]` kept, and the CPHF's tolerance at most 1e-10 where `[scf.response]
/// tolerance` is not set (`docs/cubic.md`, "The CPHF's residual"): the
/// 2n + 1 cubic moves at first order in the residual, by at most
/// `12 τ ‖B^yz‖ / λ_min(M)`, about `600 τ` on a molecule: 6e-8 of an
/// element at 1e-10, where the Hessian's 1e-6 leaves 6e-4. The device
/// tests set their own tighter tolerance and carry this term at it
/// (`docs/cubic.md`, "The bars").
pub(crate) const REQUEST: ResponseRequest = ResponseRequest {
    stacks: false,
    first_order: true,
    tolerance: Some(1e-10),
};

/// The `[cubic]` table requests the analytic cubic force constants of the
/// closed-shell DF-RHF or of one root of the DF-CASSCF, after the Hessian.
///
/// Its page is `docs/cubic.md`, "Config"; `docs/casscf_cubic.md`, "Config",
/// and every key is at its default when absent. The request is the cubic of
/// the run's method, whose plan holds the Hessian; under the SCF its steps
/// request the response's first-order stacks and a tighter tolerance
/// ([`ResponseRequest`]). Setup refuses, `Unsupported`: an open shell, at
/// `[molecule]`'s spin line, in the one shape of a property's refusal; a
/// basis past the cubic kernels' reach
/// ([`EriManager::cubic_reach`](crate::EriManager::cubic_reach)); and
/// `[df_hessian] cross_pair_threshold`, whose localized pairs the first-order
/// stores do not take. Beside `[casscf]`, the CASSCF's refusals of `root` and
/// of a state average (`casscf::cubic::sum`'s `refused`).
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Config, Cubic, Scf};
///
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(base, Path::new(".")).unwrap();
/// assert!(!config.options::<Cubic<Scf>>().terms);
/// let set = format!("{base}[cubic]\nterms = true\n");
/// let config = Config::parse(&set, Path::new(".")).unwrap();
/// assert!(config.options::<Cubic<Scf>>().terms);
/// ```
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct CubicTable {
    /// The four groups E3, E2, E1 and E0 apart: `cubic.json`'s `terms`,
    /// each group's norm and, where it has them, its Coulomb and exchange
    /// parts', and `cubic_<group>.npy` beside the sum. Default false: the
    /// sum alone.
    pub terms: bool,
    /// Beside `[casscf]`, the root whose cubic is asked for, 0-based, below
    /// `[casscf] nroots`, and the root of a `[hessian]` or `[gradient]`
    /// beside it. Absent, root 0; refused, `InvalidConfig` at the table's
    /// line, under any other method.
    pub root: Option<usize>,
    /// Whether the `cubic` step reads `cubic.npy` and `cubic.json` from
    /// the run's input instead of summing the groups. Default false.
    pub load: bool,
    /// Whether the `cubic` step writes its files at its end; absent, the
    /// step's default, true ([`Config::writes`]).
    pub write: Option<bool>,
}

impl Table for CubicTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Where the config asks for the cubic: the run's method's own refusal
    /// of the reference first; then, under a method of [`Cubic<M>`](Cubic)
    /// but `[nevpt2]`, which takes an open shell (`docs/casscf_cubic.md`,
    /// "Closed and open shells"), an open shell refused, `Unsupported` at
    /// `[molecule]`'s spin line, in the one shape of `docs/derivatives.md`,
    /// "The refusal"; `[df_hessian]
    /// cross_pair_threshold` refused, `Unsupported`; a `root` beside any
    /// method but `[casscf]`, `InvalidConfig`, and beside it the CASSCF's
    /// refusals (`casscf::cubic::sum`'s `refused`); and a basis past
    /// [`EriManager::cubic_reach`]. Under any other method the plan's
    /// refusal of the property is the one.
    fn check(&self, config: &Config, dims: &Dims) -> Result<()> {
        if !config.written::<Cubic<Scf>>() {
            return Ok(());
        }
        // The method's own refusal of the reference first: a reference the
        // method refuses is no property's.
        if let Some(row) = config.method() {
            (row.check)(config, dims)?;
        }
        let method = config.method().map(|row| row.name);
        let implemented = (STEPS.iter())
            .any(|r| r.table == Cubic::<Scf>::TABLE && r.method.is_some() && r.method == method);
        if !implemented {
            return Ok(());
        }
        if dims.n_alpha != dims.n_beta && !config.written::<crate::Nevpt2Step>() {
            let method = method.unwrap_or_default();
            return Err(Error::unsupported(format!(
                "{}: [cubic]: {method} at multiplicity = {} has no third derivative \
                 (implemented by: {method} at multiplicity = 1)",
                config.molecule.at, config.molecule.multiplicity
            )));
        }
        if config
            .options::<DfHessian<Scf>>()
            .cross_pair_threshold
            .is_some()
        {
            let at = config
                .tables
                .at(DfHessian::<Scf>::TABLE)
                .unwrap_or_default();
            return Err(Error::unsupported(format!(
                "{at}: [df_hessian] cross_pair_threshold beside [cubic], whose first-order \
                 stores take every occupied pair"
            )));
        }
        let at = config.tables.at(Cubic::<Scf>::TABLE).unwrap_or_default();
        if config.written::<CasscfStep>() {
            refused(self, config, at)?;
        } else if let Some(root) = self.root {
            return Err(Error::config(format!(
                "{at}: [cubic] root = {root}: a root is the CASSCF's, and the run's method is \
                 not [casscf]; remove the key"
            )));
        }
        if config.written::<EriStep>() && config.options::<EriStep>().mode == EriMode::Df {
            EriManager::cubic_reach(&dims.eri)
                .map_err(|e| e.with_context(format!("{at}: [cubic]")))?;
        }
        Ok(())
    }
}
