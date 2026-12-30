//! `[hessian_shell]`, the `hessian_shell` step's options
//! ([`HessianShellTable`]), beside the step, in a module of its own since
//! `hessian_shell.rs` would pass the step files' length cap with it.

use serde::Deserialize;

use crate::registry::Table;

/// The `[hessian_shell]` table sets the one-electron store's bytes
/// ([`HessianShellStep`](crate::HessianShellStep)).
///
/// The bytes are what `one_electron_hessian`, `hessian_response` and
/// `one_electron_cubic` size their runs by too, and every key is at its
/// default when absent (`docs/hessian.md`, "Config"). It tunes and plans
/// nothing: it is read where the Hessian is planned and refused where it is
/// not.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Config, HessianShellStep};
///
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(base, Path::new(".")).unwrap();
/// assert_eq!(config.options::<HessianShellStep>().one_electron_bytes, None);
/// let text = format!("{base}[hessian_shell]\none_electron_bytes = 0\n");
/// let config = Config::parse(&text, Path::new(".")).unwrap();
/// assert_eq!(config.options::<HessianShellStep>().one_electron_bytes, Some(0));
/// ```
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct HessianShellTable {
    /// The most bytes of the one-electron second derivatives held at once
    /// (`docs/hessian.md`, "The one-electron store"). Past it,
    /// `hessian_shell` holds their first derivatives alone and
    /// `one_electron_hessian` builds and contracts the second a run of
    /// atoms at a time, each run's S, T and V within it (an atom past it a
    /// run alone), in its pinned scratch, to the same Hessian; and the most
    /// bytes of S's, T's and V's first derivatives held: past it
    /// `hessian_shell` holds `M¹` alone of them and `hessian_response`
    /// builds each batch's S^x, T^x and V^x. Absent, the whole store is
    /// held when it fits the host cap, and otherwise the runs are of
    /// 256 MiB. `one_electron_cubic` holds the first-order weights D^z
    /// and W^z of as many coordinates at a time as fit the same bytes,
    /// 256 MiB absent, one coordinate at the least.
    pub one_electron_bytes: Option<u64>,
    /// Whether the `hessian_shell` step reads its files from the run's
    /// input instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `hessian_shell` step writes its files at its end;
    /// absent, the step's default, false ([`Config::writes`]).
    ///
    /// [`Config::writes`]: crate::Config::writes
    pub write: Option<bool>,
}

impl Table for HessianShellTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }
}
