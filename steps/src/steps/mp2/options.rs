//! `[mp2]`, the `mp2` step's options ([`Mp2Table`]), beside the step, in a
//! module of its own since `energy.rs` and the family's `mod.rs` would pass
//! the step files' length cap with it. It is the method's table: MP2's
//! other steps read `frozen_core` and `mem_per_gpu` through
//! `shared.options::<Mp2Step>()`. `[mp2_response]`, the Z-vector's
//! ([`Mp2ResponseTable`]), is here too, `gradient/response.rs` being at its
//! length's ceiling.

use fb_core::error_handling::{Error, Result};
use serde::Deserialize;

use crate::bus::{Config, Dims};
use crate::registry::{Entry, Table};
use crate::steps::eri::EriStep;
use crate::steps::mp2::Mp2Step;
use crate::steps::mp2::gradient::Mp2ResponseStep;

/// `[mp2]`: the closed-shell DF-MP2 correlation energy at the converged
/// DF-RHF, over the SCF's own fitted ERI, every key at its default when
/// absent (`docs/mp2.md`, "Config"). There is no aux basis of its own: the
/// steps read the `eri` step's manager. Setup refuses, each at its line: an
/// open shell, `Unsupported` at `[molecule]`'s spin; `[eri] mode =
/// "conventional"`, `Unsupported` naming that key; a frozen count at or
/// past the occupied orbitals, a basis with no virtual orbital and a
/// `mem_per_gpu` under the pair phase's least, `InvalidConfig` naming the
/// key. An unknown key is refused as parsing refuses one, naming it and
/// its line; `response_tolerance` by name, the message saying it is
/// `[mp2_response] tolerance` now. `[scf]` keeps its defaults: the MP2 energy is first order in
/// the orbitals' error, so a run that wants it tight sets the SCF's
/// tolerances.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Config, Mp2Step};
///
/// let base = "calculation = \"mp2\"\n[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(base, Path::new(".")).unwrap();
/// let mp2 = config.options::<Mp2Step>();
/// assert_eq!((mp2.frozen_core, mp2.mem_per_gpu), (None, None));
/// let frozen = |value: &str| {
///     let text = format!("{base}[mp2]\nfrozen_core = {value}\n");
///     Config::parse(&text, Path::new(".")).map(|c| c.options::<Mp2Step>().frozen_core)
/// };
/// assert_eq!(frozen("true").unwrap(), None);
/// assert_eq!(frozen("false").unwrap(), Some(0));
/// assert_eq!(frozen("2").unwrap(), Some(2));
/// let error = frozen("-1").unwrap_err();
/// assert!(error.message.starts_with("config:9: invalid value: integer `-1`"), "{}", error.message);
/// let error = Config::parse(&format!("{base}[mp2]\naux_basis = \"x\"\n"), Path::new("."))
///     .unwrap_err();
/// assert!(error.message.starts_with("config:9: unknown field `aux_basis`"), "{}", error.message);
/// let error = Config::parse(&format!("{base}[mp2]\nresponse_tolerance = 1e-8\n"), Path::new("."))
///     .unwrap_err();
/// assert_eq!(error.message, "config:9: [mp2] response_tolerance is now [mp2_response] tolerance");
/// ```
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Mp2Table {
    /// The occupied orbitals left out of the correlation, the lowest in
    /// energy: `true`, the default, the chemical core counted from the
    /// elements ([`Dims::n_core`]), held as `None`; `false`, none, the
    /// all-electron calculation, held as `Some(0)`; an integer N, the
    /// lowest N, `Some(N)`. A count at or past the occupied orbitals is
    /// refused.
    #[serde(deserialize_with = "frozen_core")]
    pub frozen_core: Option<usize>,
    /// The pair phase's device scratch on a GPU, bytes: the step limit the
    /// occupied block's width and the regime are chosen within
    /// ([`fb_mp2::PairPhase::new`]): B_ia resident when it fits beside one
    /// orbital's V, streamed two blocks at a time otherwise. The step
    /// declares what the phase takes of it, and the `eri` step's resident
    /// rows of B take what the device cap then leaves. Under the phase's
    /// least ([`fb_mp2::PairPhase::least_bytes`]) the plan is refused.
    /// Absent, the larger of [`DEFAULT_MEM_PER_GPU`] and that least, which
    /// refuses no plan for its own sake; under `calculation =
    /// "mp2_hessian"`, a plan a device cap refuses is refused, never
    /// planned again, its message naming this key and the most to set it
    /// to, the MP2 phases' grant lowered by the bytes the plan is over
    /// ([`run`], `docs/mp2_hessian.md`, "Config"). Set, it is kept as
    /// given.
    ///
    /// [`DEFAULT_MEM_PER_GPU`]: crate::DEFAULT_MEM_PER_GPU
    /// [`run`]: crate::run
    pub mem_per_gpu: Option<u64>,
    /// Whether the `mp2` step reads its files from the run's input
    /// instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `mp2` step writes its files at its end, `mp2.json` and
    /// `pair_energies.npy`; absent, the step's default, true
    /// ([`Config::writes`]).
    pub write: Option<bool>,
}

/// `[mp2] frozen_core`'s value: `true` is `None`, the chemical core;
/// `false` is `Some(0)`; a count N is `Some(N)`. Anything else is refused
/// naming what the key takes.
fn frozen_core<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Option<usize>, D::Error> {
    struct Visitor;
    impl serde::de::Visitor<'_> for Visitor {
        type Value = Option<usize>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("true, false or a count of frozen orbitals")
        }

        fn visit_bool<E: serde::de::Error>(
            self,
            core: bool,
        ) -> std::result::Result<Self::Value, E> {
            Ok(if core { None } else { Some(0) })
        }

        fn visit_i64<E: serde::de::Error>(self, n: i64) -> std::result::Result<Self::Value, E> {
            usize::try_from(n)
                .map(Some)
                .map_err(|_| E::invalid_value(serde::de::Unexpected::Signed(n), &self))
        }

        fn visit_u64<E: serde::de::Error>(self, n: u64) -> std::result::Result<Self::Value, E> {
            usize::try_from(n)
                .map(Some)
                .map_err(|_| E::invalid_value(serde::de::Unexpected::Unsigned(n), &self))
        }
    }
    d.deserialize_any(Visitor)
}

impl Mp2Table {
    /// The occupied orbitals left out of the correlation at `dims`:
    /// `frozen_core`'s count, the chemical core's for `true`.
    #[must_use]
    pub fn frozen(&self, dims: &Dims) -> usize {
        self.frozen_core.unwrap_or(dims.n_core)
    }

    /// The pair phase's limit at `dims`, bytes ([`Mp2Table::grant`] at its
    /// least).
    pub(crate) fn limit(&self, dims: &Dims) -> u64 {
        let (o, v) = (
            dims.n_beta.saturating_sub(self.frozen(dims)),
            dims.n_ao.saturating_sub(dims.n_beta),
        );
        self.grant(fb_mp2::PairPhase::least_bytes(dims.eri.n_aux, o, v))
    }

    /// The limit of an MP2 phase whose least is `least` bytes:
    /// `mem_per_gpu`, or unset the larger of the default and `least`.
    pub(crate) fn grant(&self, least: usize) -> u64 {
        self.mem_per_gpu
            .unwrap_or(crate::DEFAULT_MEM_PER_GPU.max(least as u64))
    }
}

impl Table for Mp2Table {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Where the config asks for `[mp2]` ([`Config::requests`]): refuse an
    /// open shell, `Unsupported` at `[molecule]`'s spin line; the
    /// conventional ERI, `Unsupported` naming `[eri] mode`; a frozen count
    /// at or past the occupied orbitals, a basis with no virtual orbital, a
    /// `mem_per_gpu` under the pair phase's least, `InvalidConfig` naming
    /// the key; dimensions past the 32-bit extents
    /// the phase's products take, `Unsupported`.
    fn check(&self, config: &Config, dims: &Dims) -> Result<()> {
        if !config.requests::<Mp2Step>() {
            return Ok(());
        }
        if dims.n_alpha != dims.n_beta {
            return Err(Error::unsupported(format!(
                "{}: [molecule] multiplicity = {}: [mp2] is the closed-shell DF-MP2",
                config.molecule.at, config.molecule.multiplicity
            )));
        }
        let at = config.tables.at(Mp2Step::TABLE).unwrap_or_default();
        if config.conventional() {
            return Err(Error::unsupported(format!(
                "{}: [eri] mode = \"conventional\": [mp2] reads the fitted ERI of the \
                 preceding SCF, which the mode has not",
                config.tables.at(EriStep::TABLE).unwrap_or_default()
            )));
        }
        let (frozen, n_occ) = (self.frozen(dims), dims.n_beta);
        if frozen >= n_occ {
            let spelled = match self.frozen_core {
                None => "true".to_owned(),
                Some(n) => n.to_string(),
            };
            return Err(Error::config(format!(
                "{at}: [mp2] frozen_core = {spelled} freezes {frozen} of the {n_occ} occupied \
                 orbitals, which leaves none to correlate"
            )));
        }
        let (q, o, v) = (dims.eri.n_aux, n_occ - frozen, dims.n_ao - n_occ);
        if v == 0 {
            return Err(Error::config(format!(
                "{at}: [mp2]: the basis has no virtual orbital to correlate into"
            )));
        }
        if [q, o, v, dims.n_ao]
            .iter()
            .any(|&e| i32::try_from(e).is_err())
        {
            return Err(Error::unsupported(format!(
                "{at}: [mp2]: {q} aux functions, {o} occupied and {v} virtual orbitals are past \
                 the 32-bit extents the pair phase's products take"
            )));
        }
        let least = fb_mp2::PairPhase::least_bytes(q, o, v) as u64;
        if let Some(limit) = self.mem_per_gpu.filter(|&limit| limit < least) {
            return Err(Error::config(format!(
                "{at}: [mp2] mem_per_gpu = {limit} holds no pair block: two orbitals' blocks of \
                 B_ia and one pair's integrals need {least} bytes"
            )));
        }
        Ok(())
    }
}

/// `[mp2_response]`: the DF-MP2 gradient's Z-vector, the `mp2_response`
/// step's options ([`Mp2ResponseStep`](crate::Mp2ResponseStep)), every key
/// at its default when absent (`docs/mp2_gradient.md`, "Config"). A
/// tolerance that is not a positive finite number is refused by setup,
/// `InvalidConfig` naming the key.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Config, Mp2ResponseStep};
///
/// let base = "calculation = \"mp2_gradient\"\n[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(base, Path::new(".")).unwrap();
/// assert_eq!(config.options::<Mp2ResponseStep>().tolerance, 1e-10);
/// let text = format!("{base}[mp2_response]\ntolerance = 1e-8\n");
/// let config = Config::parse(&text, Path::new(".")).unwrap();
/// assert_eq!(config.options::<Mp2ResponseStep>().tolerance, 1e-8);
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Mp2ResponseTable {
    /// The Z-vector's stopping rule: an absolute bound on the
    /// recurrence's residual norm, as `[scf.response] tolerance` is the
    /// CPHF's. Positive and finite. Default 1e-10.
    pub tolerance: f64,
    /// Whether the `mp2_response` step reads its files from the run's
    /// input instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `mp2_response` step writes its files at its end;
    /// absent, the step's default, false ([`Config::writes`]).
    pub write: Option<bool>,
}

impl Default for Mp2ResponseTable {
    fn default() -> Self {
        Mp2ResponseTable {
            tolerance: 1e-10,
            load: false,
            write: None,
        }
    }
}

impl Table for Mp2ResponseTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Refuse a tolerance that is not a positive finite number,
    /// `InvalidConfig` naming the key at the table's line.
    fn check(&self, config: &Config, _: &Dims) -> Result<()> {
        if !(self.tolerance > 0.0 && self.tolerance.is_finite()) {
            let at = config.tables.at(Mp2ResponseStep::TABLE).unwrap_or_default();
            return Err(Error::config(format!(
                "{at}: [mp2_response] tolerance = {}, which is not a positive finite number",
                self.tolerance
            )));
        }
        Ok(())
    }
}
