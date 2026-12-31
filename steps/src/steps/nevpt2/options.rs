//! `[nevpt2]`, the `nevpt2` step's options ([`Nevpt2Table`]), in a
//! module of their own beside the step; its record is `record`'s.

use std::num::NonZeroUsize;

use fb_core::error_handling::{Error, Result};
use fb_mrpt::class::Class;
use fb_mrpt::nevpt2::adjoint::TILE_BYTES;
use serde::{Deserialize, Serialize};

use super::Nevpt2Step;
use crate::bus::{Config, Dims, Shared};
use crate::registry::{Entry, Table};
use crate::steps::casci::CasciStep;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::cubic::sum::refused;
use crate::steps::cubic::Cubic;
use crate::steps::densities::{Nevpt2, Scf};
use crate::steps::eri::EriStep;
use crate::steps::gradient::sum::Gradient;
use crate::steps::hessian::sum::Hessian;
use crate::steps::nac::Nac;

/// The `[nevpt2]` table configures the state-specific strongly (SC) or
/// partially (PC) contracted NEVPT2 of every root of a `[casscf]` or a
/// `[casci]`, over the SCF's fitted ERI.
///
/// Every key is at its default when absent (`docs/nevpt2.md`, "Config");
/// every root has the molecule's spin, so the energy, `[gradient]` and
/// `[nac]` beside it take an open shell. Setup refuses, each before anything
/// is allocated and before any SCF runs: `[eri] mode = "conventional"`,
/// `Unsupported` naming that key; `[nac]` beside it over a `[casci]` or
/// without `quasi_degenerate`, at `[nac]`'s line naming both (the coupling is
/// between QD states of a `[casscf]`); both `[casscf]` and `[casci]`, or
/// neither, naming the two tables; `[casci] load = true`, whose files hold no
/// CI vectors; `quasi_degenerate = true` beside `[casci]`, naming both, or
/// over fewer than two `[casscf]` roots; `perturbers = "uniform"` with
/// `contraction = "sc"` or without `quasi_degenerate`, `InvalidConfig` naming
/// both keys; a `frozen_core` past the reference's core, `true` resolving
/// past it among them (a 1s active), `InvalidConfig` naming `[nevpt2]
/// frozen_core`; and, `[cubic]` beside it, the cubic's refusals as the config
/// is read (`docs/nevpt2_cubic.md`, "Config"), and past them `Unsupported`;
/// a `naf_threshold` that is negative or no finite number, or beside
/// `[gradient]`, `[hessian]`, `[cubic]`, `[nac]` or `load = true`,
/// `InvalidConfig` naming both;
/// and, as parsing refuses them, an unknown `contraction`, an unknown
/// `perturbers`, a `tile_mib` of zero and an unknown key, each naming it and
/// its line. `[hessian]` beside it is [`HessianTable`](crate::HessianTable)'s
/// to refuse.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Config, Contraction, Nevpt2Step, Perturbers};
///
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
///             [casscf]\nncas = 4\nnelecas = 4\n";
/// let config = Config::parse(&format!("{base}[nevpt2]\n"), Path::new(".")).unwrap();
/// let table = config.options::<Nevpt2Step>();
/// assert_eq!(table.contraction, Contraction::Pc);
/// assert_eq!((table.quasi_degenerate, table.frozen_core), (false, Some(0)));
/// assert_eq!(table.perturbers, Perturbers::StateSpecific);
/// assert_eq!(table.tile_bytes(), 256 << 20);
/// let text = format!("{base}[nevpt2]\ntile_mib = 512\n");
/// let config = Config::parse(&text, Path::new(".")).unwrap();
/// assert_eq!(config.options::<Nevpt2Step>().tile_bytes(), 512 << 20);
/// let text = format!("{base}[nevpt2]\ntile_mib = 0\n");
/// let error = Config::parse(&text, Path::new(".")).unwrap_err();
/// assert!(error.message.contains("tile_mib = 0"), "{}", error.message);
/// let text = format!("{base}[nevpt2]\ncontraction = \"sc\"\n");
/// let config = Config::parse(&text, Path::new(".")).unwrap();
/// assert_eq!(config.options::<Nevpt2Step>().contraction, Contraction::Sc);
/// let text = format!("{base}[nevpt2]\ncontraction = \"both\"\n");
/// let error = Config::parse(&text, Path::new(".")).unwrap_err();
/// assert!(error.message.contains("unknown variant `both`"), "{}", error.message);
/// ```
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Nevpt2Table {
    /// The one contraction a run computes ([`Contraction`]). Default
    /// `"pc"`.
    pub contraction: Contraction,
    /// The QD-NEVPT2 effective Hamiltonian of the reference's roots
    /// together, over a `[casscf]` of two roots or more, in place of the
    /// state-specific result (`docs/nevpt2.md`, "QD-NEVPT2"). Default
    /// false.
    pub quasi_degenerate: bool,
    /// QD's perturber space ([`Perturbers`]). Default
    /// `"state_specific"`.
    pub perturbers: Perturbers,
    /// The lowest core orbitals left uncorrelated, spelled as `[mp2]
    /// frozen_core` is: `true` the chemical core, held as `None`; `false`,
    /// the default, none, `Some(0)`; an integer N, the lowest N. Anything
    /// past the reference's core is refused.
    #[serde(deserialize_with = "crate::steps::mp2::options::frozen_core")]
    pub frozen_core: Option<usize>,
    /// The least eigenvalue, in hartree, of the natural auxiliary functions
    /// the perturbers' integrals keep (`docs/nevpt2.md`, "Natural auxiliary
    /// functions"), for an energy alone. Absent, the default, the whole
    /// fitting set; 0 keeps every function and only rotates them. 1e-3 is
    /// the threshold measured, about half of a JKFIT set at under 0.1
    /// mhartree a state; 1e-4 is the cautious one. The error grows with the
    /// molecule.
    pub naf_threshold: Option<f64>,
    /// The tile cap in MiB: every NEVPT2 step's RDM tiles of determinants,
    /// its `n_aux n_mo²` batches and its streamed blocks' slots are each
    /// declared and built under it, the energy's, the response's and the
    /// Hessian's alike, never under one determinant's, row's or column's
    /// (`docs/nevpt2_gradient.md`, "What it holds"). Unset, 256 MiB
    /// (`fb_mrpt::nevpt2::adjoint::TILE_BYTES`), a bound that suits many
    /// cards; a card's measured value is set here. Zero is refused as the
    /// config is parsed, naming the key.
    #[serde(deserialize_with = "tile_mib")]
    pub tile_mib: Option<NonZeroUsize>,
    /// Whether the `nevpt2` step reads `nevpt2.json` from the run's input
    /// instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `nevpt2` step writes `nevpt2.json` at its end; absent,
    /// the step's default, true ([`Config::writes`]).
    pub write: Option<bool>,
}

impl Default for Nevpt2Table {
    fn default() -> Self {
        Self {
            contraction: Contraction::Pc,
            quasi_degenerate: false,
            perturbers: Perturbers::StateSpecific,
            frozen_core: Some(0),
            naf_threshold: None,
            tile_mib: None,
            load: false,
            write: None,
        }
    }
}

/// `[nevpt2] contraction`: which NEVPT2 a run computes
/// (`docs/nevpt2.md`, "SC and PC").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Contraction {
    /// Partially contracted: each class's span kept, its metric solved
    /// once; a class it refuses is the step's error.
    #[default]
    Pc,
    /// Strongly contracted: one perturber an external tuple.
    Sc,
}

/// `[nevpt2] perturbers`: QD-NEVPT2's perturber space
/// (`docs/nevpt2.md`, "The uniform perturber space").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Perturbers {
    /// Each root's own functions, a ket's solve over its own span: Park's
    /// QD-NEVPT2.
    #[default]
    StateSpecific,
    /// One space for every root, the union of their functions, one solve
    /// a class: H_eff's eigenvalues do not move under a rotation of the
    /// roots. PC-QD's energy, its states' `[gradient]`, `[nac]` and `[hessian]`.
    Uniform,
}

impl Perturbers {
    /// Whether it is the default, which a record leaves out.
    pub(crate) fn is_state_specific(&self) -> bool {
        *self == Self::StateSpecific
    }
}

impl Nevpt2Table {
    /// The frozen core orbitals at `dims`: `frozen_core`'s count, the
    /// chemical core's ([`Dims::n_core`]) for `true`.
    #[must_use]
    pub fn frozen(&self, dims: &Dims) -> usize {
        self.frozen_core.unwrap_or(dims.n_core)
    }

    /// The tile cap in bytes: `tile_mib`'s, else [`TILE_BYTES`].
    #[must_use]
    pub fn tile_bytes(&self) -> usize {
        self.tile_mib
            .map_or(TILE_BYTES, |mib| mib.get().saturating_mul(1 << 20))
    }
}

impl Table for Nevpt2Table {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Where the config writes `[nevpt2]`, the refusals of the table's
    /// doc, in its order.
    fn check(&self, config: &Config, dims: &Dims) -> Result<()> {
        if !config.written::<Nevpt2Step>() {
            return Ok(());
        }
        let at = config.tables.at(Nevpt2Step::TABLE).unwrap_or_default();
        if config.conventional() {
            return Err(Error::unsupported(format!(
                "{}: [eri] mode = \"conventional\": [nevpt2] reads the fitted ERI of the \
                 preceding SCF, which the mode has not",
                config.tables.at(EriStep::TABLE).unwrap_or_default()
            )));
        }
        let refused = |why: &str| Err(Error::config(format!("{at}: [nevpt2] {why}")));
        let why = match config.written::<CasciStep>() {
            true => "over a [casci]: its reference is a [casscf] state average",
            false => "without quasi_degenerate: set [nevpt2] quasi_degenerate = true",
        };
        if config.written::<Nac<Nevpt2>>()
            && (config.written::<CasciStep>() || !self.quasi_degenerate)
        {
            let nac = config.tables.at(Nac::<Nevpt2>::TABLE).unwrap_or_default();
            return Err(Error::config(format!("{nac}: [nac] beside [nevpt2] {why}")));
        }
        if self.quasi_degenerate && config.written::<CasciStep>() {
            return refused(
                "quasi_degenerate = true beside [casci]: QD needs a [casscf], whose \
                 state-averaged Fock its shared orbitals are canonical over",
            );
        }
        match (
            config.written::<CasscfStep>(),
            config.written::<CasciStep>(),
        ) {
            (true, true) => {
                return refused("beside both [casscf] and [casci]: it reads one reference");
            }
            (false, false) => {
                return refused(
                    "needs a reference, [casscf] or [casci], and the config has neither",
                );
            }
            _ => (),
        }
        if config.written::<CasciStep>() && config.options::<CasciStep>().load {
            return refused(
                "over [casci] load = true: casci's files hold no C or CI vectors, which it reads",
            );
        }
        let (space, roots) = super::tenants::reference(config, dims)?;
        if self.quasi_degenerate && roots < 2 {
            return refused(&format!(
                "quasi_degenerate = true over [casscf] nroots = {roots}: QD couples two roots or \
                 more"
            ));
        }
        if self.perturbers == Perturbers::Uniform
            && (self.contraction != Contraction::Pc || !self.quasi_degenerate)
        {
            return refused(
                "perturbers = \"uniform\" needs contraction = \"pc\" and quasi_degenerate = \
                 true: one perturber space for every root is PC-QD-NEVPT2's",
            );
        }
        let frozen = self.frozen(dims);
        if frozen > space.n_core {
            let spelled = self
                .frozen_core
                .map_or_else(|| "true".to_owned(), |n| n.to_string());
            return refused(&format!(
                "frozen_core = {spelled} freezes {frozen} orbitals, past the reference's core of {}",
                space.n_core
            ));
        }
        if let Some(why) = self.naf_threshold.and_then(|t| self.unprojected(t, config)) {
            return refused(&why);
        }
        self.cubic(config)
    }
}

impl Nevpt2Table {
    /// Why `naf_threshold = t` is refused, `None` where it is taken: the
    /// projection has no response, and a load does no work.
    fn unprojected(&self, t: f64, config: &Config) -> Option<String> {
        if !(t.is_finite() && t >= 0.0) {
            return Some(format!(
                "naf_threshold = {t}: a finite number of hartree, 0 or more"
            ));
        }
        let beside = [
            (config.written::<Gradient<Scf>>(), "[gradient]"),
            (config.written::<Hessian<Scf>>(), "[hessian]"),
            (config.written::<Cubic<Scf>>(), "[cubic]"),
            (config.written::<Nac<Nevpt2>>(), "[nac]"),
            (self.load, "load = true"),
        ];
        let (_, what) = beside.into_iter().find(|(written, _)| *written)?;
        Some(format!(
            "naf_threshold = {t} beside {what}: natural auxiliary functions are the computed \
             energy's alone; remove the key"
        ))
    }

    /// `[cubic]` beside it (`docs/nevpt2_cubic.md`, "Config"), at
    /// `[cubic]`'s line, `InvalidConfig` naming the keys: a `[casci]`
    /// reference; `frozen_core` other than `false` or 0; a state average
    /// without `quasi_degenerate`; a `root` other than 0 without it; the
    /// uniform perturbers; then the CASSCF cubic's refusals of `root`
    /// (`casscf::cubic::sum`'s `refused`). Past them one root's SC or PC
    /// cubic passes, an open shell's too (`docs/casscf_cubic.md`, "Closed
    /// and open shells"), and so does a QD state's at any weights, fixed
    /// or dynamic.
    /// Without `[cubic]`, nothing.
    fn cubic(&self, config: &Config) -> Result<()> {
        if !config.written::<Cubic<Scf>>() {
            return Ok(());
        }
        let at = config.tables.at(Cubic::<Scf>::TABLE).unwrap_or_default();
        let no = |why: &str| {
            Err(Error::config(format!(
                "{at}: [cubic] beside [nevpt2] {why}"
            )))
        };
        let (table, roots) = (
            config.options::<Cubic<Scf>>(),
            config.options::<CasscfStep>().nroots,
        );
        if config.written::<CasciStep>() {
            return no("over a [casci]: its reference is a [casscf]");
        }
        if self.frozen_core != Some(0) {
            let spelled = self
                .frozen_core
                .map_or_else(|| "true".to_owned(), |n| n.to_string());
            return no(&format!(
                "with [nevpt2] frozen_core = {spelled}: the cubic is all-electron; set \
                 frozen_core = false"
            ));
        }
        if !self.quasi_degenerate && roots > 1 {
            return no(&format!(
                "over [casscf] nroots = {roots} without quasi_degenerate: a state average's \
                 root's NEVPT2 cubic is a QD state's"
            ));
        }
        if let Some(root) = table.root.filter(|&r| r != 0 && !self.quasi_degenerate) {
            return no(&format!(
                "with [cubic] root = {root} without [nevpt2] quasi_degenerate: one root's \
                 cubic is root 0's"
            ));
        }
        if self.perturbers == Perturbers::Uniform {
            return no(
                "with [nevpt2] perturbers = \"uniform\": the uniform perturber space has no \
                 cubic; set perturbers = \"state_specific\"",
            );
        }
        refused(table, config, at)
    }
}

/// The context [`crate::run`] puts on a device cap's refusal of a plan
/// under `[nevpt2]`: `[nevpt2] tile_mib` and its value, which every NEVPT2
/// step's tiles and batches are declared under; a narrower value lowers
/// them, with no promise that it fits. `None` with no `[nevpt2]`.
pub(crate) fn tile_beside_the_cap(shared: &Shared) -> Option<String> {
    if !shared.config.written::<Nevpt2Step>() {
        return None;
    }
    let value = match shared.options::<Nevpt2Step>().tile_mib {
        Some(mib) => format!("{mib}"),
        None => format!("{} (unset, the default)", TILE_BYTES >> 20),
    };
    Some(format!(
        "[nevpt2] tile_mib = {value}: the NEVPT2 steps declare their RDM tiles, aux batches \
         and streamed slots under it; a smaller tile_mib lowers them"
    ))
}

/// `[nevpt2] tile_mib`'s value, a positive count of MiB; zero is refused
/// naming the key.
fn tile_mib<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Option<NonZeroUsize>, D::Error> {
    let mib = usize::deserialize(d)?;
    NonZeroUsize::new(mib).map(Some).ok_or_else(|| {
        serde::de::Error::custom("[nevpt2] tile_mib = 0: the tile cap is a positive count of MiB")
    })
}

/// A class's name, PySCF's.
pub(super) fn name(class: Class) -> String {
    format!("{class:?}")
}
