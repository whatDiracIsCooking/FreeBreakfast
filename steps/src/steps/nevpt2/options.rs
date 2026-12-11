//! `[nevpt2]`, the `nevpt2` step's options ([`Nevpt2Table`]), and its
//! record, `nevpt2.json`, in a module of their own beside the step.

use fb_core::error_handling::{Error, Result, Status};
use fb_mcscf::nevpt2::sc::Class;
use serde::{Deserialize, Serialize};

use super::{Nevpt2Output, Nevpt2Step};
use crate::bus::{Config, Dims, Shared};
use crate::registry::{Entry, Table};
use crate::steps::casci::CasciStep;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::nac::CasscfNacStep;
use crate::steps::eri::EriStep;
use crate::steps::gradient::sum::GradientStep;

/// `[nevpt2]`: the state-specific strongly (SC) or partially (PC)
/// contracted NEVPT2 of every root of a `[casscf]` or a `[casci]`, over
/// the SCF's fitted
/// ERI (`docs/nevpt2.md`, "Config"), every key at its default when absent.
/// Setup refuses, each before anything is allocated and before any SCF
/// runs: `[eri] mode = "conventional"`, `Unsupported` naming that key;
/// `[gradient]` or `[nac]` beside it at N_α ≠ N_β, `Unsupported` naming
/// `[molecule]`'s line and #3335, which lifts it (every root has the
/// molecule's spin, so the energy alone takes an open shell); `[nac]`
/// beside it over a `[casci]` or without `quasi_degenerate`, at `[nac]`'s
/// line naming both (the coupling is between QD states of a `[casscf]`);
/// both `[casscf]` and `[casci]`, or neither,
/// naming the two tables; `[casci] load = true`, whose files hold no CI
/// vectors; `quasi_degenerate = true` beside `[casci]`, naming both,
/// or over fewer than two `[casscf]` roots;
/// a `frozen_core` past the reference's core, `true` resolving past it
/// among them (a 1s active), `InvalidConfig` naming `[nevpt2]
/// frozen_core`; and,
/// as parsing refuses them, an unknown `contraction` and an unknown key,
/// each naming it and its line.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Config, Contraction, Nevpt2Step};
///
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
///             [casscf]\nncas = 4\nnelecas = 4\n";
/// let config = Config::parse(&format!("{base}[nevpt2]\n"), Path::new(".")).unwrap();
/// let table = config.options::<Nevpt2Step>();
/// assert_eq!(table.contraction, Contraction::Pc);
/// assert_eq!((table.quasi_degenerate, table.frozen_core), (false, Some(0)));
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
    /// The lowest core orbitals left uncorrelated, spelled as `[mp2]
    /// frozen_core` is: `true` the chemical core, held as `None`; `false`,
    /// the default, none, `Some(0)`; an integer N, the lowest N. Anything
    /// past the reference's core is refused.
    #[serde(deserialize_with = "crate::steps::mp2::options::frozen_core")]
    pub frozen_core: Option<usize>,
    /// Whether the `nevpt2` step reads `nevpt2.json` from the run's input
    /// instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `nevpt2` step writes `nevpt2.json` at its end; absent,
    /// the step's default, true ([`Config::writes`]).
    pub write: Option<bool>,
}

impl Default for Nevpt2Table {
    fn default() -> Self {
        Nevpt2Table {
            contraction: Contraction::Pc,
            quasi_degenerate: false,
            frozen_core: Some(0),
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

impl Nevpt2Table {
    /// The frozen core orbitals at `dims`: `frozen_core`'s count, the
    /// chemical core's ([`Dims::n_core`]) for `true`.
    #[must_use]
    pub fn frozen(&self, dims: &Dims) -> usize {
        self.frozen_core.unwrap_or(dims.n_core)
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
        let derivative = [
            (config.written::<GradientStep>(), GradientStep::TABLE),
            (config.written::<CasscfNacStep>(), CasscfNacStep::TABLE),
        ]
        .into_iter()
        .find_map(|(written, table)| written.then_some(table));
        if let Some(table) = derivative
            && dims.n_alpha != dims.n_beta
        {
            return Err(Error::unsupported(format!(
                "{}: [molecule] multiplicity = {}: [{table}] beside [nevpt2] is closed-shell \
                 until #3335 lifts it",
                config.molecule.at, config.molecule.multiplicity
            )));
        }
        let refused = |why: &str| Err(Error::config(format!("{at}: [nevpt2] {why}")));
        let why = match config.written::<CasciStep>() {
            true => "over a [casci]: its reference is a [casscf] state average",
            false => "without quasi_degenerate: set [nevpt2] quasi_degenerate = true",
        };
        if config.written::<CasscfNacStep>()
            && (config.written::<CasciStep>() || !self.quasi_degenerate)
        {
            let nac = config.tables.at(CasscfNacStep::TABLE).unwrap_or_default();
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
        Ok(())
    }
}

/// `nevpt2.json`'s name.
pub(super) const RECORD: &str = "nevpt2.json";

/// One class of one root in `nevpt2.json`: SC's norm, or PC's dropped
/// count, beside its energy.
#[derive(Serialize, Deserialize)]
struct ClassRecord {
    name: String,
    energy: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    norm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dropped: Option<u64>,
}

/// One root in `nevpt2.json`.
#[derive(Serialize, Deserialize)]
struct RootRecord {
    reference_energy: f64,
    correlation_energy: f64,
    energy: f64,
    classes: Vec<ClassRecord>,
}

/// `nevpt2.json`: the contraction, the frozen core resolved, and each
/// root's reference energy, its classes, their sum and the total; a load
/// reads it all back, refusing a record of another contraction, frozen
/// count or root count.
#[derive(Serialize, Deserialize)]
struct Record {
    contraction: Contraction,
    frozen_core: usize,
    roots: Vec<RootRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    quasi_degenerate: Option<QdRecord>,
}

/// QD's part of `nevpt2.json`: H_eff by rows, its eigenvalues ascending
/// and its eigenvectors, each a list over the roots.
#[derive(Serialize, Deserialize)]
struct QdRecord {
    effective_hamiltonian: Vec<Vec<f64>>,
    energies: Vec<f64>,
    vectors: Vec<Vec<f64>>,
}

/// A class's name, PySCF's.
pub(super) fn name(class: Class) -> String {
    format!("{class:?}")
}

/// `nevpt2.json` built from `out`.
pub(super) fn record(out: &Nevpt2Output, _: &Shared) -> serde_json::Value {
    let sc = out.contraction == Contraction::Sc;
    let roots = (0..out.references.len())
        .map(|r| RootRecord {
            reference_energy: out.references[r],
            correlation_energy: out.correlation[r],
            energy: out.references[r] + out.correlation[r],
            classes: (Class::ALL.iter().enumerate())
                .map(|(k, &class)| ClassRecord {
                    name: name(class),
                    energy: out.classes[r * 8 + k],
                    norm: sc.then(|| out.norms[r * 8 + k]),
                    dropped: (!sc).then(|| out.dropped[r * 8 + k]),
                })
                .collect(),
        })
        .collect();
    let n = out.references.len();
    let rows = |m: &[f64]| m.chunks(n.max(1)).map(<[f64]>::to_vec).collect();
    let record = Record {
        contraction: out.contraction,
        frozen_core: out.frozen,
        roots,
        quasi_degenerate: out.qd.as_ref().map(|q| QdRecord {
            effective_hamiltonian: rows(&q.heff),
            energies: q.eigenvalues.to_vec(),
            vectors: rows(&q.eigenvectors),
        }),
    };
    serde_json::to_value(record).expect("the record is plain numbers")
}

/// `nevpt2.json` read back into `out`: refused, `InvalidConfig` naming
/// `[nevpt2]` and the file, where its contraction or its roots are not
/// the config's.
pub(super) fn set_record(out: &mut Nevpt2Output, _: &Shared, value: serde_json::Value) -> Status {
    let r: Record = crate::files::read_back::<Nevpt2Step, _>(RECORD, value)?;
    let roots = out.references.len();
    let shaped = r.roots.iter().all(|root| root.classes.len() == 8);
    let same = (r.contraction, r.frozen_core) == (out.contraction, out.frozen);
    let qd_shaped = match (&r.quasi_degenerate, &out.qd) {
        (None, None) => true,
        (Some(q), Some(_)) => {
            q.energies.len() == roots
                && (q.effective_hamiltonian.iter().chain(&q.vectors)).all(|row| row.len() == roots)
                && q.effective_hamiltonian.len() == roots
                && q.vectors.len() == roots
        }
        _ => false,
    };
    if !same || r.roots.len() != roots || !shaped || !qd_shaped {
        return Err(Error::config(format!(
            "[nevpt2] load = true: '{RECORD}' is the {:?} record of {} roots at {} frozen, not \
             the config's {:?} of {roots} at {}",
            r.contraction,
            r.roots.len(),
            r.frozen_core,
            out.contraction,
            out.frozen
        )));
    }
    if let (Some(q), Some(into)) = (&r.quasi_degenerate, out.qd.as_mut()) {
        let flat = |m: &[Vec<f64>]| m.iter().flatten().copied().collect::<Vec<f64>>();
        into.heff.copy_from_slice(&flat(&q.effective_hamiltonian));
        into.eigenvectors.copy_from_slice(&flat(&q.vectors));
        into.eigenvalues.copy_from_slice(&q.energies);
    }
    for (k, root) in r.roots.iter().enumerate() {
        out.references[k] = root.reference_energy;
        out.correlation[k] = root.correlation_energy;
        for (j, class) in root.classes.iter().enumerate() {
            out.classes[k * 8 + j] = class.energy;
            out.norms[k * 8 + j] = class.norm.unwrap_or(0.0);
            out.dropped[k * 8 + j] = class.dropped.unwrap_or(0);
        }
    }
    Ok(())
}

/// The step's lines: per root its total and correlation energy, then its
/// classes.
pub(super) fn report(out: &Nevpt2Output) -> Vec<String> {
    let sc = out.contraction == Contraction::Sc;
    let what = if sc { "SC" } else { "PC" };
    let mut lines = Vec::new();
    for r in 0..out.references.len() {
        lines.push(format!(
            "nevpt2: {what} root {r}{}: E = {:.10} Eh, E_corr = {:.10} Eh over the reference's \
             {:.10}, {} core orbitals frozen",
            if out.qd.is_some() {
                " (the QD diagonal)"
            } else {
                ""
            },
            out.references[r] + out.correlation[r],
            out.correlation[r],
            out.references[r],
            out.frozen
        ));
        let classes: Vec<String> = (Class::ALL.iter().enumerate())
            .map(|(k, &class)| {
                let at = r * 8 + k;
                match sc {
                    true => format!(
                        "{} {:.10} (norm {:.6})",
                        name(class),
                        out.classes[at],
                        out.norms[at]
                    ),
                    false => format!(
                        "{} {:.10} ({} dropped)",
                        name(class),
                        out.classes[at],
                        out.dropped[at]
                    ),
                }
            })
            .collect();
        lines.push(format!(
            "nevpt2: root {r}'s classes: {}",
            classes.join(", ")
        ));
    }
    if let Some(q) = &out.qd {
        let n = out.references.len();
        for k in 0..n {
            let v: Vec<String> = (q.eigenvectors[k * n..(k + 1) * n].iter())
                .map(|x| format!("{x:.6}"))
                .collect();
            lines.push(format!(
                "nevpt2: {what}-QD state {k}: E = {:.10} Eh, over the roots [{}]",
                q.eigenvalues[k],
                v.join(", ")
            ));
        }
    }
    lines
}
