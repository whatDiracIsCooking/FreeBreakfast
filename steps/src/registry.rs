//! The registry of steps (`docs/step.md`, "The registry"): one step
//! list, the [`steps!`] invocation below naming every step type once, and
//! from it one row a step, [`STEPS`], holding what the layer knows of each
//! type by name: its `NAME`, its [`Entry::TABLE`], its [`Entry::KIND`], the
//! names it reads and its report. [`Entry`] is the `fb-steps` trait every
//! step implements beside `fb_core_gpu::flow::Step`, the items that name
//! the config, so `core/` stays self-contained (`docs/step.md`, "The
//! trait, item by item").
//!
//! A step in the list cannot be without its files or its report, both
//! items of [`Entry`], which the list requires; a step type that is not in
//! the list reaches no plan, since [`plan`](crate::plan) adds only a row's
//! step, the closure of the requests over the rows' reads ([`closure`]),
//! in the list's order, which is so the DAG's, the budget table's and the
//! report's, and the tests below hold every step type of the sources to
//! its row. The run's report walks the plan's steps in the DAG's order and
//! reads each one's row ([`reporters`]), so a step with nothing to say says
//! nothing by its default.
//!
//! **The tables** (`docs/step.md`, "Options"). Each step's table is
//! its [`Entry::Options`], a [`Table`]; the config parses a document's
//! top-level table through the row whose `TABLE` names it, into
//! [`Tables`], and a table no row and no field of [`Config`] names is
//! refused at its line. A dotted `TABLE` (`scf.stability`) is a key of
//! its head's table, lifted out of it before it is parsed
//! ([`Tables::parse`]).

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

use fb_core::error_handling::Result;
use fb_core_gpu::flow::{Bus, Dag, Plan, ReadSet, ScopeTime, Step, StepTime};
use serde::Deserialize;
use serde::de::DeserializeOwned;

use crate::bus::{Config, Dims, MainBus, Shared, StepTable};
use crate::files::File;
use crate::steps::densities::{Caspt2, Casscf, Ccsd, Method, Mp2, Nevpt2, Scf};
use crate::steps::{
    casci, caspt2, casscf, ccsd, core_hamiltonian, cubic, cubic_response, densities, df_cubic, eom,
    eri, gradient, guess, hessian, hessian_response, hessian_shell, metric, mo_store, mp2,
    multipoles, nac, nevpt2, one_electron_cubic, one_electron_gradient, one_electron_hessian,
    orthogonalizer, overlap, scf,
};

/// What a step is to a run (`docs/step.md`, "Targets and
/// intermediates"): the constant closure planning and the write default
/// will read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepKind {
    /// A method's energy: `scf`, `mp2`, `casci`, `casscf`, `ccsd`, `nevpt2`,
    /// `eom`, `rasci`, `rasscf`.
    Energy,
    /// A property's target: `gradient`, `hessian`, `cubic`, `multipoles`
    /// and `nac`.
    Property,
    /// A step bound to one method's solution: `stability`, `localization`,
    /// `population`.
    Bound,
    /// Every other step: planned because a planned step reads it.
    Intermediate,
}

/// The `fb-steps` trait of a step: the items that name the config, beside
/// `fb_core_gpu::flow::Step`'s, which name none (`docs/step.md`, "The
/// trait, item by item"). Its files have no default, so a step without
/// them does not compile into the list or into [`plan`](crate::plan); its
/// report says nothing by default. Public in a private module, so no crate
/// outside names it, but a test outside reads a step's options by its type
/// ([`Config::options`]).
pub trait Entry: Step<MainBus> {
    /// The step's table as a type (`docs/step.md`, "Options"): its
    /// fields the table's keys, its `Default` the absent table;
    /// [`StepTable`] for a step whose table holds `load` and `write`
    /// alone.
    type Options: Table;

    /// What the step is to a run, an intermediate unless it sets
    /// another.
    const KIND: StepKind = StepKind::Intermediate;

    /// For a property step's instantiation, its method's energy step
    /// ([`Method::ENERGY`](crate::steps::densities::Method::ENERGY)): the
    /// row the closure plans by name in a run of that method
    /// (`docs/derivatives.md`, "One registry row an instantiation"); `None`
    /// for a step of one impl, planned under every method.
    const METHOD: Option<&'static str> = None;

    /// The step's table of the config, its name unless it sets a dotted
    /// one.
    const TABLE: &'static str = Self::NAME;

    /// The steps this step's files take their signs from, its gauge
    /// (`docs/step_files.md`, "Loading"): an orbital's, a CI vector's or a
    /// root's sign, or a degenerate set's rotation, which that step solved
    /// again need not repeat. A load of this step is refused beside one of
    /// them that does not load ([`check_gauge`](crate::files::check_gauge)).
    /// By `config` where only some plans read the arrays beside those
    /// steps' own; none by default, for files in no such gauge.
    fn gauge(_config: &Config) -> &'static [&'static str] {
        &[]
    }

    /// The step's files under `config` (`docs/step_files.md`, "Files";
    /// `docs/step.md`, "The file list"), each its name, its shape
    /// and the part of the `Output` it holds ([`File`]): what it writes
    /// into `output` at its end and what its load reads from `input`, an
    /// array's shape from the dimensions, the set the config's where it
    /// picks one (`eri`'s, by `[eri] mode`); a file that is no `.npy` is
    /// checked for its presence alone
    /// ([`check_load`](crate::files::check_load)). The generic
    /// [`load`](crate::files::load) and [`write`](crate::files::write)
    /// walk it.
    fn files(config: &Config, dims: &Dims) -> Vec<File<Self::Output>>;

    /// The optional reads the step asks for from its own options, by
    /// name (`docs/step.md`, "Reads and the optional read"), which the
    /// closure then plans ([`closure`]); none by default. Each is an
    /// optional read of the step's `Reads`.
    fn requests(_shared: &Shared) -> Vec<&'static str> {
        Vec::new()
    }

    /// Its lines after execute mode, from its `Output`, which the binary
    /// prints after the run's times.
    fn lines(_out: &Self::Output, _shared: &Shared) -> Vec<String> {
        Vec::new()
    }

    /// Its lines from its scope rows
    /// ([`StepTime::scopes`](fb_core_gpu::flow::StepTime::scopes)), printed
    /// after [`Self::lines`].
    fn timed(_out: &Self::Output, _shared: &Shared, _scopes: &[ScopeTime]) -> Vec<String> {
        Vec::new()
    }
}

/// What every step's table has, which the registry reads of a step's
/// [`Entry::Options`] (`docs/step.md`, "Options"): a serde type
/// refusing an unknown key, whose `Default` is the absent table.
pub trait Table: DeserializeOwned + Default + Clone + std::fmt::Debug + Send + Sync {
    /// `load`: whether the step reads its files from `input` in place of
    /// its work (`docs/step_files.md`, "Config").
    fn load(&self) -> bool;

    /// `write` as spelled; absent, the step's default
    /// ([`Config::writes`]).
    fn write(&self) -> Option<bool>;

    /// Setup's refusal of a value out of range, given the config and the
    /// dimensions, its message naming the table's line; none by default.
    ///
    /// # Errors
    /// The refusal.
    fn check(&self, _config: &Config, _dims: &Dims) -> Result<()> {
        Ok(())
    }
}

impl Table for StepTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }
}

/// The config's tables, each its step's
/// [`Entry::Options`] by `TABLE` and its `<file>:<line>`, `None` where
/// the document has no such table and the options are the defaults.
/// Every row has its entry from the start, at its defaults.
#[derive(Clone)]
pub(crate) struct Tables(BTreeMap<&'static str, (Arc<dyn Any + Send + Sync>, Option<String>)>);

impl Default for Tables {
    fn default() -> Self {
        Self(
            STEPS
                .iter()
                .map(|r| (r.table, ((r.default)(), None)))
                .collect(),
        )
    }
}

impl std::fmt::Debug for Tables {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map()
            .entries(self.0.iter().map(|(table, (_, at))| (table, at)))
            .finish()
    }
}

impl Tables {
    /// Step `S`'s options: the table as parsed, or its defaults.
    ///
    /// # Panics
    /// For a step type outside the list, which has no entry.
    pub(crate) fn get<S: Entry>(&self) -> &S::Options {
        let entry = self.0.get(S::TABLE).and_then(|(o, _)| o.downcast_ref());
        entry.unwrap_or_else(|| panic!("[{}] is no table the registry parses", S::TABLE))
    }

    /// Step `S`'s options to change in place, copied first where another
    /// config shares them.
    ///
    /// # Panics
    /// As [`Tables::get`].
    pub(crate) fn get_mut<S: Entry>(&mut self) -> &mut S::Options {
        let copy = self.get::<S>().clone();
        let entry = self.0.get_mut(S::TABLE).map(|(o, _)| o);
        let entry = entry.unwrap_or_else(|| panic!("[{}] has no entry", S::TABLE));
        if Arc::get_mut(entry).is_none() {
            *entry = Arc::new(copy);
        }
        let options = Arc::get_mut(entry).and_then(|o| o.downcast_mut());
        options.unwrap_or_else(|| panic!("[{}] is no table the registry parses", S::TABLE))
    }

    /// Where the document wrote the table `table`, `<file>:<line>`; `None`
    /// where it did not.
    pub(crate) fn at(&self, table: &str) -> Option<&str> {
        self.0.get(table).and_then(|(_, at)| at.as_deref())
    }

    /// The tables the document wrote, each with its `<file>:<line>`.
    pub(crate) fn written(&self) -> impl Iterator<Item = (&'static str, &str)> {
        (self.0.iter()).filter_map(|(table, (_, at))| Some((*table, at.as_deref()?)))
    }

    /// The table of `row` from `value`, written where `at` says of its
    /// span. Each table whose `TABLE` is `row`'s dotted once
    /// (`[scf.stability]` under `[scf]`) is a key of `value`, which `row`'s
    /// `Options` would refuse: it is lifted out first and parsed as its own
    /// step's, at its own span (`docs/step.md`, "The spelling").
    ///
    /// # Errors
    /// The row's parse refusal, serde's, its span within `value`, a
    /// dotted table's first.
    pub(crate) fn parse(
        &mut self,
        row: &Row,
        mut value: toml::Spanned<toml::de::DeValue<'_>>,
        at: &dyn Fn(std::ops::Range<usize>) -> String,
    ) -> std::result::Result<(), toml::de::Error> {
        if let toml::de::DeValue::Table(keys) = value.get_mut() {
            for dotted in STEPS {
                let leaf = (dotted.table.strip_prefix(row.table)).and_then(|t| t.strip_prefix('.'));
                if let Some(sub) = leaf.and_then(|leaf| keys.remove(leaf)) {
                    self.parse(dotted, sub, at)?;
                }
            }
        }
        let written = at(value.span());
        let value = toml::de::ValueDeserializer::from(value);
        self.0
            .insert(row.table, ((row.parse)(value)?, Some(written)));
        Ok(())
    }
}

/// Step `S`'s options deserialized from `value`.
fn parse_of<S: Entry>(
    value: toml::de::ValueDeserializer<'_>,
) -> std::result::Result<Arc<dyn Any + Send + Sync>, toml::de::Error> {
    Ok(Arc::new(S::Options::deserialize(value)?))
}

/// The row parsing the table `table`, its `TABLE`; `None` for a table no
/// row names.
pub(crate) fn parsed(table: &str) -> Option<&'static Row> {
    STEPS.iter().find(|r| r.table == table)
}

/// The row parsing the table of the step named `name`, its `NAME`, which
/// is its `TABLE` but where the step sets a dotted one; `None` for a name
/// no row has.
pub(crate) fn named(name: &str) -> Option<&'static Row> {
    STEPS.iter().find(|r| r.name == name)
}

/// A step's row of [`STEPS`], its [`Entry`] by name.
pub(crate) struct Row {
    /// The step's `NAME`.
    pub(crate) name: &'static str,
    /// Its [`Entry::TABLE`].
    pub(crate) table: &'static str,
    /// Its `Options` from a table's value.
    parse: fn(
        toml::de::ValueDeserializer<'_>,
    ) -> std::result::Result<Arc<dyn Any + Send + Sync>, toml::de::Error>,
    /// Its `Options`' defaults, the absent table.
    default: fn() -> Arc<dyn Any + Send + Sync>,
    /// Its table's [`Table::load`] in a config.
    pub(crate) load: fn(&Config) -> bool,
    /// Its table's [`Table::write`] in a config.
    pub(crate) write: fn(&Config) -> Option<bool>,
    /// Its table's [`Table::check`] in a config.
    pub(crate) check: fn(&Config, &Dims) -> Result<()>,
    /// Its [`Entry::gauge`].
    pub(crate) gauge: fn(&Config) -> &'static [&'static str],
    /// Its [`Entry::KIND`].
    pub(crate) kind: StepKind,
    /// Its [`Entry::METHOD`].
    pub(crate) method: Option<&'static str>,
    /// The names of the steps it reads, its `Reads`, each with whether
    /// the read is optional.
    pub(crate) reads: fn() -> Vec<(&'static str, bool)>,
    /// Its [`Entry::requests`].
    pub(crate) requests: fn(&Shared) -> Vec<&'static str>,
    /// The step into a DAG, once its load passes setup's refusals
    /// ([`check_load`](crate::files::check_load)).
    pub(crate) add: fn(&mut Dag<MainBus>, &Shared) -> Result<()>,
    /// [`Entry::lines`] of its `Output` in a plan, then [`Entry::timed`]
    /// of its row among the run's times.
    pub(crate) lines: fn(&Plan<MainBus>, &[StepTime]) -> Vec<String>,
}

/// [`Entry::lines`] of `step`'s `Output` in `plan`, then [`Entry::timed`]
/// of its row in `times`, none when `times` has no row of it.
fn lines_of<S: Entry>(plan: &Plan<MainBus>, times: &[StepTime], step: S) -> Vec<String> {
    let (out, shared) = (plan.output(step), plan.bus().shared());
    let scopes = (times.iter().find(|t| t.name == S::NAME)).map_or(&[][..], |t| &t.scopes[..]);
    let mut lines = S::lines(&out, shared);
    lines.extend(S::timed(&out, shared, scopes));
    lines
}

/// [`STEPS`] from the step list: each step type once, a unit struct, so
/// its path is its value too, or a property step's instantiation,
/// `densities::Densities<Scf>`, its value the struct over `PhantomData`.
macro_rules! steps {
    ($($head:ident $(:: $seg:ident)* $(<$m:ident>)?),+ $(,)?) => {
        /// Every step's row, in the step list's order.
        pub(crate) static STEPS: &[Row] = &[$(row!(
            $head $(:: $seg)* $(<$m>)?,
            $head $(:: $seg)* $(::<$m>(std::marker::PhantomData))?
        )),+];
    };
}

/// One [`Row`] of the step type `$step`, whose value is `$value`.
macro_rules! row {
    ($step:ty, $value:expr) => {
        Row {
            name: <$step as Step<MainBus>>::NAME,
            table: <$step as Entry>::TABLE,
            parse: parse_of::<$step>,
            default: || Arc::new(<<$step as Entry>::Options>::default()),
            load: |c| c.tables.get::<$step>().load(),
            write: |c| c.tables.get::<$step>().write(),
            check: |c, d| c.tables.get::<$step>().check(c, d),
            gauge: <$step as Entry>::gauge,
            kind: <$step as Entry>::KIND,
            method: <$step as Entry>::METHOD,
            reads: <<$step as Step<MainBus>>::Reads as ReadSet<MainBus>>::names,
            requests: <$step as Entry>::requests,
            add: |dag, shared| {
                crate::files::check_load::<$step>(&shared.config, &shared.dims)?;
                dag.add($value);
                Ok(())
            },
            lines: |plan, times| lines_of(plan, times, $value),
        }
    };
}

steps! {
    overlap::OverlapStep,
    core_hamiltonian::CoreHamiltonianStep,
    guess::GuessStep,
    orthogonalizer::OrthogonalizerStep,
    metric::MetricStep,
    eri::EriStep,
    scf::ScfStep,
    scf::localization::LocalizationStep,
    scf::population::PopulationStep,
    scf::stability::StabilityStep,
    multipoles::Multipoles<Scf>,
    multipoles::Multipoles<Mp2>,
    mo_store::MoStoreStep,
    densities::Densities<Scf>,
    one_electron_gradient::OneElectronGradient<Scf>,
    gradient::df::DfGradient<Scf>,
    gradient::sum::Gradient<Scf>,
    hessian_shell::HessianShellStep,
    hessian_response::HessianResponseStep,
    hessian::response::ResponseHessianStep,
    one_electron_hessian::OneElectronHessian<Scf>,
    hessian::df::DfHessian<Scf>,
    hessian::sum::Hessian<Scf>,
    one_electron_cubic::OneElectronCubicStep,
    df_cubic::DfCubic<Scf>,
    cubic_response::CubicResponseStep,
    cubic::Cubic<Scf>,
    mp2::Mp2PairsStep,
    mp2::Mp2Step,
    mp2::gradient::Mp2DensityStep,
    mp2::gradient::Mp2LagrangianStep,
    mp2::gradient::Mp2ResponseStep,
    densities::Densities<Mp2>,
    one_electron_gradient::OneElectronGradient<Mp2>,
    gradient::df::DfGradient<Mp2>,
    gradient::sum::Gradient<Mp2>,
    one_electron_hessian::OneElectronHessian<Mp2>,
    hessian::df::DfHessian<Mp2>,
    mp2::hessian::amplitudes::Mp2HessianAmplitudesStep,
    mp2::hessian::response::Mp2HessianResponseStep,
    hessian::sum::Hessian<Mp2>,
    ccsd::CcsdStep,
    ccsd::gradient::CcsdLambdaStep,
    ccsd::gradient::CcsdDensityStep,
    ccsd::gradient::CcsdResponseStep,
    densities::Densities<Ccsd>,
    one_electron_gradient::OneElectronGradient<Ccsd>,
    gradient::df::DfGradient<Ccsd>,
    gradient::sum::Gradient<Ccsd>,
    one_electron_hessian::OneElectronHessian<Ccsd>,
    hessian::df::DfHessian<Ccsd>,
    ccsd::hessian::amplitudes::CcsdHessianAmplitudesStep,
    ccsd::hessian::response::CcsdHessianResponseStep,
    hessian::sum::Hessian<Ccsd>,
    eom::EomStep,
    eom::left::EomLeftStep,
    eom::transition::EomTransitionStep,
    casci::CasciStep,
    casscf::CasscfStep,
    nevpt2::response::Nevpt2ResponseStep,
    caspt2::response::Caspt2ResponseStep,
    casscf::gradient::response::CasscfResponseStep,
    gradient::df::DfGradient<Casscf>,
    densities::Densities<Casscf>,
    one_electron_gradient::OneElectronGradient<Casscf>,
    gradient::sum::Gradient<Casscf>,
    nac::Nac<Casscf>,
    nac::Nac<Nevpt2>,
    nac::Nac<Caspt2>,
    hessian::df::DfHessian<Casscf>,
    casscf::hessian::response::CasscfHessianResponseStep,
    nevpt2::hessian::response::Nevpt2HessianResponseStep,
    nevpt2::hessian::skeleton::Nevpt2HessianSkeletonStep,
    nevpt2::hessian::eigenvector::Nevpt2EigenvectorResponseStep,
    hessian::sum::Hessian<Casscf>,
    df_cubic::DfCubic<Casscf>,
    casscf::cubic::response::CasscfCubicResponseStep,
    casscf::cubic::roots::CasscfCubicRootsStep,
    nevpt2::cubic::skeleton::Nevpt2CubicSkeletonStep,
    nevpt2::cubic::response::Nevpt2CubicResponseStep,
    cubic::Cubic<Casscf>,
    nevpt2::Nevpt2Step,
    casci::RasciStep,
    casscf::RasscfStep,
    caspt2::Caspt2Step,
}

/// The run's method by its energy step's name ([`Config::method`]), the
/// SCF's where the config has no method table.
fn run_method(shared: &Shared) -> &'static str {
    shared
        .config
        .method()
        .map_or(<scf::ScfStep as Step<MainBus>>::NAME, |r| r.name)
}

/// The method whose property rows a run of method `method` takes where
/// it has none of its own: NEVPT2's and CASPT2's the CASSCF's, whose
/// gradient theirs is behind their response (`docs/derivatives.md`, "One
/// registry row an instantiation"); none for every other.
pub(crate) fn over(method: &str) -> Option<&'static str> {
    let names = [
        <nevpt2::Nevpt2Step as Step<MainBus>>::NAME,
        <caspt2::Caspt2Step as Step<MainBus>>::NAME,
    ];
    names.contains(&method).then_some(Casscf::ENERGY)
}

/// The row of the step named `name` the run of method `method` plans: a
/// step of one impl, or a property's instantiation of that method, else
/// of the method it is [`over`] (`docs/derivatives.md`, "One registry row
/// an instantiation").
fn of_method(name: &str, method: &str) -> Option<&'static Row> {
    let of = |m: &str| (STEPS.iter()).find(|r| r.name == name && r.method.is_none_or(|x| x == m));
    of(method).or_else(|| over(method).and_then(of))
}

/// The row of the planned step named `name` whose edges are `reads`, in a
/// run of method `method`: by name and method, its reads those edges,
/// every required read among them and each of them a read of the row (an optional one an edge only where its
/// step is planned).
fn row(name: &str, reads: &[&str], method: &str) -> Option<&'static Row> {
    let of = |method: &str| {
        STEPS.iter().find(|r| {
            let of_row = (r.reads)();
            r.name == name
                && r.method.is_none_or(|m| m == method)
                && of_row
                    .iter()
                    .all(|&(n, optional)| optional || reads.contains(&n))
                && reads.iter().all(|n| of_row.iter().any(|&(m, _)| m == *n))
        })
    };
    of(method).or_else(|| over(method).and_then(of))
}

/// The plan of the requested steps `requested`, in the step list's order
/// (`docs/step.md`, "Planning is one pass"): the requests and,
/// repeatedly, every required read of a planned step and each optional
/// read a planned step requests ([`Entry::requests`]), each the row of
/// the run's method. An optional read no planned step requests is not
/// planned.
pub(crate) fn closure(requested: &[&'static Row], shared: &Shared) -> Vec<&'static Row> {
    let method = run_method(shared);
    let mut planned = requested.to_vec();
    let mut next = 0;
    while let Some(&row) = planned.get(next) {
        let asked = (row.requests)(shared);
        for (name, optional) in (row.reads)() {
            if (!optional || asked.contains(&name)) && planned.iter().all(|r| r.name != name) {
                planned.extend(of_method(name, method));
            }
        }
        next += 1;
    }
    (STEPS.iter())
        .filter(|r| planned.iter().any(|p| std::ptr::eq(*p, *r)))
        .collect()
}

/// The rows of the steps in `plan`, in the DAG's order.
pub(crate) fn reporters(plan: &Plan<MainBus>) -> impl Iterator<Item = &'static Row> {
    let method = run_method(plan.bus().shared());
    (plan.edges().into_iter()).filter_map(move |(name, reads)| row(name, &reads, method))
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use fb_core_gpu::budget::Backing;
    use fb_core_gpu::flow::{Bus, Executor};

    use super::{STEPS, StepKind, reporters, row, run_method};
    use crate::steps::scf::options::ScfTable;
    use crate::{
        Config, LocalizationStep, MainBus, MetricStep, OverlapStep, ScfStep, StabilityStep, plan,
    };

    /// The examples' directory, `examples/`.
    fn examples() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples")
    }

    /// Every config of `examples/`, by file name, sorted, each with its
    /// text.
    fn example_configs() -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = std::fs::read_dir(examples())
            .expect("examples/ reads")
            .map(|e| e.expect("an entry reads").path())
            .filter(|p| p.extension().is_some_and(|e| e == "toml"))
            .map(|p| {
                let name = p
                    .file_name()
                    .expect("a file")
                    .to_string_lossy()
                    .into_owned();
                (name, std::fs::read_to_string(&p).expect("an example reads"))
            })
            .collect();
        out.sort();
        out
    }

    /// The plan of `text` over a dry bus, its paths from `examples/`, but
    /// the `input` `examples/hexs_ground.toml` writes, a fixture of zeros.
    fn planned(text: &str) -> fb_core_gpu::flow::Plan<MainBus> {
        let mut config = Config::parse(text, &examples()).expect("the config parses");
        if config.input == Some(examples().join("hexs_ground")) {
            let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/dry");
            config.input = Some(data.join("hexs_ground"));
        }
        plan(MainBus::setup(config, Backing::Dry).expect("setup")).expect("the plan")
    }

    /// Every step type of the steps' sources is in the step list once, its
    /// `impl Entry` beside its `impl Step`, read off the sources (a
    /// test-only probe, indented or in a `*tests` directory, aside), and each blanket impl of a
    /// property step (`impl<M: Method> Step<MainBus> for
    /// OneElectronGradient<M>`, or over a hook, `impl<M: HessianSides>`)
    /// in it once a method, beside its blanket
    /// `impl Entry`, a method of an impl of its own (`Gradient<Casscf>`)
    /// counted once: [`plan`](crate::plan) adds only an `Entry`, so a step
    /// type that is in none of them reaches no plan (`docs/rules/steps.md`,
    /// "The step contract", the registry's row). No two rows share a name
    /// or a table but a property's instantiations, one row a method (`docs/derivatives.md`, "One registry row an
    /// instantiation").
    #[test]
    fn every_step_type_is_in_the_list_once() {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let module = std::fs::read_to_string(src.join("registry.rs")).expect("registry.rs reads");
        let list = &module[module.rfind("\nsteps! {").expect("the step list")..];
        let list = &list[..list.find("\n}").expect("the list ends")];
        let mut dirs = Vec::from([src.join("steps")]);
        let mut steps = 0;
        let (mut own, mut blankets) = (Vec::new(), Vec::new());
        while let Some(dir) = dirs.pop() {
            for file in std::fs::read_dir(&dir).expect("the steps' directory reads") {
                let path = file.expect("an entry reads").path();
                if path.is_dir() {
                    if !path.to_string_lossy().ends_with("tests") {
                        dirs.push(path);
                    }
                    continue;
                }
                let source = std::fs::read_to_string(&path).expect("a step's source reads");
                for step in source
                    .lines()
                    .filter_map(|l| l.strip_prefix("impl Step<MainBus> for "))
                {
                    let step = step.trim_end_matches(" {");
                    assert!(
                        source.contains(&format!("impl Entry for {step} ")),
                        "{step} has no impl Entry in {}",
                        path.display()
                    );
                    assert_eq!(
                        list.matches(&format!("::{step},")).count(),
                        1,
                        "{step} is in the step list once"
                    );
                    own.push(step.to_owned());
                    steps += 1;
                }
                // A blanket impl over `Method` or over a hook of it.
                for (bound, step) in source.lines().filter_map(|l| {
                    l.strip_prefix("impl<M: ")?
                        .split_once("> Step<MainBus> for ")
                }) {
                    let generic = step.trim_end_matches("<M>");
                    assert!(
                        source.contains(&format!("impl<M: {bound}> Entry for {step}\n")),
                        "{step} has no blanket impl Entry in {}",
                        path.display()
                    );
                    let methods = list.matches(&format!("::{generic}<")).count();
                    assert!(methods > 0, "{step} is in the step list");
                    steps += methods;
                    blankets.push(generic.to_owned());
                }
            }
        }
        // A method with an impl of its own beside a blanket one is that
        // impl's row, counted once.
        steps -= (own.iter())
            .filter(|s| blankets.iter().any(|g| s.starts_with(&format!("{g}<"))))
            .count();
        assert_eq!(steps, 85, "the steps");
        assert_eq!(STEPS.len(), steps, "a row a step type");
        for (i, a) in STEPS.iter().enumerate() {
            for b in &STEPS[..i] {
                let methods = a.method.is_some() && b.method.is_some() && a.method != b.method;
                assert!(
                    methods || (a.name != b.name && a.table != b.table),
                    "{} and {} share a name or a table",
                    a.name,
                    b.name
                );
                assert!(
                    (a.reads)() != (b.reads)() || a.name != b.name || methods,
                    "{}",
                    a.name
                );
            }
        }
    }

    /// Every row the registry parses takes its `TABLE` as the config spells
    /// it into its `Options`: the empty table at the defaults, and `load`
    /// and `write` read back through the row, the step's own accessor
    /// ([`Shared::options`](crate::bus::Shared)) and [`Config`]'s; another key
    /// is refused at its line, naming the key (`docs/rules/steps.md`, "The step
    /// contract", the tables' row).
    #[test]
    fn every_rows_table_parses_to_its_options() {
        let base = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n";
        let mut parsed = 0;
        for row in STEPS {
            let table = row.table;
            for (keys, load, write) in [
                ("", false, None),
                ("load = true\nwrite = false\n", true, Some(false)),
                ("write = true\n", false, Some(true)),
            ] {
                let text = format!("{base}[{table}]\n{keys}");
                let mut tables = super::Tables::default();
                let document = toml::de::DeTable::parse(&text).expect("TOML");
                // A dotted table is parsed through its head's, which lifts it.
                let head = table.split('.').next().expect("a head");
                let value = (document.into_inner().into_iter())
                    .find(|(k, _)| k.get_ref() == head)
                    .expect("the table")
                    .1;
                let head = super::parsed(head).expect("the head's row");
                tables
                    .parse(head, value, &|_| "here".to_owned())
                    .expect("the options");
                assert_eq!(tables.at(table), Some("here"), "[{table}]");
                let mut config = Config::parse(base, Path::new(".")).expect("the base");
                config.tables = tables;
                assert_eq!(((row.load)(&config), (row.write)(&config)), (load, write));
                assert_eq!(config.loads(row.name), load, "[{table}] {keys}");
            }
            let text = format!("{base}[{table}]\nzz_unknown = 1\n");
            let error = Config::parse(&text, Path::new(".")).expect_err("refused");
            assert!(
                error
                    .message
                    .starts_with("config:6: unknown field `zz_unknown`"),
                "[{table}]: {}",
                error.message
            );
            parsed += 1;
        }
        assert_eq!(parsed, 85, "the step tables the registry parses");
        let config = Config::parse(
            &format!("{base}[eri]\naux_basis = \"cc-pvdz-jkfit\"\n[metric]\nwrite = true\n"),
            &examples().join("../tests/data"),
        )
        .expect("the config");
        assert!(config.written::<MetricStep>() && !config.written::<OverlapStep>());
        let plan = plan(MainBus::setup(config, Backing::Dry).expect("setup")).expect("the plan");
        let shared = plan.bus().shared();
        assert_eq!(shared.options::<MetricStep>().write, Some(true));
        assert!(!shared.options::<OverlapStep>().load);
    }

    /// The kinds of `docs/step.md`, "Targets and intermediates": the
    /// energies, the properties' targets and the bound steps by name, every
    /// other step an intermediate.
    #[test]
    fn each_step_has_its_kind() {
        for r in STEPS {
            let kind = match r.name {
                "scf" | "mp2" | "casci" | "casscf" | "ccsd" | "nevpt2" | "caspt2" | "eom"
                | "rasci" | "rasscf" => StepKind::Energy,
                "gradient" | "hessian" | "cubic" | "multipoles" | "nac" => StepKind::Property,
                "stability" | "localization" | "population" => StepKind::Bound,
                _ => StepKind::Intermediate,
            };
            assert_eq!(r.kind, kind, "{}", r.name);
            let table = match (kind, r.name) {
                (StepKind::Bound, _) => format!("scf.{}", r.name),
                // Bound to the SCF's solution, an intermediate all the same.
                (_, "hessian_response") => "scf.response".to_owned(),
                (_, "response_hessian") => "scf.response_hessian".to_owned(),
                _ => r.name.to_owned(),
            };
            assert_eq!(r.table, table, "{}", r.name);
        }
    }

    /// A dotted table is a key of its head's table, lifted out of it
    /// before the head is parsed (`docs/rules/steps.md`, "The step contract",
    /// the dotted tables' row): every dotted `TABLE` is one dot deep under
    /// a table the registry parses; `[scf.stability]` beside a key of
    /// `[scf]` parses both, alone it makes `[scf]` at its defaults at its
    /// own line, an unknown key of `[scf]` is still refused at its line,
    /// and `[stability]` and `[localization]` at the top are refused by
    /// name, giving the dotted spelling.
    #[test]
    fn a_dotted_table_is_lifted_out_of_its_methods() {
        for r in STEPS.iter().filter(|r| r.table.contains('.')) {
            let (head, leaf) = r.table.split_once('.').expect("dotted");
            assert!(!leaf.contains('.'), "[{}] is one dot deep", r.table);
            assert!(
                super::parsed(head).is_some(),
                "[{}]'s head is a table",
                r.table
            );
        }
        let base = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                    [eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
        let config = Config::parse(
            &format!("{base}[scf]\nmax_iterations = 7\n[scf.stability]\nroots = 3\n"),
            Path::new("."),
        )
        .expect("the config");
        assert_eq!(config.options::<ScfStep>().max_iterations, 7);
        assert_eq!(config.options::<StabilityStep>().roots, 3);
        assert!(config.written::<ScfStep>() && config.written::<StabilityStep>());
        assert_eq!(config.tables.at("scf.stability"), Some("config:9"));

        let config = Config::parse(
            &format!("{base}[scf.localization]\nexponent = 4\n"),
            Path::new("."),
        )
        .expect("the config");
        assert_eq!(config.options::<LocalizationStep>().exponent, Some(4));
        assert_eq!(
            config.options::<ScfStep>().max_iterations,
            ScfTable::default().max_iterations
        );
        assert!(config.written::<ScfStep>() && config.written::<LocalizationStep>());
        assert_eq!(config.tables.at("scf"), Some("config:7"));
        assert!(!config.written::<StabilityStep>());

        let text = format!("{base}[scf.stability]\n[scf]\nzz_unknown = 1\n");
        let error = Config::parse(&text, Path::new(".")).expect_err("refused");
        assert!(
            error
                .message
                .starts_with("config:9: unknown field `zz_unknown`"),
            "{}",
            error.message
        );
        for (old, new) in [
            ("stability", "scf.stability"),
            ("localization", "scf.localization"),
        ] {
            let text = format!("{base}[scf]\n[{old}]\n");
            let error = Config::parse(&text, Path::new(".")).expect_err("refused");
            assert_eq!(
                error.message,
                format!("config:8: [{old}] is spelled [{new}]")
            );
        }
    }

    /// The registry holds exactly the step types [`plan`](crate::plan) can
    /// add, each once: over every example and MP2's multipoles, each
    /// planned step has its row, the one of its name, method and reads,
    /// and every row is planned
    /// by one of them, the NEVPT2 Hessian's and a QD state's by configs of
    /// their own.
    #[test]
    fn the_plans_hold_every_row_and_each_step_has_one() {
        let mp2_multipoles = "[molecule]\nxyz = \"water.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                              [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[mp2]\n[multipoles]\n";
        // The NEVPT2 Hessian's chain.
        let nevpt2_hessian = "[molecule]\nxyz = \"water.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                              [eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                              [casscf]\nncas = 4\nnelecas = 4\n[nevpt2]\ncontraction = \"sc\"\n[hessian]\n";
        let mut configs = example_configs();
        configs.push(("mp2 multipoles".to_owned(), mp2_multipoles.to_owned()));
        configs.push(("nevpt2 hessian".to_owned(), nevpt2_hessian.to_owned()));
        // A QD state's, its term (ii) and its sum among them.
        let qd = nevpt2_hessian
            .replace("nelecas = 4\n", "nelecas = 4\nnroots = 2\n")
            .replace(
                "contraction = \"sc\"\n",
                "contraction = \"sc\"\nquasi_degenerate = true\n",
            );
        configs.push(("qd-nevpt2 hessian".to_owned(), qd));
        let mut planned_rows = Vec::new();
        for (name, text) in &configs {
            let plan = planned(text);
            for (step, reads) in plan.edges() {
                let found = row(step, &reads, run_method(plan.bus().shared()));
                let found = found.unwrap_or_else(|| panic!("{name}: step '{step}' has no row"));
                planned_rows.push(std::ptr::from_ref(found));
            }
        }
        for r in STEPS {
            let held = planned_rows.contains(&std::ptr::from_ref(r));
            assert!(held, "step '{}' is planned by no config", r.name);
        }
    }

    /// Each name a step's [`Entry::requests`](super::Entry::requests)
    /// returns is an optional read of the step, every row asked under
    /// every example's setup (`docs/rules/steps.md`, "The step contract", the
    /// optional read's row); `hessian_response` asks for the MO store
    /// under the Hessian's.
    #[test]
    fn each_request_is_an_optional_read_of_its_step() {
        let mut asked = 0;
        for (name, text) in example_configs() {
            let plan = planned(&text);
            for r in STEPS {
                for read in (r.requests)(plan.bus().shared()) {
                    let reads = (r.reads)();
                    assert!(
                        reads.contains(&(read, true)),
                        "{name}: {} asks for {read}",
                        r.name
                    );
                    asked += 1;
                }
            }
        }
        assert!(asked > 0, "an example's step asks for an optional read");
    }

    /// The report of each example over a dry budget, its `Output`s as
    /// budget mode left them, line for line what `REPORTS` gave before the
    /// registry replaced it (`steps/tests/data/dry/<example>.report.txt`,
    /// one file an example, written from main at f2515a9f): the same
    /// steps' lines in the DAG's order. A step whose lines read past a dry
    /// `Output`'s empty buffers is one line saying so. A report file no
    /// example writes is stale. `FB_WRITE_DRY_REPORTS=1` writes the files
    /// instead, and removes the stale ones.
    #[test]
    fn the_report_is_line_for_line_as_before() {
        let goldens = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/dry");
        let write = std::env::var_os("FB_WRITE_DRY_REPORTS").is_some_and(|v| v == "1");
        let mut written = Vec::new();
        let mut moved = String::new();
        for (name, config) in example_configs() {
            let plan = planned(&config);
            plan.budget(&Executor::new(2)).expect("the dry budget");
            let golden = format!("{}.report.txt", name.trim_end_matches(".toml"));
            let mut text = String::new();
            for step in reporters(&plan) {
                let lines = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    (step.lines)(&plan, &[])
                }));
                let lines =
                    lines.unwrap_or_else(|_| Vec::from(["(panics on a dry output)".into()]));
                for line in lines {
                    text.push_str(&line);
                    text.push('\n');
                }
            }
            if write {
                std::fs::write(goldens.join(&golden), &text).expect("the golden writes");
            } else if std::fs::read_to_string(goldens.join(&golden)).ok() != Some(text.clone()) {
                moved.push_str(&format!("== {golden}\n{text}"));
            }
            written.push(golden);
        }
        for entry in std::fs::read_dir(&goldens).expect("the goldens list") {
            let path = entry.expect("an entry reads").path();
            let name = path
                .file_name()
                .expect("a file")
                .to_string_lossy()
                .into_owned();
            if name.ends_with(".report.txt") && !written.contains(&name) {
                if write {
                    std::fs::remove_file(&path).expect("the stale golden goes");
                } else {
                    moved.push_str(&format!("== {name} is stale: no example writes it\n"));
                }
            }
        }
        assert!(moved.is_empty(), "the dry reports moved:\n{moved}");
    }
}
