//! The registry of steps (`docs/step.tmp.md`, "The registry"): one step
//! list, the [`steps!`] invocation below naming every step type once, and
//! from it one row a step, [`STEPS`], holding what the layer knows of each
//! type by name: its `NAME`, its [`Entry::TABLE`], its [`Entry::KIND`], the
//! names it reads and its report. [`Entry`] is the `fb-steps` trait every
//! step implements beside `fb_core_gpu::flow::Step`, the items that name
//! the config, so `core/` stays self-contained (`docs/step.tmp.md`, "The
//! trait, item by item").
//!
//! A step in the list cannot be without its files or its report, both
//! items of [`Entry`], which the list requires; a step type that is not in
//! the list reaches no plan, since [`plan`](crate::plan) adds only an
//! [`Entry`] and the tests below hold every step type of the sources to
//! its row. The run's report walks the plan's steps in the DAG's order and
//! reads each one's row ([`reporters`]), so a step with nothing to say says
//! nothing by its default.
//!
//! The two multipoles types share their name, table, slot and file
//! (`docs/step.tmp.md`, "The four rules", the listed exception until the
//! third milestone): the registry holds both rows, and a lookup takes the
//! one the plan holds, told apart by the steps each reads.

use fb_core_gpu::flow::{Bus, Plan, ReadSet, ScopeTime, Step, StepTime};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::{
    core_hamiltonian, cubic, cubic_response, df_cubic, eri, gradient, guess, hessian,
    hessian_response, hessian_shell, metric, mo_store, mp2, multipoles, one_electron_cubic,
    one_electron_gradient, one_electron_hessian, orthogonalizer, overlap, scf,
};

/// What a step is to a run (`docs/step.tmp.md`, "Targets and
/// intermediates"): the constant closure planning and the write default
/// will read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StepKind {
    /// A method's energy: `scf`, `mp2`.
    Energy,
    /// A property's target: `gradient`, `hessian`, `cubic`, `multipoles`,
    /// `mp2_gradient`, `mp2_hessian` and MP2's `multipoles`.
    Property,
    /// A step bound to one method's solution: `stability`, `localization`.
    Bound,
    /// Every other step: planned because a planned step reads it.
    Intermediate,
}

/// The `fb-steps` trait of a step: the items that name the config, beside
/// `fb_core_gpu::flow::Step`'s, which name none (`docs/step.tmp.md`, "The
/// trait, item by item"). Its files have no default, so a step without
/// them does not compile into the list or into [`plan`](crate::plan); its
/// report says nothing by default.
pub(crate) trait Entry: Step<MainBus> {
    /// What the step is to a run, an intermediate unless it sets
    /// another.
    const KIND: StepKind = StepKind::Intermediate;

    /// The step's table of the config, its name unless it sets a dotted
    /// one.
    const TABLE: &'static str = Self::NAME;

    /// The step's files under `config` (`docs/step_files.md`, "Files"),
    /// each its name and its shape: what it writes into `output` at its
    /// end and what its load reads from `input`, an array's shape from the
    /// dimensions, the set the config's where it picks one (`eri`'s, by
    /// `[eri] mode`); a file that is no `.npy` is checked for its presence
    /// alone ([`check_load`](crate::steps::check_load)).
    fn files(config: &Config, dims: &Dims) -> Vec<(&'static str, Vec<usize>)>;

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

/// A step's row of [`STEPS`], its [`Entry`] by name.
pub(crate) struct Row {
    /// The step's `NAME`.
    pub(crate) name: &'static str,
    /// Its [`Entry::TABLE`].
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "the config's parse reads it once Options is built"
        )
    )]
    pub(crate) table: &'static str,
    /// Its [`Entry::KIND`].
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "closure planning and the write default read it")
    )]
    pub(crate) kind: StepKind,
    /// The names of the steps it reads, its `Reads`, each with whether
    /// the read is optional.
    pub(crate) reads: fn() -> Vec<(&'static str, bool)>,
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
/// its path is its value too.
macro_rules! steps {
    ($($step:path),+ $(,)?) => {
        /// Every step's row, in the step list's order.
        pub(crate) static STEPS: &[Row] = &[$(Row {
            name: <$step as Step<MainBus>>::NAME,
            table: <$step as Entry>::TABLE,
            kind: <$step as Entry>::KIND,
            reads: <<$step as Step<MainBus>>::Reads as ReadSet<MainBus>>::names,
            lines: |plan, times| lines_of(plan, times, $step),
        }),+];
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
    scf::stability::StabilityStep,
    multipoles::MultipolesStep,
    mo_store::MoStoreStep,
    one_electron_gradient::OneElectronGradientStep,
    gradient::df::DfGradientStep,
    gradient::sum::GradientStep,
    hessian_shell::HessianShellStep,
    hessian_response::HessianResponseStep,
    one_electron_hessian::OneElectronHessianStep,
    hessian::df::DfHessianStep,
    hessian::sum::HessianStep,
    one_electron_cubic::OneElectronCubicStep,
    df_cubic::DfCubicStep,
    cubic_response::CubicResponseStep,
    cubic::CubicStep,
    mp2::Mp2PairsStep,
    mp2::Mp2Step,
    mp2::gradient::Mp2DensityStep,
    mp2::gradient::Mp2LagrangianStep,
    mp2::gradient::Mp2ResponseStep,
    mp2::gradient::Mp2DfGradientStep,
    mp2::gradient::Mp2GradientStep,
    mp2::multipoles::Mp2MultipolesStep,
    mp2::hessian::df::Mp2DfHessianStep,
    mp2::hessian::amplitudes::Mp2HessianAmplitudesStep,
    mp2::hessian::response::Mp2HessianResponseStep,
    mp2::hessian::sum::Mp2HessianStep,
}

/// The row of the planned step named `name` whose edges are `reads`: by
/// name, and of the two multipoles types the one with those reads, every
/// required read among them and each of them a read of the row (an
/// optional one an edge only where its step is planned).
fn row(name: &str, reads: &[&str]) -> Option<&'static Row> {
    STEPS.iter().find(|r| {
        let of_row = (r.reads)();
        r.name == name
            && of_row
                .iter()
                .all(|&(n, optional)| optional || reads.contains(&n))
            && reads.iter().all(|n| of_row.iter().any(|&(m, _)| m == *n))
    })
}

/// The rows of the steps in `plan`, in the DAG's order.
pub(crate) fn reporters(plan: &Plan<MainBus>) -> impl Iterator<Item = &'static Row> {
    (plan.edges().into_iter()).filter_map(|(name, reads)| row(name, &reads))
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use fb_core_gpu::budget::Backing;
    use fb_core_gpu::flow::Executor;

    use super::{STEPS, StepKind, reporters, row};
    use crate::{Config, MainBus, plan};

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

    /// The plan of `text` over a dry bus, its paths from `examples/`.
    fn planned(text: &str) -> fb_core_gpu::flow::Plan<MainBus> {
        let config = Config::parse(text, &examples()).expect("the config parses");
        plan(MainBus::setup(config, Backing::Dry).expect("setup")).expect("the plan")
    }

    /// Every step type of the steps' sources is in the step list once, its
    /// `impl Entry` beside its `impl Step`, read off the sources (a
    /// test-only probe, indented, aside): [`plan`](crate::plan) adds only
    /// an `Entry`, so a step type that is in none of them reaches no plan
    /// (`docs/rules.md`, "The step contract", the registry's row). No two
    /// rows share a name or a table but the two multipoles types, the
    /// listed exception, which read different steps.
    #[test]
    fn every_step_type_is_in_the_list_once() {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let module = std::fs::read_to_string(src.join("registry.rs")).expect("registry.rs reads");
        let list = &module[module.rfind("\nsteps! {").expect("the step list")..];
        let list = &list[..list.find("\n}").expect("the list ends")];
        let mut dirs = Vec::from([src.join("steps")]);
        let mut steps = 0;
        while let Some(dir) = dirs.pop() {
            for file in std::fs::read_dir(&dir).expect("the steps' directory reads") {
                let path = file.expect("an entry reads").path();
                if path.is_dir() {
                    dirs.push(path);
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
                    steps += 1;
                }
            }
        }
        assert_eq!(steps, 35, "the steps");
        assert_eq!(STEPS.len(), steps, "a row a step type");
        for (i, a) in STEPS.iter().enumerate() {
            for b in &STEPS[..i] {
                let pair = a.name == "multipoles" && b.name == "multipoles";
                assert!(
                    pair || (a.name != b.name && a.table != b.table),
                    "{} and {} share a name or a table",
                    a.name,
                    b.name
                );
                assert!((a.reads)() != (b.reads)() || a.name != b.name, "{}", a.name);
            }
        }
    }

    /// The kinds of `docs/step.tmp.md`, "Targets and intermediates": the
    /// energies, the properties' targets and the bound steps by name, every
    /// other step an intermediate.
    #[test]
    fn each_step_has_its_kind() {
        for r in STEPS {
            let kind = match r.name {
                "scf" | "mp2" => StepKind::Energy,
                "gradient" | "hessian" | "cubic" | "multipoles" | "mp2_gradient"
                | "mp2_hessian" => StepKind::Property,
                "stability" | "localization" => StepKind::Bound,
                _ => StepKind::Intermediate,
            };
            assert_eq!(r.kind, kind, "{}", r.name);
            assert_eq!(r.table, r.name, "{}: no dotted table yet", r.name);
        }
    }

    /// The registry holds exactly the step types [`plan`](crate::plan) can
    /// add, each once: over every example and MP2's multipoles, each
    /// planned step has its row, the one of its name and reads (one a pair,
    /// [`every_step_type_is_in_the_list_once`]), and every row is planned
    /// by one of them.
    #[test]
    fn the_plans_hold_every_row_and_each_step_has_one() {
        let mp2_multipoles = "calculation = \"mp2_gradient\"\n[molecule]\nxyz = \"water.xyz\"\n\
                              [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                              [multipoles]\n";
        let mut configs = example_configs();
        configs.push(("mp2 multipoles".to_owned(), mp2_multipoles.to_owned()));
        let mut planned_rows = Vec::new();
        for (name, text) in &configs {
            let plan = planned(text);
            for (step, reads) in plan.edges() {
                let found = row(step, &reads);
                let found = found.unwrap_or_else(|| panic!("{name}: step '{step}' has no row"));
                planned_rows.push(std::ptr::from_ref(found));
            }
        }
        for r in STEPS {
            assert!(
                planned_rows.contains(&std::ptr::from_ref(r)),
                "step '{}' is planned by no config",
                r.name
            );
        }
    }

    /// The report of each example over a dry budget, its `Output`s as
    /// budget mode left them, line for line what `REPORTS` gave before the
    /// registry replaced it (`steps/tests/data/dry_reports.txt`, written
    /// from main at f2515a9f): the same steps' lines in the DAG's order. A
    /// step whose lines read past a dry `Output`'s empty buffers is one
    /// line saying so. `FB_WRITE_DRY_REPORTS=1` writes the file instead.
    #[test]
    fn the_report_is_line_for_line_as_before() {
        let golden = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/dry_reports.txt");
        let mut text = String::new();
        for (name, config) in example_configs() {
            let plan = planned(&config);
            plan.budget(&Executor::new(2)).expect("the dry budget");
            text.push_str(&format!("== {name}\n"));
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
        }
        if std::env::var_os("FB_WRITE_DRY_REPORTS").is_some_and(|v| v == "1") {
            std::fs::write(&golden, &text).expect("the golden writes");
            return;
        }
        let before = std::fs::read_to_string(&golden).expect("the golden reads");
        assert!(text == before, "the dry reports moved:\n{text}");
    }
}
