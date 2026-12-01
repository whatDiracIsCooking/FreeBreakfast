//! The run's products and its record on disk: [`Run::write`], on the host
//! after execute mode, from the `Output`s' host copies, so no step's `run`
//! allocates or waits on the disk for them.
//!
//! | File | Written | What it holds |
//! |---|---|---|
//! | `budget.txt` | always | the budget table, [`Run::table`]: `--budget-only`'s text |
//! | `timing.json` | always | the run's times: `profile` (`debug` or `release`), `setup`, `budget` and `execute`, and per step of the last execute its [`StepTime`], each time integer nanoseconds, each lock its rank's name (`Manager(Eri)`, `Gpu(0)`), and its `scopes`, the step's [`ScopeTime`] rows as a tree: each `name`, `level` (`info`, `debug` or `trace`), `gpu` on a fan-out's thread alone, `count`, `total` and its own `scopes`; `steps` is empty for a dry budget; with `[scf] stage_sync`, `scf_stages`: the loop's `turns` and its `stages`, each stage of [`StageTimes`] by name, summed over the turns |
//! | `overlap.npy` | for `calculation = "overlap"`, after execute | S, `n_ao × n_ao` float64 |
//! | `d.npy` | for `calculation = "guess"`, after execute | the guess's density, `n_ao × n_ao` float64 |
//! | `scf.json` | with `[scf]`, after execute | `energy`, `residual`, `iterations`, `converged`, `n_alpha`, `n_beta` and `epsilon`, ascending, each double in its shortest round-trip form |
//! | `c.npy`, `d.npy` | with `[scf]`, after execute | C and D, `n_ao × n_ao` float64 in Fortran order ([`fb_io::npy::write_npy`]), the host copies' bytes as they are |
//! | `localization.json` | with `[localization]`, after execute | `mode`, `exponent`, `functional_before`, `functional_after` (`L` of the SCF's orbitals and of the localized ones) and `sweeps`, each summed over the blocks |
//! | `c_local.npy` | with `[localization]`, after execute | `C_local`, `n_ao × n_alpha` float64 in Fortran order, each block's columns ascending in `⟨i\|F\|i⟩` |
//! | `gradient.npy` | with `[gradient]`, after execute | `dE/dR`, `n_atom × 3` float64 in hartree/bohr, the xyz file's atom order, in Fortran order |
//! | `gradient.json` | with `[gradient]`, after execute | `sum_over_atoms` (per axis), `max_abs` and `rms` of the components, `residual` (the SCF's final commutator), and under `[gradient] terms` `terms`: `kinetic`, `potential`, `overlap`, `coulomb`, `exchange` and `nuclear_repulsion`, each `n_atom` rows of three |
//! | `hessian.npy` | with `[hessian]`, after execute | `d²E/dx dy`, `3 n_atom × 3 n_atom` float64 in hartree/bohr², `x = 3 A + k` in the xyz file's atom order, exactly symmetric |
//! | `hessian.json` | with `[hessian]`, after execute | `asymmetry` (the largest `\|H − Hᵀ\|` symmetrizing discards), `sum_rule` (the largest `\|Σ_A H[3 A + k][y]\|`), `cphf` (`sweeps`, the most a batch took, `passes`, its J/K passes, `residual`, the largest column's), `frequencies` (cm⁻¹, ascending, an imaginary one negative), `gradient_max_abs`, and under `[hessian] terms` `terms`: `one_electron`, `nuclear_repulsion`, `coulomb`, `exchange` and `response`, each `3 n_atom` rows |
//!
//! A step's products are its [`Report::write`], beside its `Output` in
//! its module, called from [`Run::write`] for each step of the plan after
//! an execute mode; a host copy a step writes exists only for the
//! calculation that writes it ([`host_copy`]).
//!
//! [`Run::table`]: crate::Run::table
//! [`StepTime`]: fb_core_gpu::flow::StepTime
//! [`ScopeTime`]: fb_core_gpu::flow::ScopeTime
//! [`StageTimes`]: crate::StageTimes
//! [`Report::write`]: crate::steps::Report::write
//! [`host_copy`]: crate::steps::host_copy

use std::path::Path;

use fb_core::error_handling::{Error, Status};
use fb_core_gpu::flow::ScopeTime;
use serde_json::{Value, json};

use crate::Run;
use crate::steps::reporters;

impl Run {
    /// Write the run's record into `dir`, and, after an execute mode, each
    /// step's products: the files of the module's table. `dir` is made if
    /// absent; a file already there is replaced.
    ///
    /// A dry budget writes the record alone:
    ///
    /// ```
    /// use fb_core_gpu::budget::Backing;
    /// use fb_steps::{Config, run};
    ///
    /// let data = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data"));
    /// let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n";
    /// let run = run(Config::parse(text, data).unwrap(), Backing::Dry).unwrap();
    /// let dir = std::env::temp_dir().join(format!("fb-steps-write-doc-{}", std::process::id()));
    /// run.write(&dir).unwrap();
    /// assert_eq!(std::fs::read_to_string(dir.join("budget.txt")).unwrap(), run.table);
    /// assert!(!dir.join("scf.json").exists());
    /// std::fs::remove_dir_all(&dir).unwrap();
    /// ```
    ///
    /// # Errors
    /// `Io`, naming the directory or the file that cannot be written.
    pub fn write(&self, dir: &Path) -> Status {
        std::fs::create_dir_all(dir).map_err(|e| {
            Error::io(format!(
                "cannot make the output directory '{}': {e}",
                dir.display()
            ))
        })?;
        write_text(&dir.join("budget.txt"), &self.table)?;
        write_json(&dir.join("timing.json"), &self.timing())?;
        if self.steps.is_empty() {
            return Ok(());
        }
        for step in reporters(&self.plan) {
            (step.write)(&self.plan, dir)?;
        }
        Ok(())
    }

    /// `timing.json`'s object.
    fn timing(&self) -> Value {
        let ns = |d: std::time::Duration| d.as_nanos();
        let steps: Vec<Value> = self
            .steps
            .iter()
            .map(|s| {
                json!({
                    "name": s.name,
                    "run": ns(s.run),
                    "sync": ns(s.sync),
                    "began": ns(s.began),
                    "ended": ns(s.ended),
                    "locks": s.locks.iter().map(|l| format!("{l:?}")).collect::<Vec<_>>(),
                    "waited": s.waited,
                    "held": ns(s.held),
                    "released": ns(s.released),
                    "scopes": scopes(&s.scopes, None),
                })
            })
            .collect();
        let mut timing = json!({
            "profile": if cfg!(debug_assertions) { "debug" } else { "release" },
            "setup": ns(self.setup),
            "budget": ns(self.budget),
            "execute": ns(self.execute),
            "steps": steps,
        });
        if !self.steps.is_empty() {
            for step in reporters(&self.plan) {
                (step.timing)(&self.plan, &mut timing);
            }
        }
        timing
    }
}

/// The rows of `rows` under `parent`, each with its own beneath it:
/// `timing.json`'s `scopes`.
fn scopes(rows: &[ScopeTime], parent: Option<usize>) -> Vec<Value> {
    rows.iter()
        .enumerate()
        .filter(|(_, r)| r.parent == parent)
        .map(|(i, r)| {
            let mut row = json!({
                "name": r.name,
                "level": r.level.as_str().to_ascii_lowercase(),
                "count": r.count,
                "total": r.total.as_nanos(),
                "scopes": scopes(rows, Some(i)),
            });
            if let Some(gpu) = r.gpu {
                row["gpu"] = json!(gpu);
            }
            row
        })
        .collect()
}

/// `value`, pretty-printed, to `path`; serde_json writes each double in its
/// shortest round-trip form.
pub(crate) fn write_json(path: &Path, value: &Value) -> Status {
    write_text(path, &format!("{value:#}\n"))
}

/// `text` to `path`, a failure an `Io` error naming it.
fn write_text(path: &Path, text: &str) -> Status {
    std::fs::write(path, text)
        .map_err(|e| Error::io(format!("cannot write '{}': {e}", path.display())))
}
