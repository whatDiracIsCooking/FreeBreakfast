//! `[eri]`, the `eri` step's options ([`EriTable`]), beside the step,
//! in a module of its own since `eri.rs` is at its length's ceiling.

use fb_core::error_handling::{Error, Result};
use serde::Deserialize;

use crate::bus::{Config, Dims};
use crate::registry::{Entry, Table};
use crate::steps::eri::EriStep;
use crate::steps::metric::MetricStep;

/// `[eri]`.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EriTable {
    /// Which two-electron integrals the `eri` step builds
    /// (`docs/conventional_eri.md`, "Config"): absent, [`EriMode::Df`].
    #[serde(default)]
    pub mode: EriMode,
    /// The aux basis: `"acCD"`, that spelling alone, generated from the
    /// orbital basis in hand, compiled in or read from a path, for each
    /// element of the molecule; else a compiled-in name
    /// ([`fb_io::basis::is_builtin_aux_basis`]), passed on unchanged; else a
    /// BSE JSON path, relative to the config's directory. `"acCD"` is
    /// [`fb_stamps::accd::contracted_shells`] at its defaults, the generator
    /// of the compiled-in `*-acCD-6-6` sets, so a carried orbital set's is
    /// that set, shell for shell; each element's shells and functions are
    /// logged at `info`, and its l capped at
    /// [`fb_stamps::accd::MAX_L`], each element the cap binds on logged too.
    /// A file named `acCD` is reached as `./acCD`. Required by
    /// [`EriMode::Df`], which has no default for it, and refused beside
    /// [`EriMode::Conventional`], which fits nothing.
    pub aux_basis: Option<String>,
    /// Each GPU's ERI buffer and resident rows of B, bytes: the step limit
    /// the pair and aux batch widths are chosen within, and what it leaves
    /// beside them keeps that many rows of the GPU's share of B on it, up
    /// to all of them, which a J/K pass then reads with no host copy and
    /// no upload. Held for the calculation: later steps on the GPU do not
    /// get it. Under [`EriStep::least_mem_per_gpu`], the plan is refused.
    /// Absent, the batch widths are chosen within [`DEFAULT_MEM_PER_GPU`]
    /// and the GPU keeps every row of its share its device cap leaves once
    /// every step is budgeted (the budget table's `remainder` row), which
    /// refuses no plan.
    ///
    /// [`DEFAULT_MEM_PER_GPU`]: crate::DEFAULT_MEM_PER_GPU
    /// [`EriStep::least_mem_per_gpu`]: crate::EriStep::least_mem_per_gpu
    pub mem_per_gpu: Option<u64>,
    /// The depth of the build's ring and of a J/K pass's: 2, or 1.
    #[serde(default = "default_ring")]
    pub ring: usize,
    /// The Schwarz screen's threshold: a shell pair whose bound, the sum of
    /// its records' dressed Schwarz bounds, is under it is skipped in B's
    /// build, its columns left zero. At least 0, and 0 screens nothing.
    /// Default 1e-12.
    #[serde(default = "default_schwarz_threshold")]
    pub schwarz_threshold: f64,
    /// Whether the step keeps an fp32 copy of B for the calculation, beside
    /// B, for an fp32 J/K pass to read: each element B's cast to `f32` on the
    /// GPU in the build, once. Its rows are resident where B's are, so a
    /// resident row costs 12 bytes an element of the device instead of 8,
    /// and B's host copy is 1.5 times as large; `mem_per_gpu` and the
    /// device cap hold fewer rows. With it the SCF's first turns build J
    /// and K by the fp32 pass, until `[scf] fp32_until` or `[scf]
    /// max_fp32_iterations`, and the early sweeps of the DF-MP2 Z-vector
    /// and of the DF-RHF Hessian's CPHF on each of its products, the
    /// fitted passes, the MO store's and the explicit orbital Hessian's,
    /// which finish in fp64 from a restart. In the conventional mode it is an fp32 copy
    /// of each slab, `G` and, with an open shell, `X`, kept the same way:
    /// each streamed row cast as it lands, each resident one on the GPU.
    /// Default false: no copy, the plan as without the key, and an fp64
    /// SCF.
    #[serde(default)]
    pub fp32_copy: bool,
    /// Whether the `eri` step reads `b.npy` from the run's input instead
    /// of building B. Default false. With it, or with `write`, B's slab
    /// on the host is whole, charged all of B ([`EriManager`]'s "The
    /// whole slab").
    ///
    /// [`EriManager`]: crate::EriManager
    #[serde(default)]
    pub load: bool,
    /// Whether the `eri` step writes `b.npy` at its end; absent, the
    /// step's default, false ([`Config::writes`]).
    pub write: Option<bool>,
}

impl Default for EriTable {
    fn default() -> Self {
        EriTable {
            mode: EriMode::Df,
            aux_basis: None,
            mem_per_gpu: None,
            ring: default_ring(),
            schwarz_threshold: default_schwarz_threshold(),
            fp32_copy: false,
            load: false,
            write: None,
        }
    }
}

impl Table for EriTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Where the document wrote `[eri]`: refuse a `[metric]` load or
    /// write beside [`EriMode::Conventional`], whose metric holds nothing,
    /// an `aux_basis` beside [`EriMode::Conventional`] and none
    /// beside [`EriMode::Df`]; a ring of neither 1 nor 2, a threshold that
    /// is not a finite number at least 0; and in the density-fitted mode a
    /// `mem_per_gpu`, or unset its default, under
    /// [`EriStep::least_mem_per_gpu`] at `dims` (the conventional manager
    /// refuses its own least when the budget makes it).
    ///
    /// [`EriStep::least_mem_per_gpu`]: crate::EriStep::least_mem_per_gpu
    fn check(&self, config: &Config, dims: &Dims) -> Result<()> {
        if !config.written::<EriStep>() {
            return Ok(());
        }
        let at = config.tables.at(EriStep::TABLE).unwrap_or_default();
        // The conventional mode's `metric` holds nothing: no file to load
        // or write.
        if self.mode == EriMode::Conventional
            && (config.loads("metric") || config.options::<MetricStep>().write == Some(true))
        {
            return Err(Error::config(format!(
                "{at}: [metric] load or write beside [eri] mode = \"conventional\", whose \
                 metric holds nothing"
            )));
        }
        match (self.mode, &self.aux_basis) {
            (EriMode::Conventional, Some(aux)) => {
                return Err(Error::config(format!(
                    "{at}: [eri] aux_basis = \"{aux}\" beside mode = \"conventional\", which \
                     fits nothing"
                )));
            }
            (EriMode::Df, None) => {
                return Err(Error::config(format!(
                    "{at}: [eri] has no aux_basis, which the density-fitted mode needs and has \
                     no default for"
                )));
            }
            _ => {}
        }
        let depth = self.ring;
        if !(1..=2).contains(&depth) {
            return Err(Error::config(format!(
                "{at}: [eri] ring = {depth}, which is neither 1 nor 2"
            )));
        }
        let threshold = self.schwarz_threshold;
        if !(threshold >= 0.0 && threshold.is_finite()) {
            return Err(Error::config(format!(
                "{at}: [eri] schwarz_threshold = {threshold}, which is not a finite number at \
                 least 0"
            )));
        }
        let limit = self.mem_per_gpu.unwrap_or(crate::DEFAULT_MEM_PER_GPU);
        let needs = crate::EriStep::least_mem_per_gpu(dims, depth);
        if self.mode == EriMode::Df && needs > limit {
            return Err(Error::config(format!(
                "{at}: [eri] mem_per_gpu = {limit} holds no batch: the ring at a width of one \
                 pair and a J/K pass at one aux row need {needs} bytes"
            )));
        }
        Ok(())
    }
}

/// `[eri] mode`: which two-electron integrals the `eri` step builds, and
/// so which manager the SCF's J/K passes go through
/// ([`Eri`](crate::Eri)).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EriMode {
    /// `"df"`: the density-fitted B over `[eri] aux_basis`
    /// ([`EriManager`](crate::EriManager)).
    #[default]
    Df,
    /// `"conventional"`: the full four-index ERI, stored once as its slabs
    /// over AO pairs ([`ConventionalManager`](crate::ConventionalManager)),
    /// with no aux basis and no fitted derivatives: the gradient and the
    /// Hessian refuse it at planning.
    Conventional,
}

/// `[eri] ring`'s default.
fn default_ring() -> usize {
    2
}

/// `[eri] schwarz_threshold`'s default.
fn default_schwarz_threshold() -> f64 {
    1e-12
}
