//! The closed-shell DF-MP2 energy after the SCF (`docs/mp2.md`, "Steps"),
//! one step to a file: `mp2_pairs` (`pairs.rs`) and `mp2` (`energy.rs`);
//! and the DF-MP2 gradient's steps after them ([`gradient`]).
//!
//! **Their files** (`docs/step_files.md`, "Files"), each step's one
//! declared list (`Entry::files`), written from its `Output` by the
//! generic write at the step's end when it writes, under a temporary name
//! then renamed, and read into the same `Output` by the generic load in
//! place of the work; each step's module lists its own, and the energy's
//! two are `mp2`'s:
//!
//! - `mp2` (on by default): `pair_energies.npy`, `n_occ × n_occ × 2` in
//!   Fortran order, and `mp2.json`, whose `opposite_spin_energy`,
//!   `same_spin_energy` and `scf_energy` a load reads; the rest is a report's,
//!   never read back. `mp2` alone writes and loads them, under
//!   `calculation = "mp2_gradient"` and `"mp2_hessian"` too, where it
//!   takes the pair energies from `mp2_density`'s walk ([`Energy`]).

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapSlab};
use fb_core_gpu::flow::Step;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::Entry;

mod energy;
pub mod gradient;
pub mod hessian;
pub mod multipoles;
pub mod options;
mod pairs;

pub use energy::{Mp2Output, Mp2Step};
pub use pairs::{Mp2PairsOutput, Mp2PairsStep};

/// The orbitals the MP2 steps take at `dims` under `[mp2]`: the frozen
/// ones, the active occupied ones and the virtuals, `(frozen, n_occ,
/// n_vir)`. Setup refused a frozen count that leaves no occupied orbital
/// and a basis with no virtual ([`Mp2Table`](crate::Mp2Table)); `None`
/// where the config does not ask for `[mp2]`.
pub(crate) fn orbitals(config: &Config, dims: &Dims) -> Option<(usize, usize, usize)> {
    if !config.requests::<Mp2Step>() {
        return None;
    }
    let frozen = config.options::<Mp2Step>().frozen(dims);
    Some((
        frozen,
        dims.n_beta.saturating_sub(frozen),
        dims.n_ao.saturating_sub(dims.n_beta),
    ))
}

/// [`orbitals`] of step `S`'s plan.
///
/// # Errors
/// `InvalidConfig` with no `[mp2]`.
fn orbitals_of<S: Step<MainBus>>(shared: &Shared) -> Result<(usize, usize, usize)> {
    orbitals(&shared.config, &shared.dims)
        .ok_or_else(|| Error::config(format!("the {} step runs with [mp2]", S::NAME)))
}

/// The fields `R` a load of step `S` reads of its record `file`, from the
/// record the generic load parsed.
///
/// # Errors
/// `InvalidConfig`, naming the step's table and the file, for a record
/// without them.
fn read_back<S: Entry, R: DeserializeOwned>(file: &str, record: Value) -> Result<R> {
    serde_json::from_value(record)
        .map_err(|e| Error::config(format!("[{}] load = true: '{file}': {e}", S::TABLE)))
}

/// The MP2 energy as a phase leaves it, one type for the two steps whose
/// walk sums it: `mp2`'s, and `mp2_density`'s, whose energy `mp2` takes
/// (`docs/mp2_gradient.md`, "Steps"). The pair energies on the heap,
/// their two sums, the SCF's energy and the frozen count, which `mp2`'s
/// files hold, and the energy's report lines.
pub(crate) struct Energy {
    pairs: HeapSlab<f64>,
    opposite_spin: f64,
    same_spin: f64,
    scf: f64,
    frozen: usize,
}

impl Energy {
    /// The pair energies charged on the heap, `n_occ × n_occ × 2` at
    /// `shared`'s orbitals, the sums zero until [`finish`](Energy::finish)
    /// or `mp2`'s load.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[mp2]`.
    pub(crate) fn budget<S: Step<MainBus>>(shared: &Shared, budget: &Budget<'_>) -> Result<Energy> {
        let (frozen, o, _) = orbitals_of::<S>(shared)?;
        Ok(Energy {
            pairs: budget.heap(2 * o * o),
            opposite_spin: 0.0,
            same_spin: 0.0,
            scf: 0.0,
            frozen,
        })
    }

    /// The pair energies a phase left gathered, `i ≥ j`, into the heap's
    /// buffer, where the caller wrote them: E_os and E_ss summed in the one
    /// order ([`fb_mp2::sum`]), the elements above the diagonal then
    /// filled, the pair energies being symmetric, and the SCF's energy
    /// `scf` beside them.
    pub(crate) fn finish(&mut self, scf: f64) {
        let o = self.n_occ();
        [self.opposite_spin, self.same_spin] = fb_mp2::sum(&self.pairs, o);
        for spin in [0, o * o] {
            for j in 0..o {
                for i in j + 1..o {
                    self.pairs[spin + j + o * i] = self.pairs[spin + i + o * j];
                }
            }
        }
        self.scf = scf;
    }

    /// The heap's buffer of the pair energies, for a phase's gather.
    pub(crate) fn pairs_mut(&mut self) -> &mut [f64] {
        &mut self.pairs
    }

    /// The active occupied orbitals, from the buffer's length.
    fn n_occ(&self) -> usize {
        (self.pairs.len() / 2).isqrt()
    }

    /// `mp2.json` at `shared`'s orbitals, the pair phase cut at
    /// `block_width` and `resident`: the energies, the SCS ones, the
    /// SCF's, and the orbitals and the blocks.
    fn record(&self, shared: &Shared, block_width: usize, resident: bool) -> Value {
        let (_, o, v) = orbitals(&shared.config, &shared.dims).unwrap_or_default();
        json!({
            "energy": self.energy(),
            "scf_energy": self.scf,
            "correlation_energy": self.correlation(),
            "opposite_spin_energy": self.opposite_spin,
            "same_spin_energy": self.same_spin,
            "scs_correlation_energy": self.scs_correlation(),
            "scs_energy": self.scf + self.scs_correlation(),
            "frozen_orbitals": self.frozen,
            "active_occupied_orbitals": o,
            "virtual_orbitals": v,
            "block_width": block_width,
            "resident": resident,
        })
    }

    /// The fields of `mp2.json` a load reads, from `record`: the two
    /// sums and the SCF's energy.
    ///
    /// # Errors
    /// `InvalidConfig` for a record without them.
    fn read(&mut self, record: Value) -> Status {
        let r: Record = read_back::<Mp2Step, _>(RECORD, record)?;
        (self.opposite_spin, self.same_spin, self.scf) =
            (r.opposite_spin_energy, r.same_spin_energy, r.scf_energy);
        Ok(())
    }

    /// The energies' two report lines, each opening with `name`.
    pub(crate) fn lines(&self, name: &str) -> [String; 2] {
        [
            format!(
                "{name}: E_os = {:.12}, E_ss = {:.12}, E_corr = {:.12} hartree",
                self.opposite_spin,
                self.same_spin,
                self.correlation()
            ),
            format!(
                "{name}: E = {:.12} hartree; SCS E_corr = {:.12}, E = {:.12}",
                self.energy(),
                self.scs_correlation(),
                self.scf + self.scs_correlation()
            ),
        ]
    }

    /// The pair energies, as [`Mp2Output::pair_energies`] says.
    pub(crate) fn pair_energies(&self) -> &[f64] {
        &self.pairs
    }

    /// E_os.
    pub(crate) fn opposite_spin(&self) -> f64 {
        self.opposite_spin
    }

    /// E_ss.
    pub(crate) fn same_spin(&self) -> f64 {
        self.same_spin
    }

    /// E_corr, `E_os + E_ss`.
    pub(crate) fn correlation(&self) -> f64 {
        self.opposite_spin + self.same_spin
    }

    /// Grimme's SCS correlation energy, `6/5 E_os + 1/3 E_ss`.
    pub(crate) fn scs_correlation(&self) -> f64 {
        1.2 * self.opposite_spin + self.same_spin / 3.0
    }

    /// The SCF's energy plus E_corr.
    pub(crate) fn energy(&self) -> f64 {
        self.scf + self.correlation()
    }

    /// The occupied orbitals left out of the correlation.
    pub(crate) fn frozen(&self) -> usize {
        self.frozen
    }
}

/// `mp2.json`'s name.
const RECORD: &str = "mp2.json";
/// The pair energies' file, `n_occ × n_occ × 2`.
const PAIRS_FILE: &str = "pair_energies.npy";

/// The fields of `mp2.json` a load reads: the `Output`'s scalars. Its
/// other fields are a report's, never read back.
#[derive(Deserialize)]
struct Record {
    opposite_spin_energy: f64,
    same_spin_energy: f64,
    scf_energy: f64,
}
