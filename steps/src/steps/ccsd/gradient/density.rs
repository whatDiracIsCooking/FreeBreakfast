//! The `ccsd_density` step (`docs/ccsd_gradient.md`, "The dressed
//! densities", "The generalized Fock matrix and the invariance", "The
//! Z-vector", "Steps"): the DF-CCSD gradient's unrelaxed densities after
//! `ccsd_lambda`, `fb-cc`'s density phase on every GPU at the converged
//! amplitudes and multipliers, the dress phase first for `B̃_vv`; then the
//! generalized Fock matrix `F^g` and the electronic energy of the
//! densities, and from `F^g − F^gᵀ` the Z-vector's right-hand side's
//! three-index part and the frozen-active block of the relaxation density. Its
//! body is `run.rs`, its cut `cut.rs`.
//!
//! **Its files** (`docs/step_files.md`, "Files"), off by default, written
//! from its `Output` by the generic write at the step's end and read into
//! it by the generic load in place of the phases: `ccsd_density.json`,
//! whose `electronic_energy`, `identity`, `asymmetry_occupied` and
//! `asymmetry_virtual` a load reads; `ccsd_density_d.npy` (D),
//! `ccsd_density_fock.npy` (`F^g`), both `n_mo × n_mo` in C order, `[p,
//! q]`; `ccsd_density_gamma3.npy` (Γ3, `n_aux × n_mo × n_mo` in C order,
//! `[Q, p, q]`); `ccsd_density_rhs.npy` (`−(F^g − F^gᵀ)_ai`, `n_vir ×
//! n_occ`) and `ccsd_density_x.npy` (`x_cj`, `n_frz × n_act`), both in
//! Fortran order.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Lease, LockId};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View, WriteScratch};

use super::CcsdLambdaStep;
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::ccsd::CcsdStep;
use crate::steps::ccsd::cut::{Cut, cut_of};
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::mo_store::MoStoreStep;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, GPU0, StepKind};

mod run;

use fb_cc::ccsd::density::{Phases, Work, layout_of, lens};

/// `ccsd_density.json`'s name.
const RECORD: &str = "ccsd_density.json";
/// The arrays' files.
const D_FILE: &str = "ccsd_density_d.npy";
const GAMMA3_FILE: &str = "ccsd_density_gamma3.npy";
const FOCK_FILE: &str = "ccsd_density_fock.npy";
const RHS_FILE: &str = "ccsd_density_rhs.npy";
const X_FILE: &str = "ccsd_density_x.npy";

/// The `ccsd_density` step: all-GPU, reading the SCF, its core
/// Hamiltonian, the MO store, the amplitudes and the multipliers.
#[derive(Clone, Copy)]
pub struct CcsdDensityStep;

/// Holds the DF-CCSD gradient's unrelaxed densities and what the response
/// reads of them.
///
/// The page is `docs/ccsd_gradient.md`, "The dressed densities", "The
/// generalized Fock matrix and the invariance", "The Z-vector". The orbitals
/// are frozen, active occupied, virtual, `n_occ = n_frz + n_act` and `n_mo =
/// n_occ + n_vir`, with c frozen, j active and i any occupied orbital, a
/// virtual:
///
/// ```text
/// E_el = Σ h D + ½ Σ Γ3 · B        F^g_pq = Σ_r h_pr D_rq + Σ_Qr B_Q,pr Γ3_Q,qr
/// ℓ³_ai = −(F^g − F^gᵀ)_ai         x_cj = −(F^g − F^gᵀ)_cj / (ε_c − ε_j)
/// ```
///
/// D and Γ3 are the total densities, the reference's part in them, PySCF's
/// normalisation, both symmetric; ℓ³ is the right-hand side's three-index
/// part, the response adding `−2 G(D^x)` of the frozen-active block x. The
/// three checks are reported: the energy identity, `E_el + E_nuc` less the
/// SCF's and the correlation energy, and the largest element of `F^g −
/// F^gᵀ` on the active-occupied and the virtual-virtual blocks, each zero
/// only at the right Λ.
pub struct CcsdDensityOutput {
    d: HeapBuf<f64>,
    g3: HeapBuf<f64>,
    fg: HeapBuf<f64>,
    x: HeapBuf<f64>,
    rhs: HeapBuf<f64>,
    energy: f64,
    identity: f64,
    asymmetry: (f64, f64),
    cut: Cut,
    phases: Phases,
    /// The phases' host buffers, charged here (`docs/ccsd_gradient.md`,
    /// "What it holds").
    work: Work,
}

impl CcsdDensityOutput {
    /// D, `n_mo × n_mo` row-major and symmetric; `tr D` is the electron
    /// count.
    #[must_use]
    pub fn d(&self) -> &[f64] {
        &self.d
    }

    /// Γ3, `n_aux × n_mo × n_mo` in aux rows, `Γ3_Q,pq` at `q + n_mo (p +
    /// n_mo Q)`, symmetric in p and q.
    #[must_use]
    pub fn gamma3(&self) -> &[f64] {
        &self.g3
    }

    /// `F^g`, `n_mo × n_mo` row-major, `F^g_pq` at `q + n_mo p`.
    #[must_use]
    pub fn fock(&self) -> &[f64] {
        &self.fg
    }

    /// The frozen-active block of the relaxation density, `x_cj`, `n_frz ×
    /// n_act` column-major, `x_cj` at `c + n_frz j`; empty with no frozen
    /// orbital.
    #[must_use]
    pub fn x(&self) -> &[f64] {
        &self.x
    }

    /// The right-hand side's three-index part, `−(F^g − F^gᵀ)_ai`, `n_vir ×
    /// n_occ` column-major over every occupied orbital, at `a + n_vir i`.
    #[must_use]
    pub fn rhs(&self) -> &[f64] {
        &self.rhs
    }

    /// The electronic energy of the densities, `Σ h D + ½ Σ Γ3 · B`.
    #[must_use]
    pub fn energy(&self) -> f64 {
        self.energy
    }

    /// The energy identity's miss: `E_el + E_nuc − (E_scf + E_corr)`.
    #[must_use]
    pub fn identity(&self) -> f64 {
        self.identity
    }

    /// The largest magnitude of `F^g − F^gᵀ` on the active-occupied block
    /// and on the virtual-virtual block.
    #[must_use]
    pub fn asymmetry(&self) -> (f64, f64) {
        self.asymmetry
    }

    /// The dress phase's aux batch, the density phase's ladder row block
    /// and aux batch, and whether the ladder's part holds `B̃_vv` whole: the
    /// cut `[ccsd] mem_per_gpu` chose.
    #[must_use]
    pub fn widths(&self) -> ([usize; 3], bool) {
        let p = &self.phases;
        (
            [p.dress.width(), p.density.width(), p.density.batch()],
            p.density.resident(),
        )
    }
}

impl Step<MainBus> for CcsdDensityStep {
    const NAME: &'static str = "ccsd_density";
    /// The ring stream each phase stages and lands its blocks on.
    const STREAMS: usize = 1;
    type Output = CcsdDensityOutput;
    type Reads = (
        ScfStep,
        CoreHamiltonianStep,
        MoStoreStep,
        CcsdStep,
        CcsdLambdaStep,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CcsdDensityOutput> {
        &bus.ccsd_density
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The dress and the density phases cut from `[ccsd] mem_per_gpu`
    /// beside `[t2, t1]` and `[λ2, λ1]`, the one limit every GPU is
    /// granted: on every GPU the two and the phases' one scratch, and their
    /// pinned ends; on gpu0 beside them `H C` and h; every GPU's lock; on
    /// the heap D, Γ3, `F^g`, x and ℓ³ and the phases' host buffers, the
    /// ladder's part of Γ̃3_vv, `n_aux n_vir²`, among them, refused past the
    /// host cap.
    ///
    /// # Errors
    /// `InvalidConfig` for a set `[ccsd] mem_per_gpu` under the step's
    /// least, naming both bytes; `Unsupported` past the 32-bit extents, and
    /// for Γ3 and the host buffers past the host cap, naming Γ3's bytes,
    /// the step's and the cap's; a load's missing or misshapen files,
    /// `InvalidConfig`.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CcsdDensityOutput> {
        let options = shared.options::<CcsdStep>();
        let cut = cut_of(shared)?;
        let least = Phases::least(&cut);
        let limit = options.grant(Phases::wide(&cut));
        if limit < least {
            return Err(Error::config(format!(
                "[ccsd] mem_per_gpu = {limit} is under the {least} bytes the ccsd_density step's \
                 amplitudes, multipliers and its phases' least take"
            )));
        }
        let phases = Phases::within(&cut, limit)
            .map_err(|e| Error::config(format!("[ccsd] mem_per_gpu = {limit}: {}", e.message)))?;
        let t = layout_of(&cut, &phases);
        for gpu in 0..budget.gpus() {
            let (device, pinned) = if gpu == GPU0 {
                (t.device.bytes(), t.pinned.bytes())
            } else {
                (t.device_common, t.pinned_common)
            };
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        budget.locks((0..budget.gpus()).map(LockId::Gpu));
        let lens = lens(&cut, &phases);
        let words = lens
            .iter()
            .fold(0_usize, |sum, len| sum.saturating_add(*len));
        let bytes = (words as u64).saturating_mul(8);
        if bytes > shared.host_cap {
            return Err(Error::unsupported(format!(
                "the ccsd_density step's Γ3, {} bytes, and its host buffers take {bytes} bytes of \
                 the host heap, past the host cap's {}",
                (lens[1] as u64).saturating_mul(8),
                shared.host_cap
            )));
        }
        let [d, g3, fg, x, rhs, oo, vo, ov, vv, shares, lad, fock, h] =
            lens.map(|l| budget.heap(l));
        Ok(CcsdDensityOutput {
            d,
            g3,
            fg,
            x,
            rhs,
            energy: 0.0,
            identity: 0.0,
            asymmetry: (0.0, 0.0),
            cut,
            phases,
            work: Work {
                oo,
                vo,
                ov,
                vv,
                shares,
                lad,
                fock,
                h,
            },
        })
    }

    /// The body (`run.rs`): h in the orbitals on gpu0; on every GPU the
    /// amplitudes and the multipliers up and the dress phase's batches,
    /// `B̃_vv` gathered on the host; the ladder's part of Γ̃3 by virtual row
    /// block; the densities by aux batch, D from gpu0; `F^g` and the energy
    /// by aux batch, their shares added on the host in batch order; then on
    /// the host ℓ³, x and the three checks. Each family's tasks are dealt
    /// `p mod n`, each slice of a result one task's, so the result is the
    /// same on any GPU count.
    ///
    /// # Errors
    /// A phase's, a copy's or a product's failure; `InvalidConfig` with no
    /// device.
    fn compute(
        out: &mut CcsdDensityOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        run::densities(out, view, held, streams, scratch)
    }

    fn load(
        out: &mut CcsdDensityOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &CcsdDensityOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `ccsd_density.json` and the five arrays (the module doc's "Its
/// files"). Its report: the cut, the electron count and the three checks.
impl Entry for CcsdDensityStep {
    type Options = crate::StepTable;
    const KIND: StepKind = StepKind::Intermediate;

    fn gauge(_: &Config) -> &'static [&'static str] {
        &[ScfStep::NAME]
    }

    fn files(config: &Config, dims: &Dims) -> Vec<File<CcsdDensityOutput>> {
        let f = config.options::<CcsdStep>().frozen(dims);
        let (n_occ, n, q) = (dims.n_beta, dims.n_ao, dims.eri.n_aux);
        let (o, v) = (n_occ.saturating_sub(f), n.saturating_sub(n_occ));
        let arrays: [(&str, Vec<usize>, bool, HostArray<CcsdDensityOutput>); 5] = [
            (
                D_FILE,
                Vec::from([n, n]),
                true,
                (|out| &out.d, |out| &mut out.d),
            ),
            (
                GAMMA3_FILE,
                Vec::from([q, n, n]),
                true,
                (|out| &out.g3, |out| &mut out.g3),
            ),
            (
                FOCK_FILE,
                Vec::from([n, n]),
                true,
                (|out| &out.fg, |out| &mut out.fg),
            ),
            (
                RHS_FILE,
                Vec::from([v, n_occ]),
                false,
                (|out| &out.rhs, |out| &mut out.rhs),
            ),
            (
                X_FILE,
                Vec::from([f, o]),
                false,
                (|out| &out.x, |out| &mut out.x),
            ),
        ];
        let mut files = Vec::from([File::<CcsdDensityOutput>::record(
            RECORD,
            |out, _| out.record(),
            |out, _, record| out.read(record),
        )]);
        files.extend(
            (arrays.into_iter()).map(|(name, shape, c, access)| File::host(name, shape, c, access)),
        );
        files
    }

    fn lines(out: &CcsdDensityOutput, _: &Shared) -> Vec<String> {
        let ([dress, width, batch], resident) = out.widths();
        Vec::from([
            format!(
                "ccsd_density: dress batches of {dress} aux rows, ladder rows of {width} \
                 virtuals (B_vv {}), density batches of {batch} aux rows",
                if resident { "resident" } else { "streamed" },
            ),
            format!(
                "ccsd_density: tr D = {:.12}, E_el = {:.12} hartree; identity {:.1e} Eh, max \
                 |F^g - F^gT| = {:.1e} (occupied), {:.1e} (virtual)",
                out.trace(),
                out.energy,
                out.identity,
                out.asymmetry.0,
                out.asymmetry.1
            ),
        ])
    }
}
