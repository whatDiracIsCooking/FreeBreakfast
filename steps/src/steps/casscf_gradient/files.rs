//! The file lists of `casscf_df_gradient` and `casscf_response` (each
//! step module's "Its files"), which their `Entry::files` return, the
//! latter's line, `casscf_df_gradient`'s `Output` and its accessors,
//! `casscf_response`'s accessors and the plan's count of roots, in a
//! module of their own beside the steps, which would pass their length's
//! cap with them.

use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::Error;
use fb_core_gpu::budget::{DeviceBuf, HeapSlab};
use fb_core_gpu::flow::Step;
use fb_mcscf::orbital_pairs::Pairs;
use serde::{Deserialize, Serialize};

use super::coupling::pair;
use super::response::{CasscfResponseOutput, CasscfResponseStep};
use crate::bus::{Config, Dims, Shared};
use crate::files::{File, HostArray, read_back};
use crate::steps::casscf::CasscfStep;
use crate::steps::gradient::sum::GradientStep;

/// The CASSCF gradient's two-electron pass and its one-electron densities
/// on the host (`docs/casscf_gradient.md`, "The gradient"), at the
/// functional of the root, `E_1(γ, Γ)`:
///
/// ```text
/// D = D_c + D_a      W = C sym(F) Cᵀ
/// Σ Γ_P,mn d(mn|P)/dR,   W_PQ = Wᴷ + Wᴶ
/// ```
///
/// the store and the Coulomb pairs [`fb_mcscf::gradient`]'s, its store
/// and partner, `n_aux × n_occ × n_occ` each, charged on the heap. Of a
/// state average's root I, the Lagrangian's: E_1 at (γ_I + γ_T, Γ_I +
/// Γ_T) plus the orbital response at the state average, the store and its
/// partner T^w `n_aux × n_occ × n_mo` each (`docs/casscf_gradient.md`,
/// "The state-averaged Lagrangian"). Of a coupling, the numerator's
/// functional, ω = 0 at the pair's symmetrized transition RDMs plus the
/// orbital response, and the CSF term's matrix Dᵀ − D read back
/// (`docs/casscf_gradient.md`, "The coupling").
pub struct CasscfDfGradientOutput {
    pub(super) three_center: HeapSlab<f64>,
    pub(super) w_pq: HeapSlab<f64>,
    /// D at `[0, n_ao²)`, W at `[n_ao², 2 n_ao²)`.
    pub(super) densities: HeapSlab<f64>,
    pub(super) store: HeapSlab<f64>,
    pub(super) partner: HeapSlab<f64>,
    /// The active space's strings on gpu0, α then β.
    pub(super) sets: (StringSet, StringSet),
    pub(super) strings: (DeviceStringSet, DeviceStringSet),
    /// [`EriManager::active_space`](fb_integrals::df_eri::EriManager::active_space)'s
    /// scratch, which it takes as a buffer.
    pub(super) work: DeviceBuf<u8>,
    /// Root I's one-hot weights: its RDMs', and a state average's mix;
    /// a coupling's zero correction u.
    pub(super) mix: HeapSlab<f64>,
    /// Of a coupling, Dᵀ − D, `n_ao × n_ao`; empty otherwise.
    pub(super) csf_matrix: HeapSlab<f64>,
}

impl CasscfDfGradientOutput {
    /// `Σ Γ_P,mn d(mn|P)/dR`, the pass's three-center term.
    #[must_use]
    pub fn three_center(&self) -> &[f64] {
        &self.three_center
    }

    /// W_PQ, `n_aux × n_aux`, which the metric's derivative contracts.
    #[must_use]
    pub fn w(&self) -> &[f64] {
        &self.w_pq
    }

    /// D, `n_ao × n_ao`, the one-electron density `D_c + D_a`.
    #[must_use]
    pub fn d(&self) -> &[f64] {
        &self.densities[..self.densities.len() / 2]
    }

    /// W, `n_ao × n_ao`, the energy-weighted density `C sym(F) Cᵀ`.
    #[must_use]
    pub fn energy_weighted(&self) -> &[f64] {
        &self.densities[self.densities.len() / 2..]
    }

    /// Of a coupling, the CSF term's matrix Dᵀ − D = C_a (γᵀ − γ) C_aᵀ at
    /// `trans_rdm1(I, J)`, `n_ao × n_ao` ([`fb_mcscf::nac::csf_matrix`]);
    /// empty otherwise.
    #[must_use]
    pub fn csf_matrix(&self) -> &[f64] {
        &self.csf_matrix
    }
}

impl CasscfResponseOutput {
    /// The true residual `‖H̃ z_o + b‖`, b the right-hand side: g_I, or a
    /// coupling's g^(IJ).
    #[must_use]
    pub fn residual(&self) -> f64 {
        self.residual
    }

    /// The products of H̃ the solve took, the true residual's among them.
    #[must_use]
    pub fn products(&self) -> usize {
        self.products
    }

    /// Θ_sr for the root pairs r < s in (r, s) order, zero for a pair at
    /// equal weights.
    #[must_use]
    pub fn theta(&self) -> &[f64] {
        &self.theta
    }

    /// z_o over the packed pairs and z_c, root r's from `r dim`, on gpu0.
    pub(super) fn z(&self) -> (&DeviceBuf<f64>, &DeviceBuf<f64>) {
        (&self.z_o, &self.z_c)
    }
}

/// `[gradient] root`, 0 by default.
pub(super) fn root(config: &Config) -> usize {
    config.options::<GradientStep>().root.unwrap_or(0)
}

/// `[casscf] nroots`: past one, the plan holds `casscf_response`.
pub(super) fn roots(shared: &Shared) -> usize {
    shared.options::<CasscfStep>().nroots
}

/// The three-center term's file, `n_atom × 3`.
const THREE_CENTER: &str = "casscf_three_center_gradient.npy";
/// W_PQ's file, `n_aux × n_aux`.
const METRIC_WEIGHT: &str = "casscf_metric_weight.npy";
/// D and W's file, `2 × n_ao × n_ao`.
const DENSITIES: &str = "casscf_densities.npy";
/// A coupling's CSF matrix's file, `n_ao × n_ao`.
const CSF_MATRIX: &str = "casscf_csf_matrix.npy";

/// `casscf_df_gradient`'s files: `casscf_three_center_gradient.npy`,
/// `casscf_metric_weight.npy`, `casscf_densities.npy` and of a coupling
/// `casscf_csf_matrix.npy` ([`df`](super::df)'s "Its files").
pub(super) fn df_files(config: &Config, dims: &Dims) -> Vec<File<CasscfDfGradientOutput>> {
    let (n, q) = (dims.n_ao, dims.eri.n_aux);
    let three_center: HostArray<CasscfDfGradientOutput> =
        (|out| &out.three_center, |out| &mut out.three_center);
    let w: HostArray<CasscfDfGradientOutput> = (|out| &out.w_pq, |out| &mut out.w_pq);
    let densities: HostArray<CasscfDfGradientOutput> =
        (|out| &out.densities, |out| &mut out.densities);
    let csf: HostArray<CasscfDfGradientOutput> = (|out| &out.csf_matrix, |out| &mut out.csf_matrix);
    let mut files = Vec::from([
        File::host(
            THREE_CENTER,
            Vec::from([dims.n_atom, 3]),
            true,
            three_center,
        ),
        File::host(METRIC_WEIGHT, Vec::from([q, q]), false, w),
        File::host(DENSITIES, Vec::from([n, n, 2]), false, densities),
    ]);
    if pair(config).is_some() {
        files.push(File::host(CSF_MATRIX, Vec::from([n, n]), false, csf));
    }
    files
}

/// `casscf_response.json`.
const RECORD: &str = "casscf_response.json";
/// z_o's file, over the packed pairs.
const Z_ORBITAL: &str = "casscf_z_orbital.npy";
/// z_c's file, `dim × nroots`.
const Z_CI: &str = "casscf_z_ci.npy";

/// `casscf_response.json`'s fields, every one a load's.
#[derive(Serialize, Deserialize)]
struct Record {
    residual: f64,
    products: usize,
    theta: Vec<f64>,
}

/// `casscf_response`'s files: `casscf_response.json`,
/// `casscf_z_orbital.npy` and `casscf_z_ci.npy`
/// ([`response`](super::response)'s "Its files").
pub(super) fn response_files(config: &Config, dims: &Dims) -> Vec<File<CasscfResponseOutput>> {
    let table = config.options::<CasscfStep>();
    let space = table.space(config, dims).ok();
    let (count, dim) = space.as_ref().map_or((0, 0), |s| {
        let pairs = Pairs::new(dims.n_ao, s.n_core, s.n_act).map_or(0, |p| p.count());
        let (na, nb) = s.electrons;
        let strings = |k| StringSet::new(s.n_act, k).map_or(0, |set| set.count());
        (pairs, strings(na) * strings(nb))
    });
    Vec::from([
        File::<CasscfResponseOutput>::record(
            RECORD,
            |out, _| {
                let record = Record {
                    residual: out.residual,
                    products: out.products,
                    theta: out.theta.to_vec(),
                };
                serde_json::to_value(record).expect("the record is plain numbers")
            },
            |out, _, value| {
                let r: Record = read_back::<CasscfResponseStep, _>(RECORD, value)?;
                if r.theta.len() != out.theta.len() {
                    return Err(Error::config(format!(
                        "[{}] load = true: '{RECORD}' holds {} rotations, not the {} of \
                         [casscf]'s roots",
                        CasscfResponseStep::NAME,
                        r.theta.len(),
                        out.theta.len()
                    )));
                }
                out.theta.copy_from_slice(&r.theta);
                (out.residual, out.products) = (r.residual, r.products);
                Ok(())
            },
        ),
        File::device(
            Z_ORBITAL,
            Vec::from([count]),
            |out| std::slice::from_ref(&out.z_o),
            |out| std::slice::from_mut(&mut out.z_o),
        ),
        File::device(
            Z_CI,
            Vec::from([dim, table.nroots]),
            |out| std::slice::from_ref(&out.z_c),
            |out| std::slice::from_mut(&mut out.z_c),
        ),
    ])
}

/// `casscf_response`'s line: the root or the coupling's pair, H̃'s
/// products and the true residual.
pub(super) fn response_lines(out: &CasscfResponseOutput, shared: &Shared) -> Vec<String> {
    let of = match pair(&shared.config) {
        Some((bra, ket)) => format!("the coupling <{bra}|d{ket}>'s"),
        None => format!("root {}'s", root(&shared.config)),
    };
    Vec::from([format!(
        "casscf_response: {of} Z-vector, {} products of the CI-relaxed Hessian, true residual \
         {:.2e}",
        out.products, out.residual
    )])
}
