//! The state-averaged, spin-summed 1- and 2-RDM of a block of CI vectors at
//! given weights, on the device, in PySCF's `make_rdm12` convention
//! (`docs/casscf.md`, "Orbitals, pairs and conventions"). The port of
//! `cpp-final:src/ci/rdm`'s `rdm12`; its transition RDMs are not carried.
//!
//! ```text
//! γ_tu   = Σ_r w_r ⟨c_r| E_tu |c_r⟩
//! Γ_tuvw = Σ_r w_r ⟨c_r| E_tu E_vw − δ_uv E_tw |c_r⟩ = Σ_r w_r ⟨c_r| a†_t a†_v a_w a_u |c_r⟩
//! ```
//!
//! spin-summed, `E_tu = E^α_tu + E^β_tu`, Γ_pqrs = ⟨a†_p a†_r a_s a_q⟩ as
//! `make_rdm12` writes it. γ is `n × n` and Γ `n⁴`, both row-major,
//! Γ_tuvw at `((t n + u) n + v) n + w`; Γ_tuvw = Γ_wvut for real vectors,
//! so that is also the column-major index `docs/casscf.md` gives.
//!
//! **A resolution of the identity over the determinants.**
//! `⟨c|E_tu E_vw|c⟩ = Σ_K D_K[tu] D_K[wv]` with the one-replacement
//! intermediate `D_K[pq] = ⟨c|E_pq|K⟩`, since for c real
//! `⟨K|E_vw|c⟩ = ⟨c|E_wv|K⟩`. D is gathered over each determinant's own
//! lists, one thread a determinant, `a†_p a_q |K⟩ = s |J⟩` being
//! `⟨J|E_pq|K⟩ = s`, into a `count × n²` column-major block a chunk of
//! determinants, column `p n + q`. Then per chunk and root
//! `M += w_r Dᵀ D`, a syrk's lower triangle, and `γ += w_r Dᵀ c_r`, a
//! gemv; and one kernel writes `Γ_tuvw = M(tu, wv) − δ_uv γ_tw`. A thread
//! owns its row and nothing is atomic, so a run's result does not depend on
//! scheduling. The cost is `O(Σ_r dim n⁴)`, in the syrks.
//!
//! **Its own gather, not the sigma's.** [`crate::sigma`]'s D is packed over
//! the pairs `v ≥ w` as `D_vw + D_wv`, all σ and γ need, but Γ's q and v are
//! not symmetric in a Fock's `Σ (pv|wx) Γ_qvwx`, so this one writes every
//! ordered pair.
//!
//! **[`Layout::Symmetric`] halves the gather and the syrk.** For a vector
//! symmetric under the swap of the two strings, over one set for both
//! spins, the spin-summed `E_tu` commutes with the swap, so `D_K` is `D` of
//! K's mirror, and a sum over every K is a sum over the triangle with
//! weight 2 off its diagonal: the gather walks the triangle's rows alone,
//! each off-diagonal one scaled by √2, so the syrk gives M exactly, and the
//! packed c's own √2 completes γ's product.
//!
//! **Scratch** is M, `n⁴`, and one chunk of D, at most 64 MiB of rows of
//! `n²` ([`scratch_len`]): the caller's step scratch, which does not grow
//! with the roots. It reads only the replacement lists, so it takes the two
//! [`DeviceStringSet`]s and no integrals.

#![forbid(unsafe_code)]

use contracts::debug_requires;
use fb_core::error_handling::Status;
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, part, part_mut, split_at_mut, wwr_blas_fill_mode,
    wwr_blas_operation,
};

use crate::launch::rdm as launch;
use crate::launch::sigma::rows;
use crate::sigma::{CHUNK_BYTES, Layout};
use crate::strings::DeviceStringSet;

/// The rows of D one chunk holds over n orbitals and vectors of `rows`.
fn chunk(n: usize, rows: usize) -> usize {
    (CHUNK_BYTES / (size_of::<f64>() * n * n)).clamp(1, rows.max(1))
}

/// The doubles of step scratch [`rdm12`] takes over `n` orbitals and
/// vectors of `rows`, `Sigma::dim` in the call's layout: M, `n⁴`, and one
/// chunk of D, at most 64 MiB.
#[must_use]
pub fn scratch_len(n: usize, rows: usize) -> usize {
    n.pow(4) + chunk(n.max(1), rows) * n * n
}

/// γ into `gamma` and Γ into `gamma2` of the `weights.len()` vectors of
/// `vectors`, each `rows` long in `layout` and side by side, root r at
/// `[r rows, (r + 1) rows)`, at `weights`, on `gpu`'s stream with its BLAS
/// (the module's conventions): per root of nonzero weight and chunk, the
/// library's [`fb_ci_rdm_gather_d`](crate::fb_ci_rdm_gather_d), the syrk
/// and the gemv, then [`fb_ci_rdm_assemble`](crate::fb_ci_rdm_assemble).
/// A single state is `weights = [1.0]`; for γ and Γ to be RDMs the vectors
/// are unit ones. [`Layout::Symmetric`] takes packed vectors symmetric
/// under the swap of the two strings, as every state of even S is.
///
/// # Errors
/// The failure of an enqueue, a launch, the syrk or the gemv.
#[debug_requires(
    eq!(alpha.n_orbitals(), beta.n_orbitals()) && le!(1, alpha.n_orbitals()),
    "the sets span the same orbitals"
)]
#[debug_requires(
    layout == Layout::Full || alpha.strings().len() == beta.strings().len(),
    "the symmetric layout is over one set for both spins"
)]
#[debug_requires(
    !weights.is_empty() && weights.iter().all(|w| *w >= 0.0)
        && (weights.iter().sum::<f64>() - 1.0).abs() <= 1e-12,
    "the weights are an average: non-negative, summing to 1"
)]
#[debug_requires(
    eq!(vectors.len(), weights.len() * rows(layout == Layout::Symmetric, alpha, beta)),
    "a vector a weight"
)]
#[debug_requires(
    eq!(gamma.len(), alpha.n_orbitals().pow(2)) && eq!(gamma2.len(), alpha.n_orbitals().pow(4)),
    "gamma is n² and gamma2 n⁴"
)]
#[debug_requires(
    le!(scratch_len(alpha.n_orbitals(), rows(layout == Layout::Symmetric, alpha, beta)), scratch.len()),
    "the scratch holds M and D"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the two sets, the vectors and their weights, the two outputs and the scratch"
)]
pub fn rdm12(
    gpu: &GpuResources,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    layout: Layout,
    weights: &[f64],
    vectors: &impl DeviceSlice<f64>,
    gamma: &mut impl DeviceSliceMut<f64>,
    gamma2: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    const LOWER: wwr_blas_fill_mode = wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER;
    const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
    let symmetric = layout == Layout::Symmetric;
    let n = alpha.n_orbitals();
    let nn = n * n;
    let rows = rows(symmetric, alpha, beta);
    let chunk = chunk(n, rows);
    let (mut m, mut d) = split_at_mut(scratch, nn * nn);
    gpu.stream().zero(&mut m)?;
    gpu.stream().zero(gamma)?;
    for (r, &w) in weights.iter().enumerate() {
        if w == 0.0 {
            continue;
        }
        let c = part(vectors, r * rows, rows);
        for begin in (0..rows).step_by(chunk) {
            let count = chunk.min(rows - begin);
            let mut dc = part_mut(&mut d, 0, count * nn);
            gpu.stream().zero(&mut dc)?;
            launch::gather_d(
                gpu,
                n,
                (alpha, beta),
                symmetric,
                (begin, count),
                &c,
                &mut dc,
            )?;
            // A chunk is at most 64 MiB of n² doubles, and n² is at most
            // 4096: both fit the BLAS's i32.
            gpu.syrk(
                LOWER,
                OP_T,
                nn as i32,
                count as i32,
                w,
                &dc,
                count as i32,
                1.0,
                &mut m,
                nn as i32,
            )?;
            gpu.gemv(
                OP_T,
                count as i32,
                nn as i32,
                w,
                &dc,
                count as i32,
                &part(&c, begin, count),
                1.0,
                gamma,
            )?;
        }
    }
    launch::assemble(gpu, n, &m, &*gamma, gamma2)
}
