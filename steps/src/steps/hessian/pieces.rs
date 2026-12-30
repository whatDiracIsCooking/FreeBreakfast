//! The pure pieces of the Hessian's steps that need no step: the cross
//! terms' localized orbitals (`df_hessian`'s, [`localize`]).

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceBuf, DeviceScratch, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{GpuResources, OP_N, OP_T, blas_extent, part};
use fb_core_gpu::turn_read;
use fb_localization::{Block, BlockSpans, localize_block};

use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::scf::ScfOutput;
use crate::steps::scf::localization::options::LocalizationTable;

/// gpu0's scratch for the cross terms' localized orbitals: the
/// localization's block ([`block_layout`] at `n_occ`), `C_loc` as it
/// leaves it and then `C_o U` (`n_ao × n_occ`), `W = S C_loc`, U
/// (`n_occ²`), and pinned, `C_loc`, W, U, U sorted, each orbital's
/// centroid and its place on the axis, and the order.
pub(crate) struct Localizing {
    pub(crate) block: BlockSpans,
    pub(crate) c: Span<f64>,
    pub(crate) w: Span<f64>,
    pub(crate) u: Span<f64>,
    pub(crate) h_c: Span<f64>,
    pub(crate) h_w: Span<f64>,
    pub(crate) h_u: Span<f64>,
    pub(crate) h_sorted: Span<f64>,
    pub(crate) h_centroids: Span<f64>,
    pub(crate) h_order: Span<i32>,
}

/// Each orbital's Mulliken centroid `Σ_A R_A Σ_{μ ∈ A} C_μi W_μi`, bohr,
/// into the head of `cent`, three an orbital.
fn mulliken_centroids(shared: &Shared, h_c: &[f64], h_w: &[f64], cent: &mut [f64]) {
    let (n, o) = (shared.dims.n_ao, shared.dims.n_beta);
    let basis = &shared.basis;
    let (n_shells, atoms) = (basis.nshells(), shared.molecule.atoms());
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Molecule::new refuses more atoms than an i32 counts"
    )]
    let start = |a: usize| {
        let shell = if a < atoms.len() {
            basis.atom_shell_offset(a as u32)
        } else {
            n_shells
        };
        if shell < n_shells {
            basis.ao_offset_sphe(shell) as usize
        } else {
            n
        }
    };
    cent.fill(0.0);
    for (a, atom) in atoms.iter().enumerate() {
        let r = [atom.position.x, atom.position.y, atom.position.z];
        for i in 0..o {
            let q: f64 = (start(a)..start(a + 1))
                .map(|m| h_c[m + n * i] * h_w[m + n * i])
                .sum();
            for k in 0..3 {
                cent[3 * i + k] += q * r[k];
            }
        }
    }
}

/// The principal axis of the `o` centroids at the head of `cent`, by
/// power iteration from the widest coordinate.
fn principal_axis(cent: &[f64], o: usize) -> [f64; 3] {
    let mean: [f64; 3] =
        std::array::from_fn(|k| (0..o).map(|i| cent[3 * i + k]).sum::<f64>() / o as f64);
    let mut cov = [[0.0; 3]; 3];
    for i in 0..o {
        for (k, row) in cov.iter_mut().enumerate() {
            for (l, v) in row.iter_mut().enumerate() {
                *v += (cent[3 * i + k] - mean[k]) * (cent[3 * i + l] - mean[l]);
            }
        }
    }
    // The principal axis by power iteration from the widest coordinate.
    let widest = (0..3)
        .max_by(|&a, &b| cov[a][a].total_cmp(&cov[b][b]))
        .unwrap_or(0);
    let mut axis = [0.0; 3];
    axis[widest] = 1.0;
    for _ in 0..200 {
        let next: [f64; 3] = std::array::from_fn(|k| (0..3).map(|l| cov[k][l] * axis[l]).sum());
        let norm = next.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm == 0.0 {
            break;
        }
        axis = next.map(|v| v / norm);
    }
    axis
}

/// The cross terms' localized orbitals on gpu0 (`docs/hessian.md`, "The
/// passes", item 2): the SCF's occupied C localized by Pipek-Mezey at
/// the localization's defaults but a looser stop (any orthogonal U is
/// exact, a closer one only drops more pairs), then `U = C_oᵀ S C_loc`
/// and `W = S C_loc` down; each orbital's Mulliken centroid `Σ_A R_A
/// Σ_{μ ∈ A} C_μi W_μi`, U's columns sorted by the centroids' place along
/// their principal axis into `h_sorted`, and that U up and `C_o U` into
/// `c`, the cross terms' factors.
///
/// # Errors
/// An enqueue's, a copy's or the localization's failure
/// (`MaxIterationsExceeded` past its sweeps).
pub(crate) fn localize<'l>(
    gpu: &GpuResources,
    shared: &Shared,
    scratch: &'l Lease<'_>,
    spans: Localizing,
    (scf, s): (&ScfOutput, &DeviceBuf<f64>),
) -> Result<(DeviceScratch<'l, f64>, PinnedScratch<'l, f64>)> {
    let dims = &shared.dims;
    let (n, o) = (dims.n_ao, dims.n_beta);
    let (ni, oi) = (blas_extent("n", n)?, blas_extent("o", o)?);
    let mut options = LocalizationTable::default().pm();
    (options.max_sweeps, options.functional_tolerance) = (1000, 1e-8);
    let mut h_c = scratch.pinned(GPU0, spans.h_c);
    localize_block(
        gpu,
        &shared.basis,
        scratch,
        spans.block,
        &Block {
            options: &options,
            s,
            c: &part(scf.c_device(), 0, n * o),
            epsilon: &part(scf.epsilon_device(), 0, o),
            n,
            m: o,
        },
        &mut h_c,
        None,
    )?;
    let (mut c, mut w, mut u) = (
        scratch.device(GPU0, spans.c),
        scratch.device(GPU0, spans.w),
        scratch.device(GPU0, spans.u),
    );
    let c_o = part(scf.c_device(), 0, n * o);
    let h_c = turn_read!(gpu.stream().upload(&mut c, h_c)?)?;
    gpu.gemm(OP_N, OP_N, ni, oi, ni, 1.0, s, ni, &c, ni, 0.0, &mut w, ni)?;
    gpu.gemm(
        OP_T, OP_N, oi, oi, ni, 1.0, &c_o, ni, &w, ni, 0.0, &mut u, oi,
    )?;
    let on = gpu.stream();
    let downs = on
        .download(scratch.pinned(GPU0, spans.h_w), &w)?
        .join(on.download(scratch.pinned(GPU0, spans.h_u), &u)?)?;
    let (h_w, h_u) = turn_read!(downs)?;

    // Each orbital's Mulliken centroid, bohr, then its place along the
    // centroids' principal axis.
    let mut cent = scratch.pinned(GPU0, spans.h_centroids);
    mulliken_centroids(shared, &h_c, &h_w, &mut cent);
    let axis = principal_axis(&cent, o);
    for i in 0..o {
        cent[3 * o + i] = (0..3).map(|k| cent[3 * i + k] * axis[k]).sum();
    }
    let mut order = scratch.pinned(GPU0, spans.h_order);
    for (j, v) in (0i32..).zip(order.iter_mut()) {
        *v = j;
    }
    #[expect(
        clippy::cast_sign_loss,
        reason = "the order's entries are the orbitals' indices, written above from 0"
    )]
    let place = |j: i32| j as usize;
    // Unstable, ties broken by the index: a stable sort's buffer would be
    // an allocation in the body.
    order.sort_unstable_by(|&a, &b| {
        (cent[3 * o + place(a)].total_cmp(&cent[3 * o + place(b)])).then(a.cmp(&b))
    });
    let mut sorted = scratch.pinned(GPU0, spans.h_sorted);
    for (j, &from) in order.iter().enumerate() {
        let from = place(from);
        sorted[o * j..o * (j + 1)].copy_from_slice(&h_u[o * from..o * (from + 1)]);
    }
    let sorted = turn_read!(gpu.stream().upload(&mut u, sorted)?)?;
    gpu.gemm(
        OP_N, OP_N, ni, oi, oi, 1.0, &c_o, ni, &u, oi, 0.0, &mut c, ni,
    )?;
    Ok((c, sorted))
}
