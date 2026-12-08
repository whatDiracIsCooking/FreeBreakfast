//! The pure pieces of the Hessian's steps that need no step: the cross
//! terms' localized orbitals (`df_hessian`'s, [`localize`]) and the
//! field's orbital response (`hessian_response`'s, [`field_rotations`],
//! [`field_frozen_active`]).

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceBuf, DeviceScratch, HeapSlab, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{GpuResources, part};
use fb_core_gpu::turn_read;

use crate::bus::Shared;
use crate::steps::scf::ScfOutput;
use crate::steps::scf::localization::options::LocalizationTable;
use crate::steps::scf::localization::{Block, BlockLayout, localize_block};
use crate::steps::{GPU0, OP_N, OP_T};

/// gpu0's scratch for the cross terms' localized orbitals: the
/// localization's block ([`block_layout`] at `n_occ`), `C_loc` as it
/// leaves it and then `C_o U` (`n_ao × n_occ`), `W = S C_loc`, U
/// (`n_occ²`), and pinned, `C_loc`, W, U, U sorted, each orbital's
/// centroid and its place on the axis, and the order.
pub(crate) struct Localizing {
    pub(crate) block: BlockLayout,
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
#[allow(clippy::too_many_lines, reason = "the localization, step for step")]
pub(crate) fn localize<'l>(
    gpu: &mut GpuResources,
    shared: &Shared,
    scratch: &'l Lease<'_>,
    spans: Localizing,
    (scf, s): (&ScfOutput, &DeviceBuf<f64>),
) -> Result<(DeviceScratch<'l, f64>, PinnedScratch<'l, f64>)> {
    let dims = &shared.dims;
    let (n, o) = (dims.n_ao, dims.n_beta);
    // In range: the localization's check and the ERI's sizing hold n o and
    // o² within i32.
    let (ni, oi) = (n as i32, o as i32);
    let mut options = LocalizationTable::default();
    (options.max_sweeps, options.functional_tolerance) = (1000, 1e-8);
    let mut staged = scratch.pinned(GPU0, spans.block.h_input);
    staged[..n * o].copy_from_slice(&scf.c()[..n * o]);
    staged[n * o..].copy_from_slice(&scf.epsilon()[..o]);
    let mut input = scratch.device(GPU0, spans.block.input);
    drop(gpu.stream().upload(&mut input, staged)?);
    let mut h_c = scratch.pinned(GPU0, spans.h_c);
    localize_block(
        gpu,
        shared,
        scratch,
        spans.block.spans,
        &Block {
            options: &options,
            s,
            input: &input,
            n,
            m: o,
        },
        &mut h_c,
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
    let basis = &shared.basis;
    let (n_shells, atoms) = (basis.nshells(), shared.molecule.atoms());
    let start = |a: usize| {
        // In range: a is at most n_atom, a u32.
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
    for i in 0..o {
        cent[3 * o + i] = (0..3).map(|k| cent[3 * i + k] * axis[k]).sum();
    }
    let mut order = scratch.pinned(GPU0, spans.h_order);
    for (j, v) in order.iter_mut().enumerate() {
        // In range: j < n_occ, within i32.
        *v = j as i32;
    }
    // Unstable, ties broken by the index: a stable sort's buffer would be
    // an allocation in `run`.
    order.sort_unstable_by(|&a, &b| {
        (cent[3 * o + a as usize].total_cmp(&cent[3 * o + b as usize])).then(a.cmp(&b))
    });
    let mut sorted = scratch.pinned(GPU0, spans.h_sorted);
    for (j, &from) in order.iter().enumerate() {
        let from = from as usize;
        sorted[o * j..o * (j + 1)].copy_from_slice(&h_u[o * from..o * (from + 1)]);
    }
    let sorted = turn_read!(gpu.stream().upload(&mut u, sorted)?)?;
    gpu.gemm(
        OP_N, OP_N, ni, oi, oi, 1.0, &c_o, ni, &u, oi, 0.0, &mut c, ni,
    )?;
    Ok((c, sorted))
}

/// U^F of the field's columns into `u`, `n_ao²` a component, from the
/// dipole's solutions `z`, `n_vir n_occ` each, at `(n_ao, n_occ)`:
/// `U^F_ai = −Z^c_ai`, `U^F_ia = Z^c_ai` (`−U^F_voᵀ − S^[F]`, `S^[F] = 0`),
/// zero elsewhere, the frozen-active block left to
/// [`field_frozen_active`].
pub(crate) fn field_rotations(u: &mut [f64], z: &[f64], (n, o): (usize, usize)) {
    let v = n - o;
    u.fill(0.0);
    for (u, z) in u.chunks_exact_mut(n * n).zip(z.chunks_exact(v * o)) {
        for i in 0..o {
            for a in 0..v {
                let zai = z[a + v * i];
                u[(o + a) + n * i] = -zai;
                u[i + n * (o + a)] = zai;
            }
        }
    }
}

/// The frozen-active block of the field's U^F into `field`'s first
/// stack, from its second and third, `μ_c` and G(D^F), and the orbital
/// energies, at `(n_ao, n_occ, n_frozen)`: `U^F_kj = (μ_kj + G_kj) / (ε_j
/// − ε_k)` and `U^F_jk = −U^F_kj` for each frozen k and active occupied
/// j, the stacks' formula at `S^[F] = 0`.
pub(crate) fn field_frozen_active(
    [u, mu, g]: &mut [HeapSlab<f64>; 3],
    eps: &[f64],
    (n, o, nf): (usize, usize, usize),
) {
    let n2 = n * n;
    for (c, u) in u.chunks_exact_mut(n2).enumerate() {
        let (mu, g) = (&mu[c * n2..][..n2], &g[c * n2..][..n2]);
        for j in nf..o {
            for k in 0..nf {
                let at = k + n * j;
                let ukj = (mu[at] + g[at]) / (eps[j] - eps[k]);
                u[at] = ukj;
                u[j + n * k] = -ukj;
            }
        }
    }
}
