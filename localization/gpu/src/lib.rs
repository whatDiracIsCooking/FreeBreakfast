//! `localization/gpu`: the orbital localization on gpu0's guard, over the
//! safe Pipek-Mezey launches of `fb-localization-sys`
//! (`docs/gpu_layer.md`, "Layering"), as `fb-integrals` is over
//! `fb-integrals-sys`. It knows nothing of a step: it takes the guard, the
//! caller's lease and the spans it laid out, device slices, the basis and
//! its own [`Options`], and allocates nothing.
//!
//! **The Pipek-Mezey block driver.** Over orthogonal `U` of one block of
//! orbitals `C_b` (`n_ao × m`), it maximizes
//!
//! ```text
//! L_p(U) = Σ_i Σ_A (Q^A_ii)^p
//! Q^A_ij = 1/2 Σ_{μ ∈ A} (C_μi W_μj + C_μj W_μi),   W = S C_b
//! ```
//!
//! the symmetrized Mulliken populations of atom A, or over a caller's
//! orthonormal functions' (the IAOs', `C_IAO`), `p = 2` Pipek and Mezey's
//! (J. Chem. Phys. 90, 4916 (1989)) or `p = 4` Knizia's IBO exponent
//! (J. Chem. Theory Comput. 9, 4834 (2013)). An atom owns its shells'
//! spherical functions as one range, in atom order. Turn 0 builds the
//! populations and `U = I`; each later turn is one sweep of the
//! round-robin tournament ([`fb_localization_sys::pm_sweep`]); every turn
//! enqueues `L`, `T = C_b U` and `G = Uᵀ diag(ε_b) U`, and reads them on
//! the host in one joined `Pending` (`docs/gpu_layer.md`, "The runtime").
//! The last turn's columns are stably sorted by `G_ii`, `⟨i|F|i⟩` where
//! `C_b` diagonalizes the Fock matrix within the block. The callers are
//! `fb-steps`' `localization` step and the DF-RHF Hessian's cross terms.
//! It ports `cpp-final:src/localization/pipek_mezey`'s driver: its sweep
//! loop and the IBOs' populations.
//!
//! **The intrinsic atomic orbitals** ([`iao`]): MINAO placed over the
//! molecule ([`iao::Minimal`]), the IAOs of the occupied orbitals and
//! their coefficients over them, whose populations the IBOs localize.
//!
//! **The IAO populations** ([`population`]): each atom's α and β
//! populations over the IAOs, its charge and its spin population, host
//! arithmetic over `C_IAO`.
//!
//! **The localized intrinsic valence virtual orbitals** ([`livvo`]): the
//! IAOs' span past the occupied columns, diagonalizing F there, localized
//! over the IAOs' populations at exponent 4, with each canonical virtual's
//! valence character and each LIVVO's populations by atom and l.
//!
//! **One crate, not a module of its sys crate** (`docs/testing.md`,
//! "Selection: the workspace graph is the selection graph"): it forbids
//! `unsafe`, which the sys crate's FFI needs.

#![forbid(unsafe_code)]

/// A solver's flag read: its download's `Pending` synced, after the
/// body's last enqueue (`docs/gpu_layer.md`, "The runtime").
macro_rules! solver_flag {
    ($e:expr) => {{
        #[expect(
            clippy::disallowed_methods,
            reason = "a body reading a solver's flag after its last enqueue (docs/gpu_layer.md, \"The runtime\")"
        )]
        let host = $e.sync();
        host
    }};
}

pub mod iao;
pub mod livvo;
pub mod population;

use contracts::requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, LEFT, OP_N, OP_T, RIGHT, blas_extent, part, part_mut,
};
use fb_core_gpu::turn_read;
use fb_localization_sys::{
    Angles, Carried, FB_PM_MAX_OCCUPIED, Offsets, Schedule, pm_functional, pm_populations,
    pm_schedule, pm_schedule_len, pm_sweep,
};

/// The GPU the driver runs on.
const GPU0: usize = 0;

/// What a block's loop is run with: the caller's table's keys, each
/// documented with its default on `fb_steps::LocalizationTable`.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// The power `p` of `L_p`: 2 or 4.
    pub exponent: i32,
    /// Sweeps before the loop fails with `MaxIterationsExceeded`.
    pub max_sweeps: usize,
    /// Converged when a sweep moves `L` by less than this.
    pub functional_tolerance: f64,
    /// A pair whose gain in `L` does not exceed this is left alone.
    pub rotation_gain_threshold: f64,
}

/// The blocks of C's columns, `[b0, b1)`: the doubly occupied
/// `[0, n_beta)`, left out when empty, then an open shell's singly
/// occupied `[n_beta, n_alpha)`.
pub fn blocks(n_beta: usize, n_alpha: usize) -> impl Iterator<Item = (usize, usize)> {
    [(0, n_beta), (n_beta, n_alpha)]
        .into_iter()
        .filter(|(b0, b1)| b1 > b0)
}

/// Refuse what the driver cannot localize at `n` AOs and `n_atom` atoms:
/// no occupied orbital (`n_alpha` 0), and a block of [`blocks`] past the
/// kernels' count or the BLAS's i32.
///
/// # Errors
/// `Unsupported` for either.
pub fn check_blocks(n: usize, n_atom: usize, (n_beta, n_alpha): (usize, usize)) -> Status {
    if n_alpha == 0 {
        return Err(Error::unsupported(
            "localization: no occupied orbital to localize",
        ));
    }
    let fits = |k: Option<usize>| k.is_some_and(|k| i32::try_from(k).is_ok());
    for (b0, b1) in blocks(n_beta, n_alpha) {
        let m = b1 - b0;
        if m > FB_PM_MAX_OCCUPIED as usize
            || !fits(n.checked_mul(m))
            || !fits(m.checked_mul(m).and_then(|m2| m2.checked_mul(n_atom)))
        {
            return Err(Error::unsupported(format!(
                "localization: a block of {m} occupied orbitals over {n} AOs and {n_atom} atoms, \
                 past the kernels' {FB_PM_MAX_OCCUPIED} or the i32 the products take"
            )));
        }
    }
    Ok(())
}

/// One block's layout at `n` AOs, `n_atom` atoms and width `m`, the
/// tenants [`localize_block`] carves.
///
/// They are the device scratch and its pinned
/// ends, after what `dev` and `pin` hold. `mem_budget` declares the
/// layouts' bytes, `compute` carves them.
pub struct BlockSpans {
    w: Span<f64>,
    pops: Span<f64>,
    pops_pong: Span<f64>,
    u: Span<f64>,
    u_pong: Span<f64>,
    cos: Span<f64>,
    sin: Span<f64>,
    partner: Span<i32>,
    offsets: Span<i32>,
    schedule: Span<i32>,
    v: Span<f64>,
    /// `L`, then G, `m × m`.
    scalars: Span<f64>,
    t: Span<f64>,
    h_offsets: Span<i32>,
    h_schedule: Span<i32>,
    h_scalars: Span<f64>,
    h_t: Span<f64>,
    h_order: Span<i32>,
}

/// What one block's loop measured.
pub struct BlockInfo {
    /// `L` before the first sweep.
    pub before: f64,
    /// `L` after the last.
    pub after: f64,
    /// The sweeps made.
    pub sweeps: usize,
}

/// The block's inputs as handed to [`localize_block`], each on gpu0: the
/// options, the overlap, C's block (`n × m`), its `m` orbital energies
/// and the block's place.
pub struct Block<'a, S, I> {
    /// The loop's options.
    pub options: &'a Options,
    /// The overlap S, `n × n`.
    pub s: &'a S,
    /// C's block, `n × m`.
    pub c: &'a I,
    /// Its `m` orbital energies.
    pub epsilon: &'a I,
    /// AOs.
    pub n: usize,
    /// The block's width.
    pub m: usize,
}

/// [`BlockSpans`], appended to `dev` and `pin`.
pub fn block_layout(
    dev: &mut Layout,
    pin: &mut Layout,
    n: usize,
    n_atom: usize,
    m: usize,
) -> BlockSpans {
    let (nm, m2, tensor) = (n * m, m * m, n_atom * m * m);
    BlockSpans {
        w: dev.span(nm),
        pops: dev.span(tensor),
        pops_pong: dev.span(tensor),
        u: dev.span(m2),
        u_pong: dev.span(m2),
        cos: dev.span(m),
        sin: dev.span(m),
        partner: dev.span(m),
        offsets: dev.span(n_atom + 1),
        schedule: dev.span(pm_schedule_len(m)),
        v: dev.span(m2),
        scalars: dev.span(1 + m2),
        t: dev.span(nm),
        h_offsets: pin.span(n_atom + 1),
        h_schedule: pin.span(pm_schedule_len(m)),
        h_scalars: pin.span(1 + m2),
        h_t: pin.span(nm),
        h_order: pin.span(m),
    }
}

/// Localize one block of C over Mulliken's populations in `basis`, and
/// write its sorted columns into `c_host` (`n × m`), and their `⟨i|F|i⟩`
/// into `energies` (`m`) where it is given.
///
/// The crate doc's loop, on
/// gpu0's guarded stream, its tenants `spans` ([`block_layout`]'s) carved
/// from `scratch`.
///
/// # Errors
/// An enqueue's or a copy's failure; `MaxIterationsExceeded` when
/// `max_sweeps` sweeps have not converged.
#[requires(
    le!(block.n * block.m, c_host.len()),
    "localize_block: c_host holds n × m"
)]
#[debug_requires(
    energies.as_ref().is_none_or(|e| e.len() >= block.m),
    "localize_block: energies holds m"
)]
#[requires(
    le!(block.n * block.m, block.c.len()),
    "localize_block: c holds n × m"
)]
#[requires(le!(block.m, block.epsilon.len()), "localize_block: epsilon holds m")]
pub fn localize_block<S, I>(
    gpu: &GpuResources,
    basis: &BasisSet,
    scratch: &Lease<'_>,
    spans: BlockSpans,
    block: &Block<'_, S, I>,
    c_host: &mut [f64],
    energies: Option<&mut [f64]>,
) -> Result<BlockInfo>
where
    S: DeviceSlice<f64>,
    I: DeviceSlice<f64>,
{
    let over: Option<(&I, &BasisSet)> = None;
    localize_over(gpu, basis, scratch, spans, block, over, c_host, energies)
}

/// [`localize_block`] over the populations of `over`'s `C_IAO` (`m_min ×
/// m`, a function per function of its basis, orthonormal) where it is
/// given, the IBOs, and over Mulliken's in `basis` where it is not.
///
/// # Errors
/// [`localize_block`]'s.
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[requires(le!(block.n * block.m, c_host.len()), "localize_over: c_host holds n × m")]
#[requires(le!(block.n * block.m, block.c.len()), "localize_over: c holds n × m")]
#[requires(le!(block.m, block.epsilon.len()), "localize_over: epsilon holds m")]
pub fn localize_over<S, I, D>(
    gpu: &GpuResources,
    basis: &BasisSet,
    scratch: &Lease<'_>,
    spans: BlockSpans,
    block: &Block<'_, S, I>,
    over: Option<(&D, &BasisSet)>,
    c_host: &mut [f64],
    energies: Option<&mut [f64]>,
) -> Result<BlockInfo>
where
    S: DeviceSlice<f64>,
    I: DeviceSlice<f64>,
    D: DeviceSlice<f64>,
{
    let (n, m, n_atom) = (block.n, block.m, basis.natoms() as usize);
    let (ni, mi) = (blas_extent("n", n)?, blas_extent("m", m)?);
    let dims = Dims {
        n,
        m,
        n_atom,
        ni,
        mi,
    };
    let dev = |span| scratch.device(GPU0, span);
    let mut on = Tenants {
        w: dev(spans.w),
        pops: dev(spans.pops),
        pops_pong: dev(spans.pops_pong),
        u: dev(spans.u),
        u_pong: dev(spans.u_pong),
        v: dev(spans.v),
        cos: dev(spans.cos),
        sin: dev(spans.sin),
        partner: scratch.device(GPU0, spans.partner),
        scalars: dev(spans.scalars),
        t: dev(spans.t),
    };
    let mut offsets_dev = scratch.device(GPU0, spans.offsets);

    let (basis, ld) = over.map_or((basis, n), |(_, b)| (b, b.nao_sphe() as usize));
    let mut h_offsets = scratch.pinned(GPU0, spans.h_offsets);
    atom_offsets(basis, n_atom, ld, &mut h_offsets)?;
    // Each `Pending` is dropped: its pinned end is a tenant of the lease,
    // carved until the lease drops after the wrapper's step-end sync.
    let (schedule, uploaded) = pm_schedule(
        gpu.stream(),
        m,
        scratch.pinned(GPU0, spans.h_schedule),
        scratch.device(GPU0, spans.schedule),
    )?;
    drop(uploaded);
    let offsets = Offsets {
        host: h_offsets,
        dev: &mut offsets_dev,
    };
    let c_iao = over.map(|(c_iao, _)| c_iao);
    populations(gpu, dims, block, c_iao, ld, offsets, &mut on)?;
    fb_recipes::identity(gpu, m, &mut on.u)?;

    let ends = HostEnds {
        scalars: scratch.pinned(GPU0, spans.h_scalars),
        t: scratch.pinned(GPU0, spans.h_t),
    };
    let (info, ends) = sweeps(gpu, dims, block, &schedule, &mut on, ends)?;

    let mut order = scratch.pinned(GPU0, spans.h_order);
    sorted_columns(dims, &mut order, &ends, c_host, energies);
    log::info!(
        "localization: converged in {} sweeps, L = {:.12} (from {:.12})",
        info.sweeps,
        info.after,
        info.before
    );
    Ok(info)
}

/// One block's extents: its AOs, its width and the atoms, and the two
/// the BLAS takes.
#[derive(Clone, Copy)]
struct Dims {
    n: usize,
    m: usize,
    n_atom: usize,
    ni: i32,
    mi: i32,
}

/// One block's device tenants, [`BlockSpans`]' carved from the lease.
struct Tenants<'l> {
    w: DeviceScratch<'l, f64>,
    pops: DeviceScratch<'l, f64>,
    pops_pong: DeviceScratch<'l, f64>,
    u: DeviceScratch<'l, f64>,
    u_pong: DeviceScratch<'l, f64>,
    v: DeviceScratch<'l, f64>,
    cos: DeviceScratch<'l, f64>,
    sin: DeviceScratch<'l, f64>,
    partner: DeviceScratch<'l, i32>,
    /// `L`, then G, `m × m`.
    scalars: DeviceScratch<'l, f64>,
    t: DeviceScratch<'l, f64>,
}

/// The pinned ends a turn's read lands in: `L` and G, and `T = C_b U`.
struct HostEnds<'l> {
    scalars: PinnedScratch<'l, f64>,
    t: PinnedScratch<'l, f64>,
}

/// The atoms' function offsets in the populations' `basis` into `offsets`:
/// atom A's start at its first shell's, the end at `ld`.
fn atom_offsets(basis: &BasisSet, n_atom: usize, ld: usize, offsets: &mut [i32]) -> Status {
    let n_shells = basis.nshells();
    let ld_i = blas_extent("ld", ld)?;
    for (a, o) in (0u32..).zip(offsets.iter_mut()) {
        let shell = if (a as usize) < n_atom {
            basis.atom_shell_offset(a)
        } else {
            n_shells
        };
        #[expect(
            clippy::cast_possible_wrap,
            reason = "an offset is at most ld, converted above"
        )]
        let offset = if shell < n_shells {
            basis.ao_offset_sphe(shell) as i32
        } else {
            ld_i
        };
        *o = offset;
    }
    Ok(())
}

/// The block's populations into `on.pops`: over `c_iao` at its leading
/// dimension `ld` where it is given, over Mulliken's `W = S C_b` where it
/// is not.
fn populations<S, I, D>(
    gpu: &GpuResources,
    dims: Dims,
    block: &Block<'_, S, I>,
    c_iao: Option<&D>,
    ld: usize,
    offsets: Offsets<'_, PinnedScratch<'_, i32>, DeviceScratch<'_, i32>>,
    on: &mut Tenants<'_>,
) -> Status
where
    S: DeviceSlice<f64>,
    I: DeviceSlice<f64>,
    D: DeviceSlice<f64>,
{
    let Dims { n, m, ni, mi, .. } = dims;
    if let Some(c_iao) = c_iao {
        // Over the orthonormal IAOs, C_IAO is its own W.
        let c_iao = part(c_iao, 0, ld * m);
        drop(pm_populations(
            gpu.stream(),
            m,
            ld,
            &c_iao,
            &c_iao,
            offsets,
            &mut on.pops,
        )?);
    } else {
        // W = S C_b.
        let c_b = part(block.c, 0, n * m);
        gpu.gemm(
            OP_N, OP_N, ni, mi, ni, 1.0, block.s, ni, &c_b, ni, 0.0, &mut on.w, ni,
        )?;
        drop(pm_populations(
            gpu.stream(),
            m,
            n,
            &c_b,
            &on.w,
            offsets,
            &mut on.pops,
        )?);
    }
    Ok(())
}

/// The block's sweeps until `L` moves by less than the tolerance, each
/// turn's `L`, `T = C_b U` and `G = Uᵀ diag(ε_b) U` read into `ends`,
/// which the last turn's read leaves filled.
///
/// # Errors
/// An enqueue's or a copy's failure; `MaxIterationsExceeded` when
/// `max_sweeps` sweeps have not converged.
fn sweeps<'l, S, I>(
    gpu: &GpuResources,
    dims: Dims,
    block: &Block<'_, S, I>,
    schedule: &Schedule<DeviceScratch<'_, i32>>,
    on: &mut Tenants<'_>,
    ends: HostEnds<'l>,
) -> Result<(BlockInfo, HostEnds<'l>)>
where
    S: DeviceSlice<f64>,
    I: DeviceSlice<f64>,
{
    let Dims {
        n,
        m,
        n_atom,
        ni,
        mi,
    } = dims;
    let options = block.options;
    let exponent = options.exponent;
    let (c_b, eps) = (part(block.c, 0, n * m), part(block.epsilon, 0, m));
    let (mut h_scalars, mut h_t) = (ends.scalars, ends.t);
    let (mut before, mut last, mut sweeps) = (0.0, 0.0, 0);
    loop {
        if sweeps > 0 {
            pm_sweep(
                gpu.stream(),
                exponent,
                n_atom,
                schedule,
                options.rotation_gain_threshold,
                Carried {
                    pops: &mut on.pops,
                    pops_pong: &mut on.pops_pong,
                    u: &mut on.u,
                    u_pong: &mut on.u_pong,
                },
                Angles {
                    cos: &mut on.cos,
                    sin: &mut on.sin,
                    partner: &mut on.partner,
                },
            )?;
        }
        // L, T = C_b U, and G = Uᵀ (diag(ε_b) U) behind L.
        pm_functional(
            gpu.stream(),
            exponent,
            n_atom,
            m,
            &on.pops,
            &mut part_mut(&mut on.scalars, 0, 1),
        )?;
        gpu.gemm(
            OP_N, OP_N, ni, mi, mi, 1.0, &c_b, ni, &on.u, mi, 0.0, &mut on.t, ni,
        )?;
        gpu.dgmm(LEFT, mi, mi, &on.u, mi, &eps, &mut on.v, mi)?;
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            mi,
            mi,
            1.0,
            &on.u,
            mi,
            &on.v,
            mi,
            0.0,
            &mut part_mut(&mut on.scalars, 1, m * m),
            mi,
        )?;
        // The turn's read, after its last enqueue: both copies joined, one
        // wait.
        let stream = gpu.stream();
        let (read_scalars, read_t) = (
            stream.download(h_scalars, &on.scalars)?,
            stream.download(h_t, &on.t)?,
        );
        (h_scalars, h_t) = turn_read!(read_scalars.join(read_t)?)?;
        let l = h_scalars[0];
        if sweeps == 0 {
            (before, last) = (l, l);
            if m < 2 {
                break;
            }
        } else {
            let change = (l - last).abs();
            last = l;
            log::debug!("localization: sweep {sweeps:3}  L = {l:.12}  dL = {change:.3e}");
            if change < options.functional_tolerance {
                break;
            }
            if sweeps == options.max_sweeps {
                return Err(Error::max_iterations_exceeded(format!(
                    "localization: L still moved {change:e} in sweep {sweeps}"
                )));
            }
        }
        sweeps += 1;
    }
    let info = BlockInfo {
        before,
        after: last,
        sweeps,
    };
    Ok((
        info,
        HostEnds {
            scalars: h_scalars,
            t: h_t,
        },
    ))
}

/// The last turn's columns of `ends.t`, stably sorted by `⟨i|F|i⟩ = G_ii`
/// through `order`, into `c_host`, and their keys into `energies` where it
/// is given.
fn sorted_columns(
    dims: Dims,
    order: &mut [i32],
    ends: &HostEnds<'_>,
    c_host: &mut [f64],
    mut energies: Option<&mut [f64]>,
) {
    let Dims { n, m, .. } = dims;
    for (j, o) in (0i32..).zip(order.iter_mut()) {
        *o = j;
    }
    #[expect(
        clippy::cast_sign_loss,
        reason = "the order's entries are the columns' indices, written above from 0"
    )]
    let column = |j: i32| j as usize;
    let key = |j: i32| ends.scalars[1 + column(j) * (m + 1)];
    order.sort_by(|&a, &b| key(a).total_cmp(&key(b)));
    for (j, &from) in order.iter().enumerate() {
        if let Some(energies) = energies.as_deref_mut() {
            energies[j] = key(from);
        }
        let from = column(from);
        c_host[j * n..(j + 1) * n].copy_from_slice(&ends.t[from * n..(from + 1) * n]);
    }
}

#[cfg(test)]
mod tests {
    use fb_core::error_handling::ErrorKind;

    use super::{FB_PM_MAX_OCCUPIED, blocks, check_blocks};

    /// A closed shell's one block, an open shell's two, and no empty one.
    #[test]
    fn the_blocks_are_the_doubly_and_singly_occupied_runs() {
        assert_eq!(blocks(5, 5).collect::<Vec<_>>(), [(0, 5)]);
        assert_eq!(blocks(4, 6).collect::<Vec<_>>(), [(0, 4), (4, 6)]);
        assert_eq!(blocks(0, 1).collect::<Vec<_>>(), [(0, 1)]);
    }

    /// No occupied orbital, and a block past the kernels' count or the
    /// products' i32, are refused `Unsupported`, naming the block; water's
    /// blocks are not.
    #[test]
    fn what_the_driver_cannot_localize_is_refused() {
        check_blocks(24, 3, (5, 5)).unwrap();
        let none = check_blocks(24, 3, (0, 0)).unwrap_err();
        assert_eq!(none.kind, ErrorKind::Unsupported);
        assert!(
            none.message.contains("no occupied orbital"),
            "{}",
            none.message
        );
        let wide = FB_PM_MAX_OCCUPIED as usize + 1;
        let past = check_blocks(2 * wide, 3, (wide, wide)).unwrap_err();
        assert_eq!(past.kind, ErrorKind::Unsupported);
        assert!(
            past.message.contains(&format!("a block of {wide}")),
            "{}",
            past.message
        );
        let long = check_blocks(1 << 31, 1, (2, 2)).unwrap_err();
        assert_eq!(long.kind, ErrorKind::Unsupported);
    }
}
