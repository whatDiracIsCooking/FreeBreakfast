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
use fb_core_gpu::budget::{Layout, Lease, Span};
use fb_core_gpu::device::{DeviceSlice, GpuResources, LEFT, OP_N, OP_T, RIGHT, part, part_mut};
use fb_core_gpu::turn_read;
use fb_localization_sys::{
    Angles, FB_PM_MAX_OCCUPIED, pm_functional, pm_populations, pm_schedule, pm_schedule_len,
    pm_sweep,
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

/// An extent as the `i32` BLAS and the kernels take.
pub(crate) fn dimension(n: usize) -> Result<i32> {
    i32::try_from(n).map_err(|_| Error::unsupported(format!("an extent of {n} is past an i32")))
}

/// [`localize_block`] over the populations of `over`'s `C_IAO` (`m_min ×
/// m`, a function per function of its basis, orthonormal) where it is
/// given, the IBOs, and over Mulliken's in `basis` where it is not.
#[expect(clippy::too_many_arguments, reason = "localize_block's, and the IAOs")]
#[requires(le!(block.n * block.m, c_host.len()), "localize_over: c_host holds n × m")]
#[requires(le!(block.n * block.m, block.c.len()), "localize_over: c holds n × m")]
#[requires(le!(block.m, block.epsilon.len()), "localize_over: epsilon holds m")]
#[expect(
    clippy::too_many_lines,
    reason = "one block's populations, sweeps, sort and rotation, over tenants each stage hands on"
)]
pub fn localize_over<S, I, D>(
    gpu: &GpuResources,
    basis: &BasisSet,
    scratch: &Lease<'_>,
    spans: BlockSpans,
    block: &Block<'_, S, I>,
    over: Option<(&D, &BasisSet)>,
    c_host: &mut [f64],
    mut energies: Option<&mut [f64]>,
) -> Result<BlockInfo>
where
    S: DeviceSlice<f64>,
    I: DeviceSlice<f64>,
    D: DeviceSlice<f64>,
{
    let (n, m, n_atom) = (block.n, block.m, basis.natoms() as usize);
    let options = block.options;
    let exponent = options.exponent;
    let (ni, mi) = (dimension(n)?, dimension(m)?);
    let dev = |span| scratch.device(GPU0, span);
    let (c_b, eps) = (part(block.c, 0, n * m), part(block.epsilon, 0, m));
    let (mut w, mut pops, mut pops_pong) = (dev(spans.w), dev(spans.pops), dev(spans.pops_pong));
    let (mut u, mut u_pong, mut v) = (dev(spans.u), dev(spans.u_pong), dev(spans.v));
    let (mut cos, mut sin) = (dev(spans.cos), dev(spans.sin));
    let mut partner = scratch.device(GPU0, spans.partner);
    let mut offsets_dev = scratch.device(GPU0, spans.offsets);
    let (mut scalars, mut t) = (dev(spans.scalars), dev(spans.t));

    // The atoms' function offsets in the populations' basis, straight into
    // their pinned end: atom A's start at its first shell's, the end at ld.
    let (basis, ld) = over.map_or((basis, n), |(_, b)| (b, b.nao_sphe() as usize));
    let mut h_offsets = scratch.pinned(GPU0, spans.h_offsets);
    let n_shells = basis.nshells();
    let ld_i = dimension(ld)?;
    for (a, o) in (0u32..).zip(h_offsets.iter_mut()) {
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
    // Each `Pending` is dropped: its pinned end is a tenant of the lease,
    // carved until the lease drops after the wrapper's step-end sync.
    let (schedule, uploaded) = pm_schedule(
        gpu.stream(),
        m,
        scratch.pinned(GPU0, spans.h_schedule),
        scratch.device(GPU0, spans.schedule),
    )?;
    drop(uploaded);
    let offsets = (h_offsets, &mut offsets_dev);
    if let Some((c_iao, _)) = over {
        // Over the orthonormal IAOs, C_IAO is its own W.
        let c_iao = part(c_iao, 0, ld * m);
        let (stream, (h, d)) = (gpu.stream(), offsets);
        drop(pm_populations(
            stream, m, ld, &c_iao, &c_iao, h, d, &mut pops,
        )?);
    } else {
        // W = S C_b.
        gpu.gemm(
            OP_N, OP_N, ni, mi, ni, 1.0, block.s, ni, &c_b, ni, 0.0, &mut w, ni,
        )?;
        let (stream, (h, d)) = (gpu.stream(), offsets);
        drop(pm_populations(stream, m, n, &c_b, &w, h, d, &mut pops)?);
    }
    fb_recipes::identity(gpu, m, &mut u)?;

    let (mut h_scalars, mut h_t) = (
        scratch.pinned(GPU0, spans.h_scalars),
        scratch.pinned(GPU0, spans.h_t),
    );
    let (mut before, mut last, mut sweeps) = (0.0, 0.0, 0);
    loop {
        if sweeps > 0 {
            pm_sweep(
                gpu.stream(),
                exponent,
                n_atom,
                &schedule,
                options.rotation_gain_threshold,
                (&mut pops, &mut pops_pong),
                (&mut u, &mut u_pong),
                Angles {
                    cos: &mut cos,
                    sin: &mut sin,
                    partner: &mut partner,
                },
            )?;
        }
        // L, T = C_b U, and G = Uᵀ (diag(ε_b) U) behind L.
        pm_functional(
            gpu.stream(),
            exponent,
            n_atom,
            m,
            &pops,
            &mut part_mut(&mut scalars, 0, 1),
        )?;
        gpu.gemm(
            OP_N, OP_N, ni, mi, mi, 1.0, &c_b, ni, &u, mi, 0.0, &mut t, ni,
        )?;
        gpu.dgmm(LEFT, mi, mi, &u, mi, &eps, &mut v, mi)?;
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            mi,
            mi,
            1.0,
            &u,
            mi,
            &v,
            mi,
            0.0,
            &mut part_mut(&mut scalars, 1, m * m),
            mi,
        )?;
        // The turn's read, after its last enqueue: both copies joined, one
        // wait.
        let on = gpu.stream();
        let (read_scalars, read_t) = (on.download(h_scalars, &scalars)?, on.download(h_t, &t)?);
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

    // The last turn's columns, stably sorted by ⟨i|F|i⟩ = G_ii.
    let mut order = scratch.pinned(GPU0, spans.h_order);
    for (j, o) in (0i32..).zip(order.iter_mut()) {
        *o = j;
    }
    #[expect(
        clippy::cast_sign_loss,
        reason = "the order's entries are the columns' indices, written above from 0"
    )]
    let column = |j: i32| j as usize;
    let key = |j: i32| h_scalars[1 + column(j) * (m + 1)];
    order.sort_by(|&a, &b| key(a).total_cmp(&key(b)));
    for (j, &from) in order.iter().enumerate() {
        if let Some(energies) = energies.as_deref_mut() {
            energies[j] = key(from);
        }
        let from = column(from);
        c_host[j * n..(j + 1) * n].copy_from_slice(&h_t[from * n..(from + 1) * n]);
    }
    log::info!("localization: converged in {sweeps} sweeps, L = {last:.12} (from {before:.12})");
    Ok(BlockInfo {
        before,
        after: last,
        sweeps,
    })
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
