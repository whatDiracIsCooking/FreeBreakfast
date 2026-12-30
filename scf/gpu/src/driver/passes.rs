//! The loop's work on gpu0 outside a turn's own, with its reads on the host.
//!
//! The guess's factor, an open shell's first spin densities, a turn's J/K
//! call by the caller's manager and its count, the turn's read, the
//! converged turn's publication and a load's one wait.

use std::cell::Cell;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceBuf, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{Pending, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{Density, JkSum};

use super::Tenants;
use crate::open::{Occupations, Pass, spin_densities};
use crate::turn::Turn;
use crate::{GPU0, OP_N};

/// The guess's factor keeps the eigenvalues of D above this fraction of
/// the largest: the C++ floor. The SAD density's
/// eigenvalues are its atoms' natural occupations, of order 1e-2 and up,
/// and round-off, under 1e-14 of the largest; the floor parts the two by
/// orders on either side, so the dropped eigenvalues are round-off and the
/// first pass's D is the guess's to round-off. Bounded however: at most
/// `n_ao` of them, each at most 1e-12 of the largest (2 for a closed-shell
/// atom), so at most `2e-12 n_ao` of the trace in all, 1.5e-9 at gly10,
/// a change in the first build's F and never in the converged energy,
/// which is the guess's fixed point to the loop's tolerance.
pub(super) const GUESS_FLOOR: f64 = 1e-12;

/// The guess's factor (the crate doc's "K from a factor"): gpu0's
/// eigensolve of the `guess`, its eigenvalues and flag read on the host
/// through `h_w` and `h_info`, which decide the rank, and the factor into
/// C. The rank, and `h_info` handed back.
///
/// # Errors
/// An enqueue's or the read's failure; `Numerical` for a failed
/// eigensolve or a guess with no positive eigenvalue.
pub(super) fn factor_guess<'p>(
    lp: &mut Tenants<'_>,
    held: &mut Held<'_>,
    guess: &DeviceBuf<f64>,
    h_w: PinnedScratch<'_, f64>,
    h_info: PinnedScratch<'p, i32>,
    n: usize,
) -> Result<(usize, PinnedScratch<'p, i32>)> {
    let gpu = held.gpu(GPU0);
    lp.guess_eigen(gpu, n, guess)?;
    let on = gpu.stream();
    let (read_w, read_info) = (
        on.download(h_w, &*lp.epsilon)?,
        on.download(h_info, &lp.info)?,
    );
    let (h_w, h_info) = turn_read!(read_w.join(read_info)?)?;
    if h_info[0] != 0 {
        return Err(Error::numerical(format!(
            "scf: the guess's syevd: info = {}",
            h_info[0]
        )));
    }
    // Ascending, so the kept eigenvalues are the last `rank`.
    let floor = GUESS_FLOOR * h_w.last().copied().unwrap_or(0.0).max(0.0);
    let rank = h_w.iter().filter(|&&w| w > floor).count();
    if rank == 0 {
        return Err(Error::numerical(
            "scf: the guess density has no positive eigenvalue",
        ));
    }
    let dropped: f64 = h_w[..n - rank].iter().map(|w| w.abs()).sum();
    log::info!(
        "scf: the guess's factor: rank {rank} of {n}, the dropped eigenvalues' |w| \
         summing to {dropped:.1e}"
    );
    lp.guess_factor(held.gpu(GPU0), n, rank, floor)?;
    Ok((rank, h_info))
}

/// An open shell's spin densities of the first build: the guess's split
/// evenly when the first pass is the guess's factor (`fresh`), or the
/// carried orbitals' at `n_alpha` and `n_beta` occupied; nothing for a
/// closed shell.
///
/// # Errors
/// An enqueue's failure.
pub(super) fn first_spin_densities(
    lp: &mut Tenants<'_>,
    held: &mut Held<'_>,
    fresh: bool,
    n: usize,
    n_alpha: usize,
    n_beta: usize,
) -> Status {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "layout's refusal of an n² past the i32"
    )]
    let ni = n as i32;
    let gpu = held.gpu(GPU0);
    let Some(o) = lp.open.as_mut() else {
        return Ok(());
    };
    if fresh {
        // The guess's D, copied into the carried density.
        gpu.geam(
            OP_N, OP_N, ni, ni, 0.5, &*lp.d, ni, 0.0, &*lp.d, ni, &mut o.da, ni,
        )?;
        gpu.stream().copy_device(&mut o.db, &o.da)
    } else {
        let occ = Occupations {
            n,
            alpha: n_alpha,
            beta: n_beta,
        };
        spin_densities(gpu, occ, &*lp.c, o, &mut *lp.d)
    }
}

/// What one J/K call of the loop is given.
#[derive(Clone, Copy)]
pub(super) struct JkCall {
    /// Which Fock matrices the pass forms.
    pub(super) pass: Pass,
    /// The columns of C a closed shell's or a spinless pass's factor is.
    pub(super) cols: usize,
    /// Whether the pass is fp32 ("Mixed precision").
    pub(super) fp32: bool,
}

/// The pinned spans the converged turn's products are read through.
pub(super) struct PublishedSpans {
    /// C's.
    pub(super) c: Span<f64>,
    /// ε's.
    pub(super) epsilon: Span<f64>,
    /// D's.
    pub(super) d: Span<f64>,
    /// The open block's flag's.
    pub(super) open_info: Span<i32>,
}

/// A turn's J/K call by the manager, into gpu0's J and K tenants the
/// two-electron part of each Fock matrix.
///
/// Each is formed on every GPU before
/// the fragments cross, so one matrix is reduced a Fock matrix: a closed
/// shell's `J - K/2` of C's first `cols` columns into J's tenant; an open
/// shell's `Fa - H` into J's tenant and `Fb - H` into K's, but after
/// [`Pass::Spinless`], whose two are one, in J's alone ([`Pass`] has
/// each), at `n` AOs and `n_alpha` and `n_beta` electrons. The pass is
/// `jk`'s, the caller's manager.
///
/// # Errors
/// The manager's failure.
pub(super) fn jk_pass<F>(
    jk: &mut F,
    held: &mut Held<'_>,
    lp: &mut Tenants<'_>,
    n: usize,
    n_alpha: usize,
    n_beta: usize,
    call: JkCall,
) -> Status
where
    F: FnMut(&mut Held<'_>, (&[Density<'_>], bool), &mut [JkSum<'_, '_>]) -> Status,
{
    let JkCall { pass, cols, fp32 } = call;
    let n2 = n * n;
    let open = n_alpha > n_beta;
    // Each sum's weights on each density's J and K: an open shell's spin
    // Fock matrices, each density a factor of `D = 2 C Cᵀ` and so twice
    // its spin's.
    let weights: &[(&[f64], &[f64])] = match pass {
        _ if !open => &[(&[1.0], &[-0.5])],
        Pass::Spinless => &[(&[1.0], &[-0.5])],
        Pass::Alpha => &[(&[0.5], &[-0.5]), (&[0.5], &[0.0])],
        Pass::Both => &[(&[0.5, 0.5], &[-0.5, 0.0]), (&[0.5, 0.5], &[0.0, -0.5])],
    };
    let densities = if open && pass == Pass::Both { 2 } else { 1 };
    let c = &*lp.c;
    // An open shell's two factors, its alpha's and its beta's, or one.
    let first = if densities == 2 { n_alpha } else { cols };
    let d = [
        Density::Occupied(part(c, 0, n * first), first),
        Density::Occupied(part(c, 0, n * n_beta), n_beta),
    ];
    let into = [part_mut(&mut lp.j, 0, n2), part_mut(&mut lp.k, 0, n2)];
    let mut sums: Vec<JkSum<'_, '_>> = weights
        .iter()
        .zip(into)
        .map(|(&(j, k), into)| JkSum { j, k, into })
        .collect();
    let d = &d[..densities];
    jk(held, (d, fp32), &mut sums)
}

/// The turn's read, after its last enqueue: gpu0's E and `‖e‖²`, the
/// DIIS solve's flag and the eigensolve's into their pinned tenants, the
/// three copies joined: one wait.
///
/// The tenants are handed back, in the parameters' order.
///
/// # Errors
/// An enqueue's or the read's failure; `Numerical` for a failed
/// eigensolve at `iteration`.
pub(super) fn read_turn<'p>(
    held: &mut Held<'_>,
    lp: &Tenants<'_>,
    h_scalars: PinnedScratch<'p, f64>,
    h_singular: PinnedScratch<'p, i32>,
    h_info: PinnedScratch<'p, i32>,
    iteration: usize,
) -> Result<(
    PinnedScratch<'p, f64>,
    PinnedScratch<'p, i32>,
    PinnedScratch<'p, i32>,
)> {
    let on = held.gpu(GPU0).stream();
    let (read_scalars, read_singular, read_info) = (
        on.download(h_scalars, &lp.scalars)?,
        on.download(h_singular, &lp.diis.singular)?,
        on.download(h_info, &lp.info)?,
    );
    let ((h_scalars, h_singular), h_info) =
        turn_read!(read_scalars.join(read_singular)?.join(read_info)?)?;
    if h_info[0] != 0 {
        return Err(Error::numerical(format!(
            "scf: syevd at iteration {iteration}: info = {}",
            h_info[0]
        )));
    }
    Ok((h_scalars, h_singular, h_info))
}

/// The converged turn's last work ([`Tenants::publish`]), then its read on
/// the host, after the step's last enqueue.
///
/// The solver flags come with the
/// orbitals they vouch for, every copy joined, one wait, into the pinned
/// tenants `published`; C,
/// ε and D into `hosts`, in that order.
///
/// # Errors
/// An enqueue's or the read's failure; `Numerical` for a failed
/// eigensolve.
pub(super) fn publish(
    held: &mut Held<'_>,
    lp: &mut Tenants<'_>,
    turn: &Turn,
    scratch: &Lease<'_>,
    published: PublishedSpans,
    h_info: PinnedScratch<'_, i32>,
    hosts: [&mut [f64]; 3],
) -> Status {
    let gpu = held.gpu(GPU0);
    lp.publish(gpu, turn)?;
    let r0 = &*lp;
    let PublishedSpans {
        c,
        epsilon,
        d,
        open_info,
    } = published;
    let on = gpu.stream();
    let (h_c, h_epsilon, h_d) = (
        on.download(scratch.pinned(GPU0, c), &*r0.c)?,
        on.download(scratch.pinned(GPU0, epsilon), &*r0.epsilon)?,
        on.download(scratch.pinned(GPU0, d), &*r0.d)?,
    );
    let read_info = on.download(h_info, &r0.info)?;
    let read_open = match r0.open.as_ref() {
        Some(o) => Some(on.download(scratch.pinned(GPU0, open_info), &o.info)?),
        None => None,
    };
    // The solver's flag, with the orbitals it vouches for, read
    // on the host after the step's last enqueue. Every copy
    // joined: one wait.
    let read = read_info.join(h_c)?.join(h_epsilon)?.join(h_d)?;
    let ((((h_info, h_c), h_epsilon), h_d), h_open) = match read_open {
        Some(r) => {
            let (read, open) = solver_flag!(read.join(r)?)?;
            (read, Some(open))
        }
        None => (solver_flag!(read)?, None),
    };
    if h_info[0] != 0 {
        return Err(Error::numerical(format!(
            "scf: the converged F's syevd: info = {}",
            h_info[0]
        )));
    }
    if let Some(h_open) = h_open.filter(|h| h[0] != 0) {
        return Err(Error::numerical(format!(
            "scf: the open block's syevd: info = {}",
            h_open[0]
        )));
    }
    let [c, epsilon, d] = hosts;
    c.copy_from_slice(&h_c);
    epsilon.copy_from_slice(&h_epsilon);
    d.copy_from_slice(&h_d);
    Ok(())
}

/// A load's one wait, after the step's last enqueue: its copies' joined
/// `Pending` synced; the host ends.
///
/// # Errors
/// The sync's failure.
pub(super) fn read_loaded<H>(read: Pending<'_, H, false>) -> Result<H> {
    #[expect(
        clippy::disallowed_methods,
        reason = "a loaded SCF reads its rebuilt D on the host after the step's last enqueue (docs/gpu_layer.md, \"The runtime\")"
    )]
    let host = read.sync();
    host
}
/// `jk`, each call counted into `passes`.
pub(super) fn counted<'c, F>(
    mut jk: F,
    passes: &'c Cell<usize>,
) -> impl FnMut(&mut Held<'_>, (&[Density<'_>], bool), &mut [JkSum<'_, '_>]) -> Status + 'c
where
    F: FnMut(&mut Held<'_>, (&[Density<'_>], bool), &mut [JkSum<'_, '_>]) -> Status + 'c,
{
    move |held, d, sums| {
        passes.set(passes.get() + 1);
        jk(held, d, sums)
    }
}
