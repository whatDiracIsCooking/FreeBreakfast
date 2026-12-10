//! The core and the virtual orbitals canonicalized over a given MO-basis
//! Fock F on a GPU: the port of `cpp-final:src/pipeline/casscf`'s
//! `canonicalize_core_virtual` and `canonicalize_block`, which took a
//! caller's Fock too. Each of the two spaces' columns of C is rotated to
//! the eigenvectors of F's block over it, by ascending eigenvalue, one
//! `syevd` a space; the active orbitals are left as they are, so a CI over
//! them, its RDMs and its energy stay. The rotation is
//!
//! ```text
//! R = diag(V_core, 1_act, V_virt),   C ← C R,   Rᵀ F R = diag(ε_core) ⊕ F_act,act ⊕ diag(ε_virt),
//! ```
//!
//! R returned whole, so a caller moves another matrix over the same
//! orbitals into them, `Rᵀ F^I R`. The CASSCF loop calls it over its
//! state-averaged F^I + F^A at the solution
//! ([`crate::solve::Tenants::canonicalize`]); a perturbation theory over a
//! root calls it over that root's own Fock.
//!
//! **Its error**: `syevd`'s backward error, `k ε ‖F_kk‖` in a block of
//! order k, so R is orthogonal and `Rᵀ F R` diagonal in the two blocks to
//! a few k ε relative to F; the active block of R is the identity exactly.

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Pending, part, part_mut, split_at_mut,
    syevd_lwork,
};
use fb_core_gpu::turn_read;
use std::ops::DerefMut;

use crate::OP_N;

/// The device scratch [`canonicalize`] takes at `n_ao` AOs over `n_mo`
/// orbitals of which `n_core` core and `n_act` active, in elements: the
/// eigenvalues (`n_mo`), the larger space's block and its eigenvectors
/// (`k²`), C's columns of it rotated (`n_ao k`), and `syevd`'s work at the
/// two spaces' orders, which `lwork` gives (a guard's `syevd_lwork` in a
/// body, the budget's in `mem_budget`).
///
/// # Errors
/// `lwork`'s refusal.
#[debug_requires(le!(n_core + n_act, n_mo), "the core and the active space are orbitals")]
pub fn scratch_len(
    n_ao: usize,
    (n_mo, n_core, n_act): (usize, usize, usize),
    lwork: impl FnMut(usize) -> Result<usize>,
) -> Result<usize> {
    let n_virt = n_mo - n_core - n_act;
    let k = n_core.max(n_virt);
    let blocks = [n_core, n_virt].into_iter().filter(|&k| k > 0);
    Ok(n_mo + k * k + n_ao * k + syevd_lwork(blocks, lwork)?.max(1))
}

/// The core and the virtual orbitals of `c` (`n_ao × n_mo`, column-major:
/// core, active, virtual) canonicalized over `fock`, the symmetric
/// `n_mo × n_mo` F in those orbitals, on `gpu`'s stream (the module's
/// route): `c` becomes C R in place, `r` (`n_mo × n_mo`) R, and `energies`
/// (`n_mo`) the orbital energies, each space's eigenvalues ascending and
/// F's diagonal over the active orbitals. `scratch` is at least
/// [`scratch_len`]'s, `info` the two eigensolves' flags.
///
/// **One read**: the energies and the flags come down into `host` and
/// `host_info`, joined into one wait after the eigensolves; then `host`'s
/// first `n_act` are set to one and go back up, the diagonal of R's active
/// block, enqueued after that upload. The upload's [`Pending`] is returned
/// holding `host`, which its wait hands back, with `host_info` read: a
/// lease's pinned tenant may be dropped unsynced, at no cost, since its
/// bytes are the step's until the step-end sync.
///
/// # Errors
/// An enqueue's or the read's failure; `Numerical` for a failed
/// eigensolve, naming its space and its flag.
///
/// # Panics
/// If `scratch` is shorter than [`scratch_len`]'s, at the cut or the
/// eigensolve's work check that runs past it.
#[debug_requires(le!(n_core + n_act, n_mo), "the core and the active space are orbitals")]
#[debug_requires(
    fits_i32!(n_mo.checked_mul(n_mo))
        && fits_i32!(n_ao.checked_mul(n_mo))
        && le!(n_mo * n_mo, fock.len())
        && le!(n_mo * n_mo, r.len())
        && le!(n_ao * n_mo, c.len()),
    "F and R hold n_mo², C n_ao n_mo, each within the BLAS's i32"
)]
#[debug_requires(
    le!(2, info.len()) && le!(n_mo, host.len()) && le!(2, host_info.len()),
    "info and host_info hold the two flags, host the energies"
)]
#[debug_requires(eq!(energies.len(), n_mo), "an energy an orbital")]
#[allow(
    clippy::too_many_arguments,
    reason = "the canonicalization's operands, each its own"
)]
pub fn canonicalize<'g, H, I>(
    gpu: &'g GpuResources,
    n_ao: usize,
    (n_mo, n_core, n_act): (usize, usize, usize),
    fock: &impl DeviceSlice<f64>,
    c: &mut impl DeviceSliceMut<f64>,
    r: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
    host: H,
    host_info: I,
    energies: &mut [f64],
) -> Result<(Pending<'g, H>, I)>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let (n, m, a) = (n_ao, n_mo, n_act);
    let n_occ = n_core + a;
    let k = n_core.max(m - n_occ);
    // In range: the contract's n_mo² and n_ao n_mo.
    let (ni, mi, ai) = (n as i32, m as i32, a as i32);
    let diagonal = mi + 1;
    let (mut w, mut rest) = split_at_mut(scratch, m);
    let (mut vectors, mut rest) = split_at_mut(&mut rest, k * k);
    let (mut rotated, mut work) = split_at_mut(&mut rest, n * k);
    let on = gpu.stream();
    on.zero(&mut part_mut(r, 0, m * m))?;
    // F's diagonal over the active orbitals: a 1 × n_act row at stride m + 1.
    if a > 0 {
        let active = part(fock, n_core * (m + 1), (a - 1) * (m + 1) + 1);
        gpu.geam(
            OP_N,
            OP_N,
            1,
            ai,
            1.0,
            &active,
            diagonal,
            0.0,
            &active,
            diagonal,
            &mut part_mut(&mut w, n_core, a),
            1,
        )?;
    }
    let spaces = [(0, n_core), (n_occ, m - n_occ)];
    for (s, &(begin, size)) in spaces.iter().enumerate() {
        if size == 0 {
            continue;
        }
        let si = size as i32;
        let extent = (size - 1) * m + size;
        let block = part(fock, begin * (m + 1), extent);
        gpu.geam(
            OP_N,
            OP_N,
            si,
            si,
            1.0,
            &block,
            mi,
            0.0,
            &block,
            mi,
            &mut vectors,
            si,
        )?;
        gpu.syevd(
            size,
            &mut vectors,
            &mut part_mut(&mut w, begin, size),
            &mut work,
            &mut part_mut(info, s, 1),
        )?;
        gpu.geam(
            OP_N,
            OP_N,
            si,
            si,
            1.0,
            &vectors,
            si,
            0.0,
            &vectors,
            si,
            &mut part_mut(r, begin * (m + 1), extent),
            mi,
        )?;
        let columns = part(&*c, begin * n, n * size);
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            si,
            si,
            1.0,
            &columns,
            ni,
            &vectors,
            si,
            0.0,
            &mut rotated,
            ni,
        )?;
        on.copy_device(
            &mut part_mut(c, begin * n, n * size),
            &part(&rotated, 0, n * size),
        )?;
    }

    // The one read: the energies and the flags.
    let read = on
        .download(host, &w)?
        .join(on.download(host_info, &part(&*info, 0, 2))?)?;
    let (mut host, host_info) = turn_read!(read)?;
    let failed = spaces
        .iter()
        .zip(host_info.iter())
        .position(|(&(_, size), &flag)| size > 0 && flag != 0);
    if let Some(s) = failed {
        return Err(Error::numerical(format!(
            "mcscf: the canonical {} orbitals' eigensolve returned flag {}",
            ["core", "virtual"][s],
            host_info[s]
        )));
    }
    energies.copy_from_slice(&host[..m]);

    // R's active block, the identity: ones up into w's head, then down
    // its diagonal at stride m + 1.
    host[..a].fill(1.0);
    let mut ones = part_mut(&mut w, 0, a);
    let up = on.upload(&mut ones, host)?;
    if a > 0 {
        gpu.geam(
            OP_N,
            OP_N,
            1,
            ai,
            1.0,
            &ones,
            1,
            0.0,
            &ones,
            1,
            &mut part_mut(r, n_core * (m + 1), (a - 1) * (m + 1) + 1),
            diagonal,
        )?;
    }
    Ok((up, host_info))
}
