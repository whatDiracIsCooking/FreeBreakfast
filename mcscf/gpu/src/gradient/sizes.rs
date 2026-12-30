//! Sizes the ERI buffer for the gradient's manager calls: the least bytes
//! each entry needs, and whether a plan's memory holds them.

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Status};
use fb_integrals::df_eri::{Columns, EriDims, EriManager, PassSize};

#[cfg(doc)]
use super::Tenants;
#[cfg(doc)]
use super::build;
use super::{LAGRANGIAN_PAIRS, PAIRS};

/// The ring a J/K call is sized at for [`lagrangian_least`]: the deeper of
/// the two a manager takes, so the least holds either.
const RING: usize = 2;

/// Returns the `(device, pinned)` bytes of the ERI buffer that the manager
/// calls of [`build`] need at their least batches, at `n_occ = n_core +
/// n_act` occupied orbitals over `n_gpus` GPUs.
///
/// It is the largest of the transform's into `n_occ × n_occ`
/// ([`EriManager::transform_least`]), the fitted Coulomb vector's, the fit's
/// chunk of one column of the store and its partner (`2 n_aux` doubles) and
/// pass two's over the store and two pairs
/// ([`EriManager::three_center_least`], none for a basis past the derivative
/// kernels, which [`fits`] refuses). What the `eri` step makes the buffer at
/// for a plan with the gradient.
#[must_use]
pub fn least(dims: &EriDims, aux: &BasisSet, n_occ: usize, n_gpus: usize) -> (usize, usize) {
    least_of(dims, aux, n_occ, n_occ, PAIRS, n_gpus)
}

/// [`least`] for [`Tenants::lagrangian`]: the transform into and pass two over
/// `n_occ × n_mo`, four pairs, and the response's J/K call of two shared
/// densities at `n_occ` ([`EriManager::jk_least`], at a ring of two).
#[must_use]
pub fn lagrangian_least(
    dims: &EriDims,
    aux: &BasisSet,
    (n_occ, n_mo): (usize, usize),
    n_gpus: usize,
) -> (usize, usize) {
    let calls = least_of(dims, aux, n_occ, n_mo, LAGRANGIAN_PAIRS, n_gpus);
    let jk = EriManager::jk_least(dims, (Some(n_occ), 1), PassSize::new(2, RING));
    (calls.0.max(jk.0), calls.1.max(jk.1))
}

/// [`lagrangian_least`] for [`Tenants::with_adjoint`]: the transform into
/// and pass two over the widened store, `n_mo × n_mo`, beside the same J/K
/// call at `n_occ`.
#[must_use]
pub fn adjoint_least(
    dims: &EriDims,
    aux: &BasisSet,
    (n_occ, n_mo): (usize, usize),
    n_gpus: usize,
) -> (usize, usize) {
    let calls = least_of(dims, aux, n_mo, n_mo, LAGRANGIAN_PAIRS, n_gpus);
    let jk = EriManager::jk_least(dims, (Some(n_occ), 1), PassSize::new(2, RING));
    (calls.0.max(jk.0), calls.1.max(jk.1))
}

/// The largest of the manager calls' leasts over a store of
/// `n_left × k` and `pairs` pairs.
fn least_of(
    dims: &EriDims,
    aux: &BasisSet,
    n_occ: usize,
    k: usize,
    pairs: usize,
    n_gpus: usize,
) -> (usize, usize) {
    let fit = 2 * dims.n_aux * size_of::<f64>();
    let pass = if EriManager::derivatives_reach(dims).is_ok() {
        EriManager::three_center_least(dims, aux, Columns::new(n_occ, k), pairs, n_gpus)
    } else {
        (0, 0)
    };
    [
        EriManager::transform_least(dims, (k, n_occ)),
        EriManager::coulomb_vector_least(dims),
        (fit, fit),
        pass,
    ]
    .into_iter()
    .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)))
}

/// Refuse a plan [`build`] cannot run: a basis past the derivative
/// kernels, or a set `[eri] mem_per_gpu` under any of [`least`]'s calls,
/// the step's `mem_budget` question before any device work.
///
/// ```
/// use fb_integrals::df_eri::{EriDims, EriManager};
/// use fb_mcscf::gradient::{fits, least};
///
/// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
/// let place = |stamp: fb_basis::BasisStamp| {
///     stamp.primitive_normalized().place(&molecule).unwrap()
/// };
/// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
/// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
/// let dims = EriDims::count(&basis, Some(&aux));
/// // Oxygen's one core and four active orbitals.
/// let most = least(&dims, &aux, 5, 1).0 as u64;
/// assert!(fits(&dims, &aux, 5, 1, Some(most)).is_ok());
/// assert!(fits(&dims, &aux, 5, 1, Some(most - 1)).is_err());
/// assert!(fits(&dims, &aux, 5, 1, None).is_ok());
/// ```
///
/// # Errors
/// `Unsupported`: [`EriManager::derivatives_reach`]'s; and naming
/// `[eri] mem_per_gpu`, [`EriManager::transform_fits`]'s,
/// [`EriManager::coulomb_vector_fits`]'s, [`EriManager::three_center_fits`]'s
/// or the fit's `2 n_aux` doubles.
pub fn fits(
    dims: &EriDims,
    aux: &BasisSet,
    n_occ: usize,
    n_gpus: usize,
    mem_per_gpu: Option<u64>,
) -> Status {
    fits_of(dims, aux, n_occ, n_occ, PAIRS, n_gpus, mem_per_gpu)
}

/// [`fits`] for [`Tenants::lagrangian`], over [`lagrangian_least`]'s calls.
///
/// # Errors
/// [`fits`]'s at `n_occ × n_mo` and four pairs, and naming
/// `[eri] mem_per_gpu`, [`lagrangian_least`]'s J/K call.
pub fn lagrangian_fits(
    dims: &EriDims,
    aux: &BasisSet,
    (n_occ, n_mo): (usize, usize),
    n_gpus: usize,
    mem_per_gpu: Option<u64>,
) -> Status {
    fits_of(
        dims,
        aux,
        n_occ,
        n_mo,
        LAGRANGIAN_PAIRS,
        n_gpus,
        mem_per_gpu,
    )?;
    jk_fits(dims, n_occ, mem_per_gpu)
}

/// The refusal of the Lagrangian's J/K call of two shared densities at
/// `n_occ`, at a ring of two.
fn jk_fits(dims: &EriDims, n_occ: usize, mem_per_gpu: Option<u64>) -> Status {
    let jk = EriManager::jk_least(dims, (Some(n_occ), 1), PassSize::new(2, RING)).0;
    match mem_per_gpu {
        Some(limit) if limit < jk as u64 => Err(Error::unsupported(format!(
            "[eri] mem_per_gpu = {limit}: the CASSCF Lagrangian's J/K call of its two response \
             densities takes {jk} bytes of the ERI buffer; raise it"
        ))),
        _ => Ok(()),
    }
}

/// Runs [`lagrangian_fits`] for [`Tenants::with_adjoint`], over the calls of
/// [`adjoint_least`], with the host's memory checked against `host_cap` too.
///
/// The host holds `k` adjoints' widened stores and their one partner
/// ([`Tenants::with_adjoints`]), `(k + 1) n_aux n_mo²` doubles, against the
/// host cap `host_cap` in bytes, the value the plan resolved `[resources]
/// host_cap_mib` to. The least is one adjoint's at any k: the fit and the
/// pass take the stores one at a time where the ERI buffer holds no more.
///
/// ```
/// use fb_integrals::df_eri::EriDims;
/// use fb_mcscf::gradient::{adjoint_fits, adjoint_least};
///
/// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
/// let place = |stamp: fb_basis::BasisStamp| {
///     stamp.primitive_normalized().place(&molecule).unwrap()
/// };
/// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
/// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
/// let dims = EriDims::count(&basis, Some(&aux));
/// // Oxygen's five occupied orbitals among its fourteen.
/// let (o, m) = (5, dims.n_ao);
/// let store = (2 * dims.n_aux * m * m * size_of::<f64>()) as u64;
/// let most = adjoint_least(&dims, &aux, (o, m), 1).0 as u64;
/// assert!(adjoint_fits(&dims, &aux, (o, m), 1, (Some(most), store), 1).is_ok());
/// assert!(adjoint_fits(&dims, &aux, (o, m), 1, (Some(most - 1), store), 1).is_err());
/// let refused = adjoint_fits(&dims, &aux, (o, m), 1, (None, store - 1), 1).unwrap_err();
/// assert!(refused.to_string().contains("[resources] host_cap_mib"));
/// // Two adjoints' stores beside their one partner.
/// let two = (3 * dims.n_aux * m * m * size_of::<f64>()) as u64;
/// assert!(adjoint_fits(&dims, &aux, (o, m), 1, (None, two), 2).is_ok());
/// assert!(adjoint_fits(&dims, &aux, (o, m), 1, (None, two - 1), 2).is_err());
/// ```
///
/// # Errors
/// [`lagrangian_fits`]'s at a store of `n_mo × n_mo`, and `Unsupported`
/// naming `[resources] host_cap_mib` when the stores and their partner are
/// past `host_cap`.
pub fn adjoint_fits(
    dims: &EriDims,
    aux: &BasisSet,
    (n_occ, n_mo): (usize, usize),
    n_gpus: usize,
    (mem_per_gpu, host_cap): (Option<u64>, u64),
    k: usize,
) -> Status {
    fits_of(dims, aux, n_mo, n_mo, LAGRANGIAN_PAIRS, n_gpus, mem_per_gpu)?;
    jk_fits(dims, n_occ, mem_per_gpu)?;
    let store = (k.checked_add(1))
        .and_then(|blocks| blocks.checked_mul(dims.n_aux))
        .and_then(|len| len.checked_mul(n_mo * n_mo))
        .and_then(|len| len.checked_mul(size_of::<f64>()));
    match store {
        Some(bytes) if bytes as u64 <= host_cap => Ok(()),
        _ => Err(Error::unsupported(format!(
            "[resources] host_cap_mib: the CASSCF gradient's {k} store(s) over every orbital \
             pair with an extra MO adjoint, and their partner, {n_mo} × {n_mo} orbitals over {} \
             aux functions, take {} bytes of the host heap, past the host cap's {host_cap}; \
             raise it",
            dims.n_aux,
            store.map_or_else(|| "more than a usize of".to_owned(), |b| b.to_string()),
        ))),
    }
}

/// The refusals of [`fits`] over a store of `n_left × k` and `pairs` pairs.
fn fits_of(
    dims: &EriDims,
    aux: &BasisSet,
    n_occ: usize,
    k: usize,
    pairs: usize,
    n_gpus: usize,
    mem_per_gpu: Option<u64>,
) -> Status {
    EriManager::derivatives_reach(dims)?;
    EriManager::transform_fits(dims, (k, n_occ), mem_per_gpu)?;
    EriManager::coulomb_vector_fits(dims, mem_per_gpu)?;
    let store = Columns::new(n_occ, k);
    EriManager::three_center_fits(dims, aux, store, pairs, n_gpus, mem_per_gpu)?;
    let fit = 2 * dims.n_aux * size_of::<f64>();
    match mem_per_gpu {
        Some(limit) if limit < fit as u64 => Err(Error::unsupported(format!(
            "[eri] mem_per_gpu = {limit}: the fit over the CASSCF gradient's store takes {fit} \
             bytes of the ERI buffer, a column of the store and of its partner; raise it"
        ))),
        _ => Ok(()),
    }
}
