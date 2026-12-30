//! Sizes a class's walk: its scratch, and the widest batch a budget holds.

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::widest_in;

use super::super::sc::{self};
use super::{S3_METRIC, S3_ONE_BODY, SIR_S22, SRS_METRIC, h1e_v_dims, matrices};
#[cfg(doc)]
use super::{class_energies, class_energy};
use crate::class::{
    Batch, Class, n1, one_body, shares, sizes, slab_dims, t_dims, t1_dims, tuples, walked, y_dims,
};
use crate::integrals::Counts;
use crate::intermediates::einsum_scratch;

/// A class's walk: its step and its scratch.
pub(super) struct Plan {
    /// The batch's width, at most the extent.
    pub(super) step: usize,
    /// Doubles on gpu0 and pinned.
    pub(super) device: usize,
    pub(super) pinned: usize,
}

/// The doubles of scratch the regrouping of a class's S, K and S₁ takes
/// beside the solve's matrices.
pub(crate) fn regroup_scratch(class: Class, n: usize) -> Result<usize> {
    let all = [n; 6];
    Ok(match class {
        Class::Srs => einsum_scratch(SRS_METRIC, &[&all[..4]], &all[..4])?,
        Class::Sr | Class::Si => einsum_scratch(S3_METRIC, &[&all], &all)?.max(einsum_scratch(
            S3_ONE_BODY,
            &[&all[..4]],
            &all[..4],
        )?),
        Class::Sir => SIR_S22.iter().try_fold(0, |most, &(spec, _)| {
            let ops: &[&[usize]] = if spec.contains(',') {
                &[&all[..2], &all[..2]]
            } else {
                &[&all[..4]]
            };
            Ok::<_, Error>(most.max(einsum_scratch(spec, ops, &all[..4])?))
        })?,
        _ => 0,
    })
}

/// Returns the `(device, pinned)` doubles of scratch [`class_energy`]
/// takes for `class` over `counts` at `batch`.
///
/// [`Batch::Budget`]'s least is a batch of one, and `lwork` is syevd's
/// work at every order up to the class's basis size (`n_act³` for Sr and
/// Si, `n_act` for Sijr and Srsi, `n_act²` for Srs and Sij, `2 n_act²` for
/// Sir): `fb_core_gpu::device::syevd_lwork(1..=d, …)`. On gpu0: the
/// class's intermediates, T and t1, then the largest of their builds'
/// scratch, the solve's (S, K, V, X, K X, W and U, `d²` each, three `d`
/// vectors, S₁, and the larger of the work and the regrouping's) and the
/// walk's (its slabs, its `y` and their contraction); pinned, U or the
/// largest `y`. Beside them [`class_energy`] takes one `i32` on gpu0 and
/// one pinned, the eigensolves' flag. Sijrs's is `sc::scratch`'s.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc::scratch;
/// use fb_mrpt::class::{Batch, Class};
/// use fb_mrpt::nevpt2::sc;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (whole, _) = scratch(Class::Sr, &counts, Batch::Width(0), 64).unwrap();
/// let (one, _) = scratch(Class::Sr, &counts, Batch::Width(1), 64).unwrap();
/// assert!(one <= whole);
/// assert_eq!(scratch(Class::Sr, &counts, Batch::Budget, 64).unwrap().0, one);
/// // Sijrs is SC's.
/// assert_eq!(
///     scratch(Class::Sijrs, &counts, Batch::Width(0), 64).unwrap(),
///     sc::scratch(Class::Sijrs, &counts, Batch::Width(0)).unwrap()
/// );
/// ```
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub fn scratch(
    class: Class,
    counts: &Counts,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    if class == Class::Sijrs {
        return sc::scratch(class, counts, batch);
    }
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => 1,
    };
    plan(class, counts, width, lwork, 0).map(|p| (p.device, p.pinned))
}

/// Returns the `(device, pinned)` doubles of scratch [`class_energies`]
/// takes over `counts` at `batch`.
///
/// They are the most of the eight classes' [`scratch`], since each class
/// takes the one scratch in turn, each with one bra's T, t1 and `y` beside
/// it, which a QD diagonal walk takes for the coupling it sums inside the
/// ket's walk ([`crate::nevpt2::qd::pc_effective_hamiltonian`]); `lwork` syevd's
/// work at every order up to the largest basis, `max(n_act³, 2 n_act²)`.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::nevpt2::pc::{class_energies_scratch, scratch};
/// use fb_mrpt::class::{Batch, Class};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let all = class_energies_scratch(&counts, Batch::Width(0), 64).unwrap();
/// let sir = scratch(Class::Sir, &counts, Batch::Width(0), 64).unwrap();
/// assert!(sir.0 <= all.0 && sir.1 <= all.1);
/// ```
///
/// # Errors
/// [`scratch`]'s.
pub fn class_energies_scratch(
    counts: &Counts,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    Class::ALL.iter().try_fold((0, 0), |(d, p), &class| {
        let (cd, cp) = if class == Class::Sijrs {
            sc::scratch(class, counts, batch)?
        } else {
            let width = match batch {
                Batch::Width(w) => w,
                Batch::Budget => 1,
            };
            let p = plan(class, counts, width, lwork, 1)?;
            (p.device, p.pinned)
        };
        Ok((d.max(cd), p.max(cp)))
    })
}

/// A class's walk at a batch of `width`, 0 the whole extent, with `bras`
/// (0 or 1) bras' T, t1 and `y` beside its own: a ket's walk takes its
/// bras one at a time.
pub(super) fn plan(
    class: Class,
    counts: &Counts,
    width: usize,
    lwork: usize,
    bras: usize,
) -> Result<Plan> {
    let n = counts.act;
    let (d, extent) = sizes(class, counts);
    let step = if width == 0 {
        extent
    } else {
        width.min(extent)
    }
    .max(1);
    if tuples(class, counts, extent) == 0 {
        return Ok(Plan {
            step,
            device: 0,
            pinned: 0,
        });
    }
    let n1 = n1(class, n);
    let made: usize = matrices(class).iter().map(|b| b.len(n)).sum();
    let build = matrices(class)
        .iter()
        .try_fold(0, |m, b| Ok::<_, Error>(m.max(b.scratch(n)?)))?;
    let work = lwork.max(regroup_scratch(class, n)?);
    let solve = 7 * d * d + 3 * d + d * n1 + work;
    let y = (shares(class) + bras) * tuples(class, counts, step) * d;
    let (h1e_dims, copy) = h1e_v_dims(class, counts, step);
    let y_out = y_dims(class, counts, step, d);
    let (mut slabs_len, mut contract) = (copy, 0);
    for &(block, spec, _, _) in walked(class) {
        let dims = slab_dims(block, counts, step);
        slabs_len += dims.iter().product::<usize>();
        contract = contract.max(block.scratch(counts, step));
        let ops: [&[usize]; 2] = [&dims, &t_dims(class, n, d)];
        contract = contract.max(einsum_scratch(spec, &ops, &y_out)?);
    }
    if let Some(spec) = one_body(class) {
        let ops: [&[usize]; 2] = [&h1e_dims, &t1_dims(class, n, d)];
        contract = contract.max(einsum_scratch(spec, &ops, &y_out)?);
    }
    let walk = slabs_len + y + contract;
    Ok(Plan {
        step,
        device: made + (1 + bras) * (d * d + d * n1) + build.max(solve).max(walk),
        pinned: (d * d).max(y),
    })
}

/// The widest batch whose [`plan`] fits `room`, `(device, pinned)`
/// doubles (SC's "The batch").
pub(super) fn fit(
    class: Class,
    counts: &Counts,
    (lwork, bras): (usize, usize),
    room: (usize, usize),
) -> Result<usize> {
    let extent = sizes(class, counts).1;
    let fits = widest_in(1, extent.max(1), |w| {
        plan(class, counts, w, lwork, bras).is_ok_and(|p| p.device <= room.0 && p.pinned <= room.1)
    });
    fits.ok_or_else(|| {
        let least = plan(class, counts, 1, lwork, bras).map_or((0, 0), |p| (p.device, p.pinned));
        Error::config(format!(
            "nevpt2 PC {class:?}: a batch of one row takes {} doubles of scratch and {} of its \
             host end, and the budget holds {} and {}",
            least.0, least.1, room.0, room.1
        ))
    })
}
