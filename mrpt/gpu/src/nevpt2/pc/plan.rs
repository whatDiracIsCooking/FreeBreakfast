//! Sizes a state's walks: one class's scratch, and the eight's.

use fb_core::error_handling::Result;

#[cfg(doc)]
use super::{class_energies, class_energy};
use crate::class::{Batch, Class};
use crate::class_solve::{plan, sijrs_scratch, walks_scratch};
use crate::integrals::Counts;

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
/// one pinned, the eigensolves' flag. Sijrs's is SC's.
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
        return Ok(sijrs_scratch(counts, batch));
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
    walks_scratch(counts, batch, lwork)
}
