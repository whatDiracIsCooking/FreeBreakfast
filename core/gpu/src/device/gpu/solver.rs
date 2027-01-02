//! [`GpuResources`]' dense-solver calls: the size query, and each call
//! that asks it again at its own arguments and checks its work slice
//! against the answer before it enqueues.

use contracts::requires;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, fits_i32, le};
use wwr_sys::{wwr_solver_eig_mode, wwr_solver_fill_mode};

use crate::device::gpu::{GpuResources, solver_status};
use crate::device::slice::{DeviceSliceMut, device_of, write_address};

const EIG_VECTORS: wwr_solver_eig_mode = wwr_solver_eig_mode::WWR_SOLVER_EIG_MODE_VECTOR;
const EIG_LOWER: wwr_solver_fill_mode = wwr_solver_fill_mode::WWR_SOLVER_FILL_MODE_LOWER;

/// Panic unless a solver call's work slice of `len` elements holds the
/// size query's `need`: the library does not check it, and writes past a
/// short one.
#[track_caller]
fn check_work(routine: &str, n: usize, len: usize, need: usize) {
    assert!(
        len >= need,
        "{routine} at n = {n}: the work buffer holds {len} elements, short of the size \
         query's {need}: the call is missing from the step's scratch"
    );
}

/// syevd's work buffer for a step's eigensolves at `orders`, in doubles:
/// the largest of `query` at each, asked in turn, so one work buffer
/// serves them all.
///
/// `mem_budget` asks the query through the budget and
/// the body through gpu0's handle ([`GpuResources::syevd_lwork`]), at the
/// same orders: the cards of a run are alike.
///
/// # Errors
/// A query's failure.
pub fn syevd_lwork(
    orders: impl IntoIterator<Item = usize>,
    mut query: impl FnMut(usize) -> Result<usize>,
) -> Result<usize> {
    orders
        .into_iter()
        .try_fold(0, |lwork, n| Ok(lwork.max(query(n)?)))
}

impl GpuResources {
    /// [`Self::syevd`]'s work at order `n`, in doubles: the solver's size
    /// query on this GPU's handle, what a step declares as scratch for each
    /// eigensolve it makes. Never 0: a query of 0 still gets a one-element
    /// slice, since a null work buffer puts hipSOLVER's handle in
    /// library-managed mode.
    ///
    /// # Errors
    /// The query's refusal.
    #[requires(fits_i32!(n.checked_mul(n)), "n² fits the solver's i32")]
    #[track_caller]
    pub fn syevd_lwork(&self, n: usize) -> Result<usize> {
        let _current = self.current();
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "syevd_lwork's contract"
        )]
        let n = n as i32;
        let mut lwork = 0;
        // SAFETY: a size query on a live handle: it reads the dimensions and
        // neither array, and writes one integer through a valid local.
        solver_status("syevd_lwork", || unsafe {
            wwr_sys::wwr_solver_dn_dsyevd_buffer_size(
                self.solver,
                EIG_VECTORS,
                EIG_LOWER,
                n,
                std::ptr::null(),
                n.max(1),
                std::ptr::null(),
                &mut lwork,
            )
        })?;
        Ok(usize::try_from(lwork).unwrap_or(0).max(1))
    }

    /// `A = V diag(w) Vᵀ` in place on the GPU's stream, A n × n at leading
    /// dimension n, its lower triangle read: the eigenvalues into `w`
    /// ascending, the eigenvectors over A, column `j` that of `w[j]`, and
    /// the solver's flag into `info[0]` on the device, 0 on success. `work`
    /// is a slice of the caller's scratch, declared from
    /// [`Self::syevd_lwork`] at the same `n`, which the call asks again.
    ///
    /// # Errors
    /// The query's or the solver's refusal.
    ///
    /// # Panics
    /// If `work` is shorter than the size query at `n`, at the caller's
    /// line and before anything is enqueued.
    #[requires(
        fits_i32!(n.checked_mul(n)) && le!(n * n, a.len()),
        "a holds the n × n matrix, n² within the solver's i32"
    )]
    #[requires(le!(n, w.len()), "w holds the n eigenvalues")]
    #[requires(le!(1, info.len()), "info holds the flag")]
    #[requires(
        eq!(device_of(a, self.physical()), Some(self.physical()))
            && eq!(device_of(w, self.physical()), Some(self.physical()))
            && eq!(device_of(work, self.physical()), Some(self.physical()))
            && eq!(device_of(info, self.physical()), Some(self.physical())),
        "a, w, work and info are on this GPU's device"
    )]
    #[track_caller]
    pub fn syevd(
        &self,
        n: usize,
        a: &mut impl DeviceSliceMut<f64>,
        w: &mut impl DeviceSliceMut<f64>,
        work: &mut impl DeviceSliceMut<f64>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Status {
        let need = self.syevd_lwork(n)?;
        check_work("syevd", n, work.len(), need);
        let _current = self.current();
        let lwork = i32::try_from(need).unwrap_or(i32::MAX);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "syevd's contract"
        )]
        let n = n as i32;
        let (a, w, work, info) = (
            write_address(a, self.stream()),
            write_address(w, self.stream()),
            write_address(work, self.stream()),
            write_address(info, self.stream()),
        );
        // SAFETY: A, w and info cover their extents by the contracts, the
        // work at least the query's lwork, checked above, each until the
        // enqueued work finishes and each its memory's only user, so the
        // four are apart; the handle is live and on the stream.
        solver_status("syevd", || unsafe {
            wwr_sys::wwr_solver_dn_dsyevd(
                self.solver,
                EIG_VECTORS,
                EIG_LOWER,
                n,
                a,
                n.max(1),
                w,
                work,
                lwork,
                info,
            )
        })
    }
}
