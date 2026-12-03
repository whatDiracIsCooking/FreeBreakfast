//! `diis_solve`, the bordered DIIS solve on GPU 0: the coefficients of two
//! orthogonal residuals, and a singular subspace's unit selector.

#![allow(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger, Plain};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Stream};
use fb_diis::diis_solve;

/// A real ledger on device 0, for the buffers.
fn ledger() -> Ledger {
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    Ledger::new(caps, Backing::Real, vec![0], false)
}

/// `data` uploaded into a device buffer.
fn device<T: Plain>(budget: &Budget<'_>, stream: &Stream, data: &[T]) -> DeviceBuf<T> {
    let mut d = budget.device::<T>(0, data.len());
    let mut p = budget.pinned::<T>(0, data.len());
    p.copy_from_slice(data);
    drop(stream.upload(&mut d, p).unwrap().sync().unwrap());
    d
}

/// `d` downloaded, after the stream drains.
fn read<T: Plain>(budget: &Budget<'_>, stream: &Stream, d: &DeviceBuf<T>) -> Vec<T> {
    let host = budget.pinned::<T>(0, d.len());
    stream.download(host, d).unwrap().sync().unwrap().to_vec()
}

/// Two residuals of squared norms 1 and 4, orthogonal: the coefficients
/// minimising `|c_0 e_0 + c_1 e_1|` on `c_0 + c_1 = 1` are proportional to
/// the inverse norms squared, 0.8 and 0.2, within a few ulps of an order-3
/// elimination (1e-14); a zero Gram is singular and gives the unit
/// selector at `newest`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn diis_solve_weighs_residuals_by_their_inverse_norms() {
    fb_diis::check_library().unwrap();
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let mut held = gpu.lock().unwrap();
    let stream = held.stream();
    // The Gram at leading dimension 3, of which two columns are read.
    let gram = device(&budget, stream, &[1.0, 0.0, 0.0, 0.0, 4.0, 0.0]);
    let mut coeff = device(&budget, stream, &[f64::NAN; 2]);
    let mut flag = device(&budget, stream, &[-1i32]);
    diis_solve(&mut held, 2, 3, 1, &gram, &mut coeff, &mut flag).unwrap();
    let stream = held.stream();
    let (c, singular) = (read(&budget, stream, &coeff), read(&budget, stream, &flag));
    assert_eq!(singular, [0]);
    assert!(
        (c[0] - 0.8).abs() < 1e-14 && (c[1] - 0.2).abs() < 1e-14,
        "{c:?}"
    );

    let zero = device(&budget, stream, &[0.0; 6]);
    diis_solve(&mut held, 2, 3, 1, &zero, &mut coeff, &mut flag).unwrap();
    let stream = held.stream();
    let (c, singular) = (read(&budget, stream, &coeff), read(&budget, stream, &flag));
    assert_eq!((c, singular), (vec![0.0, 1.0], vec![1]));
}
