//! `casscf_df_hessian`'s field of one root (`docs/casscf_hessian.md`, "The
//! dipole derivative"): h^F = Cᵀ r_c C, the integrals
//! [`derivative::Tenants::field`] takes into the stacks' last three
//! columns, and the field's connection −Σ W^F S^x ([`stacks`]), in a
//! module of their own beside the step's body, which would pass its
//! length's cap with them.

use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals_host::r_moment::moment_into;
use fb_mcscf::derivative::{self, Point};

use super::tenants::FieldSpans;
use super::walk::{Targets, Which};
use crate::bus::Shared;
use crate::steps::hessian::ORIGIN;
use crate::steps::hessian_response::DIPOLE;
use crate::steps::{GPU0, OP_N, OP_T};

/// Of one root, `f` given, the field's three columns into the stacks' last three
/// through `targets` ([`Which::Single`]'s), and its connection into the
/// step's `Output`: h^F ([`integrals`]) at the orbitals `c`, `n_ao ×
/// n_mo`, [`derivative::Tenants::field`] at `point` on `run`'s tenants and
/// `sigma` over `sets`, then [`connection`] against every coordinate's
/// S^x of `s_x`, in `f`'s scratch. Its scope `field`.
///
/// # Errors
/// An enqueue's, a product's or a read's failure.
pub(super) fn stacks(
    shared: &Shared,
    (held, scratch): (&mut Held<'_>, &Lease<'_>),
    (f, mut targets): (Option<FieldSpans>, Targets<'_>),
    (run, sigma, sets, point): (
        &mut derivative::Tenants<'_>,
        &mut Sigma<'_>,
        (&DeviceStringSet, &DeviceStringSet),
        &Point<'_>,
    ),
    s_x: &[f64],
    (c, n, m): (&impl DeviceSlice<f64>, usize, usize),
) -> Status {
    let Some(f) = f else {
        return Ok(());
    };
    let _field = scope!(info, "field");
    let FieldSpans {
        r,
        product,
        h,
        h_r,
        h_h,
        h_f,
        h_w,
    } = f;
    let mut device = [r, product, h].map(|s| scratch.device(GPU0, s));
    let [h_r, h_h, h_f, h_w] = [h_r, h_h, h_f, h_w].map(|s| scratch.pinned(GPU0, s));
    let (m2, n3) = (m * m, 3 * shared.dims.n_atom);
    let h_field = integrals(shared, held, &mut device, (h_r, h_h), (c, n, m))?;
    let columns = n3..n3 + DIPOLE;
    run.field(
        held.gpu(GPU0),
        (sigma, sets),
        &h_field[..DIPOLE * m2],
        point,
        &mut targets.stacks(Which::Single, &columns, (m2, 1)),
    )?;
    let out = targets.out();
    connection(
        held,
        &mut device,
        (h_f, h_w),
        (c, n, m),
        (&out.fock[n3 * m2..], s_x),
        &mut out.field_connection,
    )
}

/// gpu0's tenants of [`super::tenants::FieldSpans`]: r_c then W^F, `3
/// n_ao²`; a product's, `n_ao × n_mo`; h^F then sym(F^\[F\]), `3 n_mo²`.
type Device<'l> = [DeviceScratch<'l, f64>; 3];

/// h^F = Cᵀ r_c C of the three components, `n_mo²` each in C's columns,
/// read to the host through `h_h`: the dipole integrals about the xyz
/// frame's origin on the host pool into `h_r`, then two products a
/// component on gpu0 at the orbitals `c`, `n_ao × n_mo`.
///
/// # Errors
/// An enqueue's, a product's or the read's failure.
fn integrals<'l>(
    shared: &Shared,
    held: &mut Held<'_>,
    [r, product, h]: &mut Device<'_>,
    (mut h_r, h_h): (PinnedScratch<'l, f64>, PinnedScratch<'l, f64>),
    (c, n, m): (&impl DeviceSlice<f64>, usize, usize),
) -> Result<PinnedScratch<'l, f64>> {
    let (n2, m2) = (n * n, m * m);
    shared
        .host_pool()
        .install(|| moment_into(&shared.basis, ORIGIN, 1, &mut h_r[..DIPOLE * n2]));
    let gpu = held.gpu(GPU0);
    drop(gpu.stream().upload(&mut part_mut(r, 0, DIPOLE * n2), h_r)?);
    // In range: the derivative's stacks hold 3 n_mo² in an i32
    // (`tenants::atoms`), and n_ao is n_mo.
    let (ni, mi) = (n as i32, m as i32);
    for k in 0..DIPOLE {
        let mut t = part_mut(product, 0, n * m);
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            mi,
            ni,
            1.0,
            &part(r, k * n2, n2),
            ni,
            c,
            ni,
            0.0,
            &mut t,
            ni,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            mi,
            ni,
            1.0,
            c,
            ni,
            &part(product, 0, n * m),
            ni,
            0.0,
            &mut part_mut(h, k * m2, m2),
            mi,
        )?;
    }
    let read = gpu.stream().download(h_h, &part(h, 0, DIPOLE * m2))?;
    turn_read!(read)
}

/// The field's connection `−Σ_μν W^F_μν S^x_μν` into `into`, element
/// `(x, c)` at `3 x + c`: W^F = C sym(F^\[F\]) Cᵀ of the field's stacks
/// `fock` (`n_mo²` a component) on gpu0 at the orbitals `c`, then each
/// coordinate's S^x of `s_x` (`n_ao²` a coordinate) against it on the host,
/// through the host ends `h_f` and `h_w`.
///
/// # Errors
/// An enqueue's, a product's or the read's failure.
fn connection(
    held: &mut Held<'_>,
    [w, product, sym]: &mut Device<'_>,
    (mut h_f, h_w): (PinnedScratch<'_, f64>, PinnedScratch<'_, f64>),
    (c, n, m): (&impl DeviceSlice<f64>, usize, usize),
    (fock, s_x): (&[f64], &[f64]),
    into: &mut [f64],
) -> Status {
    let (n2, m2) = (n * n, m * m);
    for k in 0..DIPOLE {
        let (from, to) = (&fock[k * m2..][..m2], &mut h_f[k * m2..][..m2]);
        for q in 0..m {
            for p in 0..m {
                to[p + m * q] = 0.5 * (from[p + m * q] + from[q + m * p]);
            }
        }
    }
    let gpu = held.gpu(GPU0);
    drop(
        gpu.stream()
            .upload(&mut part_mut(sym, 0, DIPOLE * m2), h_f)?,
    );
    // In range: as `integrals`'.
    let (ni, mi) = (n as i32, m as i32);
    for k in 0..DIPOLE {
        let mut t = part_mut(product, 0, n * m);
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            mi,
            mi,
            1.0,
            c,
            ni,
            &part(sym, k * m2, m2),
            mi,
            0.0,
            &mut t,
            ni,
        )?;
        gpu.gemm(
            OP_N,
            OP_T,
            ni,
            ni,
            mi,
            1.0,
            &part(product, 0, n * m),
            ni,
            c,
            ni,
            0.0,
            &mut part_mut(w, k * n2, n2),
            ni,
        )?;
    }
    let read = gpu.stream().download(h_w, &part(w, 0, DIPOLE * n2))?;
    let h_w = turn_read!(read)?;
    for (at, e) in into.iter_mut().enumerate() {
        let (x, k) = (at / DIPOLE, at % DIPOLE);
        let (s, w) = (&s_x[x * n2..][..n2], &h_w[k * n2..][..n2]);
        *e = -s.iter().zip(w).map(|(s, w)| s * w).sum::<f64>();
    }
    Ok(())
}
