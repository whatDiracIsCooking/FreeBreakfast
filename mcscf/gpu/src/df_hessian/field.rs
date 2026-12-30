//! The CASSCF's `df_hessian`'s field (`docs/casscf_hessian.md`, "The dipole
//! derivative"), of one root and of a state average's root at any
//! weights ([`stack_columns`]): h^F = Cᵀ r_c C, the integrals
//! [`derivative::Tenants::field`] takes into the stacks' last three
//! columns ([`Field::stacks`]), and the field's connection −Σ W^F S^x, of
//! one root at the field call's F^\[F\] and at a state average at h^F γ,
//! γ = Cᵀ S D S C the Lagrangian's relaxed density in the MO basis
//! ([`Field::relaxed`]), with its tenants ([`FieldSpans`]).

use std::ops::Range;

use fb_basis::BasisSet;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::{triangle_len, unpack_lower};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, part, part_mut, split_at_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::s_overlap::overlap_into;

use super::GPU0;
use super::walk::{HessianStacks, Targets, Which};
use crate::derivative::{self, Point};
use crate::hessian_response::{DIPOLE, Device, connection, integrals};
use crate::{OP_N, OP_T, as_i32};

/// Holds the layout of the field's tenants (`docs/casscf_hessian.md`, "The
/// dipole derivative").
///
/// In order: on gpu0 the dipole integrals r_c, then at a state average S, D
/// and two products, then W^F, `3 n_ao²`; a product's `n_ao × n_mo`; h^F,
/// then sym(F^\[F\]), `3 n_mo²`; at a state average F^\[F\] at the relaxed
/// γ, `3 n_mo²`; pinned the host ends of r_c, h^F, sym(F^\[F\]) and W^F, and
/// at a state average of S and D, `2 n_ao²`, and of F^\[F\].
pub struct FieldSpans {
    r: Span<f64>,
    product: Span<f64>,
    h: Span<f64>,
    f: Span<f64>,
    h_r: Span<f64>,
    h_h: Span<f64>,
    h_f: Span<f64>,
    h_w: Span<f64>,
    h_sd: Span<f64>,
    h_g: Span<f64>,
}

/// [`FieldSpans`] carved, each host end home until its read.
pub struct Field<'a> {
    device: Device<'a>,
    f: DeviceScratch<'a, f64>,
    h_r: Option<PinnedScratch<'a, f64>>,
    h_h: Option<PinnedScratch<'a, f64>>,
    h_f: Option<PinnedScratch<'a, f64>>,
    h_w: Option<PinnedScratch<'a, f64>>,
    h_sd: Option<PinnedScratch<'a, f64>>,
    h_g: Option<PinnedScratch<'a, f64>>,
}

impl FieldSpans {
    /// The layout at `n_ao = n` and `n_mo = m` after what `device` and
    /// `pinned` already hold: h^F's tenants, with `connection` the
    /// connection's, and with `relaxed` a state average's relaxed
    /// F^\[F\]'s; the rest empty.
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        (n, m): (usize, usize),
        (connection, relaxed): (bool, bool),
    ) -> FieldSpans {
        let (connection, relaxed) = (usize::from(connection), usize::from(relaxed));
        FieldSpans {
            r: device.span(3 * n * n),
            product: device.span(n * m),
            h: device.span(3 * m * m),
            f: device.span(relaxed * 3 * m * m),
            h_r: pinned.span(3 * n * n),
            h_h: pinned.span(3 * m * m),
            h_f: pinned.span(connection * 3 * m * m),
            h_w: pinned.span(connection * 3 * n * n),
            h_sd: pinned.span(relaxed * 2 * n * n),
            h_g: pinned.span(relaxed * 3 * m * m),
        }
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Field<'a> {
        let pin = |span| Some(scratch.pinned(GPU0, span));
        Field {
            device: [self.r, self.product, self.h].map(|s| scratch.device(GPU0, s)),
            f: scratch.device(GPU0, self.f),
            h_r: pin(self.h_r),
            h_h: pin(self.h_h),
            h_f: pin(self.h_f),
            h_w: pin(self.h_w),
            h_sd: pin(self.h_sd),
            h_g: pin(self.h_g),
        }
    }
}

impl Field<'_> {
    /// The field's three columns into the stacks' last three through
    /// `targets`, a field call a run of `runs` (one root's
    /// [`Which::Single`]; a state average's [`Which::Average`] at its
    /// weights, for the CP right-hand sides, and [`Which::Root`] one-hot
    /// on root I, F^\[F\] and the root's own stacks; with dynamic weights
    /// [`Which::OneHot`] on every root): h^F
    /// ([`integrals`]) at the orbitals `c`, `n_ao × n_mo`, then
    /// [`derivative::Tenants::field`] at each run's point on `run`'s
    /// tenants and `sigma` over `sets`, with dynamic weights each root's
    /// one-hot run ([`Which::OneHot`]) handed to `fold` with its columns as
    /// it ends, as the coordinates' runs are; of one root then [`connection`] at
    /// the field call's F^\[F\] against every coordinate's S^x of `s_x`,
    /// into the stacks' field connection. h^F's dipole integrals are the
    /// orbital basis `basis`'s about `origin` on the host pool `pool`;
    /// `n_atom` the atoms. Its scope `field`.
    ///
    /// # Errors
    /// An enqueue's, a product's or a read's failure.
    ///
    /// # Panics
    /// If a host end is not home: an earlier call failed partway.
    #[expect(
        clippy::type_complexity,
        reason = "the walk's tenants, the sigma, the strings and the runs"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the walk's targets and tenants, S^x, the orbitals and the fold"
    )]
    pub fn stacks(
        &mut self,
        (basis, pool, origin, n_atom): (&BasisSet, &HostPool, [f64; 3], usize),
        held: &mut Held<'_>,
        targets: &mut Targets<'_>,
        (run, sigma, sets, runs): (
            &mut derivative::Tenants<'_>,
            &mut Sigma<'_>,
            (&DeviceStringSet, &DeviceStringSet),
            &[(Which, &Point<'_>)],
        ),
        s_x: &[f64],
        (c, n, m): (&impl DeviceSlice<f64>, usize, usize),
        fold: impl Fn(&mut HessianStacks<'_>, usize, &Range<usize>),
    ) -> Status {
        let _field = scope!(info, "field");
        let (m2, n3) = (m * m, 3 * n_atom);
        let h_field = self.integrals((basis, pool, origin), held, (c, n, m))?;
        let columns = n3..n3 + DIPOLE;
        for (which, point) in runs {
            run.field(
                held.gpu(GPU0),
                (&mut *sigma, sets),
                h_field,
                point,
                &mut targets.stacks(*which, &columns, (m2, point.weights.len().pow(2))),
            )?;
            if let Which::OneHot(s) = which {
                fold(targets.out(), *s, &columns);
            }
        }
        if !matches!(runs, [(Which::Single, _)]) {
            return Ok(());
        }
        let out = targets.out();
        connection(
            held,
            &mut self.device,
            (&mut self.h_f, &mut self.h_w),
            (c, n, m),
            (&out.fock[n3 * m2..], s_x),
            out.field_connection,
        )
    }

    /// h^F = Cᵀ r_c C of the three components on the host, `n_mo²` each
    /// ([`integrals`]), at the orbitals `c`, `n_ao × n_mo`, the dipole
    /// integrals `basis`'s about `origin` on `pool`, and on gpu0 in the
    /// tenants', which [`Self::relaxed`] reads.
    ///
    /// # Errors
    /// An enqueue's, a product's or the read's failure.
    ///
    /// # Panics
    /// If a host end is not home: an earlier call failed partway.
    pub fn integrals(
        &mut self,
        at: (&BasisSet, &HostPool, [f64; 3]),
        held: &mut Held<'_>,
        (c, n, m): (&impl DeviceSlice<f64>, usize, usize),
    ) -> Result<&[f64]> {
        let homes = (&mut self.h_r, &mut self.h_h);
        integrals(at, held, &mut self.device, homes, (c, n, m))?;
        Ok(&self.h_h.as_deref().unwrap_or_default()[..DIPOLE * m * m])
    }

    /// A state average's field connection into `field_connection`, `3
    /// n_atom × 3`, from the Lagrangian's relaxed D^AO `d` the passes
    /// leave, `n_ao²`: S of `basis` on the host pool `pool`,
    /// γ = Cᵀ S D S C and F^\[F\] = h^F γ on gpu0 at the orbitals `c`,
    /// `n_ao × n_mo` (no S⁻¹ shortcut, C may be narrower than the AO
    /// basis), read to the host, then [`connection`] against every
    /// coordinate's S^x of `s_x`. h^F is [`Self::stacks`]' on gpu0. Its
    /// scope `field`.
    ///
    /// # Errors
    /// An enqueue's, a product's or a read's failure.
    ///
    /// # Panics
    /// If a host end is not home: an earlier call failed partway.
    #[expect(
        clippy::too_many_lines,
        reason = "the congruences of one Lagrangian through the same two slots, then their contraction"
    )]
    pub fn relaxed(
        &mut self,
        (basis, pool): (&BasisSet, &HostPool),
        held: &mut Held<'_>,
        (d_ao, field_connection): (&[f64], &mut [f64]),
        s_x: &[f64],
        (c, n, m): (&impl DeviceSlice<f64>, usize, usize),
    ) -> Status {
        let _field = scope!(info, "field");
        let (n2, m2) = (n * n, m * m);
        let [r, product, h] = &mut self.device;
        let mut h_sd = self.h_sd.take().expect("S and D's host end is home");
        let (s, d) = h_sd.split_at_mut(n2);
        pool.install(|| overlap_into(basis, &mut s[..triangle_len(n)]));
        unpack_lower(n, s);
        d[..n2].copy_from_slice(&d_ao[..n2]);
        let gpu = held.gpu(GPU0);
        self.h_sd = Some(turn_read!(
            gpu.stream().upload(&mut part_mut(r, 0, 2 * n2), h_sd)?
        )?);
        // In range: as `integrals`'.
        let (ni, mi) = (as_i32(n)?, as_i32(m)?);
        let (sd, mut t) = split_at_mut(r, 2 * n2);
        let (s, d, nm) = (part(&sd, 0, n2), part(&sd, n2, n2), n * m);
        // T = S C, P = D T, T = S P, then γ = Cᵀ T over P's place.
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            mi,
            ni,
            1.0,
            &s,
            ni,
            c,
            ni,
            0.0,
            &mut part_mut(&mut t, 0, nm),
            ni,
        )?;
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            mi,
            ni,
            1.0,
            &d,
            ni,
            &part(&t, 0, nm),
            ni,
            0.0,
            &mut part_mut(product, 0, nm),
            ni,
        )?;
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            mi,
            ni,
            1.0,
            &s,
            ni,
            &part(product, 0, nm),
            ni,
            0.0,
            &mut part_mut(&mut t, 0, nm),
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
            &part(&t, 0, nm),
            ni,
            0.0,
            &mut part_mut(product, 0, m2),
            mi,
        )?;
        for k in 0..DIPOLE {
            gpu.gemm(
                OP_N,
                OP_N,
                mi,
                mi,
                mi,
                1.0,
                &part(h, k * m2, m2),
                mi,
                &part(product, 0, m2),
                mi,
                0.0,
                &mut part_mut(&mut self.f, k * m2, m2),
                mi,
            )?;
        }
        let home = self.h_g.take().expect("F^[F]'s host end is home");
        let read = gpu
            .stream()
            .download(home, &part(&self.f, 0, DIPOLE * m2))?;
        let h_g = turn_read!(read)?;
        connection(
            held,
            &mut self.device,
            (&mut self.h_f, &mut self.h_w),
            (c, n, m),
            (&h_g[..DIPOLE * m2], s_x),
            field_connection,
        )?;
        self.h_g = Some(h_g);
        Ok(())
    }
}

/// Returns the columns of a stack of `n_atom` atoms: a coordinate each, then
/// the dipole's three field components, last in every stack.
///
/// The field's components are those which the CASSCF Hessian of any
/// `[casscf]` carries (`docs/casscf_hessian.md`, "The dipole derivative"):
/// one root, a state average's root at any fixed weights, and with
/// `dynamic_weights_beta`.
#[must_use]
pub fn stack_columns(n_atom: usize) -> usize {
    3 * n_atom + DIPOLE
}
