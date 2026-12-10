//! `casscf_df_hessian`'s field (`docs/casscf_hessian.md`, "The dipole
//! derivative"), of one root and of a state average's root at distinct
//! fixed weights ([`fields`]): h^F = Cᵀ r_c C, the integrals
//! [`derivative::Tenants::field`] takes into the stacks' last three
//! columns ([`Field::stacks`]), and the field's connection −Σ W^F S^x, of
//! one root at the field call's F^\[F\] and at a state average at h^F γ,
//! γ = Cᵀ S D S C the Lagrangian's relaxed density in the MO basis
//! ([`Field::relaxed`]), in a module of their own beside the step's body,
//! which would pass its length's cap with them.

use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, triangle_len};
use fb_core_gpu::device::{DeviceSlice, part, part_mut, split_at_mut};
use fb_core_gpu::flow::{Held, unpack_lower_in_place};
use fb_core_gpu::{scope, turn_read};
use fb_integrals_host::s_overlap::overlap_into;
use fb_mcscf::derivative::{self, Point};
use fb_mcscf::solve::resolved;
use fb_mcscf::zvector::rotating_pairs;

use super::CasscfDfHessianOutput;
use super::field_products::{Device, connection, integrals};
use super::tenants::FieldSpans;
use super::walk::{Targets, Which};
use crate::bus::{Config, Shared};
use crate::steps::casscf::CasscfStep;
use crate::steps::hessian_response::DIPOLE;
use crate::steps::{GPU0, OP_N, OP_T};

/// [`FieldSpans`] carved, each host end home until its read.
pub(super) struct Field<'a> {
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
    pub(super) fn new(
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
    pub(super) fn carve<'a>(self, scratch: &'a Lease<'_>) -> Field<'a> {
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
    /// on root I, F^\[F\] and the root's own stacks): h^F
    /// ([`integrals`]) at the orbitals `c`, `n_ao × n_mo`, then
    /// [`derivative::Tenants::field`] at each run's point on `run`'s
    /// tenants and `sigma` over `sets`; of one root then [`connection`] at
    /// the field call's F^\[F\] against every coordinate's S^x of `s_x`,
    /// into the step's `Output`. Its scope `field`.
    ///
    /// # Errors
    /// An enqueue's, a product's or a read's failure.
    ///
    /// # Panics
    /// If a host end is not home: an earlier call failed partway.
    #[allow(
        clippy::type_complexity,
        reason = "the walk's tenants, the sigma, the strings and the runs"
    )]
    pub(super) fn stacks(
        &mut self,
        shared: &Shared,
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
    ) -> Status {
        let _field = scope!(info, "field");
        let (m2, n3) = (m * m, 3 * shared.dims.n_atom);
        let h_field = self.integrals(shared, held, (c, n, m))?;
        let columns = n3..n3 + DIPOLE;
        for (which, point) in runs {
            run.field(
                held.gpu(GPU0),
                (&mut *sigma, sets),
                h_field,
                point,
                &mut targets.stacks(*which, &columns, (m2, point.weights.len().pow(2))),
            )?;
        }
        if !matches!(runs, [(Which::Single, _)]) {
            return Ok(());
        }
        let out = targets.out();
        connection(
            held,
            &mut self.device,
            (self.h_f.take(), self.h_w.take()),
            (c, n, m),
            (&out.fock[n3 * m2..], s_x),
            &mut out.field_connection,
        )
    }

    /// h^F = Cᵀ r_c C of the three components on the host, `n_mo²` each
    /// ([`integrals`]), at the orbitals `c`, `n_ao × n_mo`, and on gpu0 in
    /// the tenants', which [`Self::relaxed`] reads.
    ///
    /// # Errors
    /// An enqueue's, a product's or the read's failure.
    ///
    /// # Panics
    /// If a host end is not home: an earlier call spent it.
    pub(super) fn integrals(
        &mut self,
        shared: &Shared,
        held: &mut Held<'_>,
        (c, n, m): (&impl DeviceSlice<f64>, usize, usize),
    ) -> Result<&[f64]> {
        let homes = (
            self.h_r.take().expect("r_c's host end is home"),
            self.h_h.take().expect("h^F's host end is home"),
        );
        let h_field = integrals(shared, held, &mut self.device, homes, (c, n, m))?;
        Ok(&self.h_h.insert(h_field)[..DIPOLE * m * m])
    }

    /// A state average's field connection into `out`, after the passes
    /// that leave the Lagrangian's relaxed D^AO in it: S on the host pool,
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
    pub(super) fn relaxed(
        &mut self,
        shared: &Shared,
        held: &mut Held<'_>,
        out: &mut CasscfDfHessianOutput,
        s_x: &[f64],
        (c, n, m): (&impl DeviceSlice<f64>, usize, usize),
    ) -> Status {
        let _field = scope!(info, "field");
        let (n2, m2) = (n * n, m * m);
        let [r, product, h] = &mut self.device;
        let mut h_sd = self.h_sd.take().expect("S and D's host end is home");
        let (s, d) = h_sd.split_at_mut(n2);
        shared
            .host_pool()
            .install(|| overlap_into(&shared.basis, &mut s[..triangle_len(n)]));
        unpack_lower_in_place(n, s);
        d[..n2].copy_from_slice(out.d());
        let gpu = held.gpu(GPU0);
        self.h_sd = Some(turn_read!(
            gpu.stream().upload(&mut part_mut(r, 0, 2 * n2), h_sd)?
        )?);
        // In range: as `integrals`'.
        let (ni, mi) = (n as i32, m as i32);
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
            (self.h_f.take(), self.h_w.take()),
            (c, n, m),
            (&h_g[..DIPOLE * m2], s_x),
            &mut out.field_connection,
        )?;
        self.h_g = Some(h_g);
        Ok(())
    }
}

/// The field components whose CP columns the CASSCF Hessian of
/// `config`'s `[casscf]` carries (`docs/casscf_hessian.md`, "The dipole
/// derivative"): the dipole's three, last in every stack, of one root and
/// of a state average's root at distinct fixed weights; none at a pair of
/// equal weights (#3301) or with `dynamic_weights_beta` (#3117), whose
/// dipole derivative is not yet written, nor where setup refuses the
/// weights first.
pub(crate) fn fields(config: &Config) -> usize {
    let casscf = config.options::<CasscfStep>();
    let r = casscf.nroots;
    if r == 1 {
        return DIPOLE;
    }
    let dynamic = casscf.dynamic_weights_beta.is_some();
    match resolved(&casscf.weights, r, None) {
        Ok(weights) if carries(&weights, dynamic) => DIPOLE,
        _ => 0,
    }
}

/// Whether the field's columns run at the average's `weights`, with
/// `dynamic` weights or not ([`fields`]): one root, or every pair's
/// weights distinct and fixed.
pub(super) fn carries(weights: &[f64], dynamic: bool) -> bool {
    weights.len() == 1 || (!dynamic && rotating_pairs(weights).all(|p| p))
}

/// The columns of a stack of `n_atom` atoms under `config`: a coordinate
/// each, then [`fields`]' components.
pub(crate) fn stack_columns(config: &Config, n_atom: usize) -> usize {
    3 * n_atom + fields(config)
}
