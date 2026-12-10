//! A state average's root in `casscf_hessian_response`
//! (`docs/casscf_hessian.md`, "The state-averaged Hessian"): past the CP
//! columns Λ, its four response terms by name ([`RESPONSE_TERMS`]),
//!
//! ```text
//! L_xλ Λ        = (G_I^x + I^x z) · λ^y          sa_terms::Tenants::lxl
//! Λᵀ ∇²E_I Λ    = λ^x · H_I λ^y                  RelaxedHessian::apply_coupled at e_I
//! Λᵀ T(·, Λ, z) = λ^x · T(·, λ^y, z)             ThirdDerivative::apply
//! ΔH_I          = 2 Σ_s ℋ^x_Is ℋ^y_Is / (E_I − E_s)  root_rotation::Tenants::run
//! ```
//!
//! the last over the pairs of equal weights holding root I
//! (`docs/casscf_hessian.md`, "Root rotations"), zero when none is;
//! the operator at `casscf_response`'s z built once for both of its
//! uses; root I's own parameter Hessian has its CI rows times `2 w_r` and
//! its Θ rows times `2 (w_r − w_s)` at the one-hot weights, the rows'
//! scale [`RelaxedHessian::apply_coupled`] leaves out. In a module of its
//! own beside the step, which would pass its length's cap with it.

use fb_basis::BasisSet;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch};
use fb_core_gpu::device::{Part, part, part_mut, split_at_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_integrals_host::df_metric_hessian::metric_first_gather;
use fb_integrals_host::one_electron_derivative::overlap_derivative_into;
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::root_rotation;
use fb_mcscf::sa_terms::{self, Rhs};
use fb_mcscf::third_derivative::{self, ThirdDerivative};
use fb_mcscf::zvector::rotating_pairs;

use super::cp::SaSpans;
use super::field::Field;
use super::sa_field::Columns;
use super::tenants::core_first;
use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::casscf::gradient::response::CasscfResponseOutput;
use crate::steps::hessian_response::DIPOLE;
use crate::steps::hessian_shell::{HessianShellOutput, holds_first_derivatives};

/// The response terms of a state average's root, in the order
/// [`CasscfHessianResponseOutput::terms`](super::files::CasscfHessianResponseOutput::terms)
/// holds them.
pub(super) const RESPONSE_TERMS: [&str; 4] =
    ["lxlambda_lambda", "root_hessian", "third", "rotation"];

/// [`SaSpans`] carved, each host end home until its read.
pub(super) struct Sa<'a> {
    walk: derivative::Tenants<'a>,
    op: third_derivative::Tenants<'a>,
    terms: sa_terms::Tenants<'a>,
    pub(super) rotation: root_rotation::Tenants<'a>,
    m1: DeviceScratch<'a, f64>,
    z: DeviceScratch<'a, f64>,
    v: DeviceScratch<'a, f64>,
    y: DeviceScratch<'a, f64>,
    h_m1: Option<PinnedScratch<'a, f64>>,
    h_sx: PinnedScratch<'a, f64>,
    h_hx: PinnedScratch<'a, f64>,
    h_vx: PinnedScratch<'a, f64>,
    h_z_o: Option<PinnedScratch<'a, f64>>,
    h_z_c: Option<PinnedScratch<'a, f64>>,
    h_z: Option<PinnedScratch<'a, f64>>,
    h_io: Option<PinnedScratch<'a, f64>>,
    h_lxl: PinnedScratch<'a, f64>,
    pub(super) h_coupling: PinnedScratch<'a, f64>,
    pub(super) h_theta: PinnedScratch<'a, f64>,
    pub(super) h_term: PinnedScratch<'a, f64>,
    field: Option<Field<'a>>,
    h_lxf: PinnedScratch<'a, f64>,
    pub(super) h_squares: Option<PinnedScratch<'a, f64>>,
}

impl SaSpans {
    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    pub(super) fn carve<'a>(self, scratch: &'a Lease<'_>) -> Sa<'a> {
        let (dev, pin) = (
            |span| scratch.device(GPU0, span),
            |span| scratch.pinned(GPU0, span),
        );
        Sa {
            walk: self.walk.carve(scratch),
            op: self.op.carve(scratch),
            terms: self.terms.carve(scratch),
            rotation: self.rotation.carve(scratch),
            m1: dev(self.m1),
            z: dev(self.z),
            v: dev(self.v),
            y: dev(self.y),
            h_m1: Some(pin(self.h_m1)),
            h_sx: pin(self.h_sx),
            h_hx: pin(self.h_hx),
            h_vx: pin(self.h_vx),
            h_z_o: Some(pin(self.h_z_o)),
            h_z_c: Some(pin(self.h_z_c)),
            h_z: Some(pin(self.h_z)),
            h_io: Some(pin(self.h_io)),
            h_lxl: pin(self.h_lxl),
            h_coupling: pin(self.h_coupling),
            h_theta: pin(self.h_theta),
            h_term: pin(self.h_term),
            field: self.field.map(|spans| spans.carve(scratch)),
            h_lxf: pin(self.h_lxf),
            h_squares: Some(pin(self.h_squares)),
        }
    }
}

impl Sa<'_> {
    /// Root I's Λᵀ ∇²E_I Λ into `into` (`(x, y)` at `x 3 n_atom + y`):
    /// `relaxed`, H at root I's RDMs and Fock and H̃ at the average's
    /// weights moved to the one-hot `one_hot`, its coupled product over Λ
    /// in batches of `k` columns, each column's rows scaled to the
    /// energy's (CI rows `2 w_r`, Θ rows `2 (w_r − w_s)` at `one_hot`) and
    /// paired with every column of Λ. `weights` are the average's, which
    /// name Θ's pairs.
    ///
    /// # Errors
    /// The product's, an enqueue's or a read's failure.
    ///
    /// # Panics
    /// If an earlier call failed partway, which took a host end with it.
    pub(super) fn root_hessian(
        &mut self,
        held: &mut Held<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        (lambda, k): (&Columns<'_>, usize),
        (weights, one_hot): (&[f64], &[f64]),
        into: &mut [f64],
    ) -> Status {
        let (o, c, p) = (lambda.count, lambda.rows, lambda.pairs);
        let n3 = lambda.orbital.len() / o;
        let dim = c / one_hot.len();
        // Θ's pairs and each one's scale 2 (w_r − w_s) at the one-hot weights.
        let r = one_hot.len();
        let scale = |at: usize| {
            let mut pairs = (0..r)
                .flat_map(|low| (low + 1..r).map(move |high| (low, high)))
                .zip(rotating_pairs(weights))
                .filter_map(|(pair, rotates)| rotates.then_some(pair));
            pairs
                .nth(at)
                .map_or(0.0, |(low, high)| 2.0 * (one_hot[low] - one_hot[high]))
        };
        into.fill(0.0);
        for first in (0..n3).step_by(k) {
            let kk = k.min(n3 - first);
            let on = held.gpu(GPU0).stream();
            let mut io = self.h_io.take().expect("the block's host end is home");
            io[..kk * o].copy_from_slice(&lambda.orbital[first * o..][..kk * o]);
            io[kk * o..kk * (o + c)].copy_from_slice(&lambda.ci[first * c..][..kk * c]);
            io = turn_read!(on.upload(&mut part_mut(&mut self.v, 0, kk * (o + c)), io)?)?;
            let (rows, _) = io.split_at_mut(kk * p);
            let mut y = part_mut(&mut self.y, 0, kk * (o + c));
            let (mut y_o, mut y_c) = split_at_mut(&mut y, kk * o);
            relaxed.apply_coupled(
                held,
                kk,
                (
                    &part(&self.v, 0, kk * o),
                    &part(&self.v, kk * o, kk * c),
                    &lambda.theta[first * p..][..kk * p],
                ),
                (&mut y_o, &mut y_c, rows),
            )?;
            for (j, y) in (first..first + kk).enumerate() {
                for x in 0..n3 {
                    into[x * n3 + y] += (0..p)
                        .map(|at| lambda.theta[x * p + at] * scale(at) * io[j * p + at])
                        .sum::<f64>();
                }
            }
            let on = held.gpu(GPU0).stream();
            io = turn_read!(on.download(io, &part(&self.y, 0, kk * (o + c)))?)?;
            for (j, y) in (first..first + kk).enumerate() {
                let (y_o, y_c) = (&io[j * o..][..o], &io[kk * o + j * c..][..c]);
                for x in 0..n3 {
                    let orbital: f64 = (lambda.orbital[x * o..][..o].iter())
                        .zip(y_o)
                        .map(|(u, v)| u * v)
                        .sum();
                    let ci: f64 = (lambda.ci[x * c..][..c].iter())
                        .zip(y_c)
                        .enumerate()
                        .map(|(at, (u, v))| 2.0 * one_hot[at / dim] * u * v)
                        .sum();
                    into[x * n3 + y] += orbital + ci;
                }
            }
            self.h_io = Some(io);
        }
        Ok(())
    }

    /// The operator's two terms (the module doc's) into `lxl` and `third`
    /// (`(x, y)` at `x n_x + y` each, x over the `3 n_atom` coordinates and
    /// y over Λ's `n_x` columns, of the field's three last where it runs),
    /// and where it runs λ^xᵀ L_λF into `lxf` (`(x, c)` at `3 x + c`): S^x, h^x and M¹ from
    /// `hessian_shell`'s store (built here past its host cap), z from
    /// `response` in the operator's layout, [`ThirdDerivative::new`] there
    /// at the `point`'s C, h, sets and roots at `weights`, Λᵀ T(·, Λ, z) by
    /// [`ThirdDerivative::apply`] in batches of `k` columns, then L_xλ by
    /// [`sa_terms::Tenants::lxl`] over the same operator with `rhs`, root
    /// I's one-hot stacks (their coordinates' columns), and L_xλ Λ; where
    /// the field runs, h^F at C on gpu0 and [`sa_terms::Tenants::lxf`] over
    /// the same operator with `rhs`' field columns, then λ^x · L_λF.
    ///
    /// # Errors
    /// The parts' and a read's.
    ///
    /// # Panics
    /// If an earlier call failed partway, which took a host end with it.
    #[allow(
        clippy::too_many_arguments,
        clippy::type_complexity,
        reason = "the manager's passes, the point, z, Λ, the stacks and the two terms"
    )]
    #[allow(
        clippy::too_many_lines,
        reason = "the integrals, z, then the two terms"
    )]
    pub(super) fn operator_terms(
        &mut self,
        manager: &EriManager,
        (shared, (dims, (basis, aux))): (&Shared, (&EriDims, (&BasisSet, &BasisSet))),
        held: &mut Held<'_>,
        (store, response): (&HessianShellOutput, &CasscfResponseOutput),
        (c, h, sets, roots, weights): (
            Part<'_, f64>,
            Part<'_, f64>,
            (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
            Part<'_, f64>,
            &[f64],
        ),
        (lambda, k): (&Columns<'_>, usize),
        rhs: &Rhs<'_>,
        (lxl, third, lxf): (&mut [f64], &mut [f64], &mut [f64]),
    ) -> Status {
        let (o, size) = (lambda.count, lambda.size());
        let (n_atom, nx) = (shared.dims.n_atom, lambda.orbital.len() / o);
        let n3 = 3 * n_atom;
        let integrals = scope!(info, "integrals");
        // M¹ and every coordinate's S^x and h^x.
        let layout = store.layout();
        let charges = (!holds_first_derivatives(shared)).then(|| point_charges(&shared.molecule));
        let every = 0..n_atom;
        let mut h_m1 = self.h_m1.take().expect("M¹'s host end is home");
        let h_sx = &mut self.h_sx;
        let (h_hx, h_vx) = (&mut self.h_hx, &mut self.h_vx);
        shared.host_pool().install(|| {
            metric_first_gather(aux, store.metric_first(), &mut h_m1);
            match &charges {
                Some(_) => overlap_derivative_into(basis, every.clone(), h_sx),
                None => layout.gather_invariant(store.overlap_first(), every.clone(), h_sx),
            }
            core_first(shared, (store, charges.as_deref()), &every, (h_hx, h_vx));
        });
        // z in the operator's layout: z_o, z_c, then Θ where it rotates.
        let (z_o, z_c) = response.z();
        let on = held.gpu(GPU0).stream();
        let reads = on
            .download(
                self.h_z_o.take().expect("z_o's read is home"),
                &part(z_o, 0, o),
            )?
            .join(on.download(
                self.h_z_c.take().expect("z_c's read is home"),
                &part(z_c, 0, lambda.rows),
            )?)?;
        let (h_z_o, h_z_c) = turn_read!(reads)?;
        let mut z = self.h_z.take().expect("z's host end is home");
        z[..o].copy_from_slice(&h_z_o[..o]);
        z[o..o + lambda.rows].copy_from_slice(&h_z_c[..lambda.rows]);
        let mut slot = o + lambda.rows;
        for (value, rotates) in response.theta().iter().zip(rotating_pairs(weights)) {
            if rotates {
                z[slot] = *value;
                slot += 1;
            }
        }
        drop(on.upload(&mut self.m1, h_m1)?);
        self.h_z = Some(turn_read!(on.upload(&mut self.z, z)?)?);
        drop(integrals);

        let terms = scope!(info, "third");
        let mut op = ThirdDerivative::new(
            manager,
            (dims, basis),
            held,
            (c, h),
            sets,
            (roots, weights),
            part(&self.z, 0, size),
            &mut self.op,
        )?;
        for first in (0..nx).step_by(k) {
            let kk = k.min(nx - first);
            let mut io = self.h_io.take().expect("the block's host end is home");
            for (j, x) in (first..first + kk).enumerate() {
                lambda.pack(x, &mut io[j * size..(j + 1) * size]);
            }
            let on = held.gpu(GPU0).stream();
            io = turn_read!(on.upload(&mut part_mut(&mut self.v, 0, kk * size), io)?)?;
            op.apply(
                held,
                kk,
                &part(&self.v, 0, kk * size),
                &mut part_mut(&mut self.y, 0, kk * size),
            )?;
            let on = held.gpu(GPU0).stream();
            io = turn_read!(on.download(io, &part(&self.y, 0, kk * size))?)?;
            for (j, y) in (first..first + kk).enumerate() {
                for x in 0..n3 {
                    third[x * nx + y] = lambda.dot(x, &io[j * size..(j + 1) * size]);
                }
            }
            self.h_io = Some(io);
        }
        drop(terms);

        let _lxl = scope!(info, "lxl");
        // The stacks' coordinates' columns, and the field's past them.
        let columns = rhs.orbital.len() / o;
        let parts = [rhs.orbital, rhs.ci, rhs.theta].map(|stack| {
            let per = stack.len() / columns;
            stack.split_at(n3 * per)
        });
        let coordinates = Rhs {
            orbital: parts[0].0,
            ci: parts[1].0,
            theta: parts[2].0,
            weights: rhs.weights,
        };
        let field_rhs = (columns > n3).then(|| Rhs {
            orbital: parts[0].1,
            ci: parts[1].1,
            theta: parts[2].1,
            weights: rhs.weights,
        });
        let q = dims.n_aux;
        self.terms.lxl(
            manager,
            (dims, (basis, aux)),
            held,
            (&mut self.walk, &mut op),
            (&self.h_sx[..], &self.h_hx[..]),
            part(&self.m1, 0, 3 * q * q),
            c,
            Some(&coordinates),
            &mut self.h_lxl[..n3 * size],
        )?;
        for x in 0..n3 {
            for y in 0..nx {
                lxl[x * nx + y] = lambda.dot(y, &self.h_lxl[x * size..(x + 1) * size]);
            }
        }
        let (Some(field), Some(rhs)) = (&mut self.field, field_rhs) else {
            return Ok(());
        };
        let (n, m) = (shared.dims.n_ao, shared.dims.n_ao);
        let h_f = field.integrals(shared, held, (&c, n, m))?;
        let into = &mut self.h_lxf[..DIPOLE * size];
        self.terms.lxf(held, &mut op, h_f, Some(&rhs), into)?;
        for (at, e) in lxf.iter_mut().enumerate() {
            let (x, c) = (at / DIPOLE, at % DIPOLE);
            *e = lambda.dot(x, &self.h_lxf[c * size..(c + 1) * size]);
        }
        Ok(())
    }
}
