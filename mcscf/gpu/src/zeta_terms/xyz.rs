//! Computes ζ's skeleton third share ∂³T/∂R∂R∂R at fixed parameters, the
//! group k = 3 of T's third path derivative (`docs/nevpt2_cubic.md`, "A QD
//! state"), on gpu0.
//!
//! ζ's term T is its full third path derivative. T is energy-like and affine
//! in the RDMs at a fixed core whose share drops, so ∂³T/∂R³ is eq. exyz
//! (`docs/casscf_cubic.md`, "The state-specific cubic") whole at T's density
//! 𝔡_T = (γ^ζ, Γ^ζ, ω = 0), the folded transition RDMs
//! [`Tenants::polarized`](super::Tenants::polarized) leaves:
//!
//! | Part | Built |
//! |---|---|
//! | eq. exyz less `Σ_(xy\|z) 2⟨F[I^(xy)], τ^z⟩` | [`df_cubic::k3`] at 𝔡_T, over what [`Tenants::lxy`](super::Tenants::lxy) leaves at it: the store and its partner, W_PQ, D^AO, and the polarized F\[I^(x)\] |
//! | `Σ_(xy\|z) 2⟨F[I^(xy)], τ^z⟩`, the term k3 leaves to k = 2 | ⟨I^(xy), 𝔡_T ∘ τ^z⟩ for each z, τ^z = −½ Cᵀ S^z C: [`k2::Tenants::build`] over two explicit-only values ([`FirstOrder::transformed`]), the polarized roots' RDMs with weights ±½, then [`k2::split`] |
//!
//! **The moved term at ω = 0.** The transformed density's explicit pass
//! takes its base at ω = 1. Half the difference of the two signs' RDMs at
//! c ± C S is 𝔡_T, and their core parts are equal, so the two values at
//! ±½ are 𝔡_T ∘ τ^z with the core cancelled, as the module's "The
//! polarized roots" folds every other part. V_nn is in no part: k3's
//! ω V_nn^xyz is zero at ω = 0.
//!
//! **Its scratch is the caller's step scratch**, laid out by
//! [`Spans::new`] in `mem_budget` and carved once a body
//! ([`Spans::carve`]): on gpu0 S^z, S^z C and τ^z, and [`k2::Spans`];
//! pinned S^z's host end, the rotated explicit pass's store and partner
//! (`n_aux n_occ n_mo` each) and a coordinate's ⟨I^(xy), 𝔡_T ∘ τ^z⟩.
//! [`df_cubic::k3`]'s own spans are the caller's [`K3Spans`].

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::v_potential_en::{PointCharge, point_charges};

use super::{GPU0, Polarized, Tenants as Share};
use crate::cubic::densities::FirstOrder;
use crate::cubic::k2::{self, Weighted};
use crate::df_cubic::{self, K3Inputs, K3Spans};
use crate::df_hessian::FirstDerivatives;
use crate::{OP_N, OP_T, exy, hessian_explicit, home};

/// What a layout is for: `n_ao`, `n_mo` and the atoms.
#[derive(Clone, Copy)]
struct Shape {
    n: usize,
    m: usize,
    atoms: usize,
}

/// The moved term's tenants of the caller's step scratch on gpu0 (the
/// module's "Its scratch").
pub struct Spans {
    shape: Shape,
    overlap: Span<f64>,
    half: Span<f64>,
    tau: Span<f64>,
    run: k2::Spans,
    h_io: Span<f64>,
    h_store: Span<f64>,
    h_partner: Span<f64>,
    h_exy: Span<f64>,
}

/// [`Spans`]' tenants carved for one body ([`Spans::carve`]).
pub struct Tenants<'a> {
    shape: Shape,
    overlap: DeviceScratch<'a, f64>,
    half: DeviceScratch<'a, f64>,
    tau: DeviceScratch<'a, f64>,
    run: k2::Tenants<'a>,
    h_io: Option<PinnedScratch<'a, f64>>,
    h_store: PinnedScratch<'a, f64>,
    h_partner: PinnedScratch<'a, f64>,
    h_exy: PinnedScratch<'a, f64>,
}

impl Spans {
    /// The layout for `n_atom` atoms at `(n_mo, n_core, n_act)` orbitals of
    /// the manager of `dims`, the next tenants of `device` and `pinned`.
    #[must_use]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        n_atom: usize,
        (n_mo, n_core, n_act): (usize, usize, usize),
    ) -> Spans {
        let (n, m, q) = (dims.n_ao, n_mo, dims.n_aux);
        let (o, n3) = (n_core + n_act, 3 * n_atom);
        Spans {
            shape: Shape {
                n,
                m,
                atoms: n_atom,
            },
            overlap: device.span(n * n),
            half: device.span(n * m),
            tau: device.span(m * m),
            run: k2::Spans::new(
                (&mut *device, &mut *pinned),
                dims,
                n_atom,
                (m, n_core, n_act),
            ),
            h_io: pinned.span(n * n),
            h_store: pinned.span(q * o * m),
            h_partner: pinned.span(q * o * m),
            h_exy: pinned.span(n3 * n3),
        }
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        Tenants {
            shape: self.shape,
            overlap: scratch.device(GPU0, self.overlap),
            half: scratch.device(GPU0, self.half),
            tau: scratch.device(GPU0, self.tau),
            run: self.run.carve(scratch),
            h_io: Some(scratch.pinned(GPU0, self.h_io)),
            h_store: scratch.pinned(GPU0, self.h_store),
            h_partner: scratch.pinned(GPU0, self.h_partner),
            h_exy: scratch.pinned(GPU0, self.h_exy),
        }
    }
}

impl Share<'_> {
    /// ∂³T/∂R∂R∂R at fixed parameters (the module's two parts) into `out`,
    /// `(3 n_atom)³` at `(x 3 n_atom + y) 3 n_atom + z`, hartree/bohr³,
    /// which it overwrites. It reads what [`Self::lxy`] leaves at the same
    /// ζ, point and manager: `polarized`, the tenants' store, partner and
    /// both signs' RDMs, and `(w_pq, densities)`, the explicit pass's W_PQ
    /// (`n_aux²`) and the connection's D^AO then W (`n_ao²` each, W not
    /// read). `k3` are [`df_cubic::k3`]'s spans carved from `scratch`, and
    /// `(pool, first)` its host derivatives. `explicit` is laid out with
    /// its rotation for every atom, `connection` and `moved` for these
    /// orbitals and every atom; `(h, c)` are the AO core Hamiltonian and
    /// the orbitals on gpu0, `fit` the metric and M¹ on gpu0, and `s_x`
    /// every coordinate's AO S^x on the host. The manager is made at a least
    /// holding [`df_cubic::k3_least`]'s and
    /// [`hessian_explicit::rotated_least`]'s; its passes are over every GPU
    /// with the GPU guards and the manager's in `held`.
    ///
    /// # Errors
    /// [`df_cubic::k3`]'s (`Unsupported` for a basis past the cubic or the
    /// derivative kernels, before anything is launched) and
    /// [`k2::Tenants::build`]'s, and an enqueue's or a read's.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If an earlier read through the tenants failed,
    /// which took its host end with it.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao) && eq!(self.shape.q, dims.n_aux)
            && eq!(self.shape.n_atom, bases.0.natoms() as usize)
            && eq!(moved.shape.n, dims.n_ao) && eq!(moved.shape.m, self.shape.m)
            && eq!(moved.shape.atoms, self.shape.n_atom),
        "the spans were laid out for this manager, these orbitals and this molecule"
    )]
    #[debug_requires(
        eq!(h_c.0.len(), dims.n_ao * dims.n_ao) && eq!(h_c.1.len(), dims.n_ao * self.shape.m)
            && eq!(s_x.len(), 3 * self.shape.n_atom * dims.n_ao * dims.n_ao),
        "h is n_ao², C n_ao × n_mo and S^x every coordinate's AO blocks"
    )]
    #[debug_requires(
        eq!(polarized.gamma.len(), self.shape.a * self.shape.a)
            && eq!(polarized.gamma2.len(), self.shape.a.pow(4))
            && eq!(polarized.stacks.fock.len(), 3 * self.shape.n_atom * self.shape.m * self.shape.m),
        "γ^ζ is n_act², Γ^ζ n_act⁴ and F^[x] every coordinate's"
    )]
    #[debug_requires(
        eq!(w_pq.len(), dims.n_aux * dims.n_aux)
            && eq!(densities.len(), 2 * dims.n_ao * dims.n_ao)
            && eq!(out.len(), (3 * self.shape.n_atom).pow(3)),
        "W_PQ is n_aux², D and W n_ao² each, and out (3 n_atom)³"
    )]
    #[debug_requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao)) && fits_i32!(dims.n_ao.checked_mul(self.shape.m)),
        "n_ao² and n_ao n_mo are 32-bit extents"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's passes, k3's spans and host derivatives, the three parts' tenants, \
                  the integrals, the fit, the polarized halves, lxy's pieces and out"
    )]
    #[track_caller]
    pub fn lxyz(
        &mut self,
        manager: &EriManager,
        (dims, bases, molecule): (&EriDims, (&BasisSet, &BasisSet), &Molecule),
        held: &mut Held<'_>,
        (k3, scratch): (K3Spans, &Lease<'_>),
        (pool, first): (&HostPool, &dyn FirstDerivatives),
        (explicit, connection, moved): (
            &mut hessian_explicit::Tenants<'_>,
            &mut exy::Tenants<'_>,
            &mut Tenants<'_>,
        ),
        h_c: (Part<'_, f64>, Part<'_, f64>),
        fit: (Part<'_, f64>, Part<'_, f64>),
        s_x: &[f64],
        polarized: &Polarized<'_>,
        (w_pq, densities): (&[f64], &[f64]),
        out: &mut [f64],
    ) -> Status {
        self.k3(
            manager,
            (dims, bases, molecule),
            held,
            (k3, scratch),
            (pool, first),
            h_c,
            fit.0,
            polarized,
            (w_pq, densities),
            out,
        )?;
        self.moved(
            manager,
            (dims, bases),
            held,
            (explicit, connection, moved),
            (h_c.0, h_c.1),
            fit,
            (s_x, &point_charges(molecule)),
            out,
        )
    }

    /// [`Self::lxyz`]'s first part into `out`, which it overwrites: eq.
    /// exyz less the moved term, [`df_cubic::k3`] at 𝔡_T, of its inputs.
    ///
    /// # Errors
    /// [`df_cubic::k3`]'s.
    ///
    /// # Panics
    /// As [`df_cubic::k3`]'s.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao) && eq!(self.shape.q, dims.n_aux)
            && eq!(self.shape.n_atom, bases.0.natoms() as usize)
            && eq!(out.len(), (3 * self.shape.n_atom).pow(3)),
        "the spans were laid out for this manager and molecule, and out (3 n_atom)³"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "k3's spans and host derivatives, the integrals, the metric, the polarized \
                  halves, lxy's pieces and out"
    )]
    #[track_caller]
    pub fn k3(
        &self,
        manager: &EriManager,
        (dims, bases, molecule): (&EriDims, (&BasisSet, &BasisSet), &Molecule),
        held: &mut Held<'_>,
        (k3, scratch): (K3Spans, &Lease<'_>),
        (pool, first): (&HostPool, &dyn FirstDerivatives),
        h_c: (Part<'_, f64>, Part<'_, f64>),
        metric: Part<'_, f64>,
        polarized: &Polarized<'_>,
        (w_pq, densities): (&[f64], &[f64]),
        out: &mut [f64],
    ) -> Status {
        let super::Shape {
            nc, a, q, n_atom, ..
        } = self.shape;
        let side = q * (nc + a) * (nc + a);
        df_cubic::k3(
            manager,
            dims,
            held,
            (k3, scratch),
            (pool, first),
            &K3Inputs {
                basis: bases,
                molecule,
                h_c,
                metric,
                rdms: (&*polarized.gamma, &*polarized.gamma2, 0.0),
                store: (&self.h_store[..side], &self.h_partner[..side]),
                w_pq,
                densities,
                fock_x: &*polarized.stacks.fock,
            },
            0..3 * n_atom,
            out,
        )
    }

    /// The moved term `Σ_(xy|z) 2⟨F[I^(xy)], τ^z⟩` at 𝔡_T added onto `out`,
    /// `(3 n_atom)³` as [`Self::lxyz`]'s: the term [`Self::k3`] leaves,
    /// which a caller whose k = 3 is [`df_cubic::k3`]'s at another density
    /// holding 𝔡_T still owes. It reads both signs' RDMs
    /// [`Self::lxy`] leaves; the rest are [`Self::lxyz`]'s, `charges` the
    /// nuclei's.
    ///
    /// # Errors
    /// [`k2::Tenants::build`]'s, and an enqueue's or a read's.
    ///
    /// # Panics
    /// As [`k2::Tenants::build`]'s. If an earlier read through the tenants
    /// failed, which took its host end with it.
    #[debug_requires(
        eq!(moved.shape.n, dims.n_ao) && eq!(moved.shape.m, self.shape.m)
            && eq!(moved.shape.atoms, self.shape.n_atom),
        "the spans were laid out for this manager, these orbitals and this molecule"
    )]
    #[debug_requires(
        eq!(h.len(), dims.n_ao * dims.n_ao) && eq!(c.len(), dims.n_ao * self.shape.m)
            && eq!(s_x.len(), 3 * self.shape.n_atom * dims.n_ao * dims.n_ao)
            && eq!(out.len(), (3 * self.shape.n_atom).pow(3)),
        "h is n_ao², C n_ao × n_mo, S^x every coordinate's AO blocks and out (3 n_atom)³"
    )]
    #[debug_requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao)) && fits_i32!(dims.n_ao.checked_mul(self.shape.m)),
        "n_ao² and n_ao n_mo are 32-bit extents"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the passes' tenants, the integrals, the fit, the overlaps and charges, and out"
    )]
    #[track_caller]
    pub fn moved(
        &self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (explicit, connection, moved): (
            &mut hessian_explicit::Tenants<'_>,
            &mut exy::Tenants<'_>,
            &mut Tenants<'_>,
        ),
        (h, c): (Part<'_, f64>, Part<'_, f64>),
        fit: (Part<'_, f64>, Part<'_, f64>),
        (s_x, charges): (&[f64], &[PointCharge]),
        out: &mut [f64],
    ) -> Status {
        let super::Shape {
            n, m, a, n_atom, ..
        } = self.shape;
        let (n2, m2, ga) = (n * n, m * m, a * a + a.pow(4));
        let rdms = &self.h_rdms[..2 * ga];
        let sign = |k: usize| {
            (
                &rdms[k * ga..][..a * a],
                &rdms[k * ga + a * a..][..ga - a * a],
            )
        };
        let Tenants {
            overlap,
            half,
            tau,
            run,
            h_io,
            h_store,
            h_partner,
            h_exy,
            ..
        } = moved;
        for z in 0..3 * n_atom {
            // τ^z = −½ Cᵀ S^z C.
            let gpu = held.gpu(GPU0);
            let mut io = home(h_io, "S^z's upload");
            io[..n2].copy_from_slice(&s_x[z * n2..][..n2]);
            *h_io = Some(turn_read!(
                gpu.stream()
                    .upload(&mut part_mut(&mut *overlap, 0, n2), io)?
            )?);
            fb_recipes::congruence(
                gpu,
                (m, n, n, m),
                (OP_T, &c),
                &part(&*overlap, 0, n2),
                (OP_N, &c),
                (-0.5, 0.0),
                &mut part_mut(&mut *half, 0, n * m),
                &mut part_mut(&mut *tau, 0, m2),
            )?;
            let value = |k: usize, weight: f64| Weighted {
                density: FirstOrder::transformed(c, part(&*tau, 0, m2), sign(k)),
                fock: (&[], &[]),
                weights: (weight, 0.0),
            };
            let exy = &mut h_exy[..];
            run.build(
                manager,
                (dims, bases),
                held,
                (&mut *explicit, &mut *connection),
                (h, s_x, charges),
                fit,
                (&mut h_store[..], &mut h_partner[..]),
                &[value(0, 0.5), value(1, -0.5)],
                exy,
            )?;
            k2::split(z, exy, out);
        }
        Ok(())
    }
}
