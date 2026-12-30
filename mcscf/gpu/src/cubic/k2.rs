//! Computes the cubic's group k = 2 (`docs/casscf_cubic.md`, "A state
//! average's root").
//!
//! It is `Σ_(xy|z) e^xy[𝔡^z]`, the Hessian's E_xy functional at the
//! first-order densities of [`crate::cubic::densities`], each coordinate z's
//! a run of [`Weighted`] values,
//!
//! ```text
//! e^xy[run] = Σ_v ( w_v ⟨I^(xy), 𝔡_v⟩ + u_v C^xy[𝔡_v] )
//! ```
//!
//! w_v its explicit weight and u_v its connection weight, so one run holds
//! 𝔡^z, the explicit-only `(𝔡_I + 𝔡_z) ∘ τ^z` (u = 0) and a stencil's
//! points at their own weights. **The explicit pass** ⟨I^(xy), 𝔡⟩ is
//! [`FirstOrder::explicit`]'s four pieces and W_PQ, with the host's
//! `⟨D^AO, h^xy⟩` at the density's AO density, formed here on gpu0:
//!
//! ```text
//! D^AO = Y C_occᵀ + C_occ Yᵀ,   Y = (C M)_occ D + ½ C_occ D_T
//! ```
//!
//! `D = diag(2·1_core, γ)` the base's at ω = 1 and `D_T = diag(0, γ_T)`
//! the transition's, the derivative of `C_occ D C_occᵀ` along
//! C → C (1 + ε M) for any M, τ's among them. **The connection terms**
//! C^xy ([`connection`]) are `exy`'s
//! [`rotated`](exy::Tenants::rotated) at (M, base) and
//! [`build`](exy::Tenants::build) at the transition, ω = 0, with the
//! host's `−⟨W, S^xy⟩` at their W. Each value's F^\[x\] stacks along M and
//! at the transition are the caller's, as `sa_terms`' z_o and z_c form
//! them. Every host term is linear in its matrix, so the run's weighted
//! D^AO, W and W_PQ are contracted once.
//!
//! [`split`] adds a coordinate's `e^xy[𝔡^z]` into the group's tensor at
//! its three splits.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, fits_i32, lt};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_integrals_host::df_metric_hessian::metric_hessian;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::PointCharge;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;

use crate::cubic::densities::FirstOrder;
use crate::exy::{self, Connection};
use crate::hessian_explicit::{self, Pieces};
use crate::{OP_N, OP_T, as_i32, home};

/// The GPU the AO densities are formed on.
const GPU0: usize = 0;

/// One value of a run: a first-order density, its F^\[x\] stacks and its
/// two weights.
#[derive(Clone, Copy)]
pub struct Weighted<'a> {
    /// The density.
    pub density: FirstOrder<'a>,
    /// F^\[x\] along the generator at the base, then at the transition,
    /// `3 n_atom n_mo²` each on the host ([`crate::derivative`]'s): read
    /// only at a connection weight, so empty for an explicit-only density.
    pub fock: (&'a [f64], &'a [f64]),
    /// The explicit pass's weight, then the connection terms'.
    pub weights: (f64, f64),
}

/// The dimensions a layout is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    n: usize,
    m: usize,
    nc: usize,
    a: usize,
    q: usize,
    atoms: usize,
}

/// [`Tenants::build`]'s tenants of the caller's step scratch on gpu0: on
/// the device `(C M)_occ`, Y, D and ½ D_T, and D^AO; pinned, the copies'
/// host end and the run's host work.
pub struct Spans {
    shape: Shape,
    side: Span<f64>,
    y: Span<f64>,
    d: Span<f64>,
    d_ao: Span<f64>,
    h_io: Span<f64>,
    work: Span<f64>,
}

/// [`Spans`] carved for one body ([`Spans::carve`]).
pub struct Tenants<'a> {
    shape: Shape,
    side: DeviceScratch<'a, f64>,
    y: DeviceScratch<'a, f64>,
    d: DeviceScratch<'a, f64>,
    d_ao: DeviceScratch<'a, f64>,
    h_io: Option<PinnedScratch<'a, f64>>,
    work: Option<PinnedScratch<'a, f64>>,
}

impl Spans {
    /// The layout for `n_atom` atoms at `(n_mo, n_core, n_act)` orbitals of
    /// the manager of `dims`: the next tenants of `device` and `pinned`,
    /// the step's gpu0 layouts.
    #[must_use]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        n_atom: usize,
        (n_mo, n_core, n_act): (usize, usize, usize),
    ) -> Self {
        let (n, q) = (dims.n_ao, dims.n_aux);
        let o = n_core + n_act;
        let nn = 9 * n_atom * n_atom;
        Self {
            shape: Shape {
                n,
                m: n_mo,
                nc: n_core,
                a: n_act,
                q,
                atoms: n_atom,
            },
            side: device.span(n * o),
            y: device.span(n * o),
            d: device.span(2 * o * o),
            d_ao: device.span(n * n),
            h_io: pinned.span((2 * o * o).max(n * n)),
            // The run's D^AO, W and W_PQ, then each value's two explicit
            // and two connection piece sets.
            work: pinned.span(2 * n * n + q * q + 2 * (4 * nn + q * q) + 2 * (3 * nn + 2 * n * n)),
        }
    }

    /// The tenants carved from `scratch`, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        let dev = |span| scratch.device(GPU0, span);
        Tenants {
            shape: self.shape,
            side: dev(self.side),
            y: dev(self.y),
            d: dev(self.d),
            d_ao: dev(self.d_ao),
            h_io: Some(scratch.pinned(GPU0, self.h_io)),
            work: Some(scratch.pinned(GPU0, self.work)),
        }
    }
}

/// Writes one density's connection terms C^xy into `into`.
///
/// They are `exy`'s [`rotated`](exy::Tenants::rotated) at the density's
/// orbitals, (M, base) at ω = 1 and `fock`'s first stack, then its
/// [`build`](exy::Tenants::build) at the transition, ω = 0, and `fock`'s
/// second into `spare`, added to `into`. `h` is the AO core Hamiltonian and
/// `s_x` every coordinate's AO S^x, as `exy` takes them.
///
/// # Errors
/// `exy`'s.
///
/// # Panics
/// As `exy`'s.
#[debug_requires(
    !density.explicit_only && density.transition.is_some(),
    "the density has connection terms: a rotation's, with its transition"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn connection(
    connection: &mut exy::Tenants<'_>,
    manager: &EriManager,
    (dims, basis): (&EriDims, &BasisSet),
    held: &mut Held<'_>,
    (n_core, n_act): (usize, usize),
    (h, s_x): (Part<'_, f64>, &[f64]),
    (density, fock): (&FirstOrder<'_>, (&[f64], &[f64])),
    (into, spare): (Connection<'_>, Connection<'_>),
) -> Status {
    let n_mo = density.orbitals.len() / dims.n_ao;
    let (gamma, gamma2) = density.base;
    connection.rotated(
        manager,
        (dims, basis),
        held,
        (density.orbitals, n_mo),
        (n_core, n_act),
        (gamma, gamma2, 1.0),
        h,
        (s_x, fock.0),
        density.generator,
        Connection {
            second: &mut *into.second,
            fock: &mut *into.fock,
            twice: &mut *into.twice,
            density: &mut *into.density,
            weight: &mut *into.weight,
        },
    )?;
    let Some((gamma, gamma2)) = density.transition else {
        return Ok(());
    };
    connection.build(
        manager,
        (dims, basis),
        held,
        (density.orbitals, n_mo),
        (n_core, n_act),
        (gamma, gamma2, 0.0),
        h,
        (s_x, fock.1),
        Connection {
            second: &mut *spare.second,
            fock: &mut *spare.fock,
            twice: &mut *spare.twice,
            density: &mut *spare.density,
            weight: &mut *spare.weight,
        },
    )?;
    for (to, from) in [
        (into.second, &*spare.second),
        (into.fock, &*spare.fock),
        (into.twice, &*spare.twice),
        (into.density, &*spare.density),
        (into.weight, &*spare.weight),
    ] {
        for (t, f) in to.iter_mut().zip(from) {
            *t += f;
        }
    }
    Ok(())
}

/// Add `exy`, `e^xy[𝔡^z]` at `3 n_atom × 3 n_atom`, into `into`, the
/// group's `(3 n_atom)³` at `(x 3 n_atom + y) 3 n_atom + z`, at its three
/// splits: `(z, x, y)`, `(x, z, y)` and `(x, y, z)`.
///
/// ```
/// use fb_mcscf::cubic::k2::split;
///
/// // Two coordinates, e^xy[𝔡^1] = [[1, 2], [2, 3]].
/// let mut group = vec![0.0; 8];
/// split(1, &[1.0, 2.0, 2.0, 3.0], &mut group);
/// let at = |x: usize, y: usize, z: usize| group[(x * 2 + y) * 2 + z];
/// assert_eq!(at(0, 0, 1), 1.0); // (x, y, z): e^00
/// assert_eq!(at(0, 1, 1), 4.0); // (x, z, y) and (x, y, z): e^01 twice
/// assert_eq!(at(1, 1, 1), 9.0); // all three: e^11 thrice
/// assert_eq!(at(0, 0, 0), 0.0);
/// ```
#[debug_requires(
    lt!(z, exy.len().isqrt()) && eq!(into.len(), exy.len() * exy.len().isqrt()),
    "z is one of exy's n coordinates, exy n² and into n³"
)]
pub fn split(z: usize, exy: &[f64], into: &mut [f64]) {
    let n = exy.len().isqrt();
    let at = |x: usize, y: usize, w: usize| (x * n + y) * n + w;
    for x in 0..n {
        for y in 0..n {
            let e = exy[x * n + y];
            into[at(z, x, y)] += e;
            into[at(x, z, y)] += e;
            into[at(x, y, z)] += e;
        }
    }
}

impl Tenants<'_> {
    /// `e^xy[run]` (the module's sum) into `into`, `3 n_atom × 3 n_atom`
    /// at `x 3 n_atom + y`. `explicit` and `connection` are laid out with
    /// their rotations for every atom; `store` and `partner` are
    /// [`FirstOrder::explicit`]'s, `fit` the metric and its derivative on
    /// gpu0, `h` the AO core Hamiltonian on gpu0 and `s_x` every
    /// coordinate's AO S^x on the host, `charges` the nuclei's. The
    /// manager is made at a least holding `hessian_explicit`'s and `exy`'s
    /// rotated calls; its passes are over every GPU with the GPU guards
    /// and the manager's in `held`.
    ///
    /// # Errors
    /// The passes' (`Unsupported` for a basis past the derivative kernels,
    /// before anything is launched), an enqueue's and a read's.
    ///
    /// # Panics
    /// As [`FirstOrder::explicit`]'s and [`connection`]'s. If an earlier
    /// read through the tenants failed, which took its host end with it.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao)
            && eq!(self.shape.q, dims.n_aux)
            && eq!(self.shape.atoms, bases.0.natoms() as usize),
        "the spans were laid out for this manager and molecule"
    )]
    #[debug_requires(
        eq!(into.len(), 9 * self.shape.atoms * self.shape.atoms),
        "into is 3 n_atom × 3 n_atom"
    )]
    #[debug_requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao))
            && fits_i32!(dims.n_ao.checked_mul(self.shape.m)),
        "n_ao² and n_ao n_mo are 32-bit extents"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    #[track_caller]
    pub fn build(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (explicit, connection_tenants): (&mut hessian_explicit::Tenants<'_>, &mut exy::Tenants<'_>),
        (h, s_x, charges): (Part<'_, f64>, &[f64], &[PointCharge]),
        fit: (Part<'_, f64>, Part<'_, f64>),
        (store, partner): (&mut [f64], &mut [f64]),
        run: &[Weighted<'_>],
        into: &mut [f64],
    ) -> Status {
        let Shape { n, nc, a, q, .. } = self.shape;
        let (n2, q2, nn) = (n * n, q * q, into.len());
        let mut work = home(&mut self.work, "run's work");
        let done = (|| -> Status {
            let (density_ao, rest) = work.split_at_mut(n2);
            let (weight, rest) = rest.split_at_mut(n2);
            let (w_pq, rest) = rest.split_at_mut(q2);
            let (explicit_into, rest) = rest.split_at_mut(4 * nn + q2);
            let (explicit_spare, rest) = rest.split_at_mut(4 * nn + q2);
            let (connection_into, rest) = rest.split_at_mut(3 * nn + 2 * n2);
            let (connection_spare, _) = rest.split_at_mut(3 * nn + 2 * n2);
            into.fill(0.0);
            density_ao.fill(0.0);
            weight.fill(0.0);
            w_pq.fill(0.0);
            for value in run {
                let (we, wc) = value.weights;
                if we != 0.0 {
                    value.density.explicit(
                        explicit,
                        manager,
                        (dims, bases),
                        held,
                        (nc, a),
                        fit,
                        (&mut *store, &mut *partner),
                        (
                            explicit_pieces(explicit_into, nn, q2),
                            explicit_pieces(explicit_spare, nn, q2),
                        ),
                    )?;
                    let (blocks, w) = explicit_into.split_at(4 * nn);
                    for (i, to) in into.iter_mut().enumerate() {
                        *to += we * (0..4).map(|k| blocks[k * nn + i]).sum::<f64>();
                    }
                    for (to, from) in w_pq.iter_mut().zip(w) {
                        *to += we * from;
                    }
                    self.density(held, &value.density, we, density_ao)?;
                }
                if wc != 0.0 {
                    connection(
                        connection_tenants,
                        manager,
                        (dims, bases.0),
                        held,
                        (nc, a),
                        (h, s_x),
                        (&value.density, value.fock),
                        (
                            connection_pieces(connection_into, nn, n2),
                            connection_pieces(connection_spare, nn, n2),
                        ),
                    )?;
                    let (terms, ao) = connection_into.split_at(3 * nn);
                    for (i, to) in into.iter_mut().enumerate() {
                        *to += wc * (0..3).map(|k| terms[k * nn + i]).sum::<f64>();
                    }
                    for (to, from) in weight.iter_mut().zip(&ao[n2..]) {
                        *to += wc * from;
                    }
                }
            }
            let host = [
                kinetic_hessian(bases.0, density_ao),
                potential_en_hessian(bases.0, charges, density_ao),
                overlap_hessian(bases.0, weight)
                    .into_iter()
                    .map(|x| -x)
                    .collect(),
                metric_hessian(bases.1, w_pq),
            ];
            for (i, to) in into.iter_mut().enumerate() {
                *to += host.iter().map(|h| h[i]).sum::<f64>();
            }
            Ok(())
        })();
        self.work = Some(work);
        done
    }

    /// `density`'s D^AO (the module's Y form), times `scale`, added to
    /// `into` (`n_ao²`), on gpu0's stream.
    fn density(
        &mut self,
        held: &mut Held<'_>,
        density: &FirstOrder<'_>,
        scale: f64,
        into: &mut [f64],
    ) -> Status {
        let n2 = self.shape.n * self.shape.n;
        let gpu = held.gpu(GPU0);
        let io = self.blocks(gpu, density)?;
        self.ao(gpu, density)?;
        let io = turn_read!(gpu.stream().download(io, &part(&self.d_ao, 0, n2))?)?;
        for (to, from) in into.iter_mut().zip(&io[..n2]) {
            *to += scale * from;
        }
        self.h_io = Some(io);
        Ok(())
    }
}

impl<'a> Tenants<'a> {
    /// Uploads `density`'s D and ½ D_T over the occupied orbitals, and
    /// returns the copies' host end.
    fn blocks(
        &mut self,
        gpu: &GpuResources,
        density: &FirstOrder<'_>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let Shape { nc, a, .. } = self.shape;
        let o = nc + a;
        let o2 = o * o;
        let mut io = home(&mut self.h_io, "density's");
        io[..2 * o2].fill(0.0);
        let sym = |g: &[f64], t: usize, u: usize| 0.5 * (g[t + a * u] + g[u + a * t]);
        for i in 0..nc {
            io[i * (o + 1)] = 2.0;
        }
        for u in 0..a {
            for t in 0..a {
                let at = nc + t + o * (nc + u);
                io[at] = sym(density.base.0, t, u);
                if let Some((gamma, _)) = density.transition {
                    io[o2 + at] = 0.5 * sym(gamma, t, u);
                }
            }
        }
        turn_read!(
            gpu.stream()
                .upload(&mut part_mut(&mut self.d, 0, 2 * o2), io)?
        )
    }

    /// Forms `density`'s D^AO (the module's Y form) on gpu0 from the
    /// uploaded D and ½ D_T.
    fn ao(&mut self, gpu: &GpuResources, density: &FirstOrder<'_>) -> Status {
        let Shape { n, m, nc, a, .. } = self.shape;
        let o = nc + a;
        let o2 = o * o;
        let (ni, oi, mi) = (as_i32(n)?, as_i32(o)?, as_i32(m)?);
        let c = density.orbitals;
        let generator = part(&density.generator, 0, m * o);
        let d = part(&self.d, 0, o2);
        let d_t = part(&self.d, o2, o2);
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            oi,
            mi,
            1.0,
            &c,
            ni,
            &generator,
            mi,
            0.0,
            &mut self.side,
            ni,
        )?;
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            oi,
            oi,
            1.0,
            &self.side,
            ni,
            &d,
            oi,
            0.0,
            &mut self.y,
            ni,
        )?;
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            oi,
            oi,
            1.0,
            &c,
            ni,
            &d_t,
            oi,
            1.0,
            &mut self.y,
            ni,
        )?;
        gpu.gemm(
            OP_N,
            OP_T,
            ni,
            ni,
            oi,
            1.0,
            &self.y,
            ni,
            &c,
            ni,
            0.0,
            &mut self.d_ao,
            ni,
        )?;
        gpu.gemm(
            OP_N,
            OP_T,
            ni,
            ni,
            oi,
            1.0,
            &c,
            ni,
            &self.y,
            ni,
            1.0,
            &mut self.d_ao,
            ni,
        )
    }
}

/// `hessian_explicit`'s five pieces over `buf`: four `nn` blocks, then W's
/// `q2`.
fn explicit_pieces(buf: &mut [f64], nn: usize, q2: usize) -> Pieces<'_> {
    let (three_center, rest) = buf.split_at_mut(nn);
    let (cross_coulomb, rest) = rest.split_at_mut(nn);
    let (cross_exchange, rest) = rest.split_at_mut(nn);
    let (cross_active, w) = rest.split_at_mut(nn);
    Pieces {
        three_center,
        cross_coulomb,
        cross_exchange,
        cross_active,
        w: &mut w[..q2],
    }
}

/// `exy`'s five pieces over `buf`: three `nn` blocks, then two of `n2`.
fn connection_pieces(buf: &mut [f64], nn: usize, n2: usize) -> Connection<'_> {
    let (second, rest) = buf.split_at_mut(nn);
    let (fock, rest) = rest.split_at_mut(nn);
    let (twice, rest) = rest.split_at_mut(nn);
    let (density, weight) = rest.split_at_mut(n2);
    Connection {
        second,
        fock,
        twice,
        density,
        weight: &mut weight[..n2],
    }
}
