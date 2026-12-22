//! Eq. exyz's terms that are a Fock matrix against the connection
//! (`docs/casscf_cubic.md`, "The state-specific cubic"), at a density 𝔡
//! handed in: a root's, or the relaxed one. Each is `(3 n_atom)³` at
//! `(x 3 n_atom + y) 3 n_atom + z`, hartree/bohr³, symmetric in (x, y,
//! z); every matrix below is in the MO basis of C, 𝒲 = sym F, Φ^z =
//! sym F\[I^(z)\], and C Cᵀ = S⁻¹ as `exy`'s rotation takes it:
//!
//! | Piece | Form | Through |
//! |---|---|---|
//! | [`Connection::third`], `2 ⟨F, τ^xyz⟩` (eq. tau3) | `−⟨W, S^xyz⟩ + 3/2 Σ_(xy\|z) tr(𝒲 S^xy S^z) − 5/8 Σ_perm tr(𝒲 S^x S^y S^z)` | the host's `overlap_cubic_into` at `W = C 𝒲 Cᵀ`; `tr(𝒲 S^xy S^z) = ⟨S^xy, C sym(𝒲 S^z) Cᵀ⟩` by the host's `overlap_hessian` a z at a time; the triple products a Gram matrix of `𝒲 S^x S^y` against the S stack, an x at a time, on gpu0 |
//! | [`Connection::fock_first`], `Σ_(xy\|z) 2 ⟨F[I^(z)], τ^xy⟩` | `−⟨S^xy, C Φ^z Cᵀ⟩ + 3/2 tr(Φ^z S^x S^y)` summed over the splits | `overlap_hessian` a z at a time, and a Gram matrix of `Φ^z S^x` against the S stack on gpu0 |
//!
//! F is the functional's generalized Fock at 𝔡 over every MO and
//! F\[I^(z)\] its skeleton derivative's, [`crate::derivative`]'s
//! [`Stacks::fock`](crate::derivative::Stacks::fock). The term
//! `2 ⟨F[I^(xy)], τ^z⟩` is not here: it joins the explicit pass as the
//! density `𝔡 ∘ τ^z` ([`super::densities::FirstOrder::transformed`]).
//!
//! **What it holds**, on gpu0: S^x of every coordinate in the MO basis
//! and two more stacks of their products, `3 n_atom n_mo²` each, one AO
//! S^x, W and an `n_ao × n_mo` product, three `n_mo²` matrices and one
//! `(3 n_atom)²` Gram matrix; pinned, one end every copy takes.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals_host::s_overlap_cubic::overlap_cubic_into;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;

use crate::gradient::whole;
use crate::{OP_N, OP_T, home};

/// The GPU the pieces run on.
const GPU0: usize = 0;

/// [`Tenants::build`]'s tenants of the caller's step scratch on gpu0: the
/// next tenants of the caller's layouts (the module's "What it holds").
pub struct Spans {
    shape: (usize, usize, usize),
    s_mo: Span<f64>,
    left: Span<f64>,
    products: Span<f64>,
    s_ao: Span<f64>,
    half: Span<f64>,
    weight: Span<f64>,
    raw: Span<f64>,
    sym: Span<f64>,
    l: Span<f64>,
    gram: Span<f64>,
    h_io: Span<f64>,
}

impl Spans {
    /// The layout for `n_atom` atoms at `n_ao` basis functions and `n_mo`
    /// orbitals: the next tenants of `device` and `pinned`, the step's
    /// gpu0 layouts.
    #[must_use]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        n_atom: usize,
        (n_ao, n_mo): (usize, usize),
    ) -> Spans {
        let (n, m, n3) = (n_ao, n_mo, 3 * n_atom);
        Spans {
            shape: (n, m, n_atom),
            s_mo: device.span(n3 * m * m),
            left: device.span(n3 * m * m),
            products: device.span(n3 * m * m),
            s_ao: device.span(n * n),
            half: device.span(n * m),
            weight: device.span(n * n),
            raw: device.span(m * m),
            sym: device.span(m * m),
            l: device.span(m * m),
            gram: device.span(n3 * n3),
            h_io: pinned.span((n * n).max(m * m).max(n3 * n3)),
        }
    }

    /// The tenants carved from `scratch`, once for the body:
    /// [`Tenants::build`] runs in them as often as it is called.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        let dev = |span| scratch.device(GPU0, span);
        Tenants {
            shape: self.shape,
            s_mo: dev(self.s_mo),
            left: dev(self.left),
            products: dev(self.products),
            s_ao: dev(self.s_ao),
            half: dev(self.half),
            weight: dev(self.weight),
            raw: dev(self.raw),
            sym: dev(self.sym),
            l: dev(self.l),
            gram: dev(self.gram),
            h_io: Some(scratch.pinned(GPU0, self.h_io)),
        }
    }
}

/// [`Spans::new`]'s tenants carved for one body ([`Spans::carve`]).
pub struct Tenants<'a> {
    shape: (usize, usize, usize),
    s_mo: DeviceScratch<'a, f64>,
    left: DeviceScratch<'a, f64>,
    products: DeviceScratch<'a, f64>,
    s_ao: DeviceScratch<'a, f64>,
    half: DeviceScratch<'a, f64>,
    weight: DeviceScratch<'a, f64>,
    raw: DeviceScratch<'a, f64>,
    sym: DeviceScratch<'a, f64>,
    l: DeviceScratch<'a, f64>,
    gram: DeviceScratch<'a, f64>,
    /// The end every copy takes and gives back.
    h_io: Option<PinnedScratch<'a, f64>>,
}

/// Where [`Tenants::build`] leaves its pieces, on the host: the caller's
/// slices, which it only writes, each `(3 n_atom)³` (the module's table).
pub struct Connection<'a> {
    /// `2 ⟨F, τ^xyz⟩`.
    pub third: &'a mut [f64],
    /// `Σ_(xy|z) 2 ⟨F[I^(z)], τ^xy⟩`.
    pub fock_first: &'a mut [f64],
}

/// `out = sym(x) = ½ (x + xᵀ)`, `m × m`.
fn symmetrized(
    gpu: &GpuResources,
    m: i32,
    x: &Part<'_, f64>,
    out: &mut PartMut<'_, f64>,
) -> Status {
    gpu.geam(OP_N, OP_T, m, m, 0.5, x, m, 0.5, x, m, out, m)
}

/// `out = C x Cᵀ` for the `m × m` x at C, `n × m`, through `half`.
fn to_ao(
    gpu: &GpuResources,
    (n, m): (i32, i32),
    (c, x): (&Part<'_, f64>, &Part<'_, f64>),
    half: &mut PartMut<'_, f64>,
    out: &mut PartMut<'_, f64>,
) -> Status {
    gpu.gemm(OP_N, OP_N, n, m, m, 1.0, c, n, x, m, 0.0, half, n)?;
    gpu.gemm(OP_N, OP_T, n, n, m, 1.0, half, n, c, n, 0.0, out, n)
}

/// `gram(y, z) = ⟨L S^y, S^z⟩ = tr(L S^y S^z)` at `y + n3 z` for the
/// `m × m` L, through `products` (`L S^y` of every y).
fn products_gram(
    gpu: &GpuResources,
    (m, n3): (i32, i32),
    (l, s): (&Part<'_, f64>, &Part<'_, f64>),
    products: &mut PartMut<'_, f64>,
    gram: &mut PartMut<'_, f64>,
) -> Status {
    gpu.gemm(OP_N, OP_N, m, m * n3, m, 1.0, l, m, s, m, 0.0, products, m)?;
    gpu.gemm(
        OP_T,
        OP_N,
        n3,
        n3,
        m * m,
        1.0,
        &part(products, 0, products.len()),
        m * m,
        s,
        m * m,
        0.0,
        gram,
        n3,
    )
}

/// `t` summed over its splits in place, `t[x, y, z] ← t[y, z, x] + t[x,
/// z, y] + t[x, y, z]`, t symmetric in its first two indices: each orbit
/// of (x, y, z) under the permutations is read and then written whole.
fn splits(t: &mut [f64], n3: usize) {
    let at = |x: usize, y: usize, z: usize| (x * n3 + y) * n3 + z;
    for x in 0..n3 {
        for y in x..n3 {
            for z in y..n3 {
                let v = t[at(y, z, x)] + t[at(x, z, y)] + t[at(x, y, z)];
                for (a, b, c) in [
                    (x, y, z),
                    (x, z, y),
                    (y, x, z),
                    (y, z, x),
                    (z, x, y),
                    (z, y, x),
                ] {
                    t[at(a, b, c)] = v;
                }
            }
        }
    }
}

impl Tenants<'_> {
    /// The pieces into `into` (the module's table) at the orbitals `c`,
    /// `n_ao × n_mo` on gpu0, and the generalized Fock at the density
    /// `fock`, `n_mo²` on gpu0 (`fock::Matrices::generalized`'s form).
    /// `s_x` is the overlap's first derivatives by every coordinate, `3
    /// n_atom n_ao²` on the host
    /// (`fb_integrals_host::one_electron_derivative::overlap_derivative_into`
    /// over every atom), and `fock_x` F\[I^(z)\] of every coordinate at the
    /// same density, `3 n_atom n_mo²` on the host. `basis` is the orbital
    /// set, placed `primitive_normalized()`.
    ///
    /// # Errors
    /// An enqueue's, a launch's or a read's failure.
    ///
    /// # Panics
    /// If an earlier call failed partway, which took the host end of the
    /// tenants with it.
    #[debug_requires(
        eq!(self.shape.0, basis.nao_sphe() as usize)
            && eq!(self.shape.2, basis.natoms() as usize),
        "the tenants were laid out for this basis"
    )]
    #[debug_requires(
        fits_i32!((3 * self.shape.2 * self.shape.1).checked_mul(self.shape.1))
            && fits_i32!(self.shape.0.checked_mul(self.shape.0)),
        "3 n_atom n_mo² and n_ao² are 32-bit extents"
    )]
    #[debug_requires(
        eq!(c.len(), self.shape.0 * self.shape.1) && eq!(fock.len(), self.shape.1 * self.shape.1),
        "C is n_ao × n_mo and F n_mo²"
    )]
    #[debug_requires(
        eq!(s_x.len(), 3 * self.shape.2 * self.shape.0 * self.shape.0)
            && eq!(fock_x.len(), 3 * self.shape.2 * self.shape.1 * self.shape.1),
        "S^x is 3 n_atom n_ao² and F[I^(z)] 3 n_atom n_mo²"
    )]
    #[debug_requires(
        eq!(into.third.len(), (3 * self.shape.2).pow(3))
            && eq!(into.fock_first.len(), (3 * self.shape.2).pow(3)),
        "each piece is (3 n_atom)³"
    )]
    #[allow(clippy::too_many_lines, reason = "the two pieces, step by step")]
    #[track_caller]
    pub fn build(
        &mut self,
        basis: &BasisSet,
        held: &mut Held<'_>,
        (c, fock): (Part<'_, f64>, Part<'_, f64>),
        (s_x, fock_x): (&[f64], &[f64]),
        into: Connection<'_>,
    ) -> Status {
        let (n, m, atoms) = self.shape;
        let n3 = 3 * atoms;
        let (mm, nn) = (m * m, n * n);
        let Tenants {
            s_mo,
            left,
            products,
            s_ao,
            half,
            weight,
            raw,
            sym,
            l,
            gram,
            h_io,
            ..
        } = self;
        let (mut s_mo, mut left, mut products) = (whole(s_mo), whole(left), whole(products));
        let (mut s_ao, mut half, mut weight) = (whole(s_ao), whole(half), whole(weight));
        let (mut raw, mut sym, mut l, mut gram) = (whole(raw), whole(sym), whole(l), whole(gram));
        // The extents the BLAS takes, each within the contracts' i32.
        let (ni, mi, n3i) = (n as i32, m as i32, n3 as i32);
        let gpu = held.gpu(GPU0);
        let mut io = home(h_io, "copies'");
        let at = |x: usize, y: usize, z: usize| (x * n3 + y) * n3 + z;

        // 1. S^x = Cᵀ ∂S/∂x C, a coordinate at a time.
        for (x, sx) in s_x.chunks(nn).enumerate() {
            io[..nn].copy_from_slice(sx);
            io = turn_read!(gpu.stream().upload(&mut s_ao, io)?)?;
            gpu.gemm(
                OP_N, OP_N, ni, mi, ni, 1.0, &s_ao, ni, &c, ni, 0.0, &mut half, ni,
            )?;
            gpu.gemm(
                OP_T,
                OP_N,
                mi,
                mi,
                ni,
                1.0,
                &c,
                ni,
                &half,
                ni,
                0.0,
                &mut part_mut(&mut s_mo, x * mm, mm),
                mi,
            )?;
        }
        let s = part(&s_mo, 0, n3 * mm);

        // 2. 𝒲 = sym F and 𝒲 S^x of every x; W = C 𝒲 Cᵀ for the host's
        //    `−⟨W, S^xyz⟩`, written into `fock_first`'s room until step 4
        //    writes that piece.
        symmetrized(gpu, mi, &fock, &mut sym)?;
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            mi * n3i,
            mi,
            1.0,
            &sym,
            mi,
            &s,
            mi,
            0.0,
            &mut left,
            mi,
        )?;
        to_ao(
            gpu,
            (ni, mi),
            (&c, &part(&sym, 0, mm)),
            &mut half,
            &mut weight,
        )?;
        io = turn_read!(gpu.stream().download(io, &weight)?)?;
        overlap_cubic_into(basis, &io[..nn], into.fock_first);

        into.third.fill(0.0);
        // 3. 2 ⟨F, τ^xyz⟩: the pair-single part `3/2 tr(𝒲 S^xy S^z) − 5/4
        //    tr(𝒲 S^x S^z S^y)`, whose splits are the ⅜ and 5/16 terms (the
        //    triple product is unchanged reversed), then `−⟨W, S^xyz⟩`.
        for z in 0..n3 {
            let pz = part(&left, z * mm, mm);
            symmetrized(gpu, mi, &pz, &mut l)?;
            to_ao(
                gpu,
                (ni, mi),
                (&c, &part(&l, 0, mm)),
                &mut half,
                &mut weight,
            )?;
            io = turn_read!(gpu.stream().download(io, &weight)?)?;
            let u = overlap_hessian(basis, &io[..nn]);
            // T[z, b, d] = tr(𝒲 S^z S^b S^d) at b + n3 d.
            products_gram(gpu, (mi, n3i), (&pz, &s), &mut products, &mut gram)?;
            io = turn_read!(gpu.stream().download(io, &gram)?)?;
            for x in 0..n3 {
                for y in 0..n3 {
                    into.third[at(x, y, z)] += 1.5 * u[x * n3 + y];
                }
            }
            for b in 0..n3 {
                for d in 0..n3 {
                    // −5/4 T[x, z′, y] with x = z, z′ = b, y = d.
                    into.third[at(z, d, b)] -= 1.25 * io[b + n3 * d];
                }
            }
        }
        splits(into.third, n3);
        for (t, w) in into.third.iter_mut().zip(into.fock_first.iter()) {
            *t -= w;
        }

        // 4. Σ_(xy|z) 2 ⟨F[I^(z)], τ^xy⟩, Φ^z up a coordinate at a time.
        for (z, fz) in fock_x.chunks(mm).enumerate() {
            io[..mm].copy_from_slice(fz);
            io = turn_read!(gpu.stream().upload(&mut raw, io)?)?;
            symmetrized(gpu, mi, &part(&raw, 0, mm), &mut l)?;
            to_ao(
                gpu,
                (ni, mi),
                (&c, &part(&l, 0, mm)),
                &mut half,
                &mut weight,
            )?;
            io = turn_read!(gpu.stream().download(io, &weight)?)?;
            let v = overlap_hessian(basis, &io[..nn]);
            products_gram(
                gpu,
                (mi, n3i),
                (&part(&l, 0, mm), &s),
                &mut products,
                &mut gram,
            )?;
            io = turn_read!(gpu.stream().download(io, &gram)?)?;
            for x in 0..n3 {
                for y in 0..n3 {
                    into.fock_first[at(x, y, z)] = 1.5 * io[x + n3 * y] - v[x * n3 + y];
                }
            }
        }
        splits(into.fock_first, n3);
        *h_io = Some(io);
        Ok(())
    }
}
