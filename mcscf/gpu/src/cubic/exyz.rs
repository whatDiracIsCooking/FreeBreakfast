//! Computes the connection terms of eq. exyz (`docs/casscf_cubic.md`, "The
//! state-specific cubic") at a density 𝔡 = (γ, Γ, ω) handed in, a root's or
//! the relaxed one.
//!
//! Each is `(3 n_atom)³` at `(x 3 n_atom + y) 3 n_atom + z`, hartree/bohr³,
//! symmetric in (x, y, z); every matrix below is in the MO basis of C, 𝒲 =
//! sym F, Φ^z = sym F\[I^(z)\], and C Cᵀ = S⁻¹ as `exy`'s rotation takes it:
//!
//! | Piece | Form | Through |
//! |---|---|---|
//! | [`Connection::third`], `2 ⟨F, τ^xyz⟩` (eq. tau3) | `−⟨W, S^xyz⟩ + 3/2 Σ_(xy\|z) tr(𝒲 S^xy S^z) − 5/8 Σ_perm tr(𝒲 S^x S^y S^z)` | the host's `overlap_cubic_into` at `W = C 𝒲 Cᵀ`; `tr(𝒲 S^xy S^z) = ⟨S^xy, C sym(𝒲 S^z) Cᵀ⟩` by the host's `overlap_hessian` a z at a time; the triple products a Gram matrix of `𝒲 S^x S^y` against the S stack, an x at a time, on gpu0 |
//! | [`Connection::fock_first`], `Σ_(xy\|z) 2 ⟨F[I^(z)], τ^xy⟩` | `2 ⟨τ^xy, Φ^z⟩` summed over the splits | `⟨τ^xy, Φ⟩ = −½ ⟨S^xy, C Φ Cᵀ⟩ + ¾ tr(Φ S^x S^y)`: `overlap_hessian` a z at a time, and a Gram matrix of `Φ S^x` against the S stack on gpu0 |
//! | [`Connection::twice_second`], `Σ_(xy\|z) ℰ^(2)[I; τ^xy, τ^z]` | `⟨τ^xy, sym H^z⟩` summed over the splits | as `fock_first`'s at `Φ = sym H^z` |
//! | [`Connection::twice_first`], `Σ_(xy\|z) ℰ^(2)[I^(z); τ^x, τ^y]` | `⟨τ^x_occ, H^(z)[τ^y]⟩` summed over the splits | H at the integrals' derivative, h → h^(z) and each factor L → W^z in turn, a z and a y at a time; a Gram matrix over the τ stack |
//! | [`Connection::thrice`], `ℰ^(3)[I; τ^x, τ^y, τ^z]` | `Σ_(xy\|z) 2 ⟨τ^x_occ, Σ_Q (L_Q τ^y_occ) Z^z_Q⟩` | a y at a time against the Z stack; a Gram matrix over the τ stack |
//!
//! F is the functional's generalized Fock at 𝔡 over every MO and
//! F\[I^(z)\] its skeleton derivative's, [`crate::derivative`]'s
//! [`Stacks::fock`](crate::derivative::Stacks::fock). The term
//! `2 ⟨F[I^(xy)], τ^z⟩` is not here: it joins the explicit pass as the
//! density `𝔡 ∘ τ^z` ([`super::densities::FirstOrder::transformed`]); with
//! it and `⟨I^(xyz), 𝔡⟩` the pieces sum to e^xyz\[𝔡\].
//!
//! **The orbital derivatives.** ℰ^(k)\[I; t₁, …\] is the k-th derivative of
//! `⟨I ∘ (1 + Σ q_i t_i), 𝔡⟩` at q = 0, for symmetric t, no generator
//! being antisymmetric here: `h → Xᵀ h X` and each fitted factor `L_Q →
//! Xᵀ L_Q X`, `(pq|rs) = Σ_Q L_Q,pq L_Q,rs`. Since D and Γ live on the
//! occupied orbitals, only a t's occupied columns `t_occ` enter, and
//!
//! ```text
//! ℰ^(2)[I; t₁, t₂] = ⟨t₁_occ, H[t₂]⟩,   H[t] = 2 h t_occ D + 2 Σ_Q L_Q t_occ G_Q + 2 Σ_Q L_Q,·occ Z_Q[t]
//! ℰ^(3)[I; t₁, t₂, t₃] = Σ_(12|3) 2 ⟨t₁_occ, Σ_Q L_Q t₂_occ Z_Q[t₃]⟩
//! G_Q = Γ L_Q,occ occ,   Z_Q[t] = Γ (L_Q t + t L_Q)_occ occ
//! ```
//!
//! Γ acting on a pair index. ℰ^(2)\[I^(z); ·, ·\] is H's derivative along
//! the integrals, `(pq|rs)^(z) = Σ_Q W^z_Q,pq L_Q,rs + L_Q,pq W^z_Q,rs` in
//! [`crate::derivative::Tenants::integrals`]' half gauge, W^z symmetric
//! in (p, q) as L is.
//!
//! **What it holds**, on gpu0: S^x of every coordinate in the MO basis
//! and two more stacks of their products, `3 n_atom n_mo²` each, the Z
//! stack `3 n_atom n_aux n_occ²`, `L τ_occ` and `W τ_occ` `n_aux n_occ
//! n_mo` each, four `n_aux n_occ²` blocks, Γ and D over the occupied
//! orbitals, one AO S^x, W and an `n_ao × n_mo` product, four `n_mo²`
//! matrices and one `(3 n_atom)²` Gram matrix; pinned, one end every copy
//! takes, the host's raw Γ and a Gram matrix. L, W^z and h^(z) are the caller's.
//! [`Spans::with_rotation`] adds [`Tenants::rotated`]'s: on gpu0 three
//! `n_mo²` matrices, an `n_ao × n_mo` C, two `n_aux n_mo²` and the h^(z)
//! and W^z stacks again; pinned K, the F\[I^(z)\] stack and the five pieces.

use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut, part, part_mut};
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::EriDims;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;

use crate::{OP_N, OP_T, as_i32};

/// The GPU the pieces run on.
mod build;
mod rotated;

const GPU0: usize = 0;
/// The central stencil's weights, `f′(0) = Σ_k c_k (f(kh) − f(−kh)) / h`
/// at k = 1, …, 5: exact through degree 10.
const STENCIL: [f64; 5] = [
    5.0 / 6.0,
    -5.0 / 21.0,
    5.0 / 84.0,
    -5.0 / 504.0,
    1.0 / 1260.0,
];

/// What the tenants are laid out for: `n_ao`, `n_mo`, the core and active
/// orbitals, `n_aux` and the atoms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    n: usize,
    m: usize,
    nc: usize,
    a: usize,
    q: usize,
    atoms: usize,
}

/// [`Tenants::build`]'s tenants of the caller's step scratch on gpu0: the
/// next tenants of the caller's layouts (the module's "What it holds").
pub struct Spans {
    shape: Shape,
    s_mo: Span<f64>,
    left: Span<f64>,
    products: Span<f64>,
    s_ao: Span<f64>,
    half: Span<f64>,
    weight: Span<f64>,
    raw: Span<f64>,
    sym: Span<f64>,
    l: Span<f64>,
    h_mo: Span<f64>,
    gram: Span<f64>,
    d_occ: Span<f64>,
    gamma_occ: Span<f64>,
    b_oo: Span<f64>,
    g_fit: Span<f64>,
    w_oo: Span<f64>,
    g_w: Span<f64>,
    zs: Span<f64>,
    zw: Span<f64>,
    lt: Span<f64>,
    wt: Span<f64>,
    h_raw: Span<f64>,
    h_pair: Span<f64>,
    h_io: Span<f64>,
    rotation: Option<RotationSpans>,
}

/// [`Tenants::rotated`]'s own spans past [`Spans::new`]'s.
struct RotationSpans {
    eye: Span<f64>,
    x: Span<f64>,
    c: Span<f64>,
    fock: Span<f64>,
    factor: Span<f64>,
    work: Span<f64>,
    h_x: Span<f64>,
    w_x: Span<f64>,
    h_kappa: Span<f64>,
    h_fock_x: Span<f64>,
    h_pieces: Span<f64>,
}

/// [`RotationSpans`] carved.
struct Rotation<'a> {
    eye: DeviceScratch<'a, f64>,
    x: DeviceScratch<'a, f64>,
    c: DeviceScratch<'a, f64>,
    fock: DeviceScratch<'a, f64>,
    factor: DeviceScratch<'a, f64>,
    work: DeviceScratch<'a, f64>,
    h_x: DeviceScratch<'a, f64>,
    w_x: DeviceScratch<'a, f64>,
    h_kappa: Option<PinnedScratch<'a, f64>>,
    h_fock_x: PinnedScratch<'a, f64>,
    h_pieces: PinnedScratch<'a, f64>,
}

impl Spans {
    /// The layout for `n_atom` atoms at `dims`' basis and aux functions
    /// and `n_mo` orbitals, `n_core` of them core and `n_act` active: the
    /// next tenants of `device` and `pinned`, the step's gpu0 layouts.
    #[must_use]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        n_atom: usize,
        (n_mo, n_core, n_act): (usize, usize, usize),
    ) -> Self {
        let (n, m, q, n3) = (dims.n_ao, n_mo, dims.n_aux, 3 * n_atom);
        let o = n_core + n_act;
        let (oo, o4) = (o * o, o.pow(4));
        Self {
            shape: Shape {
                n,
                m,
                nc: n_core,
                a: n_act,
                q,
                atoms: n_atom,
            },
            s_mo: device.span(n3 * m * m),
            left: device.span(n3 * m * m),
            products: device.span(n3 * m * m),
            s_ao: device.span(n * n),
            half: device.span(n * m),
            weight: device.span(n * n),
            raw: device.span(m * m),
            sym: device.span(m * m),
            l: device.span(m * m),
            h_mo: device.span(m * m),
            gram: device.span(n3 * n3),
            d_occ: device.span(oo),
            gamma_occ: device.span(o4),
            b_oo: device.span(q * oo),
            g_fit: device.span(q * oo),
            w_oo: device.span(q * oo),
            g_w: device.span(q * oo),
            zs: device.span(n3 * q * oo),
            zw: device.span(q * oo),
            lt: device.span(q * o * m),
            wt: device.span(q * o * m),
            h_raw: pinned.span(o4),
            h_pair: pinned.span(n3 * n3),
            h_io: pinned.span((n * n).max(m * m).max(n3 * n3).max(oo + o4)),
            rotation: None,
        }
    }

    /// [`Tenants::rotated`]'s own tenants past these in `device` and
    /// `pinned`, the layouts [`Spans::new`] was given (the module's "What
    /// it holds"). [`Tenants::build`] is the same in either.
    #[must_use]
    pub fn with_rotation(mut self, (device, pinned): (&mut Layout, &mut Layout)) -> Self {
        let Shape { n, m, q, atoms, .. } = self.shape;
        let (mm, n3) = (m * m, 3 * atoms);
        self.rotation = Some(RotationSpans {
            eye: device.span(mm),
            x: device.span(mm),
            c: device.span(n * m),
            fock: device.span(mm),
            factor: device.span(q * mm),
            work: device.span(q * mm),
            h_x: device.span(n3 * mm),
            w_x: device.span(n3 * q * mm),
            h_kappa: pinned.span(mm),
            h_fock_x: pinned.span(n3 * mm),
            h_pieces: pinned.span(5 * n3.pow(3)),
        });
        self
    }

    /// The tenants carved from `scratch`, once for the body:
    /// [`Tenants::build`] and [`Tenants::rotated`] run in them as often as
    /// they are called.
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
            h_mo: dev(self.h_mo),
            gram: dev(self.gram),
            d_occ: dev(self.d_occ),
            gamma_occ: dev(self.gamma_occ),
            b_oo: dev(self.b_oo),
            g_fit: dev(self.g_fit),
            w_oo: dev(self.w_oo),
            g_w: dev(self.g_w),
            zs: dev(self.zs),
            zw: dev(self.zw),
            lt: dev(self.lt),
            wt: dev(self.wt),
            h_raw: scratch.pinned(GPU0, self.h_raw),
            h_pair: scratch.pinned(GPU0, self.h_pair),
            h_io: Some(scratch.pinned(GPU0, self.h_io)),
            rotation: self.rotation.map(|r| Rotation {
                eye: dev(r.eye),
                x: dev(r.x),
                c: dev(r.c),
                fock: dev(r.fock),
                factor: dev(r.factor),
                work: dev(r.work),
                h_x: dev(r.h_x),
                w_x: dev(r.w_x),
                h_kappa: Some(scratch.pinned(GPU0, r.h_kappa)),
                h_fock_x: scratch.pinned(GPU0, r.h_fock_x),
                h_pieces: scratch.pinned(GPU0, r.h_pieces),
            }),
        }
    }
}

/// [`Spans::new`]'s tenants carved for one body ([`Spans::carve`]).
pub struct Tenants<'a> {
    shape: Shape,
    s_mo: DeviceScratch<'a, f64>,
    left: DeviceScratch<'a, f64>,
    products: DeviceScratch<'a, f64>,
    s_ao: DeviceScratch<'a, f64>,
    half: DeviceScratch<'a, f64>,
    weight: DeviceScratch<'a, f64>,
    raw: DeviceScratch<'a, f64>,
    sym: DeviceScratch<'a, f64>,
    l: DeviceScratch<'a, f64>,
    h_mo: DeviceScratch<'a, f64>,
    gram: DeviceScratch<'a, f64>,
    d_occ: DeviceScratch<'a, f64>,
    gamma_occ: DeviceScratch<'a, f64>,
    b_oo: DeviceScratch<'a, f64>,
    g_fit: DeviceScratch<'a, f64>,
    w_oo: DeviceScratch<'a, f64>,
    g_w: DeviceScratch<'a, f64>,
    zs: DeviceScratch<'a, f64>,
    zw: DeviceScratch<'a, f64>,
    lt: DeviceScratch<'a, f64>,
    wt: DeviceScratch<'a, f64>,
    h_raw: PinnedScratch<'a, f64>,
    /// A Gram matrix ⟨τ^xy, Φ⟩ on the host.
    h_pair: PinnedScratch<'a, f64>,
    /// The end every copy takes and gives back.
    h_io: Option<PinnedScratch<'a, f64>>,
    rotation: Option<Rotation<'a>>,
}

/// Where [`Tenants::build`] leaves its pieces, on the host: the caller's
/// slices, which it only writes, each `(3 n_atom)³` (the module's table).
pub struct Connection<'a> {
    /// `2 ⟨F, τ^xyz⟩`.
    pub third: &'a mut [f64],
    /// `Σ_(xy|z) 2 ⟨F[I^(z)], τ^xy⟩`.
    pub fock_first: &'a mut [f64],
    /// `Σ_(xy|z) ℰ^(2)[I^(z); τ^x, τ^y]`.
    pub twice_first: &'a mut [f64],
    /// `Σ_(xy|z) ℰ^(2)[I; τ^xy, τ^z]`.
    pub twice_second: &'a mut [f64],
    /// `ℰ^(3)[I; τ^x, τ^y, τ^z]`.
    pub thrice: &'a mut [f64],
}

/// The orbitals [`to_ao`] turns a matrix at: C, `n × m`, on gpu0.
#[derive(Clone, Copy)]
struct Orbitals<'a> {
    n: i32,
    m: i32,
    c: Part<'a, f64>,
}

/// The S stack on gpu0: S^x of `n3` coordinates, `m × m` each.
#[derive(Clone, Copy)]
struct Overlaps<'a> {
    m: usize,
    n3: usize,
    s: Part<'a, f64>,
}

/// What [`pair_connection`] reads on gpu0: C, `n × m`, the S stack and
/// the symmetric `m × m` Φ.
struct Pair<'a> {
    n: usize,
    c: Part<'a, f64>,
    overlaps: Overlaps<'a>,
    phi: Part<'a, f64>,
}

/// The tenants [`pair_connection`] works through.
struct PairScratch<'s, 'a> {
    half: &'s mut PartMut<'a, f64>,
    weight: &'s mut PartMut<'a, f64>,
    products: &'s mut PartMut<'a, f64>,
    gram: &'s mut PartMut<'a, f64>,
}

/// [`turned`]'s extents: `q` aux functions, `m` orbitals and `o` of them
/// occupied.
#[derive(Clone, Copy)]
struct Columns {
    q: i32,
    m: i32,
    o: i32,
}

/// `out = C x Cᵀ` for the `m × m` x at C, `n × m`, through `half`.
// Not `fb_recipes::congruence`: it takes `C A` first, the recipe `A Cᵀ`.
fn to_ao(
    gpu: &GpuResources,
    Orbitals { n, m, c }: Orbitals<'_>,
    x: &Part<'_, f64>,
    half: &mut PartMut<'_, f64>,
    out: &mut PartMut<'_, f64>,
) -> Status {
    gpu.gemm(OP_N, OP_N, n, m, m, 1.0, &c, n, x, m, 0.0, half, n)?;
    gpu.gemm(OP_N, OP_T, n, n, m, 1.0, half, n, &c, n, 0.0, out, n)
}

/// `gram(y, z) = ⟨L S^y, S^z⟩ = tr(L S^y S^z)` at `y + n3 z` for the
/// `m × m` L, through `products` (`L S^y` of every y).
fn products_gram(
    gpu: &GpuResources,
    Overlaps { m, n3, s }: Overlaps<'_>,
    l: &Part<'_, f64>,
    products: &mut PartMut<'_, f64>,
    gram: &mut PartMut<'_, f64>,
) -> Status {
    let (mi, n3i, mm) = (as_i32(m)?, as_i32(n3)?, as_i32(m * m)?);
    gpu.gemm(
        OP_N,
        OP_N,
        mi,
        as_i32(m * n3)?,
        mi,
        1.0,
        l,
        mi,
        &s,
        mi,
        0.0,
        products,
        mi,
    )?;
    gpu.gemm(
        OP_T,
        OP_N,
        n3i,
        n3i,
        mm,
        1.0,
        &part(products, 0, products.len()),
        mm,
        &s,
        mm,
        0.0,
        gram,
        n3i,
    )
}

/// `out[x + n3 y] = ⟨τ^xy, Φ⟩ = −½ ⟨S^xy, C Φ Cᵀ⟩ + ¾ tr(Φ S^x S^y)` for
/// the symmetric `m × m` Φ at C, `n × m`, and the S stack, through
/// `scratch` and the host end `io`, which it gives back.
fn pair_connection<'h>(
    gpu: &GpuResources,
    basis: &BasisSet,
    Pair {
        n,
        c,
        overlaps,
        phi,
    }: Pair<'_>,
    PairScratch {
        half,
        weight,
        products,
        gram,
    }: PairScratch<'_, '_>,
    mut io: PinnedScratch<'h, f64>,
    out: &mut [f64],
) -> Result<PinnedScratch<'h, f64>> {
    let nn = n * n;
    let at = Orbitals {
        n: as_i32(n)?,
        m: as_i32(overlaps.m)?,
        c,
    };
    to_ao(gpu, at, &phi, half, weight)?;
    io = turn_read!(gpu.stream().download(io, &part(weight, 0, nn))?)?;
    let v = overlap_hessian(basis, &io[..nn]);
    products_gram(gpu, overlaps, &phi, products, gram)?;
    io = turn_read!(gpu.stream().download(io, &part(gram, 0, gram.len()))?)?;
    for (o, (g, v)) in out.iter_mut().zip(io.iter().zip(&v)) {
        *o = 0.75 * g - 0.5 * v;
    }
    Ok(io)
}

/// The entries of `t`, `n3³` at `(x n3 + y) n3 + z`, with an index
/// outside `set` set to zero.
fn outside_zeroed(t: &mut [f64], n3: usize, set: impl Iterator<Item = usize> + Clone) {
    let kept = |x: usize| set.clone().any(|c| c == x);
    for (k, v) in t.iter_mut().enumerate() {
        let (x, y, z) = (k / (n3 * n3), (k / n3) % n3, k % n3);
        if !(kept(x) && kept(y) && kept(z)) {
            *v = 0.0;
        }
    }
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

/// `y(Q, k, p) = (X_Q τ_occ)_pk` at `Q + n_aux (k + n_occ p)` for the
/// symmetric factor `x`, `(Q, p, r)` at `Q + n_aux (p + n_mo r)`, and
/// `τ = −½ S` at the `n_mo²` S^y `s`: one strided-batched gemm over p.
fn turned(
    gpu: &GpuResources,
    Columns { q, m, o }: Columns,
    x: &Part<'_, f64>,
    s: &Part<'_, f64>,
    y: &mut PartMut<'_, f64>,
) -> Status {
    let (qm, qo) = (i64::from(q) * i64::from(m), i64::from(q) * i64::from(o));
    gpu.gemm_strided_batched(
        OP_N, OP_N, q, o, m, -0.5, x, q, qm, s, m, 0, 0.0, y, q, qo, m,
    )
}

/// A stack [`congruence`] turns: `count` blocks, each `q` rows a pair of
/// the `m` orbitals.
#[derive(Clone, Copy)]
struct Blocks {
    q: usize,
    m: usize,
    count: usize,
}

/// `to = Xᵀ from X` on each of `blocks` blocks `(Q, p, r)` at `Q + q (p
/// + n_mo r)`, `q n_mo²` each, through `work`, one block.
fn congruence(
    gpu: &GpuResources,
    Blocks {
        q,
        m,
        count: blocks,
    }: Blocks,
    x: &Part<'_, f64>,
    from: &Part<'_, f64>,
    work: &mut PartMut<'_, f64>,
    to: &mut PartMut<'_, f64>,
) -> Status {
    let (q, m, qm, len) = (as_i32(q)?, as_i32(m)?, as_i32(q * m)?, q * m * m);
    for b in 0..blocks {
        let block = part(from, b * len, len);
        gpu.gemm(OP_N, OP_N, qm, m, m, 1.0, &block, qm, x, m, 0.0, work, qm)?;
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            q,
            m,
            m,
            1.0,
            &part(work, 0, len),
            q,
            i64::from(qm),
            x,
            m,
            0,
            0.0,
            &mut part_mut(to, b * len, len),
            q,
            i64::from(qm),
            m,
        )?;
    }
    Ok(())
}
