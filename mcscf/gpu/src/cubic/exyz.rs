//! Eq. exyz's connection terms (`docs/casscf_cubic.md`, "The
//! state-specific cubic"), at a density 𝔡 = (γ, Γ, ω) handed in: a
//! root's, or the relaxed one. Each is `(3 n_atom)³` at `(x 3 n_atom + y)
//! 3 n_atom + z`, hartree/bohr³, symmetric in (x, y, z); every matrix
//! below is in the MO basis of C, 𝒲 = sym F, Φ^z = sym F\[I^(z)\], and C
//! Cᵀ = S⁻¹ as `exy`'s rotation takes it:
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
//!
//! **The rotation**, [`Tenants::rotated`]: the pieces' derivative along C
//! → C (1 + ε K) at fixed MO-basis RDMs, k = 3's share of z's orbital part
//! at a state average's root (`docs/casscf_cubic.md`, "A state average's
//! root"), as [`super::explicit::Tenants::rotated`] is the explicit pass's.
//! Every input but F and F\[I^(z)\] moves with the orbitals alone: S^x
//! and h through C, and L, h^(z) and W^z as `Xᵀ · X` on each `n_mo²`
//! block, X = 1 + tK, their AO objects being fixed; F and F\[I^(z)\]
//! move by the caller's derivatives F′ and F\[I^(z)\]′, as `F + t F′`.
//! The pieces are then a polynomial of degree at most 10 in t (`thrice`'s
//! τ^x, L and τ^y of degree two each and Z^z of four), and the derivative
//! is the central stencil over t = ±h, …, ±5h, exact through degree 10,
//! of [`Tenants::build`] at inputs moved on gpu0: no integral is formed
//! again. h = 0.2 / ‖K‖_F keeps ‖5 h K‖ ≤ 1, so the stencil's rounding is
//! about ten times a build's, relative to the derivative.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::EriDims;
use fb_integrals_host::s_overlap_cubic::overlap_cubic_into;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;

use crate::exy::occupied_rdms;
use crate::gradient::whole;
use crate::{OP_N, OP_T, home};

/// The GPU the pieces run on.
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
    ) -> Spans {
        let (n, m, q, n3) = (dims.n_ao, n_mo, dims.n_aux, 3 * n_atom);
        let o = n_core + n_act;
        let (oo, o4) = (o * o, o.pow(4));
        Spans {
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
    pub fn with_rotation(mut self, (device, pinned): (&mut Layout, &mut Layout)) -> Spans {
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

/// `out[x + n3 y] = ⟨τ^xy, Φ⟩ = −½ ⟨S^xy, C Φ Cᵀ⟩ + ¾ tr(Φ S^x S^y)` for
/// the symmetric `m × m` Φ at C, `n × m`, and the S stack `s`, through
/// `scratch` and the host end `io`, which it gives back.
#[allow(clippy::too_many_arguments, reason = "the pieces' shared operands")]
fn pair_connection<'h>(
    gpu: &GpuResources,
    basis: &BasisSet,
    (n, m, n3): (i32, i32, i32),
    (c, s, phi): (&Part<'_, f64>, &Part<'_, f64>, &Part<'_, f64>),
    (half, weight, products, gram): (
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
    ),
    mut io: PinnedScratch<'h, f64>,
    out: &mut [f64],
) -> Result<PinnedScratch<'h, f64>> {
    let nn = (n * n) as usize;
    to_ao(gpu, (n, m), (c, phi), half, weight)?;
    io = turn_read!(gpu.stream().download(io, &part(weight, 0, nn))?)?;
    let v = overlap_hessian(basis, &io[..nn]);
    products_gram(gpu, (m, n3), (phi, s), products, gram)?;
    io = turn_read!(gpu.stream().download(io, &part(gram, 0, gram.len()))?)?;
    for (o, (g, v)) in out.iter_mut().zip(io.iter().zip(&v)) {
        *o = 0.75 * g - 0.5 * v;
    }
    Ok(io)
}

/// `t` summed over its splits in place, `t[x, y, z] ← t[y, z, x] + t[x,
/// z, y] + t[x, y, z]`, t symmetric in its first two indices: each orbit
/// of (x, y, z) under the permutations is read and then written whole.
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
    (q, m, o): (i32, i32, i32),
    (x, s): (&Part<'_, f64>, &Part<'_, f64>),
    y: &mut PartMut<'_, f64>,
) -> Status {
    let (qm, qo) = (i64::from(q) * i64::from(m), i64::from(q) * i64::from(o));
    gpu.gemm_strided_batched(
        OP_N, OP_N, q, o, m, -0.5, x, q, qm, s, m, 0, 0.0, y, q, qo, m,
    )
}

/// `to = Xᵀ from X` on each of `blocks` blocks `(Q, p, r)` at `Q + q (p
/// + n_mo r)`, `q n_mo²` each, through `work`, one block.
fn congruence(
    gpu: &GpuResources,
    (q, m, blocks): (i32, i32, usize),
    (x, from): (&Part<'_, f64>, &Part<'_, f64>),
    work: &mut PartMut<'_, f64>,
    to: &mut PartMut<'_, f64>,
) -> Status {
    let (qm, len) = (q * m, (q * m * m) as usize);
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

impl Tenants<'_> {
    /// The pieces into `into` (the module's table) at the orbitals `c`,
    /// `n_ao × n_mo` on gpu0, the generalized Fock at the density `fock`,
    /// `n_mo²` on gpu0 (`fock::Matrices::generalized`'s form), and the
    /// density's active `(γ, Γ, ω)` on the host (`gamma` `n_act²`,
    /// `gamma2` `n_act⁴`), the form of [`crate::gradient`]'s functional.
    /// `s_x` is the overlap's first derivatives by every coordinate, `3
    /// n_atom n_ao²` on the host
    /// (`fb_integrals_host::one_electron_derivative::overlap_derivative_into`
    /// over every atom), and `fock_x` F\[I^(z)\] of every coordinate at the
    /// same density, `3 n_atom n_mo²` on the host. On gpu0, `factor` is L, the
    /// fitted factor over (C, C) ([`fb_integrals::df_eri::EriManager::transform`]'s
    /// `(Q, p, q)` at `Q + n_aux (p + n_mo q)`), `h` the AO `T + V`, `n_ao²`,
    /// and `h_x` and `w_x` h^(z) and W^z of every coordinate, as
    /// [`crate::derivative::Tenants::integrals`] writes its `h` and `w`
    /// over every atom. `basis` is the orbital set, placed
    /// `primitive_normalized()`. Each piece holds the entries whose three
    /// indices are all in `coordinates`, every other entry zero: an
    /// entry reads only its own coordinates' S^x, F\[I^(z)\], h^(z) and
    /// W^z, so a set gives the whole tensor's entries over it.
    ///
    /// # Errors
    /// An enqueue's, a launch's or a read's failure.
    ///
    /// # Panics
    /// If an earlier call failed partway, which took the host end of the
    /// tenants with it.
    #[debug_requires(
        eq!(self.shape.n, basis.nao_sphe() as usize)
            && eq!(self.shape.atoms, basis.natoms() as usize),
        "the tenants were laid out for this basis"
    )]
    #[debug_requires(
        le!(1, self.shape.a) && le!(self.shape.nc + self.shape.a, self.shape.m),
        "n_act at least 1, the occupied orbitals within C's n_mo columns"
    )]
    #[debug_requires(
        fits_i32!((3 * self.shape.atoms * self.shape.q * self.shape.m).checked_mul(self.shape.m))
            && fits_i32!(self.shape.n.checked_mul(self.shape.n))
            && fits_i32!((self.shape.nc + self.shape.a).checked_pow(4)),
        "3 n_atom n_aux n_mo², n_ao² and n_occ⁴ are 32-bit extents"
    )]
    #[debug_requires(
        eq!(c.len(), self.shape.n * self.shape.m) && eq!(fock.len(), self.shape.m * self.shape.m),
        "C is n_ao × n_mo and F n_mo²"
    )]
    #[debug_requires(
        eq!(gamma.len(), self.shape.a * self.shape.a) && eq!(gamma2.len(), self.shape.a.pow(4)),
        "γ is n_act² and Γ n_act⁴"
    )]
    #[debug_requires(
        eq!(s_x.len(), 3 * self.shape.atoms * self.shape.n * self.shape.n)
            && eq!(fock_x.len(), 3 * self.shape.atoms * self.shape.m * self.shape.m),
        "S^x is 3 n_atom n_ao² and F[I^(z)] 3 n_atom n_mo²"
    )]
    #[debug_requires(
        eq!(factor.len(), self.shape.q * self.shape.m * self.shape.m)
            && eq!(h.len(), self.shape.n * self.shape.n)
            && eq!(h_x.len(), 3 * self.shape.atoms * self.shape.m * self.shape.m)
            && eq!(w_x.len(), self.shape.q * h_x.len()),
        "L is n_aux n_mo², h n_ao², h^(z) 3 n_atom n_mo² and W 3 n_atom n_aux n_mo²"
    )]
    #[debug_requires(
        eq!(into.third.len(), (3 * self.shape.atoms).pow(3))
            && eq!(into.fock_first.len(), (3 * self.shape.atoms).pow(3))
            && eq!(into.twice_first.len(), (3 * self.shape.atoms).pow(3))
            && eq!(into.twice_second.len(), (3 * self.shape.atoms).pow(3))
            && eq!(into.thrice.len(), (3 * self.shape.atoms).pow(3)),
        "each piece is (3 n_atom)³"
    )]
    #[debug_requires(
        coordinates.clone().is_sorted_by(|a, b| a < b)
            && coordinates.clone().all(|x| x < 3 * self.shape.atoms),
        "the coordinates are increasing and the molecule's"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the point, the density, the integrals and the pieces"
    )]
    #[allow(clippy::too_many_lines, reason = "the pieces, step by step")]
    #[track_caller]
    pub fn build(
        &mut self,
        basis: &BasisSet,
        held: &mut Held<'_>,
        (c, fock): (Part<'_, f64>, Part<'_, f64>),
        (gamma, gamma2, omega): (&[f64], &[f64], f64),
        (s_x, fock_x): (&[f64], &[f64]),
        (factor, h, h_x, w_x): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        coordinates: impl Iterator<Item = usize> + Clone,
        into: Connection<'_>,
    ) -> Status {
        let Shape {
            n,
            m,
            nc,
            a,
            q,
            atoms,
        } = self.shape;
        let set = coordinates;
        let (n3, o) = (3 * atoms, nc + a);
        let (mm, nn, oo, qoo) = (m * m, n * n, o * o, q * o * o);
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
            h_mo,
            gram,
            d_occ,
            gamma_occ,
            b_oo,
            g_fit,
            w_oo,
            g_w,
            zs,
            zw,
            lt,
            wt,
            h_raw,
            h_pair: pair,
            h_io,
            ..
        } = self;
        let (mut s_mo, mut left, mut products) = (whole(s_mo), whole(left), whole(products));
        let (mut s_ao, mut half, mut weight) = (whole(s_ao), whole(half), whole(weight));
        let (mut raw, mut sym, mut l, mut gram) = (whole(raw), whole(sym), whole(l), whole(gram));
        let (mut h_mo, mut d_occ, mut gamma_occ) = (whole(h_mo), whole(d_occ), whole(gamma_occ));
        let (mut b_oo, mut g_fit, mut w_oo, mut g_w) =
            (whole(b_oo), whole(g_fit), whole(w_oo), whole(g_w));
        let (mut zs, mut zw, mut lt, mut wt) = (whole(zs), whole(zw), whole(lt), whole(wt));
        // The extents the BLAS takes, each within the contracts' i32.
        let (ni, mi, n3i) = (n as i32, m as i32, n3 as i32);
        let (oi, qi, ooi) = (o as i32, q as i32, oo as i32);
        let (qoi, qmi, moi, mmi) = (qi * oi, qi * mi, mi * oi, mm as i32);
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
        for z in set.clone() {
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
            for x in set.clone() {
                for y in set.clone() {
                    into.third[at(x, y, z)] += 1.5 * u[x * n3 + y];
                }
            }
            for b in set.clone() {
                for d in set.clone() {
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
        for z in set.clone() {
            io[..mm].copy_from_slice(&fock_x[z * mm..(z + 1) * mm]);
            io = turn_read!(gpu.stream().upload(&mut raw, io)?)?;
            symmetrized(gpu, mi, &part(&raw, 0, mm), &mut l)?;
            io = pair_connection(
                gpu,
                basis,
                (ni, mi, n3i),
                (&c, &s, &part(&l, 0, mm)),
                (&mut half, &mut weight, &mut products, &mut gram),
                io,
                pair,
            )?;
            for x in set.clone() {
                for y in set.clone() {
                    into.fock_first[at(x, y, z)] = 2.0 * pair[x + n3 * y];
                }
            }
        }
        splits(into.fock_first, n3);

        // 5. D and Γ over the occupied orbitals, h in the MO basis, L's
        //    occupied block `(Q, i, j)` at `Q + n_aux (i + n_occ j)` and G.
        {
            let (d_host, rest) = io.split_at_mut(oo);
            occupied_rdms(
                (nc, a),
                (gamma, gamma2, omega),
                (d_host, &mut rest[..o.pow(4)], h_raw),
            );
        }
        io = turn_read!(gpu.stream().upload(&mut d_occ, io)?)?;
        io.copy_within(oo..oo + o.pow(4), 0);
        io = turn_read!(gpu.stream().upload(&mut gamma_occ, io)?)?;
        gpu.gemm(
            OP_N, OP_N, ni, mi, ni, 1.0, &h, ni, &c, ni, 0.0, &mut half, ni,
        )?;
        gpu.gemm(
            OP_T, OP_N, mi, mi, ni, 1.0, &c, ni, &half, ni, 0.0, &mut h_mo, mi,
        )?;
        let occupied = |gpu: &GpuResources, x: &Part<'_, f64>, out: &mut PartMut<'_, f64>| {
            gpu.geam(OP_N, OP_N, qoi, oi, 1.0, x, qmi, 0.0, x, qmi, out, qoi)
        };
        // `out = scale X_oo Γ` over the pair index, `n_aux × n_occ²`.
        let fold =
            |gpu: &GpuResources, scale: f64, x: &Part<'_, f64>, out: &mut PartMut<'_, f64>| {
                gpu.gemm(
                    OP_N, OP_N, qi, ooi, ooi, scale, x, qi, &gamma_occ, ooi, 0.0, out, qi,
                )
            };
        occupied(gpu, &factor, &mut b_oo)?;
        fold(gpu, 1.0, &part(&b_oo, 0, qoo), &mut g_fit)?;

        // 6. Z^z = Γ (L τ^z + τ^z L)_oo of every z, and H^z (the module's
        //    H[τ^z]) into the first n_occ columns of `raw`, then
        //    `⟨τ^xy, sym H^z⟩`.
        for z in set.clone() {
            let sz = part(&s, z * mm, mm);
            turned(gpu, (qi, mi, oi), (&factor, &sz), &mut lt)?;
            let mut z_z = part_mut(&mut zs, z * qoo, qoo);
            fold(gpu, 2.0, &part(&lt, 0, qoo), &mut z_z)?;
            gpu.gemm(
                OP_N, OP_N, mi, oi, mi, -0.5, &h_mo, mi, &sz, mi, 0.0, &mut half, mi,
            )?;
            gpu.stream().zero(&mut raw)?;
            gpu.gemm(
                OP_N, OP_N, mi, oi, oi, 2.0, &half, mi, &d_occ, oi, 0.0, &mut raw, mi,
            )?;
            gpu.gemm(
                OP_T, OP_N, mi, oi, qoi, 2.0, &lt, qoi, &g_fit, qoi, 1.0, &mut raw, mi,
            )?;
            gpu.gemm(
                OP_T,
                OP_N,
                mi,
                oi,
                qoi,
                2.0,
                &factor,
                qmi,
                &part(&zs, z * qoo, qoo),
                qoi,
                1.0,
                &mut raw,
                mi,
            )?;
            symmetrized(gpu, mi, &part(&raw, 0, mm), &mut l)?;
            io = pair_connection(
                gpu,
                basis,
                (ni, mi, n3i),
                (&c, &s, &part(&l, 0, mm)),
                (&mut half, &mut weight, &mut products, &mut gram),
                io,
                pair,
            )?;
            for x in set.clone() {
                for y in set.clone() {
                    into.twice_second[at(x, y, z)] = pair[x + n3 * y];
                }
            }
        }
        splits(into.twice_second, n3);

        // 7. A y at a time: `M3^z = Σ_Q (L τ^y_occ) Z^z_Q` of every z into
        //    `products`, then its Gram matrix against τ_occ; and for each z
        //    H^(z)[τ^y] into `left`, then its Gram matrix. Step 3 is done
        //    with both stacks.
        for y in set.clone() {
            let sy = part(&s, y * mm, mm);
            turned(gpu, (qi, mi, oi), (&factor, &sy), &mut lt)?;
            gpu.gemm(
                OP_T,
                OP_N,
                mi,
                oi * n3i,
                qoi,
                1.0,
                &lt,
                qoi,
                &part(&zs, 0, n3 * qoo),
                qoi,
                0.0,
                &mut products,
                mi,
            )?;
            gpu.gemm(
                OP_T,
                OP_N,
                n3i,
                n3i,
                moi,
                -1.0,
                &s,
                mmi,
                &part(&products, 0, n3 * m * o),
                moi,
                0.0,
                &mut gram,
                n3i,
            )?;
            io = turn_read!(gpu.stream().download(io, &gram)?)?;
            for x in set.clone() {
                for z in set.clone() {
                    into.thrice[at(x, y, z)] = io[x + n3 * z];
                }
            }
            for z in set.clone() {
                let wz = part(&w_x, z * q * mm, q * mm);
                occupied(gpu, &wz, &mut w_oo)?;
                fold(gpu, 1.0, &part(&w_oo, 0, qoo), &mut g_w)?;
                turned(gpu, (qi, mi, oi), (&wz, &sy), &mut wt)?;
                fold(gpu, 2.0, &part(&wt, 0, qoo), &mut zw)?;
                let mut m1 = part_mut(&mut left, z * m * o, m * o);
                gpu.gemm(
                    OP_N,
                    OP_N,
                    mi,
                    oi,
                    mi,
                    -0.5,
                    &part(&h_x, z * mm, mm),
                    mi,
                    &sy,
                    mi,
                    0.0,
                    &mut half,
                    mi,
                )?;
                gpu.gemm(
                    OP_N, OP_N, mi, oi, oi, 2.0, &half, mi, &d_occ, oi, 0.0, &mut m1, mi,
                )?;
                gpu.gemm(
                    OP_T, OP_N, mi, oi, qoi, 2.0, &wt, qoi, &g_fit, qoi, 1.0, &mut m1, mi,
                )?;
                gpu.gemm(
                    OP_T, OP_N, mi, oi, qoi, 2.0, &lt, qoi, &g_w, qoi, 1.0, &mut m1, mi,
                )?;
                gpu.gemm(
                    OP_T,
                    OP_N,
                    mi,
                    oi,
                    qoi,
                    2.0,
                    &wz,
                    qmi,
                    &part(&zs, y * qoo, qoo),
                    qoi,
                    1.0,
                    &mut m1,
                    mi,
                )?;
                gpu.gemm(
                    OP_T, OP_N, mi, oi, qoi, 2.0, &factor, qmi, &zw, qoi, 1.0, &mut m1, mi,
                )?;
            }
            gpu.gemm(
                OP_T,
                OP_N,
                n3i,
                n3i,
                moi,
                -0.5,
                &s,
                mmi,
                &part(&left, 0, n3 * m * o),
                moi,
                0.0,
                &mut gram,
                n3i,
            )?;
            io = turn_read!(gpu.stream().download(io, &gram)?)?;
            for x in set.clone() {
                for z in set.clone() {
                    into.twice_first[at(x, y, z)] = io[x + n3 * z];
                }
            }
        }
        splits(into.thrice, n3);
        splits(into.twice_first, n3);
        for piece in [
            into.third,
            into.fock_first,
            into.twice_first,
            into.twice_second,
            into.thrice,
        ] {
            outside_zeroed(piece, n3, set.clone());
        }
        *h_io = Some(io);
        Ok(())
    }

    /// The pieces' derivative along C → C (1 + ε K) into `into` (the
    /// module's "The rotation"), every argument [`Self::build`]'s at the
    /// point but `kappa`, K, `n_mo²` on gpu0 (column-major, C's columns),
    /// `fock_k` F′, `n_mo²` on gpu0, and `fock_x_k` F\[I^(z)\]′ of every
    /// coordinate, `3 n_atom n_mo²` on the host: the derivatives along K of
    /// F and F\[I^(z)\] at the same RDMs. L, h^(z) and W^z are moved here.
    ///
    /// # Errors
    /// An enqueue's, a launch's or a read's failure.
    ///
    /// # Panics
    /// If the spans were laid out without [`Spans::with_rotation`]. If an
    /// earlier call failed partway, which took a host end of the tenants
    /// with it.
    #[debug_requires(
        eq!(self.shape.n, basis.nao_sphe() as usize)
            && eq!(self.shape.atoms, basis.natoms() as usize),
        "the tenants were laid out for this basis"
    )]
    #[debug_requires(
        fits_i32!((3 * self.shape.atoms * self.shape.q * self.shape.m).checked_mul(self.shape.m)),
        "3 n_atom n_aux n_mo² is a 32-bit extent"
    )]
    #[debug_requires(
        eq!(c.len(), self.shape.n * self.shape.m)
            && eq!(kappa.len(), self.shape.m * self.shape.m)
            && eq!(fock.len(), self.shape.m * self.shape.m)
            && eq!(fock_k.len(), fock.len()),
        "C is n_ao × n_mo, and K, F and F′ n_mo²"
    )]
    #[debug_requires(
        eq!(fock_x.len(), 3 * self.shape.atoms * self.shape.m * self.shape.m)
            && eq!(fock_x_k.len(), fock_x.len()),
        "F[I^(z)] and its derivative are 3 n_atom n_mo²"
    )]
    #[debug_requires(
        eq!(factor.len(), self.shape.q * self.shape.m * self.shape.m)
            && eq!(h_x.len(), 3 * self.shape.atoms * self.shape.m * self.shape.m)
            && eq!(w_x.len(), self.shape.q * h_x.len()),
        "L is n_aux n_mo², h^(z) 3 n_atom n_mo² and W 3 n_atom n_aux n_mo²"
    )]
    #[debug_requires(
        eq!(into.third.len(), (3 * self.shape.atoms).pow(3))
            && eq!(into.fock_first.len(), (3 * self.shape.atoms).pow(3))
            && eq!(into.twice_first.len(), (3 * self.shape.atoms).pow(3))
            && eq!(into.twice_second.len(), (3 * self.shape.atoms).pow(3))
            && eq!(into.thrice.len(), (3 * self.shape.atoms).pow(3)),
        "each piece is (3 n_atom)³"
    )]
    #[debug_requires(
        coordinates.clone().is_sorted_by(|a, b| a < b)
            && coordinates.clone().all(|x| x < 3 * self.shape.atoms),
        "the coordinates are increasing and the molecule's"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the point and its rotation, the density, the integrals and the pieces"
    )]
    #[allow(
        clippy::too_many_lines,
        reason = "the inputs at each t, then the build"
    )]
    #[track_caller]
    pub fn rotated(
        &mut self,
        basis: &BasisSet,
        held: &mut Held<'_>,
        (c, kappa): (Part<'_, f64>, Part<'_, f64>),
        (fock, fock_k): (Part<'_, f64>, Part<'_, f64>),
        rdms: (&[f64], &[f64], f64),
        (s_x, fock_x, fock_x_k): (&[f64], &[f64], &[f64]),
        (factor, h, h_x, w_x): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        coordinates: impl Iterator<Item = usize> + Clone,
        into: Connection<'_>,
    ) -> Status {
        let Shape { n, m, q, atoms, .. } = self.shape;
        let (n3, mm) = (3 * atoms, m * m);
        let n33 = n3.pow(3);
        let (ni, mi, qi) = (n as i32, m as i32, q as i32);
        let mut rotation = self
            .rotation
            .take()
            .expect("the spans were laid out with the rotation");
        let Rotation {
            eye,
            x,
            c: c_t,
            fock: fock_t,
            factor: factor_t,
            work,
            h_x: h_x_t,
            w_x: w_x_t,
            h_kappa,
            h_fock_x,
            h_pieces,
        } = &mut rotation;
        let (mut eye, mut x, mut c_t, mut fock_t) =
            (whole(eye), whole(x), whole(c_t), whole(fock_t));
        let (mut factor_t, mut work) = (whole(factor_t), whole(work));
        let (mut h_x_t, mut w_x_t) = (whole(h_x_t), whole(w_x_t));
        let Connection {
            third,
            fock_first,
            twice_first,
            twice_second,
            thrice,
        } = into;
        let mut outs = [third, fock_first, twice_first, twice_second, thrice];
        for out in &mut outs {
            out.fill(0.0);
        }

        // 1. The identity up, K down, and the step h.
        let step = {
            let gpu = held.gpu(GPU0);
            let mut k = home(h_kappa, "K's");
            k.fill(0.0);
            for p in 0..m {
                k[p * (m + 1)] = 1.0;
            }
            k = turn_read!(gpu.stream().upload(&mut eye, k)?)?;
            k = turn_read!(gpu.stream().download(k, &kappa)?)?;
            let norm = k[..mm].iter().map(|v| v * v).sum::<f64>().sqrt();
            *h_kappa = Some(k);
            if norm > 0.0 { 0.2 / norm } else { 1.0 }
        };

        // 2. At each t, X = 1 + tK, the inputs moved there, and the build.
        for (k, weight) in (1..).zip(STENCIL) {
            for sign in [1.0, -1.0] {
                let t = sign * f64::from(k) * step;
                {
                    let gpu = held.gpu(GPU0);
                    gpu.geam(OP_N, OP_N, mi, mi, t, &kappa, mi, 1.0, &eye, mi, &mut x, mi)?;
                    gpu.gemm(
                        OP_N, OP_N, ni, mi, mi, 1.0, &c, ni, &x, mi, 0.0, &mut c_t, ni,
                    )?;
                    gpu.geam(
                        OP_N,
                        OP_N,
                        mi,
                        mi,
                        1.0,
                        &fock,
                        mi,
                        t,
                        &fock_k,
                        mi,
                        &mut fock_t,
                        mi,
                    )?;
                    let xp = part(&x, 0, mm);
                    congruence(gpu, (qi, mi, 1), (&xp, &factor), &mut work, &mut factor_t)?;
                    congruence(gpu, (1, mi, n3), (&xp, &h_x), &mut work, &mut h_x_t)?;
                    congruence(gpu, (qi, mi, n3), (&xp, &w_x), &mut work, &mut w_x_t)?;
                }
                for ((f, f0), fk) in h_fock_x.iter_mut().zip(fock_x).zip(fock_x_k) {
                    *f = f0 + t * fk;
                }
                let mut parts = h_pieces.chunks_exact_mut(n33);
                let mut piece = || parts.next().unwrap_or_default();
                let (p0, p1, p2, p3, p4) = (piece(), piece(), piece(), piece(), piece());
                self.build(
                    basis,
                    held,
                    (part(&c_t, 0, n * m), part(&fock_t, 0, mm)),
                    rdms,
                    (s_x, &h_fock_x[..n3 * mm]),
                    (
                        part(&factor_t, 0, q * mm),
                        h,
                        part(&h_x_t, 0, n3 * mm),
                        part(&w_x_t, 0, n3 * q * mm),
                    ),
                    coordinates.clone(),
                    Connection {
                        third: p0,
                        fock_first: p1,
                        twice_first: p2,
                        twice_second: p3,
                        thrice: p4,
                    },
                )?;
                let scale = sign * weight / step;
                for (out, piece) in outs.iter_mut().zip(h_pieces.chunks_exact(n33)) {
                    for (o, p) in out.iter_mut().zip(piece) {
                        *o += scale * p;
                    }
                }
            }
        }
        self.rotation = Some(rotation);
        Ok(())
    }
}
