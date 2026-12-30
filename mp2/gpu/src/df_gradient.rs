//! The DF-MP2 gradient's three-center term.
//!
//! `docs/mp2_gradient.md`, "The store": [`DfGradient`], its tenants of the caller's step scratch, its
//! least of the ERI buffer and the one function that forms the fitted
//! store, the metric weight W_PQ and the three-center term from the
//! relaxed density and Γ, by the manager's two transforms, its fit, two
//! Coulomb vectors and pass two. Written from the safe wrappers alone.

#![forbid(unsafe_code)]

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::Result;
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceBuf, Layout, Lease, Span};
use fb_core_gpu::device::{DeviceSlice, OP_N, blas_extent, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_integrals::df_eri::{
    Bases, Columns, CoulombPair, EriDims, EriManager, FitOf, Past, ResidentScratch, RunDensity,
    Store, ThreeCenterInto,
};

use crate::lagrangian::Integrals;

const GPU0: usize = 0;

/// The three-center term's tenants of the caller's step scratch at `n`
/// AOs, the one layout `mem_budget` declares and [`DfGradient::run`]
/// carves.
///
/// At the start of each kind on every GPU lie the fit's and pass
/// two's scratch ([`EriManager::three_center_scratch`] past
/// [`EriManager::fit_scratch`]), then on gpu0 alone D̄ in the MO basis,
/// `C D̄`, unless the caller lends it, and D_rel on the device and D̄'s
/// and D_rel's host ends pinned.
pub struct DfGradient {
    n: usize,
    lent: bool,
    device: usize,
    pinned: usize,
    manager: Past,
    d_bar: Span<f64>,
    left: Span<f64>,
    d_rel: Span<f64>,
    h_d_bar: Span<f64>,
    h_d_rel: Span<f64>,
}

/// What [`DfGradient::run`] reads, each array column-major.
pub struct Sources<'a, C, D> {
    /// The manager, the ERI's dimensions and the orbital basis.
    pub eri: Integrals<'a>,
    /// The aux basis.
    pub aux: &'a BasisSet,
    /// The frozen orbitals, the first of the occupied ones.
    pub frozen: usize,
    /// The occupied orbitals, frozen and active.
    pub o: usize,
    /// The SCF's C on gpu0, `n × n_mo`.
    pub c: &'a C,
    /// The SCF's D on gpu0, `n × n`.
    pub d: &'a D,
    /// The SCF's D on the host.
    pub d_host: &'a [f64],
    /// Γ_ia, laid out as B_ia (`n_aux × v × a`).
    pub gamma: &'a [f64],
    /// P in the MO basis, `n × n`.
    pub p_mo: &'a [f64],
    /// P_AO, `n × n`.
    pub p_ao: &'a [f64],
}

/// What [`DfGradient::run`] fills and keeps for the passes after it.
pub struct Stores<'a> {
    /// The store, S⁰ fitted in place.
    pub store: &'a mut [f64],
    /// Its partner, T.
    pub partner: &'a mut [f64],
    /// d, `n_aux`.
    pub d: &'a mut [f64],
    /// d_rel, `n_aux`.
    pub d_rel: &'a mut [f64],
    /// `C D̄` on gpu0, where the caller lends it.
    pub kept: Option<&'a mut DeviceBuf<f64>>,
}

/// The exchange's term and weight, where they are kept apart.
pub struct Exchange<'a> {
    /// The exchange's three-center term, `n_atom × 3`.
    pub three_center: &'a mut [f64],
    /// Wᴷ, `n_aux × n_aux`.
    pub w: &'a mut [f64],
}

/// The terms [`DfGradient::run`] leaves.
pub struct Terms<'a> {
    /// The three-center term, `n_atom × 3`.
    pub three_center: &'a mut [f64],
    /// W_PQ, `n_aux × n_aux`.
    pub w: &'a mut [f64],
    /// The exchange's term and Wᴷ, apart; fused into the two above when
    /// `None`.
    pub exchange: Option<Exchange<'a>>,
}

/// The store's dimensions: the aux functions and the frozen, active and virtual orbitals.
#[derive(Clone, Copy)]
struct Blocks {
    /// The aux functions.
    q: usize,
    /// The frozen orbitals.
    frozen: usize,
    /// The active occupied orbitals.
    a: usize,
    /// The virtual orbitals.
    v: usize,
}

/// `scale` times Γ, laid out as B_ia (`n_aux × n_vir × n_act`), added
/// into the active-virtual block of `store`, `n_aux × n_occ × n_mo`, at
/// the dimensions `at`.
fn av_add(store: &mut [f64], gamma: &[f64], at: Blocks, scale: f64) {
    let Blocks { q, frozen, a, v } = at;
    let o = frozen + a;
    for i in 0..a {
        for b in 0..v {
            let column = &mut store[q * (frozen + i + o * (o + b))..][..q];
            let of = &gamma[q * (b + v * i)..][..q];
            column.iter_mut().zip(of).for_each(|(s, g)| *s += scale * g);
        }
    }
}

/// D̄, the unit matrix on the `o` occupied orbitals plus `p_mo`, into `h_d_bar`, and D_rel, `d_host`
/// plus `p_ao`, into `h_d_rel`, each `n × n`.
fn fill_densities(
    n: usize,
    o: usize,
    p_mo: &[f64],
    d_host: &[f64],
    p_ao: &[f64],
    h_d_bar: &mut [f64],
    h_d_rel: &mut [f64],
) {
    h_d_bar.copy_from_slice(p_mo);
    for i in 0..o {
        h_d_bar[i + n * i] += 1.0;
    }
    for ((x, d), p) in h_d_rel.iter_mut().zip(d_host).zip(p_ao) {
        *x = d + p;
    }
}

/// −2 Γ into the active-virtual block of `store`'s first `len`, and whether the Hessian's sides are
/// kept: T and Γ beside S⁰, against zeros in `partner`, which add nothing to the weight.
fn gamma_into(
    store: &mut [f64],
    partner: &mut [f64],
    gamma: &[f64],
    len: usize,
    at: Blocks,
) -> bool {
    let hessian = store.len() > len;
    if hessian {
        store[len..2 * len].copy_from_slice(&partner[..len]);
        store[2 * len..].copy_from_slice(gamma);
        partner[len..].fill(0.0);
    }
    av_add(&mut store[..len], gamma, at, -2.0);
    hessian
}

/// Wᴶ from `d` and `d_rel` into `w`, `q` a column, added to what it holds where `fused`, then `d_rel − d` left in
/// `d_rel`.
fn coulomb_weight(q: usize, d: &[f64], d_rel: &mut [f64], w: &mut [f64], fused: bool) {
    for (col, w) in w.chunks_mut(q).enumerate() {
        for (row, x) in w.iter_mut().enumerate() {
            let w_j = 0.5 * d[row] * d[col] - 0.5 * (d_rel[row] * d[col] + d[row] * d_rel[col]);
            *x = if fused { *x + w_j } else { w_j };
        }
    }
    for (x, d) in d_rel.iter_mut().zip(d) {
        *x -= d;
    }
}

impl DfGradient {
    /// The tenants at the ERI's dimensions `dims`, `n_atom` atoms and `n`
    /// AOs; with `lent`, no `C D̄`, which [`Self::run`] then forms in the
    /// buffer its caller lends.
    #[must_use]
    pub fn new(dims: &EriDims, n_atom: usize, n: usize, lent: bool) -> Self {
        let n2 = n * n;
        let manager = EriManager::three_center_scratch(
            dims,
            n_atom,
            2,
            EriManager::fit_scratch(dims, Past::NONE),
        );
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(manager.device);
        let _: Span<u8> = pinned.span(manager.pinned);
        let d_bar = device.span(n2);
        let left = device.span(if lent { 0 } else { n2 });
        let d_rel = device.span(n2);
        let (h_d_bar, h_d_rel) = (pinned.span(n2), pinned.span(n2));
        Self {
            n,
            lent,
            device: device.bytes(),
            pinned: pinned.bytes(),
            manager,
            d_bar,
            left,
            d_rel,
            h_d_bar,
            h_d_rel,
        }
    }

    /// The `(device, pinned)` bytes of step scratch on GPU `gpu`: gpu0's
    /// whole layout, and on any other the fit's and pass two's alone.
    #[must_use]
    pub fn bytes(&self, gpu: usize) -> (usize, usize) {
        if gpu == GPU0 {
            (self.device, self.pinned)
        } else {
            (self.manager.device, self.manager.pinned)
        }
    }

    /// The `(device, pinned)` bytes of the ERI buffer [`Self::run`]'s calls
    /// take at their least batches, at `n` AOs and `o` occupied orbitals
    /// on `gpus` GPUs: the largest of a transform's, the Coulomb vector's,
    /// the fit's, a column of the store and of its partner, and pass
    /// two's, which a basis past the derivative kernels does not reach.
    #[must_use]
    pub fn least(
        dims: &EriDims,
        aux: &BasisSet,
        n: usize,
        o: usize,
        gpus: usize,
    ) -> (usize, usize) {
        let fit = 2 * dims.n_aux * size_of::<f64>();
        let pass_two = if EriManager::derivatives_reach(dims).is_ok() {
            EriManager::three_center_least(dims, aux, Columns::new(o, n), 2, gpus)
        } else {
            (0, 0)
        };
        [
            EriManager::transform_least(dims, (n, o)),
            EriManager::coulomb_vector_least(dims),
            (fit, fit),
            pass_two,
        ]
        .into_iter()
        .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)))
    }

    /// The three-center term, its tenants carved from `scratch`, and the
    /// aux batches of the two transforms and of pass two, in rows. On gpu0
    /// D̄, the unit matrix on the occupied block plus the relaxed density
    /// P in the MO basis, D_rel = D + P_AO, and `C D̄`, in `stores.kept`
    /// where the caller lends it (`n × n`, the layout [`Self::new`] cut
    /// `lent`) and left there on return; S⁰'s first term
    /// `T D̄` and T, two calls of [`EriManager::transform`], each against
    /// C_occ on the right and on the host when it returns; −2 Γ into S⁰'s
    /// active-virtual block on the host; the fit ([`EriManager::fit`]), S⁰
    /// fitted in place and `Wᴷ = W[S⁰, T]`, and for the Hessian's sides T
    /// and Γ in the same call against zeros, then `L⁻ᵀ T D̄ = S + 2 L⁻ᵀ Γ`
    /// into the partner; d and d_rel ([`EriManager::coulomb_vector`]) and
    /// Wᴶ; then pass two once ([`EriManager::three_center`]) over the store
    /// against C_occ and C at the scale −1 and the pairs `(d, D_rel)` and
    /// `(d_rel − d, D)`. The caller holds the manager's lock and every
    /// GPU's, as any reader of the manager.
    ///
    /// `from.eri`'s manager at its dimensions over its orbital basis and
    /// the aux basis `from.aux`; `from.o` occupied orbitals, the first
    /// `from.frozen` frozen, `a = o − frozen` active and `v = n − o`
    /// virtual. `stores.store` and `stores.partner` are each
    /// `len = n_aux o n` long, or `2 len + n_aux a v` to
    /// keep the Hessian's sides (S⁰ then `[S | c | L⁻ᵀ Γ]`, T then `[L⁻ᵀ T
    /// D̄ | …]`); `stores.d_rel` holds `d_rel − d` on return.
    /// `out` is the three-center term and W_PQ, fused, or with
    /// `out.exchange`'s term and Wᴷ apart. Each array is column-major.
    ///
    /// # Errors
    /// `Unsupported`, naming `step`, for a dimension past a gemm's; the
    /// manager's, a gemm's or a copy's failure.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[debug_requires(le!(from.frozen, from.o), "no more frozen orbitals than occupied ones")]
    #[debug_requires(le!(from.o, self.n), "no more occupied orbitals than AOs")]
    #[debug_requires(eq!(stores.kept.is_some(), self.lent), "C D̄ is lent where the layout was cut for it")]
    pub fn run<C: DeviceSlice<f64>, D: DeviceSlice<f64>>(
        self,
        held: &mut Held<'_>,
        scratch: &Lease<'_>,
        step: &str,
        from: &Sources<'_, C, D>,
        stores: Stores<'_>,
        out: Terms<'_>,
    ) -> Result<[usize; 3]> {
        let (manager, dims, basis, aux) =
            (from.eri.manager, from.eri.dims, from.eri.basis, from.aux);
        let (frozen, o, c, d, d_host) = (from.frozen, from.o, from.c, from.d, from.d_host);
        let (gamma, p_mo, p_ao) = (from.gamma, from.p_mo, from.p_ao);
        let (store, partner, kept) = (stores.store, stores.partner, stores.kept);
        let (d_vec, d_rel_vec) = (stores.d, stores.d_rel);
        let (three_center, w, exchange) = (out.three_center, out.w, out.exchange);
        let (n, q) = (self.n, dims.n_aux);
        let (n2, a, v) = (n * n, o - frozen, n - o);
        let (c_full, c_occ, d_scf) = (part(c, 0, n2), part(c, 0, n * o), part(d, 0, n2));

        // D̄, the unit matrix on the occupied block plus P, and D_rel.
        let stage = scope!("densities");
        let mut h_d_bar = scratch.pinned(GPU0, self.h_d_bar);
        let mut h_d_rel = scratch.pinned(GPU0, self.h_d_rel);
        fill_densities(n, o, p_mo, d_host, p_ao, &mut h_d_bar, &mut h_d_rel);
        let mut d_bar = scratch.device(GPU0, self.d_bar);
        let mut own;
        let mut left = if let Some(kept) = kept {
            part_mut(kept, 0, n2)
        } else {
            own = scratch.device(GPU0, self.left);
            part_mut(&mut own, 0, n2)
        };
        let mut d_rel = scratch.device(GPU0, self.d_rel);
        {
            let gpu = held.gpu(GPU0);
            let dn = blas_extent(step, n)?;
            // Nothing rewrites these host ends: the `Pending`s are
            // dropped, the bytes carved to the step's end.
            drop(gpu.stream().upload(&mut d_bar, h_d_bar)?);
            drop(gpu.stream().upload(&mut d_rel, h_d_rel)?);
            gpu.gemm(
                OP_N, OP_N, dn, dn, dn, 1.0, c, dn, &d_bar, dn, 0.0, &mut left, dn,
            )?;
        }
        stage.end([held.gpu(GPU0).stream()])?;
        // S⁰'s first term, Σ_q T_iq D̄_qp, and T: the k columns on the left.
        let len = q * o * n;
        let stage = scope!("transforms");
        let transform = manager.transform(
            dims,
            basis,
            held,
            (part(&left, 0, n2), n),
            (c_occ, o),
            (None, &mut store[..len]),
        )?;
        let partner_width = manager.transform(
            dims,
            basis,
            held,
            (c_full, n),
            (c_occ, o),
            (None, &mut partner[..len]),
        )?;
        drop(stage);
        // −2 Γ_Q,ia into the active-virtual block; for the Hessian, T and
        // Γ beside S⁰ against zeros, which add nothing to the weight.
        let stage = scope!("gamma");
        let at = Blocks { q, frozen, a, v };
        let hessian = gamma_into(store, partner, gamma, len, at);
        drop(stage);
        // The fit: S = L⁻ᵀ S⁰ in place, Wᴷ = W[S⁰, T].
        let (three_center_k, w_k) = match exchange {
            Some(k) => (Some(k.three_center), k.w),
            None => (None, &mut *w),
        };
        let fused = three_center_k.is_none();
        let mut resident = ResidentScratch::new(scratch, Past::NONE);
        manager.fit(
            dims,
            held,
            &mut resident,
            usize::MAX,
            FitOf::host(store, &*partner),
            w_k,
        )?;
        // L⁻ᵀ T D̄ = S + 2 L⁻ᵀ Γ into the partner's first slab.
        if hessian {
            partner[..len].copy_from_slice(&store[..len]);
            av_add(&mut partner[..len], &store[2 * len..], at, 2.0);
        }
        // d and d_rel, then Wᴶ, then d_rel − d.
        let stage = scope!("coulomb");
        manager.coulomb_vector(dims, basis, held, d_scf, d_vec)?;
        manager.coulomb_vector(dims, basis, held, part(&d_rel, 0, n2), d_rel_vec)?;
        coulomb_weight(q, d_vec, d_rel_vec, w, fused);
        drop(stage);
        // Pass two.
        let pairs: [CoulombPair<'_>; 2] = [(&*d_vec, part(&d_rel, 0, n2)), (&*d_rel_vec, d_scf)];
        manager.three_center(
            dims,
            Bases::new(basis, aux),
            held,
            &mut ResidentScratch::new(scratch, EriManager::fit_scratch(dims, Past::NONE)),
            RunDensity {
                coulomb: &pairs,
                store: Store::new(&store[..len], c_occ, c_full, -1.0),
            },
            ThreeCenterInto {
                three_center,
                exchange: three_center_k,
            },
        )?;
        Ok([transform, partner_width, manager.gradient_width()])
    }
}
