//! The DF-MP2 Hessian's response part (`docs/mp2_hessian.md`, "The
//! Hessian"): the eight terms the orbitals' first-order response gives,
//! over every pair of nuclear coordinates and against the field
//! ([`response_part`]), its layout ([`response_tenants`],
//! [`ResponseTenants`]), its inputs ([`ResponseInputs`]) and host buffers
//! ([`ResponseBuffers`]). Moved from `fb-steps`'
//! `steps/src/steps/mp2/hessian/response.rs` (#3828); the
//! `mp2_hessian_response` step calls it.

use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::{DeviceBuf, DeviceScratch, HeapSlab, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, part, part_mut, wwr_blas_operation};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{EriDims, EriManager, ResidentScratch};
use fb_integrals_host::df_metric_hessian::metric_first_gather;
use fb_integrals_host::pool::HostPool;

use super::{dim, dot, dot_rows, fock_block, orbital_response};

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
/// gpu0, where the products run.
const GPU0: usize = 0;
/// The field's components.
const DIPOLE: usize = 3;

/// What the response part reads: the orbital energies, C, D and S on
/// gpu0, `hessian_shell`'s M¹ store, `hessian_response`'s U, frozen-
/// active block, whole stacks `[S, F, G]` and field `[U^F, μ, G(D^F)]`,
/// the MP2 Γ, `mp2_response`'s P (MO), W (AO) and G(P) (AO), and the
/// amplitudes' part's P^(x)_ij, P^(x)_ab, first-order Y and rotated stack.
pub struct ResponseInputs<'a> {
    /// Every orbital's energy.
    pub eps: &'a [f64],
    /// C on gpu0.
    pub c_device: &'a DeviceBuf<f64>,
    /// The SCF's density on gpu0.
    pub d_device: &'a DeviceBuf<f64>,
    /// The overlap on gpu0.
    pub s: &'a DeviceBuf<f64>,
    /// `hessian_shell`'s M¹ store.
    pub metric_first: &'a [f64],
    /// `hessian_response`'s U, the CPHF's virtual-occupied block.
    pub u: &'a [f64],
    /// `hessian_response`'s frozen-active block of U.
    pub frozen_active: &'a [f64],
    /// `hessian_response`'s whole stacks, `[S_po, F_po, G_po]`.
    pub stacks: [&'a [f64]; 3],
    /// `hessian_response`'s field, `[U^F, μ, G(D^F)]`.
    pub field: [&'a [f64]; 3],
    /// The MP2 Γ.
    pub gamma: &'a [f64],
    /// `mp2_response`'s relaxed density in the MO basis.
    pub p_mo: &'a [f64],
    /// `mp2_response`'s W in the AO basis.
    pub w_ao: &'a [f64],
    /// `mp2_response`'s G(P) in the AO basis.
    pub g_ao: &'a [f64],
    /// The amplitudes' part's P^(x)_ij.
    pub p_ij: &'a [f64],
    /// The amplitudes' part's P^(x)_ab.
    pub p_ab: &'a [f64],
    /// The amplitudes' part's first-order Y.
    pub y: &'a [f64],
    /// The amplitudes' part's rotated stack.
    pub rotated: &'a [f64],
}

/// The response part's host buffers, charged by a caller's `mem_budget`.
pub struct ResponseBuffers {
    /// The eight terms, `8 × 3 n_atom × 3 n_atom`.
    pub terms: HeapSlab<f64>,
    /// The field's terms, `8 × (3 n_atom + 3) × 3`.
    pub field_terms: HeapSlab<f64>,
    /// U^x, `U^x D̄`, `U^x W`, `U^x P` and `G(P) U^x`, `n_mo² × (3 n_atom +
    /// 3)` each, the field's three columns last; Zns^x and `G^[x](P)`,
    /// `n_mo² × 3 n_atom` each.
    pub stacks: [HeapSlab<f64>; 7],
    /// F̃^x's active and virtual blocks, `(n_act² + n_vir²) × (3 n_atom +
    /// 3)`.
    pub fock: HeapSlab<f64>,
    /// `L⁻ᵀ Γ`, `n_aux n_act n_vir`.
    pub c_gamma: HeapSlab<f64>,
    /// The fit's partner of zeros.
    pub zeros: HeapSlab<f64>,
    /// The fit's weight, unread.
    pub omega: HeapSlab<f64>,
}

/// The DF-MP2 Hessian's response part (`docs/mp2_hessian.md`, "The
/// Hessian"), the `mp2_hessian_response` step's body: on gpu0 `L⁻ᵀ Γ`,
/// M¹, `R = ½ C P` and D̄, W, P and G(P) in the MO basis; Zns^x, the
/// store of Γ against the derivative integrals; `G^[x](P)`, one
/// derivative J/K at P; each perturbation's U^x and its four products;
/// then the eight terms of every pair into `out.terms` and the field's
/// into `out.field_terms`. `held` holds every GPU's lock and the
/// manager's, `scratch` is the lease [`response_tenants`] laid out at
/// runs of `s` atoms, `(nf, a, v)` the frozen, active and virtual
/// orbitals, `pool` runs the M¹ gather.
///
/// # Errors
/// The manager's, a gemm's, a trsm's or a copy's failure; `Unsupported`
/// past a gemm's 32-bit dimension.
///
/// # Panics
/// If a pinned host end is held by a copy, which the sequence never
/// leaves.
#[allow(
    clippy::too_many_arguments,
    reason = "the part's manager, guards, lease and arrays"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the calls and products, in their order"
)]
pub fn response_part(
    manager: &EriManager,
    (eri, basis, aux): (&EriDims, &BasisSet, &BasisSet),
    pool: &HostPool,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
    ((nf, a, v), s): ((usize, usize, usize), usize),
    inp: &ResponseInputs<'_>,
    out: &mut ResponseBuffers,
) -> Status {
    let n_atom = aux.natoms() as usize;
    let x_all = 3 * n_atom;
    let (n, q) = (eri.n_ao, eri.n_aux);
    let o = nf + a;
    let n2 = n * n;
    let dn = dim(n)?;
    let (eps, c_device) = (inp.eps, inp.c_device);
    let c = part(c_device, 0, n2);
    let c_act = part(c_device, n * nf, n * a);
    let c_vir = part(c_device, n * o, n * v);
    let [s_stack, f_stack, g_stack] = inp.stacks;
    let t = response_tenants((eri, n_atom), s);
    let mut m1 = scratch.device(GPU0, t.m1);
    let mut r = scratch.device(GPU0, t.r);
    let mut sc = scratch.device(GPU0, t.sc);
    let mut mats = scratch.device(GPU0, t.mats);
    let mut u = scratch.device(GPU0, t.u);
    let mut work = scratch.device(GPU0, t.work);
    let mut products = scratch.device(GPU0, t.products);
    let mut slab = scratch.device(GPU0, t.slab);
    let mut mo = scratch.device(GPU0, t.mo);
    let mut h_u = Some(scratch.pinned(GPU0, t.h_u));
    let mut h_products = Some(scratch.pinned(GPU0, t.h_products));
    let mut h_mo = Some(scratch.pinned(GPU0, t.h_mo));
    let [
        u_stack,
        ud_stack,
        uw_stack,
        up_stack,
        gu_stack,
        zns_stack,
        gp_stack,
    ] = &mut out.stacks;

    // The constants on gpu0: L⁻ᵀ Γ, M¹, R = ½ C P, and D̄, W, P and
    // G(P) in the MO basis.
    let stage = scope!("constants");
    let p_mo = inp.p_mo;
    let mut h_m1 = scratch.pinned(GPU0, t.h_m1);
    pool.install(|| metric_first_gather(aux, inp.metric_first, &mut h_m1));
    // D̄, P, W_AO and G(P_AO), then W and G(P) carried to the MO basis
    // in their slots.
    let mut h_mats = scratch.pinned(GPU0, t.h_mats);
    {
        let (d_bar, rest) = h_mats.split_at_mut(n2);
        d_bar.copy_from_slice(p_mo);
        for i in 0..o {
            d_bar[i + n * i] += 2.0;
        }
        rest[..n2].copy_from_slice(inp.w_ao);
        rest[n2..2 * n2].copy_from_slice(p_mo);
        rest[2 * n2..].copy_from_slice(inp.g_ao);
    }
    {
        let gpu = held.gpu(GPU0);
        drop(gpu.stream().upload(&mut m1, h_m1)?);
        let up_mats = gpu.stream().upload(&mut products, h_mats)?;
        // D̄ and P as they are; S C, then W_MO = (S C)ᵀ W (S C) and
        // G(P)_MO = Cᵀ G(P_AO) C.
        gpu.stream()
            .copy_device(&mut part_mut(&mut mats, 0, n2), &part(&products, 0, n2))?;
        gpu.stream().copy_device(
            &mut part_mut(&mut mats, 2 * n2, n2),
            &part(&products, 2 * n2, n2),
        )?;
        gpu.gemm(
            OP_N, OP_N, dn, dn, dn, 1.0, inp.s, dn, &c, dn, 0.0, &mut sc, dn,
        )?;
        gpu.stream().zero(&mut mo)?;
        to_mo(
            gpu,
            n,
            (&sc, &sc),
            (part(&products, n2, n2), 1),
            &mut work,
            &mut mo,
            1.0,
        )?;
        gpu.stream()
            .copy_device(&mut part_mut(&mut mats, n2, n2), &part(&mo, 0, n2))?;
        gpu.stream().zero(&mut mo)?;
        to_mo(
            gpu,
            n,
            (&c, &c),
            (part(&products, 3 * n2, n2), 1),
            &mut work,
            &mut mo,
            1.0,
        )?;
        gpu.stream()
            .copy_device(&mut part_mut(&mut mats, 3 * n2, n2), &part(&mo, 0, n2))?;
        // R = ½ C P.
        gpu.gemm(
            OP_N,
            OP_N,
            dn,
            dn,
            dn,
            0.5,
            &c,
            dn,
            &part(&products, 2 * n2, n2),
            dn,
            0.0,
            &mut r,
            dn,
        )?;
        let _: PinnedScratch<'_, f64> = turn_read!(up_mats)?;
    }
    drop(stage);

    // 1. Zns: the store of Γ alone against the derivative integrals.
    let stage = scope!(info, "store of Γ against the derivative integrals");
    // L⁻ᵀ Γ by the fit, against a partner of zeros.
    let gamma = inp.gamma;
    for i in 0..a {
        for b in 0..v {
            out.c_gamma[q * (i + a * b)..][..q].copy_from_slice(&gamma[q * (b + v * i)..][..q]);
        }
    }
    out.zeros.fill(0.0);
    manager.fit(
        eri,
        held,
        &mut ResidentScratch::new(scratch, t.records),
        usize::MAX,
        &mut out.c_gamma[..],
        &out.zeros[..],
        &mut out.omega[..],
    )?;
    manager.lambda_derivative(
        eri,
        (basis, aux),
        held,
        scratch,
        &[(&out.zeros[..q], part(inp.d_device, 0, n2))],
        fb_integrals::df_eri::Store::new(&out.c_gamma[..], c_act, c_vir, 1.0),
        (&mut slab, s),
        |gpu, run, z| {
            let len = 3 * run.len();
            gpu.stream().zero(&mut mo)?;
            // The store's index is a density's: `S C` carries it.
            to_mo(gpu, n, (&c, &sc), (z, len), &mut work, &mut mo, 1.0)?;
            let h = h_mo.take().expect("the MO stack's host end is home");
            let h = turn_read!(gpu.stream().download(h, &mo)?)?;
            zns_stack[3 * run.start * n2..][..len * n2].copy_from_slice(&h[..len * n2]);
            h_mo = Some(h);
            Ok(())
        },
    )?;
    drop(stage);

    // 2. G^[x](P): one derivative J/K at P_AO = 2 C (½ C P)ᵀ.
    let stage = scope!(info, "derivative J/K at P");
    manager.jk_derivative(
        eri,
        (basis, aux),
        held,
        &mut ResidentScratch::new(scratch, t.fit),
        0..n_atom,
        (c, Some(part(&r, 0, n2)), n),
        part(&m1, 0, 3 * q * q),
        s,
        |gpu, run, j_x, k_x| {
            let len = 3 * run.len();
            gpu.stream().zero(&mut mo)?;
            to_mo(gpu, n, (&c, &c), (j_x, len), &mut work, &mut mo, 1.0)?;
            to_mo(gpu, n, (&c, &c), (k_x, len), &mut work, &mut mo, -0.5)?;
            let h = h_mo.take().expect("the MO stack's host end is home");
            let h = turn_read!(gpu.stream().download(h, &mo)?)?;
            gp_stack[3 * run.start * n2..][..len * n2].copy_from_slice(&h[..len * n2]);
            h_mo = Some(h);
            Ok(())
        },
    )?;
    drop(stage);

    // 3. Each coordinate's U^x and its four products on gpu0; F̃^x's
    // blocks on the host.
    let stage = scope!("products");
    let [u_field, mu_field, g_field] = inp.field;
    for x in 0..x_all + DIPOLE {
        let mut staged = h_u.take().expect("U's host end is home");
        let (f_x, g_x) = if x < x_all {
            orbital_response(
                (n, o, nf),
                x,
                inp.u,
                s_stack,
                inp.frozen_active,
                &mut staged,
            );
            (&f_stack[n2 * x..][..n2], &g_stack[n2 * x..][..n2])
        } else {
            // A field component: `hessian_response`'s U^F, μ and G(D^F).
            let at = n2 * (x - x_all);
            staged.copy_from_slice(&u_field[at..][..n2]);
            (&mu_field[at..][..n2], &g_field[at..][..n2])
        };
        u_stack[n2 * x..][..n2].copy_from_slice(&staged);
        let (oo, vv) = out.fock.split_at_mut((x_all + DIPOLE) * a * a);
        fock_block(
            n,
            (f_x, g_x, &staged),
            eps,
            nf..o,
            &mut oo[a * a * x..][..a * a],
        );
        fock_block(
            n,
            (f_x, g_x, &staged),
            eps,
            o..n,
            &mut vv[v * v * x..][..v * v],
        );
        let gpu = held.gpu(GPU0);
        let up = gpu.stream().upload(&mut u, staged)?;
        // U D̄, U W, U P, then G(P) U.
        for k in 0..3 {
            gpu.gemm(
                OP_N,
                OP_N,
                dn,
                dn,
                dn,
                1.0,
                &u,
                dn,
                &part(&mats, k * n2, n2),
                dn,
                0.0,
                &mut part_mut(&mut products, k * n2, n2),
                dn,
            )?;
        }
        gpu.gemm(
            OP_N,
            OP_N,
            dn,
            dn,
            dn,
            1.0,
            &part(&mats, 3 * n2, n2),
            dn,
            &u,
            dn,
            0.0,
            &mut part_mut(&mut products, 3 * n2, n2),
            dn,
        )?;
        h_u = Some(turn_read!(up)?);
        let h = h_products.take().expect("the products' host end is home");
        let h = turn_read!(gpu.stream().download(h, &products)?)?;
        for (k, stack) in [
            &mut *ud_stack,
            &mut *uw_stack,
            &mut *up_stack,
            &mut *gu_stack,
        ]
        .into_iter()
        .enumerate()
        {
            stack[n2 * x..][..n2].copy_from_slice(&h[k * n2..][..n2]);
        }
        h_products = Some(h);
    }
    drop(stage);

    // 4. The terms, each element the traces of the stacks' matrices.
    let stage = scope!("terms");
    let (p_ij, p_ab) = (inp.p_ij, inp.p_ab);
    let (y_stack, k_stack) = (inp.y, inp.rotated);
    let (ft_oo, ft_vv) = out.fock.split_at((x_all + DIPOLE) * a * a);
    // Perturbation x's matrices, a nuclear coordinate's below `x_all`,
    // then a field component's, whose S, Zns and G^[F](P) are zero.
    let column = |x: usize| {
        let m = n2 * x..n2 * (x + 1);
        let nuclear = (x < x_all).then(|| m.clone());
        let (f, gd) = match &nuclear {
            Some(m) => (&f_stack[m.clone()], &g_stack[m.clone()]),
            None => {
                let at = n2 * (x - x_all)..n2 * (x - x_all + 1);
                (&mu_field[at.clone()], &g_field[at])
            }
        };
        Column {
            u: &u_stack[m.clone()],
            ud: &ud_stack[m.clone()],
            uw: &uw_stack[m.clone()],
            up: &up_stack[m.clone()],
            gu: &gu_stack[m],
            f,
            gd,
            s: nuclear.clone().map(|m| &s_stack[m]),
            zns: nuclear.clone().map(|m| &zns_stack[m]),
            gp: nuclear.map(|m| &gp_stack[m]),
            k: &k_stack[n * v * x..][..n * v],
            ft: (&ft_oo[a * a * x..][..a * a], &ft_vv[v * v * x..][..v * v]),
        }
    };
    // Rows x of every perturbation; a field component's against the
    // field's columns alone, the polarizability's block.
    let (xx, xf) = (x_all * x_all, (x_all + DIPOLE) * DIPOLE);
    for x in 0..x_all + DIPOLE {
        let own = (
            &y_stack[n * (a + v) * x..][..n * (a + v)],
            &p_ij[a * a * x..][..a * a],
            &p_ab[v * v * x..][..v * v],
        );
        let cx = column(x);
        let first = if x < x_all { 0 } else { x_all };
        for y in first..x_all + DIPOLE {
            let values = element((n, o, nf), eps, (&cx, own), &column(y));
            for (term, value) in values.into_iter().enumerate() {
                if y < x_all {
                    out.terms[term * xx + x * x_all + y] = value;
                } else {
                    out.field_terms[term * xf + DIPOLE * x + y - x_all] = value;
                }
            }
        }
    }
    drop(stage);
    Ok(())
}

/// One perturbation's matrices the terms read, `n_mo²` each but the
/// noted: a nuclear coordinate's, or a field component's, whose S^[F],
/// Zns^F and `G^[F](P)` are zero (`None`).
struct Column<'a> {
    u: &'a [f64],
    ud: &'a [f64],
    uw: &'a [f64],
    up: &'a [f64],
    gu: &'a [f64],
    f: &'a [f64],
    gd: &'a [f64],
    s: Option<&'a [f64]>,
    zns: Option<&'a [f64]>,
    gp: Option<&'a [f64]>,
    /// K, `n_mo n_vir`.
    k: &'a [f64],
    /// F̃'s active and virtual blocks, `n_act²` and `n_vir²`.
    ft: (&'a [f64], &'a [f64]),
}

/// The first perturbation's own first-order quantities, a nuclear
/// coordinate's or a field component's: Y^(x), P^(x)_ij and P^(x)_ab.
type Own<'a> = (&'a [f64], &'a [f64], &'a [f64]);

/// The eight terms of the response part at `(x, y)` (the step's doc), at
/// `(n_mo, n_occ, n_frozen)` and the orbital energies: x's matrices and
/// its own first-order Y, P^(x)_ij and P^(x)_ab, and y's. A `None` of
/// either is a zero matrix's trace.
fn element(
    (n, o, nf): (usize, usize, usize),
    eps: &[f64],
    (x, (y_x, pij_x, pab_x)): (&Column<'_>, Own<'_>),
    y: &Column<'_>,
) -> [f64; 8] {
    let opt = |a: &[f64], b: Option<&[f64]>| b.map_or(0.0, |b| dot(a, b));
    let no = n * o;
    [
        4.0 * dot(y_x, &y.u[n * nf..]),
        dot(pij_x, y.ft.0) + dot(pab_x, y.ft.1),
        2.0 * dot_rows(n, eps, x.ud, y.u)
            - 2.0 * opt(x.uw, y.s)
            - 2.0 * opt(y.uw, x.s)
            - 2.0 * dot(x.uw, y.u),
        2.0 * dot(y.ud, x.f) + 2.0 * dot(x.ud, y.f),
        4.0 * opt(&y.u[..no], x.gp.map(|g| &g[..no]))
            + 4.0 * opt(&x.u[..no], y.gp.map(|g| &g[..no])),
        4.0 * opt(x.u, y.zns) + 4.0 * opt(y.u, x.zns),
        4.0 * dot(x.k, &y.u[no..]) + 4.0 * dot(y.k, &x.u[no..]),
        2.0 * dot(x.ud, y.gd) + 2.0 * dot(y.up, x.gd) + 4.0 * dot(&x.u[..no], &y.gu[..no]),
    ]
}

/// The response part's scratch on gpu0, one layout for a caller's
/// `mem_budget` declaration and [`response_part`]'s carving: `lambda_derivative`'s records at the start of
/// each kind ([`EriManager::gradient_scratch`]), then the fit's
/// ([`EriManager::fit_scratch`]) and the derivative J/K's
/// ([`EriManager::transform_derivative_scratch`]); then M¹, `R = ½ C P`, `S C`, four
/// MO-basis matrices (D̄, W, P, `G(P)`), U^x, a matrix of work and the
/// four products, a run's `3 s` slabs and their MO images; pinned, the
/// host ends of what goes up and comes down. On every other GPU the fit's
/// alone, at the same place.
pub struct ResponseTenants {
    /// Every device span.
    pub device: Layout,
    /// Every pinned span.
    pub pinned: Layout,
    /// The `past` of `lambda_derivative`'s records and of the fit's.
    records: (usize, usize),
    /// The `past` of the fit's records, which every other GPU declares.
    pub fit: (usize, usize),
    m1: Span<f64>,
    r: Span<f64>,
    sc: Span<f64>,
    mats: Span<f64>,
    u: Span<f64>,
    work: Span<f64>,
    products: Span<f64>,
    slab: Span<f64>,
    mo: Span<f64>,
    h_m1: Span<f64>,
    h_mats: Span<f64>,
    h_u: Span<f64>,
    h_products: Span<f64>,
    h_mo: Span<f64>,
}

/// The layout at `eri` over `n_atom` atoms and runs of `s` atoms.
#[must_use]
pub fn response_tenants((eri, n_atom): (&EriDims, usize), s: usize) -> ResponseTenants {
    let (n, q) = (eri.n_ao, eri.n_aux);
    let n2 = n * n;
    let records = EriManager::gradient_scratch(eri, n_atom);
    let fit = EriManager::fit_scratch(eri, records);
    let jk = EriManager::transform_derivative_scratch(eri, fit);
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _: Span<u8> = device.span(jk.0);
    let _: Span<u8> = pinned.span(jk.1);
    ResponseTenants {
        records,
        fit,
        m1: device.span(3 * q * q),
        r: device.span(n2),
        sc: device.span(n2),
        mats: device.span(4 * n2),
        u: device.span(n2),
        work: device.span(n2),
        products: device.span(4 * n2),
        slab: device.span(3 * s * n2),
        mo: device.span(3 * s * n2),
        h_m1: pinned.span(3 * q * q),
        h_mats: pinned.span(4 * n2),
        h_u: pinned.span(n2),
        h_products: pinned.span(4 * n2),
        h_mo: pinned.span(3 * s * n2),
        device,
        pinned,
    }
}

/// `out += scale Aᵀ X B` on gpu0 for each of `count` `n × n` matrices of
/// `x`, `(A, B)` the factors `(c, right)`, through `work`: two gemms a
/// matrix.
fn to_mo(
    gpu: &GpuResources,
    n: usize,
    (c, right): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    (x, count): (Part<'_, f64>, usize),
    work: &mut DeviceScratch<'_, f64>,
    out: &mut DeviceScratch<'_, f64>,
    scale: f64,
) -> Status {
    let dn = dim(n)?;
    let n2 = n * n;
    for k in 0..count {
        gpu.gemm(
            OP_N,
            OP_N,
            dn,
            dn,
            dn,
            1.0,
            &part(&x, k * n2, n2),
            dn,
            right,
            dn,
            0.0,
            work,
            dn,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            dn,
            dn,
            dn,
            scale,
            c,
            dn,
            &*work,
            dn,
            1.0,
            &mut part_mut(out, k * n2, n2),
            dn,
        )?;
    }
    Ok(())
}
