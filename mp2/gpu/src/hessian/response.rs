//! The DF-MP2 Hessian's response part (`docs/mp2_hessian.md`, "The
//! Hessian"): the eight terms the orbitals' first-order response gives,
//! over every pair of nuclear coordinates and against the field
//! ([`response_part`]), its layout ([`response_tenants`],
//! [`ResponseTenants`]), its inputs ([`ResponseInputs`]) and host buffers
//! ([`ResponseBuffers`]). The `fb-steps` step `mp2_hessian_response`
//! calls it.

use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::{DeviceBuf, DeviceScratch, HeapBuf, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, OP_N, OP_T, Part, blas_extent, part, part_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{Bases, EriDims, EriManager, FitOf, ResidentScratch};
use fb_integrals_host::df_metric_hessian::metric_first_gather;
use fb_integrals_host::pool::HostPool;
use fb_recipes::congruence;

use super::{Engine, FirstOrder, GEMM, Spaces, dot, dot_rows, fock_block, orbital_response};
use crate::lagrangian::Integrals;
use crate::relaxation::Counts;

/// gpu0, where the products run.
const GPU0: usize = 0;
/// The field's components.
const DIPOLE: usize = 3;

/// What the response part reads.
///
/// The orbital energies, C, D and S on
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
    pub terms: HeapBuf<f64>,
    /// The field's terms, `8 × (3 n_atom + 3) × 3`.
    pub field_terms: HeapBuf<f64>,
    /// U^x, `U^x D̄`, `U^x W`, `U^x P` and `G(P) U^x`, `n_mo² × (3 n_atom +
    /// 3)` each, the field's three columns last; Zns^x and `G^[x](P)`,
    /// `n_mo² × 3 n_atom` each.
    pub stacks: [HeapBuf<f64>; 7],
    /// F̃^x's active and virtual blocks, `(n_act² + n_vir²) × (3 n_atom +
    /// 3)`.
    pub fock: HeapBuf<f64>,
    /// `L⁻ᵀ Γ`, `n_aux n_act n_vir`.
    pub c_gamma: HeapBuf<f64>,
    /// The fit's partner of zeros.
    pub zeros: HeapBuf<f64>,
    /// The fit's weight, unread.
    pub omega: HeapBuf<f64>,
}

/// The DF-MP2 Hessian's response part (`docs/mp2_hessian.md`, "The
/// Hessian"), the `mp2_hessian_response` step's body.
///
/// On gpu0 `L⁻ᵀ Γ`,
/// M¹, `R = ½ C P` and D̄, W, P and G(P) in the MO basis; Zns^x, the
/// store of Γ against the derivative integrals; `G^[x](P)`, one
/// derivative J/K at P; each perturbation's U^x and its four products;
/// then the eight terms of every pair into `out.terms` and the field's
/// into `out.field_terms`. `held` holds every GPU's lock and the
/// manager's, `scratch` is the lease [`response_tenants`] laid out at
/// runs of `s` atoms; `with.pool` runs the M¹ gather.
///
/// # Errors
/// The manager's, a gemm's, a trsm's or a copy's failure; `Unsupported`
/// past a gemm's 32-bit dimension.
///
/// # Panics
/// If a pinned host end is held by a copy, which the sequence never
/// leaves.
pub fn response_part(
    with: &Engine<'_>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
    spaces: Spaces,
    s: usize,
    inp: &ResponseInputs<'_>,
    out: &mut ResponseBuffers,
) -> Status {
    let Engine {
        eri: Integrals {
            manager,
            dims: eri,
            basis,
        },
        aux,
        pool,
    } = *with;
    let Spaces { nf, a, v } = spaces;
    let n_atom = aux.natoms() as usize;
    let (n, q) = (eri.n_ao, eri.n_aux);
    let o = nf + a;
    let dn = blas_extent(GEMM, n)?;
    let t = response_tenants(eri, n_atom, s);
    let cx = Context {
        eri: Integrals {
            manager,
            dims: eri,
            basis,
        },
        aux,
        pool,
        inp,
        nf,
        o,
        a,
        v,
        n,
        q,
        x_all: 3 * n_atom,
        s,
        dn,
        c: part(inp.c_device, 0, n * n),
        c_act: part(inp.c_device, n * nf, n * a),
        c_vir: part(inp.c_device, n * o, n * v),
        records: t.records,
        fit: t.fit,
    };
    let (mut dev, staged) = carve(scratch, t);
    constants(&cx, held, staged, &mut dev)?;
    gamma_store(&cx, held, scratch, &mut dev, out)?;
    jk_at_p(&cx, held, scratch, &mut dev, out)?;
    // 3. Each coordinate's U^x and its four products on gpu0; F̃^x's
    // blocks on the host.
    let stage = scope!("products");
    for x in 0..cx.x_all + DIPOLE {
        product(&cx, held, x, &mut dev, out)?;
    }
    drop(stage);
    terms(&cx, out);
    Ok(())
}

/// What every stage of the part reads: the manager, the aux basis, the host pool, the inputs, the
/// dimensions and C's parts on gpu0.
struct Context<'a> {
    /// The manager at the ERI's dimensions and the orbital basis.
    eri: Integrals<'a>,
    /// The aux basis.
    aux: &'a BasisSet,
    /// The host pool of the M¹ gather.
    pool: &'a HostPool,
    /// The part's inputs.
    inp: &'a ResponseInputs<'a>,
    /// The frozen orbitals.
    nf: usize,
    /// The occupied orbitals, frozen and active.
    o: usize,
    /// The active occupied orbitals.
    a: usize,
    /// The virtual orbitals.
    v: usize,
    /// The AOs.
    n: usize,
    /// The aux functions.
    q: usize,
    /// The nuclear coordinates, `3 n_atom`.
    x_all: usize,
    /// The atoms a run.
    s: usize,
    /// `n_ao` as a gemm takes it.
    dn: i32,
    /// C on gpu0.
    c: Part<'a, f64>,
    /// C's active columns on gpu0.
    c_act: Part<'a, f64>,
    /// C's virtual columns on gpu0.
    c_vir: Part<'a, f64>,
    /// The `past` of `lambda_derivative`'s records and of the fit's.
    records: (usize, usize),
    /// The `past` of the fit's records.
    fit: (usize, usize),
}

/// The part's tenants on gpu0, carved once, each host end home between the calls that take it.
struct Carved<'l> {
    /// M¹'s three components.
    m1: DeviceScratch<'l, f64>,
    /// `R = ½ C P`.
    r: DeviceScratch<'l, f64>,
    /// `S C`.
    sc: DeviceScratch<'l, f64>,
    /// D̄, W, P and `G(P)` in the MO basis.
    mats: DeviceScratch<'l, f64>,
    /// U^x.
    u: DeviceScratch<'l, f64>,
    /// A matrix of work.
    work: DeviceScratch<'l, f64>,
    /// The four products.
    products: DeviceScratch<'l, f64>,
    /// A run's slabs.
    slab: DeviceScratch<'l, f64>,
    /// A run's MO images.
    mo: DeviceScratch<'l, f64>,
    /// U^x's host end.
    h_u: Option<PinnedScratch<'l, f64>>,
    /// The products' host end.
    h_products: Option<PinnedScratch<'l, f64>>,
    /// The MO stack's host end.
    h_mo: Option<PinnedScratch<'l, f64>>,
}

/// The host ends the constants go up from, each written once.
struct Staged<'l> {
    /// M¹'s host end.
    h_m1: PinnedScratch<'l, f64>,
    /// The four matrices' host end.
    h_mats: PinnedScratch<'l, f64>,
}

/// The layout `t`'s tenants carved from `scratch` on gpu0.
fn carve<'l>(scratch: &'l Lease<'_>, t: ResponseTenants) -> (Carved<'l>, Staged<'l>) {
    let dev = Carved {
        m1: scratch.device(GPU0, t.m1),
        r: scratch.device(GPU0, t.r),
        sc: scratch.device(GPU0, t.sc),
        mats: scratch.device(GPU0, t.mats),
        u: scratch.device(GPU0, t.u),
        work: scratch.device(GPU0, t.work),
        products: scratch.device(GPU0, t.products),
        slab: scratch.device(GPU0, t.slab),
        mo: scratch.device(GPU0, t.mo),
        h_u: Some(scratch.pinned(GPU0, t.h_u)),
        h_products: Some(scratch.pinned(GPU0, t.h_products)),
        h_mo: Some(scratch.pinned(GPU0, t.h_mo)),
    };
    let staged = Staged {
        h_m1: scratch.pinned(GPU0, t.h_m1),
        h_mats: scratch.pinned(GPU0, t.h_mats),
    };
    (dev, staged)
}

/// The constants on gpu0: M¹, `S C`, `R = ½ C P`, and D̄, W, P and G(P) in the MO basis.
fn constants(
    cx: &Context<'_>,
    held: &mut Held<'_>,
    staged: Staged<'_>,
    dev: &mut Carved<'_>,
) -> Status {
    let stage = scope!("constants");
    let (n, o, dn, inp) = (cx.n, cx.o, cx.dn, cx.inp);
    let n2 = n * n;
    let p_mo = inp.p_mo;
    let Staged {
        mut h_m1,
        mut h_mats,
    } = staged;
    cx.pool
        .install(|| metric_first_gather(cx.aux, inp.metric_first, &mut h_m1));
    // D̄, P, W_AO and G(P_AO), then W and G(P) carried to the MO basis
    // in their slots.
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
    let Carved {
        m1,
        r,
        sc,
        mats,
        work,
        products,
        mo,
        ..
    } = dev;
    let c = &cx.c;
    let gpu = held.gpu(GPU0);
    drop(gpu.stream().upload(m1, h_m1)?);
    let up_mats = gpu.stream().upload(products, h_mats)?;
    // D̄ and P as they are; S C, then W_MO = (S C)ᵀ W (S C) and
    // G(P)_MO = Cᵀ G(P_AO) C.
    gpu.stream()
        .copy_device(&mut part_mut(mats, 0, n2), &part(&*products, 0, n2))?;
    gpu.stream().copy_device(
        &mut part_mut(mats, 2 * n2, n2),
        &part(&*products, 2 * n2, n2),
    )?;
    gpu.gemm(OP_N, OP_N, dn, dn, dn, 1.0, inp.s, dn, c, dn, 0.0, sc, dn)?;
    gpu.stream().zero(mo)?;
    let by_sc = Factors {
        left: &*sc,
        right: &*sc,
        scale: 1.0,
    };
    to_mo(gpu, n, &by_sc, part(&*products, n2, n2), 1, work, mo)?;
    gpu.stream()
        .copy_device(&mut part_mut(mats, n2, n2), &part(&*mo, 0, n2))?;
    gpu.stream().zero(mo)?;
    let by_c = Factors {
        left: c,
        right: c,
        scale: 1.0,
    };
    to_mo(gpu, n, &by_c, part(&*products, 3 * n2, n2), 1, work, mo)?;
    gpu.stream()
        .copy_device(&mut part_mut(mats, 3 * n2, n2), &part(&*mo, 0, n2))?;
    // R = ½ C P.
    gpu.gemm(
        OP_N,
        OP_N,
        dn,
        dn,
        dn,
        0.5,
        c,
        dn,
        &part(&*products, 2 * n2, n2),
        dn,
        0.0,
        r,
        dn,
    )?;
    let _: PinnedScratch<'_, f64> = turn_read!(up_mats)?;
    drop(stage);
    Ok(())
}

/// Zns: the store of Γ alone against the derivative integrals, each run carried to the MO basis
/// into its stack.
fn gamma_store(
    cx: &Context<'_>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
    dev: &mut Carved<'_>,
    out: &mut ResponseBuffers,
) -> Status {
    // 1. Zns: the store of Γ alone against the derivative integrals.
    let stage = scope!(info, "store of Γ against the derivative integrals");
    let (manager, eri, basis) = (cx.eri.manager, cx.eri.dims, cx.eri.basis);
    let (n, q, a, v) = (cx.n, cx.q, cx.a, cx.v);
    let n2 = n * n;
    // L⁻ᵀ Γ by the fit, against a partner of zeros.
    let gamma = cx.inp.gamma;
    for i in 0..a {
        for b in 0..v {
            out.c_gamma[q * (i + a * b)..][..q].copy_from_slice(&gamma[q * (b + v * i)..][..q]);
        }
    }
    out.zeros.fill(0.0);
    manager.fit(
        eri,
        held,
        &mut ResidentScratch::new(scratch, cx.records.into()),
        usize::MAX,
        FitOf::host(&mut out.c_gamma[..], &out.zeros[..]),
        &mut out.omega[..],
    )?;
    let [_, _, _, _, _, zns_stack, _] = &mut out.stacks;
    let Carved {
        sc,
        work,
        slab,
        mo,
        h_mo,
        ..
    } = dev;
    // The store's index is a density's: `S C` carries it.
    let by = Factors {
        left: &cx.c,
        right: &*sc,
        scale: 1.0,
    };
    manager.lambda_derivative(
        eri,
        Bases::new(basis, cx.aux),
        held,
        scratch,
        &[(&out.zeros[..q], part(cx.inp.d_device, 0, n2))],
        fb_integrals::df_eri::Store::new(&out.c_gamma[..], cx.c_act, cx.c_vir, 1.0),
        (slab, cx.s),
        |gpu, run, z| {
            let len = 3 * run.len();
            gpu.stream().zero(mo)?;
            to_mo(gpu, n, &by, z, len, work, mo)?;
            let h = h_mo.take().expect("the MO stack's host end is home");
            let h = turn_read!(gpu.stream().download(h, &*mo)?)?;
            zns_stack[3 * run.start * n2..][..len * n2].copy_from_slice(&h[..len * n2]);
            *h_mo = Some(h);
            Ok(())
        },
    )?;
    drop(stage);
    Ok(())
}

/// `G^[x](P)`: one derivative J/K at `P_AO = 2 C (½ C P)ᵀ`, each run carried to the MO basis into
/// its stack.
fn jk_at_p(
    cx: &Context<'_>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
    dev: &mut Carved<'_>,
    out: &mut ResponseBuffers,
) -> Status {
    // 2. G^[x](P): one derivative J/K at P_AO = 2 C (½ C P)ᵀ.
    let stage = scope!(info, "derivative J/K at P");
    let (n, q, c) = (cx.n, cx.q, cx.c);
    let n2 = n * n;
    let [_, _, _, _, _, _, gp_stack] = &mut out.stacks;
    let Carved {
        m1,
        r,
        work,
        mo,
        h_mo,
        ..
    } = dev;
    let by = |scale: f64| Factors {
        left: &cx.c,
        right: &cx.c,
        scale,
    };
    cx.eri.manager.jk_derivative(
        cx.eri.dims,
        Bases::new(cx.eri.basis, cx.aux),
        held,
        &mut ResidentScratch::new(scratch, cx.fit.into()),
        0..cx.x_all / 3,
        (c, Some(part(&*r, 0, n2)), n),
        part(&*m1, 0, 3 * q * q),
        cx.s,
        |gpu, run, j_x, k_x| {
            let len = 3 * run.len();
            gpu.stream().zero(mo)?;
            to_mo(gpu, n, &by(1.0), j_x, len, work, mo)?;
            to_mo(gpu, n, &by(-0.5), k_x, len, work, mo)?;
            let h = h_mo.take().expect("the MO stack's host end is home");
            let h = turn_read!(gpu.stream().download(h, &*mo)?)?;
            gp_stack[3 * run.start * n2..][..len * n2].copy_from_slice(&h[..len * n2]);
            *h_mo = Some(h);
            Ok(())
        },
    )?;
    drop(stage);
    Ok(())
}

/// Perturbation `x`'s U^x and its four products on gpu0, `U D̄`, `U W`, `U P` and `G(P) U`, into
/// their stacks, and F̃^x's blocks on the host.
fn product(
    cx: &Context<'_>,
    held: &mut Held<'_>,
    x: usize,
    dev: &mut Carved<'_>,
    out: &mut ResponseBuffers,
) -> Status {
    let (n, o, nf, a, v) = (cx.n, cx.o, cx.nf, cx.a, cx.v);
    let (x_all, dn, inp) = (cx.x_all, cx.dn, cx.inp);
    let n2 = n * n;
    let [s_stack, f_stack, g_stack] = inp.stacks;
    let [u_field, mu_field, g_field] = inp.field;
    let [u_stack, ud_stack, uw_stack, up_stack, gu_stack, _, _] = &mut out.stacks;
    let Carved {
        mats,
        u,
        products,
        h_u,
        h_products,
        ..
    } = dev;
    let mut staged = h_u.take().expect("U's host end is home");
    let (f_x, g_x) = if x < x_all {
        orbital_response(
            Counts { n, o, frozen: nf },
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
    let of = FirstOrder {
        f: f_x,
        g: g_x,
        u: &staged,
    };
    fock_block(n, &of, inp.eps, nf..o, &mut oo[a * a * x..][..a * a]);
    fock_block(n, &of, inp.eps, o..n, &mut vv[v * v * x..][..v * v]);
    let gpu = held.gpu(GPU0);
    let up = gpu.stream().upload(u, staged)?;
    // U D̄, U W, U P, then G(P) U.
    for k in 0..3 {
        gpu.gemm(
            OP_N,
            OP_N,
            dn,
            dn,
            dn,
            1.0,
            &*u,
            dn,
            &part(&*mats, k * n2, n2),
            dn,
            0.0,
            &mut part_mut(products, k * n2, n2),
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
        &part(&*mats, 3 * n2, n2),
        dn,
        &*u,
        dn,
        0.0,
        &mut part_mut(products, 3 * n2, n2),
        dn,
    )?;
    *h_u = Some(turn_read!(up)?);
    let h = h_products.take().expect("the products' host end is home");
    let h = turn_read!(gpu.stream().download(h, &*products)?)?;
    for (k, stack) in [ud_stack, uw_stack, up_stack, gu_stack]
        .into_iter()
        .enumerate()
    {
        stack[n2 * x..][..n2].copy_from_slice(&h[k * n2..][..n2]);
    }
    *h_products = Some(h);
    Ok(())
}

/// The terms of every pair into `out.terms` and the field's into `out.field_terms`, each element
/// the traces of the stacks' matrices.
fn terms(cx: &Context<'_>, out: &mut ResponseBuffers) {
    // 4. The terms, each element the traces of the stacks' matrices.
    let stage = scope!("terms");
    let (n, o, nf, a, v) = (cx.n, cx.o, cx.nf, cx.a, cx.v);
    let (x_all, inp) = (cx.x_all, cx.inp);
    let n2 = n * n;
    let [s_stack, f_stack, g_stack] = inp.stacks;
    let [_, mu_field, g_field] = inp.field;
    let (p_ij, p_ab) = (inp.p_ij, inp.p_ab);
    let (y_stack, k_stack) = (inp.y, inp.rotated);
    let [
        u_stack,
        ud_stack,
        uw_stack,
        up_stack,
        gu_stack,
        zns_stack,
        gp_stack,
    ] = &out.stacks;
    let (ft_oo, ft_vv) = out.fock.split_at((x_all + DIPOLE) * a * a);
    // Perturbation x's matrices, a nuclear coordinate's below `x_all`,
    // then a field component's, whose S, Zns and G^[F](P) are zero.
    let column = |x: usize| {
        let m = n2 * x..n2 * (x + 1);
        let nuclear = (x < x_all).then(|| m.clone());
        let (f, gd) = if let Some(m) = &nuclear {
            (&f_stack[m.clone()], &g_stack[m.clone()])
        } else {
            let at = n2 * (x - x_all)..n2 * (x - x_all + 1);
            (&mu_field[at.clone()], &g_field[at])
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
            ft_oo: &ft_oo[a * a * x..][..a * a],
            ft_vv: &ft_vv[v * v * x..][..v * v],
        }
    };
    // Rows x of every perturbation; a field component's against the
    // field's columns alone, the polarizability's block.
    let (xx, xf) = (x_all * x_all, (x_all + DIPOLE) * DIPOLE);
    for x in 0..x_all + DIPOLE {
        let own = Own {
            y: &y_stack[n * (a + v) * x..][..n * (a + v)],
            p_ij: &p_ij[a * a * x..][..a * a],
            p_ab: &p_ab[v * v * x..][..v * v],
        };
        let cx_x = column(x);
        let first = if x < x_all { 0 } else { x_all };
        for y in first..x_all + DIPOLE {
            let values = element(n, o, nf, inp.eps, &cx_x, &own, &column(y));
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
    /// F̃'s active block, `n_act²`.
    ft_oo: &'a [f64],
    /// F̃'s virtual block, `n_vir²`.
    ft_vv: &'a [f64],
}

/// The first perturbation's own first-order quantities, a nuclear
/// coordinate's or a field component's.
struct Own<'a> {
    /// Y^(x).
    y: &'a [f64],
    /// P^(x)_ij.
    p_ij: &'a [f64],
    /// P^(x)_ab.
    p_ab: &'a [f64],
}

/// The eight terms of the response part at `(x, y)` (the step's doc), at
/// `n` MOs, `o` occupied and `nf` frozen ones and the orbital energies: x's matrices and
/// its `own` first-order Y, P^(x)_ij and P^(x)_ab, and y's. A `None` of
/// either is a zero matrix's trace.
fn element(
    n: usize,
    o: usize,
    nf: usize,
    eps: &[f64],
    x: &Column<'_>,
    own: &Own<'_>,
    y: &Column<'_>,
) -> [f64; 8] {
    let opt = |a: &[f64], b: Option<&[f64]>| b.map_or(0.0, |b| dot(a, b));
    let no = n * o;
    [
        4.0 * dot(own.y, &y.u[n * nf..]),
        dot(own.p_ij, y.ft_oo) + dot(own.p_ab, y.ft_vv),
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
/// `mem_budget` declaration and [`response_part`]'s carving.
///
/// `lambda_derivative`'s records lie at the start of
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
pub fn response_tenants(eri: &EriDims, n_atom: usize, s: usize) -> ResponseTenants {
    let (n, q) = (eri.n_ao, eri.n_aux);
    let n2 = n * n;
    let records = EriManager::gradient_scratch(eri, n_atom);
    let fit = EriManager::fit_scratch(eri, records.into());
    let jk = EriManager::transform_derivative_scratch(eri, fit.into());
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

/// The two factors of a congruence and its scale: `scale leftᵀ X right`.
struct Factors<'f, A, B> {
    /// The left factor, transposed.
    left: &'f A,
    /// The right factor.
    right: &'f B,
    /// The scale.
    scale: f64,
}

/// `out += scale Aᵀ X B` on gpu0 for each of `count` `n × n` matrices of
/// `x`, `(A, B)` the factors of `by`, through `work`: two gemms a
/// matrix.
fn to_mo(
    gpu: &GpuResources,
    n: usize,
    by: &Factors<'_, impl DeviceSlice<f64>, impl DeviceSlice<f64>>,
    x: Part<'_, f64>,
    count: usize,
    work: &mut DeviceScratch<'_, f64>,
    out: &mut DeviceScratch<'_, f64>,
) -> Status {
    let n2 = n * n;
    for k in 0..count {
        let (x, out) = (&part(&x, k * n2, n2), &mut part_mut(out, k * n2, n2));
        congruence(
            gpu,
            (n, n, n, n),
            (OP_T, by.left),
            x,
            (OP_N, by.right),
            (by.scale, 1.0),
            work,
            out,
        )?;
    }
    Ok(())
}
