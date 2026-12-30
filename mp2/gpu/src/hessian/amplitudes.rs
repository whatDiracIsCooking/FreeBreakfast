//! The DF-MP2 Hessian's amplitudes' part (`docs/mp2_hessian.md`, "The Hessian").
//!
//! The part itself over the parent's pieces ([`amplitudes_part`]), its batch ([`Sizing`]), its
//! layout ([`tenants`], [`Tenants`]), its inputs ([`Inputs`]) and host buffers ([`Buffers`]). The
//! `fb-steps` step `mp2_hessian_amplitudes` calls it.

mod field;

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceBuf, HeapBuf, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{LEFT, LOWER, NON_UNIT, OP_N, OP_T, blas_extent, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{
    Bases, CoulombPair, EriDims, EriManager, Past, ResidentScratch, RunDensity, ThreeCenterInto,
};
use fb_integrals_host::df_metric_gradient::metric_gradient;
use fb_integrals_host::df_metric_hessian::metric_first_gather;
use fb_integrals_host::pool::HostPool;

use super::{
    Batch, Engine, Extents, FirstOrder, GEMM, Gpus, OnGpu, OnGpu0, Orbitals, Responses, Spaces,
    carry_back, first_order_y, fit_coordinate, fock_block, orbital_response, respond, shares_len,
};
use crate::ResponsePhase;
use crate::lagrangian::Integrals;
use crate::relaxation::Counts;

/// gpu0, where the fit runs.
const GPU0: usize = 0;
/// The field's components.
const DIPOLE: usize = 3;

/// The slices and device buffers the amplitudes' part reads.
///
/// The SCF's C (host, `n × n` column-major) and ε, its C and D on gpu0, the metric on gpu0,
/// `hessian_shell`'s M¹ store, `hessian_response`'s U, frozen-active block, whole stacks `[S, F,
/// G]` and field `[U^F, μ, G(D^F)]`, the MP2 `B_ia` and Γ.
pub struct Inputs<'a> {
    /// C, `n × n` column-major.
    pub c: &'a [f64],
    /// Every orbital's energy.
    pub eps: &'a [f64],
    /// C on gpu0.
    pub c_device: &'a DeviceBuf<f64>,
    /// The SCF's density on gpu0.
    pub d_device: &'a DeviceBuf<f64>,
    /// The fitting metric on gpu0, `n_aux × n_aux`.
    pub metric: &'a DeviceBuf<f64>,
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
    /// The MP2 `B_ia`.
    pub b_ia: &'a [f64],
    /// The MP2 Γ.
    pub gamma: &'a [f64],
}

/// The amplitudes' part's host buffers, charged by a caller's
/// `mem_budget`: the part and the first-order stacks it hands on, and a
/// batch's working slabs.
pub struct Buffers {
    /// The part, `3 n_atom × 3 n_atom`, row x the perturbation's.
    pub rows: HeapBuf<f64>,
    /// P^(x)_ij, `n_act n_act × (3 n_atom + 3)`.
    pub p_ij: HeapBuf<f64>,
    /// P^(x)_ab, `n_vir n_vir × (3 n_atom + 3)`.
    pub p_ab: HeapBuf<f64>,
    /// The first-order Y, `n_mo (n_act + n_vir) × (3 n_atom + 3)`.
    pub y: HeapBuf<f64>,
    /// The rotated stack, `n_mo n_vir × (3 n_atom + 3)`.
    pub rotated: HeapBuf<f64>,
    /// A batch's `B̃^x`, then the R^x the phase leaves, `3 s n_aux n_act
    /// n_vir` each.
    pub b_tilde: HeapBuf<f64>,
    /// A batch's R^x, then its `L⁻ᵀ Γ^(x)`.
    pub gamma_x: HeapBuf<f64>,
    /// The phase's blocks' shares of P^(x).
    pub shares: HeapBuf<f64>,
    /// F̃^x's active blocks then its virtual blocks, a batch's.
    pub fock: HeapBuf<f64>,
    /// Γ^(x), then `L⁻ᵀ Γ^(x)`, `n_aux n_act n_vir`.
    pub store: HeapBuf<f64>,
    /// The two rotations.
    pub partner: HeapBuf<f64>,
    /// Γ with its indices exchanged.
    pub gamma_t: HeapBuf<f64>,
    /// Γ^(x) with its indices exchanged.
    pub gamma_x_t: HeapBuf<f64>,
    /// A back-transform's Λ, `n_ao × n_vir` at most.
    pub lambda: HeapBuf<f64>,
    /// Ω^(x), `n_aux²`.
    pub omega: HeapBuf<f64>,
    /// The Coulomb pair's vector, zeros.
    pub zeros: HeapBuf<f64>,
    /// The pass's terms, a batch's.
    pub term: HeapBuf<f64>,
}

/// The DF-MP2 Hessian's amplitudes' part (`docs/mp2_hessian.md`, "The
/// Hessian"), the `mp2_hessian_amplitudes` step's body.
///
/// A batch of atoms at a time, `B^[x]`, the rotations, the rotated stack and F̃^x's blocks; the
/// response phase on every GPU ([`respond`]); each coordinate's Γ^(x), its first-order Y
/// (`first_order_y`), its fit ([`fit_coordinate`]) and its row; pass two over the batch; then the
/// field's three components. `scratch` is the lease [`tenants`] laid out on every GPU at `sizing`.
/// Into `out`.
///
/// # Errors
/// The manager's, the phase's, a gemm's, a trsm's or a copy's failure;
/// `Unsupported` past a gemm's 32-bit dimension.
///
/// # Panics
/// If a pinned host end is held by a copy, which the loop's sequence
/// never leaves, or with no gpu0 among the tenants.
pub fn amplitudes_part(
    with: &Engine<'_>,
    gpus: Gpus<'_, '_>,
    scratch: &Lease<'_>,
    spaces: Spaces,
    sizing: &Sizing,
    inp: &Inputs<'_>,
    out: &mut Buffers,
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
    let Gpus { held, rings } = gpus;
    let Spaces { nf, a, v } = spaces;
    let sizing = *sizing;
    let (n, q, n_atom) = (eri.n_ao, eri.n_aux, aux.natoms() as usize);
    let o = nf + a;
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
        n,
        q,
        qav: q * a * v,
        x_all: 3 * n_atom,
        orb: Orbitals {
            c: inp.c,
            c_act: part(inp.c_device, n * nf, n * a),
            c_vir: part(inp.c_device, n * o, n * v),
            a,
            v,
        },
        ext: Extents {
            dn: blas_extent(GEMM, n)?,
            dq: blas_extent(GEMM, q)?,
            dav: blas_extent(GEMM, a * v)?,
        },
    };
    let s = sizing.atoms;
    let (mut t, staged) = carve(&cx, scratch, &sizing, held.all_gpus().len());
    let mut pass_scratch = ResidentScratch::new(scratch, Past::NONE);
    let mut transform_scratch = ResidentScratch::new(scratch, t.pass_past.into());
    let aux_rows = constants(&cx, held, staged, &mut t, out)?;

    let batches = n_atom.div_ceil(s);
    for batch in 0..batches {
        let atoms = batch * s..((batch + 1) * s).min(n_atom);
        let (x0, k) = (3 * atoms.start, 3 * atoms.len());
        let phase = sizing.phases[usize::from(atoms.len() < s)];

        // 1. B^[x] of the batch's coordinates, carried to the host.
        let stage = scope!("first-order B_ia");
        first_order_b(
            &cx,
            held,
            &mut transform_scratch,
            atoms.clone(),
            s,
            &mut t.zero,
            out,
        )?;
        // 2. The rotations, the rotated stack and F̃^x's blocks.
        for c_at in 0..k {
            rotation(&cx, held, x0 + c_at, c_at, k, &mut t.zero, out)?;
        }
        drop(stage);

        // 3. The response phase on every GPU.
        let stage = scope!("response phase");
        respond(
            &mut held.all_gpus(),
            rings,
            &mut t.ons,
            &phase,
            &Batch {
                a,
                v,
                b_ia: inp.b_ia,
                b_x: &out.b_tilde[..k * cx.qav],
                fock: &out.fock[..k * (a * a + v * v)],
            },
            Responses {
                gamma_x: &mut out.gamma_x[..k * cx.qav],
                shares: &mut out.shares[..],
                p_ij: &mut out.p_ij[a * a * x0..][..a * a * k],
                p_ab: &mut out.p_ab[v * v * x0..][..v * v * k],
            },
        )?;
        drop(stage);

        // 4. Each coordinate's Γ^(x), its Y, its fit and its row.
        for c_at in 0..k {
            coordinate(&cx, held, &aux_rows, x0 + c_at, c_at, &mut t.zero, out)?;
        }
        // 5. Pass two once over the batch's k fitted Γ^(x), the
        // derivative integrals shared by its densities.
        pass_two(&cx, held, &mut pass_scratch, x0, k, out)?;
    }
    field::field(&cx, held, rings, &sizing.phases[2], &mut t, out)
}

/// What every stage of the part reads: the manager, the aux basis, the host pool, the inputs, the
/// orbitals and the dimensions.
struct Context<'a> {
    /// The manager at the ERI's dimensions and the orbital basis.
    eri: Integrals<'a>,
    /// The aux basis.
    aux: &'a BasisSet,
    /// The host pool of the metric's terms.
    pool: &'a HostPool,
    /// The part's inputs.
    inp: &'a Inputs<'a>,
    /// The frozen orbitals.
    nf: usize,
    /// The occupied orbitals, frozen and active.
    o: usize,
    /// The AOs.
    n: usize,
    /// The aux functions.
    q: usize,
    /// `n_aux n_act n_vir`.
    qav: usize,
    /// The nuclear coordinates, `3 n_atom`.
    x_all: usize,
    /// C on the host and its active and virtual columns on gpu0.
    orb: Orbitals<'a>,
    /// The dimensions as a gemm takes them.
    ext: Extents,
}

/// The part's tenants, carved once: every GPU's of the phase, and gpu0's past them.
struct Carved<'l> {
    /// Every GPU's tenants of the phase.
    ons: Vec<OnGpu<'l>>,
    /// gpu0's tenants.
    zero: OnGpu0<'l>,
    /// The `past` of the transform.
    pass_past: (usize, usize),
}

/// The host ends the constants go up from, each written once.
struct Staged<'l> {
    /// The orbital energies' host end, one a GPU.
    h_eps: Vec<PinnedScratch<'l, f64>>,
    /// M¹'s host end.
    h_m1: PinnedScratch<'l, f64>,
}

/// Every GPU's tenants carved from `scratch`, as [`tenants`] laid them out at `sizing`.
fn carve<'l>(
    cx: &Context<'_>,
    scratch: &'l Lease<'_>,
    sizing: &Sizing,
    gpus_n: usize,
) -> (Carved<'l>, Staged<'l>) {
    let n_atom = cx.x_all / 3;
    let mut layouts: Vec<Tenants> = (0..gpus_n)
        .map(|g| tenants(cx.eri.dims, n_atom, cx.orb.a, cx.orb.v, sizing, g))
        .collect();
    let pass_past = layouts[GPU0].pass;
    let g0 = layouts[GPU0].gpu0.take().expect("gpu0's tenants");
    let (h_eps, ons): (Vec<_>, Vec<OnGpu<'_>>) = layouts
        .into_iter()
        .enumerate()
        .map(|(g, t)| {
            let on = OnGpu {
                scratch: scratch.device(g, t.scratch),
                eps: scratch.device(g, t.eps),
                fock: scratch.device(g, t.fock),
                staging: Some(scratch.pinned(g, t.staging)),
                landing: Some(scratch.pinned(g, t.landing)),
                h_fock: Some(scratch.pinned(g, t.h_fock)),
            };
            (scratch.pinned(g, t.h_eps), on)
        })
        .unzip();
    let zero = OnGpu0 {
        m1: scratch.device(GPU0, g0.m1),
        l: scratch.device(GPU0, g0.l),
        tile: scratch.device(GPU0, g0.tile),
        flag: scratch.device(GPU0, g0.flag),
        c_gamma: scratch.device(GPU0, g0.c_gamma),
        z: scratch.device(GPU0, g0.z),
        u: scratch.device(GPU0, g0.u),
        factors: scratch.device(GPU0, g0.factors),
        slab: scratch.device(GPU0, g0.slab),
        product: scratch.device(GPU0, g0.product),
        h_z: Some(scratch.pinned(GPU0, g0.h_z)),
        h_u: Some(scratch.pinned(GPU0, g0.h_u)),
        h_slab: Some(scratch.pinned(GPU0, g0.h_slab)),
        h_y: Some(scratch.pinned(GPU0, g0.h_y)),
    };
    let h_m1 = scratch.pinned(GPU0, g0.h_m1);
    (
        Carved {
            ons,
            zero,
            pass_past,
        },
        Staged { h_eps, h_m1 },
    )
}

/// The constants, and each aux atom's functions: the active energies on every GPU, M¹ on gpu0, L
/// and `c_Γ = L⁻ᵀ Γ`; Γ with its indices exchanged on the host.
fn constants(
    cx: &Context<'_>,
    held: &mut Held<'_>,
    staged: Staged<'_>,
    t: &mut Carved<'_>,
    out: &mut Buffers,
) -> Result<Vec<Range<usize>>> {
    let stage = scope!("constants");
    let (q, a, v) = (cx.q, cx.orb.a, cx.orb.v);
    let (dq, dav) = (cx.ext.dq, cx.ext.dav);
    let (inp, aux, gamma) = (cx.inp, cx.aux, cx.inp.gamma);
    let Staged { h_eps, mut h_m1 } = staged;
    {
        let mut gpus = held.all_gpus();
        for ((gpu, on), mut h) in gpus.iter_mut().zip(t.ons.iter_mut()).zip(h_eps) {
            h.copy_from_slice(&inp.eps[cx.nf..cx.n]);
            // Nothing rewrites the host end: the `Pending` is dropped,
            // its bytes carved to the step's end.
            drop(gpu.stream().upload(&mut on.eps, h)?);
        }
    }
    cx.pool
        .install(|| metric_first_gather(aux, inp.metric_first, &mut h_m1));
    let zero = &mut t.zero;
    let mut staged = zero.h_z.take().expect("Z's host end is home");
    staged.copy_from_slice(gamma);
    {
        let gpu = held.gpu(GPU0);
        drop(gpu.stream().upload(&mut zero.m1, h_m1)?);
        let up = gpu.stream().upload(&mut zero.c_gamma, staged)?;
        gpu.stream().copy_device(&mut zero.l, inp.metric)?;
        // The manager factored this metric at its build and refused one
        // not positive definite: the flag is not read again.
        fb_recipes::cholesky(gpu, q, &mut zero.l, &mut zero.tile, &mut zero.flag)?;
        fb_recipes::trsm(
            gpu,
            LEFT,
            LOWER,
            OP_T,
            NON_UNIT,
            dq,
            dav,
            1.0,
            &zero.l,
            dq,
            &mut zero.c_gamma,
            dq,
        )?;
        zero.h_z = Some(turn_read!(up)?);
    }
    for i in 0..a {
        for b in 0..v {
            out.gamma_t[q * (i + a * b)..][..q].copy_from_slice(&gamma[q * (b + v * i)..][..q]);
        }
    }
    out.zeros.fill(0.0);
    // Each aux atom's functions.
    let aux_rows: Vec<Range<usize>> = (0..aux.natoms())
        .map(|atom| {
            let first = aux.atom_shell_offset(atom);
            let end = first + aux.atom_shell_count(atom);
            let at = |shell: u32| {
                if shell < aux.nshells() {
                    aux.ao_offset_sphe(shell) as usize
                } else {
                    q
                }
            };
            at(first)..at(end)
        })
        .collect();
    drop(stage);
    Ok(aux_rows)
}

/// `B^[x]` of the coordinates of the batch `atoms`, of `s` atoms at most, carried to the host
/// into `out.b_tilde`.
fn first_order_b(
    cx: &Context<'_>,
    held: &mut Held<'_>,
    transform_scratch: &mut ResidentScratch<'_>,
    atoms: Range<usize>,
    s: usize,
    zero: &mut OnGpu0<'_>,
    out: &mut Buffers,
) -> Status {
    let (q, qav) = (cx.q, cx.qav);
    let (a, v) = (cx.orb.a, cx.orb.v);
    let blocks = &mut out.b_tilde[..];
    let OnGpu0 {
        m1, slab, h_slab, ..
    } = zero;
    cx.eri.manager.transform_derivative(
        cx.eri.dims,
        Bases::new(cx.eri.basis, cx.aux),
        held,
        transform_scratch,
        atoms.clone(),
        (cx.orb.c_act, a),
        (cx.orb.c_vir, v),
        part(&*m1, 0, 3 * q * q),
        (slab, s),
        |gpu, run, of| {
            let len = 3 * run.len() * qav;
            let at = 3 * (run.start - atoms.start) * qav;
            let h = h_slab.take().expect("the slab's host end is home");
            let h = turn_read!(gpu.stream().download(h, &of)?)?;
            blocks[at..at + len].copy_from_slice(&h[..len]);
            *h_slab = Some(h);
            Ok(())
        },
    )?;
    Ok(())
}

/// Coordinate `x`'s rotations, the `c_at`-th of its batch of `k`: U^x and F̃^x's blocks, `C U^x`,
/// the two rotations added into its `B^[x]`, and its column of the rotated stack.
fn rotation(
    cx: &Context<'_>,
    held: &mut Held<'_>,
    x: usize,
    c_at: usize,
    k: usize,
    zero: &mut OnGpu0<'_>,
    out: &mut Buffers,
) -> Status {
    let (manager, eri, basis) = (cx.eri.manager, cx.eri.dims, cx.eri.basis);
    let (c, c_act, c_vir) = (cx.orb.c, cx.orb.c_act, cx.orb.c_vir);
    let (a, v) = (cx.orb.a, cx.orb.v);
    let (n, o, nf, qav, dn) = (cx.n, cx.o, cx.nf, cx.qav, cx.ext.dn);
    let (inp, eps) = (cx.inp, cx.inp.eps);
    let [s_stack, f_stack, g_stack] = inp.stacks;
    let mut staged = zero.h_u.take().expect("U's host end is home");
    orbital_response(
        Counts { n, o, frozen: nf },
        x,
        inp.u,
        s_stack,
        inp.frozen_active,
        &mut staged,
    );
    let of = FirstOrder {
        f: &f_stack[n * n * x..][..n * n],
        g: &g_stack[n * n * x..][..n * n],
        u: &staged,
    };
    let (oo, vv) = out.fock.split_at_mut(k * a * a);
    fock_block(n, &of, eps, nf..o, &mut oo[a * a * c_at..][..a * a]);
    fock_block(n, &of, eps, o..n, &mut vv[v * v * c_at..][..v * v]);
    {
        let gpu = held.gpu(GPU0);
        let up = gpu.stream().upload(&mut zero.u, staged)?;
        // C U^x over the active and the virtual columns.
        gpu.gemm(
            OP_N,
            OP_N,
            dn,
            blas_extent(GEMM, a + v)?,
            dn,
            1.0,
            inp.c_device,
            dn,
            &part(&zero.u, n * nf, n * (a + v)),
            dn,
            0.0,
            &mut part_mut(&mut zero.factors, 0, n * (a + v)),
            dn,
        )?;
        zero.h_u = Some(turn_read!(up)?);
    }
    let factor_o = part(&zero.factors, 0, n * a);
    let factor_v = part(&zero.factors, n * a, n * v);
    let (one, rest) = out.partner.split_at_mut(qav);
    manager.transform(eri, basis, held, (factor_o, a), (c_vir, v), (None, one))?;
    manager.transform(
        eri,
        basis,
        held,
        (c_act, a),
        (factor_v, v),
        (None, &mut rest[..qav]),
    )?;
    let bt = &mut out.b_tilde[qav * c_at..][..qav];
    for ((b, r1), r2) in bt.iter_mut().zip(&*one).zip(&rest[..qav]) {
        *b += r1 + r2;
    }
    manager.lambda(
        eri,
        basis,
        held,
        ((None, &out.gamma_t[..]), v),
        (factor_o, a),
        &mut out.lambda[..n * v],
    )?;
    carry_back(
        n,
        &c[..n * n],
        &out.lambda[..n * v],
        &mut out.rotated[n * v * x..][..n * v],
    );
    Ok(())
}

/// Γ^(x) of the `c_at`-th coordinate of its batch into `out.store`, and the fit's left factor
/// `P = 2 m^x Γ − 2 R` into Z's host end: `m^x Γ` over the aux atom's functions `rows` along
/// `axis`.
fn metric_response(
    cx: &Context<'_>,
    held: &mut Held<'_>,
    rows: &Range<usize>,
    axis: usize,
    c_at: usize,
    zero: &mut OnGpu0<'_>,
    out: &mut Buffers,
) -> Status {
    let (q, qav) = (cx.q, cx.qav);
    let (dq, dav) = (cx.ext.dq, cx.ext.dav);
    let OnGpu0 {
        m1,
        l,
        c_gamma,
        z,
        h_z,
        ..
    } = zero;
    let gpu = held.gpu(GPU0);
    gpu.stream().zero(z)?;
    if !rows.is_empty() {
        let (p0, na) = (rows.start, blas_extent(GEMM, rows.len())?);
        let m1_rows = part(&*m1, axis * q * q + p0, q * q - p0);
        // Z's rows on A += M¹_k[A, :] c_Γ, then Z += M¹_k[A, :]ᵀ c_Γ[A, :].
        gpu.gemm(
            OP_N,
            OP_N,
            na,
            dav,
            dq,
            1.0,
            &m1_rows,
            dq,
            &*c_gamma,
            dq,
            1.0,
            &mut part_mut(z, p0, qav - p0),
            dq,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            dq,
            dav,
            na,
            1.0,
            &m1_rows,
            dq,
            &part(&*c_gamma, p0, qav - p0),
            dq,
            1.0,
            z,
            dq,
        )?;
    }
    fb_recipes::trsm(
        gpu, LEFT, LOWER, OP_N, NON_UNIT, dq, dav, 1.0, &*l, dq, z, dq,
    )?;
    let h = h_z.take().expect("Z's host end is home");
    let mut h = turn_read!(gpu.stream().download(h, &*z)?)?;
    // Γ^(x) = R − ½ m^x Γ, and in Z's host end the fit's
    // left factor P = 2 m^x Γ − 2 R.
    let r = &out.gamma_x[qav * c_at..][..qav];
    for ((g, r), z) in out.store.iter_mut().zip(r).zip(h.iter_mut()) {
        *g = r - 0.5 * *z;
        *z = 2.0 * (*z - r);
    }
    *h_z = Some(h);
    Ok(())
}

/// Coordinate `x`, the `c_at`-th of its batch: its Γ^(x), its first-order Y, its fit and the
/// metric's term of its row.
fn coordinate(
    cx: &Context<'_>,
    held: &mut Held<'_>,
    aux_rows: &[Range<usize>],
    x: usize,
    c_at: usize,
    zero: &mut OnGpu0<'_>,
    out: &mut Buffers,
) -> Status {
    let (n, qav, x_all) = (cx.n, cx.qav, cx.x_all);
    let (a, v) = (cx.orb.a, cx.orb.v);
    let (atom, axis) = (x / 3, x % 3);
    let stage = scope!("metric response");
    metric_response(cx, held, &aux_rows[atom], axis, c_at, zero, out)?;
    drop(stage);
    // The first-order Y: Γ^(x) as it lies and exchanged.
    let stage = scope!("first-order Y");
    first_order_y(
        &cx.eri,
        held,
        &cx.orb,
        &out.store[..qav],
        &mut out.gamma_x_t[..],
        &mut out.lambda[..],
        &mut out.y[n * (a + v) * x..][..n * (a + v)],
    )?;
    drop(stage);
    // The fit, L⁻ᵀ Γ^(x) and Ω^(x); pass two over L⁻ᵀ Γ^(x).
    let stage = scope!("fit");
    fit_coordinate(
        held.gpu(GPU0),
        &cx.ext,
        zero,
        (c_at == 0).then_some((cx.inp.b_ia, cx.inp.gamma)),
        &out.b_tilde[qav * c_at..][..qav],
        &mut out.store[..],
        &mut out.omega[..],
    )?;
    drop(stage);
    // L⁻ᵀ Γ^(x) kept in the coordinate's slab of R^x, which
    // the phase left and Γ^(x) has read, for the batch's pass
    // two; the metric's term into the row meanwhile.
    out.gamma_x[qav * c_at..][..qav].copy_from_slice(&out.store[..qav]);
    let stage = scope!("metric");
    let weight = cx.pool.install(|| metric_gradient(cx.aux, &out.omega));
    out.rows[x_all * x..][..x_all].copy_from_slice(&weight);
    drop(stage);
    Ok(())
}

/// Pass two once over the `k` fitted Γ^(x) of the batch from coordinate `x0`, the derivative
/// integrals shared by its densities, added into its rows.
fn pass_two(
    cx: &Context<'_>,
    held: &mut Held<'_>,
    pass_scratch: &mut ResidentScratch<'_>,
    x0: usize,
    k: usize,
    out: &mut Buffers,
) -> Status {
    let (n, qav, x_all) = (cx.n, cx.qav, cx.x_all);
    let pairs: [CoulombPair<'_>; 1] = [(&out.zeros[..], part(cx.inp.d_device, 0, n * n))];
    let terms = &mut out.term[..k * x_all];
    cx.eri.manager.three_center(
        cx.eri.dims,
        Bases::new(cx.eri.basis, cx.aux),
        held,
        pass_scratch,
        RunDensity {
            coulomb: &pairs,
            store: fb_integrals::df_eri::Store::new(
                &out.gamma_x[..k * qav],
                cx.orb.c_vir,
                cx.orb.c_act,
                2.0,
            ),
        },
        ThreeCenterInto {
            three_center: terms,
            exchange: None,
        },
    )?;
    for (row, t) in out.rows[x_all * x0..][..k * x_all].iter_mut().zip(&*terms) {
        *row += t;
    }
    Ok(())
}

/// The amplitudes' part's batch and the phases cut from one grant
/// (`[mp2] mem_per_gpu`).
#[derive(Clone, Copy)]
pub struct Sizing {
    /// The atoms a batch.
    pub atoms: usize,
    /// The phase of a whole batch, of the last, and of the field's three
    /// components, each cut from the grant a whole batch's slab leaves.
    pub phases: [ResponsePhase; 3],
    /// The atoms of the last batch.
    pub last: usize,
}

impl Sizing {
    /// The most device, staging and landing doubles any phase takes, and
    /// the most host doubles of their shares.
    #[must_use]
    pub fn most(&self) -> (usize, usize, usize, usize) {
        let perturbations = [3 * self.atoms, 3 * self.last, DIPOLE];
        let most = |len: fn(&ResponsePhase) -> usize| self.phases.iter().map(len).max();
        (
            most(ResponsePhase::device_len).unwrap_or(0),
            most(ResponsePhase::staging_len).unwrap_or(0),
            most(ResponsePhase::landing_len).unwrap_or(0),
            self.phases
                .iter()
                .zip(perturbations)
                .map(|(phase, k)| shares_len(phase, k))
                .max()
                .unwrap_or(0),
        )
    }
}

impl Sizing {
    /// The fewest bytes a batch takes: one atom's first-order `B_ia`, `3
    /// n_aux n_act n_vir` doubles, and the response phase's least.
    #[must_use]
    pub fn least_bytes(q: usize, a: usize, v: usize) -> usize {
        (3 * q * a * v * size_of::<f64>()).saturating_add(ResponsePhase::least_bytes(q, a, v))
    }

    /// The batch at `q` aux functions over `n_atom` atoms within `limit`
    /// bytes: of the batches whose first-order `B_ia` leaves the phase its
    /// least, the one of the fewest tasks over every batch, the wider on a
    /// tie.
    ///
    /// # Errors
    /// `InvalidConfig` for `limit` under [`Sizing::least_bytes`], naming
    /// `[mp2] mem_per_gpu` and the bytes; `Unsupported` for a batch of one
    /// atom past the 32-bit extents.
    pub fn new(q: usize, n_atom: usize, a: usize, v: usize, limit: usize) -> Result<Self> {
        let slab = |s: usize| 3 * s * q * a * v * size_of::<f64>();
        let phase = ResponsePhase::least_bytes(q, a, v);
        let least = slab(1).saturating_add(phase);
        if limit < least {
            return Err(Error::config(format!(
                "[mp2] mem_per_gpu = {limit} holds no batch of the mp2_hessian_amplitudes step: one \
             atom's first-order B_ia, {q} aux functions × {a} occupied × {v} virtual orbitals \
             three times, and the response phase's least need {least} bytes"
            )));
        }
        let fits = |s: usize| i32::try_from(3 * s * a * v).is_ok() && slab(s) + phase <= limit;
        let widest = (1..=n_atom).rev().find(|&s| fits(s)).ok_or_else(|| {
            Error::unsupported(format!(
                "the mp2_hessian_amplitudes step: a batch of one atom's {} columns pass a 32-bit \
             extent",
                3 * a * v
            ))
        })?;
        // Each batch at s atoms, the phase cut from what its slab leaves, and
        // the walk's tasks over every batch.
        let at = |s: usize| {
            let grant = limit - slab(s);
            let last = n_atom - s * (n_atom.div_ceil(s) - 1);
            let cut = |k: usize| ResponsePhase::new(q, a, v, k, grant);
            let phases = [cut(3 * s)?, cut(3 * last)?, cut(DIPOLE)?];
            let tasks = (n_atom.div_ceil(s) - 1) * phases[0].tasks() + phases[1].tasks();
            Some((
                tasks,
                Self {
                    atoms: s,
                    phases,
                    last,
                },
            ))
        };
        // The fewest tasks, the wider batch on a tie.
        (1..=widest)
            .rev()
            .filter_map(at)
            .min_by_key(|&(tasks, _)| tasks)
            .map(|(_, sizing)| sizing)
            .ok_or_else(|| Error::unsupported("the mp2_hessian_amplitudes step: no phase fits"))
    }
}

/// The amplitudes' part's scratch on GPU `gpu`, one layout for a caller's
/// `mem_budget` declaration and [`amplitudes_part`]'s carving.
///
/// At the start of each kind pass two's, then on gpu0 the transform's records; then the phase's
/// scratch and staging, the orbital energies and a batch's Fock blocks; and on gpu0 M¹, L, the tile
/// and flag of its factorization, `c_Γ`, Z, U^x, `C U^x`, the first-order `B_ia` of a batch, whose
/// room the fit takes once the batch's has come down, and the fit's product, `n_aux²`, with their
/// host ends.
pub struct Tenants {
    /// Every device span.
    pub device: Layout,
    /// Every pinned span.
    pub pinned: Layout,
    /// The `past` of the transform.
    pass: (usize, usize),
    scratch: Span<f64>,
    eps: Span<f64>,
    fock: Span<f64>,
    staging: Span<f64>,
    landing: Span<f64>,
    h_eps: Span<f64>,
    h_fock: Span<f64>,
    gpu0: Option<Gpu0>,
}

/// gpu0's tenants past the others'.
struct Gpu0 {
    m1: Span<f64>,
    l: Span<f64>,
    tile: Span<f64>,
    flag: Span<i32>,
    c_gamma: Span<f64>,
    z: Span<f64>,
    u: Span<f64>,
    factors: Span<f64>,
    slab: Span<f64>,
    product: Span<f64>,
    h_m1: Span<f64>,
    h_z: Span<f64>,
    h_u: Span<f64>,
    h_slab: Span<f64>,
    h_y: Span<f64>,
}

/// The layout at `eri` over `n_atom` atoms, `a` active and `v` virtual
/// orbitals and `sizing` on GPU `gpu`.
#[must_use]
pub fn tenants(
    eri: &EriDims,
    n_atom: usize,
    a: usize,
    v: usize,
    sizing: &Sizing,
    gpu: usize,
) -> Tenants {
    let (n, q) = (eri.n_ao, eri.n_aux);
    let qav = q * a * v;
    let pass = EriManager::three_center_scratch(eri, n_atom, 1, Past::NONE);
    let transform = EriManager::transform_derivative_scratch(eri, pass.into());
    let ahead = if gpu == GPU0 { transform } else { pass };
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _: Span<u8> = device.span(ahead.0);
    let _: Span<u8> = pinned.span(ahead.1);
    let (d_len, s_len, l_len, _) = sizing.most();
    let fock = 3 * sizing.atoms * (a * a + v * v);
    let mut t = Tenants {
        pass,
        scratch: device.span(d_len),
        eps: device.span(a + v),
        fock: device.span(fock),
        staging: pinned.span(s_len),
        landing: pinned.span(l_len),
        h_eps: pinned.span(a + v),
        h_fock: pinned.span(fock),
        gpu0: None,
        device: Layout::new(),
        pinned: Layout::new(),
    };
    t.gpu0 = (gpu == GPU0).then(|| Gpu0 {
        m1: device.span(3 * q * q),
        l: device.span(q * q),
        tile: device.span(fb_recipes::CHOLESKY_TILE * fb_recipes::CHOLESKY_TILE),
        flag: device.span(1),
        c_gamma: device.span(qav),
        z: device.span(qav),
        u: device.span(n * n),
        factors: device.span(n * n),
        slab: device.span(3 * sizing.atoms * qav),
        product: device.span(q * q),
        h_m1: pinned.span(3 * q * q),
        h_z: pinned.span(qav),
        h_u: pinned.span(n * n),
        h_slab: pinned.span(3 * sizing.atoms * qav),
        h_y: pinned.span(q * q),
    });
    t.device = device;
    t.pinned = pinned;
    t
}
