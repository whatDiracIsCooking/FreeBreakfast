//! The tenants of [`k3`](super::k3())'s body carved, and its stages 2 to
//! 9 over them, each reading what the ones before it left.

use fb_core::error_handling::Status;
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{CoulombPair, EriDims, EriManager, FitOf, ResidentScratch, Store};
use fb_integrals_host::pool::HostPool;

use super::fock::{self, generalized};
use super::spans::{AverageSpans, K3Spans, Shape};
use super::{Averaged, GPU0, K3Average, K3Inputs, PAIRS};
use crate::cubic::explicit;
use crate::cubic::exyz::{self, Connection};
use crate::df_hessian::FirstDerivatives;
use crate::exy::occupied_rdms;
use crate::gradient::{self, whole};
use crate::{OP_N, OP_T, derivative, home};

/// What every stage takes: the manager and its guards, the host's pool
/// and derivatives, the inputs, the layout's shape and its extents
/// narrowed.
pub(super) struct Run<'p, 'h, 'i> {
    pub(super) manager: &'p EriManager,
    pub(super) dims: &'p EriDims,
    pub(super) held: &'p mut Held<'h>,
    pub(super) pool: &'p HostPool,
    pub(super) first: &'p dyn FirstDerivatives,
    pub(super) input: &'p K3Inputs<'i>,
    pub(super) shape: Shape,
    pub(super) narrow: Narrow,
}

/// `n_ao`, `n_mo`, the core and the active orbitals as BLAS extents.
#[derive(Clone, Copy)]
pub(super) struct Narrow {
    pub(super) ni: i32,
    pub(super) mi: i32,
    pub(super) nci: i32,
    pub(super) ai: i32,
}

/// [`K3Spans`]' tenants carved for the stages, on gpu0.
pub(super) struct Carved<'s> {
    /// M¹, `3 n_aux²`.
    m1: DeviceScratch<'s, f64>,
    /// D_c and D_a, `n_ao²` each.
    d_core: DeviceScratch<'s, f64>,
    d_act: DeviceScratch<'s, f64>,
    gamma_d: DeviceScratch<'s, f64>,
    half: DeviceScratch<'s, f64>,
    /// F at the density, `n_mo²`.
    fock: DeviceScratch<'s, f64>,
    h_mo: DeviceScratch<'s, f64>,
    d_occ: DeviceScratch<'s, f64>,
    gamma_occ: DeviceScratch<'s, f64>,
    l_occ: DeviceScratch<'s, f64>,
    g: DeviceScratch<'s, f64>,
    /// L over (C, C), `n_aux n_mo²`.
    factor: DeviceScratch<'s, f64>,
    /// h^(x) and W^x of every coordinate, and a run's τ.
    h_x: DeviceScratch<'s, f64>,
    tau: DeviceScratch<'s, f64>,
    w_x: DeviceScratch<'s, f64>,
    /// Every coordinate's S^x on the host, `3 n_atom n_ao²`.
    pub(super) h_sx: PinnedScratch<'s, f64>,
    h_hx: PinnedScratch<'s, f64>,
    h_vx: PinnedScratch<'s, f64>,
    /// The pairs' fitted vectors d_c, d_a and v, `n_aux` each.
    h_vectors: PinnedScratch<'s, f64>,
    h_d_occ: Option<PinnedScratch<'s, f64>>,
    h_gamma_occ: Option<PinnedScratch<'s, f64>>,
    h_raw: PinnedScratch<'s, f64>,
    term: PinnedScratch<'s, f64>,
    pieces: PinnedScratch<'s, f64>,
    cubic: ResidentScratch<'s>,
    pass: ResidentScratch<'s>,
    records: ResidentScratch<'s>,
    explicit: explicit::Tenants<'s>,
    connection: exyz::Tenants<'s>,
}

/// What [`Carved::carve`] leaves beside the tenants: the host ends an
/// upload takes whole, and the spans carved later.
pub(super) struct Rest<'s> {
    /// M¹'s host end.
    pub(super) h_m1: PinnedScratch<'s, f64>,
    /// γ's upload end.
    pub(super) io: PinnedScratch<'s, f64>,
    /// L's host end.
    pub(super) h_factor: PinnedScratch<'s, f64>,
    /// The walk's spans, carved at stage 6.
    pub(super) walk: derivative::Spans,
    pub(super) average: Option<AverageSpans>,
}

impl<'s> Carved<'s> {
    /// `spans` carved from `scratch` on gpu0, in the layout's order.
    pub(super) fn carve(spans: K3Spans, scratch: &'s Lease<'s>) -> (Self, Rest<'s>) {
        let dev = |span| scratch.device(GPU0, span);
        let pin = |span| scratch.pinned(GPU0, span);
        let (m1, d_core, d_act) = (dev(spans.m1), dev(spans.d_core), dev(spans.d_act));
        let (gamma_d, half, fock) = (dev(spans.gamma), dev(spans.half), dev(spans.fock));
        let (h_mo, d_occ, gamma_occ) = (dev(spans.h_mo), dev(spans.d_occ), dev(spans.gamma_occ));
        let (l_occ, g) = (dev(spans.l_occ), dev(spans.g));
        let (factor, h_x, tau, w_x) = (
            dev(spans.factor),
            dev(spans.h_x),
            dev(spans.tau),
            dev(spans.w_x),
        );
        let (h_m1, h_sx) = (pin(spans.h_m1), pin(spans.h_sx));
        let (h_hx, h_vx) = (pin(spans.h_hx), pin(spans.h_vx));
        let (h_vectors, io, h_factor) =
            (pin(spans.h_vectors), pin(spans.h_io), pin(spans.h_factor));
        let (h_d_occ, h_gamma_occ) = (Some(pin(spans.h_d_occ)), Some(pin(spans.h_gamma_occ)));
        let h_raw = pin(spans.h_raw);
        let (term, pieces) = (pin(spans.h_term), pin(spans.h_pieces));
        let cubic = ResidentScratch::new(scratch, spans.cubic_past.into());
        let pass = ResidentScratch::new(scratch, spans.pass_past.into());
        let records = ResidentScratch::new(scratch, spans.records_past.into());
        let explicit = spans.explicit.carve(scratch);
        let connection = spans.connection.carve(scratch);
        let carved = Carved {
            m1,
            d_core,
            d_act,
            gamma_d,
            half,
            fock,
            h_mo,
            d_occ,
            gamma_occ,
            l_occ,
            g,
            factor,
            h_x,
            tau,
            w_x,
            h_sx,
            h_hx,
            h_vx,
            h_vectors,
            h_d_occ,
            h_gamma_occ,
            h_raw,
            term,
            pieces,
            cubic,
            pass,
            records,
            explicit,
            connection,
        };
        let rest = Rest {
            h_m1,
            io,
            h_factor,
            walk: spans.derivative,
            average: spans.average,
        };
        (carved, rest)
    }
}

/// The base the stages read: γ, Γ and F\[I^(x)\], the density's or, at a
/// state average's root, the sums with z_c's transition.
pub(super) struct Base<'a> {
    pub(super) gamma: &'a [f64],
    pub(super) gamma2: &'a [f64],
    pub(super) fock_x: &'a [f64],
}

impl<'a> Base<'a> {
    /// `sums`' RDMs and F\[I^(x)\] at a state average's root, `input`'s
    /// otherwise, `a` the active orbitals.
    pub(super) fn of(
        input: &'a K3Inputs<'a>,
        sums: Option<&'a [PinnedScratch<'_, f64>; 2]>,
        a: usize,
    ) -> Self {
        match sums {
            Some([rdms, fx]) => {
                let (g, g2) = rdms.split_at(a * a);
                Base {
                    gamma: g,
                    gamma2: &g2[..a.pow(4)],
                    fock_x: &fx[..],
                }
            }
            None => Base {
                gamma: input.rdms.0,
                gamma2: input.rdms.1,
                fock_x: input.fock_x,
            },
        }
    }
}

/// Stage 0: root I's RDMs plus z_c's transition RDMs, and F\[I^(x)\] at
/// their sum, into `sums`.
pub(super) fn base_sums(
    input: &K3Inputs<'_>,
    a: usize,
    z: &K3Average<'_>,
    sums: &mut [PinnedScratch<'_, f64>; 2],
) {
    let [rdms, fx] = sums;
    let (g, g2) = rdms.split_at_mut(a * a);
    for ((to, x), y) in g.iter_mut().zip(input.rdms.0).zip(z.transition.0) {
        *to = x + y;
    }
    for ((to, x), y) in g2.iter_mut().zip(input.rdms.1).zip(z.transition.1) {
        *to = x + y;
    }
    let sum = fx.iter_mut().zip(input.fock_x);
    for ((to, x), y) in sum.zip(z.fock_x_transition) {
        *to = x + y;
    }
}

/// Stage 2: on gpu0, M¹ up from `h_m1`; D_c, D_a at `gamma` through
/// `io`, and at a state average's root D = ω D_c + D_a read back.
#[track_caller]
pub(super) fn densities(
    run: &mut Run<'_, '_, '_>,
    carved: &mut Carved<'_>,
    average: Option<&mut Averaged<'_, '_>>,
    h_m1: PinnedScratch<'_, f64>,
    mut io: PinnedScratch<'_, f64>,
    gamma: &[f64],
) -> Status {
    let Shape { n, nc, a, .. } = run.shape;
    let Narrow { ni, nci, ai, .. } = run.narrow;
    let (c, omega) = (run.input.h_c.1, run.input.rdms.2);
    let gpu = run.held.gpu(GPU0);
    turn_read!(gpu.stream().upload(&mut whole(&mut carved.m1), h_m1)?)?;
    let c_core = part(&c, 0, n * nc);
    let c_act = part(&c, n * nc, n * a);
    let mut dc = whole(&mut carved.d_core);
    if nc == 0 {
        gpu.stream().zero(&mut dc)?;
    } else {
        gpu.gemm(
            OP_N, OP_T, ni, ni, nci, 2.0, &c_core, ni, &c_core, ni, 0.0, &mut dc, ni,
        )?;
    }
    io[..a * a].copy_from_slice(gamma);
    turn_read!(gpu.stream().upload(&mut whole(&mut carved.gamma_d), io)?)?;
    let mut na = part_mut(&mut carved.half, 0, n * a);
    gpu.gemm(
        OP_N,
        OP_N,
        ni,
        ai,
        ai,
        1.0,
        &c_act,
        ni,
        &carved.gamma_d,
        ai,
        0.0,
        &mut na,
        ni,
    )?;
    gpu.gemm(
        OP_N,
        OP_T,
        ni,
        ni,
        ai,
        1.0,
        &part(&na, 0, n * a),
        ni,
        &c_act,
        ni,
        0.0,
        &mut whole(&mut carved.d_act),
        ni,
    )?;
    if let Some(t) = average {
        gpu.geam(
            OP_N,
            OP_N,
            ni,
            ni,
            omega,
            &carved.d_core,
            ni,
            1.0,
            &carved.d_act,
            ni,
            &mut whole(&mut t.d_sum),
            ni,
        )?;
        let home = home(&mut t.h_density, "density's");
        t.h_density = Some(turn_read!(gpu.stream().download(home, &t.d_sum)?)?);
    }
    Ok(())
}

/// Stage 3: the pairs' fitted vectors, d_c, d_a and v = ω d_c + d_a.
#[track_caller]
pub(super) fn fitted_vectors(run: &mut Run<'_, '_, '_>, carved: &mut Carved<'_>) -> Status {
    let Shape { n, q, .. } = run.shape;
    let (basis, omega) = (run.input.basis.0, run.input.rdms.2);
    let (dc, da) = (
        part(&carved.d_core, 0, n * n),
        part(&carved.d_act, 0, n * n),
    );
    let (d_c, rest) = carved.h_vectors.split_at_mut(q);
    let (d_a, v) = rest.split_at_mut(q);
    (run.manager).coulomb_vector(run.dims, basis, &mut *run.held, dc, d_c)?;
    (run.manager).coulomb_vector(run.dims, basis, &mut *run.held, da, d_a)?;
    for ((v, c), d) in v.iter_mut().zip(d_c.iter()).zip(d_a.iter()) {
        *v = omega * c + d;
    }
    Ok(())
}

/// Stage 4: at a state average's root the base's store, its partner and
/// W_PQ formed again, S⁰ and B over (C_occ, C_occ), the fit, and the
/// pairs' weight.
#[track_caller]
pub(super) fn base_store(
    run: &mut Run<'_, '_, '_>,
    carved: &Carved<'_>,
    t: &mut Averaged<'_, '_>,
    base: &Base<'_>,
) -> Status {
    let Shape { n, nc, a, q, .. } = run.shape;
    let (basis, c, omega) = (run.input.basis.0, run.input.h_c.1, run.input.rdms.2);
    let h_vectors = &carved.h_vectors;
    let (d_c, d_a, v) = (&h_vectors[..q], &h_vectors[q..2 * q], &h_vectors[2 * q..]);
    let c_occ = part(&c, 0, n * (nc + a));
    gradient::store(
        run.manager,
        (run.dims, basis),
        &mut *run.held,
        c_occ,
        (nc, a),
        (base.gamma, base.gamma2, omega),
        (&mut t.h_store, &mut t.h_partner),
    )?;
    run.manager.fit(
        run.dims,
        &mut *run.held,
        &mut t.fit,
        usize::MAX,
        FitOf::host(&mut t.h_store, &t.h_partner),
        &mut t.h_w,
    )?;
    gradient::add_coulomb_weight(&mut t.h_w, q, &[(v, d_c), (d_c, d_a)]);
    Ok(())
}

/// Stage 5: ⟨I^(xyz), 𝔡⟩ at fixed fits into `into`, which it
/// overwrites, then the store along the fit.
#[track_caller]
pub(super) fn explicit_pass(
    run: &mut Run<'_, '_, '_>,
    carved: &mut Carved<'_>,
    average: Option<&Averaged<'_, '_>>,
    base: &Base<'_>,
    into: &mut [f64],
) -> Status {
    let Shape { n, nc, a, q, .. } = run.shape;
    let K3Inputs {
        basis: bases,
        molecule,
        h_c: (_, c),
        metric,
        rdms: (_, _, omega),
        store: (store_i, partner_i),
        w_pq: w_pq_i,
        densities,
        ..
    } = *run.input;
    let nn = n * n;
    let (dc, da) = (part(&carved.d_core, 0, nn), part(&carved.d_act, 0, nn));
    let h_vectors = &carved.h_vectors;
    let (d_c, v) = (&h_vectors[..q], &h_vectors[2 * q..]);
    let coulomb: [CoulombPair<'_>; PAIRS] = [(v, dc), (d_c, da)];
    let c_occ = part(&c, 0, n * (nc + a));
    let (store, partner, w_pq, density): (&[f64], &[f64], &[f64], &[f64]) = match average {
        Some(t) => (
            &t.h_store,
            &t.h_partner,
            &t.h_w,
            &t.h_density.as_ref().expect("D is home")[..nn],
        ),
        None => (store_i, partner_i, w_pq_i, &densities[..nn]),
    };
    explicit::build(
        run.manager,
        (run.dims, bases, molecule),
        (&mut *run.held, run.pool),
        &mut carved.cubic,
        (Store::new(store, c_occ, c_occ, -1.0), &coulomb),
        (density, w_pq, omega),
        (&mut *into, &mut carved.term),
    )?;
    let m1 = part(&carved.m1, 0, 3 * q * q);
    carved.explicit.fit(
        run.manager,
        (run.dims, bases),
        (&mut *run.held, run.pool),
        (&mut carved.pass, &mut carved.records),
        (c_occ, nc),
        (dc, da),
        (base.gamma, base.gamma2, omega),
        (metric, m1),
        partner,
        into,
    )
}

/// Stage 6: L over (C, C) up through `h_factor`, and h^(z) and W^z a
/// run of atoms at a time over `walk` carved from `scratch`.
#[track_caller]
pub(super) fn integrals_walk(
    run: &mut Run<'_, '_, '_>,
    carved: &mut Carved<'_>,
    mut h_factor: PinnedScratch<'_, f64>,
    walk: derivative::Spans,
    scratch: &Lease<'_>,
) -> Status {
    let Shape {
        n,
        m,
        q,
        atoms,
        most,
        ..
    } = run.shape;
    let (nn, mm) = (n * n, m * m);
    let (bases, c) = (run.input.basis, run.input.h_c.1);
    let (pool, first) = (run.pool, run.first);
    (run.manager).transform(
        run.dims,
        bases.0,
        &mut *run.held,
        (c, m),
        (c, m),
        (None, &mut h_factor),
    )?;
    turn_read!((run.held.gpu(GPU0).stream()).upload(&mut whole(&mut carved.factor), h_factor)?)?;
    let m1 = part(&carved.m1, 0, 3 * q * q);
    let mut walk = walk.carve(scratch);
    for start in (0..atoms).step_by(most) {
        let atoms = start..(start + most).min(atoms);
        let (x0, w) = (3 * atoms.start, 3 * atoms.len());
        let (hx, vx) = (&mut carved.h_hx[..w * nn], &mut carved.h_vx[..w * nn]);
        pool.install(|| first.core(&atoms, hx, vx));
        walk.integrals(
            run.manager,
            (run.dims, bases),
            &mut *run.held,
            atoms,
            (&carved.h_sx[x0 * nn..(x0 + w) * nn], &carved.h_hx[..w * nn]),
            m1,
            c,
            (
                &mut part_mut(&mut carved.h_x, x0 * mm, w * mm),
                &mut part_mut(&mut carved.tau, 0, w * mm),
                &mut part_mut(&mut carved.w_x, x0 * q * mm, w * q * mm),
            ),
        )?;
    }
    Ok(())
}

/// Stage 7: F at the density, and at a state average's root F and F′ at
/// the average, from L and h_MO = Cᵀ h C (the module's).
#[track_caller]
pub(super) fn fock_matrices(
    run: &mut Run<'_, '_, '_>,
    carved: &mut Carved<'_>,
    mut average: Option<&mut Averaged<'_, '_>>,
    base: &Base<'_>,
) -> Status {
    let Shape { m, nc, a, q, .. } = run.shape;
    let Narrow { ni, mi, .. } = run.narrow;
    let (o, mm) = (nc + a, m * m);
    let ((h, c), omega) = (run.input.h_c, run.input.rdms.2);
    let l = part(&carved.factor, 0, q * mm);
    let gpu = run.held.gpu(GPU0);
    gpu.gemm(
        OP_N,
        OP_N,
        ni,
        mi,
        ni,
        1.0,
        &h,
        ni,
        &c,
        ni,
        0.0,
        &mut whole(&mut carved.half),
        ni,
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
        &carved.half,
        ni,
        0.0,
        &mut whole(&mut carved.h_mo),
        mi,
    )?;
    let at_average = average.as_deref().map(|t| (t.z.rdms, 1.0, true));
    let at_density = ((base.gamma, base.gamma2), omega, false);
    for (rdms, omega, averaged) in std::iter::once(at_density).chain(at_average) {
        let (mut d, mut g_h) = (
            home(&mut carved.h_d_occ, "occupied D's"),
            home(&mut carved.h_gamma_occ, "occupied Γ's"),
        );
        occupied_rdms(
            (nc, a),
            (rdms.0, rdms.1, omega),
            (&mut d, &mut g_h, &mut carved.h_raw),
        );
        carved.h_d_occ = Some(turn_read!(
            gpu.stream().upload(&mut whole(&mut carved.d_occ), d)?
        )?);
        carved.h_gamma_occ = Some(turn_read!(
            gpu.stream()
                .upload(&mut whole(&mut carved.gamma_occ), g_h)?
        )?);
        let read = fock::Read {
            factor: l,
            h_mo: part(&carved.h_mo, 0, mm),
            d_occ: part(&carved.d_occ, 0, o * o),
            gamma_occ: part(&carved.gamma_occ, 0, o.pow(4)),
        };
        let work = fock::Work {
            l_occ: &mut whole(&mut carved.l_occ),
            g: &mut whole(&mut carved.g),
        };
        let extents = fock::Extents { q, m, o };
        match average.as_deref_mut().filter(|_| averaged) {
            Some(t) => generalized(
                gpu,
                extents,
                read,
                work,
                &mut whole(&mut t.fock),
                Some(fock::Along {
                    kappa: t.z.kappa,
                    y: &mut whole(&mut t.y),
                    g_k: &mut whole(&mut t.g_k),
                    work: &mut whole(&mut t.work),
                    work_k: &mut whole(&mut t.work_k),
                    fock_k: &mut whole(&mut t.fock_k),
                }),
            )?,
            None => generalized(gpu, extents, read, work, &mut whole(&mut carved.fock), None)?,
        }
    }
    Ok(())
}

/// Each piece of `pieces`, `n33` long, added to `into`.
fn add_pieces(into: &mut [f64], pieces: &[f64], n33: usize) {
    for piece in pieces.chunks_exact(n33) {
        for (t, p) in into.iter_mut().zip(piece) {
            *t += p;
        }
    }
}

/// `pieces` as the connection's five outputs, `n33` each.
fn pieces_of(pieces: &mut [f64], n33: usize) -> Connection<'_> {
    let mut parts = pieces.chunks_exact_mut(n33);
    let mut piece = || parts.next().unwrap_or_default();
    Connection {
        third: piece(),
        fock_first: piece(),
        twice_first: piece(),
        twice_second: piece(),
        thrice: piece(),
    }
}

/// Stage 8: eq. exyz's connection pieces over `coordinates`, each added
/// to `into`.
#[track_caller]
pub(super) fn connection_pieces(
    run: &mut Run<'_, '_, '_>,
    carved: &mut Carved<'_>,
    base: &Base<'_>,
    coordinates: impl Iterator<Item = usize> + Clone,
    into: &mut [f64],
) -> Status {
    let Shape { m, q, atoms, .. } = run.shape;
    let (n3, mm) = (3 * atoms, m * m);
    let ((h, c), omega) = (run.input.h_c, run.input.rdms.2);
    let n33 = n3.pow(3);
    let l = part(&carved.factor, 0, q * mm);
    let integrals = (
        l,
        h,
        part(&carved.h_x, 0, n3 * mm),
        part(&carved.w_x, 0, n3 * q * mm),
    );
    carved.connection.build(
        run.input.basis.0,
        &mut *run.held,
        (c, part(&carved.fock, 0, mm)),
        (base.gamma, base.gamma2, omega),
        (&carved.h_sx, base.fock_x),
        integrals,
        coordinates,
        pieces_of(&mut carved.pieces, n33),
    )?;
    add_pieces(into, &carved.pieces, n33);
    Ok(())
}

/// Stage 9: at a state average's root z_o's share, the explicit pass
/// and the fit along K, and the connection pieces along K, each added
/// to `into`.
#[track_caller]
pub(super) fn rotated_share(
    run: &mut Run<'_, '_, '_>,
    carved: &mut Carved<'_>,
    t: &mut Averaged<'_, '_>,
    coordinates: impl Iterator<Item = usize> + Clone,
    into: &mut [f64],
) -> Status {
    let Shape {
        m, nc, q, atoms, ..
    } = run.shape;
    let (n3, mm) = (3 * atoms, m * m);
    let K3Inputs {
        basis: bases,
        molecule,
        h_c: (h, c),
        metric,
        ..
    } = *run.input;
    let n33 = n3.pow(3);
    let m1 = part(&carved.m1, 0, 3 * q * q);
    let l = part(&carved.factor, 0, q * mm);
    let integrals = (
        l,
        h,
        part(&carved.h_x, 0, n3 * mm),
        part(&carved.w_x, 0, n3 * q * mm),
    );
    let z = t.z;
    {
        let (rotated_pass, rotated_fit) = t.h_rotated.split_at_mut(n33);
        carved.explicit.rotated(
            run.manager,
            (run.dims, bases, molecule),
            (&mut *run.held, run.pool),
            (
                &mut t.rotated,
                &mut t.fit,
                &mut carved.pass,
                &mut carved.records,
            ),
            (c, m),
            nc,
            z.rdms,
            (metric, m1),
            z.kappa,
            (rotated_pass, rotated_fit),
        )?;
    }
    add_pieces(into, &t.h_rotated, n33);
    carved.connection.rotated(
        bases.0,
        &mut *run.held,
        (c, z.kappa),
        (part(&t.fock, 0, mm), part(&t.fock_k, 0, mm)),
        (z.rdms.0, z.rdms.1, 1.0),
        (&carved.h_sx, z.fock_x.0, z.fock_x.1),
        integrals,
        coordinates,
        pieces_of(&mut carved.pieces, n33),
    )?;
    add_pieces(into, &carved.pieces, n33);
    Ok(())
}
