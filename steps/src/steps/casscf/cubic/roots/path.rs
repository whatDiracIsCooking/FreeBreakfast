//! `casscf_cubic_roots`' per-root scalars (`docs/casscf_cubic.md`,
//! "Dynamic weights"; `fb_mcscf::df_hessian::path`): root s's E_xy
//! without z from its state-specific body's D, W, W_PQ and pieces, which
//! the root's k = 3 has read; then `df_hessian` at e_s with z
//! ([`Multipliers`]), over every root's CI vector and laid at the
//! converged weights' pairs, its E_xy with z and its stacks; then
//! [`root_path`](fb_mcscf::df_hessian::root_path) over Y = [Λ, Z^x] and
//! [`path_hessian`](fb_mcscf::df_hessian::path_hessian) on the host. Each
//! root's body and CP tenants lie past its other passes', since a lease
//! carves a byte once; the host ends here are one root's, reused by the
//! next.

use fb_core::error_handling::Status;
use fb_core_gpu::budget::Lease;
use fb_core_gpu::device::part;
use fb_core_gpu::flow::Held;
use fb_integrals_host::df_hessian::whole_terms;
use fb_mcscf::df_hessian::{
    self, BodyInputs, BodyOut, BodySpans, CpInputs, CpStacks, CpTenants, CpZ, HessianStacks,
    ResponseZ, path_hessian, root_path, total,
};

use super::super::Average;
use super::spans::{Host, Sets};
use crate::bus::Shared;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::hessian::every_first;
use crate::steps::hessian::ORIGIN;
use crate::steps::selection::Space;
use crate::{CasscfHessianResponseOutput, CasscfOutput, HessianShellOutput};

mod multipliers;
pub(super) use multipliers::Multipliers;

/// What a root's path reads off the bus.
pub(super) struct Reads<'a> {
    pub(super) casscf: &'a CasscfOutput,
    pub(super) z: Multipliers<'a>,
    pub(super) cp: &'a CasscfHessianResponseOutput,
    pub(super) store: &'a HessianShellOutput,
}

/// The `df_hessian` body's inputs a root shares with the step's other
/// body: the bases, h and C on gpu0, the metric on gpu0, the manager and
/// the host pool's first derivatives.
pub(super) struct Common<'a> {
    pub(super) aux: &'a fb_basis::BasisSet,
    pub(super) h_c: (
        fb_core_gpu::device::Part<'a, f64>,
        fb_core_gpu::device::Part<'a, f64>,
    ),
    pub(super) metric: fb_core_gpu::device::Part<'a, f64>,
    pub(super) manager: &'a fb_integrals::df_eri::EriManager,
    pub(super) first: &'a dyn df_hessian::FirstDerivatives,
}

/// The root a path is at: root `s` and its `one_hot` weights at `average`
/// over `space` and its strings `sets`, what it reads off the bus and
/// shares with the step's other body, and the body's widest batch `most`.
pub(super) struct Root<'a> {
    pub(super) shared: &'a Shared,
    pub(super) reads: &'a Reads<'a>,
    pub(super) common: &'a Common<'a>,
    pub(super) average: &'a Average,
    pub(super) space: &'a Space,
    pub(super) sets: &'a Sets,
    pub(super) s: usize,
    pub(super) one_hot: &'a [f64],
    pub(super) most: usize,
}

/// A root's path's tenants of the step's lease: its body's and its CP's.
pub(super) struct Tenants<'a, 'l> {
    pub(super) body: BodySpans,
    pub(super) cp: CpTenants,
    pub(super) scratch: &'a Lease<'l>,
}

/// The step's carry a root's path reads and overwrites: the path's host
/// ends, the body's Fock stack and field connection, and the
/// state-specific body's D and W, W_PQ and pieces.
pub(super) struct Carry<'a, 'l> {
    pub(super) host: &'a mut Host<'l>,
    pub(super) fock: &'a mut [f64],
    pub(super) field_connection: &'a mut [f64],
    pub(super) densities: &'a mut [f64],
    pub(super) w_pq: &'a mut [f64],
    pub(super) pieces: &'a mut [f64],
}

/// E_xy of the body's D, W, W_PQ and pieces in `carry`, `3 n_atom`
/// squared, symmetrized, over the host terms' scratch and a zero
/// response: into the carry's E_xy with z where `with_z`, else the one
/// without.
fn explicit(at: &Root<'_>, carry: &mut Carry<'_, '_>, with_z: bool) {
    let (shared, aux) = (at.shared, at.common.aux);
    let Host {
        host,
        explicit: [e0, ez, response],
        ..
    } = &mut *carry.host;
    let into = if with_z { ez } else { e0 };
    let (n, n3) = (shared.dims.n_ao, 3 * shared.dims.n_atom);
    let x2 = n3 * n3;
    {
        let mut parts = host.chunks_exact_mut(x2);
        let terms = std::array::from_fn(|_| parts.next().unwrap_or_default());
        let (d, w) = carry.densities.split_at(n * n);
        whole_terms(
            (&shared.basis, aux, &shared.molecule),
            shared.host_pool(),
            (d, w),
            &[&*carry.w_pq],
            terms,
        );
    }
    let mut parts = host.chunks_exact(x2);
    let host = std::array::from_fn(|_| parts.next().unwrap_or_default());
    let mut parts = carry.pieces.chunks_exact(x2);
    let pieces = std::array::from_fn(|_| parts.next().unwrap_or_default());
    let _ = total(n3, host, pieces, (&response[..], &[]), into, None);
}

/// Root `s`'s D_xy E_s, a_{s,xy} and a_{s,x} into `[de_xy, a_xy, a_x]`
/// (`path_hessian`'s layouts) at `at`'s average: E_xy without z from the
/// state-specific body's D, W, W_PQ and pieces in the step's `carry`,
/// which this body then overwrites, with its Fock stack and the field's
/// connection; then the body at e_s with z ([`body`]), `root_path`
/// ([`path`]) and `path_hessian`.
pub(super) fn root(
    at: &Root<'_>,
    held: &mut Held<'_>,
    tenants: Tenants<'_, '_>,
    mut carry: Carry<'_, '_>,
    into: [&mut [f64]; 3],
) -> Status {
    let (reads, s) = (at.reads, at.s);
    let count = reads.z.roots[3].len() / at.average.weights.len();
    carry.host.explicit[2].fill(0.0);
    explicit(at, &mut carry, false);
    body(at, held, tenants.body, tenants.scratch, &mut carry)?;
    explicit(at, &mut carry, true);
    let _path = fb_core_gpu::scope!(info, "path");
    path(at, held, tenants.cp, tenants.scratch, &mut carry)?;
    let Host {
        explicit: [e0, ez, _],
        terms: [g, lxl, third, square],
        zx_g,
        ..
    } = &mut *carry.host;
    // z^x·g_s, then the sum.
    let g_s = &reads.z.roots[3][s * count..][..count];
    for (x, to) in zx_g.iter_mut().enumerate() {
        *to = reads.z.zx.map_or(0.0, |[zx_o, _, _]| {
            (zx_o[x * count..][..count].iter().zip(g_s))
                .map(|(a, b)| a * b)
                .sum()
        });
    }
    path_hessian(
        s,
        (e0, ez),
        [g, lxl, third, square],
        (reads.z.moved, zx_g),
        into,
    );
    Ok(())
}

/// The `df_hessian` body at e_s with z over every root's CI vector, its
/// stacks, D and W, W_PQ and pieces into `carry`'s; its scope `path
/// body`.
fn body(
    at: &Root<'_>,
    held: &mut Held<'_>,
    spans: BodySpans,
    scratch: &Lease<'_>,
    carry: &mut Carry<'_, '_>,
) -> Status {
    let (shared, reads, common) = (at.shared, at.reads, at.common);
    let dims = &shared.dims;
    let r = at.average.weights.len();
    let dim = at.sets.0.count() * at.sets.1.count();
    let Host {
        rhs: [rhs_o, rhs_c, rhs_t],
        root_rhs: [root_o, root_c, root_t],
        hamiltonian,
        z_g_x,
        energy_x,
        ..
    } = &mut *carry.host;
    let _body = fb_core_gpu::scope!(info, "path body");
    let input = BodyInputs {
        basis: (&shared.basis, common.aux),
        molecule: &shared.molecule,
        space: (at.space.n_core, at.space.n_act),
        sets: at.sets,
        most: at.most,
        h_c: common.h_c,
        roots: (
            part(reads.casscf.vectors(), 0, dim * r),
            at.one_hot,
            reads.casscf.energies(),
        ),
        e_nuc: shared.e_nuc,
        origin: ORIGIN,
        metric: common.metric,
        one_hot: at.one_hot,
        dynamic: false,
        z: Some(ResponseZ {
            device: reads.z.z,
            theta: reads.z.theta,
        }),
        mix: None,
    };
    let out = BodyOut {
        stacks: HessianStacks {
            fock: &mut *carry.fock,
            rhs_orbital: rhs_o,
            rhs_ci: rhs_c,
            rhs_theta: rhs_t,
            hamiltonian,
            root_rhs: [root_o, root_c, root_t],
            roots: [&mut [], &mut [], &mut [], &mut []],
            n_roots: r,
            walked: false,
            z_g_x,
            energy_x,
            field_connection: &mut *carry.field_connection,
        },
        terms: &mut *carry.pieces,
        w_pq: &mut *carry.w_pq,
        densities: &mut *carry.densities,
        store: (&mut [], &mut []),
    };
    df_hessian::body(
        common.manager,
        (&dims.eri, dims.n_atom),
        held,
        (spans, scratch),
        (shared.host_pool(), common.first),
        &input,
        out,
    )
}

/// `root_path` over Y = [Λ, Z^x] at the body's stacks in `carry`, its
/// four terms into the carry's.
fn path(
    at: &Root<'_>,
    held: &mut Held<'_>,
    cp: CpTenants,
    scratch: &Lease<'_>,
    carry: &mut Carry<'_, '_>,
) -> Status {
    let (shared, reads, common) = (at.shared, at.reads, at.common);
    let (average, space, sets) = (at.average, at.space, at.sets);
    let dims = &shared.dims;
    let (n, n_atom) = (dims.n_ao, dims.n_atom);
    let (r, n3) = (average.weights.len(), 3 * n_atom);
    let (count, dim) = (reads.z.roots[3].len() / r, sets.0.count() * sets.1.count());
    let Host {
        rhs: [rhs_o, rhs_c, rhs_t],
        root_rhs: [root_o, root_c, root_t],
        hamiltonian,
        z_g_x,
        energy_x,
        terms: [g, lxl, third, square],
        y,
        ..
    } = &mut *carry.host;
    // Y = [Λ, Z^x], λ^x's coordinates' columns then z^x's, zero at z^x = 0.
    let theta = average.slots();
    let (l_o, l_c, l_t) = reads.cp.lambda();
    let zx = reads.z.zx;
    for (k, (to, (l, len))) in (y.iter_mut())
        .zip([(l_o, count), (l_c, dim * r), (l_t, theta)])
        .enumerate()
    {
        let (lambda, rest) = to.split_at_mut(n3 * len);
        lambda.copy_from_slice(&l[..n3 * len]);
        match zx {
            Some(zx) => rest.copy_from_slice(&zx[k][..n3 * len]),
            None => rest.fill(0.0),
        }
    }
    let (z_o, z_c) = reads.z.z;
    let options = shared.options::<CasscfStep>();
    let x = CpInputs {
        basis: &shared.basis,
        aux: common.aux,
        dims: &dims.eri,
        manager: common.manager,
        e_nuc: shared.e_nuc,
        pool: shared.host_pool(),
        origin: ORIGIN,
        n_atom,
        orbitals: (n, space.n_core, space.n_act),
        sets,
        h: common.h_c.0,
        c: common.h_c.1,
        vectors: part(reads.casscf.vectors(), 0, dim * r),
        energies: reads.casscf.energies(),
        weights: &average.weights,
        one_hot: at.one_hot,
        tolerance: options.response_tolerance,
        dynamic: None,
        corrections: false,
        stacks: CpStacks {
            rhs: [rhs_o, rhs_c, rhs_t],
            root_rhs: [root_o, root_c, root_t],
            hamiltonian,
            energy_x,
            z_g_x,
        },
        z: Some(CpZ {
            z_o: part(z_o, 0, count),
            z_c: part(z_c, 0, dim * r),
            theta: reads.z.theta,
            mix: reads.z.mix,
            roots: reads.z.roots,
        }),
    };
    let first = |to: (&mut [f64], &mut [f64], &mut [f64], &mut [f64])| {
        every_first(shared, common.aux, reads.store, to);
    };
    root_path(
        x,
        held,
        (cp, scratch),
        first,
        [&y[0], &y[1], &y[2]],
        [&mut *g, &mut *lxl, &mut *third, &mut *square],
    )
}

/// Every root's D_x E_s = E_s^(x) + V_nn^x + g_s·λ^x into `de_x`, at
/// `s + R x`, `energy_x` `DfHessian`'s at dynamic weights, and a_s = z·g_s
/// into `a`: the Lagrangian's where it holds it, else z the mix's,
/// Σ_r v_r z_r over the roots' solves.
pub(super) fn first_order(reads: &Reads<'_>, energy_x: &[f64], de_x: &mut [f64], a: &mut [f64]) {
    let z = &reads.z;
    for (to, (e, b)) in de_x.iter_mut().zip(energy_x.iter().zip(z.g_lambda)) {
        *to = e + b;
    }
    if let Some(from) = z.a {
        a.copy_from_slice(from);
        return;
    }
    let r = a.len();
    let [z_r, _, _, g] = z.roots;
    let count = g.len() / r.max(1);
    for (s, to) in a.iter_mut().enumerate() {
        let g_s = &g[s * count..][..count];
        *to = (0..r)
            .map(|q| {
                let z_q = &z_r[q * count..][..count];
                z.mix[q] * z_q.iter().zip(g_s).map(|(z, g)| z * g).sum::<f64>()
            })
            .sum();
    }
}
