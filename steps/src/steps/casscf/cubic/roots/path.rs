//! `casscf_cubic_roots`' per-root scalars (`docs/casscf_cubic.md`,
//! "Dynamic weights"; `fb_mcscf::df_hessian::path`): root s's E_xy
//! without z from its state-specific body's D, W, W_PQ and pieces, which
//! the root's k = 3 has read; then `df_hessian` at e_s with the mix's z,
//! over every root's CI vector and laid at the converged weights' pairs,
//! its E_xy with z and its stacks; then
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
use crate::{
    CasscfCubicResponseOutput, CasscfHessianResponseOutput, CasscfOutput, CasscfResponseOutput,
    HessianShellOutput,
};

/// What a root's path reads off the bus.
pub(super) struct Reads<'a> {
    pub(super) casscf: &'a CasscfOutput,
    pub(super) z: &'a CasscfResponseOutput,
    pub(super) cp: &'a CasscfHessianResponseOutput,
    pub(super) cubic: &'a CasscfCubicResponseOutput,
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

/// E_xy of one body's D, W, W_PQ and pieces into `into`, `3 n_atom`
/// squared, symmetrized, over the host terms' scratch `host` and a zero
/// `response`.
fn explicit(
    shared: &Shared,
    aux: &fb_basis::BasisSet,
    (densities, w_pq, pieces): (&[f64], &[f64], &[f64]),
    (host, response): (&mut [f64], &[f64]),
    into: &mut [f64],
) {
    let (n, n3) = (shared.dims.n_ao, 3 * shared.dims.n_atom);
    let x2 = n3 * n3;
    {
        let mut parts = host.chunks_exact_mut(x2);
        let terms = std::array::from_fn(|_| parts.next().unwrap_or_default());
        let (d, w) = densities.split_at(n * n);
        whole_terms(
            (&shared.basis, aux, &shared.molecule),
            shared.host_pool(),
            (d, w),
            &[w_pq],
            terms,
        );
    }
    let mut parts = host.chunks_exact(x2);
    let host = std::array::from_fn(|_| parts.next().unwrap_or_default());
    let mut parts = pieces.chunks_exact(x2);
    let pieces = std::array::from_fn(|_| parts.next().unwrap_or_default());
    let _ = total(n3, host, pieces, (response, &[]), into, None);
}

/// Root `s`'s D_xy E_s, a_{s,xy} and a_{s,x} into `[de_xy, a_xy, a_x]`
/// (`path_hessian`'s layouts) at `average`: E_xy without z from the
/// state-specific body's `(densities, w_pq, pieces)` in the step's carry,
/// which this body then overwrites, with `fock` and the field's
/// connection; then the body at e_s with z, `root_path` and
/// `path_hessian`.
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "a root's two passes and its sum, each its inputs off the bus"
)]
pub(super) fn root(
    shared: &Shared,
    held: &mut Held<'_>,
    (spans, scratch): ((BodySpans, CpTenants), &Lease<'_>),
    (carry, own): (&mut Host<'_>, (&mut [f64], &mut [f64])),
    (densities, w_pq, pieces): (&mut [f64], &mut [f64], &mut [f64]),
    reads: &Reads<'_>,
    common: &Common<'_>,
    (average, space, sets, s, most): (&Average, &Space, &Sets, usize, usize),
    into: [&mut [f64]; 3],
) -> Status {
    let dims = &shared.dims;
    let (n, n_atom) = (dims.n_ao, dims.n_atom);
    let (r, n3) = (average.weights.len(), 3 * n_atom);
    let (count, dim) = (
        reads.z.roots()[3].len() / r,
        sets.0.count() * sets.1.count(),
    );
    let Host {
        rhs: [rhs_o, rhs_c, rhs_t],
        root_rhs: [root_o, root_c, root_t],
        hamiltonian,
        z_g_x,
        energy_x,
        host,
        explicit: [e0, ez, response],
        terms: [g, lxl, third, square],
        y,
        zx_g,
    } = carry;
    response.fill(0.0);
    explicit(
        shared,
        common.aux,
        (densities, w_pq, pieces),
        (host, response),
        e0,
    );
    let (fock, field_connection) = own;
    let mut one_hot = [0.0; super::MOST_ROOTS];
    one_hot[s] = 1.0;
    let one_hot = &one_hot[..r];
    let (body_spans, cp) = spans;
    {
        let _body = fb_core_gpu::scope!(info, "path body");
        let input = BodyInputs {
            basis: (&shared.basis, common.aux),
            molecule: &shared.molecule,
            space: (space.n_core, space.n_act),
            sets,
            most,
            h_c: common.h_c,
            roots: (
                part(reads.casscf.vectors(), 0, dim * r),
                one_hot,
                reads.casscf.energies(),
            ),
            e_nuc: shared.e_nuc,
            origin: ORIGIN,
            metric: common.metric,
            one_hot,
            dynamic: false,
            z: Some(ResponseZ {
                device: reads.z.z(),
                theta: reads.z.theta(),
            }),
            mix: None,
        };
        let out = BodyOut {
            stacks: HessianStacks {
                fock,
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
                field_connection,
            },
            terms: pieces,
            w_pq,
            densities,
            store: (&mut [], &mut []),
        };
        df_hessian::body(
            common.manager,
            (&dims.eri, n_atom),
            held,
            (body_spans, scratch),
            (shared.host_pool(), common.first),
            &input,
            out,
        )?;
    }
    explicit(
        shared,
        common.aux,
        (densities, w_pq, pieces),
        (host, response),
        ez,
    );
    let _path = fb_core_gpu::scope!(info, "path");
    // Y = [Λ, Z^x], λ^x's coordinates' columns then z^x's.
    let theta = average.slots();
    let (l_o, l_c, l_t) = reads.cp.lambda();
    let [zx_o, zx_c, zx_t] = reads.cubic.zx();
    for (to, (l, zx, len)) in
        y.iter_mut()
            .zip([(l_o, zx_o, count), (l_c, zx_c, dim * r), (l_t, zx_t, theta)])
    {
        let (lambda, rest) = to.split_at_mut(n3 * len);
        lambda.copy_from_slice(&l[..n3 * len]);
        rest.copy_from_slice(&zx[..n3 * len]);
    }
    let (z_o, z_c) = reads.z.z();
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
        one_hot,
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
            theta: reads.z.theta(),
            mix: reads.z.mix(),
            roots: reads.z.roots(),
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
    )?;
    // z^x·g_s, then the sum.
    let g_s = &reads.z.roots()[3][s * count..][..count];
    for (x, to) in zx_g.iter_mut().enumerate() {
        *to = (zx_o[x * count..][..count].iter().zip(g_s))
            .map(|(a, b)| a * b)
            .sum();
    }
    path_hessian(
        s,
        (e0, ez),
        [g, lxl, third, square],
        (reads.cubic.moved(), zx_g),
        into,
    );
    Ok(())
}

/// Every root's D_x E_s = E_s^(x) + V_nn^x + g_s·λ^x into `de_x` and
/// a_s = z·g_s into `a`, `de_x` at `s + R x` as `energy_x` (`DfHessian`'s
/// at dynamic weights) and `g_lambda` (`casscf_cubic_response`'s), z the
/// mix's, Σ_r v_r z_r over the roots' solves.
pub(super) fn first_order(
    reads: &Reads<'_>,
    (energy_x, g_lambda): (&[f64], &[f64]),
    (de_x, a): (&mut [f64], &mut [f64]),
) {
    for (to, (e, b)) in de_x.iter_mut().zip(energy_x.iter().zip(g_lambda)) {
        *to = e + b;
    }
    let r = a.len();
    let [z_r, _, _, g] = reads.z.roots();
    let count = g.len() / r.max(1);
    let v = reads.z.mix();
    for (s, to) in a.iter_mut().enumerate() {
        let g_s = &g[s * count..][..count];
        *to = (0..r)
            .map(|q| {
                let z_q = &z_r[q * count..][..count];
                v[q] * z_q.iter().zip(g_s).map(|(z, g)| z * g).sum::<f64>()
            })
            .sum();
    }
}
