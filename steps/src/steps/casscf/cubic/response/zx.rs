//! z^x at a state average's root (`docs/casscf_cubic.md`, "A state
//! average's root", eq. zx): `casscf_cubic_response`'s 3 n_atom more
//! columns of the block solve that gave λ^x, on the same operator and in
//! its batches ([`cp_columns`]), by [`response::solve`] over the inputs
//! `casscf_hessian_response` reads, each column's unreduced residual held
//! under `[casscf] response_tolerance` by the solve's stops. Its scratch
//! is [`cp_layout`]'s from the region's start, which the body's takes
//! after it ([`layout`]); z^x itself is the step's `Output`'s. At dynamic
//! weights (`docs/casscf_cubic.md`, "Dynamic weights") the solve is the
//! gradient's Woodbury step on Jᵀ at the converged weights, its
//! right-hand side eq. bdw's, and its g_s·λ^x and D_x a_s are the
//! `Output`'s too.

use std::marker::PhantomData;

use fb_ci::strings::StringSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, part};
use fb_core_gpu::flow::{Held, Step, View};
use fb_mcscf::cubic::response::{self, Response};
use fb_mcscf::df_hessian::{CpInputs, CpStacks, CpTenants, CpZ, cp_layout};
use fb_mcscf::zvector::Lambda;

use super::{Average, CasscfCubicResponseOutput, CasscfCubicResponseStep};
use crate::bus::{MainBus, Shared};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::response::CasscfResponseStep;
use crate::steps::casscf::hessian::response::CasscfHessianResponseStep;
use crate::steps::casscf::hessian::{atoms, corrections_off, cp_columns, own};
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::densities::Casscf;
use crate::steps::eri::EriStep;
use crate::steps::hessian::ORIGIN;
use crate::steps::hessian::df::DfHessian;
use crate::steps::selection::Space;
use crate::steps::{GPU0, aux_basis};

/// The solve's host ends past the step's own, pinned: b^x's three stacks
/// and the equal-weight block's ℍ^x and φ^x (zero at distinct weights),
/// then at an equal-weight block holding the root the body's ℍ^xy_Is
/// rows (`3 n_atom` squared a root), none for one root.
pub(super) struct Ends {
    b: [Span<f64>; 3],
    block: [Span<f64>; 3],
}

/// [`Ends`] carved, for one solve, its ℍ^x, φ^x and ℍ^xy (`block`) the
/// body's past it.
pub(super) struct Carved<'a> {
    b: [PinnedScratch<'a, f64>; 3],
    pub(super) block: [PinnedScratch<'a, f64>; 3],
}

impl Ends {
    /// The ends in `pinned` for `n3` columns of `(count, dim, theta)`
    /// orbital, CI and Θ rows a root's CI dimension apart, over `r` roots;
    /// empty but at a state average (`averaged`), ℍ^xy's but at a block
    /// (`block`).
    pub(super) fn new(
        pinned: &mut Layout,
        (n3, (count, dim, theta), r): (usize, (usize, usize, usize), usize),
        (averaged, block): (bool, bool),
    ) -> Self {
        let k = usize::from(averaged);
        let rows = usize::from(averaged && block) * n3;
        Self {
            b: [count, dim * r, theta].map(|l| pinned.span(k * n3 * l)),
            block: [k * r, k * r, rows].map(|l| pinned.span(n3 * r * l)),
        }
    }

    /// The ends carved from `scratch`.
    pub(super) fn carve<'a>(self, scratch: &'a Lease<'_>) -> Carved<'a> {
        Carved {
            b: self.b.map(|s| scratch.pinned(GPU0, s)),
            block: self.block.map(|s| scratch.pinned(GPU0, s)),
        }
    }
}

/// The solve's batch of columns: the Hessian's CP columns'.
pub(super) fn columns(shared: &Shared) -> usize {
    cp_columns(shared).unwrap_or(1)
}

/// The solve's scratch on gpu0 at `average`'s weights, fixed, in the
/// Hessian's batches and runs ([`cp_columns`], [`atoms`], [`own`]).
///
/// # Errors
/// [`cp_layout`]'s.
pub(super) fn layout(
    shared: &Shared,
    (space, sets): (&Space, &(StringSet, StringSet)),
    average: &Average,
) -> Result<CpTenants> {
    let dims = &shared.dims;
    let most = atoms(shared);
    let orbitals = (dims.n_ao, space.n_core, space.n_act);
    let at = (columns(shared), (most, own(shared, most)), dims.n_atom);
    let dynamic = average.dynamic.is_some();
    cp_layout(
        (&mut Layout::new(), &mut Layout::new()),
        &dims.eri,
        orbitals,
        sets,
        (&average.weights, dynamic),
        at,
    )
}

/// The host M¹, S^x, h^x and V^x the right-hand sides are built from.
type First<'a> = (&'a [f64], &'a [f64], &'a [f64], &'a [f64]);

/// `‖Σ_r (a_r − w_r) g_r‖`, `at` the weights a and `held` w, every root's
/// g_r in `gradients`, a root after another.
fn weights_residual(at: &[f64], held: &[f64], gradients: &[f64]) -> f64 {
    let count = gradients.len() / held.len();
    (0..count)
        .map(|i| {
            let roots = at.iter().zip(held).enumerate();
            let sum: f64 = roots
                .map(|(r, (a, w))| (a - w) * gradients[r * count + i])
                .sum();
            sum * sum
        })
        .sum::<f64>()
        .sqrt()
}

/// z^x into `out`'s columns, their products and unreduced residuals, at
/// `average`'s root, `first` the host's M¹, S^x, h^x and V^x the step
/// filled, `ends` the solve's own host ends, ℍ^x and φ^x left in them.
///
/// # Errors
/// [`response::solve`]'s, its unreduced residual's `Divergence` among
/// them, and [`super::no_z`]'s refusal of a plan with no z.
pub(super) fn solve(
    out: &mut CasscfCubicResponseOutput,
    view: &View<'_, MainBus, CasscfCubicResponseStep>,
    held: &mut Held<'_>,
    (average, (space, sets), scratch): (&Average, (&Space, &(StringSet, StringSet)), &Lease<'_>),
    (first, ends): (First<'_>, &mut Carved<'_>),
) -> Status {
    let shared = view.shared();
    let dims = &shared.dims;
    let t = layout(shared, (space, sets), average)?;
    let (casscf, h) = (view.read(CasscfStep), view.read(CoreHamiltonianStep));
    let (eri, stacks) = (
        view.read(EriStep),
        view.read(DfHessian::<Casscf>(PhantomData)),
    );
    let z = view.read_optional(CasscfResponseStep);
    let z = z
        .as_deref()
        .ok_or_else(|| super::no_z(<CasscfCubicResponseStep as Step<MainBus>>::NAME))?;
    let (z_o, z_c) = z.z();
    if let Some(weights) = average.dynamic {
        let [.., gradients] = z.roots();
        out.weights_residual = weights_residual(
            &weights.weights(casscf.energies()),
            &average.weights,
            gradients,
        );
    }
    let lambda = view.read(CasscfHessianResponseStep);
    let (l_o, l_c, l_t) = lambda.lambda();
    let [o, c, theta] = &mut out.zx;
    let lambda = [&l_o[..o.len()], &l_c[..c.len()], &l_t[..theta.len()]];
    let x = CpInputs {
        basis: &shared.basis,
        aux: aux_basis::<CasscfCubicResponseStep>(shared)?,
        dims: &dims.eri,
        manager: eri.fitted()?,
        e_nuc: shared.e_nuc,
        pool: shared.host_pool(),
        origin: ORIGIN,
        n_atom: dims.n_atom,
        orbitals: (dims.n_ao, space.n_core, space.n_act),
        sets,
        h: part(h.h(), 0, h.h().len()),
        c: part(casscf.c(), 0, casscf.c().len()),
        vectors: part(casscf.vectors(), 0, casscf.vectors().len()),
        energies: casscf.energies(),
        weights: &average.weights,
        one_hot: stacks.one_hot(),
        tolerance: shared.options::<CasscfStep>().response_tolerance,
        dynamic: average.dynamic,
        corrections: !corrections_off(),
        stacks: CpStacks {
            rhs: [stacks.rhs_orbital(), stacks.rhs_ci(), stacks.rhs_theta()],
            root_rhs: stacks.root_rhs(),
            hamiltonian: stacks.hamiltonian(),
            energy_x: stacks.energy_x(),
            z_g_x: stacks.z_g_x(),
        },
        z: Some(CpZ {
            z_o: part(z_o, 0, z_o.len()),
            z_c: part(z_c, 0, z_c.len()),
            theta: z.theta(),
            mix: z.mix(),
            roots: z.roots(),
        }),
    };
    let Carved {
        b: [b_o, b_c, b_t],
        block: [coupling, phi, _],
    } = ends;
    let mut into = Response {
        b: [&mut b_o[..], &mut b_c[..], &mut b_t[..]],
        zx: Lambda {
            orbital: o,
            ci: c,
            theta,
            products: &mut out.zx_products,
            residuals: &mut out.zx_residuals,
        },
        coupling: &mut coupling[..],
        phi: &mut phi[..],
        g_lambda: &mut out.g_lambda,
        moved: &mut out.moved,
    };
    let (m1, s_x, h_x, v_x) = first;
    let fill = |(to_m1, to_s, to_h, to_v): (&mut [f64], &mut [f64], &mut [f64], &mut [f64])| {
        to_m1.copy_from_slice(m1);
        to_s.copy_from_slice(s_x);
        to_h.copy_from_slice(h_x);
        to_v.copy_from_slice(v_x);
    };
    response::solve(
        x,
        (lambda, columns(shared)),
        held,
        (t, scratch),
        fill,
        &mut into,
    )?;
    Ok(())
}
