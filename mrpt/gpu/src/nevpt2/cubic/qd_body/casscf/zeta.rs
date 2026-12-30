//! Adds ζ's third share of a QD state's body's CASSCF side, [`zeta_third`]'s
//! (`docs/nevpt2_cubic.md`, "A QD state").

use contracts::debug_requires;
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::Status;
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_mcscf::derivative;
use fb_mcscf::df_cubic::K2Inputs;
use fb_mcscf::exy::Connection;
use fb_mcscf::hessian_explicit::Pieces;
use fb_mcscf::zeta_terms::Polarized;

use super::Tenants;

/// Adds ζ's third share onto `into`.
///
/// It is T = Σ ζ_sr ⟨c_s|H|c_r⟩'s third path derivative less what
/// `df_cubic`'s k = 3 at the Lagrangian's relaxed density takes of it (the
/// skeleton step's, as E_ρ's), its moved term here, added onto `into`, `(3
/// n_atom)³` at `(A n + B) n + C`: [`third::Tenants::lower`] after
/// [`zeta_terms::Tenants::lxy`] at `zeta`, the Lagrangian's, a value a
/// pair r < s in ζ's layout and zero at a rotating pair, along the CP
/// columns at every pair's rotation, `average.lambda`. ζ is not turned:
/// T's κ_oo rows are `koo_rows`' through the Lagrangian's X_N. It runs on
/// `tenants` as [`casscf`] leaves them, at `average` and `sets` as
/// [`casscf`] takes them, and at a ζ of zeros it runs nothing.
///
/// # Errors
/// [`zeta_terms::Tenants::lxy`]'s and [`third::Tenants::lower`]'s.
///
/// # Panics
/// As [`zeta_terms::Tenants::lxy`]'s and [`third::Tenants::lower`]'s.
#[debug_requires(
    eq!(average.point.weights, &tenants.shape.weights[..])
        && eq!(average.lambda.len(), tenants.shape.n * tenants.shape.every),
    "the average is the layout's, its columns at every pair's rotation"
)]
#[debug_requires(
    eq!(
        zeta.len(),
        tenants.shape.weights.len() * (tenants.shape.weights.len() - 1) / 2
    ) && eq!(into.len(), tenants.shape.n.pow(3)),
    "ζ a value a pair, and into (3 n_atom)³"
)]
#[track_caller]
pub fn zeta_third(
    manager: &EriManager,
    dims: &EriDims,
    held: &mut Held<'_>,
    (tenants, sets): (
        &mut Tenants<'_>,
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    ),
    average: &K2Inputs<'_>,
    zeta: &[f64],
    into: &mut [f64],
) -> Status {
    if zeta.iter().all(|&z| z == 0.0) {
        return Ok(());
    }
    let Tenants {
        sigma,
        explicit,
        walk,
        op,
        connection,
        zeta: share,
        polarized,
        pieces,
        third,
        moved,
        along,
        turned,
        triple,
        shape,
        ..
    } = tenants;
    let n = shape.n;
    let (nn, n2, q) = (n * n, dims.n_ao * dims.n_ao, dims.n_aux);
    let [gamma, gamma2, fock, orbital, ci, hamiltonian] = &mut *polarized;
    let mut halves = Polarized {
        gamma,
        gamma2,
        stacks: derivative::Stacks {
            fock,
            rhs_orbital: orbital,
            rhs_ci: ci,
            rhs_theta: &mut [],
            hamiltonian,
        },
    };
    let (second, rest) = pieces.split_at_mut(nn);
    let (fock_x, rest) = rest.split_at_mut(nn);
    let (twice, rest) = rest.split_at_mut(nn);
    let (density, rest) = rest.split_at_mut(n2);
    let (weight, rest) = rest.split_at_mut(n2);
    let (three_center, rest) = rest.split_at_mut(nn);
    let (cross_coulomb, rest) = rest.split_at_mut(nn);
    let (cross_exchange, rest) = rest.split_at_mut(nn);
    let (cross_active, w_pq) = rest.split_at_mut(nn);
    let (s_x, h_x) = average.first;
    #[expect(clippy::disallowed_macros, reason = "∂²T/∂R∂R, which the share leaves")]
    let mut skeleton = vec![0.0; nn];
    share.lxy(
        manager,
        (dims, average.basis),
        held,
        (&mut *walk, &mut *sigma, sets),
        (&mut *connection, &mut *explicit),
        (s_x, h_x, average.charges),
        average.fit,
        average.point,
        average.active,
        zeta,
        (
            &mut halves,
            (
                Connection {
                    second,
                    fock: fock_x,
                    twice,
                    density,
                    weight,
                },
                Pieces {
                    three_center,
                    cross_coulomb,
                    cross_exchange,
                    cross_active,
                    w: &mut w_pq[..q * q],
                },
            ),
        ),
        &mut skeleton,
    )?;
    third.lower(
        share,
        manager,
        (dims, average.basis),
        held,
        (walk, sigma, sets, op),
        (explicit, connection),
        (moved, along, turned, triple),
        (s_x, h_x, average.charges),
        average.fit,
        (average.point, average.active),
        zeta,
        &average.lambda[..n * shape.every],
        into,
    )
}
