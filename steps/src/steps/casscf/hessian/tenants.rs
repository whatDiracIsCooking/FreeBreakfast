//! `DfHessian<Casscf>`'s run of atoms ([`atoms`]) and L_xλ's beside it
//! ([`own`]), the weights its scratch is laid out at ([`layout_weights`]),
//! a run's h^x ([`core_first`]) and its calls' least of the ERI buffer
//! ([`hessian_least`]), and `[hessian]`'s refusals beside `[casscf]` and
//! `[nevpt2]` ([`refused`], [`nevpt2_refused`]), in a module of their own
//! beside the steps, which would pass their length's cap with them; its
//! scratch is [`BodySpans`]' ([`body_spans`]).

use std::ops::Range;

use fb_basis::BasisSet;
use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result};
use fb_integrals::df_eri::{DEFAULT_MEM_PER_GPU, EriManager};
use fb_integrals_host::df_metric_hessian::metric_first_gather;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::{PointCharge, point_charges};
use fb_mcscf::df_hessian::{BodySpans, cp_layout};
use fb_mcscf::solve::resolved;
use fb_mcscf::{derivative, exy, hessian_explicit};

use crate::bus::{Config, Shared};
use crate::steps::casci::CasciStep;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::space_of;
use crate::steps::densities::Scf;
use crate::steps::eri::EriStep;
use crate::steps::gradient::sum::Gradient;
use crate::steps::hessian::HessianTable;
use crate::steps::hessian_shell::{HessianShellOutput, holds_first_derivatives};
use crate::steps::selection::Space;
use crate::{Contraction::Sc, Nevpt2Step};

/// `DfHessian<Casscf>`'s scratch on gpu0 at a run of `most` atoms, the
/// space and its strings `(space, sets)` and the [`layout_weights`]: the
/// body's [`BodySpans`], and beside a QD `[nevpt2]` ([`super::beside_qd`])
/// ζ's shares' tenants past them ([`BodySpans::with_zeta`]), for
/// `mem_budget`, the body and [`atoms`] alike.
///
/// # Errors
/// [`BodySpans::new`]'s and [`BodySpans::with_zeta`]'s.
pub(super) fn body_spans(
    shared: &Shared,
    (space, sets): (&Space, &(StringSet, StringSet)),
    most: usize,
    (weights, dynamic): (&[f64], bool),
) -> Result<BodySpans> {
    let dims = &shared.dims;
    let (nc, a) = (space.n_core, space.n_act);
    let spans = BodySpans::new(
        (&dims.eri, dims.n_atom),
        (nc, a),
        sets,
        most,
        (weights, dynamic),
    )?;
    if !super::beside_qd(&shared.config) {
        return Ok(spans);
    }
    let dim = sets.0.count() * sets.1.count();
    spans.with_zeta(
        (&dims.eri, dims.n_atom),
        (nc, a),
        (dim, weights.len()),
        most,
    )
}

/// The weights [`BodySpans`] are laid out at, from `[casscf]`'s: the resolved
/// fixed ones, or with `dynamic_weights_beta` distinct ones, `2 (r + 1) /
/// (R (R + 1))` for root r, at which every pair rotates as it does at the
/// converged dynamic weights, which `mem_budget` does not know.
///
/// # Errors
/// [`resolved`]'s.
pub(super) fn layout_weights(shared: &Shared) -> Result<(Vec<f64>, bool)> {
    let casscf = shared.options::<CasscfStep>();
    let Some(_) = casscf.dynamic_weights_beta.filter(|_| casscf.nroots > 1) else {
        return Ok((resolved(&casscf.weights, casscf.nroots, None)?, false));
    };
    let r = casscf.nroots;
    #[allow(clippy::cast_precision_loss, reason = "a root count")]
    let weight = |s: usize| (2 * (s + 1)) as f64 / (r * (r + 1)) as f64;
    Ok(((0..r).map(weight).collect(), true))
}

/// The derivative J/K's least of the ERI buffer at a run of `s` atoms:
/// the active density's two factors, L and R, a column each.
fn run_least(shared: &Shared, aux: &BasisSet, s: usize) -> (usize, usize) {
    EriManager::jk_derivative_least(&shared.dims.eri, aux, 2, s)
}

/// The atoms a run of [`derivative::Tenants::run`] takes: the widest `s`
/// whose derivative J/K run is within `[eri] mem_per_gpu` (unset, the
/// manager's default), device and pinned, its stacks' `3 s n_mo²` a 32-bit
/// extent; at a state average also the widest whose [`BodySpans`] at `s` are
/// within it, and `casscf_hessian_response`'s ([`cp_layout`]) at one CP
/// column and L_xλ's least run, one atom ([`own`] fits it after); 1 when
/// none is, the least, which the step demands of the `eri` step and the
/// device cap then accepts or refuses. The widest is the fastest: the
/// derivative J/K walks the aux atoms once a run.
pub(super) fn atoms(shared: &Shared) -> usize {
    let Some(aux) = shared.aux.as_ref() else {
        return 1;
    };
    let dims = &shared.dims;
    let limit = (shared.options::<EriStep>().mem_per_gpu).unwrap_or(DEFAULT_MEM_PER_GPU);
    let averaged = shared.options::<CasscfStep>().nroots > 1;
    let n = dims.n_ao;
    let admissible: Vec<usize> = (1..=dims.n_atom)
        .filter(|&s| i32::try_from(3 * s * n * n).is_ok())
        .collect();
    let at = (averaged)
        .then(|| space_of(shared).ok().zip(layout_weights(shared).ok()))
        .flatten();
    fb_core_gpu::budget::widest(&admissible, (limit, limit), |s| {
        let (device, pinned) = run_least(shared, aux, s);
        let Some(((space, sets), (weights, dynamic))) = &at else {
            return (device, pinned);
        };
        let at_s = body_spans(shared, (space, sets), s, (weights, *dynamic)).map(|t| t.bytes());
        let orbitals = (dims.n_ao, space.n_core, space.n_act);
        let cp = cp_layout(
            &dims.eri,
            orbitals,
            sets,
            (weights, *dynamic),
            (1, (s, 1), dims.n_atom),
        )
        .map(|t| (t.device.bytes(), t.pinned.bytes()));
        match (at_s, cp) {
            (Ok(df), Ok(cp)) => (device.max(df.0).max(cp.0), pinned.max(df.1).max(cp.1)),
            _ => (usize::MAX, usize::MAX),
        }
    })
    .unwrap_or(1)
}

/// The atoms a run of L_xλ takes at a state average beside the
/// derivative's runs of `most` ([`atoms`]): the widest `own` up to `most`
/// whose `casscf_hessian_response` ([`cp_layout`]) at one CP column is
/// within `[eri] mem_per_gpu`, `sa_terms`' `3 own n_aux n_mo²`, the
/// largest of it, a 32-bit extent; 1 when none is. One root has no L_xλ,
/// and takes `most`.
pub(super) fn own(shared: &Shared, most: usize) -> usize {
    let casscf = shared.options::<CasscfStep>();
    let (Ok((space, sets)), Ok((weights, dynamic))) = (space_of(shared), layout_weights(shared))
    else {
        return most;
    };
    if casscf.nroots < 2 {
        return most;
    }
    let dims = &shared.dims;
    let limit = (shared.options::<EriStep>().mem_per_gpu).unwrap_or(DEFAULT_MEM_PER_GPU);
    let (n, q) = (dims.n_ao, dims.eri.n_aux);
    let admissible: Vec<usize> = (1..=most)
        .filter(|&own| i32::try_from(3 * own * q * n * n).is_ok())
        .collect();
    let orbitals = (n, space.n_core, space.n_act);
    fb_core_gpu::budget::widest(&admissible, (limit, limit), |own| {
        cp_layout(
            &dims.eri,
            orbitals,
            &sets,
            (&weights, dynamic),
            (1, (most, own), dims.n_atom),
        )
        .map_or((usize::MAX, usize::MAX), |t| {
            (t.device.bytes(), t.pinned.bytes())
        })
    })
    .unwrap_or(1)
}

/// The step's calls' least of the ERI buffer over `gpus` GPUs, device and
/// pinned bytes: the active-space integrals'
/// ([`EriManager::active_space_least`]), the Fock's pass of two densities
/// over the occupied orbitals ([`EriManager::jk_least`]), the derivative's
/// at a run of one atom ([`derivative::least`]) and its J/K at the run
/// [`atoms`] takes, the explicit pass's and cross terms'
/// ([`hessian_explicit::least`]), at a state average's root the rotated
/// pass's ([`hessian_explicit::rotated_least`], the Lagrangian gradient's
/// `(n_occ, n_mo)` among them), and the connection's transform
/// ([`exy::least`]). None before setup's refusals of the space or a
/// missing aux set.
pub(super) fn hessian_least(shared: &Shared, gpus: usize) -> Option<(usize, usize)> {
    let (Ok((space, _)), Some(aux)) = (space_of(shared), &shared.aux) else {
        return None;
    };
    let (eri, d) = (shared.options::<EriStep>(), &shared.dims.eri);
    let (nc, a) = (space.n_core, space.n_act);
    let calls = [
        EriManager::active_space_least(d, (d.n_ao, a), eri.ring),
        EriManager::jk_least(d, (Some(nc + a), 1), (2, eri.ring)),
        derivative::least(d, aux, (d.n_ao, nc, a)),
        run_least(shared, aux, atoms(shared)),
        hessian_explicit::least(d, aux, (nc, a), gpus),
        exy::least(d, d.n_ao),
        if shared.options::<CasscfStep>().nroots > 1 {
            hessian_explicit::rotated_least(d, aux, (d.n_ao, nc, a), gpus)
        } else {
            (0, 0)
        },
    ];
    Some((calls.into_iter()).fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1))))
}

/// h^x = T^x + V^x of the run `atoms` into `hx`, through `vx`, each `3 s
/// n_ao²`: gathered from `hessian_shell`'s store, or built where it holds
/// M¹ alone, past its host cap (`charges` given).
pub(super) fn core_first(
    shared: &Shared,
    (store, charges): (&HessianShellOutput, Option<&[PointCharge]>),
    atoms: &Range<usize>,
    (hx, vx): (&mut [f64], &mut [f64]),
) {
    let basis = &shared.basis;
    match charges {
        Some(charges) => {
            kinetic_derivative_into(basis, atoms.clone(), hx);
            potential_en_derivative_into(basis, charges, atoms.clone(), vx);
        }
        None => {
            let layout = store.layout();
            layout.gather_invariant(store.kinetic_first(), atoms.clone(), hx);
            layout.gather_potential_en(store.potential_first(), atoms.clone(), vx);
        }
    }
    hx.iter_mut().zip(vx.iter()).for_each(|(t, v)| *t += v);
}

/// M¹ into `m1` and every coordinate's S^x into `s_x`, `3 n_atom n_ao²`:
/// gathered from `hessian_shell`'s store, S^x built where the store holds
/// M¹ alone, past its host cap.
pub(super) fn first_derivatives(
    shared: &Shared,
    aux: &BasisSet,
    store: &HessianShellOutput,
    (m1, s_x): (&mut [f64], &mut [f64]),
) {
    let atoms = 0..shared.dims.n_atom;
    metric_first_gather(aux, store.metric_first(), m1);
    if !holds_first_derivatives(shared) {
        overlap_derivative_into(&shared.basis, atoms, s_x);
    } else {
        (store.layout()).gather_invariant(store.overlap_first(), atoms, s_x);
    }
}

/// M¹, and every coordinate's S^x and h^x (with V^x), into a state
/// average's root's host ends `(m1, s_x, h_x, v_x)` on the host pool:
/// [`first_derivatives`] and [`core_first`] over every atom, from
/// `hessian_shell`'s store or built past its host cap.
pub(super) fn every_first(
    shared: &Shared,
    aux: &BasisSet,
    store: &HessianShellOutput,
    (m1, s_x, hx, vx): (&mut [f64], &mut [f64], &mut [f64], &mut [f64]),
) {
    let charges = (!holds_first_derivatives(shared)).then(|| point_charges(&shared.molecule));
    let every = 0..shared.dims.n_atom;
    shared.host_pool().install(|| {
        first_derivatives(shared, aux, store, (m1, s_x));
        core_first(shared, (store, charges.as_deref()), &every, (hx, vx));
    });
}

/// `[hessian]` beside `[casscf]`, at `at`, `[hessian]`'s line: a `root`
/// past the last root, or other than a `[gradient] root` beside it,
/// `InvalidConfig` at `[hessian]`'s line, since `casscf_response` solves
/// one root's z.
///
/// # Errors
/// Those refusals.
pub(crate) fn refused(table: &HessianTable, config: &Config, at: &str) -> Result<()> {
    let casscf = config.options::<CasscfStep>();
    let root = table.root.unwrap_or(0);
    if root >= casscf.nroots {
        return Err(Error::config(format!(
            "{at}: [hessian] root = {root}: past the last of [casscf]'s {} roots, 0-based",
            casscf.nroots
        )));
    }
    let gradient = config.options::<Gradient<Scf>>().root.unwrap_or(0);
    if config.written::<Gradient<Scf>>() && gradient != root {
        return Err(Error::config(format!(
            "{at}: [hessian] root = {root} beside [gradient] root = {gradient}: casscf_response \
             solves one root's z, so the two are one root"
        )));
    }
    Ok(())
}

/// `[hessian]` beside `[nevpt2]`, at `at`, `[hessian]`'s line
/// (`docs/nevpt2_hessian.md`, "Config"), in order, each `InvalidConfig`
/// naming the keys: a `[casci]`; `frozen_core` but `false` or 0; a
/// `pc_floor` negative, not finite or under SC; two or more roots without
/// `quasi_degenerate`; [`refused`]'s, past the last root at one, not 0.
pub(crate) fn nevpt2_refused(t: &HessianTable, c: &Config, at: &str) -> Result<()> {
    let (nevpt2, roots) = (c.options::<Nevpt2Step>(), c.options::<CasscfStep>().nroots);
    let head = format!("{at}: [hessian] beside [nevpt2]");
    let no = |why: &str| Err(Error::config(format!("{head} {why}")));
    let floor = (t.pc_floor).filter(|f| !f.is_finite() || *f < 0.0 || nevpt2.contraction.eq(&Sc));
    match () {
        () if c.written::<CasciStep>() => no("over a [casci]: its reference is a [casscf]"),
        () if nevpt2.frozen_core != Some(0) => no("with [nevpt2] frozen_core: the tangent and \
            the products are all-electron; set frozen_core = false"),
        () if let Some(f) = floor => no(&format!(
            "with [hessian] pc_floor = {f}: PC's floor, finite and 0 or more, under [nevpt2] \
             contraction = \"pc\" alone"
        )),
        () if !nevpt2.quasi_degenerate && roots > 1 => no(&format!(
            "over [casscf] nroots = {roots} without quasi_degenerate: a state average's root's \
             NEVPT2 Hessian is the QD Hessian's"
        )),
        () => refused(t, c, at),
    }
}
