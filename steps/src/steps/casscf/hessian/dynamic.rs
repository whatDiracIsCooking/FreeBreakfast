//! What dynamic weights add to `casscf_df_hessian` (`docs/casscf_hessian.md`,
//! "Dynamic weights", "What it holds"): after each root's one-hot
//! derivative run of a run of atoms, its stacks folded into the average's
//! and the mix v's, on the host. F^\[x\] and the right-hand sides are
//! linear in the weights, so the average's are Σ_s w_s of the roots' and
//! F^\[x\] and root I's own right-hand sides the mix's, Σ_s v_s of the
//! roots'; each root's z·G_s^x against the mix's z is kept, the one
//! per-root quantity of the stacks the response reads. So every root's
//! stacks are held where the host cap holds them, and past it one root's,
//! the walk taking the roots one at a time ([`walks`]). After the walk the
//! orbital rows gain [`right_hand_side`]'s Σ_rs W′_rs E_s^(x) g_r at the
//! converged energies, E_s^(x) H̃^x's diagonal, which no weight moves, plus
//! V_nn^x; the field's columns, last in each stack, are folded and gain
//! theirs the same way, E_s^(F) H̃^F's diagonal (`docs/casscf_hessian.md`,
//! "The dipole derivative"). In a module of its own beside the step, which would pass its
//! length's cap with it.

use std::ops::Range;

use fb_basis::molecule::nuclear_repulsion_gradient;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::part;
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_mcscf::df_hessian::{HessianStacks, PointRdms};
use fb_mcscf::dynamic_hessian::right_hand_side;
use fb_mcscf::zvector::rotating_pairs;

use super::CasscfDfHessianOutput;
use super::df::CasscfDfHessianStep;
use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::casscf::CasscfStep;
use fb_core_gpu::flow::Step;

/// A converged weight under it is refused (`docs/casscf_hessian.md`,
/// "Dynamic weights"): A's CI rows for root r scale with w_r, so its CP
/// columns' error at a residual τ grows as τ / w_r, and past it the bound
/// on the response tolerance no longer holds the Hessian's bar.
pub(super) const WEIGHT_FLOOR: f64 = 1e-6;

/// Whether the dynamically weighted stacks walk a root at a time: `false`
/// where every root's, `roots` times `one`, and the `kept` per-root
/// scalars fit `cap` bytes, `true` where one root's and the scalars do
/// (`docs/casscf_hessian.md`, "What it holds"), `one` and `kept` in
/// doubles.
///
/// # Errors
/// `Unsupported` where one root's stacks and the scalars pass `cap`,
/// naming their doubles and the cap.
pub(super) fn walks((one, kept): (usize, usize), roots: usize, cap: u64) -> Result<bool> {
    let fits = |len: usize| {
        len.checked_mul(size_of::<f64>())
            .is_some_and(|bytes| bytes as u64 <= cap)
    };
    let every = one.checked_mul(roots).and_then(|all| all.checked_add(kept));
    if every.is_some_and(fits) {
        return Ok(false);
    }
    match one.checked_add(kept) {
        Some(walked) if fits(walked) => Ok(true),
        walked => Err(Error::unsupported(format!(
            "the {} step: with [casscf] dynamic_weights_beta one root's derivative stacks \
             and the roots' scalars, {} doubles, pass the host cap's {cap} bytes, walked a \
             root at a time",
            CasscfDfHessianStep::NAME,
            walked.unwrap_or(usize::MAX)
        ))),
    }
}

/// Root `s`'s one-hot stacks over the coordinates `x`, which its run has
/// just written into `out`'s roots at `slot` (`s`, or 0 walked), folded
/// into `out`: the average's right-hand sides Σ_s w_s of the roots',
/// F^\[x\] and root I's own Σ_s v_s, and z·G_s^x against the mix's z, Σ_t
/// v_t of `z`'s per-root z_t (`casscf_response`'s orbital, CI and Θ parts),
/// summed in the order the mix forms z. Root 0's fold sets the sums, the
/// others' add to them, so the walk's runs go root 0 first.
pub(super) fn fold(
    out: &mut HessianStacks<'_>,
    (s, slot): (usize, usize),
    x: &Range<usize>,
    (weights, v): (&[f64], &[f64]),
    [z_o, z_c, z_theta]: [&[f64]; 3],
) {
    let (r, n3) = (weights.len(), out.energy_x.len() / weights.len());
    let (count, block, m2) = (
        out.rhs_orbital.len() / n3,
        out.rhs_ci.len() / n3,
        out.fock.len() / n3,
    );
    let (pairs, held) = (r * (r - 1) / 2, r - 1);
    // Pair (p, q) is root p's (q − 1)th and root q's pth, numbered in
    // (p, q) order; root s's `at`th row is pair (at, s) or (s, at + 1).
    let pair = |low: usize, high: usize| low * (2 * r - low - 1) / 2 + (high - low - 1);
    let of = |at: usize| if at < s { pair(at, s) } else { pair(s, at + 1) };
    // The mix's z at `k` of a part `len` long a root.
    let z =
        |part: &[f64], len: usize, k: usize| (0..r).map(|t| v[t] * part[t * len + k]).sum::<f64>();
    let dot = |part: &[f64], len: usize, g: &[f64]| {
        (g.iter().enumerate())
            .map(|(k, g)| z(part, len, k) * g)
            .sum::<f64>()
    };
    let add = |into: &mut [f64], from: &[f64], c: f64| {
        if s == 0 {
            into.fill(0.0);
        }
        into.iter_mut().zip(from).for_each(|(to, f)| *to += c * f);
    };
    let HessianStacks {
        fock,
        rhs_orbital,
        rhs_ci,
        rhs_theta,
        root_rhs: [root_orbital, root_ci, root_theta],
        roots: [f_s, orbital_s, ci_s, theta_s],
        z_g_x,
        ..
    } = out;
    for x in x.clone() {
        let at = |per: usize| (slot * n3 + x) * per..(slot * n3 + x + 1) * per;
        let (f, o, c, t) = (
            &f_s[at(m2)],
            &orbital_s[at(count)],
            &ci_s[at(block)],
            &theta_s[at(held)],
        );
        add(&mut rhs_orbital[x * count..][..count], o, weights[s]);
        add(&mut rhs_ci[x * block..][..block], c, weights[s]);
        add(&mut fock[x * m2..][..m2], f, v[s]);
        add(&mut root_orbital[x * count..][..count], o, v[s]);
        add(&mut root_ci[x * block..][..block], c, v[s]);
        for (into, w) in [
            (&mut rhs_theta[..], weights[s]),
            (&mut root_theta[..], v[s]),
        ] {
            let rows = &mut into[x * pairs..][..pairs];
            if s == 0 {
                rows.fill(0.0);
            }
            for (k, theta) in t.iter().enumerate() {
                rows[of(k)] += w * theta;
            }
        }
        let rotations: f64 = (t.iter().enumerate())
            .map(|(k, theta)| z(z_theta, pairs, of(k)) * theta)
            .sum();
        z_g_x[s + r * x] = dot(z_o, count, o) + dot(z_c, block, c) + rotations;
    }
}

/// [`fold`] of root `s`'s run over the columns `x` into `out`, at its
/// slot (0 where the walk takes the roots one at a time), where `folds`
/// holds the mix v and `casscf_response`'s roots' z; nothing at fixed
/// weights, where it holds none.
pub(super) fn fold_run(
    out: &mut HessianStacks<'_>,
    s: usize,
    x: &Range<usize>,
    weights: &[f64],
    folds: Option<(&[f64], [&[f64]; 3])>,
) {
    if let Some((v, z)) = folds {
        let slot = if out.walked { 0 } else { s };
        fold(out, (s, slot), x, (weights, v), z);
    }
}

/// E_s^(x) + V_nn^x, and past the coordinates the field's E_s^(F), after
/// every root's run and [`fold`], and the average's orbital rows' W′ term
/// Σ_rs W′_rs E_s^(x) g_r at the roots' `energies` over every column, the
/// field's Σ_rs W′_rs E_s^(F) g_r among them, from every root's orbital
/// gradient `g` (`count` a root), into `out`.
///
/// # Errors
/// The weights' read.
pub(super) fn combine(
    out: &mut CasscfDfHessianOutput,
    shared: &Shared,
    (r, energies): (usize, &[f64]),
    g: &[f64],
) -> Status {
    let Some(dw) = shared.options::<CasscfStep>().dynamic_weights()? else {
        return Ok(());
    };
    // The coordinates' columns, then the field's, whose nuclei see no
    // field.
    let nx = out.energy_x.len() / r;
    let count = out.rhs_orbital.len() / nx;
    let vnn = nuclear_repulsion_gradient(&shared.molecule);
    for x in 0..nx {
        let vnn = vnn.get(x).copied().unwrap_or(0.0);
        for s in 0..r {
            out.energy_x[s + r * x] = out.hamiltonian[x * r * r + s + r * s] + vnn;
        }
    }
    // Σ_rs W′_rs E_s^(x) g_r on the average's orbital rows; none in the
    // control with the corrections off.
    if super::corrections_off() {
        return Ok(());
    }
    let coefficients = right_hand_side(dw, energies, &out.energy_x);
    for x in 0..nx {
        let rows = &mut out.rhs_orbital[x * count..(x + 1) * count];
        for (s, g_s) in g.chunks_exact(count).enumerate() {
            let c = coefficients[s + r * x];
            rows.iter_mut().zip(g_s).for_each(|(to, g)| *to += c * g);
        }
    }
    Ok(())
}

/// The converged dynamic `weights` at `beta`, before any device work: each
/// at or over [`WEIGHT_FLOOR`], and no two alike.
///
/// # Errors
/// `Numerical` naming the first root under the floor, its weight and β.
/// `Unsupported` where two weights agree, by design, naming the pair:
/// every pair rotates at dynamic weights, and the fixed weights'
/// eliminated term (#3299) is root I's at e_I, not the mix v's with the W′
/// and W″ corrections, for which no derivation exists.
pub(super) fn refused(weights: &[f64], beta: f64) -> Status {
    if let Some(r) = weights.iter().position(|&w| w < WEIGHT_FLOOR) {
        return Err(Error::numerical(format!(
            "the {} step: root {r}'s converged weight {:.3e} at [casscf] \
             dynamic_weights_beta = {beta} is under the floor {WEIGHT_FLOOR:e}: its CP \
             columns' error grows as the response tolerance over the weight",
            CasscfDfHessianStep::NAME,
            weights[r]
        )));
    }
    if let Some(((p, q), _)) = (0..weights.len())
        .flat_map(|p| (p + 1..weights.len()).map(move |q| (p, q)))
        .zip(rotating_pairs(weights))
        .find(|(_, rotates)| !rotates)
    {
        return Err(Error::unsupported(format!(
            "the {} step: the converged dynamic weights {weights:?} weigh roots {p} and {q} \
             alike: an eliminated pair at dynamic weights has no derived Hessian term, \
             and is refused by design",
            CasscfDfHessianStep::NAME
        )));
    }
    Ok(())
}

/// With dynamic weights the mix's γ and Γ into `into`, through the
/// staging `h_rdms`, Σ_s v_s of the
/// roots' in `points` at the mix `v`, read root by root: [`fb_ci::rdm::rdm12`]
/// takes an average's weights alone, and v's may be negative.
///
/// # Errors
/// A read's.
pub(super) fn mix_rdms(
    h_rdms: &mut [Option<PinnedScratch<'_, f64>>; 2],
    held: &mut Held<'_>,
    points: &[PointRdms<'_>],
    v: &[f64],
    into: (&mut [f64], &mut [f64]),
) -> Status {
    let [h_rdm, h_rdm2] = h_rdms;
    let (a2, a4) = (into.0.len(), into.1.len());
    into.0.fill(0.0);
    into.1.fill(0.0);
    for (point, v_s) in points.iter().zip(v) {
        let on = held.gpu(GPU0).stream();
        let homes = (h_rdm.take(), h_rdm2.take());
        let (home, home2) = homes.0.zip(homes.1).expect("the RDMs' reads are home");
        let reads = on
            .download(home, &part(&point.gamma, 0, a2))?
            .join(on.download(home2, &part(&point.gamma2, 0, a4))?)?;
        let (g, g2) = turn_read!(reads)?;
        into.0
            .iter_mut()
            .zip(g.iter())
            .for_each(|(to, x)| *to += v_s * x);
        into.1
            .iter_mut()
            .zip(g2.iter())
            .for_each(|(to, x)| *to += v_s * x);
        (*h_rdm, *h_rdm2) = (Some(g), Some(g2));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use fb_core::error_handling::ErrorKind;

    use super::{WEIGHT_FLOOR, refused, walks};

    /// A converged weight under the floor is refused `Numerical`, naming
    /// the root and β; one over it, and distinct, is not.
    #[test]
    fn a_weight_under_the_floor_is_refused_naming_the_root_and_beta() {
        refused(&[1.0 - 2.0 * WEIGHT_FLOOR, 2.0 * WEIGHT_FLOOR], 10.0).expect("over the floor");
        let error = refused(&[1.0 - WEIGHT_FLOOR / 2.0, WEIGHT_FLOOR / 2.0], 10.0)
            .expect_err("under the floor");
        println!("{error}");
        assert_eq!(error.kind, ErrorKind::Numerical, "{error}");
        assert!(
            error.message.contains("root 1's")
                && error.message.contains("dynamic_weights_beta = 10"),
            "{error}"
        );
    }

    /// Two converged weights that agree are refused `Unsupported`, naming
    /// the pair; three distinct ones are not.
    #[test]
    fn two_weights_alike_are_refused_naming_the_pair() {
        refused(&[0.5, 0.3, 0.2], 3.0).expect("distinct");
        let error = refused(&[0.4, 0.2, 0.4], 3.0).expect_err("alike");
        println!("{error}");
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
        assert!(error.message.contains("roots 0 and 2"), "{error}");
    }

    /// Every root's stacks where the cap holds them, one root's walked
    /// where it holds those alone, and past that refused `Unsupported`.
    #[test]
    fn the_stacks_walk_a_root_at_a_time_past_the_cap() {
        let (one, kept, roots) = (1000, 40, 2);
        let bytes = |len: usize| (len * size_of::<f64>()) as u64;
        assert!(!walks((one, kept), roots, bytes(roots * one + kept)).unwrap());
        assert!(walks((one, kept), roots, bytes(roots * one + kept) - 1).unwrap());
        assert!(walks((one, kept), roots, bytes(one + kept)).unwrap());
        let error = walks((one, kept), roots, bytes(one + kept) - 1).expect_err("past the cap");
        println!("{error}");
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    }
}
