//! What dynamic weights add to `casscf_df_hessian` (`docs/casscf_hessian.md`,
//! "Dynamic weights", "What it holds"), moved from `fb-steps`'
//! `casscf/hessian/dynamic.rs` (#3685): after each root's one-hot
//! derivative run of a run of atoms, its stacks folded into the average's
//! and the mix v's, on the host ([`fold_run`]). F^\[x\] and the right-hand
//! sides are linear in the weights, so the average's are Σ_s w_s of the
//! roots' and F^\[x\] and root I's own right-hand sides the mix's, Σ_s
//! v_s of the roots'; each root's z·G_s^x against the mix's z is kept,
//! the one per-root quantity of the stacks the response reads. After the
//! walk the orbital rows gain [`right_hand_side`]'s Σ_rs W′_rs E_s^(x) g_r
//! at the converged energies, E_s^(x) H̃^x's diagonal, which no weight
//! moves, plus V_nn^x ([`combine`]); the field's columns, last in each
//! stack, are folded and gain theirs the same way, E_s^(F) H̃^F's diagonal
//! (`docs/casscf_hessian.md`, "The dipole derivative"). And the mix's γ
//! and Γ ([`mix_rdms`]). The step keeps the walk's cap ([`HessianStacks`]
//! walked a root at a time past it) and the weights' refusals.

use std::ops::Range;

use fb_basis::molecule::{Molecule, nuclear_repulsion_gradient};
use fb_core::error_handling::Status;
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::part;
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;

use super::GPU0;
use super::root::PointRdms;
use super::walk::HessianStacks;
use crate::dynamic_hessian::right_hand_side;
use crate::dynamic_weights::DynamicWeights;

/// Root `s`'s one-hot stacks over the coordinates `x`, which its run has
/// just written into `out`'s roots at `slot` (`s`, or 0 walked), folded
/// into `out`: the average's right-hand sides Σ_s w_s of the roots',
/// F^\[x\] and root I's own Σ_s v_s, and z·G_s^x against the mix's z, Σ_t
/// v_t of `z`'s per-root z_t (`casscf_response`'s orbital, CI and Θ parts),
/// summed in the order the mix forms z. Root 0's fold sets the sums, the
/// others' add to them, so the walk's runs go root 0 first.
fn fold(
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

/// Root `s`'s run over the columns `x` folded into `out` (the module
/// doc's fold: the average's right-hand sides Σ_s w_s of the roots' at
/// `weights`, F^\[x\] and root I's own Σ_s v_s, and z·G_s^x against the
/// mix's z), from its slot (0 where the walk takes the roots one at a
/// time), where `folds` holds the mix v and `casscf_response`'s roots' z;
/// nothing at fixed weights, where it holds none.
pub fn fold_run(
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
/// every root's run and [`fold_run`], V_nn^x `molecule`'s nuclear
/// repulsion's gradient over the coordinates, and the average's orbital rows' W′ term
/// Σ_rs W′_rs E_s^(x) g_r at the dynamic weights `dw` and the roots'
/// `energies` of the `r` roots over every column, the field's Σ_rs W′_rs E_s^(F) g_r among
/// them, from every root's orbital gradient `g` (`count` a root), into
/// `out`; with no `dw`, the control with the corrections off, no W′ term.
pub fn combine(
    out: &mut HessianStacks<'_>,
    (molecule, dw): (&Molecule, Option<DynamicWeights>),
    (r, energies): (usize, &[f64]),
    g: &[f64],
) {
    // The coordinates' columns, then the field's, whose nuclei see no
    // field.
    let nx = out.energy_x.len() / r;
    let count = out.rhs_orbital.len() / nx;
    let vnn = nuclear_repulsion_gradient(molecule);
    for x in 0..nx {
        let vnn = vnn.get(x).copied().unwrap_or(0.0);
        for s in 0..r {
            out.energy_x[s + r * x] = out.hamiltonian[x * r * r + s + r * s] + vnn;
        }
    }
    // Σ_rs W′_rs E_s^(x) g_r on the average's orbital rows; none in the
    // control with the corrections off.
    let Some(dw) = dw else {
        return;
    };
    let coefficients = right_hand_side(dw, energies, out.energy_x);
    for x in 0..nx {
        let rows = &mut out.rhs_orbital[x * count..(x + 1) * count];
        for (s, g_s) in g.chunks_exact(count).enumerate() {
            let c = coefficients[s + r * x];
            rows.iter_mut().zip(g_s).for_each(|(to, g)| *to += c * g);
        }
    }
}

/// With dynamic weights the mix's γ and Γ into `into`, through the
/// staging `h_rdms`, Σ_s v_s of the
/// roots' in `points` at the mix `v`, read root by root: [`fb_ci::rdm::rdm12`]
/// takes an average's weights alone, and v's may be negative.
///
/// # Errors
/// A read's.
///
/// # Panics
/// If a staging end is not home: an earlier call's read failed.
pub fn mix_rdms(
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
