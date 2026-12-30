//! The CASSCF side's call at dynamic weights (`docs/nevpt2_cubic.md`,
//! "Dynamic weights"), which `fb_mrpt::nevpt2::cubic::qd_dynamic`'s cases
//! share, each a device binary's or more ([`dynamic_side`]): the root
//! paths' per-root scalars at the point ([`scalars`]), `rho_share`'s rows
//! at each root ([`moved`]), the roots' mix ([`mix`]) and the call
//! ([`side`]).
//!
//! **Inputs**, the fixtures' own and these runs':
//! - D_A E_s, D_AB E_s and D_AB a_r by `df_hessian::root_path` at the
//!   Lagrangian's (Z, {z_r}, Θ) ([`scalars`]);
//! - D_A g_r by `rho_share` at ρ = e_r along every t_A ([`moved`]);
//! - the k = 3 by `casscf_dw_plan::MixThirdS`, in that plan;
//! - g_r the plan's, b = −μ the point's, and μ^C
//!   `qd_dynamic_responses_mu_sc`'s.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::time::Instant;

use fb_core_gpu::device::part_mut;
use fb_mcscf::df_hessian::path_hessian;
use fb_mrpt::nevpt2::cubic_response::rho_share::{rho_share, rho_share_scratch};

use super::super::super::casscf_dw_plan::{
    At, MixThirdS, ZS, gradients_through_lambda, hessian, paths_on, root_bodies, root_paths,
};
use super::super::read_in;
use super::body_probe::{self, Rates, Side};
use super::card::{at_point, functional};
use super::point::{DYNAMIC, Point};

/// The roots' energies against the point's, hartree: one SA solution.
const ENERGY_BAR: f64 = 1e-8;

/// The root paths' per-root scalars at the point, in `dynamic::Roots`'
/// layouts, and g_r.
pub(crate) struct Scalars {
    pub energies: Vec<f64>,
    pub total: Vec<f64>,
    pub second: Vec<f64>,
    pub a_second: Vec<f64>,
    pub gradients: Vec<f64>,
    /// The k = 3 at the mix, `(3 n_atom)³`.
    pub third: Vec<f64>,
}

/// [`Scalars`] at `z` = (Z, {z_r}, Θ) with z^C = 0 and at the roots' mix
/// `mix`, a root of the plan's planted at the other phase.
pub(crate) fn scalars(p: &Point, z: [Vec<f64>; 3], mix: &[f64], flipped: Option<usize>) -> Scalars {
    let w = &p.water;
    let start = Instant::now();
    let plan = paths_on(
        At {
            molecule: w.molecule.clone(),
            basis: p.case.bases.0,
            orbitals: (w.n_mo, w.n_core, w.n_act),
            electrons: w.electrons.0,
            c: w.c.clone(),
            ci: p.roots.clone(),
            weights: p.weights.clone(),
            z: Some(z),
            flipped,
            mix: Some(mix.to_vec()),
        },
        DYNAMIC,
    );
    println!(
        "the root paths' plan: {:.1} s",
        start.elapsed().as_secs_f64()
    );
    let got = &plan.output(ZS).got;
    let off =
        (got.energies.iter().zip(&p.energies)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
    assert!(
        off <= ENERGY_BAR,
        "the plan's roots are the point's: {off:e}"
    );
    let (n, r) = (p.coordinates(), p.weights.len());
    let (n2, n_y) = (n * n, 2 * n);
    let (bodies, paths) = (root_bodies(&plan), root_paths(&plan));
    let zero = vec![0.0; n2];
    let (mut second, mut a_second) = (vec![0.0; r * n2], vec![0.0; r * n2]);
    for root in 0..r {
        let e0 = hessian(&plan, &bodies[2 * root].body, &zero);
        let ez = hessian(&plan, &bodies[2 * root + 1].body, &zero);
        // z^C = 0: the terms over Λ alone.
        let mut terms = paths[root].terms.clone();
        for column in terms[0].chunks_mut(n_y) {
            column[n..].fill(0.0);
        }
        for (y, column) in terms[3].chunks_mut(n_y).enumerate() {
            column[if y < n { n } else { 0 }..].fill(0.0);
        }
        path_hessian(
            root,
            (&e0, &ez),
            terms.each_ref().map(Vec::as_slice),
            (&vec![0.0; r * n], &vec![0.0; n]),
            [&mut second, &mut a_second, &mut vec![0.0; r * n]],
        );
    }
    let (through, _) = gradients_through_lambda(&plan);
    Scalars {
        energies: got.energies.clone(),
        total: (0..r * n).map(|at| through[at % r][at / r]).collect(),
        second,
        a_second,
        gradients: got.gradients.clone(),
        third: plan.output(MixThirdS).e3.clone(),
    }
}

/// `rho_share`'s rows at each ρ = e_r along every t_A, root 0's first.
pub(crate) fn moved(p: &Point, k: usize) -> Vec<f64> {
    let start = Instant::now();
    let f = functional(p);
    let (n, nr, ny) = (p.coordinates(), p.weights.len(), p.roots.len());
    let (mut h_dot, mut b_dot, mut c_dot) = (Vec::new(), Vec::new(), Vec::new());
    for x in 0..n {
        let mut e = vec![0.0; n];
        e[x] = 1.0;
        let t = p.along(&e);
        h_dot.extend(t.h_dot);
        b_dot.extend(t.b_dot);
        c_dot.extend(t.c_dot);
    }
    let rows = at_point(p, &p.qd[k], ny, |card| {
        let (need, pinned) = rho_share_scratch(card.spans, f.counts.act, nr);
        let mut b_line = vec![0.0; p.b_mo.len()];
        let mut scratch = card.budget.device::<f64>(0, need);
        let mut host = Some(card.budget.pinned::<f64>(0, pinned));
        let mut rows = Vec::new();
        for root in 0..nr {
            let mut rho = vec![0.0; nr];
            rho[root] = 1.0;
            let share = rho_share(
                card.gpu,
                &f,
                (&p.h_mo, &p.b_mo),
                ((&p.roots, ny / nr), &rho),
                (&h_dot, &b_dot, &c_dot),
                (&mut *card.sigma, card.sets),
                (&mut part_mut(&mut scratch, 0, need), &mut b_line),
                &mut host,
            )?;
            rows.extend(share.rows);
        }
        fb_core::error_handling::Result::Ok(rows)
    });
    println!("each root's rows: {:.1} s", start.elapsed().as_secs_f64());
    rows.expect("each root's rows")
}

/// The roots' weights in the relaxed density of `p`'s state `k`, v = ρ +
/// W′ᵀ b.
pub(crate) fn mix(p: &Point, k: usize) -> Vec<f64> {
    let (qd, r) = (&p.qd[k], p.weights.len());
    let w1 = (p.dynamic.expect("a point at dynamic weights")).jacobian(&p.energies);
    (0..r)
        .map(|s| {
            let back: f64 = (0..r).map(|q| w1[q + r * s] * p.mu[k][q]).sum();
            qd.w[s + r * s] - back
        })
        .collect()
}

/// `p`'s state `k`'s call (the module's "Inputs") at `seen`.
pub(crate) fn side(p: &Point, k: usize, seen: &Scalars) -> Side {
    let (n, r) = (p.coordinates(), p.weights.len());
    let t = ["sc", "pc"][k];
    let mu = read_in(
        "qd_dynamic_responses",
        &format!("qd_dynamic_responses_mu_{t}.npy"),
    )
    .1;
    let mut side = body_probe::sides(p, "qd_dynamic")[k].clone();
    side.rates = Some(Rates {
        weights: p.dynamic.expect("a point at dynamic weights"),
        energies: seen.energies.clone(),
        total: seen.total.clone(),
        second: seen.second.clone(),
        b: p.mu[k].iter().map(|m| -m).collect(),
        a_second: seen.a_second.clone(),
        p_dot: mu[..n * r].iter().map(|m| -m).collect(),
        a_dot: vec![0.0; n * r],
        gradients: seen.gradients.clone(),
        moved: moved(p, k),
    });
    side
}

/// `p`'s state `k`'s CASSCF call at dynamic weights and its k = 3 at the
/// mix, `(3 n_atom)³` (the module's "Inputs").
pub(crate) fn dynamic_side(p: &Point, k: usize) -> (Side, Vec<f64>) {
    let qd = &p.qd[k];
    let z = [qd.z_o.clone(), qd.z_c.clone(), qd.theta.clone()];
    let seen = scalars(p, z, &mix(p, k), None);
    (side(p, k, &seen), seen.third)
}
