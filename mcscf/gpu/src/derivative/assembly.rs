//! Assembles a perturbation's generalized Fock, right-hand sides and H̃ on the
//! host, with the one sigma of the roots it takes on gpu0.

use fb_ci::sigma::{Layout as CiLayout, Sigma};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part_mut};
use fb_core_gpu::turn_read;

use super::Point;
use super::device::{host, read};
#[cfg(doc)]
use super::{Stacks, Tenants};
use crate::orbital_pairs::Pairs;
use crate::zvector::rotating_pairs;

/// Γ 8-fold symmetrized, `n⁴` at `t + n (u + n (v + n w))`.
pub(super) fn symmetrized(g: &[f64], n: usize, into: &mut [f64]) {
    let at = |t: usize, u: usize, v: usize, w: usize| t + n * (u + n * (v + n * w));
    for w in 0..n {
        for v in 0..n {
            for u in 0..n {
                for t in 0..n {
                    into[at(t, u, v, w)] = 0.125
                        * (g[at(t, u, v, w)]
                            + g[at(u, t, v, w)]
                            + g[at(t, u, w, v)]
                            + g[at(u, t, w, v)]
                            + g[at(v, w, t, u)]
                            + g[at(w, v, t, u)]
                            + g[at(v, w, u, t)]
                            + g[at(w, v, u, t)]);
                }
            }
        }
    }
}

/// `(tu|vw)~` 8-fold symmetrized into `out`, at `n_act` = `a`, from
/// `raw`, the fitted half `B^x_aaᵀ B_aa` at `(u + a t) + a² (w + a v)` with
/// its τ terms `Σ_b τ_bt (bu|vw) + τ_bu (tb|vw)` added on gpu0, each pair
/// and its swap summed into `sum` first.
pub(super) fn active_eri(a: usize, raw: &[f64], sum: &mut [f64], out: &mut [f64]) {
    let a2 = a * a;
    for w in 0..a {
        for v in 0..a {
            for u in 0..a {
                for t in 0..a {
                    let (tu, vw) = (u + a * t, w + a * v);
                    sum[t + a * (u + a * (v + a * w))] = raw[tu + a2 * vw] + raw[vw + a2 * tu];
                }
            }
        }
    }
    symmetrized(sum, a, out);
}

/// G1 and G2, `n_act × n_act³` each, into `into` from the symmetrized Γ
/// `g2`: `G1[u, (v, w, t)] = Γ_tuvw` and `G2[u, (v, w, t)] = Γ_tvuw`, the
/// column `v + a (w + a t)`, so that `τ_act G1` and `τ_act G2` are R1 and
/// R2 at `b + n_mo (v + a (w + a t))`.
pub(super) fn rdm_factors(a: usize, g2: &[f64], into: &mut [f64]) {
    let a4 = a.pow(4);
    let at = |t: usize, u: usize, v: usize, w: usize| t + a * (u + a * (v + a * w));
    for t in 0..a {
        for w in 0..a {
            for v in 0..a {
                for u in 0..a {
                    let column = u + a * (v + a * (w + a * t));
                    into[column] = g2[at(t, u, v, w)];
                    into[a4 + column] = g2[at(t, v, u, w)];
                }
            }
        }
    }
}

/// The orbital counts of the point: n_mo, n_core and n_act.
#[derive(Clone, Copy)]
pub(super) struct Orbitals {
    /// n_mo.
    pub(super) m: usize,
    /// n_core.
    pub(super) nc: usize,
    /// n_act.
    pub(super) a: usize,
}

/// The three matrices a generalized Fock is assembled from.
pub(super) struct Focks<'f> {
    /// F^I, `n_mo²`.
    pub(super) fi: &'f [f64],
    /// F^A, `n_mo²`.
    pub(super) fa: &'f [f64],
    /// A, `n_mo × n_act`.
    pub(super) act: &'f [f64],
}

/// The generalized Fock's columns from F^I, F^A and A into `out`, at
/// `(n_mo, n_core, n_act)` orbitals and the 1-RDM γ: core
/// `2 (F^I + F^A)`, active `F^I γ + A`, virtual 0.
pub(super) fn assemble(orbitals: Orbitals, gamma: &[f64], from: Focks<'_>, out: &mut [f64]) {
    let Orbitals { m, nc, a } = orbitals;
    let Focks { fi, fa, act } = from;
    out.fill(0.0);
    for i in 0..nc {
        for p in 0..m {
            out[p + m * i] = 2.0 * (fi[p + m * i] + fa[p + m * i]);
        }
    }
    for t in 0..a {
        for p in 0..m {
            let sum: f64 = (0..a)
                .map(|u| fi[p + m * (nc + u)] * gamma[u + a * t])
                .sum();
            out[p + m * (nc + t)] = sum + act[p + m * t];
        }
    }
}

/// One perturbation's rows of the [`Stacks`] past F^\[x\]: its packed
/// orbital pairs, CI rows, Θ rows and H̃, `n_roots²`.
pub(super) struct Rows<'r> {
    pub(super) orbital: &'r mut [f64],
    pub(super) ci: &'r mut [f64],
    pub(super) theta: &'r mut [f64],
    pub(super) hamiltonian: &'r mut [f64],
}

/// The sigma a perturbation's H̃ is applied by, and the string sets it runs
/// over.
pub(super) struct Operator<'o, 's> {
    /// The sigma, its integrals rewritten a perturbation at a time.
    pub(super) sigma: &'o mut Sigma<'s>,
    /// The alpha strings.
    pub(super) alpha: &'o DeviceStringSet<'o>,
    /// The beta strings.
    pub(super) beta: &'o DeviceStringSet<'o>,
}

/// The tenants one perturbation's sigma works in.
pub(super) struct SigmaTenants<'r, 't> {
    /// H̃ on the roots, `dim × n_roots` on gpu0.
    pub(super) products: &'r mut DeviceScratch<'t, f64>,
    /// The sigma's device scratch.
    pub(super) sigma_scratch: &'r mut DeviceScratch<'t, f64>,
    /// The host end of the sigma's integrals.
    pub(super) h_io: &'r mut Option<PinnedScratch<'t, f64>>,
    /// The host end of the products' read.
    pub(super) h_products: &'r mut Option<PinnedScratch<'t, f64>>,
    /// h_eff, `n_act²` of host work.
    pub(super) h_eff: &'r mut [f64],
}

/// The point as the host's assembly reads it.
pub(super) struct Reference<'r, 'p> {
    /// The point on gpu0.
    pub(super) point: &'r Point<'p>,
    /// The roots' host copy, `dim × n_roots`.
    pub(super) roots: &'r [f64],
    /// The orbital rows' packed pairs.
    pub(super) pairs: &'r Pairs,
    /// The point's orbital counts.
    pub(super) orbitals: Orbitals,
}

/// One perturbation's integrals in the MO basis, the connection's terms in.
#[derive(Clone, Copy)]
pub(super) struct Perturbed<'i> {
    /// F̃, `n_mo²`.
    pub(super) f_t: &'i [f64],
    /// h̃, `n_mo²`.
    pub(super) h_t: &'i [f64],
    /// F̃^I, `n_mo²`.
    pub(super) fi_t: &'i [f64],
    /// (tu|vw)~, `n_act⁴`, 8-fold symmetrized.
    pub(super) eri_t: &'i [f64],
}

/// Writes one perturbation's right-hand sides and H̃ from its integrals `at`.
///
/// The module's table: the orbital rows `2 (F̃ − F̃ᵀ)`, then
/// H̃'s E_core `Σ_i (h̃_ii + F̃^I_ii)`, h_eff the active block of F̃^I and
/// (tu|vw)~ handed to `sigma`, one sigma of the roots on gpu0, and the CI,
/// Θ and H̃ rows from it. [`Tenants::run`]'s coordinates and
/// [`Tenants::field`]'s components alike.
pub(super) fn respond(
    gpu: &GpuResources,
    operator: &mut Operator<'_, '_>,
    tenants: &mut SigmaTenants<'_, '_>,
    reference: &Reference<'_, '_>,
    at: &Perturbed<'_>,
    out: Rows<'_>,
) -> Status {
    let Operator { sigma, alpha, beta } = operator;
    let sets = (*alpha, *beta);
    let (products, sigma_scratch) = (&mut *tenants.products, &mut *tenants.sigma_scratch);
    let (h_io, h_products) = (&mut *tenants.h_io, &mut *tenants.h_products);
    let h_eff = &mut *tenants.h_eff;
    let (point, roots, pairs) = (reference.point, reference.roots, reference.pairs);
    let Orbitals { m, nc, a } = reference.orbitals;
    let Perturbed {
        f_t,
        h_t,
        fi_t,
        eri_t,
    } = *at;
    let nr = point.weights.len();
    let dim = point.roots.len() / nr;
    for q in 0..m {
        for p in q + 1..m {
            if let Some(at) = pairs.position(p, q) {
                out.orbital[at] = 2.0 * (f_t[p + m * q] - f_t[q + m * p]);
            }
        }
    }
    // H̃: E_core, h_eff and (tu|vw)~, row-major for the sigma.
    let e_core: f64 = (0..nc).map(|i| h_t[i + m * i] + fi_t[i + m * i]).sum();
    for t in 0..a {
        for u in 0..a {
            h_eff[t * a + u] = 0.5 * (fi_t[nc + t + m * (nc + u)] + fi_t[nc + u + m * (nc + t)]);
        }
    }
    let io = crate::home(h_io, "sigma's");
    let pending = sigma.set_integrals(gpu.stream(), e_core, &h_eff[..a * a], eri_t, io)?;
    *h_io = Some(turn_read!(pending)?);
    sigma.apply(
        gpu,
        sets.0,
        sets.1,
        CiLayout::Full,
        &point.roots,
        &mut part_mut(products, 0, dim * nr),
        sigma_scratch,
    )?;
    read(gpu, h_products, products, dim * nr)?;
    let hc = host(h_products);
    // c_s · H̃ c_r at (s, r), the projection's, then symmetrized in place
    // once the CI rows are formed.
    let ham = out.hamiltonian;
    for r in 0..nr {
        for s in 0..nr {
            ham[s + nr * r] = (0..dim).map(|i| roots[i + dim * s] * hc[i + dim * r]).sum();
        }
    }
    for r in 0..nr {
        let scale = 2.0 * point.weights[r];
        for i in 0..dim {
            let projected: f64 = (0..nr).map(|s| roots[i + dim * s] * ham[s + nr * r]).sum();
            out.ci[i + dim * r] = scale * (hc[i + dim * r] - projected);
        }
    }
    fb_core::primitives::symmetrize(&mut ham[..nr * nr], nr);
    let rotating = (0..nr)
        .flat_map(|r| (r + 1..nr).map(move |s| (r, s)))
        .zip(rotating_pairs(point.weights))
        .filter_map(|(pair, rotates)| rotates.then_some(pair));
    for (value, (r, s)) in out.theta.iter_mut().zip(rotating) {
        *value = 2.0 * (point.weights[r] - point.weights[s]) * ham[r + nr * s];
    }
    Ok(())
}
