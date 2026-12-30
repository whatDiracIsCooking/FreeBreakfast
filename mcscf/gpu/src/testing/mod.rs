//! Holds what `fb-mcscf`'s tests and its dependents' share, a test build's
//! alone (feature `test-support`).
//!
//! That is the committed fixtures' directory ([`data_dir`]), the
//! finite-difference references ([`fd`]), the host's κ, rotation and
//! corrected gradient a difference of the orbital gradient is taken over,
//! PySCF's AO order ([`pyscf_rows`]), a CI covector's singlet part
//! ([`singlet`]), a step's device tables ([`Tables`]), the water point with
//! its H̃ ([`water`]), a carried golden's reference point
//! ([`reference_point`]), and one derivative pass over its state-averaged
//! point ([`pass`]). Nothing here names the crate's NEVPT2 or CASPT2: what
//! their tests add to these is their own, under `tests/common`.

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::print_stderr,
    clippy::use_debug,
    clippy::panic_in_result_fn,
    clippy::missing_errors_doc,
    reason = "test support, a test build's alone: its cases' unwraps, lines and asserts"
)]
#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::PathBuf;

use fb_basis::BasisSet;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::dense::matmul;
use fb_core::error_handling::Result;
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, Span};
use fb_integrals::df_eri::{ActiveSpaceScratch, EriDims, EriManager};

use crate::orbital_pairs::Pairs;

pub mod fd;
pub mod pass;
pub mod reference_point;
pub mod water;

/// The committed fixtures' directory, this crate's `tests/data`, whichever
/// crate the test reading it is compiled in.
#[must_use]
pub fn data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

/// A test step's device tables on gpu0, laid out in its scratch: the two
/// sets' copies, H₀'s and the response's sigma tables, and
/// `EriManager::active_space`'s scratch.
pub struct Tables {
    sets: (Span<u64>, Span<u64>),
    /// H₀'s sigma, then the response's.
    pub sigmas: (SigmaSpans, SigmaSpans),
    work: ActiveSpaceScratch<Span<f64>>,
}

/// [`Tables`] carved for the run.
pub struct Carved<'a> {
    /// The two sets' copies, α's and β's.
    pub sets: (DeviceStringSet<'a>, DeviceStringSet<'a>),
    /// H₀'s sigma.
    pub sigma: Sigma<'a>,
    /// The response's sigma.
    pub response: Sigma<'a>,
    /// `EriManager::active_space`'s scratch.
    pub work: ActiveSpaceScratch<DeviceScratch<'a, f64>>,
}

impl Tables {
    /// The tables over `alpha` and `beta` at `(n_mo, n_act)` orbitals,
    /// the next tenants of `device`.
    pub fn new(
        device: &mut Layout,
        dims: &EriDims,
        (alpha, beta): (&StringSet, &StringSet),
        (n_mo, n_act): (usize, usize),
    ) -> Result<Self> {
        let sets = (
            device.span(DeviceStringSet::staging_len(alpha)),
            device.span(DeviceStringSet::staging_len(beta)),
        );
        let sigmas = (
            SigmaSpans::new(device, alpha, beta)?,
            SigmaSpans::new(device, alpha, beta)?,
        );
        let work = EriManager::active_space_scratch(device, dims, (n_mo, n_act));
        Ok(Self { sets, sigmas, work })
    }

    /// The tables carved from `lease` on gpu0 for `alpha` and `beta`.
    pub fn carve<'a>(
        self,
        lease: &'a Lease<'_>,
        (alpha, beta): (&StringSet, &StringSet),
    ) -> Carved<'a> {
        Carved {
            sets: (
                DeviceStringSet::new(lease.device(0, self.sets.0), alpha),
                DeviceStringSet::new(lease.device(0, self.sets.1), beta),
            ),
            sigma: self.sigmas.0.carve(lease, 0),
            response: self.sigmas.1.carve(lease, 0),
            work: self.work.carve(lease),
        }
    }
}

/// `G + t [κ, G] / 2` over the pairs, `G = 2 (F − Fᵀ)` from the full F.
pub fn corrected(pairs: &Pairs, m: usize, f: &[f64], kappa: &[f64], t: f64) -> Vec<f64> {
    let g: Vec<f64> = (0..m * m)
        .map(|at| {
            let (p, q) = (at % m, at / m);
            2.0 * (f[p + m * q] - f[q + m * p])
        })
        .collect();
    let mut out = vec![0.0; pairs.count()];
    for q in 0..m {
        for p in q + 1..m {
            if let Some(at) = pairs.position(p, q) {
                let commutator: f64 = (0..m)
                    .map(|r| kappa[p + m * r] * g[r + m * q] - g[p + m * r] * kappa[r + m * q])
                    .sum();
                out[at] = g[p + m * q] + 0.5 * t * commutator;
            }
        }
    }
    out
}

/// The antisymmetric κ of the packed `x`, full and column-major.
pub fn kappa_of(pairs: &Pairs, m: usize, x: &[f64]) -> Vec<f64> {
    let mut kappa = vec![0.0; m * m];
    for q in 0..m {
        for p in q + 1..m {
            if let Some(at) = pairs.position(p, q) {
                kappa[p + m * q] = x[at];
                kappa[q + m * p] = -x[at];
            }
        }
    }
    kappa
}

/// `C exp(t κ)` on the host, `c` `n × m`, by the series, which at
/// `‖t κ‖ ≤ 1e-3` is converged in a handful of terms.
pub fn rotated(c: &[f64], n: usize, m: usize, kappa: &[f64], t: f64) -> Vec<f64> {
    let multiply = |a: &[f64], rows: usize, b: &[f64]| matmul(a, b, rows, m, m);
    let mut exp: Vec<f64> = (0..m * m)
        .map(|at| if at % m == at / m { 1.0 } else { 0.0 })
        .collect();
    let mut term = exp.clone();
    for k in 1..30 {
        term = multiply(&term, m, kappa)
            .into_iter()
            .map(|v| v * t / f64::from(k))
            .collect();
        let size = max_abs(&term);
        for (e, v) in exp.iter_mut().zip(&term) {
            *e += v;
        }
        if size < 1e-20 {
            break;
        }
    }
    multiply(c, n, &exp)
}

/// Returns, for each of the tree's AOs, its row in the fixture's `c`.
///
/// The orders differ: PySCF orders an atom's shells by angular momentum,
/// where the tree keeps the BSE document's order, so 6-31G's sp shells, `1s
/// 2s 2p 3s 3p` here, are `1s 2s 3s 2p 3p` there (cc-pVDZ's are sorted
/// already, and the two agree). Within a shell the functions agree.
pub fn pyscf_rows(basis: &BasisSet) -> Vec<usize> {
    let shells = basis.shells();
    let mut tree = Vec::new();
    let mut at = 0;
    for shell in shells {
        let width = shell.function_count_sphe() as usize;
        tree.push((shell.center(), shell.angular_momentum(), at, width));
        at += width;
    }
    // PySCF's order: atom by atom, each atom's shells stably by l.
    let mut pyscf = Vec::new();
    let mut start = 0;
    while start < tree.len() {
        let centre = tree[start].0;
        let mut end = start;
        while end < tree.len() && tree[end].0 == centre {
            end += 1;
        }
        let mut atom: Vec<_> = tree[start..end].to_vec();
        atom.sort_by_key(|shell| shell.1);
        pyscf.extend(atom);
        start = end;
    }
    let mut row_of = vec![0; at];
    let mut row = 0;
    for &(_, _, from, width) in &pyscf {
        for k in 0..width {
            row_of[from + k] = row + k;
        }
        row += width;
    }
    row_of
}

/// `S² x` over the full layout's determinants, `I_α n_β + I_β`:
/// `S_z (S_z + 1) + N_β − Σ_pq E^β_qp E^α_pq`, at `S_z = 0`; at another
/// S_z, S² less its `S_z (S_z + 1)`.
pub fn spin_square(alpha: &StringSet, beta: &StringSet, x: &[f64]) -> Vec<f64> {
    let nb = beta.count();
    let mut y: Vec<f64> = x.iter().map(|v| beta.n_electrons() as f64 * v).collect();
    for ia in 0..alpha.count() {
        for ra in alpha.replacements(ia) {
            for ib in 0..nb {
                let value = x[ia * nb + ib];
                for rb in beta.replacements(ib) {
                    if rb.p == ra.q && rb.q == ra.p {
                        let to = ra.target as usize * nb + rb.target as usize;
                        y[to] -= f64::from(ra.sign) * f64::from(rb.sign) * value;
                    }
                }
            }
        }
    }
    y
}

/// Returns the part of every `dim` column of `x` at the least spin S = S_z,
/// a singlet at N_α = N_β and a doublet at N_α = N_β + 1.
///
/// It is `(S² − λ₁)(S² − λ₂) / ((λ − λ₁)(λ − λ₂))`, λ = S (S + 1) and λ_k
/// S + k's, the projector where the space's spins are S, S + 1 and S + 2 (up
/// to four open shells past S_z's).
pub fn singlet(alpha: &StringSet, beta: &StringSet, x: &[f64]) -> Vec<f64> {
    let dim = alpha.count() * beta.count();
    let spin = 0.5 * (alpha.n_electrons() as f64 - beta.n_electrons() as f64);
    let [l, l1, l2] = [0.0, 1.0, 2.0].map(|k| (spin + k) * (spin + k + 1.0));
    let scale = (l - l1) * (l - l2);
    // `spin_square` less S² by λ: S² − λ_k is it plus (λ − λ_k).
    let [k1, k2] = [l - l1, l - l2];
    x.chunks(dim)
        .flat_map(|col| {
            let s1 = spin_square(alpha, beta, col);
            let t: Vec<f64> = s1.iter().zip(col).map(|(s, c)| s + k1 * c).collect();
            let s2 = spin_square(alpha, beta, &t);
            s2.iter()
                .zip(&t)
                .map(|(s, t)| (s + k2 * t) / scale)
                .collect::<Vec<f64>>()
        })
        .collect()
}
