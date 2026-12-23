//! A pair's PNO stage backwards (#5754, #5755; `../README.md`, "The gradient",
//! "The PNOs"), against `fb_dlpno_mp2::pno`.
//!
//! The forward pass takes a pair's [`Input`] (K, ε, `F_ii`, `F_jj`) to its
//! pair density D, D to the PNOs `(d, e)`, and those to `dᵀ K d` and
//! `ΔE_PNO`. Backwards, each function adds to the adjoints it is handed,
//! [`InputAdjoint`] and [`PnoAdjoint`]:
//!
//! - [`exchange`]: of `dᵀ K d`;
//! - [`pair_energy`] and [`correction`]: of the semicanonical pair energy in
//!   the PNOs and of `ΔE_PNO`, at given `(d, e)`;
//! - [`absorb_fock`]: `f̄` into `d̄` and `φ̄`, which leaves an energy's `d̄`
//!   symmetric over the kept PNOs;
//! - [`subspace`]: of the kept space, `d̄` to `D̄`, then all there is;
//! - [`density`]: of D, through the semicanonical amplitudes.
//!
//! [`canonical`] is the rest of the Jacobian of `(D, ε) → (d, e)`, the
//! rotation among the kept PNOs; an energy never needs it.
//!
//! `notes/pno.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_dlpno_mp2::linalg::{eigh, matmul};
use fb_dlpno_mp2::pno::{Pnos, amplitudes, contravariant, pair_density};

/// What the PNO stage of one pair is a function of, in its domain's
/// quasi-canonical PAOs.
#[derive(Clone, Copy, Debug)]
pub struct Input<'a> {
    /// The pair's LMOs, i ≤ j.
    pub pair: [usize; 2],
    /// `K^ij`, column-major `n × n`.
    pub exchange: &'a [f64],
    /// The PAO energies ε, `n` of them.
    pub energies: &'a [f64],
    /// `F_ii`.
    pub f_ii: f64,
    /// `F_jj`.
    pub f_jj: f64,
}

impl Input<'_> {
    /// i = j, where the forward functions carry `1 / (1 + δ_ij)`.
    fn diagonal(&self) -> bool {
        self.pair[0] == self.pair[1]
    }
}

/// The adjoint of an [`Input`].
#[derive(Clone, Debug)]
pub struct InputAdjoint {
    /// `K̄`, `n × n`.
    pub exchange: Vec<f64>,
    /// `φ̄` of the whole PAO Fock block φ, column-major `n × n`, symmetric,
    /// at `φ = diag(ε)`, which is all an [`Input`] holds of it: what
    /// carries the domain's PAOs back with no `1 / (ε_a − ε_b)`.
    pub fock: Vec<f64>,
    /// `F̄_ii`; for i = j the element's adjoint is this plus
    /// [`InputAdjoint::f_jj`].
    pub f_ii: f64,
    /// `F̄_jj`.
    pub f_jj: f64,
}

impl InputAdjoint {
    /// Zero, over `n` PAOs.
    #[must_use]
    pub fn zeros(n: usize) -> InputAdjoint {
        InputAdjoint {
            exchange: vec![0.0; n * n],
            fock: vec![0.0; n * n],
            f_ii: 0.0,
            f_jj: 0.0,
        }
    }

    /// `ε̄`: the diagonal of [`InputAdjoint::fock`].
    #[must_use]
    pub fn energies(&self) -> Vec<f64> {
        let n = self.fock.len().isqrt();
        (0..n).map(|a| self.fock[a + a * n]).collect()
    }
}

/// The adjoint of a pair's PNOs, `m` of them over `n` PAOs.
#[derive(Clone, Debug)]
pub struct PnoAdjoint {
    /// `d̄`, laid out as `Pnos::transform`, `n × m`.
    pub transform: Vec<f64>,
    /// `f̄` of the whole virtual Fock block `f = dᵀ diag(ε) d`, column-major
    /// `m × m`, symmetric. At a fixed d the PNO energies' adjoint `ē` is its
    /// diagonal.
    pub fock: Vec<f64>,
}

impl PnoAdjoint {
    /// Zero, for the PNOs `pnos`.
    #[must_use]
    pub fn zeros(pnos: &Pnos) -> PnoAdjoint {
        PnoAdjoint {
            transform: vec![0.0; pnos.n * pnos.len()],
            fock: vec![0.0; pnos.len() * pnos.len()],
        }
    }
}

/// The adjoint of `dᵀ K d` ([`Pnos::exchange`]) from its `carried_bar`,
/// `m × m`: `K̄ += d X̄ dᵀ` and `d̄ += K d X̄ᵀ + Kᵀ d X̄`, `X̄` being
/// `carried_bar`.
#[debug_requires(eq!(input.exchange.len(), pnos.n * pnos.n), "the exchange block is n × n")]
#[debug_requires(eq!(carried_bar.len(), pnos.len() * pnos.len()), "carried_bar is m × m")]
#[debug_requires(eq!(out.exchange.len(), pnos.n * pnos.n), "out's exchange block is n × n")]
#[debug_requires(eq!(pno_out.transform.len(), pnos.n * pnos.len()), "pno_out's transform is n × m")]
pub fn exchange(
    input: &Input<'_>,
    pnos: &Pnos,
    carried_bar: &[f64],
    out: &mut InputAdjoint,
    pno_out: &mut PnoAdjoint,
) {
    let (n, m) = (pnos.n, pnos.len());
    let (k, d) = (input.exchange, &pnos.transform);
    let d_x = matmul(d, (n, m), false, carried_bar, (m, m), false);
    let d_xt = matmul(d, (n, m), false, carried_bar, (m, m), true);
    let k_bar = matmul(&d_x, (n, m), false, d, (n, m), true);
    add(&mut out.exchange, 1.0, &k_bar);
    let first = matmul(k, (n, n), false, &d_xt, (n, m), false);
    let second = matmul(k, (n, n), true, &d_x, (n, m), false);
    add(&mut pno_out.transform, 1.0, &first);
    add(&mut pno_out.transform, 1.0, &second);
}

/// The adjoint of the semicanonical pair energy in the PNOs
/// ([`Pnos::pair_energy`]) at given `(d, e)`, its own adjoint being
/// `energy_bar`: with T its amplitudes, `2 T̃` through [`exchange`],
/// `f̄ += D[T]` and `F̄_ii`, `F̄_jj −= ⟨T̃, T⟩`.
#[debug_requires(eq!(input.exchange.len(), pnos.n * pnos.n), "the exchange block is n × n")]
#[debug_requires(eq!(pno_out.fock.len(), pnos.len() * pnos.len()), "pno_out's Fock block is m × m")]
pub fn pair_energy(
    input: &Input<'_>,
    pnos: &Pnos,
    energy_bar: f64,
    out: &mut InputAdjoint,
    pno_out: &mut PnoAdjoint,
) {
    let (m, diagonal) = (pnos.len(), input.diagonal());
    let k = pnos.exchange(input.exchange);
    let t = amplitudes(&k, &pnos.energies, input.f_ii, input.f_jj);
    let tilde = contravariant(&t, m, diagonal);
    let k_bar: Vec<f64> = tilde.iter().map(|x| 2.0 * energy_bar * x).collect();
    exchange(input, pnos, &k_bar, out, pno_out);
    add(
        &mut pno_out.fock,
        energy_bar,
        &pair_density(&t, m, diagonal),
    );
    let norm = energy_bar * dot(&tilde, &t);
    out.f_ii -= norm;
    out.f_jj -= norm;
}

/// The adjoint of `ΔE_PNO(ij) = ε_ij[PAO] − ε_ij[PNO]` at given `(d, e)`,
/// its own adjoint being one: the pair energy's partials in the PAOs, less
/// [`pair_energy`]'s in the PNOs.
#[debug_requires(eq!(input.exchange.len(), pnos.n * pnos.n), "the exchange block is n × n")]
#[debug_requires(eq!(input.energies.len(), pnos.n), "one energy per PAO")]
#[debug_requires(eq!(out.fock.len(), pnos.n * pnos.n), "out's Fock block is n × n")]
pub fn correction(
    input: &Input<'_>,
    pnos: &Pnos,
    out: &mut InputAdjoint,
    pno_out: &mut PnoAdjoint,
) {
    let n = pnos.n;
    let t = amplitudes(input.exchange, input.energies, input.f_ii, input.f_jj);
    let tilde = contravariant(&t, n, input.diagonal());
    add(&mut out.exchange, 2.0, &tilde);
    add(&mut out.fock, 1.0, &pair_density(&t, n, input.diagonal()));
    let norm = dot(&tilde, &t);
    out.f_ii -= norm;
    out.f_jj -= norm;
    pair_energy(input, pnos, -1.0, out, pno_out);
}

/// The smallest eigenvalue gap divided by, relative to the largest
/// eigenvalue.
const GAP: f64 = 1e-10;

/// Takes the PNO Fock block's adjoint through `f = dᵀ φ d` at a moving d,
/// `φ = diag(energies)`: `d̄ += 2 φ d f̄`, `φ̄ += d f̄ dᵀ`, the whole matrix,
/// into `fock_bar`, and `f̄` left zero.
///
/// For an energy that a rotation of the PNOs carrying K, the overlaps and
/// `f` along leaves unchanged, `dᵀ d̄` is symmetric after it, and
/// [`subspace`] of `d̄` is the whole response of `(d, e)` to D.
#[debug_requires(eq!(energies.len(), pnos.n), "one energy per PAO")]
#[debug_requires(eq!(fock_bar.len(), pnos.n * pnos.n), "fock_bar is n × n")]
#[debug_requires(eq!(pno_bar.fock.len(), pnos.len() * pnos.len()), "f̄ is m × m")]
#[debug_requires(eq!(pno_bar.transform.len(), pnos.n * pnos.len()), "d̄ is n × m")]
pub fn absorb_fock(energies: &[f64], pnos: &Pnos, pno_bar: &mut PnoAdjoint, fock_bar: &mut [f64]) {
    let (n, m) = (pnos.n, pnos.len());
    let d = &pnos.transform;
    let df = matmul(d, (n, m), false, &pno_bar.fock, (m, m), false);
    add(fock_bar, 1.0, &matmul(&df, (n, m), false, d, (n, m), true));
    for a in 0..m {
        for mu in 0..n {
            pno_bar.transform[mu + a * n] += 2.0 * energies[mu] * df[mu + a * n];
        }
    }
    pno_bar.fock.fill(0.0);
}

/// `D̄`, symmetric `n × n`, of the kept space's response to D at a fixed
/// count ([`Pnos::at_count`], whose `density` and PNOs these are): a kept
/// eigenvector `u_a` moves along a dropped `u_x` by
/// `u_xᵀ dD u_a / (n_a − n_x)`, the recanonicalization held. Zero when
/// nothing is dropped. It reads `transform_bar`, `d̄`, only along the
/// dropped eigenvectors.
///
/// # Errors
///
/// [`Error::numerical`], naming `pair` and the two occupations, if the
/// smallest kept and the largest dropped are within `1e-10` of the largest
/// occupation; and if the eigendecomposition does not converge.
#[debug_requires(eq!(density.len(), pnos.n * pnos.n), "density is n × n")]
#[debug_requires(eq!(transform_bar.len(), pnos.n * pnos.len()), "transform_bar is n × m")]
pub fn subspace(
    pair: [usize; 2],
    density: &[f64],
    pnos: &Pnos,
    transform_bar: &[f64],
) -> Result<Vec<f64>> {
    let (n, m) = (pnos.n, pnos.len());
    let dropped = n - m;
    if m == 0 || dropped == 0 {
        return Ok(vec![0.0; n * n]);
    }
    // Ascending: the dropped eigenvectors X first, then the kept U.
    let (values, vectors) = eigh(density, n)?;
    let (x, u) = vectors.split_at(n * dropped);
    let (n_kept, n_dropped, n_max) = (values[dropped], values[dropped - 1], values[n - 1]);
    if n_kept - n_dropped <= GAP * n_max.abs() {
        return Err(Error::numerical(format!(
            "pair ({}, {}): the smallest kept occupation {n_kept:e} and the largest dropped \
             {n_dropped:e} are within {GAP:e} of the largest, {n_max:e}: the PNOs have no \
             derivative at this count",
            pair[0], pair[1]
        )));
    }
    // d = U W, so W = Uᵀ d, and M = Xᵀ d̄ Wᵀ over the gaps.
    let w = matmul(u, (n, m), true, &pnos.transform, (n, m), false);
    let along = matmul(x, (n, dropped), true, transform_bar, (n, m), false);
    let mut rotation = matmul(&along, (dropped, m), false, &w, (m, m), true);
    for (a, column) in rotation.chunks_exact_mut(dropped).enumerate() {
        for (value, n_x) in column.iter_mut().zip(&values) {
            *value /= values[dropped + a] - n_x;
        }
    }
    // sym(X M Uᵀ).
    let xm = matmul(x, (n, dropped), false, &rotation, (dropped, m), false);
    let half = matmul(&xm, (n, m), false, u, (n, m), true);
    let mut density_bar = vec![0.0; n * n];
    add_symmetrized(&mut density_bar, 1.0, &half, n);
    Ok(density_bar)
}

/// `(D̄, φ̄)` of the recanonicalization's response at a fixed count, the
/// PNOs as eigenvectors of `dᵀ φ d`: the rotation among them, from
/// the antisymmetric part of `dᵀ d̄` over `e_b − e_a`, and `e` itself.
/// Added to [`subspace`]'s `D̄`, it completes the transposed Jacobian of
/// `(D, φ) → (d, e)`, ε being φ's diagonal.
///
/// The gradient does not call it: `e_a − e_b` can be as small as it likes
/// there, and [`absorb_fock`] takes this rotation with no denominator.
///
/// # Errors
///
/// [`Error::numerical`], naming `pair` and the two energies, if two
/// neighbouring PNO energies are within `1e-10` of the largest PAO energy;
/// and as [`subspace`].
#[debug_requires(eq!(energies.len(), pnos.n), "one energy per PAO")]
#[debug_requires(eq!(transform_bar.len(), pnos.n * pnos.len()), "transform_bar is n × m")]
#[debug_requires(eq!(energies_bar.len(), pnos.len()), "energies_bar is m")]
pub fn canonical(
    pair: [usize; 2],
    density: &[f64],
    energies: &[f64],
    pnos: &Pnos,
    transform_bar: &[f64],
    energies_bar: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let (n, m) = (pnos.n, pnos.len());
    let scale = energies.iter().fold(0.0_f64, |s, e| s.max(e.abs()));
    if let Some(e) = pnos
        .energies
        .windows(2)
        .find(|e| e[1] - e[0] <= GAP * scale)
    {
        return Err(Error::numerical(format!(
            "pair ({}, {}): the PNO energies {:e} and {:e} are within {GAP:e} of the largest PAO \
             energy, {scale:e}: the canonical PNOs have no derivative",
            pair[0], pair[1], e[0], e[1]
        )));
    }
    // d_b moves along d_a by (dᵀ φ d)'s change over e_b − e_a, and
    // e_a by its diagonal: the Fock block's adjoint, symmetrized.
    let dd = matmul(&pnos.transform, (n, m), true, transform_bar, (n, m), false);
    let e = &pnos.energies;
    let mut bar = PnoAdjoint::zeros(pnos);
    for b in 0..m {
        for a in 0..m {
            bar.fock[a + b * m] = if a == b {
                energies_bar[a]
            } else {
                0.5 * (dd[a + b * m] - dd[b + a * m]) / (e[b] - e[a])
            };
        }
    }
    let mut fock_bar = vec![0.0; n * n];
    absorb_fock(energies, pnos, &mut bar, &mut fock_bar);
    let density_bar = subspace(pair, density, pnos, &bar.transform)?;
    Ok((density_bar, fock_bar))
}

/// The adjoint of the pair density D of the semicanonical amplitudes, from
/// the symmetric `density_bar`, `n × n`.
#[debug_requires(eq!(input.exchange.len(), density_bar.len()), "the exchange block is n × n")]
#[debug_requires(
    eq!(density_bar.len(), input.energies.len() * input.energies.len()),
    "density_bar is n × n"
)]
#[debug_requires(eq!(out.exchange.len(), density_bar.len()), "out's exchange block is n × n")]
#[debug_requires(eq!(out.fock.len(), density_bar.len()), "out's Fock block is n × n")]
pub fn density(input: &Input<'_>, density_bar: &[f64], out: &mut InputAdjoint) {
    let n = input.energies.len();
    let t = amplitudes(input.exchange, input.energies, input.f_ii, input.f_jj);
    let tilde = contravariant(&t, n, input.diagonal());
    // T̄ = 2 (T̃ D̄ + D̄ T̃).
    let mut t_bar = matmul(&tilde, (n, n), false, density_bar, (n, n), false);
    let second = matmul(density_bar, (n, n), false, &tilde, (n, n), false);
    add(&mut t_bar, 1.0, &second);
    // Through φ T + T φ − (F_ii + F_jj) T = −K: λ = T̄ / Δ at a diagonal φ.
    let shift = input.f_ii + input.f_jj;
    let mut lambda = t_bar;
    for nu in 0..n {
        for mu in 0..n {
            lambda[mu + nu * n] *= 2.0 / (input.energies[mu] + input.energies[nu] - shift);
        }
    }
    add(&mut out.exchange, -1.0, &lambda);
    let total = dot(&lambda, &t);
    out.f_ii += total;
    out.f_jj += total;
    // −sym(λ Tᵀ + λᵀ T).
    let mut product = matmul(&lambda, (n, n), false, &t, (n, n), true);
    let second = matmul(&lambda, (n, n), true, &t, (n, n), false);
    add(&mut product, 1.0, &second);
    add_symmetrized(&mut out.fock, -1.0, &product, n);
}

/// `y += a x`.
fn add(y: &mut [f64], a: f64, x: &[f64]) {
    y.iter_mut().zip(x).for_each(|(y, x)| *y += a * x);
}

/// `y += a (X + Xᵀ) / 2`, X `n × n`.
fn add_symmetrized(y: &mut [f64], a: f64, x: &[f64], n: usize) {
    for nu in 0..n {
        for mu in 0..n {
            y[mu + nu * n] += 0.5 * a * (x[mu + nu * n] + x[nu + mu * n]);
        }
    }
}

/// `⟨A, B⟩ = Σ_ab A_ab B_ab`.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
