//! A pair's PNO stage backwards (#5754; `../README.md`, "The gradient",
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
//! - [`density`]: of D, through the semicanonical amplitudes.
//!
//! `notes/pno.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_dlpno_mp2::linalg::matmul;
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
    for nu in 0..n {
        for mu in 0..n {
            out.fock[mu + nu * n] -= 0.5 * (product[mu + nu * n] + product[nu + mu * n]);
        }
    }
}

/// `y += a x`.
fn add(y: &mut [f64], a: f64, x: &[f64]) {
    y.iter_mut().zip(x).for_each(|(y, x)| *y += a * x);
}

/// `⟨A, B⟩ = Σ_ab A_ab B_ab`.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
