//! The two-component SCF: a general Hartree-Fock over complex spinors with
//! any Hermitian core Hamiltonian and any occupations (#6172;
//! `notes/ghf.md` is the account).
//!
//! [`ghf`] solves `F C = S C ε` with `F = h + J − K` of `D = C f C†`, every
//! matrix two-component in [`crate::spinor_x2c`]'s order, `S` read as
//! `1 ⊗ S`, `J` and `K` [`crate::spinor_jk`]'s, and the energy
//!
//! ```text
//! E = Re tr(D h) + ½ Re tr[D (J − K)] + E_nuc.
//! ```
//!
//! The core Hamiltonian is the caller's:
//! [`crate::spinor_x2c::spinor_core_hamiltonian`], the same decoupled atom
//! by atom or with a screened spin-orbit term, or `1 ⊗ h` of a spin-free
//! one, for which a closed shell is `fb_host_scf::rhf`'s.
//!
//! **The occupations** are an argument: `f_i` in [0, 1] for the spinors in
//! ascending energy, every spinor past the slice empty, reapplied by
//! position on each turn. [`aufbau`] fills the lowest; [`averaged_shell`]
//! puts a fraction of an electron in each spinor of an open shell, 5/6 in
//! each of the six p spinors of Br or I and 1/6 for Tl, which keeps an
//! atom's density spherical. **At fractional occupations the energy is the
//! functional of the averaged density, not the energy of any state**: `D`
//! is no determinant's, and `½ tr[D (J − K)]` pairs each open spinor with
//! its own fraction. The orbitals are what such a run is for; the states
//! over them are [`crate::spinor_ci`]'s.
//!
//! **The guess** is a density of the caller's, normally
//! `spin_diagonal(D) / 2` of an `fb_host_scf::rhf` over the spin-free `h`,
//! or of the SAD density (`fb_stamps::sad_density`) for an atom, whose open
//! shell the RHF refuses. Only its part in the orthogonalizer's space is
//! used. No Kramers restriction is imposed on it or on any turn.
//!
//! **The loop** is `fb_host_scf::rhf`'s in the orthonormal basis: the
//! canonical orthogonalizer `X = 1 ⊗ N U λ^{−1/2}` over the eigenvalues above
//! [`EIGENVALUE_FLOOR`] of `N S N`, the overlap of the functions normalized
//! (a tree function is not: the x2c sets' norms spread `cond(S)` by orders
//! of magnitude, and the core virtuals lose the digits), and
//! `P = X† S D S X`, `D = X P X†`. A turn
//! builds `F' = X† F X` and `E` of its `D`; the residual is `[F', P]`,
//! which is `X† (F D S − S D F) X`; under [`Options::tolerance`] the run
//! has converged, else `F'` is extrapolated (Pulay's DIIS over
//! [`Options::diis_history`] pairs) and diagonalized for the next `P`. The
//! residual's rotations between two spinors of the same occupation vanish,
//! so at fractional occupations those of the open shell with the core are
//! converged too. At convergence `D`, `F` and `E` are the last build's and
//! `C`, `ε` that `F`'s own eigenpairs.
//!
//! **The DIIS coefficients** are real, so the extrapolated `F'` is Hermitian:
//! the residuals are anti-Hermitian, and `tr(e_i† e_j)` of two such is real.
//! They are `c ∝ G⁻¹ 1` of that Gram matrix, solved over `G` scaled to a
//! unit diagonal, its eigenvalues under 1e-14 of the largest left out.

use contracts::debug_requires;
use faer::{Mat, MatRef, c64};
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le};
use fb_host_scf::jk::Fit;
use fb_host_scf::rhf::EIGENVALUE_FLOOR;

use crate::linalg::{eigh, eigh_hermitian};
use crate::spinor_jk::jk;

/// The eigenvalues of the scaled DIIS Gram matrix, over its largest, under
/// which a direction is left out.
const GRAM_FLOOR: f64 = 1e-14;

/// What [`ghf`] runs with; the defaults are `fb_host_scf::rhf::Options`'.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// The largest modulus of an element of `X† (F D S − S D F) X` under
    /// which the SCF has converged. Default 1e-9.
    pub tolerance: f64,
    /// The most Fock builds. Default 100.
    pub max_iterations: usize,
    /// The DIIS subspace's size. Default 8.
    pub diis_history: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            tolerance: 1e-9,
            max_iterations: 100,
            diis_history: 8,
        }
    }
}

/// A converged two-component SCF over `n` functions. Every matrix is
/// column-major; `nmo` is the spinor count, twice the orthogonalizer's.
#[derive(Clone, Debug)]
pub struct Ghf {
    /// The total energy, nuclear repulsion included, hartree; at fractional
    /// occupations the averaged density's, no state's (the module's "The
    /// occupations").
    pub energy: f64,
    /// The spinors, `2n × nmo`, `C† (1 ⊗ S) C = 1`, in the order of
    /// `spinor_energies`.
    pub c: Vec<c64>,
    /// The spinor energies, ascending, `nmo` of them, hartree.
    pub spinor_energies: Vec<f64>,
    /// Every spinor's occupation, `nmo` of them: the caller's, then zeros.
    pub occupations: Vec<f64>,
    /// The density `D` the last Fock matrix was built from, `2n × 2n`;
    /// `C f C†` of the fields above to the tolerance over the gap.
    pub density: Vec<c64>,
    /// `h + J − K` of `density`, `2n × 2n`, unextrapolated.
    pub fock: Vec<c64>,
    /// The Fock builds taken, the last the converged one.
    pub iterations: usize,
}

impl Ghf {
    /// The spinor count, `nmo`.
    #[must_use]
    pub fn nmo(&self) -> usize {
        self.spinor_energies.len()
    }

    /// The energy-weighted density `W = C f ε C†`, `2n × 2n`, what the
    /// overlap's derivative is contracted with in a gradient.
    #[must_use]
    pub fn energy_weighted_density(&self) -> Vec<c64> {
        let weights: Vec<f64> = self
            .occupations
            .iter()
            .zip(&self.spinor_energies)
            .map(|(f, e)| f * e)
            .collect();
        let rows = self.c.len() / self.nmo();
        let c = MatRef::from_column_major_slice(&self.c, rows, self.nmo());
        to_vec(weighted_outer(c, &weights).as_ref())
    }
}

/// The occupations of `electrons` electrons in the lowest spinors.
#[must_use]
pub fn aufbau(electrons: usize) -> Vec<f64> {
    vec![1.0; electrons]
}

/// The occupations of an open shell averaged over its spinors: `core`
/// spinors filled, then `electrons / shell` in each of the next `shell`.
/// Br is `averaged_shell(30, 6, 5)`, I `averaged_shell(48, 6, 5)`, Tl
/// `averaged_shell(80, 6, 1)`.
#[must_use]
#[debug_requires(shell > 0, "the shell has a spinor")]
#[debug_requires(le!(electrons, shell), "a spinor holds one electron")]
pub fn averaged_shell(core: usize, shell: usize, electrons: usize) -> Vec<f64> {
    let mut occupations = vec![1.0; core];
    occupations.resize(core + shell, electrons as f64 / shell as f64);
    occupations
}

/// The two-component Hartree-Fock over the Hermitian core Hamiltonian
/// `core` (`2n × 2n`), the overlap `s` (real, `n × n`) and the fitted
/// integrals `fit`, from the Hermitian density `guess` (`2n × 2n`), with
/// `occupations[i]` electrons in the `i`-th lowest spinor (the module's
/// "The occupations"; `n = fit.nao()`).
///
/// # Errors
///
/// - [`Error::numerical`] if the orthogonalizer keeps fewer spinors than
///   `occupations` has, or an eigensolve fails;
/// - [`Error::max_iterations_exceeded`] if the residual is not under
///   `options.tolerance` after `options.max_iterations` builds.
#[debug_requires(eq!(core.len(), 4 * fit.nao() * fit.nao()), "core is 2n × 2n")]
#[debug_requires(eq!(guess.len(), 4 * fit.nao() * fit.nao()), "guess is 2n × 2n")]
#[debug_requires(eq!(s.len(), fit.nao() * fit.nao()), "s is n × n")]
#[debug_requires(is_hermitian(core, 2 * fit.nao()), "core is Hermitian")]
#[debug_requires(is_hermitian(guess, 2 * fit.nao()), "guess is Hermitian")]
#[debug_requires(
    occupations.iter().all(|f| (0.0..=1.0).contains(f)),
    "an occupation is within [0, 1]"
)]
#[debug_requires(options.diis_history >= 1, "the DIIS keeps one pair at least")]
pub fn ghf(
    core: &[c64],
    s: &[f64],
    fit: &Fit,
    nuclear_repulsion: f64,
    occupations: &[f64],
    guess: &[c64],
    options: &Options,
) -> Result<Ghf> {
    let m = 2 * fit.nao();
    let (x, sx) = orthogonalizer(s, fit.nao())?;
    let nmo = x.ncols();
    if nmo < occupations.len() {
        return Err(Error::numerical(format!(
            "the orthogonalizer keeps {nmo} of {m} spinors, fewer than the {} occupations",
            occupations.len()
        )));
    }
    let occupations: Vec<f64> = (0..nmo)
        .map(|i| occupations.get(i).copied().unwrap_or(0.0))
        .collect();
    let mut p = sx.adjoint() * MatRef::from_column_major_slice(guess, m, m) * &sx;
    let mut diis = Diis::new(options.diis_history);
    let mut last = f64::INFINITY;
    for iteration in 1..=options.max_iterations {
        let density = to_vec((&x * &p * x.adjoint()).as_ref());
        let (j, k) = jk(fit, &density);
        let g: Vec<c64> = j.iter().zip(&k).map(|(j, k)| j - k).collect();
        let energy =
            real_trace(&density, core) + 0.5 * real_trace(&density, &g) + nuclear_repulsion;
        let fock: Vec<c64> = core.iter().zip(&g).map(|(h, g)| h + g).collect();
        let f = x.adjoint() * MatRef::from_column_major_slice(&fock, m, m) * &x;
        // Exactly Hermitian: the core's rounding, amplified by X, would
        // stand in the residual at every turn.
        let f = Mat::from_fn(nmo, nmo, |i, j| (f[(i, j)] + f[(j, i)].conj()) * 0.5);
        let fp = &f * &p;
        let residual = &fp - fp.adjoint();
        last = largest(residual.as_ref());
        if last < options.tolerance {
            let (spinor_energies, y) = eigh_hermitian(&to_vec(f.as_ref()), nmo)?;
            let c = &x * MatRef::from_column_major_slice(&y, nmo, nmo);
            return Ok(Ghf {
                energy,
                c: to_vec(c.as_ref()),
                spinor_energies,
                occupations,
                density,
                fock,
                iterations: iteration,
            });
        }
        diis.push(f, residual);
        let (_, y) = eigh_hermitian(&to_vec(diis.extrapolate()?.as_ref()), nmo)?;
        p = weighted_outer(MatRef::from_column_major_slice(&y, nmo, nmo), &occupations);
    }
    Err(Error::max_iterations_exceeded(format!(
        "the GHF did not converge in {} Fock builds: the residual's largest element is {last:e}, \
         the tolerance {:e}",
        options.max_iterations, options.tolerance
    )))
}

/// `X = 1 ⊗ N U λ^{−1/2}`, `2n × nmo`, over the eigenvalues of `N S N` above
/// [`EIGENVALUE_FLOOR`], `N = diag(S)^{−1/2}`, and `(1 ⊗ S) X =
/// 1 ⊗ N⁻¹ U λ^{1/2}`.
fn orthogonalizer(s: &[f64], n: usize) -> Result<(Mat<c64>, Mat<c64>)> {
    let norms: Vec<f64> = (0..n).map(|i| s[i + n * i].sqrt()).collect();
    let scaled: Vec<f64> = (0..n * n)
        .map(|k| s[k] / (norms[k % n] * norms[k / n]))
        .collect();
    let (values, u) = eigh(&scaled, n)?;
    let kept: Vec<usize> = (0..n).filter(|&j| values[j] > EIGENVALUE_FLOOR).collect();
    let both_spins = |weight: &dyn Fn(usize, usize) -> f64| {
        Mat::from_fn(2 * n, 2 * kept.len(), |row, col| {
            let (i, j) = (row % n, kept[col % kept.len()]);
            if row / n == col / kept.len() {
                c64::new(u[i + n * j] * weight(i, j), 0.0)
            } else {
                c64::new(0.0, 0.0)
            }
        })
    };
    Ok((
        both_spins(&|i, j| 1.0 / (norms[i] * values[j].sqrt())),
        both_spins(&|i, j| norms[i] * values[j].sqrt()),
    ))
}

/// Pulay's DIIS over the last `cap` pairs `(F', e)`, real coefficients.
struct Diis {
    cap: usize,
    pairs: std::collections::VecDeque<(Mat<c64>, Mat<c64>)>,
}

impl Diis {
    fn new(cap: usize) -> Self {
        Diis {
            cap,
            pairs: std::collections::VecDeque::with_capacity(cap),
        }
    }

    fn push(&mut self, f: Mat<c64>, e: Mat<c64>) {
        if self.pairs.len() == self.cap {
            self.pairs.pop_front();
        }
        self.pairs.push_back((f, e));
    }

    /// `Σ c_i F'_i`, `c` minimizing `‖Σ c_i e_i‖` at `Σ c_i = 1`.
    fn extrapolate(&self) -> Result<Mat<c64>> {
        let newest = &self.pairs[self.pairs.len() - 1].0;
        let mut f = Mat::<c64>::zeros(newest.nrows(), newest.ncols());
        for (c, (fi, _)) in self.coefficients()?.into_iter().zip(&self.pairs) {
            f += fi * faer::Scale(c64::new(c, 0.0));
        }
        Ok(f)
    }

    /// The coefficients. With `N` the residuals' norms and `Ĝ = N⁻¹ G N⁻¹`,
    /// `G⁻¹ 1 = N⁻¹ Ĝ⁻¹ N⁻¹ 1`: the scaling keeps a small residual's row
    /// from reading as a null direction beside a large one's. The newest
    /// alone if every direction that sees `N⁻¹ 1` was left out.
    fn coefficients(&self) -> Result<Vec<f64>> {
        let m = self.pairs.len();
        let dot = |i: usize, j: usize| -> f64 {
            let (a, b) = (&self.pairs[i].1, &self.pairs[j].1);
            (0..a.ncols())
                .map(|col| {
                    a.col(col)
                        .iter()
                        .zip(b.col(col).iter())
                        .map(|(a, b)| a.re * b.re + a.im * b.im)
                        .sum::<f64>()
                })
                .sum()
        };
        let inverse_norms: Vec<f64> = (0..m).map(|i| dot(i, i).sqrt().recip()).collect();
        let gram: Vec<f64> = (0..m * m)
            .map(|k| inverse_norms[k % m] * dot(k % m, k / m) * inverse_norms[k / m])
            .collect();
        let (values, u) = eigh(&gram, m)?;
        let mut c = vec![0.0; m];
        for (value, u) in values.iter().zip(u.chunks_exact(m)) {
            if *value > GRAM_FLOOR * values[m - 1] {
                let along: f64 = u.iter().zip(&inverse_norms).map(|(u, n)| u * n).sum();
                for ((c, u), n) in c.iter_mut().zip(u).zip(&inverse_norms) {
                    *c += u * n * along / value;
                }
            }
        }
        let sum: f64 = c.iter().sum();
        if sum > 0.0 && sum.is_finite() {
            c.iter_mut().for_each(|c| *c /= sum);
        } else {
            c.fill(0.0);
            c[m - 1] = 1.0;
        }
        Ok(c)
    }
}

/// `C diag(w) C†`.
fn weighted_outer(c: MatRef<'_, c64>, weights: &[f64]) -> Mat<c64> {
    let occupied = weights.iter().rposition(|&w| w != 0.0).map_or(0, |i| i + 1);
    let c = c.subcols(0, occupied);
    let weighted = Mat::from_fn(c.nrows(), occupied, |i, j| c[(i, j)] * weights[j]);
    weighted * c.adjoint()
}

/// `Re tr(A B)` of two Hermitian column-major matrices, `Σ Re A_ij B_ij*`.
fn real_trace(a: &[c64], b: &[c64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| a.re * b.re + a.im * b.im)
        .sum()
}

/// The largest modulus.
fn largest(a: MatRef<'_, c64>) -> f64 {
    (0..a.ncols())
        .flat_map(|j| a.col(j).iter())
        .fold(0.0, |max, z| max.max(z.norm()))
}

/// Whether the column-major `m × m` `a` is Hermitian to 1e-8 of its largest
/// element: a wrong matrix, not one rounded.
fn is_hermitian(a: &[c64], m: usize) -> bool {
    let bar = 1e-8 * a.iter().fold(0.0_f64, |max, z| max.max(z.norm()));
    (0..m).all(|j| (0..=j).all(|i| (a[i + m * j] - a[j + m * i].conj()).norm() <= bar))
}

/// `m`'s elements, column-major.
fn to_vec(m: MatRef<'_, c64>) -> Vec<c64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        out.extend(m.col(j).iter().copied());
    }
    out
}
