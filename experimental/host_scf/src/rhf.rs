//! The closed-shell DF-RHF, from the SAD stamps by DIIS.
//!
//! [`rhf`] solves the Roothaan equations `F C = S C ε` of a closed-shell
//! molecule with `F = h + J − K/2` of `D = 2 C_occ C_occᵀ`, `J` and `K`
//! fitted ([`crate::jk`]), and returns the converged [`Scf`]; with
//! [`Options::exchange`] = x the exchange is `−(x/2) K`, the fraction a
//! Kohn-Sham functional keeps of it, the default 1. The
//! one-electron Hamiltonian `h` is the caller's matrix: [`core_hamiltonian`]
//! gives `T + V` from `fb-integrals-host`, and a prototype that replaces it
//! (X2C, a fixed external field) passes its own.
//!
//! **The choices are the tree's SCF's** (`fb-scf`, the `guess` step of
//! `fb-steps`):
//!
//! - **The start** is the SAD density, `fb_stamps::sad_density` over the
//!   compiled-in stamps (`fb_io::sad::builtin_sad_density`), taken only for
//!   a basis resolved by name, as the `guess` step takes it; its first Fock
//!   matrix is the loop's first build.
//! - **The orthogonalizer** drops every eigenvalue of S at or below
//!   [`EIGENVALUE_FLOOR`], `fb-scf`'s (the C++ tree's
//!   `kOrthogonalizeEigenvalueFloor`), 1e-10. The tree's is symmetric,
//!   `S^{-1/2}` over the kept directions; this one is canonical,
//!   `X = U_kept λ_kept^{-1/2}`, `nao × nmo`, so a dropped direction leaves
//!   the orbital space rather than standing in it as a zero, and `C` is
//!   `nao × nmo`.
//! - **DIIS** is Pulay's (`fb-scf`'s default `accelerator = "cdiis"`): the
//!   residual `e = Xᵀ (F D S − S D F) X`, the extrapolated `F = Σ c_i F_i`
//!   over the last [`Options::diis_history`] pairs (the tree's default 8)
//!   by the bordered solve of `⟨e_i, e_j⟩`, the guess's pair kept; a pivot
//!   under 1e-14 makes the subspace singular and the newest `F` is taken
//!   alone, as `fb_recipes::diis_solve` does, but of the Gram over its
//!   largest diagonal (#5663): an absolute pivot reads every subspace as
//!   singular once `‖e‖²` is under it, which turned the DIIS off near a
//!   1e-9 residual and stalled the overlap toy at 1e-10.
//!
//! **The loop.** Each turn builds `F` and the energy
//! `E = tr(D h) + ½ tr(D G) + E_nuc`, `G = J − K/2`, from the turn's `D`,
//! and its residual; it stops when the residual's largest element is under
//! [`Options::tolerance`] (1e-9, the issue's), else extrapolates and
//! diagonalizes `Xᵀ F X` for the next `D`. At convergence `D`, `F` and the
//! energy are the last build's (`F = F[D]` exactly), and `C`, `ε` that
//! `F`'s own eigenpairs, unextrapolated, so `2 C_occ C_occᵀ` is `D` to the
//! tolerance over the HOMO-LUMO gap. A run that does not converge in
//! [`Options::max_iterations`] builds is an error.
//!
//! **A term of the caller's** enters at one place: the loop takes a
//! turn's two-electron part `G` and its energy from one closure of `D`
//! alone (the private `Turn`), and a [`Hook`]'s matrix and energy are a
//! second addend there, so `F = h + J − K/2 + V[D]`,
//! `E = tr(D h) + ½ tr(D G) + E_term[D] + E_nuc`, and the residual and the
//! DIIS are over the full `F` ([`crate::hook`] is the contract).
//!
//! **The exchange fraction** x enters `G` alone: `G = J − (x/2) K`, so the
//! energy is `tr(D h) + ½ tr(D J) − (x/4) tr(D K) + E_term + E_nuc`. At
//! x = 0, a pure functional's, no K is built.
//!
//! **A long-range exchange**, a range-separated hybrid's: with
//! [`Options::long_range`] = `(ω, β)`, `G = J − ½ (x K + β K_lr)`, `K_lr` the
//! exchange of `erf(ω r) / r`, fitted in the same set over that operator's
//! own integrals and metric ([`Fit::with_operator`]). So x is the
//! short-range fraction of exact exchange and `x + β` the long-range one,
//! PySCF's `x*HF + β*LR_HF(ω)`. At `None` and at β = 0 nothing of it is
//! built.

use contracts::debug_requires;
use faer::{Mat, MatRef};
use fb_basis::BasisSet;
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_integrals_host::s_overlap::overlap;
use fb_integrals_host::t_kinetic::kinetic;
use fb_integrals_host::v_potential_en::{point_charges, potential_en};
use fb_io::sad::builtin_sad_density;
use fb_stamps::{SadStampLookup, sad_density};

use crate::hook::Hook;
use crate::jk::{Fit, coulomb, jk, symmetric_exchange};
use crate::linalg::{eigh, unpack_lower};
use crate::three_center::Operator;

/// The eigenvalues of S at or below which a direction is dropped:
/// `fb_scf::EIGENVALUE_FLOOR` (a GPU crate this one cannot depend on).
pub const EIGENVALUE_FLOOR: f64 = 1e-10;

/// A DIIS pivot under which the subspace is singular:
/// `fb_recipes::diis_solve`'s, of the Gram over its largest diagonal.
const SINGULAR_PIVOT: f64 = 1e-14;

/// What [`rhf`] runs with.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// The largest element of `Xᵀ (F D S − S D F) X` under which the SCF
    /// has converged. Default 1e-9.
    pub tolerance: f64,
    /// The most Fock builds. Default 100, the tree's `[scf]
    /// max_iterations`.
    pub max_iterations: usize,
    /// The DIIS subspace's size. Default 8, the tree's `[scf]
    /// diis_history`.
    pub diis_history: usize,
    /// The fraction x of exact exchange in `F = h + J − (x/2) K` and its
    /// energy. Default 1, Hartree-Fock; at 0 no K is built.
    pub exchange: f64,
    /// `(ω, β)` of the long-range exchange `−(β/2) K_lr` of `erf(ω r) / r`
    /// beside it. Default `None`; [`rhf`] alone takes it.
    pub long_range: Option<(f64, f64)>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            tolerance: 1e-9,
            max_iterations: 100,
            diis_history: 8,
            exchange: 1.0,
            long_range: None,
        }
    }
}

/// The long-range exchange an SCF was built with.
#[derive(Clone, Debug)]
pub struct LongRange {
    /// The `ω` of `erf(ω r) / r`, bohr⁻¹.
    pub omega: f64,
    /// The fraction β of its exchange.
    pub beta: f64,
    /// The fit `K_lr` was built through.
    pub fit: Fit,
}

/// A converged closed-shell SCF. Every matrix is column-major; `nao` is
/// the basis's spherical count, `nmo` the orthogonalizer's kept count.
#[derive(Clone, Debug)]
pub struct Scf {
    /// The total energy, nuclear repulsion included, hartree.
    pub energy: f64,
    /// The orbitals, `nao × nmo`, `Cᵀ S C = 1`, in the order of
    /// `orbital_energies`.
    pub c: Vec<f64>,
    /// The orbital energies, ascending, `nmo` of them.
    pub orbital_energies: Vec<f64>,
    /// The density `D` the last Fock matrix was built from, `nao × nao`.
    pub density: Vec<f64>,
    /// The Fock matrix of `density`, `nao × nao`, unextrapolated.
    pub fock: Vec<f64>,
    /// The doubly occupied orbitals: the first `occupied` columns of `c`.
    pub occupied: usize,
    /// The Fock builds taken, the last the converged one.
    pub iterations: usize,
    /// The fraction of exact exchange `F` and the energy were built with,
    /// [`Options::exchange`].
    pub exchange: f64,
    /// The fit `F` was built through, for a later response.
    pub fit: Fit,
    /// The long-range exchange beside it, [`Options::long_range`]'s; `None`
    /// at a β of 0 too. The gradient takes it, no response does.
    pub long_range: Option<LongRange>,
}

impl Scf {
    /// The orbital count, `nmo`.
    #[must_use]
    pub fn nmo(&self) -> usize {
        self.orbital_energies.len()
    }
}

/// The core Hamiltonian `h = T + V` of `basis` (placed
/// `primitive_normalized()`) over `molecule`'s nuclei, column-major
/// `nao × nao`: `fb-integrals-host`'s kinetic and nuclear-attraction
/// matrices.
#[must_use]
pub fn core_hamiltonian(basis: &BasisSet, molecule: &Molecule) -> Vec<f64> {
    let n = basis.nao_sphe() as usize;
    let t = kinetic(basis);
    let v = potential_en(basis, &point_charges(molecule));
    let packed: Vec<f64> = t.iter().zip(&v).map(|(t, v)| t + v).collect();
    unpack_lower(n, &packed)
}

/// The closed-shell DF-RHF of `molecule` in `basis`, fitted in `aux` (both
/// placed `primitive_normalized()` on `molecule`, `basis` by name for the
/// SAD stamps), with the one-electron Hamiltonian `core` (column-major
/// `nao × nao`, symmetric; [`core_hamiltonian`] for `T + V`) and, if
/// given, a caller's density-dependent term `hook`, called once per Fock
/// build ([`crate::hook`]'s contract: its matrix is added to `F`, its
/// number to the energy as it stands).
///
/// # Panics
///
/// If `hook` returns a matrix that is not `nao × nao`.
///
/// # Errors
///
/// - [`Error::config`] for a molecule that is not a closed-shell singlet
///   (an odd electron count or a multiplicity other than 1);
/// - [`Error::numerical`] if the fit's metric or an eigensolve fails, or
///   the orthogonalizer keeps fewer orbitals than are occupied;
/// - [`Error::max_iterations_exceeded`] if the residual is not under
///   `options.tolerance` after `options.max_iterations` builds;
/// - the SAD guess's error (`fb_stamps::sad_density`).
#[debug_requires(
    eq!(core.len(), (basis.nao_sphe() as usize).pow(2)),
    "core is nao × nao"
)]
#[debug_requires(options.diis_history >= 1, "the DIIS keeps one pair at least")]
#[debug_requires(options.exchange.is_finite(), "the exchange fraction is finite")]
#[debug_requires(
    options.long_range.is_none_or(|(omega, beta)| omega.is_finite() && omega > 0.0 && beta.is_finite()),
    "the long-range ω is finite and above 0, its fraction finite"
)]
pub fn rhf(
    molecule: &Molecule,
    basis: &BasisSet,
    aux: &BasisSet,
    core: &[f64],
    mut hook: Option<&mut Hook<'_>>,
    options: &Options,
) -> Result<Scf> {
    let fit = Fit::new(basis, aux)?;
    let long_range = match options.long_range {
        Some((omega, beta)) if beta != 0.0 => Some(LongRange {
            omega,
            beta,
            fit: Fit::with_operator(basis, aux, Operator::LongRange { omega })?,
        }),
        _ => None,
    };
    let mut turn = |d: &[f64]| {
        let (mut g, mut energy) = two_electron(&fit, d, options.exchange);
        if let Some(LongRange { beta, fit, .. }) = &long_range {
            let k = symmetric_exchange(fit, d);
            for (g, k) in g.iter_mut().zip(&k) {
                *g -= 0.5 * beta * k;
            }
            energy -= 0.25 * beta * trace_product(d, &k);
        }
        if let Some(hook) = hook.as_mut() {
            let (v, term) = hook(d);
            assert_eq!(v.len(), g.len(), "the hook's matrix is nao × nao");
            for (g, v) in g.iter_mut().zip(&v) {
                *g += v;
            }
            energy += term;
        }
        (g, energy)
    };
    let solved = solve(molecule, basis, core, options, &mut turn)?;
    Ok(solved.with_fit(fit, options.exchange, long_range))
}

/// A turn's two-electron part and the hook's: from `D`, their Fock
/// contribution and their energy, which the loop adds to `h` and to
/// `tr(D h)`.
type Turn<'a> = dyn FnMut(&[f64]) -> (Vec<f64>, f64) + 'a;

/// `G = J − (x/2) K` of `D`, `x` the exchange fraction, and its energy
/// `½ tr(D G)`; at `x = 0` `G = J` and K is not built.
pub(crate) fn two_electron(fit: &Fit, d: &[f64], x: f64) -> (Vec<f64>, f64) {
    let g: Vec<f64> = if x == 0.0 {
        coulomb(fit, d)
    } else {
        let (j, k) = jk(fit, d);
        j.iter().zip(&k).map(|(j, k)| j - 0.5 * x * k).collect()
    };
    let energy = 0.5 * trace_product(d, &g);
    (g, energy)
}

/// [`Scf`] less its fits and exchange fraction, which [`rhf`] adds.
struct Solved {
    energy: f64,
    c: Vec<f64>,
    orbital_energies: Vec<f64>,
    density: Vec<f64>,
    fock: Vec<f64>,
    occupied: usize,
    iterations: usize,
}

impl Solved {
    fn with_fit(self, fit: Fit, exchange: f64, long_range: Option<LongRange>) -> Scf {
        Scf {
            energy: self.energy,
            c: self.c,
            orbital_energies: self.orbital_energies,
            density: self.density,
            fock: self.fock,
            occupied: self.occupied,
            iterations: self.iterations,
            exchange,
            fit,
            long_range,
        }
    }
}

/// The loop, its two-electron part `turn`'s.
fn solve(
    molecule: &Molecule,
    basis: &BasisSet,
    core: &[f64],
    options: &Options,
    turn: &mut Turn<'_>,
) -> Result<Solved> {
    let n = basis.nao_sphe() as usize;
    let occupied = occupied_count(molecule)?;
    let s = unpack_lower(n, &overlap(basis));
    let x = orthogonalizer(&s, n)?;
    let nmo = x.ncols();
    if nmo < occupied {
        return Err(Error::numerical(format!(
            "the orthogonalizer keeps {nmo} of {n} orbitals, fewer than the {occupied} occupied"
        )));
    }
    let mut d = guess(molecule, basis)?;
    let nuclear = nuclear_repulsion_energy(molecule);
    let s = view(&s, n, n).to_owned();
    let h = view(core, n, n);
    let mut diis = Diis::new(options.diis_history);
    let mut last = f64::INFINITY;
    for iteration in 1..=options.max_iterations {
        let (g, two_electron_energy) = turn(&d);
        let f = Mat::from_fn(n, n, |i, j| h[(i, j)] + g[i + n * j]);
        let energy = trace_product(&d, core) + two_electron_energy + nuclear;
        let dm = view(&d, n, n);
        let fds = &f * dm * &s;
        let residual = x.transpose() * (&fds - fds.transpose()) * &x;
        last = largest(residual.as_ref());
        if last < options.tolerance {
            let (orbital_energies, c) = roothaan(f.as_ref(), x.as_ref())?;
            return Ok(Solved {
                energy,
                c: to_vec(c.as_ref()),
                orbital_energies,
                density: d,
                fock: to_vec(f.as_ref()),
                occupied,
                iterations: iteration,
            });
        }
        diis.push(f, residual);
        let (_, c) = roothaan(diis.extrapolate().as_ref(), x.as_ref())?;
        let occ = c.subcols(0, occupied);
        d = to_vec((occ * occ.transpose() * 2.0).as_ref());
    }
    Err(Error::max_iterations_exceeded(format!(
        "the RHF did not converge in {} Fock builds: the residual's largest element is {last:e}, \
         the tolerance {:e}",
        options.max_iterations, options.tolerance
    )))
}

/// The SAD density, by the compiled-in stamps for a basis resolved by name.
pub(crate) fn guess(molecule: &Molecule, basis: &BasisSet) -> Result<Vec<f64>> {
    let baked: Option<SadStampLookup> = (!basis.name().is_empty()).then_some(builtin_sad_density);
    sad_density(basis, molecule.atoms(), baked)
}

/// The doubly occupied count of a closed-shell singlet.
fn occupied_count(molecule: &Molecule) -> Result<usize> {
    let electrons = molecule.electron_count();
    if molecule.multiplicity() != 1 || electrons % 2 != 0 || electrons < 0 {
        return Err(Error::config(format!(
            "the RHF takes a closed-shell singlet: {electrons} electrons at multiplicity {}",
            molecule.multiplicity()
        )));
    }
    Ok((electrons / 2) as usize)
}

/// The canonical orthogonalizer `X = U_kept λ_kept^{-1/2}`, `n × nmo`,
/// every eigenvalue of `s` above [`EIGENVALUE_FLOOR`] kept.
pub(crate) fn orthogonalizer(s: &[f64], n: usize) -> Result<Mat<f64>> {
    let (values, u) = eigh(s, n)?;
    let kept: Vec<usize> = (0..n).filter(|&j| values[j] > EIGENVALUE_FLOOR).collect();
    Ok(Mat::from_fn(n, kept.len(), |i, k| {
        let j = kept[k];
        u[i + n * j] / values[j].sqrt()
    }))
}

/// The eigenvalues, ascending, and orbitals `C = X Y` of `f` in the
/// orthonormal basis `x`: `Xᵀ F X Y = Y ε`.
pub(crate) fn roothaan(f: MatRef<'_, f64>, x: MatRef<'_, f64>) -> Result<(Vec<f64>, Mat<f64>)> {
    let nmo = x.ncols();
    let fx = x.transpose() * f * x;
    // Exactly symmetric: eigh reads the lower triangle.
    let fx = Mat::from_fn(nmo, nmo, |i, j| 0.5 * (fx[(i, j)] + fx[(j, i)]));
    let (values, y) = eigh(&to_vec(fx.as_ref()), nmo)?;
    Ok((values, x * view(&y, nmo, nmo)))
}

/// Pulay's DIIS over the last `cap` pairs `(F, e)`.
pub(crate) struct Diis {
    cap: usize,
    pairs: std::collections::VecDeque<(Mat<f64>, Mat<f64>)>,
}

impl Diis {
    pub(crate) fn new(cap: usize) -> Self {
        Diis {
            cap,
            pairs: std::collections::VecDeque::with_capacity(cap),
        }
    }

    pub(crate) fn push(&mut self, f: Mat<f64>, e: Mat<f64>) {
        if self.pairs.len() == self.cap {
            self.pairs.pop_front();
        }
        self.pairs.push_back((f, e));
    }

    /// `Σ c_i F_i`, `c` the bordered solve's of `⟨e_i, e_j⟩`; the newest
    /// `F` alone if the subspace is singular.
    pub(crate) fn extrapolate(&self) -> Mat<f64> {
        let m = self.pairs.len();
        let mut a = vec![vec![0.0; m + 1]; m + 1];
        for i in 0..m {
            for j in 0..=i {
                let (ei, ej) = (&self.pairs[i].1, &self.pairs[j].1);
                let dot: f64 = (0..ei.ncols())
                    .map(|c| {
                        ei.col(c)
                            .iter()
                            .zip(ej.col(c).iter())
                            .map(|(a, b)| a * b)
                            .sum::<f64>()
                    })
                    .sum();
                a[i][j] = dot;
                a[j][i] = dot;
            }
            a[i][m] = -1.0;
            a[m][i] = -1.0;
        }
        // The Gram over its largest diagonal: the same coefficients (the
        // border fixes their sum, so a scale moves the multiplier alone),
        // and a pivot measured against the subspace's own size, so a
        // residual near the tolerance does not read as singular.
        let scale = (0..m).fold(0.0_f64, |s, i| s.max(a[i][i]));
        if scale > 0.0 {
            for row in &mut a[..m] {
                for x in &mut row[..m] {
                    *x /= scale;
                }
            }
        }
        let mut b = vec![0.0; m + 1];
        b[m] = -1.0;
        let coefficients = solve_dense(a, b).unwrap_or_else(|| {
            let mut unit = vec![0.0; m + 1];
            unit[m - 1] = 1.0;
            unit
        });
        let newest = &self.pairs[m - 1].0;
        let mut f = Mat::<f64>::zeros(newest.nrows(), newest.ncols());
        for (c, (fi, _)) in coefficients.iter().zip(&self.pairs) {
            f += fi * *c;
        }
        f
    }
}

/// `a x = b` by Gaussian elimination with partial pivoting, `None` at a
/// pivot under [`SINGULAR_PIVOT`].
fn solve_dense(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let m = b.len();
    for k in 0..m {
        let p = (k..m).max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))?;
        if a[p][k].abs() < SINGULAR_PIVOT {
            return None;
        }
        a.swap(k, p);
        b.swap(k, p);
        let (pivot_rows, rest) = a.split_at_mut(k + 1);
        let (pivot, bk) = (&pivot_rows[k], b[k]);
        for (row, bi) in rest.iter_mut().zip(&mut b[k + 1..]) {
            let factor = row[k] / pivot[k];
            for (x, p) in row[k..].iter_mut().zip(&pivot[k..]) {
                *x -= factor * p;
            }
            *bi -= factor * bk;
        }
    }
    let mut x = vec![0.0; m];
    for k in (0..m).rev() {
        let tail: f64 = (k + 1..m).map(|j| a[k][j] * x[j]).sum();
        x[k] = (b[k] - tail) / a[k][k];
    }
    Some(x)
}

/// `tr(A B) = Σ A_ij B_ij` of two symmetric column-major matrices.
pub(crate) fn trace_product(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// The largest absolute element.
pub(crate) fn largest(a: MatRef<'_, f64>) -> f64 {
    (0..a.ncols())
        .flat_map(|j| a.col(j).iter().copied())
        .fold(0.0_f64, |m, x| m.max(x.abs()))
}

pub(crate) fn view(a: &[f64], nrows: usize, ncols: usize) -> MatRef<'_, f64> {
    MatRef::from_column_major_slice(a, nrows, ncols)
}

pub(crate) fn to_vec(m: MatRef<'_, f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        out.extend(m.col(j).iter().copied());
    }
    out
}
