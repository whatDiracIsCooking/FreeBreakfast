//! Foster–Boys localization of the valence occupied orbitals (#5525).
//!
//! [`localize`] takes the AO dipole integrals about an origin
//! ([`dipole_integrals`], `fb_integrals_host::r_moment` at order 1; the
//! origin is the centre of nuclear charge, [`charge_center`]), the valence
//! occupied coefficients and their canonical energies, and maximizes the
//! Boys functional `Σ_i |⟨i|r − O|i⟩|²` by Jacobi sweeps of 2×2 rotations,
//! each at its closed-form angle, until a sweep's largest angle is below
//! [`Options::tolerance`]. The start is the canonical orbitals
//! ([`Start::Canonical`]), a seeded random orthogonal mix of them
//! ([`Start::Random`]) or a caller's ([`Start::Given`]). The frozen core is
//! not passed, so it is never mixed in.
//!
//! The result ([`Localized`]) is the orthogonal `U`, the LMOs `C_loc =
//! C_occ U`, each LMO's centroid `R_i = ⟨i|r|i⟩` (absolute, bohr) and the
//! Fock matrix in the LMOs, `F_ij = (Uᵀ ε U)_ij`. [`localize_from_fock`]
//! takes the AO Fock matrix in place of the energies, `F_ij = (C_locᵀ F_ao
//! C_loc)_ij`, so the orbitals need not be canonical (#5750).
//! `notes/localize.md` is the account: the angle, the stopping rule and the stationarity bar it buys.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::{Molecule, nuclear_charge};
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_integrals_host::r_moment::moment_into;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

use crate::linalg::{inverse_sqrt, matmul};

/// The centre of nuclear charge `Σ_A Z_A R_A / Σ_A Z_A`, bohr: the dipole
/// integrals' origin.
#[debug_requires(molecule.natoms() > 0, "the molecule has atoms")]
#[must_use]
pub fn charge_center(molecule: &Molecule) -> [f64; 3] {
    let mut total = 0.0;
    let mut center = [0.0; 3];
    for atom in molecule.atoms() {
        let z = f64::from(nuclear_charge(atom));
        total += z;
        center[0] += z * atom.position.x;
        center[1] += z * atom.position.y;
        center[2] += z * atom.position.z;
    }
    center.map(|c| c / total)
}

/// The AO dipole integrals `⟨μ|(r − O)_x|ν⟩` of `basis` about `origin`
/// (bohr): three column-major `nao × nao` matrices, x, y, z, component c at
/// `c nao²`.
#[must_use]
pub fn dipole_integrals(basis: &BasisSet, origin: [f64; 3]) -> Vec<f64> {
    let n = basis.nao_sphe() as usize;
    let mut out = vec![0.0; 3 * n * n];
    moment_into(basis, origin, 1, &mut out);
    out
}

/// Where the Jacobi sweeps start.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Start<'a> {
    /// The canonical orbitals as given.
    #[default]
    Canonical,
    /// A random orthogonal mix of them, from this seed: the Löwdin
    /// orthonormalization of a matrix of uniform draws in `[-1, 1)`.
    Random(u64),
    /// The caller's orthogonal `U`, `n × n`, column-major: LMO i starts as
    /// its column i in the orbitals as given. Started at a nearby
    /// geometry's LMOs, the sweeps take small rotations, so the result keeps
    /// their maximum, order and signs.
    Given(&'a [f64]),
}

/// The solver's settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options<'a> {
    /// Stop after the first sweep whose largest rotation angle, in radians,
    /// is below this. 1e-12 is reached (`notes/localize.md`, "A tighter
    /// tolerance").
    pub tolerance: f64,
    /// Fail after this many sweeps.
    pub max_sweeps: usize,
    /// The start.
    pub start: Start<'a>,
}

impl Default for Options<'_> {
    /// A tolerance of 1e-10 rad, 1000 sweeps, the canonical start.
    fn default() -> Self {
        Options {
            tolerance: 1e-10,
            max_sweeps: 1000,
            start: Start::Canonical,
        }
    }
}

/// The Foster–Boys LMOs of a set of valence orbitals.
#[derive(Clone, Debug)]
pub struct Localized {
    /// The valence orbitals, and so LMOs.
    pub n: usize,
    /// `U`, `n × n`, column-major and orthogonal: column i is LMO i in the
    /// canonical valence orbitals.
    pub unitary: Vec<f64>,
    /// `C_loc = C_occ U`, `nao × n`.
    pub coefficients: Vec<f64>,
    /// Each LMO's centroid `⟨i|r|i⟩`, bohr, absolute (the origin added back).
    pub centroids: Vec<[f64; 3]>,
    /// `F = Uᵀ diag(ε) U` ([`localize`]) or `C_locᵀ F_ao C_loc`
    /// ([`localize_from_fock`]), `n × n`, hartree.
    pub fock: Vec<f64>,
    /// The dipole integrals' origin, bohr.
    pub origin: [f64; 3],
    /// The sweeps taken, the converged one included.
    pub sweeps: usize,
}

impl Localized {
    /// The Boys functional `Σ_i |R_i − O|²`, bohr².
    #[must_use]
    pub fn functional(&self) -> f64 {
        self.centroids
            .iter()
            .map(|r| (0..3).map(|x| (r[x] - self.origin[x]).powi(2)).sum::<f64>())
            .sum()
    }
}

/// The Foster–Boys LMOs of the valence orbitals `c_occ` (`nao × n`,
/// column-major, orthonormal in the overlap) with canonical energies
/// `energies` (`n`), from the AO dipole integrals `dipoles` about `origin`
/// ([`dipole_integrals`]).
///
/// # Errors
///
/// [`Error::numerical`] if the sweeps do not reach the tolerance within
/// `options.max_sweeps`, or a random start's draw is singular.
#[debug_requires(eq!(c_occ.len(), nao * energies.len()), "c_occ is nao × n")]
#[debug_requires(eq!(dipoles.len(), 3 * nao * nao), "dipoles are three nao × nao")]
#[debug_requires(is_orthogonal(options.start, energies.len()), "a given start is orthogonal, n × n")]
pub fn localize(
    dipoles: &[f64],
    nao: usize,
    c_occ: &[f64],
    energies: &[f64],
    origin: [f64; 3],
    options: &Options,
) -> Result<Localized> {
    let n = energies.len();
    maximize(dipoles, nao, c_occ, n, origin, options, |u, _| {
        let mut eps_u = u.to_vec();
        for col in eps_u.chunks_exact_mut(n) {
            col.iter_mut().zip(energies).for_each(|(x, e)| *x *= e);
        }
        symmetrized(&matmul(u, (n, n), true, &eps_u, (n, n), false), n)
    })
}

/// [`localize`] of any orbitals `c_occ` (`nao × n`, column-major), with the
/// LMO Fock matrix from the symmetric AO one `f_ao` (`nao × nao`): the map
/// `(C_occ, dipoles, F_ao) → (C_loc, F_ij)`, each a free argument. `c_occ`
/// need not diagonalize `f_ao`, nor be orthonormal: the functional is
/// maximized over `C_loc = C_occ U`, U orthogonal, as written.
///
/// # Errors
///
/// As [`localize`].
#[debug_requires(eq!(c_occ.len() % nao.max(1), 0), "c_occ is nao × n")]
#[debug_requires(eq!(dipoles.len(), 3 * nao * nao), "dipoles are three nao × nao")]
#[debug_requires(eq!(f_ao.len(), nao * nao), "f_ao is nao × nao")]
#[debug_requires(
    is_orthogonal(options.start, c_occ.len() / nao.max(1)),
    "a given start is orthogonal, n × n"
)]
pub fn localize_from_fock(
    dipoles: &[f64],
    nao: usize,
    c_occ: &[f64],
    f_ao: &[f64],
    origin: [f64; 3],
    options: &Options,
) -> Result<Localized> {
    let n = c_occ.len() / nao.max(1);
    maximize(dipoles, nao, c_occ, n, origin, options, |_, c_loc| {
        sandwich(f_ao, nao, c_loc, n)
    })
}

/// The sweeps over the `n` orbitals `c_occ`, and the LMO Fock matrix from
/// `fock(U, C_loc)`.
fn maximize(
    dipoles: &[f64],
    nao: usize,
    c_occ: &[f64],
    n: usize,
    origin: [f64; 3],
    options: &Options,
    fock: impl FnOnce(&[f64], &[f64]) -> Vec<f64>,
) -> Result<Localized> {
    let mut u = match options.start {
        Start::Canonical => identity(n),
        Start::Random(seed) => random_orthogonal(n, seed)?,
        Start::Given(u) => u.to_vec(),
    };
    let start = matmul(c_occ, (nao, n), false, &u, (n, n), false);
    let mut d: Vec<Vec<f64>> = (0..3)
        .map(|x| sandwich(&dipoles[x * nao * nao..(x + 1) * nao * nao], nao, &start, n))
        .collect();
    let mut sweeps = 0;
    loop {
        if sweeps == options.max_sweeps {
            return Err(Error::numerical(format!(
                "Foster–Boys did not converge to {:e} in {} sweeps",
                options.tolerance, options.max_sweeps
            )));
        }
        sweeps += 1;
        let mut largest = 0.0_f64;
        for j in 1..n {
            for i in 0..j {
                // f(θ) = const + P cos 4θ + Q sin 4θ: its maximum at 4θ =
                // atan2(Q, P), θ in (−π/4, π/4].
                let (mut p, mut q) = (0.0, 0.0);
                for dx in &d {
                    let half = 0.5 * (dx[i + i * n] - dx[j + j * n]);
                    let off = dx[i + j * n];
                    p += half * half - off * off;
                    q += 2.0 * half * off;
                }
                let theta = 0.25 * q.atan2(p);
                largest = largest.max(theta.abs());
                let (s, c) = theta.sin_cos();
                for dx in &mut d {
                    rotate(dx, n, i, j, c, s);
                }
                rotate_columns(&mut u, n, i, j, c, s);
            }
        }
        if largest < options.tolerance {
            break;
        }
    }
    let coefficients = matmul(c_occ, (nao, n), false, &u, (n, n), false);
    let centroids = (0..n)
        .map(|i| {
            let column = &coefficients[i * nao..(i + 1) * nao];
            std::array::from_fn(|x| {
                let m = &dipoles[x * nao * nao..(x + 1) * nao * nao];
                origin[x] + quadratic_form(m, nao, column)
            })
        })
        .collect();
    let fock = fock(&u, &coefficients);
    Ok(Localized {
        n,
        unitary: u,
        coefficients,
        centroids,
        fock,
        origin,
        sweeps,
    })
}

/// A [`Start::Given`] is `n × n` and orthogonal to 1e-10; the other starts
/// are by construction.
fn is_orthogonal(start: Start, n: usize) -> bool {
    let Start::Given(u) = start else { return true };
    u.len() == n * n
        && matmul(u, (n, n), true, u, (n, n), false)
            .iter()
            .zip(&identity(n))
            .all(|(a, b)| (a - b).abs() <= 1e-10)
}

/// The `n × n` identity, column-major.
fn identity(n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    (0..n).for_each(|k| out[k + k * n] = 1.0);
    out
}

/// `A (AᵀA)^{-1/2}` of an `n × n` matrix of uniform draws in `[-1, 1)`
/// from `seed`: a seeded random orthogonal matrix.
fn random_orthogonal(n: usize, seed: u64) -> Result<Vec<f64>> {
    let mut rng = XorShiftRng::seed_from_u64(seed);
    let a: Vec<f64> = (0..n * n).map(|_| rng.random_range(-1.0..1.0)).collect();
    let ata = symmetrized(&matmul(&a, (n, n), true, &a, (n, n), false), n);
    Ok(matmul(
        &a,
        (n, n),
        false,
        &inverse_sqrt(&ata, n)?,
        (n, n),
        false,
    ))
}

/// `Cᵀ M C`, `n × n`, of the `nao × nao` `m` and the `nao × n` `c`.
fn sandwich(m: &[f64], nao: usize, c: &[f64], n: usize) -> Vec<f64> {
    let mc = matmul(m, (nao, nao), false, c, (nao, n), false);
    symmetrized(&matmul(c, (nao, n), true, &mc, (nao, n), false), n)
}

/// `vᵀ M v` of the `nao × nao` `m`.
fn quadratic_form(m: &[f64], nao: usize, v: &[f64]) -> f64 {
    (0..nao)
        .map(|nu| {
            let column = &m[nu * nao..(nu + 1) * nao];
            v[nu] * column.iter().zip(v).map(|(a, b)| a * b).sum::<f64>()
        })
        .sum()
}

/// Columns i and j of the `n × n` `u` to `c i + s j` and `−s i + c j`.
fn rotate_columns(u: &mut [f64], n: usize, i: usize, j: usize, c: f64, s: f64) {
    for k in 0..n {
        let (a, b) = (u[k + i * n], u[k + j * n]);
        u[k + i * n] = c * a + s * b;
        u[k + j * n] = c * b - s * a;
    }
}

/// The symmetric `n × n` `d` to `Gᵀ d G`, G the rotation of
/// [`rotate_columns`] in the (i, j) plane: rows and columns i and j.
fn rotate(d: &mut [f64], n: usize, i: usize, j: usize, c: f64, s: f64) {
    let (dii, djj, dij) = (d[i + i * n], d[j + j * n], d[i + j * n]);
    for k in 0..n {
        if k == i || k == j {
            continue;
        }
        let (a, b) = (d[k + i * n], d[k + j * n]);
        let (ai, bj) = (c * a + s * b, c * b - s * a);
        d[k + i * n] = ai;
        d[i + k * n] = ai;
        d[k + j * n] = bj;
        d[j + k * n] = bj;
    }
    let (cc, ss, cs) = (c * c, s * s, c * s);
    d[i + i * n] = cc * dii + ss * djj + 2.0 * cs * dij;
    d[j + j * n] = ss * dii + cc * djj - 2.0 * cs * dij;
    let off = (cc - ss) * dij + cs * (djj - dii);
    d[i + j * n] = off;
    d[j + i * n] = off;
}

/// `(A + Aᵀ) / 2` of the column-major `n × n` `a`.
fn symmetrized(a: &[f64], n: usize) -> Vec<f64> {
    let mut out = a.to_vec();
    for j in 0..n {
        for i in 0..j {
            let mean = 0.5 * (a[i + j * n] + a[j + i * n]);
            out[i + j * n] = mean;
            out[j + i * n] = mean;
        }
    }
    out
}
