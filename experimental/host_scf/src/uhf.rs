//! The open-shell DF-UHF, through the restricted SCF's pieces and its hook.
//!
//! [`uhf`] solves `F_σ C_σ = S C_σ ε_σ` for the two spins, with
//! `F_σ = h + J[D] − x K[D_σ] + V_σ`, `D_σ = C_σ,occ C_σ,occᵀ`,
//! `D = D_α + D_β`, and
//! `E = tr(D h) + ½ tr(D J) − (x/2) Σ_σ tr(D_σ K[D_σ]) + E_term + E_nuc`,
//! `x` the exchange fraction [`Options::exchange`]: 1 is Hartree-Fock, the
//! default, and at 0 no K is built. A closed shell's `D_σ = D / 2` gives the
//! restricted `−(x/2) K[D]` and `−(x/4) tr(D K[D])` back.
//! The fit, the orthogonalizer, the DIIS, the options and the stopping rule
//! are [`crate::rhf`]'s; what differs:
//!
//! - **The occupation** is `N_α − N_β = multiplicity − 1`, the lowest
//!   orbitals of each spin's Fock matrix.
//! - **The start** is the SAD density split by it, `D_σ = (N_σ / N) D_SAD`.
//!   At a singlet the two spins start equal and stay so: the run is the
//!   RHF's, and a broken-symmetry singlet is not looked for.
//! - **The DIIS** is one extrapolation of both spins: the pair is
//!   `(F_α | F_β)` and `(e_α | e_β)`, `e_σ = Xᵀ (F_σ D_σ S − S D_σ F_σ) X`,
//!   side by side, so the two Fock matrices share one set of coefficients.
//!   The run stops when the largest element of the stacked residual is
//!   under the tolerance.
//!
//! **The hook** is a [`UhfHook`], called once per build: the restricted one
//! of the total density `D`, whose matrix is both `V_σ`, or one of the pair
//! `(D_α, D_β)` that returns a `V_σ` for each spin ([`crate::hook`] is the
//! contract).
//!
//! **`⟨S²⟩`** is the determinant's,
//! `S_z (S_z + 1) + N_β − tr(D_α S D_β S)`, `S_z = (N_α − N_β) / 2`.

use contracts::debug_requires;
use faer::Mat;
use fb_basis::BasisSet;
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_integrals_host::s_overlap::overlap;

use crate::hook::UhfHook;
use crate::jk::{Fit, coulomb, jk};
use crate::linalg::unpack_lower;
use crate::rhf::{
    Diis, Options, guess, largest, orthogonalizer, roothaan, to_vec, trace_product, view,
};

/// One spin of a converged [`Uhf`], every matrix column-major.
#[derive(Clone, Debug)]
pub struct Spin {
    /// The orbitals, `nao × nmo`, `Cᵀ S C = 1`, in the order of
    /// `orbital_energies`.
    pub c: Vec<f64>,
    /// The orbital energies, ascending, `nmo` of them.
    pub orbital_energies: Vec<f64>,
    /// The spin's density `D_σ` the last Fock matrix was built from,
    /// `nao × nao`.
    pub density: Vec<f64>,
    /// The spin's Fock matrix, `nao × nao`, unextrapolated.
    pub fock: Vec<f64>,
    /// The occupied orbitals: the first `occupied` columns of `c`.
    pub occupied: usize,
}

/// A converged DF-UHF: [`crate::rhf::Scf`]'s open-shell counterpart.
#[derive(Clone, Debug)]
pub struct Uhf {
    /// The total energy, nuclear repulsion included, hartree.
    pub energy: f64,
    /// The majority spin.
    pub alpha: Spin,
    /// The minority spin.
    pub beta: Spin,
    /// `⟨S²⟩` of the determinant.
    pub s_squared: f64,
    /// The Fock builds taken, the last the converged one.
    pub iterations: usize,
    /// The fraction of exact exchange the Fock matrices and the energy were
    /// built with, [`Options::exchange`].
    pub exchange: f64,
    /// The fit the Fock matrices were built through.
    pub fit: Fit,
}

impl Uhf {
    /// The total density `D_α + D_β`, column-major `nao × nao`: what a
    /// [`UhfHook::Total`] was called with.
    #[must_use]
    pub fn density(&self) -> Vec<f64> {
        add(&self.alpha.density, &self.beta.density)
    }
}

/// The DF-UHF of `molecule`, the arguments [`crate::rhf::rhf`]'s, at the
/// molecule's own multiplicity; `hook` is called once per Fock build, with
/// the total density or with both spins', as its kind is.
///
/// # Panics
///
/// If `hook` returns a matrix that is not `nao × nao`.
///
/// # Errors
///
/// - [`Error::config`] for an electron count and a multiplicity that do not
///   fit (a multiplicity under 1, of the wrong parity, or past the
///   electrons);
/// - [`Error::numerical`] if the fit's metric or an eigensolve fails, or the
///   orthogonalizer keeps fewer orbitals than a spin occupies;
/// - [`Error::max_iterations_exceeded`] if the residual is not under
///   `options.tolerance` after `options.max_iterations` builds;
/// - the SAD guess's error (`fb_stamps::sad_density`).
#[debug_requires(
    eq!(core.len(), (basis.nao_sphe() as usize).pow(2)),
    "core is nao × nao"
)]
#[debug_requires(options.diis_history >= 1, "the DIIS keeps one pair at least")]
#[debug_requires(options.exchange.is_finite(), "the exchange fraction is finite")]
#[debug_requires(options.long_range.is_none(), "the open shell takes no long-range exchange")]
pub fn uhf(
    molecule: &Molecule,
    basis: &BasisSet,
    aux: &BasisSet,
    core: &[f64],
    mut hook: Option<UhfHook<'_>>,
    options: &Options,
) -> Result<Uhf> {
    let n = basis.nao_sphe() as usize;
    let occupied = occupied_counts(molecule)?;
    let s = view(&unpack_lower(n, &overlap(basis)), n, n).to_owned();
    let x = orthogonalizer(&to_vec(s.as_ref()), n)?;
    let nmo = x.ncols();
    if nmo < occupied[0] {
        return Err(Error::numerical(format!(
            "the orthogonalizer keeps {nmo} of {n} orbitals, fewer than the {} occupied",
            occupied[0]
        )));
    }
    let fit = Fit::new(basis, aux)?;
    let sad = guess(molecule, basis)?;
    let electrons = (occupied[0] + occupied[1]).max(1) as f64;
    let mut d = occupied.map(|count| {
        let share = count as f64 / electrons;
        sad.iter().map(|d| share * d).collect::<Vec<f64>>()
    });
    let nuclear = nuclear_repulsion_energy(molecule);
    let mut diis = Diis::new(options.diis_history);
    let mut last = f64::INFINITY;
    for iteration in 1..=options.max_iterations {
        let (f, electronic) = fock(&fit, core, &d, options.exchange, &mut hook);
        let mut residual = Mat::<f64>::zeros(nmo, 2 * nmo);
        for (spin, (f, d)) in f.iter().zip(&d).enumerate() {
            let fds = view(f, n, n) * view(d, n, n) * &s;
            let e = x.transpose() * (&fds - fds.transpose()) * &x;
            residual.subcols_mut(spin * nmo, nmo).copy_from(&e);
        }
        last = largest(residual.as_ref());
        if last < options.tolerance {
            let s_squared = spin_squared(occupied, &d, &s);
            let [fa, fb] = f;
            let [da, db] = d;
            let spin = |fock: Vec<f64>, density, occupied| -> Result<Spin> {
                let (orbital_energies, c) = roothaan(view(&fock, n, n), x.as_ref())?;
                Ok(Spin {
                    c: to_vec(c.as_ref()),
                    orbital_energies,
                    density,
                    fock,
                    occupied,
                })
            };
            return Ok(Uhf {
                energy: electronic + nuclear,
                alpha: spin(fa, da, occupied[0])?,
                beta: spin(fb, db, occupied[1])?,
                s_squared,
                iterations: iteration,
                exchange: options.exchange,
                fit,
            });
        }
        diis.push(view(&f.concat(), n, 2 * n).to_owned(), residual);
        let extrapolated = diis.extrapolate();
        for (spin, d) in d.iter_mut().enumerate() {
            let (_, c) = roothaan(extrapolated.subcols(spin * n, n), x.as_ref())?;
            let occ = c.subcols(0, occupied[spin]);
            *d = to_vec((occ * occ.transpose()).as_ref());
        }
    }
    Err(Error::max_iterations_exceeded(format!(
        "the UHF did not converge in {} Fock builds: the residual's largest element is {last:e}, \
         the tolerance {:e}",
        options.max_iterations, options.tolerance
    )))
}

/// Both spins' Fock matrices of the spin densities `d` at the exchange
/// fraction `x`, and the energy less the nuclear repulsion.
fn fock(
    fit: &Fit,
    core: &[f64],
    d: &[Vec<f64>; 2],
    x: f64,
    hook: &mut Option<UhfHook<'_>>,
) -> ([Vec<f64>; 2], f64) {
    let total = add(&d[0], &d[1]);
    let (j, k) = if x == 0.0 {
        (coulomb(fit, &total), None)
    } else {
        let [(ja, ka), (jb, kb)] = [jk(fit, &d[0]), jk(fit, &d[1])];
        (add(&ja, &jb), Some([ka, kb]))
    };
    let mut two_electron = trace_product(&total, &j);
    for (d, k) in d.iter().zip(k.iter().flatten()) {
        two_electron -= x * trace_product(d, k);
    }
    let mut energy = trace_product(&total, core) + 0.5 * two_electron;
    // F_σ less its exchange: h + J, and the hook's V_σ.
    let shared = add(core, &j);
    let mut f = match hook {
        None => [shared.clone(), shared],
        Some(UhfHook::Total(hook)) => {
            let (v, term) = hook(&total);
            assert_eq!(v.len(), core.len(), "the hook's matrix is nao × nao");
            energy += term;
            let shared = add(&shared, &v);
            [shared.clone(), shared]
        }
        Some(UhfHook::Spin(hook)) => {
            let (va, vb, term) = hook(&d[0], &d[1]);
            for v in [&va, &vb] {
                assert_eq!(v.len(), core.len(), "the hook's matrices are nao × nao");
            }
            energy += term;
            [add(&shared, &va), add(&shared, &vb)]
        }
    };
    for (f, k) in f.iter_mut().zip(k.iter().flatten()) {
        for (f, k) in f.iter_mut().zip(k) {
            *f -= x * k;
        }
    }
    (f, energy)
}

/// `(N_α, N_β)` of the molecule's electrons at its multiplicity.
fn occupied_counts(molecule: &Molecule) -> Result<[usize; 2]> {
    let electrons = molecule.electron_count();
    let unpaired = molecule.multiplicity() - 1;
    if electrons < 0 || unpaired < 0 || unpaired > electrons || (electrons - unpaired) % 2 != 0 {
        return Err(Error::config(format!(
            "the UHF has no determinant of {electrons} electrons at multiplicity {}",
            molecule.multiplicity()
        )));
    }
    let beta = ((electrons - unpaired) / 2) as usize;
    Ok([beta + unpaired as usize, beta])
}

/// `⟨S²⟩ = S_z (S_z + 1) + N_β − tr(D_α S D_β S)`.
fn spin_squared(occupied: [usize; 2], d: &[Vec<f64>; 2], s: &Mat<f64>) -> f64 {
    let n = s.nrows();
    let sz = 0.5 * (occupied[0] - occupied[1]) as f64;
    let sds = s * view(&d[0], n, n) * s;
    let overlap = trace_product(&to_vec(sds.as_ref()), &d[1]);
    sz * (sz + 1.0) + occupied[1] as f64 - overlap
}

fn add(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}
