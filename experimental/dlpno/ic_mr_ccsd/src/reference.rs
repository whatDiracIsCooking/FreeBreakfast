//! The local orbitals of a CASSCF and the closed-shell part of the energy
//! (#6319).
//!
//! [`Casscf::new`] takes a case's orbitals and CI vector to
//!
//! - γ⁰, the active density matrix, and `⟨0|H|0⟩`;
//! - the generalised Fock matrix `F⁰ = h + J[D] − K[D]/2` of the density
//!   `D = 2 C_in C_inᵀ + C_act γ⁰ C_actᵀ`, the inactive orbitals the frozen
//!   and the core ones;
//! - [`Orbitals`]: the core orbitals localized, the PAOs projected off every
//!   frozen, core and active orbital, `F_ij` and `F̃` of F⁰.
//!
//! **The closed-shell part** is then `fb_dlpno_ccsd::energy::converge` over
//! [`Casscf::orbitals`], or its stages one at a time, unchanged: no pair, no
//! PAO and no LMO reaches an active orbital. It assumes that F⁰ has no
//! element between an LMO and a PAO, which a converged CASSCF's has not (the
//! generalised Brillouin condition); [`Casscf::new`] refuses one whose has.
//! F⁰ stays this one when the CI vector relaxes later.
//!
//! `notes/reference.md` is the account.

use fb_core::error_handling::{Error, Result};
use fb_dlpno_ccsd::linalg::{add, matmul};
use fb_dlpno_mp2::energy::Orbitals;
use fb_dlpno_mp2::linalg::{inverse_sqrt, unpack_lower};
use fb_dlpno_mp2::molecules::Golden;
use fb_host_scf::jk::{Fit, coulomb, jk};
use fb_host_scf::rhf::core_hamiltonian;
use fb_integrals_host::s_overlap::overlap;

use crate::active::ActiveSpace;
use crate::goldens::Reference;

/// The largest element of F⁰ between an inactive and a virtual orbital a
/// reference may have, hartree.
pub const BRILLOUIN: f64 = 1e-6;

/// A CASSCF reference in local orbitals. Arrays are column-major, energies
/// in hartree.
#[derive(Clone, Debug)]
pub struct Casscf {
    /// The active determinants.
    pub space: ActiveSpace,
    /// The reference's CI vector over them.
    pub ci: Vec<f64>,
    /// γ⁰, spin-summed, `n_active × n_active`.
    pub gamma: Vec<f64>,
    /// The active orbitals, `nao × n_active`, as the reference has them but
    /// for its rounding: never localized.
    pub active: Vec<f64>,
    /// F⁰ in the AOs, `nao × nao`. The frozen and the active orbitals' field
    /// is in it.
    pub fock: Vec<f64>,
    /// `⟨0|H|0⟩` over this side's integrals, the nuclear repulsion in it.
    pub energy: f64,
    /// The LMOs of the core orbitals, the PAOs, and what the two bring.
    pub orbitals: Orbitals,
}

impl Casscf {
    /// `reference` in local orbitals.
    ///
    /// # Errors
    ///
    /// F⁰ has an element above [`BRILLOUIN`] between an inactive and a
    /// virtual orbital; more than `active::MAX_ORBITALS` active orbitals; a
    /// basis that cannot be read; and [`Orbitals::from_reference`]'s.
    pub fn new(reference: &Reference) -> Result<Casscf> {
        let r = reference;
        let molecule = &r.molecule;
        let (nao, n_act) = (r.nao, r.n_active);
        let n_in = r.n_frozen + r.n_core;
        let electrons = r.n_active_electrons / 2;
        let space = ActiveSpace::new(n_act, (electrons, electrons))?;
        let [gamma, gamma2, ..] = space.rdms(&r.ci);

        let (basis, aux) = (molecule.basis()?, molecule.aux_basis()?);
        let s = unpack_lower(nao, &overlap(&basis));
        // The PAOs scale an orthonormality error up (`notes/reference.md`).
        let internal = orthonormalized(&s, r.internal())?;
        let (inactive, active) = internal.split_at(nao * n_in);

        let h = core_hamiltonian(&basis, &molecule.molecule);
        let fit = Fit::new(&basis, &aux)?;
        // F ← F + J[D] − K[D] / 2.
        let with_field = |fock: &[f64], d: &[f64]| {
            let mut fock = fock.to_vec();
            let (j, k) = jk(&fit, d);
            add(&mut fock, 1.0, &j);
            add(&mut fock, -0.5, &k);
            fock
        };
        let mut d_in = matmul(inactive, (nao, n_in), false, inactive, (nao, n_in), true);
        d_in.iter_mut().for_each(|x| *x *= 2.0);
        let c_gamma = matmul(active, (nao, n_act), false, &gamma, (n_act, n_act), false);
        let d_act = matmul(&c_gamma, (nao, n_act), false, active, (nao, n_act), true);
        let f_in = with_field(&h, &d_in);
        let fock = with_field(&f_in, &d_act);

        let f_vir = matmul(
            &fock,
            (nao, nao),
            false,
            r.virtuals(),
            (nao, r.n_virtual),
            false,
        );
        let coupling = matmul(
            inactive,
            (nao, n_in),
            true,
            &f_vir,
            (nao, r.n_virtual),
            false,
        )
        .iter()
        .fold(0.0_f64, |m, x| m.max(x.abs()));
        if coupling.is_nan() || coupling > BRILLOUIN {
            return Err(Error::numerical(format!(
                "{}: the reference is no converged CASSCF: its generalised Fock matrix couples an \
                 inactive and a virtual orbital by {coupling:e} hartree, the limit is {BRILLOUIN:e}",
                molecule.name
            )));
        }

        let energy = r.e_nuc
            + 0.5 * (dot(&d_in, &h) + dot(&d_in, &f_in))
            + dot(&d_act, &f_in)
            + 0.5 * dot(&gamma2, &active_integrals(&fit, active, n_act));
        let start = nao * r.n_frozen;
        let orbitals = Orbitals::from_reference(
            molecule,
            // Only `nao` and `s` are read; no orbital set or energies
            // describe this reference as a closed shell.
            Golden {
                nao,
                nmo: r.nmo,
                naux: r.naux,
                n_frozen: r.n_frozen,
                n_occupied: n_in,
                e_rhf: r.e_ref,
                e_nuc: r.e_nuc,
                e_corr_df_mp2: None,
                s,
                c: Vec::new(),
                mo_energy: Vec::new(),
            },
            &inactive[start..],
            &internal,
            &fock,
        )?;
        Ok(Casscf {
            space,
            ci: r.ci.clone(),
            gamma,
            active: active.to_vec(),
            fock,
            energy,
            orbitals,
        })
    }

    /// F⁰'s block of the active orbitals, `n_active × n_active`: what
    /// `Metric::basis` takes.
    #[must_use]
    pub fn active_fock(&self) -> Vec<f64> {
        let nao = self.orbitals.nao();
        let n = self.active.len() / nao;
        let square = (nao, nao);
        let half = matmul(&self.fock, square, false, &self.active, (nao, n), false);
        matmul(&self.active, (nao, n), true, &half, (nao, n), false)
    }
}

/// `(tu|vw)` of the `n` orbitals `c`, `[t, u, v, w]`: J of each `|vw)`.
fn active_integrals(fit: &Fit, c: &[f64], n: usize) -> Vec<f64> {
    let nao = fit.nao();
    let mut out = Vec::with_capacity(n.pow(4));
    for w in c.chunks_exact(nao) {
        for v in c.chunks_exact(nao) {
            let density: Vec<f64> = (0..nao * nao)
                .map(|at| {
                    let (mu, nu) = (at % nao, at / nao);
                    0.5 * (v[mu] * w[nu] + w[mu] * v[nu])
                })
                .collect();
            let j_c = matmul(
                &coulomb(fit, &density),
                (nao, nao),
                false,
                c,
                (nao, n),
                false,
            );
            out.extend(matmul(c, (nao, n), true, &j_c, (nao, n), false));
        }
    }
    out
}

/// The orbitals `c` made orthonormal in `s`, symmetrically: `C (Cᵀ S C)^(−1/2)`.
fn orthonormalized(s: &[f64], c: &[f64]) -> Result<Vec<f64>> {
    let nao = s.len().isqrt();
    let n = c.len() / nao;
    let sc = matmul(s, (nao, nao), false, c, (nao, n), false);
    let gram = matmul(c, (nao, n), true, &sc, (nao, n), false);
    Ok(matmul(
        c,
        (nao, n),
        false,
        &inverse_sqrt(&gram, n)?,
        (n, n),
        false,
    ))
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}
