//! The singlet and the triplet excitation energies of a converged
//! closed-shell Kohn-Sham SCF ([`crate::ks_scf::Rks`]), in the adiabatic
//! approximation: the Tamm-Dancoff one ([`tda`](crate::ks_excitations::tda),
//! [`triplet_tda`](crate::ks_excitations::triplet_tda)) and full linear
//! response ([`tddft`](crate::ks_excitations::tddft),
//! [`triplet_tddft`](crate::ks_excitations::triplet_tddft)), dense over
//! every occupied-virtual pair, so every state is returned.
//!
//! **The singlets' matrices**
//! ([`matrices`](crate::ks_excitations::matrices)), i and j occupied, a and b virtual, x the functional's fraction of exact exchange,
//! the integrals over real orbitals and fitted as the SCF's:
//!
//! ```text
//! A_ai,bj = δ_ij δ_ab (ε_a − ε_i) + 2 (ai|bj) + 2 (ai|f_xc|bj) − x (ab|ij),
//! B_ai,bj =                         2 (ai|bj) + 2 (ai|f_xc|bj) − x (aj|ib),
//! ```
//!
//! `f_xc` the singlet kernel,
//! [`KsKernel`](crate::ks_kernel::KsKernel)'s. A column is built from the
//! transition density of its pair, `P = C_b C_jᵀ`, one Fock build a pair:
//!
//! ```text
//! A_·,bj = C_virᵀ ( (J + f_xc)[P + Pᵀ] − x K[P]  ) C_occ + the gap,
//! B_·,bj = C_virᵀ ( (J + f_xc)[P + Pᵀ] − x K[P]ᵀ ) C_occ.
//! ```
//!
//! J and `f_xc` see the symmetric part alone, and are the same in both; P
//! itself is not symmetric, and neither is its exchange matrix
//! ([`fb_host_scf::jk::exchange`]), whose transpose is `K[Pᵀ]`. With both
//! orders of P, `A + B` is [`fb_host_scf::cphf::product`]'s orbital Hessian.
//! A pure functional builds no K, and its `A − B` is the diagonal of gaps.
//!
//! **The triplets' matrices**
//! ([`triplet_matrices`](crate::ks_excitations::triplet_matrices)): the two
//! spins' transition densities are opposite, so their Coulomb terms cancel
//! and the kernel is the spin-antisymmetric one,
//! `f_t = ½ (f_αα − f_αβ)` where the singlet's is `½ (f_αα + f_αβ)`:
//!
//! ```text
//! A_ai,bj = δ_ij δ_ab (ε_a − ε_i) + 2 (ai|f_t|bj) − x (ab|ij),
//! B_ai,bj =                         2 (ai|f_t|bj) − x (aj|ib).
//! ```
//!
//! `f_t[P + Pᵀ]` is the alpha matrix of
//! [`UksKernel`](crate::uks_kernel::UksKernel) at the ground state
//! `(D/2, D/2)`, applied to `(½ (P + Pᵀ), −½ (P + Pᵀ))`; the columns are
//! then the singlets', J dropped. `A − B` is the singlets' too.
//!
//! **TDA** drops B: `A X = ω X`, `Xᵀ X = 1`.
//!
//! **Full TDDFT** is `A X + B Y = ω X`, `B X + A Y = −ω Y`. With
//! `S = (A − B)^½` it is the symmetric problem of the same size
//!
//! ```text
//! S (A + B) S Z = ω² Z,   X + Y = ω^(−½) S Z,   X − Y = ω^(−1) (A + B) (X + Y),
//! ```
//!
//! normalised to `Xᵀ X − Yᵀ Y = 1`. It is posed where `A − B` and `A + B`
//! are positive definite, a stable SCF. A closed shell stable to every
//! closed-shell change can still have a negative eigenvalue of the triplets'
//! `A + B`, a lower open-shell determinant beside it (a bond stretched past
//! its Coulson-Fischer point): the triplet instability, whose ω² is negative.
//!
//! **The oscillator strengths**, length gauge: the transition dipole is
//! `d_k = √2 Σ_ai (X + Y)_ai (a|r_k|i)`, the √2 the singlet's two spins, and
//! `f = ⅔ ω |d|²`. Since `(A + B)⁻¹ = Σ_n (X+Y)_n (X+Y)_nᵀ / ω_n`, the
//! full response's states sum to the static polarizability exactly,
//! `α_kl = Σ_n 2 d_k d_l / ω_n`, whose mean over the axes is `Σ_n f_n/ω_n²`.
//! A triplet's transition dipole is zero, the two spins' cancelling, so the
//! triplets carry neither ([`Triplets`](crate::ks_excitations::Triplets)).
//!
//! **A singlet state's Lagrangian**
//! ([`relaxed_density`](crate::ks_excitations::relaxed_density)), O and V
//! the occupied and the virtual orbitals. The transition density
//! `T = V X Oᵀ + O Yᵀ Vᵀ` is not symmetric, `S = T + Tᵀ`, and with the
//! unrelaxed difference density `P`, F the Kohn-Sham matrix of D,
//!
//! ```text
//! P    = V (X Xᵀ + Y Yᵀ) Vᵀ − O (Xᵀ X + Yᵀ Y) Oᵀ,
//! ω    = tr(P F) + E₂,   E₂ = 2 ⟨T, J[T]⟩ − x ⟨T, K[T]⟩ + ½ ⟨S, f_xc[S]⟩,
//! M    = ∂E₂/∂T = 2 J[S] + 2 f_xc[S] − 2 x K[T].
//! ```
//!
//! ω is stationary in X and Y at their normalisation, and not in the
//! orbitals. Rotating them by `u_ai` (`O` gains `V u`, `V` loses `O uᵀ`)
//! changes D by `2 (V u Oᵀ + O uᵀ Vᵀ)`, so ω by `Σ_ai R_ai u_ai`,
//!
//! ```text
//! R_ai = 4 G[P]_ai + 2 g_ai + (Q − Qᵀ)_ai,   Q = M Tᵀ − Tᵀ M,
//! G[P] = J[P] − (x/2) K[P] + f_xc[P],        g = f_xc'[S, S],
//! ```
//!
//! each in the orbitals' basis, `f_xc'[S, S]` the kernel's derivative along
//! D ([`KsKernel::apply2`](crate::ks_kernel::KsKernel::apply2)). `P`'s
//! occupied-virtual block is zero, so `tr(P F)` has no other term at a
//! converged F. The Lagrangian `ω + Σ_ai z_ai F_ai` is stationary in the
//! orbitals too at the Z-vector
//!
//! ```text
//! H z = −R,   P_rel = P + ½ (V z Oᵀ + O zᵀ Vᵀ),
//! ```
//!
//! H [`fb_host_scf::cphf`]'s orbital Hessian with the Kohn-Sham kernel. A
//! perturbation `h'` of the one-electron Hamiltonian at fixed basis
//! functions then changes ω by `tr(P_rel h')`: the state's dipole is the
//! ground state's plus `−tr(P_rel r)`. TDA is `Y = 0` in every line.
//!
//! **A singlet state's nuclear gradient**
//! ([`gradient`](crate::ks_excitations::gradient)) is the Lagrangian's
//! derivative at fixed matrix elements of D, `P_rel` and T, and through the
//! orbitals' overlap,
//!
//! ```text
//! dω/dR = tr(P_rel ∂h) + ∂{ ⟨P_rel, J[D]⟩ − (x/2) ⟨P_rel, K[D]⟩ } + ⟨P_rel, ∂V_xc⟩
//!       + ∂{ 2 ⟨T, J[T]⟩ − x ⟨T, K[T]⟩ + ½ ⟨S, f_xc[S]⟩ } − tr(W ∂S_AO).
//! ```
//!
//! Displaced, the orbitals are kept orthonormal by `δC = −½ C ∂s`, `∂s` the
//! orbitals' matrix of `∂S_AO`; every density above follows, which is W. In
//! the orbitals' basis, ε the orbital energies and `N = G[P_rel] + ½ g`,
//!
//! ```text
//! W = sym{ 2 N Π_occ + P_rel ε + T Mᵀ/2 + Tᵀ M/2 },   sym A = ½ (A + Aᵀ),
//! ```
//!
//! `Π_occ` keeping the occupied columns: D's change under N, then `P_rel`'s
//! under F, then T's under M.

use fb_core::error_handling::{Error, Result};
use fb_host_scf::cphf::{self, dipole_matrices, solve_right_hand_sides};
use fb_host_scf::jk::{coulomb, exchange, jk};
use fb_host_scf::jk_derivative::jk_gradient_pair;
use fb_host_scf::linalg::{eigh, sqrt};
use fb_integrals_host::df_gradient::one_electron_terms;
use rayon::prelude::*;

use crate::ao::Ao;
use crate::ks_hessian::GridResponse;
use crate::ks_kernel::{self, KsKernel};
use crate::ks_scf::Rks;
use crate::uks_kernel::UksKernel;
use crate::vxc_derivative::vxc_derivative;

/// The A and B of one SCF (module doc), hartree, each
/// `pairs × pairs` column-major, the pair `(a, i)` at `a + nvir i`, a
/// counted from the first virtual: the order of [`fb_host_scf::cphf`]'s
/// vectors. Symmetric to rounding, as built.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrices {
    /// The occupied-virtual pairs, `nvir nocc`.
    pub pairs: usize,
    pub a: Vec<f64>,
    pub b: Vec<f64>,
}

/// The triplet A and B of one SCF: a type of their own, so that neither
/// symmetry's solve takes the other's.
#[derive(Clone, Debug, PartialEq)]
pub struct TripletMatrices(pub Matrices);

/// The singlet states of a dense solve, in ascending order of energy.
#[derive(Clone, Debug, PartialEq)]
pub struct Excitations {
    /// The excitation energies ω, hartree.
    pub energies: Vec<f64>,
    /// X, `pairs × states` column-major, in [`Matrices`]' pair order; the
    /// sign of a state, and the basis of a degenerate set, are arbitrary.
    pub x: Vec<f64>,
    /// Y, likewise; zero in the Tamm-Dancoff approximation.
    pub y: Vec<f64>,
    /// The transition dipoles, a.u.
    pub dipoles: Vec<[f64; 3]>,
    /// The oscillator strengths.
    pub strengths: Vec<f64>,
}

/// The triplet states of a dense solve, in ascending order of energy, each
/// once for its three components.
#[derive(Clone, Debug, PartialEq)]
pub struct Triplets {
    /// The excitation energies ω, hartree. A Tamm-Dancoff one is negative
    /// where the triplet lies below the closed shell.
    pub energies: Vec<f64>,
    /// X, as [`Excitations::x`].
    pub x: Vec<f64>,
    /// Y, as [`Excitations::y`].
    pub y: Vec<f64>,
}

/// The A and B of `rks`'s singlets: one Coulomb, one kernel and, for a
/// hybrid, one exchange build for each occupied-virtual pair.
///
/// # Panics
///
/// For a meta-GGA, whose second partials are not written, by name.
#[must_use]
pub fn matrices(rks: &Rks) -> Matrices {
    let scf = &rks.scf;
    let ao = Ao::new(&rks.basis);
    let kernel = KsKernel::new(&rks.grid, &ao, &scf.density, rks.functional);
    columns(rks, |both| {
        let mut f = coulomb(&scf.fit, both);
        for (f, xc) in f.iter_mut().zip(kernel.apply(both)) {
            *f += xc;
        }
        f
    })
}

/// The A and B of `rks`'s triplets: one kernel and, for a hybrid, one
/// exchange build for each occupied-virtual pair.
///
/// # Panics
///
/// As [`matrices`].
#[must_use]
pub fn triplet_matrices(rks: &Rks) -> TripletMatrices {
    let ao = Ao::new(&rks.basis);
    let half: Vec<f64> = rks.scf.density.iter().map(|d| 0.5 * d).collect();
    let kernel = UksKernel::new(&rks.grid, &ao, [&half, &half], rks.functional);
    TripletMatrices(columns(rks, |both| {
        let up: Vec<f64> = both.iter().map(|p| 0.5 * p).collect();
        let down: Vec<f64> = up.iter().map(|p| -p).collect();
        let [f, _] = kernel.apply([&up, &down]);
        f
    }))
}

/// A and B by columns (module doc): `respond` gives the part both take, the
/// response matrix of a pair's `P + Pᵀ`; the gaps and the scaled exchange,
/// which the two spin symmetries share, are added here.
fn columns(rks: &Rks, respond: impl Fn(&[f64]) -> Vec<f64>) -> Matrices {
    let scf = &rks.scf;
    let (occupied, virtual_) = orbitals(rks);
    let (n, x) = (scf.fit.nao(), scf.exchange);
    let project = |f: &[f64]| transpose_product(virtual_, &transpose_product(f, occupied, n), n);

    let (nocc, pairs) = (scf.occupied, (scf.nmo() - scf.occupied) * scf.occupied);
    let mut a = Vec::with_capacity(pairs * pairs);
    let mut b = Vec::with_capacity(pairs * pairs);
    for (j, cj) in occupied.chunks_exact(n).enumerate() {
        for (vb, cb) in virtual_.chunks_exact(n).enumerate() {
            // P + Pᵀ, summed so that it is symmetric exactly.
            let both: Vec<f64> = (0..n * n)
                .map(|at| {
                    let (mu, nu) = (at % n, at / n);
                    cb[mu] * cj[nu] + cj[mu] * cb[nu]
                })
                .collect();
            let (from, both) = (a.len(), project(&respond(&both)));
            a.extend_from_slice(&both);
            b.extend_from_slice(&both);
            if x != 0.0 {
                let p: Vec<f64> = cj
                    .iter()
                    .flat_map(|j| cb.iter().map(move |b| b * j))
                    .collect();
                let k = exchange(&scf.fit, &p);
                let transposed: Vec<f64> = (0..n * n).map(|at| k[at / n + n * (at % n)]).collect();
                // `project` takes Fᵀ C_occ, so K goes in as its transpose.
                for (a, k) in a[from..].iter_mut().zip(project(&transposed)) {
                    *a -= x * k;
                }
                for (b, k) in b[from..].iter_mut().zip(project(&k)) {
                    *b -= x * k;
                }
            }
            let eps = &scf.orbital_energies;
            a[from + from / pairs] += eps[nocc + vb] - eps[j];
        }
    }
    Matrices { pairs, a, b }
}

/// Every singlet state of the Tamm-Dancoff approximation, `matrices` of `rks`.
///
/// # Errors
///
/// [`eigh`]'s.
pub fn tda(rks: &Rks, matrices: &Matrices) -> Result<Excitations> {
    let (energies, x) = eigh(&matrices.a, matrices.pairs)?;
    let y = vec![0.0; x.len()];
    Ok(states(rks, energies, x, y))
}

/// Every singlet state of the full linear response, `matrices` of `rks`.
///
/// # Errors
///
/// [`eigh`]'s, and [`Error::numerical`] if `A − B` or `A + B` is not
/// positive definite: the SCF is not a stable minimum.
pub fn tddft(rks: &Rks, matrices: &Matrices) -> Result<Excitations> {
    let (energies, x, y) = full_response(&matrices.a, &matrices.b, matrices.pairs)?;
    Ok(states(rks, energies, x, y))
}

/// Every triplet state of the Tamm-Dancoff approximation.
///
/// # Errors
///
/// [`eigh`]'s.
pub fn triplet_tda(TripletMatrices(matrices): &TripletMatrices) -> Result<Triplets> {
    let (energies, x) = eigh(&matrices.a, matrices.pairs)?;
    let y = vec![0.0; x.len()];
    Ok(Triplets { energies, x, y })
}

/// Every triplet state of the full linear response.
///
/// # Errors
///
/// [`eigh`]'s, and [`Error::numerical`]: a triplet instability, by that name,
/// if `A + B` has a negative eigenvalue; or if `A − B` has one.
pub fn triplet_tddft(TripletMatrices(matrices): &TripletMatrices) -> Result<Triplets> {
    // ω² would show it only past the root of A − B, which can fail first.
    let sum: Vec<f64> = (matrices.a.iter().zip(&matrices.b))
        .map(|(a, b)| a + b)
        .collect();
    let (stability, _) = eigh(&sum, matrices.pairs)?;
    if let Some(least) = stability.first().filter(|least| **least < 0.0) {
        return Err(Error::numerical(format!(
            "a triplet instability: the lowest eigenvalue of the triplets' A + B is {least:e} \
             hartree, so an open-shell determinant lies below the closed shell"
        )));
    }
    let (energies, x, y) = full_response(&matrices.a, &matrices.b, matrices.pairs)?;
    Ok(Triplets { energies, x, y })
}

/// The energies, X and Y of every state of the full linear response of the
/// `n × n` `a` and `b` (module doc): the singlets', the triplets' or, over
/// both spins' pairs, [`crate::uks_excitations`]'.
///
/// # Errors
///
/// [`tddft`]'s.
pub(crate) fn full_response(
    a: &[f64],
    b: &[f64],
    n: usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let sum: Vec<f64> = a.iter().zip(b).map(|(a, b)| a + b).collect();
    let difference: Vec<f64> = a.iter().zip(b).map(|(a, b)| a - b).collect();
    let root = sqrt(&difference, n)?;
    let (squares, z) = eigh(
        &transpose_product(&root, &transpose_product(&sum, &root, n), n),
        n,
    )?;
    if let Some(square) = squares.iter().find(|s| **s <= 0.0) {
        return Err(Error::numerical(format!(
            "the square of an excitation energy is {square:e}: the SCF is not a stable minimum"
        )));
    }
    let energies: Vec<f64> = squares.iter().map(|s| s.sqrt()).collect();
    let mut plus = transpose_product(&root, &z, n);
    for (plus, omega) in plus.chunks_exact_mut(n).zip(&energies) {
        plus.iter_mut().for_each(|p| *p /= omega.sqrt());
    }
    let mut minus = transpose_product(&sum, &plus, n);
    for (minus, omega) in minus.chunks_exact_mut(n).zip(&energies) {
        minus.iter_mut().for_each(|m| *m /= omega);
    }
    let half = |sign: f64| -> Vec<f64> {
        let both = plus.iter().zip(&minus);
        both.map(|(p, m)| 0.5 * (p + sign * m)).collect()
    };
    Ok((energies, half(1.0), half(-1.0)))
}

/// The singlet states with their transition dipoles and strengths.
fn states(rks: &Rks, energies: Vec<f64>, x: Vec<f64>, y: Vec<f64>) -> Excitations {
    let n = rks.scf.fit.nao();
    let (occupied, virtual_) = orbitals(rks);
    let moments = dipole_matrices(&rks.basis)
        .map(|m| transpose_product(virtual_, &transpose_product(&m, occupied, n), n));
    let pairs = moments[0].len();
    let dipoles: Vec<[f64; 3]> = (x.chunks_exact(pairs).zip(y.chunks_exact(pairs)))
        .map(|(x, y)| {
            [0, 1, 2].map(|k| {
                let terms = moments[k].iter().zip(x.iter().zip(y));
                2.0_f64.sqrt() * terms.map(|(m, (x, y))| m * (x + y)).sum::<f64>()
            })
        })
        .collect();
    let strengths = (energies.iter().zip(&dipoles))
        .map(|(omega, d)| 2.0 / 3.0 * omega * d.iter().map(|d| d * d).sum::<f64>())
        .collect();
    Excitations {
        energies,
        x,
        y,
        dipoles,
        strengths,
    }
}

/// The largest element of the Z-vector equations' residual.
const Z_TOLERANCE: f64 = 1e-9;

/// A singlet state's difference densities (module doc), the excited state's
/// total density less the ground state's, each `nao × nao` and symmetric.
#[derive(Clone, Debug, PartialEq)]
pub struct Relaxed {
    /// P: from X and Y alone, the orbitals held.
    pub unrelaxed: Vec<f64>,
    /// The Z-vector, `nvir × nocc` column-major, [`Matrices`]' pair order.
    pub z: Vec<f64>,
    /// `P_rel`: the derivative of the excitation energy in the one-electron
    /// Hamiltonian.
    pub density: Vec<f64>,
}

/// The relaxed difference density of the singlet `state` of `states`,
/// [`tda`]'s or [`tddft`]'s of `rks`, counted from 0 (module doc): four
/// Fock builds and the Z-vector's, one a product. Its error is first order
/// in the SCF's residual and in the Z-vector's, 1e-9.
///
/// # Panics
///
/// If `states` has no `state`.
///
/// # Errors
///
/// [`solve_right_hand_sides`]': the SCF is not a minimum, or the Z-vector
/// equations did not converge.
pub fn relaxed_density(rks: &Rks, states: &Excitations, state: usize) -> Result<Relaxed> {
    let ao = Ao::new(&rks.basis);
    let kernel = KsKernel::new(&rks.grid, &ao, &rks.scf.density, rks.functional);
    let lagrangian = Lagrangian::new(rks, &kernel, states, state);
    let (z, p) = lagrangian.relax(rks, &kernel)?;
    Ok(Relaxed {
        unrelaxed: to_ao(rks, &lagrangian.p),
        z,
        density: to_ao(rks, &p),
    })
}

/// The nuclear gradient of the excitation energy of the singlet `state` of
/// `states`, [`tda`]'s or [`tddft`]'s of `rks`, counted from 0 (module doc):
/// `3N` values, `3 A + k`, hartree/bohr, the response of the grid and of the
/// fitting set in them. With [`crate::ks_scf::gradient`]'s total it is the
/// excited state's. Its error is first order in the SCF's residual and in
/// the Z-vector's, 1e-9.
///
/// # Panics
///
/// If `states` has no `state`.
///
/// # Errors
///
/// [`relaxed_density`]'s, [`vxc_derivative`]'s and
/// [`ks_kernel::gradient`]'s.
pub fn gradient(rks: &Rks, states: &Excitations, state: usize) -> Result<Vec<f64>> {
    gradient_on(rks, states, state, GridResponse::Full)
}

/// [`gradient`], or at [`GridResponse::Fixed`] the one that holds the
/// grid's points and weights: not the derivative of the excitation energy.
///
/// # Panics
///
/// As [`gradient`].
///
/// # Errors
///
/// [`gradient`]'s.
pub fn gradient_on(
    rks: &Rks,
    states: &Excitations,
    state: usize,
    response: GridResponse,
) -> Result<Vec<f64>> {
    let (scf, grid, basis, functional) = (&rks.scf, &rks.grid, &rks.basis, rks.functional);
    let ao = Ao::new(basis);
    let kernel = KsKernel::new(grid, &ao, &scf.density, functional);
    let lagrangian = Lagrangian::new(rks, &kernel, states, state);
    let (_, p) = lagrangian.relax(rks, &kernel)?;
    let weighted = to_ao(
        rks,
        &lagrangian.weighted(rks, &mean_field(rks, &kernel, &p), &p),
    );

    let density = to_ao(rks, &p);
    // The nuclear repulsion is the ground state's.
    let [mut total, potential, overlap, _] =
        one_electron_terms(basis, &rks.molecule, &density, &weighted);
    add(&mut total, 1.0, &potential);
    add(&mut total, 1.0, &overlap);

    let pair =
        |a: &[f64], b: &[f64]| jk_gradient_pair(basis, &rks.aux, &scf.fit, a, b, scf.exchange);
    add(&mut total, 1.0, &pair(&density, &scf.density));
    let transition = to_ao(rks, &lagrangian.t);
    add(&mut total, 2.0, &pair(&transition, &transition));

    let potentials = vxc_derivative(grid, basis, &scf.density, functional)?;
    let potentials = match response {
        GridResponse::Full => potentials.total(),
        GridResponse::Fixed => potentials.explicit,
    };
    for (total, potential) in total.iter_mut().zip(&potentials) {
        *total += (density.iter().zip(potential))
            .map(|(p, v)| p * v)
            .sum::<f64>();
    }
    let mut s = transition.clone();
    add(&mut s, 1.0, &transpose(&transition, scf.fit.nao()));
    let xc = ks_kernel::gradient_terms(grid, basis, &scf.density, functional, &s, &s)?;
    let xc = match response {
        GridResponse::Full => xc.total(),
        GridResponse::Fixed => xc.explicit,
    };
    add(&mut total, 0.5, &xc);
    Ok(total)
}

/// One state's terms of the module doc's Lagrangian in the basis of the
/// orbitals, each `nmo × nmo` column-major.
struct Lagrangian {
    /// T: X below the diagonal block of the occupied, Yᵀ above.
    t: Vec<f64>,
    /// The unrelaxed P.
    p: Vec<f64>,
    /// M.
    m: Vec<f64>,
    /// `g = f_xc'[S, S]`.
    g: Vec<f64>,
}

impl Lagrangian {
    fn new(rks: &Rks, kernel: &KsKernel, states: &Excitations, state: usize) -> Lagrangian {
        let scf = &rks.scf;
        let (nmo, nocc, x) = (scf.nmo(), scf.occupied, scf.exchange);
        let (nvir, pairs) = (nmo - nocc, (nmo - nocc) * nocc);
        assert!(state < states.energies.len(), "states has no state {state}");
        let of = |vectors: &[f64], a: usize, i: usize| vectors[state * pairs + a + nvir * i];
        let mut t = vec![0.0; nmo * nmo];
        for i in 0..nocc {
            for a in 0..nvir {
                t[nocc + a + nmo * i] = of(&states.x, a, i);
                t[i + nmo * (nocc + a)] = of(&states.y, a, i);
            }
        }
        // T Tᵀ + Tᵀ T is X Xᵀ + Y Yᵀ over the virtuals and Xᵀ X + Yᵀ Y over
        // the occupied, whose sign is minus.
        let turned = transpose(&t, nmo);
        let mut p = transpose_product(&turned, &turned, nmo);
        add(&mut p, 1.0, &transpose_product(&t, &t, nmo));
        for (j, column) in p.chunks_exact_mut(nmo).enumerate() {
            for (i, p) in column.iter_mut().enumerate() {
                match (i < nocc, j < nocc) {
                    (true, true) => *p = -*p,
                    (false, false) => {}
                    _ => *p = 0.0,
                }
            }
        }

        let transition = to_ao(rks, &t);
        let mut s = transition.clone();
        add(&mut s, 1.0, &transpose(&transition, scf.fit.nao()));
        let mut m = coulomb(&scf.fit, &s);
        add(&mut m, 1.0, &kernel.apply(&s));
        if x != 0.0 {
            add(&mut m, -x, &exchange(&scf.fit, &transition));
        }
        m.iter_mut().for_each(|m| *m *= 2.0);
        Lagrangian {
            t,
            p,
            m: to_mo(rks, &m),
            g: to_mo(rks, &kernel.apply2(&s, &s)),
        }
    }

    /// The Z-vector, and `P_rel` in the orbitals' basis.
    fn relax(&self, rks: &Rks, kernel: &KsKernel) -> Result<(Vec<f64>, Vec<f64>)> {
        let (nmo, nocc) = (rks.scf.nmo(), rks.scf.occupied);
        let fock = mean_field(rks, kernel, &self.p);
        // Q = M Tᵀ − Tᵀ M.
        let turned = transpose(&self.t, nmo);
        let mut q = transpose_product(&transpose(&self.m, nmo), &turned, nmo);
        add(&mut q, -1.0, &transpose_product(&self.t, &self.m, nmo));
        let pairs = || (0..nocc).flat_map(move |i| (nocc..nmo).map(move |a| (a, i)));
        let minus_r: Vec<f64> = pairs()
            .map(|(a, i)| {
                let (ai, ia) = (a + nmo * i, i + nmo * a);
                -(4.0 * fock[ai] + 2.0 * self.g[ai] + q[ai] - q[ia])
            })
            .collect();
        let options = cphf::Options {
            tolerance: Z_TOLERANCE,
            ..cphf::Options::default()
        };
        let mut apply = |d: &[f64]| kernel.apply(d);
        let mut solved = solve_right_hand_sides(&rks.scf, &[&minus_r], Some(&mut apply), &options)?;
        let z = solved.solutions.swap_remove(0);
        let mut p = self.p.clone();
        for ((a, i), z) in pairs().zip(&z) {
            p[a + nmo * i] = 0.5 * z;
            p[i + nmo * a] = 0.5 * z;
        }
        Ok((z, p))
    }

    /// The module doc's W in the orbitals' basis, `fock` being `G[p]` of the
    /// relaxed `p`.
    fn weighted(&self, rks: &Rks, fock: &[f64], p: &[f64]) -> Vec<f64> {
        let (nmo, nocc) = (rks.scf.nmo(), rks.scf.occupied);
        let t_m = transpose_product(&transpose(&self.t, nmo), &transpose(&self.m, nmo), nmo);
        let mut w = transpose_product(&self.t, &self.m, nmo);
        add(&mut w, 1.0, &t_m);
        w.iter_mut().for_each(|w| *w *= 0.5);
        for (at, w) in w.iter_mut().enumerate() {
            let column = at / nmo;
            *w += p[at] * rks.scf.orbital_energies[column];
            if column < nocc {
                *w += 2.0 * fock[at] + self.g[at];
            }
        }
        let turned = transpose(&w, nmo);
        (w.iter().zip(&turned))
            .map(|(a, b)| 0.5 * (a + b))
            .collect()
    }
}

/// `G[P] = J − (x/2) K + f_xc` of a symmetric P, both in the orbitals'
/// basis.
fn mean_field(rks: &Rks, kernel: &KsKernel, p: &[f64]) -> Vec<f64> {
    let (fit, x) = (&rks.scf.fit, rks.scf.exchange);
    let p = to_ao(rks, p);
    let mut f = if x == 0.0 {
        coulomb(fit, &p)
    } else {
        let (mut j, k) = jk(fit, &p);
        add(&mut j, -0.5 * x, &k);
        j
    };
    add(&mut f, 1.0, &kernel.apply(&p));
    to_mo(rks, &f)
}

/// `C p Cᵀ`: a density in the orbitals' basis over the basis functions.
fn to_ao(rks: &Rks, p: &[f64]) -> Vec<f64> {
    let nmo = rks.scf.nmo();
    let c = transpose(&rks.scf.c, rks.scf.fit.nao());
    transpose_product(&c, &transpose_product(&transpose(p, nmo), &c, nmo), nmo)
}

/// `Cᵀ F C`: an operator's matrix over the orbitals.
fn to_mo(rks: &Rks, f: &[f64]) -> Vec<f64> {
    let (c, n) = (&rks.scf.c, rks.scf.fit.nao());
    transpose_product(c, &transpose_product(&transpose(f, n), c, n), n)
}

/// `Aᵀ` of a column-major `a` of `rows` rows.
fn transpose(a: &[f64], rows: usize) -> Vec<f64> {
    (0..rows)
        .flat_map(|row| a.iter().skip(row).step_by(rows).copied())
        .collect()
}

/// `a += factor b`.
fn add(a: &mut [f64], factor: f64, b: &[f64]) {
    for (a, b) in a.iter_mut().zip(b) {
        *a += factor * b;
    }
}

/// `rks`'s occupied and virtual orbitals, each `nao` rows column-major.
fn orbitals(rks: &Rks) -> (&[f64], &[f64]) {
    rks.scf.c.split_at(rks.scf.fit.nao() * rks.scf.occupied)
}

/// `Aᵀ B` of two column-major matrices of `n` rows, a column a task.
pub(crate) fn transpose_product(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let column = |b: &[f64]| -> Vec<f64> {
        let dot = |a: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum();
        a.chunks_exact(n).map(dot).collect()
    };
    let columns: Vec<Vec<f64>> = b.par_chunks_exact(n).map(column).collect();
    columns.concat()
}
