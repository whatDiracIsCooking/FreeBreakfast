//! The orbital response of an energy, to first order along a nuclear
//! direction v (#6114): the tangent of `../mp2_gradient`'s
//! [`relax`](fb_dlpno_mp2_gradient::gradient::relax), one more
//! coupled-perturbed solve.
//!
//! - [`RelaxReference`]: `relax`'s result at one geometry with its
//!   multipliers in the orbitals, and the two-electron part's nuclear
//!   derivatives at the relaxed `F̄`, built once and read by every direction.
//! - [`relax_tangent`]: `F̄_response^v` and `(C W̄ Cᵀ)^v`;
//! - [`relax_right_hand_side`]: the same with `z_vo^v` left out, and the
//!   right-hand side it solves, for `interchange`.
//!
//! **The equations.** In the moving frame `C (1 + U^v)` the Fock matrix over
//! the orbitals is `φ = ε`, `φ^v` whole in the core's, the valence's and the
//! virtuals' blocks, so every ε of `relax` is a block of φ. With `F̄` the
//! relaxed one and `Y = A + 4 Cᵀ G[F̄] C_occ`, the multipliers and `W̄` are
//!
//! ```text
//! φ_cc z − z φ_ii = A_ci − A_icᵀ,      φ_vv z − z φ_oo = Y_vo,
//! W̄_same = −½ Y_same,   W̄_ci = z φ_ii − Y_icᵀ,   W̄_vo = z φ_oo,
//! ```
//!
//! c the core, i the valence, o both and v the virtuals. Each is
//! differentiated as it stands. `Y^v` holds `G[F̄^v]`, of which the unknown
//! `z^v`'s share, `−¼ G[δD(z^v)]`, is the coupled-perturbed operator's: the
//! rest is the right-hand side. `notes/relax.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_mp2::linalg::{matmul, unpack_lower};
use fb_dlpno_mp2_gradient::gradient::Relaxed;
use fb_integrals_host::s_overlap::overlap;

use crate::orbital_response::{
    OrbitalResponse, ScfReference, along, two_electron, two_electron_derivatives,
};
use crate::pno::{add, symmetrized};

/// One energy's `relax` at one geometry, and what every direction shares.
#[derive(Clone, Debug)]
pub struct RelaxReference {
    /// `A = Cᵀ [C̄_core, C̄_val]`, `nmo × nocc`.
    a: Vec<f64>,
    /// The multipliers `z`, `nmo × nocc`: `z_ci` in the core's rows and the
    /// valence's columns, `z_ai` in the virtuals' rows, zero elsewhere.
    z: Vec<f64>,
    /// `W̄`, `nmo × nocc`.
    w: Vec<f64>,
    /// `G[F̄]` over the orbitals, `nmo × nmo`, F̄ the relaxed one.
    g: Vec<f64>,
    /// `G^(x)[F̄]` for each of the `3N` coordinates x, `nao × nao` each.
    g_derivatives: Vec<f64>,
}

impl RelaxReference {
    /// The reference of `relaxed = relax(scf, S, n_core, c_bar, f_bar)` at
    /// `reference`'s SCF: no equation is solved again, the multipliers are
    /// read back from `relaxed.fock_response = −sym(C z C_occᵀ)`.
    #[debug_requires(
        eq!(c_bar.len(), reference.nao() * reference.scf.occupied),
        "c_bar is nao × occupied"
    )]
    #[debug_requires(eq!(f_bar.len(), reference.scf.density.len()), "f_bar is nao × nao")]
    #[debug_requires(
        eq!(relaxed.fock_response.len(), f_bar.len()),
        "relaxed is of these orbitals"
    )]
    #[must_use]
    pub fn new(
        reference: &ScfReference,
        c_bar: &[f64],
        f_bar: &[f64],
        relaxed: &Relaxed,
    ) -> RelaxReference {
        let scf = &reference.scf;
        let (nao, nmo, nocc) = (reference.nao(), scf.nmo(), scf.occupied);
        let square = (nao, nao);
        let a = matmul(&scf.c, (nao, nmo), true, c_bar, (nao, nocc), false);

        // Cᵀ S X S C is X's coefficients in the orbitals, −½ z where z is.
        let s = unpack_lower(nao, &overlap(&reference.basis));
        let half = matmul(&s, square, false, &relaxed.fock_response, square, false);
        let mut z = reference.in_orbitals(&matmul(&half, square, false, &s, square, false));
        z.truncate(nmo * nocc);
        let blocks = Blocks::new(reference);
        for (at, z) in z.iter_mut().enumerate() {
            *z = if blocks.multiplier(at) {
                -2.0 * *z
            } else {
                0.0
            };
        }

        let mut f_bar = f_bar.to_vec();
        add(&mut f_bar, 1.0, &relaxed.fock_response);
        let g = reference.in_orbitals(&two_electron(scf, &f_bar));
        let mut y = a.clone();
        add(&mut y, 4.0, &g[..nmo * nocc]);
        let mut phi = vec![0.0; nmo * nmo];
        for (p, e) in scf.orbital_energies.iter().enumerate() {
            phi[p * (nmo + 1)] = *e;
        }
        RelaxReference {
            w: blocks.weighted(&y, &blocks.right(&z, &phi)),
            a,
            z,
            g,
            g_derivatives: two_electron_derivatives(scf, &reference.basis, &reference.aux, &f_bar),
        }
    }

    /// `G^(x)[F̄]`, F̄ the relaxed one, for each of the `3N` coordinates x in
    /// turn.
    pub(crate) fn two_electron_derivatives(&self) -> &[f64] {
        &self.g_derivatives
    }
}

/// [`Relaxed`]'s two matrices differentiated, in their layouts.
#[derive(Clone, Debug)]
pub struct RelaxedTangent {
    /// `F̄_response^v`, `nao × nao`, symmetric.
    pub fock_response: Vec<f64>,
    /// `(C W̄ Cᵀ)^v`, `nao × nao`, not symmetric.
    pub overlap: Vec<f64>,
    /// The first-order z-vector equation's Fock builds.
    pub iterations: usize,
}

/// The derivative along `v` of `relax`'s result, `reference` its own, where
/// the orbitals move by `response` and the energy's adjoints by `c_bar_v`,
/// `[C̄_core^v, C̄_val^v]` at the orbitals so moved, and `f_bar_v`, `F̄_ao^v`,
/// symmetric.
///
/// # Errors
///
/// As `fb_host_scf::cphf::solve_right_hand_sides`: the first-order z-vector
/// equation is not solved to `gradient::Z_TOLERANCE`, or the SCF is not a
/// minimum.
#[debug_requires(eq!(v.len(), 3 * scf.basis.natoms() as usize), "v is 3N numbers")]
#[debug_requires(eq!(c_bar_v.len(), scf.nao() * scf.scf.occupied), "c_bar_v is nao × occupied")]
#[debug_requires(eq!(f_bar_v.len(), scf.scf.density.len()), "f_bar_v is nao × nao")]
#[debug_requires(eq!(reference.a.len(), scf.scf.nmo() * scf.scf.occupied), "reference is of scf")]
pub fn relax_tangent(
    scf: &ScfReference,
    reference: &RelaxReference,
    response: &OrbitalResponse,
    c_bar_v: &[f64],
    f_bar_v: &[f64],
    v: &[f64],
) -> Result<RelaxedTangent> {
    let RelaxRightHandSide {
        right,
        mut fock_response,
        mut overlap,
    } = relax_right_hand_side(scf, reference, response, c_bar_v, f_bar_v, v);
    let solved = scf.solve(&right)?;

    // z_vo^v's share, linear in it: −¼ δD(z) of F̄^v, so −G[δD(z)] of Y^v,
    // and z ε of W̄_vo^v.
    let (blocks, density) = (Blocks::new(scf), &solved.densities[0]);
    let (nmo, nocc) = (blocks.nmo, blocks.nocc);
    add(&mut fock_response, -0.25, density);
    let mut y = scf.in_orbitals(&two_electron(&scf.scf, density));
    y.truncate(nmo * nocc);
    y.iter_mut().for_each(|y| *y = -*y);
    let mut z_phi = vec![0.0; nmo * nocc];
    let columns = z_phi.chunks_exact_mut(nmo);
    for ((column, z), e) in columns
        .zip(solved.solutions[0].chunks_exact(nmo - nocc))
        .zip(&scf.scf.orbital_energies)
    {
        add(&mut column[nocc..], *e, z);
    }
    let w = blocks.weighted(&y, &z_phi);
    add(&mut overlap, 1.0, &blocks.in_aos(&w));
    Ok(RelaxedTangent {
        fock_response,
        overlap,
        iterations: solved.iterations[0],
    })
}

/// [`relax_tangent`] stopped before its solve.
///
/// `z_vo^v = H⁻¹ r^v` enters the energy's second derivative along x and v as
/// `⟨z_vo^v, B^x⟩`, `B^x` the coupled-perturbed equations' right-hand side
/// along x, whose solution is `U_vo^x`: so as `⟨r^v, U_vo^x⟩`.
#[derive(Clone, Debug)]
pub struct RelaxRightHandSide {
    /// `r^v = Y_vo^v − (φ_vv^v z − z φ_oo^v)`, `Y^v` without `z_vo^v`'s
    /// share, `nvir × nocc`: the first-order z-vector equation is
    /// `H z_vo^v = r^v`.
    pub right: Vec<f64>,
    /// [`RelaxedTangent::fock_response`] at `z_vo^v = 0`.
    pub fock_response: Vec<f64>,
    /// [`RelaxedTangent::overlap`] at `z_vo^v = 0`.
    pub overlap: Vec<f64>,
}

/// The right-hand side of [`relax_tangent`]'s equation and its result
/// without the solution, from the same arguments. Nothing is solved, so
/// nothing can fail.
#[debug_requires(eq!(v.len(), 3 * scf.basis.natoms() as usize), "v is 3N numbers")]
#[debug_requires(eq!(c_bar_v.len(), scf.nao() * scf.scf.occupied), "c_bar_v is nao × occupied")]
#[debug_requires(eq!(f_bar_v.len(), scf.scf.density.len()), "f_bar_v is nao × nao")]
#[debug_requires(eq!(reference.a.len(), scf.scf.nmo() * scf.scf.occupied), "reference is of scf")]
#[must_use]
pub fn relax_right_hand_side(
    scf: &ScfReference,
    reference: &RelaxReference,
    response: &OrbitalResponse,
    c_bar_v: &[f64],
    f_bar_v: &[f64],
    v: &[f64],
) -> RelaxRightHandSide {
    let blocks = Blocks::new(scf);
    let (nmo, nocc) = (blocks.nmo, blocks.nocc);
    let (nao, turn) = (scf.nao(), &response.turn);
    let eps = &scf.scf.orbital_energies;

    // A^v = U^vᵀ A + Cᵀ C̄^v.
    let mut a_v = matmul(turn, (nmo, nmo), true, &reference.a, (nmo, nocc), false);
    let moved = matmul(&scf.scf.c, (nao, nmo), true, c_bar_v, (nao, nocc), false);
    add(&mut a_v, 1.0, &moved);

    // (ε_c − ε_i) z_ci^v = (A_ci − A_ic)^v − (φ_cc^v z − z φ_ii^v)_ci.
    let phi_v = blocks.diagonal(&response.fock);
    let mut turned = blocks.left(&phi_v, &reference.z);
    add(&mut turned, -1.0, &blocks.right(&reference.z, &phi_v));
    let mut z_core = vec![0.0; nmo * nocc];
    for i in scf.n_core..nocc {
        for c in 0..scf.n_core {
            let at = c + nmo * i;
            z_core[at] = (a_v[at] - a_v[i + nmo * c] - turned[at]) / (eps[c] - eps[i]);
        }
    }

    let mut fock_response = blocks.moved(&reference.z, response);
    add(&mut fock_response, 1.0, &blocks.in_aos(&z_core));
    fock_response = symmetrized(&fock_response, nao);
    fock_response.iter_mut().for_each(|f| *f = -*f);

    // Y^v = A^v + 4 (Cᵀ G[F̄] C)^v over the occupied columns.
    let mut f_v = f_bar_v.to_vec();
    add(&mut f_v, 1.0, &fock_response);
    let mut g_v = two_electron(&scf.scf, &f_v);
    add(&mut g_v, 1.0, &along(&reference.g_derivatives, v));
    let mut g_v = scf.in_orbitals(&g_v);
    let all = (nmo, nmo);
    let gu = matmul(&reference.g, all, false, turn, all, false);
    add(&mut g_v, 2.0, &symmetrized(&gu, nmo));
    let mut y = a_v;
    add(&mut y, 4.0, &g_v[..nmo * nocc]);
    let right = (0..nocc)
        .flat_map(|i| nmo * i + nocc..nmo * (i + 1))
        .map(|at| y[at] - turned[at])
        .collect();

    // (z φ_oo)^v, φ_oo = ε.
    let mut z_phi = blocks.right(&reference.z, &phi_v);
    let columns = z_phi.chunks_exact_mut(nmo).zip(z_core.chunks_exact(nmo));
    for ((out, z), e) in columns.zip(eps) {
        add(out, *e, z);
    }
    let w_v = blocks.weighted(&y, &z_phi);
    let mut overlap = blocks.moved(&reference.w, response);
    add(&mut overlap, 1.0, &blocks.in_aos(&w_v));
    RelaxRightHandSide {
        right,
        fock_response,
        overlap,
    }
}

/// The orbitals' blocks, and the products over them.
struct Blocks<'a> {
    scf: &'a ScfReference,
    nmo: usize,
    nocc: usize,
}

impl<'a> Blocks<'a> {
    fn new(scf: &'a ScfReference) -> Blocks<'a> {
        Blocks {
            scf,
            nmo: scf.scf.nmo(),
            nocc: scf.scf.occupied,
        }
    }

    /// The core 0, the valence 1, the virtuals 2.
    fn of(&self, p: usize) -> usize {
        usize::from(p >= self.scf.n_core) + usize::from(p >= self.nocc)
    }

    /// Whether `z` has the element `at` of a `nmo × nocc` matrix.
    fn multiplier(&self, at: usize) -> bool {
        matches!(
            (self.of(at % self.nmo), self.of(at / self.nmo)),
            (0, 1) | (2, _)
        )
    }

    /// `φ` with everything between the blocks left out.
    fn diagonal(&self, phi: &[f64]) -> Vec<f64> {
        let keep = |at: usize| self.of(at % self.nmo) == self.of(at / self.nmo);
        phi.iter()
            .enumerate()
            .map(|(at, x)| if keep(at) { *x } else { 0.0 })
            .collect()
    }

    /// `φ X` of a `nmo × nocc` X.
    fn left(&self, phi: &[f64], x: &[f64]) -> Vec<f64> {
        let (nmo, nocc) = (self.nmo, self.nocc);
        matmul(phi, (nmo, nmo), false, x, (nmo, nocc), false)
    }

    /// `X φ_oo` of a `nmo × nocc` X.
    fn right(&self, x: &[f64], phi: &[f64]) -> Vec<f64> {
        let (nmo, nocc) = (self.nmo, self.nocc);
        let phi: Vec<f64> = (0..nocc)
            .flat_map(|i| &phi[nmo * i..nmo * i + nocc])
            .copied()
            .collect();
        matmul(x, (nmo, nocc), false, &phi, (nocc, nocc), false)
    }

    /// `W̄` from Y and `z φ_oo`; the valence-core block is carried by the
    /// core-valence one.
    fn weighted(&self, y: &[f64], z_phi: &[f64]) -> Vec<f64> {
        let nmo = self.nmo;
        (0..nmo * self.nocc)
            .map(|at| {
                let (p, i) = (at % nmo, at / nmo);
                match (self.of(p), self.of(i)) {
                    (a, b) if a == b => -0.5 * y[at],
                    (0, 1) => z_phi[at] - y[i + nmo * p],
                    (2, _) => z_phi[at],
                    _ => 0.0,
                }
            })
            .collect()
    }

    /// `C X C_occᵀ` of a `nmo × nocc` X.
    fn in_aos(&self, x: &[f64]) -> Vec<f64> {
        let (nao, nmo, nocc) = (self.scf.nao(), self.nmo, self.nocc);
        let c = &self.scf.scf.c;
        let half = matmul(c, (nao, nmo), false, x, (nmo, nocc), false);
        let c_occ = &c[..nao * nocc];
        matmul(&half, (nao, nocc), false, c_occ, (nao, nocc), true)
    }

    /// `(C X C_occᵀ)^v` at a fixed X, `C (U^v X) C_occᵀ + C X (C U^v)_occᵀ`,
    /// U^v the orbitals' turn.
    fn moved(&self, x: &[f64], response: &OrbitalResponse) -> Vec<f64> {
        let (nao, nmo, nocc) = (self.scf.nao(), self.nmo, self.nocc);
        let mut out = self.in_aos(&self.left(&response.turn, x));
        let half = matmul(&self.scf.scf.c, (nao, nmo), false, x, (nmo, nocc), false);
        let c_occ_v = [&response.c_core[..], &response.c_val].concat();
        let right = matmul(&half, (nao, nocc), false, &c_occ_v, (nao, nocc), true);
        add(&mut out, 1.0, &right);
        out
    }
}
