//! The nuclear gradient of the two-component DLU core Hamiltonian's energy,
//! `E = Re tr(D h)` over the contracted functions at a complex density
//! (#6176; `notes/spinor_dlu_gradient.md` is the account).
//!
//! As in [`crate::dlu_gradient`], each atom's `X_A` and `R_A` belong to the
//! isolated atom ([`crate::spinor_dlu`]) and do not move, so only the
//! molecule's V, T and W are differentiated and no eigenproblem is. With
//! `G = R P D Pᵀ R†` over the uncontracted primitives and
//! `Q = X G X† / 4c²`,
//!
//! ```text
//! ∂E = Re tr[G ∂V] + Re tr[(X G + G X† − X G X†) ∂T] + Re tr[Q ∂W],
//! W = 1 ⊗ p·Vp + i Σ_k σ_k ⊗ (pV×p)_k.
//! ```
//!
//! The integrals carry no spin, so each is contracted with a real matrix:
//! V, T and `p·Vp` with the real part of their weight's spin trace, and
//! `(pV×p)_k` with `M^k = Re i Σ_st (σ_k)_st (Q_ts)ᵀ`,
//!
//! ```text
//! M^x = −Im (Q_ab + Q_ba)ᵀ,  M^y = Re (Q_ba − Q_ab)ᵀ,  M^z = −Im (Q_aa − Q_bb)ᵀ.
//! ```
//!
//! **The screened operator has the same gradient.** The X2C-AMFI blocks
//! ([`crate::spinor_dlu::screening`]) are made of one atom's shells, one-centre
//! integrals and that atom's spherical density, so they do not change with
//! the geometry ([`crate::soc_integral_gradient`]'s argument) and add
//! nothing here; `tests/spinor_dlu_gradient.rs` checks it.

use contracts::debug_requires;
use faer::{Mat, MatRef, c64};
use fb_basis::molecule::Molecule;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_integrals_host::t_kinetic_gradient::kinetic_gradient;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_gradient::potential_en_gradient;

use crate::pvp_gradient::{pvp_gradient, pvxp_gradient};
use crate::spinor_dlu::SpinorDlu;
use crate::spinor_x2c::NuclearModel;

/// `Re tr(D ∂h/∂R_Ak)` of the bare or screened core Hamiltonian of `parts`
/// ([`crate::spinor_dlu::spinor_dlu_parts`]) on `molecule`, the molecule
/// `parts` was built on, at speed of light `c`: `3 n_atom` numbers, atom
/// `A`'s `k` at `3 A + k`. `d` is a two-component density `2n × 2n` over the
/// contracted functions, `E = Re Σ_ij D_ij h_ji`; only its Hermitian part
/// counts.
///
/// # Errors
///
/// [`Error::config`] if the nuclei of `parts` are Gaussian: the derivative
/// integrals here are the point charges'.
#[debug_requires(c > 0.0, "c is a speed")]
#[debug_requires(
    eq!(molecule.atoms().len(), parts.uncontraction.basis.natoms() as usize),
    "molecule is the one parts was built on"
)]
#[debug_requires(eq!(d.len(), 4 * parts.uncontraction.n_contracted.pow(2)), "d is 2n × 2n")]
pub fn spinor_dlu_gradient(
    parts: &SpinorDlu,
    molecule: &Molecule,
    c: f64,
    d: &[c64],
) -> Result<Vec<f64>> {
    if parts.model != NuclearModel::Point {
        return Err(Error::config(
            "the two-component DLU gradient takes NuclearModel::Point: it has no Gaussian \
             nucleus's derivative integrals",
        ));
    }
    let weights = weights(parts, c, d);
    let basis = &parts.uncontraction.basis;
    let charges = point_charges(molecule);
    let mut g = potential_en_gradient(basis, &charges, &weights.v);
    for term in [
        kinetic_gradient(basis, &weights.t),
        pvp_gradient(basis, &charges, &weights.pvp),
        pvxp_gradient(
            basis,
            &charges,
            weights.pvxp.each_ref().map(|m| Some(&m[..])),
        ),
    ] {
        for (g, term) in g.iter_mut().zip(term) {
            *g += term;
        }
    }
    Ok(g)
}

/// The real `N × N` matrices the derivative integrals are contracted with,
/// column-major.
struct Weights {
    v: Vec<f64>,
    t: Vec<f64>,
    pvp: Vec<f64>,
    pvxp: [Vec<f64>; 3],
}

fn weights(parts: &SpinorDlu, c: f64, d: &[c64]) -> Weights {
    let u = &parts.uncontraction;
    let (big, small) = (u.n_uncontracted, u.n_contracted);
    let view = |m| MatRef::from_column_major_slice(m, 2 * big, 2 * big);
    let (x, r): (MatRef<'_, c64>, MatRef<'_, c64>) = (view(&parts.x), view(&parts.r));
    let d = MatRef::from_column_major_slice(d, 2 * small, 2 * small);
    let p = Mat::from_fn(2 * big, 2 * small, |i, j| {
        let same_spin = i / big == j / small;
        c64::new(
            if same_spin {
                u.p[i % big + j % small * big]
            } else {
                0.0
            },
            0.0,
        )
    });
    let rp = r * &p;
    let g = &rp * d * rp.adjoint();
    let xg = x * &g;
    let xgx = &xg * x.adjoint();
    let t = &xg + &g * x.adjoint() - &xgx;
    let q = &xgx * faer::Scale(c64::new(0.25 / (c * c), 0.0));

    let real = |f: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
        (0..big * big).map(|k| f(k % big, k / big)).collect()
    };
    let spin_trace = |m: &Mat<c64>| real(&|i, j| m[(i, j)].re + m[(i + big, j + big)].re);
    Weights {
        v: spin_trace(&g),
        t: spin_trace(&t),
        pvp: spin_trace(&q),
        // The transposes of the module doc: element (i, j) reads Q at (j, i).
        pvxp: [
            real(&|i, j| -(q[(j, i + big)].im + q[(j + big, i)].im)),
            real(&|i, j| q[(j + big, i)].re - q[(j, i + big)].re),
            real(&|i, j| q[(j + big, i + big)].im - q[(j, i)].im),
        ],
    }
}
