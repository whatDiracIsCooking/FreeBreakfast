//! `:integrals`: one atom's one-electron integrals over the spherical
//! layout of its shells, [`AtomicIntegrals`] and [`atomic_integrals`].

use fb_basis::{BasisSet, Shell, spherical_transform_matrix};
use fb_core::error_handling::{Error, Result};

use super::one_electron::{one_center_kinetic, one_center_nuclear, one_center_overlap};

/// The rank-agnostic change of one index, `rotate_transform`: contracts the
/// slowest index of `input` (extent `u_rows`) with the `u_rows × u_cols`
/// column-major `u` and makes the result the fastest index. Applied once per
/// index, it carries a rank-r tensor over the Cartesian layout to the
/// spherical one with every index back in place. The C++ loop order, so the
/// same sums.
fn rotate_transform(input: &[f64], u: &[f64], u_rows: usize, u_cols: usize) -> Vec<f64> {
    let rest = input.len() / u_rows;
    let mut out = vec![0.0; rest * u_cols];
    for d in 0..u_rows {
        for l in 0..u_cols {
            let w = u[d + (u_rows * l)];
            if w == 0.0 {
                continue;
            }
            for r in 0..rest {
                out[l + (u_cols * r)] += w * input[r + (rest * d)];
            }
        }
    }
    out
}

/// `m`, of rank `rank` over the Cartesian layout, carried to the spherical
/// one: `to_spherical`.
fn to_spherical(mut m: Vec<f64>, u: &[f64], ncart: usize, nsph: usize, rank: i32) -> Vec<f64> {
    for _ in 0..rank {
        m = rotate_transform(&m, u, ncart, nsph);
    }
    m
}

/// One atom's integrals over the spherical layout of its shells,
/// `AtomicIntegrals`: `n` = the sum of each shell's `function_count_sphe()`,
/// every matrix flat and column-major.
pub(crate) struct AtomicIntegrals {
    /// n, the spherical AO count.
    pub(crate) nao_sphe: usize,
    /// S, n × n.
    pub(crate) overlap: Vec<f64>,
    /// T, n × n.
    pub(crate) kinetic: Vec<f64>,
    /// V, n × n: attraction to the atom's own nucleus, charge z.
    pub(crate) nuclear: Vec<f64>,
}

/// S, T and V of one atom's `shells`, over their spherical layout:
/// `atomic_integrals`. The two-electron part is the radial blocks' own
/// (`radial`), never a tensor over this layout.
///
/// S, T and V are computed over the Cartesian components and brought to
/// the spherical layout with [`spherical_transform_matrix`] of the shells.
/// So the convention is the tree's: coefficients multiply unnormalized
/// Cartesian primitives, and the spherical columns run `m = −l..+l`. `z` is the
/// nuclear charge V attracts to; the shells are all on one center (which
/// one does not matter: the integrals are translation invariant).
///
/// `InvalidConfig` if `shells` is empty or its centers differ.
#[expect(
    clippy::float_cmp,
    reason = "one atom's shells carry the same stored center, bit for bit"
)]
pub(crate) fn atomic_integrals(z: i32, shells: &[Shell]) -> Result<AtomicIntegrals> {
    let Some(front) = shells.first() else {
        return Err(Error::config("atomic_integrals: the atom has no shells"));
    };
    let center = front.center();
    for shell in shells {
        let c = shell.center();
        if c.x != center.x || c.y != center.y || c.z != center.z {
            return Err(Error::config(
                "atomic_integrals: the shells are not all on one center",
            ));
        }
    }
    let basis = BasisSet::new(shells.to_vec());
    let ncart = basis.nao_cart() as usize;
    let nsph = basis.nao_sphe() as usize;

    let mut u = vec![0.0; ncart * nsph];
    spherical_transform_matrix(&basis, &mut u);
    Ok(AtomicIntegrals {
        nao_sphe: nsph,
        overlap: to_spherical(one_center_overlap(&basis), &u, ncart, nsph, 2),
        kinetic: to_spherical(one_center_kinetic(&basis), &u, ncart, nsph, 2),
        nuclear: to_spherical(one_center_nuclear(z, &basis), &u, ncart, nsph, 2),
    })
}
