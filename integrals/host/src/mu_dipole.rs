//! The dipole integrals about a fixed origin O, `μ^c_μν = <μ| (r − O)_c
//! |ν>` for c = x, y, z, as spherical matrices, computed on the host: the
//! moments of the position operator, with no charge, so an electronic
//! dipole is `−Σ D μ`. The IR intensities' explicit and response parts
//! read them (`docs/hessian.md`, "Intensities"). A port of
//! `experimental/one_electron_gradients`' `dipole`, onto the crate's
//! shells and drivers.
//!
//! **Per axis, from the overlaps.** Writing `x − O_x = x_B + (B_x − O_x)`,
//! the one-axis moment is the overlap one power further up the ket,
//! `m_ij = s_i(j+1) + (B_x − O_x) s_ij`, and a Cartesian primitive pair's
//! dipole along c is that moment on c's axis times the plain overlaps on
//! the other two.
//!
//! **The layout and the threads.** Component c is the `n × n` column-major
//! matrix at `c n²`, `n = nao_sphe`, written by
//! [`one_electron_derivative`]'s driver: one rayon task per shell writing
//! its columns of the three matrices, each value once, so the matrices are
//! bitwise the same on any thread count.
//!
//! [`one_electron_derivative`]: crate::one_electron_derivative

use contracts::debug_requires;
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::eq;

use crate::gradients::gradient_shells;
use crate::one_electron_derivative::by_columns;
use crate::shells::obara_saika;

/// The one-axis moment `<x_A^i| (x − O)^e |x_B^j>` of a primitive pair,
/// `e` 0 or 1, from the axis's overlaps `s` (row width `d`, the ket one
/// power past `j`) and `bo = B − O` on that axis: `s_ij`, or
/// `s_i(j+1) + bo s_ij`.
pub(crate) fn moment(s: &[f64], d: usize, bo: f64, e: usize, i: usize, j: usize) -> f64 {
    let plain = s[i * d + j];
    if e == 0 {
        plain
    } else {
        bo.mul_add(plain, s[i * d + j + 1])
    }
}

/// The dipole integrals of `basis` about `origin` (bohr), `<μ| (r − O)_c
/// |ν>` for c = x, y, z, written into `out`, every value of it: three
/// spherical `nao_sphe × nao_sphe` column-major matrices, component c at
/// `c nao_sphe²`, each symmetric. The coefficients are used as `basis`
/// holds them; place it `primitive_normalized()`, as
/// [`overlap`](crate::s_overlap::overlap)'s.
///
/// ```
/// use fb_integrals_host::mu_dipole::dipole_into;
///
/// let h = fb_io::xyz::parse_xyz("1\n\nH 0 0 0.5\n", 0, 2).unwrap();
/// let basis = fb_io::basis::resolve_basis("sto-3g")
///     .unwrap()
///     .primitive_normalized()
///     .place(&h)
///     .unwrap();
/// // One s function: its dipole is its center times its norm, about 1.
/// let mut mu = vec![0.0; 3];
/// dipole_into(&basis, [0.0; 3], &mut mu);
/// let z = 0.5 * fb_core::constants::BOHR_PER_ANGSTROM;
/// assert!(mu[0].abs() < 1e-15 && mu[1].abs() < 1e-15 && (mu[2] - z).abs() < 1e-8);
/// ```
#[debug_requires(
    eq!(Some(out.len()), (basis.nao_sphe() as usize).pow(2).checked_mul(3)),
    "out is 3 nao_sphe²"
)]
pub fn dipole_into(basis: &BasisSet, origin: [f64; 3], out: &mut [f64]) {
    let views = SolidHarmonics::through(basis);
    let (shells, _) = gradient_shells(basis);
    let ncart = views[views.len() - 1].ncart();
    by_columns(
        basis,
        &views,
        &shells,
        out,
        || vec![0.0; 3 * ncart * ncart],
        |block, a, b, emit| {
            let (va, vb) = (&views[a.l], &views[b.l]);
            let ncb = vb.ncart();
            let size = va.ncart() * ncb;
            let block = &mut block[..3 * size];
            block.fill(0.0);
            // The ket one power up, for the moment.
            let d = b.l + 2;
            let bo = [0, 1, 2].map(|k| b.center[k] - origin[k]);
            for &(ea, ca) in &a.primitives {
                for &(eb, cb) in &b.primitives {
                    let s: [Vec<f64>; 3] = std::array::from_fn(|k| {
                        obara_saika(a.l, b.l + 1, ea, eb, a.center[k], b.center[k])
                    });
                    let c = ca * cb;
                    for (ia, pa) in va.powers().iter().enumerate() {
                        for (ib, pb) in vb.powers().iter().enumerate() {
                            let plain = [0, 1, 2].map(|k| s[k][pa[k] * d + pb[k]]);
                            for k in 0..3 {
                                let mk = moment(&s[k], d, bo[k], 1, pa[k], pb[k]);
                                block[k * size + ia * ncb + ib] +=
                                    c * mk * plain[(k + 1) % 3] * plain[(k + 2) % 3];
                            }
                        }
                    }
                }
            }
            for k in 0..3 {
                emit(k, 1.0, &block[k * size..(k + 1) * size]);
            }
        },
    );
}
