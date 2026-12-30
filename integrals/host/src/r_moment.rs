//! Computes the multipole moment integrals about a fixed origin O, as
//! spherical matrices, on the host.
//!
//! They are `M^e_μν = <μ| (r − O)^e |ν>` for every Cartesian power `e =
//! (e_x, e_y, e_z)` of one total degree, the order: the dipole at order 1,
//! the quadrupole at 2 and the octupole at 3. They are the moments of the
//! position operator, with no charge, raw Cartesian (the quadrupole is the
//! plain second moment, not its traceless form), so an electronic moment is
//! `−Σ D M^e`. The IR intensities read the dipole (`docs/hessian.md`,
//! "Intensities").
//!
//! **The components.** An order's powers run in lexicographic order,
//! [`components`]: x, y, z; xx, xy, xz, yy, yz, zz; xxx, xxy, xxz, xyy,
//! xyz, xzz, yyy, yyz, yzz, zzz, `(order + 1)(order + 2) / 2` of them.
//!
//! **Per axis, from the overlaps.** Writing `x − O_x = x_B + (B_x − O_x)`,
//! the one-axis moment is a binomial sum of the overlaps further up the
//! ket, `m^e_ij = Σ_k C(e, k) (B_x − O_x)^(e − k) s_i(j+k)`, and a
//! Cartesian primitive pair's moment is the product of its three axes'.
//! [`moment_via_cartesian`] expands about the bra's centre instead, `(A_x
//! − O_x)` and `s_(i+k)j`, kept to check against.
//!
//! **A moving origin.** O stays put while the atoms move: the derivatives
//! of these integrals by an atom move the basis alone. The origin's own
//! derivative is exact in the lower orders, `∂/∂O_k (r − O)^e = −e_k (r −
//! O)^(e − 1_k)`, the overlap at `e = 1_k`, so an origin that follows the
//! atoms, `O = Σ_A w_A R_A` (a centre of mass or of charge), is a
//! consumer's assembly and no entry point here: its gradient is `∂_A + w_A
//! ∂_O`, its Hessian `∂²_AB + w_B ∂_A ∂_O + w_A ∂_O ∂_B + w_A w_B ∂²_O`.
//!
//! **The layout and the threads.** Component c is the `n × n` column-major
//! matrix at `c n²`, `n = nao_sphe`, written by
//! [`one_electron_derivative`]'s driver: one rayon task per shell writing
//! its columns of every component's matrix, each value once, so the
//! matrices are bitwise the same on any thread count.
//!
//! [`one_electron_derivative`]: crate::one_electron_derivative

use contracts::debug_requires;
use fb_basis::{BasisSet, Shell, SolidHarmonics};
use fb_core::primitives::binomial;
use fb_core::{eq, le};

use crate::gradients::gradient_shells;
use crate::one_electron_derivative::by_columns;
use crate::shells::{obara_saika, small, via_cartesian};

/// The highest order [`moment_into`] takes, the octupole's.
pub const MAX_ORDER: usize = 3;

/// The Cartesian powers `[e_x, e_y, e_z]` of total degree `order`, in the
/// order [`moment_into`] writes their matrices: lexicographic, x before y
/// before z, so `xy` is `[1, 1, 0]` and comes before `xz`.
///
/// ```
/// use fb_integrals_host::r_moment::components;
///
/// assert_eq!(components(1), [[1, 0, 0], [0, 1, 0], [0, 0, 1]]);
/// assert_eq!(components(2)[1], [1, 1, 0]);
/// assert_eq!(components(3).len(), 10);
/// ```
#[debug_requires(le!(1, order) && le!(order, MAX_ORDER), "order is 1 to MAX_ORDER")]
#[must_use]
pub fn components(order: usize) -> Vec<[usize; 3]> {
    let mut powers = Vec::with_capacity((order + 1) * (order + 2) / 2);
    for x in (0..=order).rev() {
        for y in (0..=order - x).rev() {
            powers.push([x, y, order - x - y]);
        }
    }
    powers
}

/// The one-axis moment `<x_A^i| (x − O)^e |x_B^j>` of a primitive pair
/// from the axis's overlaps `s` (row width `d`, the ket at least `e`
/// powers past `j`) and `bo = B − O` on that axis: `Σ_k C(e, k) bo^(e − k)
/// s_i(j+k)`, by Horner's rule in `bo`.
pub(crate) fn moment(s: &[f64], d: usize, bo: f64, e: usize, i: usize, j: usize) -> f64 {
    let row = &s[i * d + j..];
    let mut sum = row[0];
    let e = small(e);
    for (k, &up) in (1..=e).zip(&row[1..]) {
        sum = bo.mul_add(sum, binomial(e, k) * up);
    }
    sum
}

/// Writes the moment integrals of `basis` about `origin` (bohr) at `order`
/// into `out`, one matrix per component.
///
/// They are `<μ| (r − O)^e |ν>` for each power `e` of
/// [`components`]`(order)`, written into `out`, every value of it: one
/// spherical `nao_sphe × nao_sphe` column-major matrix per component,
/// component c at `c nao_sphe²`, each symmetric. The coefficients are used
/// as `basis` holds them; place it `primitive_normalized()`, as
/// [`overlap`](crate::s_overlap::overlap)'s.
///
/// ```
/// use fb_integrals_host::r_moment::moment_into;
///
/// let h = fb_io::xyz::parse_xyz("1\n\nH 0 0 0.5\n", 0, 2).unwrap();
/// let basis = fb_io::basis::resolve_basis("sto-3g")
///     .unwrap()
///     .primitive_normalized()
///     .place(&h)
///     .unwrap();
/// // One s function: its dipole is its center times its norm, about 1.
/// let mut mu = vec![0.0; 3];
/// moment_into(&basis, [0.0; 3], 1, &mut mu);
/// let z = 0.5 * fb_core::constants::BOHR_PER_ANGSTROM;
/// assert!(mu[0].abs() < 1e-15 && mu[1].abs() < 1e-15 && (mu[2] - z).abs() < 1e-8);
/// // Its zz second moment is z² plus the spread along z, 1 / (4 a) for a
/// // single Gaussian, so above z².
/// let mut q = vec![0.0; 6];
/// moment_into(&basis, [0.0; 3], 2, &mut q);
/// assert!(q[5] > z * z && (q[0] - q[3]).abs() < 1e-15);
/// ```
#[debug_requires(le!(1, order) && le!(order, MAX_ORDER), "order is 1 to MAX_ORDER")]
#[debug_requires(
    eq!(
        Some(out.len()),
        (basis.nao_sphe() as usize).pow(2).checked_mul(components(order).len())
    ),
    "out is one nao_sphe² matrix per component"
)]
pub fn moment_into(basis: &BasisSet, origin: [f64; 3], order: usize, out: &mut [f64]) {
    let powers = components(order);
    let nc = powers.len();
    let views = SolidHarmonics::through(basis);
    let (shells, _) = gradient_shells(basis);
    let ncart = views[views.len() - 1].ncart();
    by_columns(
        basis,
        &views,
        &shells,
        out,
        || vec![0.0; nc * ncart * ncart],
        |block, a, b, emit| {
            let (va, vb) = (&views[a.l], &views[b.l]);
            let ncb = vb.ncart();
            let size = va.ncart() * ncb;
            let block = &mut block[..nc * size];
            block.fill(0.0);
            // The ket `order` powers up, for the moment.
            let d = b.l + order + 1;
            let bo = [0, 1, 2].map(|k| b.center[k] - origin[k]);
            for &(ea, ca) in &a.primitives {
                for &(eb, cb) in &b.primitives {
                    let s: [Vec<f64>; 3] = std::array::from_fn(|k| {
                        obara_saika(a.l, b.l + order, ea, eb, a.center[k], b.center[k])
                    });
                    let c = ca * cb;
                    for (ia, pa) in va.powers().iter().enumerate() {
                        for (ib, pb) in vb.powers().iter().enumerate() {
                            // Each axis's moment at every power through the order.
                            let mut axis = [[0.0; MAX_ORDER + 1]; 3];
                            for (k, row) in axis.iter_mut().enumerate() {
                                for (e, m) in row[..=order].iter_mut().enumerate() {
                                    *m = moment(&s[k], d, bo[k], e, pa[k], pb[k]);
                                }
                            }
                            for (comp, e) in powers.iter().enumerate() {
                                block[comp * size + ia * ncb + ib] +=
                                    c * axis[0][e[0]] * axis[1][e[1]] * axis[2][e[2]];
                            }
                        }
                    }
                }
            }
            for comp in 0..nc {
                emit(comp, 1.0, &block[comp * size..(comp + 1) * size]);
            }
        },
    );
}

/// Returns [`moment_into`] by another route, kept to check it against.
///
/// The route is the shells' textbook driver, one packed triangle per
/// component, each shell pair's Cartesian block expanded about the bra's
/// centre, `(x − O_x) = x_A + (A_x − O_x)`, then carried to the solid
/// harmonics. The components' lower triangles one after another, component
/// c's `(μ, ν)`, `ν <= μ`, at `c n (n + 1) / 2 +
/// `[`lower_index`](fb_core::primitives::lower_index)`(μ, ν)`, `n =
/// nao_sphe`; the same values as [`moment_into`]'s to rounding.
#[debug_requires(le!(1, order) && le!(order, MAX_ORDER), "order is 1 to MAX_ORDER")]
#[must_use]
pub fn moment_via_cartesian(basis: &BasisSet, origin: [f64; 3], order: usize) -> Vec<f64> {
    let views = SolidHarmonics::through(basis);
    components(order)
        .iter()
        .flat_map(|&e| {
            via_cartesian(
                basis,
                &views,
                || (),
                |(), a, va, b, vb| bra_block(a, va, b, vb, origin, e),
            )
        })
        .collect()
}

/// The contracted Cartesian block `<a| (r − O)^e |b>` of two shells,
/// `ncart_a × ncart_b` at `ia * ncart_b + ib`, each axis's moment a
/// binomial sum of the overlaps up the bra.
fn bra_block(
    a: &Shell,
    va: &SolidHarmonics,
    b: &Shell,
    vb: &SolidHarmonics,
    origin: [f64; 3],
    e: [usize; 3],
) -> Vec<f64> {
    let (ca, cb) = (a.center(), b.center());
    let (ca, cb) = ([ca.x, ca.y, ca.z], [cb.x, cb.y, cb.z]);
    let ao = [0, 1, 2].map(|k| ca[k] - origin[k]);
    let d = vb.l() + 1;
    let mut block = vec![0.0; va.ncart() * vb.ncart()];
    for pa in a.primitives() {
        for pb in b.primitives() {
            let axes: [Vec<f64>; 3] = std::array::from_fn(|k| {
                obara_saika(
                    va.l() + e[k],
                    vb.l(),
                    pa.exponent,
                    pb.exponent,
                    ca[k],
                    cb[k],
                )
            });
            let c = pa.coefficient * pb.coefficient;
            let one = |k: usize, i: usize, j: usize| -> f64 {
                let top = small(e[k]);
                (0..=top)
                    .zip(0..)
                    .map(|(power, m)| {
                        binomial(top, power) * ao[k].powi(top - power) * axes[k][(i + m) * d + j]
                    })
                    .sum()
            };
            for (ia, pa) in va.powers().iter().enumerate() {
                for (ib, pb) in vb.powers().iter().enumerate() {
                    block[ia * vb.ncart() + ib] +=
                        c * one(0, pa[0], pb[0]) * one(1, pa[1], pb[1]) * one(2, pa[2], pb[2]);
                }
            }
        }
    }
    block
}
