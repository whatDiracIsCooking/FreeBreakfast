//! RHF's orbital-energy gaps and their floored inverse, the diagonal the
//! orbital Hessian's solvers share: the one loop that builds them.

use contracts::debug_requires;
use fb_core::le;

use fb_orbital_opt::DENOMINATOR_FLOOR;

/// RHF's orbital-energy gaps `ε_a − ε_i` into `gaps` and the
/// preconditioner `(ε_a − ε_i)⁻¹` into `inverse`, each at `a + n_vir i`,
/// a pair at or under [`DENOMINATOR_FLOOR`] left unscaled (1): the
/// diagonal of the CPHF's system, the stability check's Davidson and the
/// instability follow's. `epsilon` is the orbital energies, ascending,
/// its first `o` occupied and the rest `n_vir` virtual. A site with a
/// factor or a floor of its own (GDM's `1 / 4(ε_a − ε_i)`, 0 at the
/// floor) keeps it.
///
/// ```
/// let epsilon = [-1.0, -0.5, 0.25, 0.25];
/// let (mut gaps, mut inverse) = ([0.0; 4], [0.0; 4]);
/// fb_scf::gaps(&epsilon, 2, (&mut gaps, &mut inverse));
/// // a + n_vir i: (0, 0), (1, 0), (0, 1), (1, 1).
/// assert_eq!(gaps, [1.25, 1.25, 0.75, 0.75]);
/// assert_eq!(inverse, [0.8, 0.8, 0.75_f64.recip(), 0.75_f64.recip()]);
///
/// // A degenerate pair, at the floor, is left unscaled.
/// let (mut gaps, mut inverse) = ([0.0; 1], [0.0; 1]);
/// fb_scf::gaps(&[0.5, 0.5], 1, (&mut gaps, &mut inverse));
/// assert_eq!((gaps, inverse), ([0.0], [1.0]));
/// ```
#[debug_requires(
    le!(o + 1, epsilon.len())
        && le!((epsilon.len() - o) * o, gaps.len())
        && le!((epsilon.len() - o) * o, inverse.len()),
    "a virtual energy, and gaps and inverse hold every pair"
)]
pub fn gaps(epsilon: &[f64], o: usize, (gaps, inverse): (&mut [f64], &mut [f64])) {
    let v = epsilon.len() - o;
    for i in 0..o {
        for a in 0..v {
            let d = epsilon[o + a] - epsilon[i];
            gaps[a + v * i] = d;
            inverse[a + v * i] = if d > DENOMINATOR_FLOOR { 1.0 / d } else { 1.0 };
        }
    }
}
