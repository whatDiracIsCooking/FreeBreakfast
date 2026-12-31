//! `fb_basis::rotate_aos` against the overlap of a turned molecule: with
//! every centre turned by w, S is `D(w) S D(w)ᵀ`, whose shells keep the
//! laboratory's axes. It holds the sense of the rotation and the order and
//! signs of every shell's harmonics at once.

use fb_basis::{BasisSet, Shell, rotate_aos};
use fb_core::testing::max_abs_diff;
use fb_core::types::Double3;
use fb_integrals_host::s_overlap::overlap_mixed;

/// A shell of every l through 8 on each of three centres with no symmetry,
/// each centre turned by `w`.
fn turned(w: [f64; 3]) -> BasisSet {
    let centres = [[0.2, -0.4, 0.1], [1.1, 0.3, -0.9], [-0.7, 1.2, 0.8]];
    let p = BasisSet::new(vec![Shell::zipped(1, &[1.0], &[1.0], Double3::default())]);
    let shells = centres.iter().zip([0.9, 1.3, 0.7]).flat_map(|(centre, a)| {
        // x, y and z turn as a p shell's functions do.
        let mut at = [0.0; 3];
        rotate_aos(&p, w, centre, &mut at);
        let [x, y, z] = at;
        (0..=8).map(move |l| Shell::zipped(l, &[a], &[1.0], Double3 { x, y, z }))
    });
    BasisSet::new(shells.collect())
}

/// S over `basis`, both triangles.
fn overlap(basis: &BasisSet) -> Vec<f64> {
    overlap_mixed(basis, basis)
}

/// `D(w) S D(w)ᵀ` at the first geometry is S at the turned one, within
/// 1e-12 of S's largest element: two evaluations of one set of sums, over D's
/// own 1e-14 at l = 8 through its six squarings.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted: S at l = 8 on three centres"
)]
fn a_turned_molecules_overlap_is_the_rotated_one() {
    let still = turned([0.0; 3]);
    let (s, n) = (overlap(&still), still.nao_sphe() as usize);
    let largest = s.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    for w in [[0.4, -0.2, 0.7], [-1.9, 1.3, 1.6]] {
        let (mut half, mut both) = (vec![0.0; n * n], vec![0.0; n * n]);
        rotate_aos(&still, w, &s, &mut half);
        let transposed: Vec<f64> = (0..n * n).map(|at| half[at / n + n * (at % n)]).collect();
        rotate_aos(&still, w, &transposed, &mut both);
        let off = max_abs_diff(&both, &overlap(&turned(w))) / largest;
        println!("{w:?}: D S Dᵀ off the turned S by {off:.1e}");
        assert!(off <= 1e-12, "{w:?}: {off:e}");
        // The control: the axes left behind.
        assert!(max_abs_diff(&s, &overlap(&turned(w))) > 1e-2 * largest);
    }
}
