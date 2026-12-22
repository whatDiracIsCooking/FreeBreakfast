//! Eq. elim's sums over the six orderings (`docs/casscf_cubic.md`, "Root
//! rotations"): root I's eigenvalue of the equal-weight block's matrix ℍ
//! to third order, from the first-order eigenvectors φ^x_Is,
//!
//! ```text
//! block:      Σ_perm Σ_{s,s′≠I} φ^x_Is ℍ^y_ss′ φ^z_Is′
//! diagonal:  −Σ_perm ℍ^x_II Σ_{s≠I} φ^y_Is φ^z_Is
//! ```
//!
//! s and s′ over the roots whose pair with I is eliminated, ℍ^x and φ^x
//! [`Block`](crate::root_rotation::Block)'s. Each is `(3 n_atom)³` at
//! `(x 3 n_atom + y) 3 n_atom + z`, symmetric in (x, y, z) by its sum.
//! Only their total is invariant to a shift of ℍ^x's diagonal: the block's
//! leaves out V_nn^x, so each apart is the harness's less that shift's
//! share, and the total is the harness's.

use contracts::debug_requires;
use fb_core::{eq, lt};

use crate::zvector::rotating_pairs;

/// The two sums (the module's equations) added into `(block, diagonal)`
/// for root I `root` of `weights`, from ℍ^x (`coupling`) and φ^x (`phi`)
/// in [`Block`](crate::root_rotation::Block)'s layouts. With no eliminated pair holding
/// I both are left as they are.
///
/// ```
/// use fb_mcscf::cubic::rotation::sums;
///
/// // Two equal roots, I = 0, one coordinate: ℍ^x_00 = 2, ℍ^x_11 = 3,
/// // φ^x_01 = ½, so block = 6 · ¼ · 3 and diagonal = −6 · 2 · ¼.
/// let coupling = [2.0, 0.0, 0.0, 3.0];
/// let phi = [0.0, 0.5, 0.0, 0.0];
/// let (mut block, mut diagonal) = ([0.0], [0.0]);
/// sums(&[0.5, 0.5], 0, (&coupling, &phi), (&mut block, &mut diagonal));
/// assert_eq!((block[0], diagonal[0]), (4.5, -3.0));
/// ```
#[debug_requires(lt!(root, weights.len()), "root I is one of the roots")]
#[debug_requires(
    eq!(coupling.len() % weights.len().pow(2), 0) && eq!(phi.len(), coupling.len()),
    "ℍ^x and φ^x are R² a coordinate"
)]
#[debug_requires(
    eq!(block.len(), (coupling.len() / weights.len().pow(2)).pow(3))
        && eq!(diagonal.len(), block.len()),
    "each sum is n³ over ℍ's n coordinates"
)]
pub fn sums(
    weights: &[f64],
    root: usize,
    (coupling, phi): (&[f64], &[f64]),
    (block, diagonal): (&mut [f64], &mut [f64]),
) {
    let r = weights.len();
    let n = coupling.len() / (r * r);
    let pairs = (0..r).flat_map(|low| (low + 1..r).map(move |high| (low, high)));
    let others: Vec<usize> = (pairs.zip(rotating_pairs(weights)))
        .filter_map(
            |((low, high), rotates)| match (rotates, low == root, high == root) {
                (false, true, _) => Some(high),
                (false, _, true) => Some(low),
                _ => None,
            },
        )
        .collect();
    if others.is_empty() {
        return;
    }
    let h = |s: usize, t: usize, x: usize| coupling[s + r * (t + r * x)];
    // φ^x_Is, root I's change along c_s.
    let angle = |s: usize, x: usize| phi[s + r * (root + r * x)];
    // One ordering of each sum, then the six.
    let one = |x: usize, y: usize, z: usize| {
        let (mut b, mut d) = (0.0, 0.0);
        for &s in &others {
            for &t in &others {
                b += angle(s, x) * h(s, t, y) * angle(t, z);
            }
            d -= h(root, root, x) * angle(s, y) * angle(s, z);
        }
        (b, d)
    };
    for x in 0..n {
        for y in 0..n {
            for z in 0..n {
                let orderings = [
                    (x, y, z),
                    (x, z, y),
                    (y, x, z),
                    (y, z, x),
                    (z, x, y),
                    (z, y, x),
                ];
                let (b, d) = (orderings.iter()).fold((0.0, 0.0), |(b, d), &(u, v, w)| {
                    let (bu, du) = one(u, v, w);
                    (b + bu, d + du)
                });
                block[(x * n + y) * n + z] += b;
                diagonal[(x * n + y) * n + z] += d;
            }
        }
    }
}
