//! What the Hessians' tests share: the central difference of a gradient
//! over every coordinate, each displaced point its own SCF.

use fb_host_scf::molecules::TestMolecule;
use rayon::prelude::*;

use crate::common::{STEP, displaced};

/// The five-point central difference of `gradient` at [`STEP`] over every
/// coordinate, `3N × 3N`, the displaced coordinate the row.
pub fn difference(
    test: &TestMolecule,
    gradient: impl Fn(&TestMolecule) -> Vec<f64> + Sync,
) -> Vec<f64> {
    (0..3 * test.molecule.atoms().len())
        .into_par_iter()
        .flat_map_iter(|x| {
            let at = |steps: f64| gradient(&displaced(test, x, steps * STEP));
            let (a, b, c, d) = (at(-2.0), at(-1.0), at(1.0), at(2.0));
            (0..a.len())
                .map(|i| (a[i] - d[i] + 8.0 * (c[i] - b[i])) / (12.0 * STEP))
                .collect::<Vec<_>>()
        })
        .collect()
}
