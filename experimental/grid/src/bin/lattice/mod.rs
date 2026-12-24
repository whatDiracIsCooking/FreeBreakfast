//! What the timing binaries share: the generated molecules, their basis,
//! and the clock. The random stream is written out here: `rand` is a
//! dev-dependency, which a binary does not get.

// Each binary that takes this module uses the part it needs.
#![allow(dead_code)]

use std::time::Instant;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::error_handling::Result;
use fb_core::types::Double3;

const SPACING: f64 = 2.8;

/// SplitMix64: uniform draws in `[lo, hi)`.
pub struct Stream(pub u64);

impl Stream {
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        lo + (hi - lo) * (x >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A unit `n`-vector.
    pub fn direction(&mut self, n: usize) -> Vec<f64> {
        let v: Vec<f64> = (0..n).map(|_| self.uniform(-1.0, 1.0)).collect();
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.into_iter().map(|x| x / norm).collect()
    }
}

/// The charges and positions (bohr) of `nx × ny × nz` atoms on a simple
/// cubic lattice of spacing 2.8, each displaced by up to 0.3 per Cartesian
/// component, its element H, C or O with weights 2 : 1 : 1, from `rng`.
pub fn lattice([nx, ny, nz]: [usize; 3], rng: &mut Stream) -> (Vec<u32>, Vec<[f64; 3]>) {
    let (mut z, mut nuclei) = (Vec::new(), Vec::new());
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let site = [i, j, k].map(|n| n as f64 * SPACING);
                nuclei.push(site.map(|x| x + rng.uniform(-0.3, 0.3)));
                z.push([1, 1, 6, 8][(rng.uniform(0.0, 4.0) as usize).min(3)]);
            }
        }
    }
    (z, nuclei)
}

/// The closed-shell molecule of the nuclei `z` at `nuclei`, of `charge`.
pub fn molecule(z: &[u32], nuclei: &[[f64; 3]], charge: i32) -> Molecule {
    let atoms = z
        .iter()
        .zip(nuclei)
        .map(|(&z, &[x, y, w])| Atom {
            position: Double3 { x, y, z: w },
            element: Element::from_z(z as u8).expect("H, C or O"),
        })
        .collect();
    Molecule::new(atoms, charge, 1)
}

/// The tree's cc-pVDZ placed on `nuclei`, primitive-normalised as the
/// tree places it.
pub fn cc_pvdz(z: &[u32], nuclei: &[[f64; 3]]) -> Result<BasisSet> {
    fb_io::basis::resolve_basis("cc-pVDZ")?
        .primitive_normalized()
        .place(&molecule(z, nuclei, 0))
}

/// `f`'s wall time in seconds, and its value.
pub fn timed<T>(f: impl FnOnce() -> T) -> (f64, T) {
    let start = Instant::now();
    let value = f();
    (start.elapsed().as_secs_f64(), value)
}

/// `f` on a rayon pool of `threads`.
pub fn on<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("a rayon pool")
        .install(f)
}
