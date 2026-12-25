//! Grimme's D3 dispersion with Becke-Johnson damping, two-body only: a
//! correction to a functional's energy that depends on the nuclei alone.
//!
//! **The energy** (S. Grimme, S. Ehrlich and L. Goerigk, J. Comput. Chem. 32,
//! 1456 (2011)), over the pairs of atoms at distance `R`:
//!
//! ```text
//! E = −Σ_{A<B} C6 [ s6 / (R⁶ + f⁶) + s8 · 3 q_A q_B / (R⁸ + f⁸) ],
//! f = a1 √(3 q_A q_B) + a2,
//! ```
//!
//! `C8 = 3 C6 q_A q_B` and `q = √(√Z ⟨r⁴⟩/⟨r²⟩ / 2)` a number per element.
//! `s6`, `s8`, `a1` and `a2` are the functional's ([`Parameters`](crate::dispersion::Parameters)). The
//! three-body term is not here, nor any cutoff: every pair is summed.
//!
//! **The C6** (S. Grimme, J. Antony, S. Ehrlich and H. Krieg, J. Chem. Phys.
//! 132, 154104 (2010)) of a pair follows its atoms' surroundings through
//! their coordination numbers, each a count of the neighbours within reach of
//! a bond, `r` the covalent radii:
//!
//! ```text
//! CN_A = Σ_{B≠A} 1 / (1 + exp(−16 ((r_A + r_B) / R − 1))),
//! C6_AB = Σ_ij w_i^A w_j^B C6ref_ij,
//! w_i^A = exp(−4 (CN_A − CN_i)²) / Σ_k exp(−4 (CN_A − CN_k)²),
//! ```
//!
//! i over A's reference systems, at most five of them, each with its own
//! coordination number `CN_i`, and `C6ref_ij` from the paper's table. Far
//! from every reference all of an atom's exponentials underflow, so the
//! nearest one's exponent is taken out of numerator and denominator alike.
//!
//! **The gradient** ([`d3bj_gradient`](crate::dispersion::d3bj_gradient))
//! has two parts: each pair's own distance in `1 / (R⁶ + f⁶)` and
//! `1 / (R⁸ + f⁸)`, and every distance in the coordination numbers, through
//! which each pair's C6 follows all the other atoms. The second is
//! `Σ_A ∂E/∂CN_A ∇CN_A`, `∂E/∂CN_A` summed over A's pairs first, with
//! `∂w_i/∂CN = 8 w_i (CN_i − Σ_k w_k CN_k)`.
//!
//! **The numbers**, `dispersion/tables.rs`, are the `dftd3` package's
//! (simple-dftd3), copied by `tools/grid/d3_reference.py`, H to Kr, and stay under
//! its LGPL (`THIRD-PARTY-NOTICES.md`).

use crate::radial::MAX_Z;

mod tables;

use tables::{COVALENT_RADII, R4_OVER_R2, REFERENCE_C6, REFERENCE_CN};

/// The steepness of the coordination number's counting function, the papers'
/// k1.
const COUNTING: f64 = 16.0;
/// The exponent of the references' weights, the papers' k3.
const WEIGHTING: f64 = 4.0;

const _: () = {
    assert!(COVALENT_RADII.len() == MAX_Z as usize);
    // Each pair's block has a row a reference of Z, a column one of Y.
    let mut z = 0;
    while z < REFERENCE_CN.len() {
        let mut y = 0;
        while y <= z {
            let block = REFERENCE_C6[z * (z + 1) / 2 + y];
            assert!(block.len() == REFERENCE_CN[z].len() * REFERENCE_CN[y].len());
            y += 1;
        }
        z += 1;
    }
};

/// The damping's parameters, one functional's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Parameters {
    /// The fraction of the `C6 / R⁶` term.
    pub s6: f64,
    /// The fraction of the `C8 / R⁸` term.
    pub s8: f64,
    /// The damping radius over `√(C8 / C6)`.
    pub a1: f64,
    /// What is added to it, bohr.
    pub a2: f64,
}

impl Parameters {
    /// B3LYP's, of the 2011 paper.
    #[must_use]
    pub const fn b3lyp() -> Self {
        Self {
            s6: 1.0,
            s8: 1.9889,
            a1: 0.3981,
            a2: 4.4211,
        }
    }

    /// PBE's, of the 2011 paper.
    #[must_use]
    pub const fn pbe() -> Self {
        Self {
            s6: 1.0,
            s8: 0.7875,
            a1: 0.4289,
            a2: 4.4407,
        }
    }
}

/// The D3(BJ) energy of the nuclei `charges` at `nuclei` (bohr), hartree
/// (module doc).
///
/// # Panics
///
/// [`coordination_numbers`]'.
#[must_use]
pub fn d3bj(charges: &[u32], nuclei: &[[f64; 3]], parameters: &Parameters) -> f64 {
    let c6 = pair_c6(charges, &coordination_numbers(charges, nuclei));
    let n = charges.len();
    let mut energy = 0.0;
    for a in 0..n {
        for b in 0..a {
            let r = distance(nuclei[a], nuclei[b]);
            energy -=
                c6[a * n + b] * damped(element(charges[a]), element(charges[b]), r, parameters).0;
        }
    }
    energy
}

/// The derivative of [`d3bj`] by the nuclei, `3 A + k`, hartree/bohr, the
/// coordination numbers' in it (module doc).
///
/// # Panics
///
/// [`coordination_numbers`]'.
#[must_use]
pub fn d3bj_gradient(charges: &[u32], nuclei: &[[f64; 3]], parameters: &Parameters) -> Vec<f64> {
    let cn = coordination_numbers(charges, nuclei);
    let n = charges.len();
    let element: Vec<usize> = charges.iter().map(|&z| element(z)).collect();
    let weights: Vec<_> = (0..n).map(|a| weights(element[a], cn[a])).collect();
    let slopes: Vec<_> = (0..n).map(|a| slopes(element[a], &weights[a])).collect();
    // dE/dR of each pair at fixed C6, and dE/dCN of each atom.
    let mut along = vec![0.0; n * n];
    let mut by_cn = vec![0.0; n];
    for a in 0..n {
        for b in 0..a {
            let r = distance(nuclei[a], nuclei[b]);
            let c6 = |u, v| contract((element[a], u), (element[b], v));
            let (value, slope) = damped(element[a], element[b], r, parameters);
            along[a * n + b] = -c6(&weights[a], &weights[b]) * slope;
            by_cn[a] -= c6(&slopes[a], &weights[b]) * value;
            by_cn[b] -= c6(&weights[a], &slopes[b]) * value;
        }
    }
    let mut gradient = vec![0.0; 3 * n];
    for a in 0..n {
        for b in 0..a {
            let r = distance(nuclei[a], nuclei[b]);
            let (_, slope) = bonded(element[a], element[b], r);
            let along = along[a * n + b] + (by_cn[a] + by_cn[b]) * slope;
            for k in 0..3 {
                let force = along * (nuclei[a][k] - nuclei[b][k]) / r;
                gradient[3 * a + k] += force;
                gradient[3 * b + k] -= force;
            }
        }
    }
    gradient
}

/// Each atom's coordination number `CN_A` (module doc).
///
/// # Panics
///
/// If there is not one nucleus a charge, or a charge is not 1 to
/// [`MAX_Z`].
#[must_use]
pub fn coordination_numbers(charges: &[u32], nuclei: &[[f64; 3]]) -> Vec<f64> {
    assert_eq!(charges.len(), nuclei.len(), "one charge per nucleus");
    let mut cn = vec![0.0; charges.len()];
    for a in 0..charges.len() {
        for b in 0..a {
            let r = distance(nuclei[a], nuclei[b]);
            let (count, _) = bonded(element(charges[a]), element(charges[b]), r);
            cn[a] += count;
            cn[b] += count;
        }
    }
    cn
}

/// Every pair's C6 at the coordination numbers `cn`, a.u., `natm × natm`,
/// symmetric. An atom's with itself, which the energy never reads, is on the
/// diagonal.
///
/// # Panics
///
/// If there is not one coordination number a charge, or a charge is not 1 to
/// [`MAX_Z`].
#[must_use]
pub fn pair_c6(charges: &[u32], cn: &[f64]) -> Vec<f64> {
    assert_eq!(
        charges.len(),
        cn.len(),
        "one charge per coordination number"
    );
    let n = charges.len();
    let weights: Vec<Vec<f64>> = (charges.iter().zip(cn))
        .map(|(&z, &cn)| weights(element(z), cn))
        .collect();
    let mut c6 = vec![0.0; n * n];
    for a in 0..n {
        for b in 0..=a {
            let value = contract(
                (element(charges[a]), &weights[a]),
                (element(charges[b]), &weights[b]),
            );
            c6[a * n + b] = value;
            c6[b * n + a] = value;
        }
    }
    c6
}

/// The tables' index of the element of charge `z`.
fn element(z: u32) -> usize {
    assert!(
        (1..=MAX_Z).contains(&z),
        "D3 is carried for H to Kr: Z = {z}"
    );
    z as usize - 1
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// What elements a and b at distance `r` add to each other's coordination
/// number, and its derivative by `r`.
fn bonded(a: usize, b: usize, r: f64) -> (f64, f64) {
    let reach = COVALENT_RADII[a] + COVALENT_RADII[b];
    let count = 1.0 / (1.0 + (-COUNTING * (reach / r - 1.0)).exp());
    let slope = -count * (1.0 - count) * COUNTING * reach / (r * r);
    (count, slope)
}

/// The normalised weights of `element`'s references at `cn`.
fn weights(element: usize, cn: f64) -> Vec<f64> {
    let references = REFERENCE_CN[element];
    let exponent = |reference: &f64| WEIGHTING * (cn - reference).powi(2);
    let nearest = references
        .iter()
        .map(exponent)
        .fold(f64::INFINITY, f64::min);
    let mut weights: Vec<f64> = (references.iter())
        .map(|reference| (nearest - exponent(reference)).exp())
        .collect();
    let sum: f64 = weights.iter().sum();
    weights.iter_mut().for_each(|w| *w /= sum);
    weights
}

/// The derivatives of `element`'s weights `w` by its coordination number.
fn slopes(element: usize, w: &[f64]) -> Vec<f64> {
    let references = REFERENCE_CN[element];
    let mean: f64 = w.iter().zip(references).map(|(w, cn)| w * cn).sum();
    (w.iter().zip(references))
        .map(|(w, cn)| 2.0 * WEIGHTING * w * (cn - mean))
        .collect()
}

/// `Σ_ij u_i v_j C6ref_ij` of the references of elements a and b.
fn contract((a, u): (usize, &[f64]), (b, v): (usize, &[f64])) -> f64 {
    if a < b {
        return contract((b, v), (a, u));
    }
    let block = REFERENCE_C6[a * (a + 1) / 2 + b];
    (u.iter().zip(block.chunks_exact(v.len())))
        .map(|(u, row)| u * row.iter().zip(v).map(|(c, v)| c * v).sum::<f64>())
        .sum()
}

/// `−E / C6` of elements a and b at distance `r`, and its derivative by `r`.
fn damped(a: usize, b: usize, r: f64, p: &Parameters) -> (f64, f64) {
    let c8 = 3.0 * R4_OVER_R2[a] * R4_OVER_R2[b];
    let f = p.a1 * c8.sqrt() + p.a2;
    let (six, eight) = (r.powi(6) + f.powi(6), r.powi(8) + f.powi(8));
    let value = p.s6 / six + p.s8 * c8 / eight;
    let slope =
        -6.0 * p.s6 * r.powi(5) / (six * six) - 8.0 * p.s8 * c8 * r.powi(7) / (eight * eight);
    (value, slope)
}
