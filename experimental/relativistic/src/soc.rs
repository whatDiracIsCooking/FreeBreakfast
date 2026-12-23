//! The one-electron spin-orbit coupling between CAS states (#5457): the
//! `[soc]` step's algebra, on the host.
//!
//! **The operator** is the generator's (`notes/spin_states.md`, "H^SO"):
//!
//! ```text
//! H^SO = i Σ_k Σ_pq h^k_pq T^k_pq,   T^k_pq = Σ_στ (s_k)_στ a†_pσ a_qτ,   s = σ/2,
//! ```
//!
//! with three **real antisymmetric** matrices `h^x, h^y, h^z` over the
//! active orbitals, so `i h^k` is Hermitian. Closed-shell core orbitals
//! contribute nothing to a rank-1 spin operator, so only the active block
//! enters: [`active`] transforms an AO triple, `Cᵀ h^k C`. Whatever makes
//! the AO triple (the bare one-electron Breit–Pauli operator of
//! [`breit_pauli`], an atomic mean field, an X2C picture change) is the
//! caller's; nothing here scales it.
//!
//! **The states** are given at high spin only, `|I, S, S⟩`, and enter
//! through the two transition densities of [`crate::spin_rdm`] between
//! them: the spin difference `⟨I,S,S| E^α_pq − E^β_pq |J,S,S⟩` for two
//! states of one S, and the spin flip `⟨I,S,S| a†_pα a_qβ |J,S−1,S−1⟩` for S
//! and S − 1. Each `T_pq` is a rank-1 spin tensor, `T_{+1} = −T^+/√2`,
//! `T_0 = T^z`, `T_{−1} = T^-/√2` (`T^± = T^x ± i T^y`, `T^+_pq = a†_pα
//! a_qβ`), and Wigner–Eckart,
//!
//! ```text
//! ⟨I,S,M| T_m,pq |J,S',M'⟩ = ⟨S' M'; 1 m | S M⟩ R_pq(IS; JS'),
//! ```
//!
//! takes every sublevel's element from one reduced density per pair, read
//! off the high-spin element: `R = ½ difference / ⟨S S; 1 0 | S S⟩` for
//! S' = S, and `R = −flip / (√2 ⟨S−1 S−1; 1 1 | S S⟩)` for S' = S − 1. With
//! `Σ_k h^k T^k = h^z T_0 − (h^x − i h^y) T_{+1}/√2 + (h^x + i h^y) T_{−1}/√2`,
//!
//! ```text
//! ⟨I,S,M| H^SO |J,S',M'⟩ = ⟨S' M'; 1 m | S M⟩ a_m,   m = M − M',
//! a_0  = i Σ h^z_pq R_pq,
//! a_+1 = −(i/√2) Σ (h^x − i h^y)_pq R_pq,
//! a_−1 =  (i/√2) Σ (h^x + i h^y)_pq R_pq.
//! ```
//!
//! An S' = S + 1 block is the Hermitian conjugate of its transpose pair's.
//! The sublevels below `M = S` are the generator's, `S₋|S,M⟩` normalized
//! (Condon–Shortley), the phase the Clebsch–Gordan coefficients assume.
//! Any S is taken, half-integer included (an odd electron count's
//! doublets: `bra = ket = 2`, M = ½, −½, need nothing of their own), the
//! coefficients by Racah's formula on doubled arguments; the tests hold
//! S ∈ {0, 1} against the brute force (`tests/soc.rs`) and S = ½, with
//! singlets and triplets again, in `tests/state_interaction.rs`.
//!
//! **The layout.** A state's sublevels run `M = S, S−1, …, −S`; [`block`]
//! is `(2S+1) × (2S'+1)` and [`matrix`] is over every state's sublevels in
//! state order, both column-major complex; [`norms`] is
//! `SOC_IJ = √(Σ_{M,M'} |⟨I,M| H^SO |J,M'⟩|²)`, column-major over the
//! states. Every active matrix is column-major `n × n`, `[p + n q]`.

use std::f64::consts::FRAC_1_SQRT_2;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::eq;
use fb_integrals_host::v_potential_en::{PointCharge, point_charges};

pub use faer::c64;

use crate::pvp;

/// The reduced quantity of a state pair `(I, J)` at high spin: which of
/// [`crate::spin_rdm`]'s densities couples them, column-major `n × n`.
#[derive(Clone, Copy, Debug)]
pub enum Density<'a> {
    /// `S_I = S_J`: `⟨I,S,S| E^α_pq − E^β_pq |J,S,S⟩`
    /// ([`crate::spin_rdm::SpinDensities::difference`]).
    Difference(&'a [f64]),
    /// `S_I = S_J + 1`: `⟨I,S,S| a†_pα a_qβ |J,S−1,S−1⟩`
    /// ([`crate::spin_rdm::spin_flip_density`]).
    Flip(&'a [f64]),
}

/// `Cᵀ h^k C` for each of the three AO matrices `h_ao` (`nao × nao`),
/// `c` the `nao × n` active orbitals, all column-major.
#[must_use]
#[debug_requires(h_ao.iter().all(|h| h.len() == nao * nao), "each h^k is nao × nao")]
#[debug_requires(eq!(c.len() % nao, 0), "c is nao × n")]
pub fn active(h_ao: &[Vec<f64>; 3], c: &[f64], nao: usize) -> [Vec<f64>; 3] {
    let n = c.len() / nao;
    h_ao.each_ref().map(|h| {
        // hc = h C, then Cᵀ (h C).
        let mut hc = vec![0.0; nao * n];
        for q in 0..n {
            for nu in 0..nao {
                let cq = c[nu + nao * q];
                for mu in 0..nao {
                    hc[mu + nao * q] += h[mu + nao * nu] * cq;
                }
            }
        }
        let mut out = vec![0.0; n * n];
        for q in 0..n {
            for p in 0..n {
                out[p + n * q] = (0..nao).map(|mu| c[mu + nao * p] * hc[mu + nao * q]).sum();
            }
        }
        out
    })
}

/// The `(2S+1) × (2S'+1)` block `⟨I,S,M| H^SO |J,S',M'⟩`, column-major,
/// `M` and `M'` from `S` down, of the active operator `h` (`n × n` each)
/// between states of multiplicities `bra` = 2S + 1 and `ket` = 2S' + 1,
/// from their high-spin `density`: a [`Density::Difference`] for S' = S, a
/// [`Density::Flip`] for S' = S − 1 (the module's doc). Two singlets give
/// the zero block.
#[must_use]
#[debug_requires(bra >= 1 && ket >= 1, "a multiplicity is at least one")]
#[debug_requires(
    match density {
        Density::Difference(_) => bra == ket,
        Density::Flip(_) => bra == ket + 2,
    },
    "the density's kind fits the pair's spins"
)]
#[debug_requires(
    h.iter().all(|hk| hk.len() == density_len(density)),
    "h and the density are both n × n"
)]
pub fn block(h: &[Vec<f64>; 3], bra: usize, ket: usize, density: Density<'_>) -> Vec<c64> {
    let (two_s, two_t) = (bra - 1, ket - 1);
    let mut out = vec![c64::new(0.0, 0.0); bra * ket];
    let (d, scale) = match density {
        Density::Difference(d) => {
            if two_s == 0 {
                return out;
            }
            (d, 0.5 / clebsch_gordan(two_s, two_s, 2, 0, two_s, two_s))
        }
        Density::Flip(d) => (
            d,
            -FRAC_1_SQRT_2 / clebsch_gordan(two_t, two_t, 2, 2, two_s, two_s),
        ),
    };
    // Σ h^k_pq R_pq for k = x, y, z.
    let [x, y, z] = h
        .each_ref()
        .map(|hk| scale * hk.iter().zip(d).map(|(a, b)| a * b).sum::<f64>());
    let i = c64::new(0.0, 1.0);
    let reduced = |m: i64| match m {
        0 => i * z,
        1 => -i * FRAC_1_SQRT_2 * c64::new(x, -y),
        _ => i * FRAC_1_SQRT_2 * c64::new(x, y),
    };
    for (col, two_mp) in (0..ket).map(|k| (k, two_t as i64 - 2 * k as i64)) {
        for (row, two_m) in (0..bra).map(|k| (k, two_s as i64 - 2 * k as i64)) {
            let two_q = two_m - two_mp;
            if two_q.abs() > 2 {
                continue;
            }
            let cg = clebsch_gordan_signed(two_t, two_mp, 2, two_q, two_s, two_m);
            out[row + bra * col] = cg * reduced(two_q / 2);
        }
    }
    out
}

/// The Hermitian `H^SO` over every sublevel of the states, column-major
/// (state order, each state's `M` from `S` down), of the active operator
/// `h`, the states' multiplicities `multiplicity` (2S + 1 each) and
/// `density(i, j)`, which returns the high-spin density of state pair
/// `(i, j)`: the spin difference when `S_i = S_j > 0`, the spin flip when
/// `S_i = S_j + 1`, and is called for no other pair. A pair with
/// `S_i + 1 = S_j` is its transpose pair's block conjugated; a pair whose
/// spins differ by more than one, and two singlets, are zero.
#[must_use]
pub fn matrix(
    h: &[Vec<f64>; 3],
    multiplicity: &[usize],
    mut density: impl FnMut(usize, usize) -> Vec<f64>,
) -> Vec<c64> {
    let offsets: Vec<usize> = multiplicity
        .iter()
        .scan(0, |at, &m| {
            let o = *at;
            *at += m;
            Some(o)
        })
        .collect();
    let dim: usize = multiplicity.iter().sum();
    let mut out = vec![c64::new(0.0, 0.0); dim * dim];
    let mut place = |i: usize, j: usize, b: &[c64], adjoint: bool| {
        let (mi, mj) = (multiplicity[i], multiplicity[j]);
        for col in 0..mj {
            for row in 0..mi {
                let value = if adjoint {
                    b[col + mj * row].conj()
                } else {
                    b[row + mi * col]
                };
                out[offsets[i] + row + dim * (offsets[j] + col)] = value;
            }
        }
    };
    for (i, &mi) in multiplicity.iter().enumerate() {
        for (j, &mj) in multiplicity.iter().enumerate() {
            if mi == mj && mi > 1 {
                let d = density(i, j);
                place(i, j, &block(h, mi, mj, Density::Difference(&d)), false);
            } else if mi == mj + 2 {
                let d = density(i, j);
                let b = block(h, mi, mj, Density::Flip(&d));
                place(i, j, &b, false);
                place(j, i, &b, true);
            }
        }
    }
    out
}

/// `SOC_IJ = √(Σ_{M,M'} |⟨I,M| H^SO |J,M'⟩|²)` of a [`matrix`] over the
/// states of `multiplicity`, column-major `states × states`.
#[must_use]
#[debug_requires(
    eq!(hso.len(), multiplicity.iter().sum::<usize>().pow(2)),
    "hso is over the states' sublevels"
)]
pub fn norms(hso: &[c64], multiplicity: &[usize]) -> Vec<f64> {
    let dim: usize = multiplicity.iter().sum();
    let owner: Vec<usize> = multiplicity
        .iter()
        .enumerate()
        .flat_map(|(i, &m)| std::iter::repeat_n(i, m))
        .collect();
    let states = multiplicity.len();
    let mut out = vec![0.0; states * states];
    for (col, &j) in owner.iter().enumerate() {
        for (row, &i) in owner.iter().enumerate() {
            out[i + states * j] += hso[row + dim * col].norm_sqr();
        }
    }
    out.iter_mut().for_each(|x| *x = x.sqrt());
    out
}

/// The nuclei of `molecule` as point charges, each element's charge taken
/// from `effective` (`(Z, Z_eff)` pairs) where it is listed and the bare Z
/// otherwise. An empty table gives the bare charges. No table is shipped.
#[must_use]
pub fn nuclear_charges(molecule: &Molecule, effective: &[(u8, f64)]) -> Vec<PointCharge> {
    point_charges(molecule)
        .into_iter()
        .zip(molecule.atoms())
        .map(|(mut charge, atom)| {
            let z = atom.element.z();
            if let Some(&(_, z_eff)) = effective.iter().find(|(e, _)| *e == z) {
                charge.charge = z_eff;
            }
            charge
        })
        .collect()
}

/// The one-electron Breit–Pauli spin-orbit operator over `basis`'s AOs,
/// `h^k = (α²/2) (pV×p)_k`, α = 1 / `light_speed`, in the field of
/// `charges` ([`nuclear_charges`]): real antisymmetric, column-major
/// `nao × nao`, the operator's `H^SO = i Σ_k h^k T^k` in hartree. From
/// `H_SO = (α²/2) Σ_A Z_A (r_A × p)/r_A³ · s = (α²/2) ((∇V) × p) · s` and
/// `(∇V) × p = i pV×p` (`notes/pvp.md`, "PySCF's convention").
#[must_use]
pub fn breit_pauli(basis: &BasisSet, charges: &[PointCharge], light_speed: f64) -> [Vec<f64>; 3] {
    let scale = 0.5 / (light_speed * light_speed);
    pvp::pvxp(&pvp::components(basis, charges)).map(|h| h.into_iter().map(|x| scale * x).collect())
}

/// The length of the density, for the contracts.
fn density_len(density: Density<'_>) -> usize {
    match density {
        Density::Difference(d) | Density::Flip(d) => d.len(),
    }
}

/// `⟨j1 m1; j2 m2 | j m⟩` with every argument doubled and every `m` at its
/// top, non-negative: the high-spin coefficients.
fn clebsch_gordan(
    two_j1: usize,
    two_m1: usize,
    two_j2: usize,
    two_m2: usize,
    two_j: usize,
    two_m: usize,
) -> f64 {
    let signed = |x: usize| i64::try_from(x).unwrap_or(i64::MAX);
    clebsch_gordan_signed(
        two_j1,
        signed(two_m1),
        two_j2,
        signed(two_m2),
        two_j,
        signed(two_m),
    )
}

/// `⟨j1 m1; j2 m2 | j m⟩` by Racah's formula, every argument doubled
/// (Condon–Shortley phase); zero where it is not defined.
fn clebsch_gordan_signed(
    two_j1: usize,
    two_m1: i64,
    two_j2: usize,
    two_m2: i64,
    two_j: usize,
    two_m: i64,
) -> f64 {
    let [j1, j2, j] = [two_j1, two_j2, two_j].map(|x| i64::try_from(x).unwrap_or(i64::MAX));
    let parity_ok = (j1 + two_m1) % 2 == 0 && (j2 + two_m2) % 2 == 0 && (j + two_m) % 2 == 0;
    if two_m1 + two_m2 != two_m
        || !parity_ok
        || two_m1.abs() > j1
        || two_m2.abs() > j2
        || two_m.abs() > j
        || j > j1 + j2
        || j < (j1 - j2).abs()
        || (j1 + j2 + j) % 2 != 0
    {
        return 0.0;
    }
    // Every half-sum below is an integer once the triangle and parities hold.
    let h = |x: i64| x / 2;
    let f = |x: i64| factorial(h(x));
    let pre = ((j + 1) as f64 * f(j + j1 - j2) * f(j - j1 + j2) * f(j1 + j2 - j)
        / f(j1 + j2 + j + 2))
    .sqrt()
        * (f(j + two_m)
            * f(j - two_m)
            * f(j1 - two_m1)
            * f(j1 + two_m1)
            * f(j2 - two_m2)
            * f(j2 + two_m2))
        .sqrt();
    let bounds = [
        h(j1 + j2 - j),
        h(j1 - two_m1),
        h(j2 + two_m2),
        h(j - j2 + two_m1),
        h(j - j1 - two_m2),
    ];
    let low = 0.max(-bounds[3]).max(-bounds[4]);
    let high = bounds[0].min(bounds[1]).min(bounds[2]);
    let sum: f64 = (low..=high)
        .map(|k| {
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            sign / (factorial(k)
                * factorial(bounds[0] - k)
                * factorial(bounds[1] - k)
                * factorial(bounds[2] - k)
                * factorial(bounds[3] + k)
                * factorial(bounds[4] + k))
        })
        .sum();
    pre * sum
}

/// `k!` as a float, `k >= 0`.
fn factorial(k: i64) -> f64 {
    (2..=k).fold(1.0, |f, i| f * i as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOL: f64 = 1e-14;

    #[test]
    fn clebsch_gordan_known_values() {
        // ⟨1 0; 1 0 | 0 0⟩ = −1/√3, ⟨1 1; 1 −1 | 0 0⟩ = 1/√3,
        // ⟨0 0; 1 1 | 1 1⟩ = 1, ⟨1 1; 1 0 | 1 1⟩ = 1/√2, ⟨1 0; 1 1 | 1 1⟩ = −1/√2,
        // ⟨½ ½; 1 0 | ½ ½⟩ = 1/√3 (the 1 ⊗ ½ table's −1/√3, swapped:
        // (−1)^(j1 + j2 − j)), ⟨1 1; 1 −1 | 1 0⟩ = 1/√2.
        let third = 1.0 / 3.0_f64.sqrt();
        for (args, want) in [
            ((2, 0, 2, 0, 0, 0), -third),
            ((2, 2, 2, -2, 0, 0), third),
            ((0, 0, 2, 2, 2, 2), 1.0),
            ((2, 2, 2, 0, 2, 2), FRAC_1_SQRT_2),
            ((2, 0, 2, 2, 2, 2), -FRAC_1_SQRT_2),
            ((1, 1, 2, 0, 1, 1), third),
            ((2, 2, 2, -2, 2, 0), FRAC_1_SQRT_2),
        ] {
            let (a, b, c, d, e, f) = args;
            let got = clebsch_gordan_signed(a, b, c, d, e, f);
            assert!((got - want).abs() < TOL, "{args:?}: {got} vs {want}");
        }
    }

    #[test]
    fn clebsch_gordan_columns_are_orthonormal() {
        // Σ_{m1, m2} ⟨j1 m1; 1 m2 | j m⟩ ⟨j1 m1; 1 m2 | j' m⟩ = δ_jj', up to j1 = 3.
        for two_j1 in 0..=6_usize {
            let j1 = two_j1 as i64;
            let js: Vec<usize> = [j1 - 2, j1, j1 + 2]
                .into_iter()
                .filter(|&j| j >= (j1 - 2).abs())
                .map(|j| j as usize)
                .collect();
            for &a in &js {
                for &b in &js {
                    for two_m in (-(a.min(b) as i64)..=a.min(b) as i64).step_by(2) {
                        let mut sum = 0.0;
                        for two_m1 in (-j1..=j1).step_by(2) {
                            let two_m2 = two_m - two_m1;
                            sum += clebsch_gordan_signed(two_j1, two_m1, 2, two_m2, a, two_m)
                                * clebsch_gordan_signed(two_j1, two_m1, 2, two_m2, b, two_m);
                        }
                        let want = if a == b { 1.0 } else { 0.0 };
                        assert!((sum - want).abs() < TOL, "{two_j1} {a} {b} {two_m}: {sum}");
                    }
                }
            }
        }
    }
}
