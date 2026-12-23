//! A spin-orbit coupling's partial derivatives (#5642;
//! `notes/soc_partials.md` is the account): of the gauge-invariant
//! coupling of two multiplets I, J,
//!
//! ```text
//! s_IJ(C, c_I, c_J; h^k) = Σ_{M,M'} |⟨I,M| H^SO |J,M'⟩|²   (crate::soc::norms, squared),
//! ```
//!
//! with respect to an orbital rotation `C → C exp(κ)`, to each high-spin
//! CI vector, and to the AO operator triple `h^k`. A phased matrix element
//! is never differentiated.
//!
//! **The closed form.** [`crate::soc::block`]'s every element is
//! `⟨S' M'; 1 m | S M⟩ a_m` with `|a_0|² = λ² v_z²` and
//! `|a_±1|² = λ² (v_x² + v_y²) / 2`, where
//! `v_k = Σ_pq h^k_pq D_pq` contracts the active operator
//! `h^k = C_aᵀ h^k_AO C_a` with the pair's high-spin density `D` and `λ` is
//! the block's scale. For fixed `m` the squared Clebsch–Gordan
//! coefficients sum over `M, M'` to `(2S + 1) / 3`, so
//!
//! ```text
//! s_IJ = w Σ_k v_k²,
//! w = (S + 1)(2S + 1) / (12 S)   S_I = S_J = S > 0  (λ = 1 / (2 ⟨S S; 1 0 | S S⟩)),
//! w = (2S + 1) / 6               S_I = S_J + 1 = S   (λ = −1 / √2),
//! ```
//!
//! and every partial is `2 w v_k` times the partial of `v_k`. [`Coupling::value`]
//! is the norm of [`crate::soc::block`] itself, not this form, so the
//! tests' differences of it check the form too.
//!
//! **A weight.** [`Coupling::weighted`] replaces each `2 w v_k` by a
//! caller's `β_k`, and the three partials become those of the linear
//! `Σ_k β_k v_k` (#5653): a level's `v† H^SO v` is such a sum over the
//! pairs, `β` from the level's vector ([`crate::soc_adjoint`]).
//!
//! **The orbitals** are all of them, `C` column-major `nao × nmo`, the
//! active ones the `ncas` columns after the first `ncore` (the CI vectors'
//! `norb`). With `H^k = Cᵀ h^k_AO C` and `D̃` the density in the active
//! block of an `nmo × nmo` zero, `C exp(tκ)` changes `v_k` by
//! `t Σ_pq (κᵀ H^k + H^k κ)_pq D̃_pq + O(t²)`.
//!
//! **The CI vectors** enter through [`sigma`] and [`sigma_transpose`], the
//! action of `Σ_pq w_pq O_pq` (`O_pq` the pair's one-electron spin
//! operator, [`SpinOperator`]) on a vector and of its transpose: `v_k` is
//! `⟨c_I| Ô[h^k] |c_J⟩`, so `∂v_k/∂c_I = Ô[h^k] c_J` and
//! `∂v_k/∂c_J = Ô[h^k]ᵀ c_I`.
//!
//! Every matrix is column-major, `[p + n q]`.

use contracts::debug_requires;
use fb_core::{eq, le};

use crate::soc::{self, Density};
use crate::spin_rdm::{CiVector, spin_densities, spin_flip_density, strings};

/// Which one-electron spin operator `O_pq` couples a pair at high spin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpinOperator {
    /// `E^α_pq − E^β_pq`, within one sector: `S_I = S_J`.
    Difference,
    /// `a†_pα a_qβ`, from a ket of sector `(n_α, n_β)` to a bra of
    /// `(n_α + 1, n_β − 1)`: `S_I = S_J + 1`.
    Flip,
}

impl SpinOperator {
    /// The operator taking a ket of `ket` to a bra of `bra`, `None` if
    /// neither does.
    fn between(bra: [usize; 2], ket: [usize; 2]) -> Option<Self> {
        if bra == ket {
            Some(Self::Difference)
        } else if bra[0] == ket[0] + 1 && bra[1] + 1 == ket[1] {
            Some(Self::Flip)
        } else {
            None
        }
    }

    /// The bra sector of a ket of sector `ket`.
    fn bra_sector(self, ket: [usize; 2]) -> [usize; 2] {
        match self {
            Self::Difference => ket,
            Self::Flip => [ket[0] + 1, ket[1] - 1],
        }
    }
}

/// `Ô[w] |ket⟩ = Σ_pq w_pq O_pq |ket⟩`, `w` column-major `norb × norb`: a
/// vector of the bra sector (`ket`'s for [`SpinOperator::Difference`], one
/// α more and one β fewer for [`SpinOperator::Flip`]).
#[must_use]
#[debug_requires(eq!(w.len(), ket.norb() * ket.norb()), "w is norb × norb")]
#[debug_requires(
    op == SpinOperator::Difference || (ket.nelec()[1] >= 1 && ket.nelec()[0] < ket.norb()),
    "a flip has a β electron to move and an α hole to put it in"
)]
pub fn sigma(op: SpinOperator, w: &[f64], ket: &CiVector) -> CiVector {
    let bra_sector = op.bra_sector(ket.nelec());
    let n = ket.norb();
    let mut out = vec![0.0; sector_len(n, bra_sector)];
    let k = ket.coefficients();
    for_each_term(op, n, ket.nelec(), |i, j, p, q, sign| {
        out[i] += sign * w[p + n * q] * k[j];
    });
    vector(n, bra_sector, out)
}

/// `Ô[w]ᵀ |bra⟩`, the transpose of [`sigma`]'s map: a vector of the ket
/// sector of a bra of `bra`'s (`bra`'s own for
/// [`SpinOperator::Difference`], one α fewer and one β more for
/// [`SpinOperator::Flip`]).
#[must_use]
#[debug_requires(eq!(w.len(), bra.norb() * bra.norb()), "w is norb × norb")]
#[debug_requires(
    op == SpinOperator::Difference || (bra.nelec()[0] >= 1 && bra.nelec()[1] < bra.norb()),
    "a flip's bra has an α electron and a β hole"
)]
pub fn sigma_transpose(op: SpinOperator, w: &[f64], bra: &CiVector) -> CiVector {
    let [na, nb] = bra.nelec();
    let ket_sector = match op {
        SpinOperator::Difference => [na, nb],
        SpinOperator::Flip => [na - 1, nb + 1],
    };
    let n = bra.norb();
    let mut out = vec![0.0; sector_len(n, ket_sector)];
    let b = bra.coefficients();
    for_each_term(op, n, ket_sector, |i, j, p, q, sign| {
        out[j] += sign * w[p + n * q] * b[i];
    });
    vector(n, ket_sector, out)
}

/// One pair's coupling `s_IJ` at its inputs, and its three partials.
///
/// The pair is `(bra, ket)` = `(I, J)` at high spin; each vector's spin is
/// `(n_α − n_β) / 2`. A pair of one sector couples through
/// [`SpinOperator::Difference`] (zero for two singlets), a pair whose
/// sectors differ by one α↔β flip through [`SpinOperator::Flip`] (either
/// order: `s_IJ = s_JI`), and any other pair is zero, its partials zero.
#[derive(Clone, Debug)]
pub struct Coupling {
    nao: usize,
    ncore: usize,
    nmo: usize,
    orbitals: Vec<f64>,
    /// `C_aᵀ h^k C_a`.
    active: [Vec<f64>; 3],
    /// `Cᵀ h^k C`.
    mo: [Vec<f64>; 3],
    /// The pair as the coupling takes it: the higher spin on the bra.
    bra: CiVector,
    ket: CiVector,
    swapped: bool,
    op: Option<SpinOperator>,
    density: Vec<f64>,
    /// `v_k`.
    contraction: [f64; 3],
    /// Each partial's factor on `∂v_k`: `2 w v_k` (`w` of the module's
    /// doc), or a
    /// [`Coupling::weighted`] `β_k`.
    scale: [f64; 3],
}

impl Coupling {
    /// The coupling of `bra` and `ket` through the AO triple `h_ao`
    /// (`nao × nao` each) in the orbitals `orbitals` (`nao × nmo`), whose
    /// active ones are the `bra.norb()` columns after the first `ncore`.
    #[must_use]
    #[debug_requires(nao > 0, "there is an AO")]
    #[debug_requires(eq!(orbitals.len() % nao, 0), "the orbitals are nao × nmo")]
    #[debug_requires(
        le!(ncore + bra.norb(), orbitals.len() / nao),
        "the active orbitals are within the orbitals"
    )]
    #[debug_requires(
        h_ao.iter().all(|h| h.len() == nao * nao),
        "each h^k is nao × nao"
    )]
    #[debug_requires(eq!(bra.norb(), ket.norb()), "bra and ket share the active space")]
    #[debug_requires(
        eq!(bra.nelec()[0] + bra.nelec()[1], ket.nelec()[0] + ket.nelec()[1]),
        "bra and ket have one electron count"
    )]
    pub fn new(
        orbitals: &[f64],
        nao: usize,
        ncore: usize,
        h_ao: &[Vec<f64>; 3],
        bra: &CiVector,
        ket: &CiVector,
    ) -> Self {
        let nmo = orbitals.len() / nao;
        let ncas = bra.norb();
        let mo = soc::active(h_ao, orbitals, nao);
        let active = mo.each_ref().map(|h| {
            let mut a = vec![0.0; ncas * ncas];
            for q in 0..ncas {
                for p in 0..ncas {
                    a[p + ncas * q] = h[ncore + p + nmo * (ncore + q)];
                }
            }
            a
        });
        let swapped = SpinOperator::between(bra.nelec(), ket.nelec()).is_none()
            && SpinOperator::between(ket.nelec(), bra.nelec()).is_some();
        let (bra, ket) = if swapped { (ket, bra) } else { (bra, ket) };
        let op = SpinOperator::between(bra.nelec(), ket.nelec());
        let two_s = bra.nelec()[0].abs_diff(bra.nelec()[1]);
        let (density, weight) = match op {
            Some(SpinOperator::Difference) => {
                let s = two_s as f64 / 2.0;
                let weight = if two_s == 0 {
                    0.0
                } else {
                    (s + 1.0) * (2.0 * s + 1.0) / (12.0 * s)
                };
                (spin_densities(bra, ket).difference, weight)
            }
            Some(SpinOperator::Flip) => (spin_flip_density(bra, ket), (two_s as f64 + 1.0) / 6.0),
            None => (vec![0.0; ncas * ncas], 0.0),
        };
        let contraction = active
            .each_ref()
            .map(|h| h.iter().zip(&density).map(|(a, b)| a * b).sum());
        Self {
            nao,
            ncore,
            nmo,
            orbitals: orbitals.to_vec(),
            active,
            mo,
            bra: bra.clone(),
            ket: ket.clone(),
            swapped,
            op,
            density,
            contraction,
            scale: contraction.map(|v| 2.0 * weight * v),
        }
    }

    /// The same pair with its partials those of `Σ_k weight_k v_k`
    /// instead of `s_IJ`'s: [`Coupling::orbital_gradient`],
    /// [`Coupling::ci_gradient`] and [`Coupling::operator_gradient`] take
    /// `weight_k` where they took `2 w v_k`. [`Coupling::value`] is still
    /// `s_IJ`.
    #[must_use]
    pub fn weighted(mut self, weight: [f64; 3]) -> Self {
        self.scale = weight;
        self
    }

    /// `v_k = Σ_pq h^k_pq D_pq`, k = x, y, z, of the pair as it is taken
    /// (the higher spin on the bra): the bilinear the partials
    /// differentiate.
    #[must_use]
    pub fn contraction(&self) -> [f64; 3] {
        self.contraction
    }

    /// `s_IJ = Σ_{M,M'} |⟨I,M| H^SO |J,M'⟩|²`, from [`crate::soc::block`].
    #[must_use]
    pub fn value(&self) -> f64 {
        let multiplicity = |v: &CiVector| v.nelec()[0].abs_diff(v.nelec()[1]) + 1;
        let density = match self.op {
            Some(SpinOperator::Difference) => Density::Difference(&self.density),
            Some(SpinOperator::Flip) => Density::Flip(&self.density),
            None => return 0.0,
        };
        soc::block(
            &self.active,
            multiplicity(&self.bra),
            multiplicity(&self.ket),
            density,
        )
        .iter()
        .map(|x| x.norm_sqr())
        .sum()
    }

    /// `∂s_IJ/∂κ_pq` at κ = 0 for `C → C exp(κ)`, κ antisymmetric over all
    /// `nmo` orbitals: the antisymmetric `nmo × nmo` `g` with
    /// `d s_IJ = Σ_{p>q} g_pq κ_pq = ½ Σ_pq g_pq κ_pq`. Its
    /// inactive-inactive, virtual-virtual and inactive-virtual blocks are
    /// zero.
    #[must_use]
    pub fn orbital_gradient(&self) -> Vec<f64> {
        let (n, ncas, a0) = (self.nmo, self.ncas(), self.ncore);
        // W = Σ_k 2 w v_k H^k, then G = W D̃ᵀ + Wᵀ D̃ (nonzero only in the
        // active columns) and g = G − Gᵀ.
        let w = self.combine(&self.mo);
        let d = &self.density;
        let mut g = vec![0.0; n * n];
        for s in 0..ncas {
            for r in 0..n {
                let mut sum = 0.0;
                for q in 0..ncas {
                    sum += w[r + n * (a0 + q)] * d[s + ncas * q];
                }
                for p in 0..ncas {
                    sum += w[(a0 + p) + n * r] * d[p + ncas * s];
                }
                g[r + n * (a0 + s)] = sum;
            }
        }
        let mut out = vec![0.0; n * n];
        for q in 0..n {
            for p in 0..n {
                out[p + n * q] = g[p + n * q] - g[q + n * p];
            }
        }
        out
    }

    /// `[∂s_IJ/∂c_I, ∂s_IJ/∂c_J]`, each over its vector's determinants in
    /// [`CiVector::coefficients`]' layout, in the order the pair was given.
    /// The vectors themselves are not projected out.
    #[must_use]
    pub fn ci_gradient(&self) -> [Vec<f64>; 2] {
        let Some(op) = self.op else {
            return [&self.bra, &self.ket].map(|v| vec![0.0; v.coefficients().len()]);
        };
        let w = self.combine(&self.active);
        let bra = sigma(op, &w, &self.ket).coefficients().to_vec();
        let ket = sigma_transpose(op, &w, &self.bra).coefficients().to_vec();
        if self.swapped { [ket, bra] } else { [bra, ket] }
    }

    /// `∂s_IJ/∂h^k_μν` for k = x, y, z: `P^k = 2 w v_k C_a D C_aᵀ` (`β_k`
    /// for `2 w v_k`, weighted), each
    /// column-major `nao × nao`, the triple
    /// [`crate::soc_integral_gradient::soc_integral_gradient`] contracts.
    /// It is not antisymmetrized: only its antisymmetric part meets an
    /// antisymmetric `h^k`.
    #[must_use]
    pub fn operator_gradient(&self) -> [Vec<f64>; 3] {
        let (nao, ncas) = (self.nao, self.ncas());
        let ca = &self.orbitals[nao * self.ncore..nao * (self.ncore + ncas)];
        // C_a D, then (C_a D) C_aᵀ.
        let mut cd = vec![0.0; nao * ncas];
        for q in 0..ncas {
            for p in 0..ncas {
                let d = self.density[p + ncas * q];
                for mu in 0..nao {
                    cd[mu + nao * q] += ca[mu + nao * p] * d;
                }
            }
        }
        let mut folded = vec![0.0; nao * nao];
        for nu in 0..nao {
            for q in 0..ncas {
                let c = ca[nu + nao * q];
                for mu in 0..nao {
                    folded[mu + nao * nu] += cd[mu + nao * q] * c;
                }
            }
        }
        self.scale
            .map(|scale| folded.iter().map(|x| scale * x).collect())
    }

    /// The number of active orbitals.
    fn ncas(&self) -> usize {
        self.bra.norb()
    }

    /// `Σ_k 2 w v_k m^k` (or `Σ_k β_k m^k`, weighted).
    fn combine(&self, m: &[Vec<f64>; 3]) -> Vec<f64> {
        let mut out = vec![0.0; m[0].len()];
        for (mk, scale) in m.iter().zip(self.scale) {
            out.iter_mut().zip(mk).for_each(|(o, x)| *o += scale * x);
        }
        out
    }
}

/// Every nonzero term `⟨bra_i| O_pq |ket_j⟩ = sign` of `op` from a ket of
/// sector `ket` of `n` orbitals, as `f(i, j, p, q, sign)`, `i` and `j`
/// the column-major determinant indices. The strings and signs are
/// [`crate::spin_rdm`]'s.
fn for_each_term(
    op: SpinOperator,
    n: usize,
    ket: [usize; 2],
    mut f: impl FnMut(usize, usize, usize, usize, f64),
) {
    let [na, nb] = ket;
    match op {
        SpinOperator::Difference => {
            let (alpha, beta) = (strings(n, na), strings(n, nb));
            let lead = alpha.len();
            for (ja, &s) in alpha.iter().enumerate() {
                for (p, q, ia, sign) in excitations(s, n, &alpha) {
                    for ib in 0..beta.len() {
                        f(ia + lead * ib, ja + lead * ib, p, q, sign);
                    }
                }
            }
            for (jb, &s) in beta.iter().enumerate() {
                for (p, q, ib, sign) in excitations(s, n, &beta) {
                    for ia in 0..lead {
                        f(ia + lead * ib, ia + lead * jb, p, q, -sign);
                    }
                }
            }
        }
        SpinOperator::Flip => {
            let (ket_alpha, ket_beta) = (strings(n, na), strings(n, nb));
            let (bra_alpha, bra_beta) = (strings(n, na + 1), strings(n, nb - 1));
            let (ket_lead, bra_lead) = (ket_alpha.len(), bra_alpha.len());
            // a_qβ passes every one of the ket's n_α α creators.
            let between = if na.is_multiple_of(2) { 1.0 } else { -1.0 };
            for (jb, &sb) in ket_beta.iter().enumerate() {
                for q in (0..n).filter(|&q| sb & (1 << q) != 0) {
                    let ib = index_of(&bra_beta, sb ^ (1 << q));
                    let sign_q = between * passes(sb, q);
                    for (ja, &sa) in ket_alpha.iter().enumerate() {
                        for p in (0..n).filter(|&p| sa & (1 << p) == 0) {
                            let ia = index_of(&bra_alpha, sa | (1 << p));
                            f(
                                ia + bra_lead * ib,
                                ja + ket_lead * jb,
                                p,
                                q,
                                sign_q * passes(sa, p),
                            );
                        }
                    }
                }
            }
        }
    }
}

/// `(p, q, i, sign)` for every nonzero `a†_p a_q |s⟩ = sign |strings[i]⟩`.
fn excitations(s: u32, n: usize, strings: &[u32]) -> Vec<(usize, usize, usize, f64)> {
    let mut out = Vec::new();
    for q in (0..n).filter(|&q| s & (1 << q) != 0) {
        let removed = s ^ (1 << q);
        for p in (0..n).filter(|&p| removed & (1 << p) == 0) {
            let sign = passes(s, q) * passes(removed, p);
            out.push((p, q, index_of(strings, removed | (1 << p)), sign));
        }
    }
    out
}

/// The sign an operator on orbital `p` takes passing the occupied orbitals
/// of `s` above `p`.
fn passes(s: u32, p: usize) -> f64 {
    if (s >> (p + 1)).count_ones().is_multiple_of(2) {
        1.0
    } else {
        -1.0
    }
}

/// The position of `s` in the ascending `strings`.
fn index_of(strings: &[u32], s: u32) -> usize {
    let found = strings.binary_search(&s);
    // INVARIANT: `s` has the electron count `strings` was made for, and
    // `strings` holds every string of that count.
    debug_assert!(found.is_ok(), "string {s:#b} is in its list");
    found.unwrap_or_default()
}

/// The number of determinants of `sector` over `n` orbitals.
fn sector_len(n: usize, sector: [usize; 2]) -> usize {
    strings(n, sector[0]).len() * strings(n, sector[1]).len()
}

/// A vector this module built, whose shape is right by construction.
fn vector(n: usize, sector: [usize; 2], coefficients: Vec<f64>) -> CiVector {
    let built = CiVector::new(n, sector, coefficients);
    // INVARIANT: `n` came from a CiVector and the length from `sector_len`.
    debug_assert!(built.is_ok(), "a sigma vector has its sector's shape");
    built.unwrap_or_else(|_| unreachable!("a sigma vector has its sector's shape"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn random(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
        (0..n).map(|_| rng.random_range(-1.0..1.0)).collect()
    }

    fn random_vector(rng: &mut ChaCha8Rng, n: usize, sector: [usize; 2]) -> CiVector {
        CiVector::new(n, sector, random(rng, sector_len(n, sector))).unwrap()
    }

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    /// `⟨bra| Ô[w] |ket⟩` through `sigma` and through `sigma_transpose`
    /// equals `Σ w ⊙ D` of `spin_rdm`'s density, for both operators.
    #[test]
    fn sigma_contracts_to_spin_rdm_densities() {
        let mut rng = ChaCha8Rng::seed_from_u64(56420);
        let n = 4;
        for (op, bra_sector, ket_sector) in [
            (SpinOperator::Difference, [3, 1], [3, 1]),
            (SpinOperator::Difference, [2, 2], [2, 2]),
            (SpinOperator::Flip, [3, 1], [2, 2]),
            (SpinOperator::Flip, [2, 1], [1, 2]),
        ] {
            let bra = random_vector(&mut rng, n, bra_sector);
            let ket = random_vector(&mut rng, n, ket_sector);
            let w = random(&mut rng, n * n);
            let d = match op {
                SpinOperator::Difference => spin_densities(&bra, &ket).difference,
                SpinOperator::Flip => spin_flip_density(&bra, &ket),
            };
            let want = dot(&w, &d);
            let forward = dot(bra.coefficients(), sigma(op, &w, &ket).coefficients());
            let back = dot(
                ket.coefficients(),
                sigma_transpose(op, &w, &bra).coefficients(),
            );
            for got in [forward, back] {
                assert!(
                    (got - want).abs() <= 1e-13 * want.abs().max(1.0),
                    "{op:?}: {got} vs {want}"
                );
            }
        }
    }

    /// `w Σ_k v_k²` equals the block's norm squared, S up to 2.
    #[test]
    fn closed_form_matches_the_block() {
        let mut rng = ChaCha8Rng::seed_from_u64(56421);
        let n = 5;
        let nao = 7;
        let orbitals = random(&mut rng, nao * nao);
        let h = [(); 3].map(|()| random(&mut rng, nao * nao));
        for (bra_sector, ket_sector) in [
            ([3, 1], [3, 1]),
            ([4, 0], [4, 0]),
            ([3, 2], [3, 2]),
            ([3, 1], [2, 2]),
            ([2, 2], [3, 1]),
            ([4, 0], [3, 1]),
            ([3, 2], [4, 1]),
            ([2, 2], [2, 2]),
            ([4, 0], [2, 2]),
        ] {
            let bra = random_vector(&mut rng, n, bra_sector);
            let ket = random_vector(&mut rng, n, ket_sector);
            let pair = Coupling::new(&orbitals, nao, 1, &h, &bra, &ket);
            // Σ_k (2 w v_k) v_k / 2 = w Σ_k v_k².
            let closed = 0.5 * dot(&pair.scale, &pair.contraction);
            let value = pair.value();
            assert!(
                (closed - value).abs() <= 1e-13 * value.max(1.0),
                "{bra_sector:?} {ket_sector:?}: {closed} vs {value}"
            );
        }
    }
}
