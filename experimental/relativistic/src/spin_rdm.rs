//! The spin densities the spin-orbit couplings contract with (#5454): from
//! CI vectors given at high spin, the spin-difference and spin-flip
//! transition one-particle densities over the active orbitals, on the host.
//!
//! A [`CiVector`] is PySCF's `c[ia, ib]` over α and β occupation strings
//! of one `(n_α, n_β)` sector, held column-major (`c[ia + n_α_strings · ib]`,
//! the layout `fb_io::npy::read_npy` returns for PySCF's dump). The strings
//! are PySCF's ([`strings`]): every `k`-electron occupation of `norb`
//! orbitals as an integer, bit `p` set when orbital `p` is occupied, in
//! ascending order. The determinant sign is PySCF's too: the determinant
//! `(Iα, Iβ)` is `a†_{α,i_K} ⋯ a†_{α,i_1} a†_{β,j_L} ⋯ a†_{β,j_1} |0⟩`
//! (`i_1 < … < i_K`, `j_1 < … < j_L`), every α creator left of every β one
//! and the highest orbital leftmost within a string, so an operator on
//! orbital `p` of one spin passes the occupied orbitals above `p` of that
//! spin, and a β operator also passes all `n_α` α creators.
//!
//! Every density is `D[p, q] = ⟨bra| Ô_pq |ket⟩`, bra on the left, column-
//! major `norb × norb` (`D[p + norb · q]`); it is the **transpose** of
//! PySCF's `trans_rdm1(bra, ket)`. The two the couplings need are
//!
//! - [`spin_densities`]: `E^α_pq − E^β_pq` (and, as a by-product and a
//!   check, `E^α_pq + E^β_pq`) between two vectors of one sector, which at
//!   `M_S = S` for both is the `T^z` part of a spin-orbit matrix element
//!   between two states of the same S;
//! - [`spin_flip_density`]: `a†_pα a_qβ` from a ket in sector
//!   `(n_α, n_β)` to a bra in `(n_α + 1, n_β − 1)`, which between
//!   `⟨I, S, S|` and `|J, S−1, S−1⟩` is the `T^+` part of a matrix element
//!   between states whose S differs by one.
//!
//! `notes/spin_rdm.md` gives how a coupling (`soc`, #5457) turns them into
//! every sublevel's element by Wigner–Eckart. Plain loops over the single
//! excitations of each string, with their phases: no performance target.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};

/// The most active orbitals a [`CiVector`] takes: the strings are `u32`
/// bit sets, and the dense loops are for small active spaces.
pub const MAX_ORBITALS: usize = 16;

/// Every `k`-electron occupation string of `norb` orbitals in PySCF's order
/// (`cistring.make_strings(range(norb), k)`): bit `p` set when orbital `p`
/// is occupied, ascending.
#[must_use]
#[debug_requires(norb <= MAX_ORBITALS, "norb is within MAX_ORBITALS")]
#[debug_requires(k <= norb, "k electrons fit norb orbitals")]
pub fn strings(norb: usize, k: usize) -> Vec<u32> {
    (0..1_u32 << norb)
        .filter(|s| s.count_ones() as usize == k)
        .collect()
}

/// A CI vector of one `(n_α, n_β)` sector of `norb` active orbitals, in
/// PySCF's string order and sign convention (the module's doc).
#[derive(Clone, Debug, PartialEq)]
pub struct CiVector {
    norb: usize,
    nelec: [usize; 2],
    coefficients: Vec<f64>,
}

impl CiVector {
    /// The vector `c[ia, ib]` of sector `nelec = [n_α, n_β]`, column-major
    /// (`coefficients[ia + n_α_strings · ib]`). It need not be normalized.
    ///
    /// # Errors
    ///
    /// `norb` is past [`MAX_ORBITALS`], an electron count is past `norb`,
    /// or `coefficients` is not `C(norb, n_α) × C(norb, n_β)` long.
    pub fn new(norb: usize, nelec: [usize; 2], coefficients: Vec<f64>) -> Result<Self> {
        if norb > MAX_ORBITALS {
            return Err(Error::config(format!(
                "{norb} active orbitals: past MAX_ORBITALS ({MAX_ORBITALS})"
            )));
        }
        if nelec.iter().any(|&k| k > norb) {
            return Err(Error::config(format!(
                "sector {nelec:?} does not fit {norb} orbitals"
            )));
        }
        let shape = [binomial(norb, nelec[0]), binomial(norb, nelec[1])];
        if coefficients.len() != shape[0] * shape[1] {
            return Err(Error::config(format!(
                "{} coefficients for sector {nelec:?} of {norb} orbitals, whose shape is {shape:?}",
                coefficients.len()
            )));
        }
        Ok(Self {
            norb,
            nelec,
            coefficients,
        })
    }

    /// The number of active orbitals.
    #[must_use]
    pub fn norb(&self) -> usize {
        self.norb
    }

    /// The sector, `[n_α, n_β]`.
    #[must_use]
    pub fn nelec(&self) -> [usize; 2] {
        self.nelec
    }

    /// `c[ia, ib]`, column-major.
    #[must_use]
    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }

    /// The number of α strings, the leading dimension.
    fn alpha_count(&self) -> usize {
        binomial(self.norb, self.nelec[0])
    }
}

/// The two densities between two vectors of one sector, each column-major
/// `norb × norb`, `D[p + norb · q] = ⟨bra| … |ket⟩`.
#[derive(Clone, Debug, PartialEq)]
pub struct SpinDensities {
    /// `⟨bra| E^α_pq + E^β_pq |ket⟩`, PySCF's `trans_rdm1(bra, ket)` transposed.
    pub summed: Vec<f64>,
    /// `⟨bra| E^α_pq − E^β_pq |ket⟩`, the spin-difference density.
    pub difference: Vec<f64>,
}

/// The spin-summed and spin-difference transition densities
/// `⟨bra| E^α_pq ± E^β_pq |ket⟩`, `E^σ_pq = a†_pσ a_qσ`, between two vectors
/// of the same sector. With both at `M_S = S` of the same S > 0, the
/// difference is the spin-orbit coupling's `T^z` density.
#[must_use]
#[debug_requires(eq!(bra.norb, ket.norb), "bra and ket share the active space")]
#[debug_requires(eq!(bra.nelec, ket.nelec), "bra and ket share the sector")]
pub fn spin_densities(bra: &CiVector, ket: &CiVector) -> SpinDensities {
    let n = ket.norb;
    let [na, nb] = ket.nelec;
    let alpha = strings(n, na);
    let beta = strings(n, nb);
    let lead = alpha.len();
    let (b, k) = (bra.coefficients(), ket.coefficients());

    // Both pairs of operators stay within their spin, and a β pair passes
    // the α creators twice, so each sign is the string's own.
    let mut d_alpha = vec![0.0; n * n];
    for (ja, &s) in alpha.iter().enumerate() {
        for (p, q, ia, sign) in excitations(s, n, &alpha) {
            let mut sum = 0.0;
            for ib in 0..beta.len() {
                sum += b[ia + lead * ib] * k[ja + lead * ib];
            }
            d_alpha[p + n * q] += sign * sum;
        }
    }
    let mut d_beta = vec![0.0; n * n];
    for (jb, &s) in beta.iter().enumerate() {
        for (p, q, ib, sign) in excitations(s, n, &beta) {
            let mut sum = 0.0;
            for ia in 0..lead {
                sum += b[ia + lead * ib] * k[ia + lead * jb];
            }
            d_beta[p + n * q] += sign * sum;
        }
    }
    SpinDensities {
        summed: d_alpha.iter().zip(&d_beta).map(|(a, b)| a + b).collect(),
        difference: d_alpha.iter().zip(&d_beta).map(|(a, b)| a - b).collect(),
    }
}

/// The spin-flip transition density `⟨bra| a†_pα a_qβ |ket⟩`, column-major
/// `norb × norb` (`D[p + norb · q]`), from a ket of sector `(n_α, n_β)` to
/// a bra of `(n_α + 1, n_β − 1)`. With the bra at `|I, S, S⟩` and the ket
/// at `|J, S−1, S−1⟩` it is the spin-orbit coupling's `T^+` density.
#[must_use]
#[debug_requires(eq!(bra.norb, ket.norb), "bra and ket share the active space")]
#[debug_requires(eq!(bra.nelec[0], ket.nelec[0] + 1), "the bra has one more α electron")]
#[debug_requires(eq!(bra.nelec[1] + 1, ket.nelec[1]), "the bra has one fewer β electron")]
pub fn spin_flip_density(bra: &CiVector, ket: &CiVector) -> Vec<f64> {
    let n = ket.norb;
    let [na, nb] = ket.nelec;
    let (ket_alpha, ket_beta) = (strings(n, na), strings(n, nb));
    let (bra_alpha, bra_beta) = (strings(n, na + 1), strings(n, nb - 1));
    let (ket_lead, bra_lead) = (ket.alpha_count(), bra.alpha_count());
    let (b, k) = (bra.coefficients(), ket.coefficients());
    // a_qβ passes every one of the ket's n_α α creators.
    let between = if na.is_multiple_of(2) { 1.0 } else { -1.0 };

    let mut d = vec![0.0; n * n];
    for (jb, &sb) in ket_beta.iter().enumerate() {
        for q in occupied(sb, n) {
            let ib = index_of(&bra_beta, sb ^ (1 << q));
            let sign_q = between * passes(sb, q);
            for (ja, &sa) in ket_alpha.iter().enumerate() {
                let c = k[ja + ket_lead * jb];
                for p in (0..n).filter(|&p| sa & (1 << p) == 0) {
                    let ia = index_of(&bra_alpha, sa | (1 << p));
                    d[p + n * q] += sign_q * passes(sa, p) * b[ia + bra_lead * ib] * c;
                }
            }
        }
    }
    d
}

/// `(p, q, i, sign)` for every nonzero `a†_p a_q |s⟩ = sign |strings[i]⟩`,
/// `p == q` included.
fn excitations(s: u32, n: usize, strings: &[u32]) -> Vec<(usize, usize, usize, f64)> {
    let mut out = Vec::new();
    for q in occupied(s, n) {
        let removed = s ^ (1 << q);
        for p in (0..n).filter(|&p| removed & (1 << p) == 0) {
            let target = removed | (1 << p);
            let sign = passes(s, q) * passes(removed, p);
            out.push((p, q, index_of(strings, target), sign));
        }
    }
    out
}

/// The occupied orbitals of `s`.
fn occupied(s: u32, n: usize) -> impl Iterator<Item = usize> {
    (0..n).filter(move |&p| s & (1 << p) != 0)
}

/// The sign an operator on orbital `p` takes passing the occupied orbitals
/// of `s` above `p` (PySCF's `cistring.cre_sign`).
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

/// `C(n, k)`, for `k <= n <= MAX_ORBITALS`.
fn binomial(n: usize, k: usize) -> usize {
    (0..k).fold(1, |c, i| c * (n - i) / (i + 1))
}
