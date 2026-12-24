//! Becke's partition of space among a molecule's atoms (Becke, J. Chem.
//! Phys. 88, 2547 (1988)), with Treutler's heteronuclear radius adjustment
//! (Treutler and Ahlrichs, J. Chem. Phys. 102, 346 (1995)), as PySCF's
//! `gen_grid.get_partition` computes it with `original_becke` and
//! `radi.treutler_atomic_radii_adjust` over `radi.BRAGG_RADII`: the C
//! routine `VXCgen_grid`. Or, by the [`Scheme`](crate::becke::Scheme), the
//! same partition with Stratmann, Scuseria and Frisch's pair factor in place
//! of Becke's cell function ([`crate::ssf::cell`]), as `get_partition`
//! computes it with `becke_scheme=gen_grid.stratmann`.
//!
//! For atoms A ≠ B, a point r at distances `d_A = |r − R_A|` and
//! `d_B = |r − R_B|`:
//!
//! - the confocal coordinate `μ_AB = (d_A − d_B) / R_AB` ([`mu`](crate::becke::mu));
//! - its adjustment `ν_AB = μ_AB + a_AB (1 − μ_AB²)` ([`nu`](crate::becke::nu)), with `a_AB`
//!   PySCF's Treutler factor ([`treutler_adjust`](crate::becke::treutler_adjust));
//! - the cell function `s(ν) = ½ (1 − p(p(p(ν))))`, `p(x) = ½ x (3 − x²)`
//!   ([`cell`](crate::becke::cell), [`polynomial`](crate::becke::polynomial)), under
//!   [`Scheme::OriginalBecke`](crate::becke::Scheme::OriginalBecke); under
//!   [`Scheme::Ssf`](crate::becke::Scheme::Ssf), `s(ν) = ½ (1 − g(ν / a))`
//!   ([`crate::ssf::cell`], whose module doc is its derivation);
//! - the cell product `P_A = Π_{B≠A} s(ν_AB)` ([`Becke::cell_products`](crate::becke::Becke::cell_products));
//! - the weight `w_A = P_A / Σ_B P_B` ([`cell_sum`](crate::becke::cell_sum), [`Becke::weights`](crate::becke::Becke::weights)).
//!
//! **The density screen**, an option, off by default: at a threshold τ > 0
//! ([`screen`](crate::becke::screen)) a nucleus with `P_A < τ Σ_B P_B`, the
//! sum over every nucleus, is dropped, its product set to 0, and the weight
//! is `w_A = P_A / Σ_B P_B` over the kept ones, so the weights still sum to
//! 1. A dropped nucleus had a weight under τ and now has 0; a kept one's
//! rises by the relative `Σ_dropped P / Σ_kept P`, under n τ for n dropped.
//! The weight jumps where a nucleus crosses τ. At τ = 0 nothing is dropped
//! and every weight is PySCF's.
//!
//! `ν_BA = −ν_AB` exactly (`μ` and `a` are both antisymmetric), so
//! `s(ν_BA) = 1 − s(ν_AB)` under either scheme (both cell functions are
//! `½ (1 − h(ν))` with `h` odd), which is how PySCF updates both atoms of a
//! pair from one evaluation. PySCF's `stratmann` is the pair factor alone:
//! none of the paper's screening is applied, and every weight is still
//! `P_A / Σ_B P_B`.

use fb_core::error_handling::Result;
use rayon::prelude::*;

use crate::radial::bragg_radius;
use crate::ssf;

/// The pair factor a partition multiplies into its cell products: PySCF's
/// `becke_scheme`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scheme {
    /// Becke's cell function [`cell`], `gen_grid.original_becke`.
    OriginalBecke,
    /// Stratmann, Scuseria and Frisch's [`ssf::cell`],
    /// `gen_grid.stratmann`.
    Ssf,
}

/// Becke's polynomial `p(x) = ½ x (3 − x²)`, one of the three iterations
/// of the cell function.
pub fn polynomial(x: f64) -> f64 {
    (3.0 - x * x) * x * 0.5
}

/// The cell function `s(ν) = ½ (1 − p(p(p(ν))))`: atom A's share of a
/// point against atom B, at the adjusted coordinate `ν = ν_AB`.
pub fn cell(nu: f64) -> f64 {
    0.5 - 0.5 * polynomial(polynomial(polynomial(nu)))
}

/// The confocal elliptical coordinate `μ_AB = (d_A − d_B) / R_AB` of a point
/// at distances `d_a`, `d_b` from nuclei A and B, which are `r_ab` apart.
pub fn mu(d_a: f64, d_b: f64, r_ab: f64) -> f64 {
    (d_a - d_b) / r_ab
}

/// The heteronuclear adjustment `ν_AB = μ_AB + a_AB (1 − μ_AB²)`, with
/// `a = a_AB` from [`treutler_adjust`].
pub fn nu(mu: f64, a: f64) -> f64 {
    mu + a * (1.0 - mu * mu)
}

/// PySCF's Treutler factor `a_AB` for nuclear charges `z_a` and `z_b`: with
/// `χ = √(R_A / R_B)` over the Bragg radii ([`crate::radial::BRAGG_RADII`]),
/// `a_AB = ¼ (1/χ − χ)`, clamped to `[−½, ½]`
/// (`radi.treutler_atomic_radii_adjust`, each `√R` taken `+ 1e-200` as it
/// takes them). Antisymmetric: `a_BA = −a_AB`. A charge past the radii
/// table is [`crate::radial::bragg_radius`]'s error.
pub fn treutler_adjust(z_a: u32, z_b: u32) -> Result<f64> {
    let ra = bragg_radius(z_a)?.sqrt() + 1e-200;
    let rb = bragg_radius(z_b)?.sqrt() + 1e-200;
    Ok((0.25 * (rb / ra - ra / rb)).clamp(-0.5, 0.5))
}

/// `Σ_B P_B`, the normaliser of one point's cell products.
pub fn cell_sum(products: &[f64]) -> f64 {
    products.iter().sum()
}

/// The density screen at `tau` (module doc) over one point's cell products:
/// every `P_A < tau Σ_B P_B` set to 0. At 0 the products are unchanged,
/// those included that rounding leaves some 1e-19 below 0 (`1 − s` at a pair
/// just inside `ν = −a`), which any positive `tau` drops.
pub fn screen(products: &mut [f64], tau: f64) {
    if tau == 0.0 {
        return;
    }
    let floor = tau * cell_sum(products);
    for p in products {
        if *p < floor {
            *p = 0.0;
        }
    }
}

/// A molecule's nuclei and its partition's [`Scheme`], with what the
/// partition derives from the nuclei alone: the internuclear distances and
/// the pairs' adjustment factors.
#[derive(Clone, Debug)]
pub struct Becke {
    scheme: Scheme,
    nuclei: Vec<[f64; 3]>,
    /// `R_AB`, row-major `natm × natm`.
    distance: Vec<f64>,
    /// `a_AB`, row-major `natm × natm`.
    adjust: Vec<f64>,
}

impl Becke {
    /// The partition by `scheme` of nuclei `charges` at `nuclei` (bohr); a
    /// charge past the radii table is [`treutler_adjust`]'s error.
    ///
    /// # Panics
    ///
    /// If the two lengths differ or two nuclei coincide.
    pub fn new(charges: &[u32], nuclei: &[[f64; 3]], scheme: Scheme) -> Result<Self> {
        assert_eq!(charges.len(), nuclei.len(), "one charge per nucleus");
        let natm = nuclei.len();
        let mut distance = vec![0.0; natm * natm];
        let mut adjust = vec![0.0; natm * natm];
        for a in 0..natm {
            for b in 0..natm {
                adjust[a * natm + b] = treutler_adjust(charges[a], charges[b])?;
                if a != b {
                    let r = norm(sub(nuclei[a], nuclei[b]));
                    assert!(r > 0.0, "nuclei {a} and {b} coincide");
                    distance[a * natm + b] = r;
                }
            }
        }
        Ok(Self {
            scheme,
            nuclei: nuclei.to_vec(),
            distance,
            adjust,
        })
    }

    /// The pair factor's scheme.
    pub fn scheme(&self) -> Scheme {
        self.scheme
    }

    /// The number of nuclei.
    pub fn natm(&self) -> usize {
        self.nuclei.len()
    }

    /// `R_AB`.
    pub fn distance(&self, a: usize, b: usize) -> f64 {
        self.distance[a * self.natm() + b]
    }

    /// `a_AB`, [`treutler_adjust`] of the two nuclei's charges.
    pub fn adjust(&self, a: usize, b: usize) -> f64 {
        self.adjust[a * self.natm() + b]
    }

    /// `d_A = |r − R_A|` for every nucleus A, into `out`.
    ///
    /// # Panics
    ///
    /// If `out` is not one value per nucleus.
    pub fn distances(&self, point: [f64; 3], out: &mut [f64]) {
        assert_eq!(out.len(), self.natm(), "one distance per nucleus");
        for (d, &nucleus) in out.iter_mut().zip(&self.nuclei) {
            *d = norm(sub(point, nucleus));
        }
    }

    /// Every atom's cell product `P_A` at a point whose distances to the
    /// nuclei are `distances` ([`Becke::distances`]), into `out`, each
    /// pair's factor its [`Scheme`]'s.
    ///
    /// # Panics
    ///
    /// If either slice is not one value per nucleus.
    pub fn cell_products(&self, distances: &[f64], out: &mut [f64]) {
        let natm = self.natm();
        assert_eq!(distances.len(), natm, "one distance per nucleus");
        assert_eq!(out.len(), natm, "one product per nucleus");
        let cell = match self.scheme {
            Scheme::OriginalBecke => cell,
            Scheme::Ssf => ssf::cell,
        };
        out.fill(1.0);
        for a in 0..natm {
            for b in 0..a {
                let s = cell(nu(
                    mu(distances[a], distances[b], self.distance(a, b)),
                    self.adjust(a, b),
                ));
                out[a] *= s;
                out[b] *= 1.0 - s;
            }
        }
    }

    /// The weights `w_A(r)` of every atom at every point under the
    /// partition's [`Scheme`], point-major: atom A at point i is element
    /// `i * natm + A`. Parallel over points on the caller's rayon pool.
    pub fn weights(&self, points: &[[f64; 3]]) -> Vec<f64> {
        self.screened_weights(points, 0.0)
    }

    /// [`weights`](Self::weights) under the density screen at `tau`
    /// (module doc).
    ///
    /// # Panics
    ///
    /// As [`check_screen`].
    pub fn screened_weights(&self, points: &[[f64; 3]], tau: f64) -> Vec<f64> {
        check_screen(tau, self.natm());
        let natm = self.natm();
        let mut out = vec![0.0; points.len() * natm];
        if natm == 0 {
            return out;
        }
        out.par_chunks_mut(natm).zip(points).for_each_init(
            || vec![0.0; natm],
            |distances, (row, &point)| {
                self.distances(point, distances);
                self.cell_products(distances, row);
                screen(row, tau);
                let sum = cell_sum(row);
                for w in row.iter_mut() {
                    *w /= sum;
                }
            },
        );
        out
    }
}

/// Checks a screen's threshold for `natm` nuclei: the largest product is at
/// least `Σ_B P_B / natm`, so under `1 / natm` one is always kept.
///
/// # Panics
///
/// If `tau` is negative, NaN, or at least `1 / natm`.
pub fn check_screen(tau: f64, natm: usize) {
    assert!(
        tau >= 0.0 && tau * (natm as f64) < 1.0,
        "the screen {tau} is in [0, 1/{natm})"
    );
}

pub(crate) fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(crate) fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}
