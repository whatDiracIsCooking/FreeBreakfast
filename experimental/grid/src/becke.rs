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
//! **The screen** (SSF only, decided in #5491). A nucleus far from a point
//! can keep a product `P_A` as small as 1e-11 but not 0, and such a
//! nucleus meets in a switch every nucleus out to some 10 bohr
//! ([`crate::neighbours`]'s "The length"), so no point's weight would be
//! local at molecule scale. Under [`Scheme::Ssf`] a product with
//! `P_A / Σ_B P_B < τ`, the sum over every unscreened product, is dropped,
//! set to exactly 0 ([`Becke::screen`]), and the weight is
//! `w_A = P_A / Σ_B P_B` over the kept products. τ is the scheme's
//! `screen`, its default [`crate::ssf::SCREEN`] the smallest at which the
//! lists of `grid_timings`' lattice saturate (`README.md`'s table); 0
//! drops nothing. Each dropped product moves `Σ_B P_B` by less than
//! `τ Σ_B P_B`, so a weight moves from PySCF's unscreened one by less than
//! `(dropped count) · τ` relative, and by exactly `w_A` where A itself is
//! dropped (`w_A < τ`). The drop is a step: near the geometry, away from
//! a product at `τ Σ P`, the kept set is fixed and the derivatives are
//! those of the kept products alone, a dropped nucleus contributing
//! nothing; at the threshold the weight jumps by about τ. The SSF paper's
//! own screening (`w_P = 1` near the parent) is not applied: it is exact
//! but leaves the far nuclei's tiny products in. Becke's scheme is
//! unscreened.
//!
//! `ν_BA = −ν_AB` exactly (`μ` and `a` are both antisymmetric), so
//! `s(ν_BA) = 1 − s(ν_AB)` under either scheme (both cell functions are
//! `½ (1 − h(ν))` with `h` odd), which is how PySCF updates both atoms of a
//! pair from one evaluation. PySCF's `stratmann` is the pair factor alone,
//! unscreened: [`Scheme::Ssf`] at `screen: 0.0`.

use fb_core::error_handling::Result;
use rayon::prelude::*;

use crate::radial::bragg_radius;
use crate::ssf;

/// The pair factor a partition multiplies into its cell products: PySCF's
/// `becke_scheme`; and under SSF the screen of its tiny products (module
/// doc, "The screen").
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scheme {
    /// Becke's cell function [`cell`], `gen_grid.original_becke`, no
    /// product screened.
    OriginalBecke,
    /// Stratmann, Scuseria and Frisch's [`ssf::cell`],
    /// `gen_grid.stratmann`, every product `P_A < screen · Σ_B P_B`
    /// dropped ([`Becke::screen`]): [`ssf::SCREEN`] is the measured
    /// default, and `0.0` drops none, PySCF's partition exactly.
    Ssf {
        /// τ, the threshold on `P_A / Σ_B P_B`.
        screen: f64,
    },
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
            Scheme::Ssf { .. } => ssf::cell,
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

    /// The screen of the partition's [`Scheme`] over one point's cell
    /// products `products` ([`Becke::cell_products`]): under
    /// [`Scheme::Ssf`] every `P_A < τ Σ_B P_B`, the sum over the products
    /// as given, is set to 0 and marked in `dropped`; under
    /// [`Scheme::OriginalBecke`] none is (module doc, "The screen"). The
    /// one implementation of the screen: the weights, the molecular grid,
    /// the neighbour lists and every derivative take their dropped nuclei
    /// from it.
    ///
    /// # Panics
    ///
    /// If the two slices' lengths differ.
    pub fn screen(&self, products: &mut [f64], dropped: &mut [bool]) {
        assert_eq!(products.len(), dropped.len(), "one flag per product");
        dropped.fill(false);
        if let Scheme::Ssf { screen } = self.scheme {
            let floor = screen * cell_sum(products);
            for (p, d) in products.iter_mut().zip(dropped.iter_mut()) {
                if *p < floor {
                    *p = 0.0;
                    *d = true;
                }
            }
        }
    }

    /// The weights `w_A(r)` of every atom at every point under the
    /// partition's [`Scheme`], its screen applied, point-major: atom A at
    /// point i is element `i * natm + A`. Parallel over points on the
    /// caller's rayon pool.
    pub fn weights(&self, points: &[[f64; 3]]) -> Vec<f64> {
        let natm = self.natm();
        let mut out = vec![0.0; points.len() * natm];
        if natm == 0 {
            return out;
        }
        out.par_chunks_mut(natm).zip(points).for_each_init(
            || (vec![0.0; natm], vec![false; natm]),
            |(distances, dropped), (row, &point)| {
                self.distances(point, distances);
                self.cell_products(distances, row);
                self.screen(row, dropped);
                let sum = cell_sum(row);
                for w in row.iter_mut() {
                    *w /= sum;
                }
            },
        );
        out
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}
