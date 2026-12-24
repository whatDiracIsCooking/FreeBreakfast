//! The derivatives of `(ab|P)`, `P` the unit s Gaussian of exponent `ζ²` at
//! a surface point, on the two orbital centres and to any order: what
//! `esp_derivative` and `esp_hessian` loop over. host_scf's three-centre
//! derivatives are first order and contracted on every side, and its pieces
//! are private, as `fb-integrals-host`'s are.
//!
//! **The integral** (McMurchie-Davidson; Helgaker, 9.9). For primitives of
//! exponents `a` and `b`, `p = a + b` at `r_p`, `K` their overlap factor:
//!
//! ```text
//! (ab|P) = (2π/p) ζ/√(p + ζ²) K Σ_tuv E^x_t E^y_u E^z_v R_tuv(α, r_p − r_P),
//! α = p ζ²/(p + ζ²)
//! ```
//!
//! the nuclear attraction's with `p` replaced by `α` in the Boys argument.
//! **A derivative** acts on `E` alone: on one axis
//! `∂/∂A x_A^i e^(−a x_A²) = 2a x_A^(i+1) … − i x_A^(i−1) …`, applied to
//! the expansion once an order ([`Axis`]). The point's own derivative is
//! minus the sum of the two orbital centres'.
//!
//! The Boys function is `fb-integrals-host`'s source, linked as host_scf
//! links it.

use std::f64::consts::PI;

use contracts::debug_requires;
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::le;
use fb_host_scf::three_center_gradient::atoms_of;

use super::boys::{MAX_ORDER, boys};
use crate::surface::Surface;

/// One orbital shell.
#[derive(Debug)]
pub(crate) struct Shell {
    pub(crate) atom: usize,
    pub(crate) offset: usize,
    pub(crate) harmonics: SolidHarmonics,
    center: [f64; 3],
    /// `(exponent, coefficient)`.
    primitives: Vec<(f64, f64)>,
}

/// The shells of `basis`, which is placed on a molecule.
#[debug_requires(le!(1, basis.natoms()), "the orbital set is grouped by atom")]
pub(crate) fn shells(basis: &BasisSet) -> Vec<Shell> {
    let atoms = atoms_of(basis).into_iter().flatten();
    let shells = basis.shells().iter().zip(atoms).enumerate();
    shells
        .map(|(index, (shell, atom))| {
            let c = shell.center();
            let primitives = shell.primitives().iter();
            Shell {
                atom,
                #[expect(clippy::cast_possible_truncation, reason = "a shell index")]
                offset: basis.ao_offset_sphe(index as u32) as usize,
                harmonics: SolidHarmonics::new(shell.angular_momentum()),
                center: [c.x, c.y, c.z],
                primitives: primitives.map(|p| (p.exponent, p.coefficient)).collect(),
            }
        })
        .collect()
}

/// Every pair of `shells` once, the first index not below the second.
pub(crate) fn shell_pairs(shells: &[Shell]) -> Vec<(usize, usize)> {
    let pairs = (0..shells.len()).flat_map(|a| (0..=a).map(move |b| (a, b)));
    pairs.collect()
}

/// One primitive pair's Hermite expansion, and its derivatives on the two
/// centres.
pub(crate) struct PrimitivePair {
    p: f64,
    at: [f64; 3],
    /// `2π/p` times the overlap factor and the two coefficients.
    scale: f64,
    axes: [Axis; 3],
}

impl PrimitivePair {
    /// Every primitive pair of shells `a` and `b`, derivatives of total
    /// order up to `n` ready.
    pub(crate) fn all(a: &Shell, b: &Shell, n: usize) -> Vec<PrimitivePair> {
        let (la, lb) = (a.harmonics.l(), b.harmonics.l());
        let ab2: f64 = (0..3).map(|k| (a.center[k] - b.center[k]).powi(2)).sum();
        let mut out = Vec::new();
        for &(xa, ca) in &a.primitives {
            for &(xb, cb) in &b.primitives {
                let p = xa + xb;
                let at = [0, 1, 2].map(|k| (xa * a.center[k] + xb * b.center[k]) / p);
                out.push(PrimitivePair {
                    p,
                    at,
                    scale: 2.0 * PI / p * (-xa * xb / p * ab2).exp() * ca * cb,
                    axes: [0, 1, 2].map(|k| {
                        let shifts = [at[k] - a.center[k], at[k] - b.center[k]];
                        Axis::new([la, lb], [xa, xb], shifts, n)
                    }),
                });
            }
        }
        out
    }

    /// `ζ/√(p + ζ²) (2π/p) K` times `R_tuv` against point `p` of `surface`,
    /// at `table`'s Hermite indices.
    pub(crate) fn coulomb<'t>(
        &self,
        surface: &Surface,
        p: usize,
        table: &'t mut Table,
    ) -> Coulomb<'t> {
        let (zeta, point) = (surface.zetas[p], surface.points[p]);
        let sum = self.p + zeta * zeta;
        let r = [0, 1, 2].map(|k| self.at[k] - point[k]);
        table.fill(self.p * zeta * zeta / sum, r);
        Coulomb {
            scale: self.scale * zeta / sum.sqrt(),
            table,
        }
    }

    /// `E_tuv` of the Cartesian functions of powers `i` and `j`, `m[k]`
    /// derivatives on the first centre's axis `k` and `n[k]` on the
    /// second's, at `hermite`'s indices, `out += weight E`.
    pub(crate) fn add_expansion(
        &self,
        (i, j): ([usize; 3], [usize; 3]),
        (m, n): ([usize; 3], [usize; 3]),
        weight: f64,
        hermite: &[[usize; 3]],
        out: &mut [f64],
    ) {
        let [x, y, z] = [0, 1, 2].map(|k| self.axes[k].row([m[k], n[k]], [i[k], j[k]]));
        for (out, [t, u, v]) in out.iter_mut().zip(hermite) {
            *out += weight * x[*t] * y[*u] * z[*v];
        }
    }
}

/// `E^(ij)_t` of one axis under every derivative.
struct Axis {
    /// The derivatives on one centre go up to this.
    n: usize,
    rows: usize,
    columns: usize,
    /// The Hermite orders held, zeros past a function's own.
    depth: usize,
    /// `((m (n + 1) + n') rows + i) columns + j) depth + t`.
    e: Vec<f64>,
}

impl Axis {
    /// Momenta `l` of exponents `x` at `shifts` from their product's
    /// centre, up to `n` derivatives in all.
    fn new(l: [usize; 2], x: [f64; 2], shifts: [f64; 2], n: usize) -> Axis {
        let (rows, columns) = (l[0] + n + 1, l[1] + n + 1);
        let depth = rows + columns - 1;
        let mut axis = Axis {
            n,
            rows,
            columns,
            depth,
            e: vec![0.0; (n + 1) * (n + 1) * rows * columns * depth],
        };
        axis.expand(0.5 / (x[0] + x[1]), shifts);
        for order in 1..=n {
            for m in 0..=order {
                // Lower the side that has a derivative.
                let (side, from) = if m > 0 {
                    (0, [m - 1, order - m])
                } else {
                    (1, [0, order - 1])
                };
                axis.derive(side, 2.0 * x[side], from);
            }
        }
        axis
    }

    fn at(&self, [m, n]: [usize; 2], [i, j]: [usize; 2]) -> usize {
        (((m * (self.n + 1) + n) * self.rows + i) * self.columns + j) * self.depth
    }

    fn row(&self, derivatives: [usize; 2], powers: [usize; 2]) -> &[f64] {
        let at = self.at(derivatives, powers);
        &self.e[at..at + self.depth]
    }

    /// `E^(i+1,j)_t = E^(ij)_(t−1)/(2p) + X_PA E^(ij)_t + (t+1) E^(ij)_(t+1)`
    /// and its twin in `j`.
    fn expand(&mut self, half: f64, shifts: [f64; 2]) {
        self.e[0] = 1.0;
        for i in 0..self.rows {
            for j in 0..self.columns {
                let (from, shift) = match (i, j) {
                    (0, 0) => continue,
                    (_, 0) => ([i - 1, 0], shifts[0]),
                    _ => ([i, j - 1], shifts[1]),
                };
                let (from, to) = (self.at([0, 0], from), self.at([0, 0], [i, j]));
                for t in 0..=i + j {
                    let below = if t > 0 { self.e[from + t - 1] } else { 0.0 };
                    let above = if t + 1 < i + j {
                        self.e[from + t + 1]
                    } else {
                        0.0
                    };
                    let count = float(t + 1);
                    self.e[to + t] = half * below + shift * self.e[from + t] + count * above;
                }
            }
        }
    }

    /// One more derivative on `side` of the functions `from` holds.
    fn derive(&mut self, side: usize, twice: f64, from: [usize; 2]) {
        let mut to = from;
        to[side] += 1;
        // The highest power is lost to each derivative.
        let mut tops = [self.rows, self.columns];
        tops[0] -= to[0];
        tops[1] -= to[1];
        for i in 0..tops[0] {
            for j in 0..tops[1] {
                let (mut up, mut down) = ([i, j], [i, j]);
                up[side] += 1;
                let power = down[side];
                down[side] = power.saturating_sub(1);
                let count = float(power);
                let (up, down) = (self.at(from, up), self.at(from, down));
                let to = self.at(to, [i, j]);
                for t in 0..self.depth {
                    self.e[to + t] = twice * self.e[up + t] - count * self.e[down + t];
                }
            }
        }
    }
}

/// A power or an order as the recurrences' factor.
#[expect(clippy::cast_precision_loss, reason = "a momentum and a few orders")]
fn float(count: usize) -> f64 {
    count as f64
}

/// The Hermite indices `[t, u, v]`, `t + u + v <= order`.
pub(crate) fn hermite_indices(order: usize) -> Vec<[usize; 3]> {
    let cube = (0..=order).flat_map(|t| (0..=order).map(move |u| (t, u)));
    let cube = cube.flat_map(|(t, u)| (0..=order).map(move |v| [t, u, v]));
    cube.filter(|h| h.iter().sum::<usize>() <= order).collect()
}

/// The Hermite Coulomb integrals `R_tuv` of total order up to `order`, from
/// `R^n_000 = (−2α)^n F_n(α r²)` by `R^n_(t+1) = t R^(n+1)_(t−1) + x R^(n+1)_t`
/// on each axis.
pub(crate) struct Table {
    order: usize,
    /// Where each of [`hermite_indices`]' elements is in `r`.
    places: Vec<usize>,
    r: Vec<f64>,
    f: Vec<f64>,
}

/// One point's integrals: [`Table`]'s under their factor.
pub(crate) struct Coulomb<'t> {
    scale: f64,
    table: &'t Table,
}

impl Coulomb<'_> {
    /// `out += weight R`.
    pub(crate) fn add_to(&self, weight: f64, out: &mut [f64]) {
        for (out, place) in out.iter_mut().zip(&self.table.places) {
            *out += weight * self.scale * self.table.r[*place];
        }
    }

    /// `Σ_tuv h_tuv R_tuv`.
    pub(crate) fn dot(&self, h: &[f64]) -> f64 {
        let places = self.table.places.iter();
        let sum: f64 = h
            .iter()
            .zip(places)
            .map(|(h, r)| h * self.table.r[*r])
            .sum();
        self.scale * sum
    }
}

impl Table {
    #[debug_requires(le!(order, MAX_ORDER), "the Boys function reaches the order")]
    pub(crate) fn new(order: usize) -> Table {
        let d = order + 1;
        let indices = hermite_indices(order).into_iter();
        Table {
            order,
            places: indices.map(|[t, u, v]| (t * d + u) * d + v).collect(),
            r: vec![0.0; d.pow(4)],
            f: vec![0.0; d],
        }
    }

    fn fill(&mut self, alpha: f64, r: [f64; 3]) {
        let d = self.order + 1;
        let at = |n: usize, h: [usize; 3]| ((n * d + h[0]) * d + h[1]) * d + h[2];
        boys(alpha * r.iter().map(|x| x * x).sum::<f64>(), &mut self.f);
        let mut power = 1.0;
        for (n, f) in self.f.iter().enumerate() {
            self.r[at(n, [0; 3])] = power * f;
            power *= -2.0 * alpha;
        }
        for order in 1..=self.order {
            for t in 0..=order {
                for u in 0..=order - t {
                    let h = [t, u, order - t - u];
                    // Lower the first index that is not zero.
                    let k = h.iter().position(|x| *x > 0).unwrap_or(2);
                    let (mut one, mut two) = (h, h);
                    one[k] -= 1;
                    two[k] = h[k].saturating_sub(2);
                    let count = float(one[k]);
                    for n in 0..=self.order - order {
                        self.r[at(n, h)] =
                            count * self.r[at(n + 1, two)] + r[k] * self.r[at(n + 1, one)];
                    }
                }
            }
        }
    }
}

/// The Cartesian density of the pair `(a, b)`: `d` (column-major
/// `nao × nao`) over the two shells' harmonics, `(ν, μ)` added to `(μ, ν)`
/// for two different ones, at `ia ncart_b + ib`.
pub(crate) fn cartesian_density(a: &Shell, b: &Shell, d: &[f64]) -> Vec<f64> {
    let n = d.len().isqrt();
    let (va, vb) = (&a.harmonics, &b.harmonics);
    let mut out = vec![0.0; va.ncart() * vb.ncart()];
    for ja in 0..va.nsph() {
        for jb in 0..vb.nsph() {
            let (mu, nu) = (a.offset + ja, b.offset + jb);
            let twin = if a.offset == b.offset {
                0.0
            } else {
                d[nu + n * mu]
            };
            let weight = d[mu + n * nu] + twin;
            for x in va.column(ja) {
                for y in vb.column(jb) {
                    out[x.index * vb.ncart() + y.index] += weight * x.c * y.c;
                }
            }
        }
    }
    out
}

/// `Σ_ab D_ab E^ab_tuv` of `pair` under the `derivatives`, `density` the
/// [`cartesian_density`] of its shells.
pub(crate) fn hermite_density(
    (a, b): (&Shell, &Shell),
    pair: &PrimitivePair,
    derivatives: ([usize; 3], [usize; 3]),
    density: &[f64],
    hermite: &[[usize; 3]],
) -> Vec<f64> {
    let mut out = vec![0.0; hermite.len()];
    let mut density = density.iter();
    for i in a.harmonics.powers() {
        for j in b.harmonics.powers() {
            let weight = density.next().copied().unwrap_or(0.0);
            pair.add_expansion((*i, *j), derivatives, weight, hermite, &mut out);
        }
    }
    out
}
