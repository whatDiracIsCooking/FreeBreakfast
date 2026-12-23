//! What a property operator's picture change needs beside its ordinary
//! integrals: the scalar small-component matrix
//!
//! ```text
//! (p·O p)(μ, ν) = sum_a <∂_a μ| O |∂_a ν>      a ∈ {x, y, z}
//! ```
//!
//! for two operators, over the spherical AOs:
//!
//! - **the dipole** ([`dipole`]), `O = (r - O)_c` about a given origin,
//!   three matrices;
//! - **the electric field gradient** at a point `C` ([`field_gradient`]),
//!   `O = ∂²/∂C_c ∂C_d 1/|r - C|`, the six components `xx, xy, xz, yy,
//!   yz, zz` ([`FIELD_GRADIENT_COMPONENTS`]), the full second derivative:
//!   its trace is `-4 pi δ(r - C)`, and the delta-function integral is
//!   returned beside it, so the traceless gradient is a subtraction the
//!   caller makes. The ordinary (large-component) `<μ| O |ν>` comes from
//!   the same pass, since `fb_integrals_host` does not carry it.
//!
//! With `p = -i∇`, `<μ| p·O p |ν> = <∇μ| O |∇ν>`: no factor of i and no
//! sign. The operator is `1/|r - C|` itself, with no charge and no sign
//! (`notes/pvp_property.md`).
//!
//! **The integral.** McMurchie-Davidson, as [`crate::pvp`]: each axis's
//! two-centre Hermite expansion is run one power past each shell and read
//! off as four tables, `E`, the bra's derivative `D`, the ket's `D'` and
//! both `D''` (`pvp`'s doc gives them); the scalar `p·O p` takes `D''` on
//! the derivative axis and `E` on the other two. Then
//!
//! - the dipole is overlap-type: on axis `c` the moment of a Hermite
//!   Gaussian, `∫ (x - O_x) Λ_t = sqrt(pi / p) (δ_t1 + (P - O)_x δ_t0)`,
//!   so a table's moment is `T_1 + (P - O)_x T_0`, the other axes `T_0`;
//! - the field gradient is `pvp`'s potential sum for one unit charge at
//!   `C` with two more Hermite powers on the operator's centre:
//!   `∂/∂C_x R_tuv(p, P - C) = -R_(t+1)uv`, so component `cd` reads
//!   `R_(tuv + e_c + e_d)`, the Hermite Coulomb integrals to order
//!   `la + lb + 4` (the small component's) per primitive pair.
//!
//! The delta-function integrals, `μ(C) ν(C)` and
//! `sum_a ∂_a μ(C) ∂_a ν(C)`, are the basis functions evaluated at `C`:
//! not the Hermite route, so the trace identity is a check of it.
//!
//! **The layout.** Each matrix is column-major `n × n`, `(μ, ν)` at
//! `μ + n ν`, `n = nao_sphe`; the whole matrix is computed, every shell
//! pair in both orders, so the symmetry in `μν` is a check
//! (`tests/pvp_property.rs`). One rayon task per bra shell, no pair
//! screened. Place the basis `primitive_normalized()`, as
//! `fb_integrals_host`'s V.
//!
//! **The Boys function** is `pvp`'s linked source, `src/pvp/boys.rs`,
//! compiled into this module by `#[path]`, as `pvp_gradient` does.

#[path = "pvp"]
mod sources {
    // `pvp`'s `mod boys` is private and `pvp.rs` is not this module's to
    // change: the same file compiled again, as `pvp_gradient` does.
    #[allow(clippy::duplicate_mod)]
    pub(super) mod boys;
}

use std::f64::consts::PI;

use contracts::debug_requires;
use fb_basis::{BasisSet, Shell, SolidHarmonics, to_spherical};
use fb_core::le;
use rayon::prelude::*;
use sources::boys::{MAX_ORDER, boys};

/// The highest angular momentum the pass takes: a pair of shells asks the
/// Boys function for order `la + lb + 4`.
pub const MAX_MOMENTUM: usize = (MAX_ORDER - 4) / 2;

/// The six field-gradient components `(c, d)`, `c <= d`, in the order
/// [`FieldGradient`]'s arrays hold them: xx, xy, xz, yy, yz, zz.
pub const FIELD_GRADIENT_COMPONENTS: [(usize, usize); 6] =
    [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

/// The field gradient at one point and its delta-function integrals, each
/// matrix column-major `n × n`, the arrays in
/// [`FIELD_GRADIENT_COMPONENTS`]' order.
#[derive(Clone, Debug)]
pub struct FieldGradient {
    /// `<μ| ∂_c ∂_d 1/|r - C| |ν>`.
    pub large: [Vec<f64>; 6],
    /// `sum_a <∂_a μ| ∂_c ∂_d 1/|r - C| |∂_a ν>`.
    pub small: [Vec<f64>; 6],
    /// `<μ| δ(r - C) |ν> = μ(C) ν(C)`: `large`'s trace is `-4 pi` times
    /// it.
    pub large_delta: Vec<f64>,
    /// `sum_a <∂_a μ| δ(r - C) |∂_a ν> = sum_a ∂_a μ(C) ∂_a ν(C)`:
    /// `small`'s trace is `-4 pi` times it.
    pub small_delta: Vec<f64>,
}

/// `p·r_c p = sum_a <∂_a μ| (r - origin)_c |∂_a ν>` of `basis`, `c` the
/// array's index (x, y, z), each column-major `n × n`: the scalar part of
/// libcint's `int1e_sprsp` (`notes/pvp_property.md`).
#[debug_requires(
    le!(highest_momentum(basis), MAX_MOMENTUM),
    "no shell is past MAX_MOMENTUM"
)]
#[must_use]
pub fn dipole(basis: &BasisSet, origin: [f64; 3]) -> [Vec<f64>; 3] {
    let all = assemble(basis, Operator::Dipole(origin));
    let mut it = all.into_iter();
    std::array::from_fn(|_| it.next().unwrap_or_default())
}

/// The field gradient `∂²/∂C_c ∂C_d 1/|r - at|` of `basis`, its ordinary
/// and small-component matrices and their delta-function integrals at
/// `at` ([`FieldGradient`]).
#[debug_requires(
    le!(highest_momentum(basis), MAX_MOMENTUM),
    "no shell is past MAX_MOMENTUM"
)]
#[must_use]
pub fn field_gradient(basis: &BasisSet, at: [f64; 3]) -> FieldGradient {
    let all = assemble(basis, Operator::FieldGradient(at));
    let mut it = all.into_iter();
    let small = std::array::from_fn(|_| it.next().unwrap_or_default());
    let large = std::array::from_fn(|_| it.next().unwrap_or_default());
    let (large_delta, small_delta) = delta(basis, at);
    FieldGradient {
        large,
        small,
        large_delta,
        small_delta,
    }
}

/// Which operator a pass builds.
#[derive(Clone, Copy)]
enum Operator {
    /// `p·r_c p` about the origin: three matrices.
    Dipole([f64; 3]),
    /// The field gradient at the point: the six small-component matrices,
    /// then the six large.
    FieldGradient([f64; 3]),
}

impl Operator {
    /// The number of matrices the pass writes.
    const fn count(self) -> usize {
        match self {
            Operator::Dipole(_) => 3,
            Operator::FieldGradient(_) => 12,
        }
    }
}

/// The highest angular momentum of `basis`'s shells, 0 for none.
fn highest_momentum(basis: &BasisSet) -> usize {
    basis
        .shells()
        .iter()
        .map(|s| s.angular_momentum() as usize)
        .max()
        .unwrap_or(0)
}

/// Every matrix of `op` over `basis`, column-major `n × n`.
fn assemble(basis: &BasisSet, op: Operator) -> Vec<Vec<f64>> {
    let n = basis.nao_sphe() as usize;
    let shells = basis.shells();
    let views = SolidHarmonics::through(basis);
    let rows: Vec<Vec<Vec<f64>>> = (0..shells.len())
        .into_par_iter()
        .map(|sa| bra_rows(basis, sa, &views, op))
        .collect();
    let mut out = vec![vec![0.0; n * n]; op.count()];
    for (sa, block) in rows.iter().enumerate() {
        let row0 = basis.ao_offset_sphe(sa as u32) as usize;
        for (matrix, rows) in out.iter_mut().zip(block) {
            for (ia, row) in rows.chunks_exact(n).enumerate() {
                for (nu, &value) in row.iter().enumerate() {
                    matrix[row0 + ia + n * nu] = value;
                }
            }
        }
    }
    out
}

/// Bra shell `sa`'s rows of `op`'s matrices: each `nsph_a × n`, row `ia`,
/// column `ν` at `ia n + ν`.
fn bra_rows(basis: &BasisSet, sa: usize, views: &[SolidHarmonics], op: Operator) -> Vec<Vec<f64>> {
    let n = basis.nao_sphe() as usize;
    let shells = basis.shells();
    let a = &shells[sa];
    let la = a.angular_momentum() as usize;
    let nsa = 2 * la + 1;
    let mut rows = vec![vec![0.0; nsa * n]; op.count()];
    let mut pair = PairScratch::new(highest_momentum(basis), op.count());
    for (sb, b) in shells.iter().enumerate() {
        let lb = b.angular_momentum() as usize;
        let col0 = basis.ao_offset_sphe(sb as u32) as usize;
        let cartesian = pair.shell_pair(a, b, &views[la], &views[lb], op);
        let size = views[la].ncart() * views[lb].ncart();
        for (rows, block) in rows.iter_mut().zip(cartesian) {
            let spherical = to_spherical(&block[..size], &views[la], &views[lb]);
            let nsb = 2 * lb + 1;
            for ia in 0..nsa {
                rows[ia * n + col0..ia * n + col0 + nsb]
                    .copy_from_slice(&spherical[ia * nsb..(ia + 1) * nsb]);
            }
        }
    }
    rows
}

/// What one shell pair is built in, sized for the basis's largest
/// momentum.
struct PairScratch {
    /// Each axis's Hermite expansion, run one power past each shell.
    e: [Vec<f64>; 3],
    /// Each axis's four tables, `E`, `D`, `D'` and `D''`, at
    /// `kind * stride + (i (lb + 1) + j) d + t` (`pvp`'s layout).
    tables: [Vec<f64>; 3],
    /// One point's `R^n_tuv` at `((n d + t) d + u) d + v`.
    r: Vec<f64>,
    /// The Boys values of one separation.
    f: Vec<f64>,
    /// The contracted Cartesian blocks, `ncart_a × ncart_b` at
    /// `ia ncart_b + ib`.
    cartesian: Vec<Vec<f64>>,
}

impl PairScratch {
    /// Scratch for shells up to momentum `l_max`, `count` blocks.
    fn new(l_max: usize, count: usize) -> PairScratch {
        let side = l_max + 2;
        let d = 2 * l_max + 3;
        let dr = 2 * l_max + 5;
        let ncart = (l_max + 1) * (l_max + 2) / 2;
        PairScratch {
            e: std::array::from_fn(|_| vec![0.0; side * side * d]),
            tables: std::array::from_fn(|_| vec![0.0; 4 * side * side * d]),
            r: vec![0.0; dr * dr * dr * dr],
            f: vec![0.0; dr],
            cartesian: vec![vec![0.0; ncart * ncart]; count],
        }
    }

    /// The contracted Cartesian blocks of `op` for shells `a`, `b`, each
    /// `ncart_a × ncart_b` at `ia ncart_b + ib`, the first
    /// `ncart_a ncart_b` values of each vector.
    fn shell_pair(
        &mut self,
        a: &Shell,
        b: &Shell,
        va: &SolidHarmonics,
        vb: &SolidHarmonics,
        op: Operator,
    ) -> &[Vec<f64>] {
        let (la, lb) = (va.l(), vb.l());
        let (nca, ncb) = (va.ncart(), vb.ncart());
        let at_a = point(a);
        let at_b = point(b);
        let r2 = norm2(sub(at_a, at_b));
        // The tables' strides: j by lb + 1, t by d, a kind by `stride`.
        let d = la + lb + 3;
        let db = lb + 1;
        let stride = (la + 1) * db * d;
        // The Hermite Coulomb side: order la + lb + 4.
        let order = la + lb + 4;
        let dr = order + 1;
        for block in &mut self.cartesian {
            block[..nca * ncb].fill(0.0);
        }
        for pa in a.primitives() {
            for pb in b.primitives() {
                let (alpha, beta) = (pa.exponent, pb.exponent);
                let p = alpha + beta;
                let at = [0, 1, 2].map(|k| (alpha * at_a[k] + beta * at_b[k]) / p);
                let scale = pa.coefficient * pb.coefficient * (-alpha * beta / p * r2).exp();
                for k in 0..3 {
                    let e = &mut self.e[k];
                    hermite_expansion(la + 1, lb + 1, p, at[k] - at_a[k], at[k] - at_b[k], e);
                    derivative_tables(la, lb, alpha, beta, e, &mut self.tables[k]);
                }
                let tables = &self.tables;
                // Axis k's table of `kind` at the pair's offset `off[k]`.
                let table = |k: usize, kind: usize, off: usize| &tables[k][kind * stride + off..];
                match op {
                    Operator::Dipole(origin) => {
                        let weight = scale * (PI / p).powf(1.5);
                        let po = sub(at, origin);
                        for (ia, &pi) in va.powers().iter().enumerate() {
                            for (ib, &pj) in vb.powers().iter().enumerate() {
                                let off = [0, 1, 2].map(|k| (pi[k] * db + pj[k]) * d);
                                for c in 0..3 {
                                    let mut sum = 0.0;
                                    for a in 0..3 {
                                        let mut prod = 1.0;
                                        for k in 0..3 {
                                            let t = table(k, if k == a { 3 } else { 0 }, off[k]);
                                            prod *= if k == c {
                                                po[k].mul_add(t[0], t[1])
                                            } else {
                                                t[0]
                                            };
                                        }
                                        sum += prod;
                                    }
                                    let to = &mut self.cartesian[c][ia * ncb + ib];
                                    *to = weight.mul_add(sum, *to);
                                }
                            }
                        }
                    }
                    Operator::FieldGradient(probe) => {
                        let weight = scale * 2.0 * PI / p;
                        hermite_coulomb(&mut self.r, &mut self.f, order, p, sub(at, probe));
                        let r = &self.r;
                        let rt = |t: usize, u: usize, v: usize| r[(t * dr + u) * dr + v];
                        for (ia, &pi) in va.powers().iter().enumerate() {
                            for (ib, &pj) in vb.powers().iter().enumerate() {
                                let off = [0, 1, 2].map(|k| (pi[k] * db + pj[k]) * d);
                                let top = [0, 1, 2].map(|k| pi[k] + pj[k]);
                                // Kind 0 on every axis (large), then D'' on
                                // axis a (small, a = 0..3).
                                for (slot, kinds) in [
                                    (1, [0, 0, 0]),
                                    (0, [3, 0, 0]),
                                    (0, [0, 3, 0]),
                                    (0, [0, 0, 3]),
                                ] {
                                    let reach = kinds.map(|k| if k == 3 { 2 } else { 0 });
                                    let ex = &table(0, kinds[0], off[0])[..=top[0] + reach[0]];
                                    let ey = &table(1, kinds[1], off[1])[..=top[1] + reach[1]];
                                    let ez = &table(2, kinds[2], off[2])[..=top[2] + reach[2]];
                                    for (m, &(c, dd)) in
                                        FIELD_GRADIENT_COMPONENTS.iter().enumerate()
                                    {
                                        let mut shift = [0usize; 3];
                                        shift[c] += 1;
                                        shift[dd] += 1;
                                        let mut sum = 0.0;
                                        for (t, &wx) in ex.iter().enumerate() {
                                            for (u, &wy) in ey.iter().enumerate() {
                                                let wxy = wx * wy;
                                                for (v, &wz) in ez.iter().enumerate() {
                                                    sum = (wxy * wz).mul_add(
                                                        rt(
                                                            t + shift[0],
                                                            u + shift[1],
                                                            v + shift[2],
                                                        ),
                                                        sum,
                                                    );
                                                }
                                            }
                                        }
                                        let to = &mut self.cartesian[6 * slot + m][ia * ncb + ib];
                                        *to = weight.mul_add(sum, *to);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        &self.cartesian
    }
}

/// The delta-function integrals at `at`: `μ(C) ν(C)` and
/// `sum_a ∂_a μ(C) ∂_a ν(C)`, each column-major `n × n`.
fn delta(basis: &BasisSet, at: [f64; 3]) -> (Vec<f64>, Vec<f64>) {
    let n = basis.nao_sphe() as usize;
    let views = SolidHarmonics::through(basis);
    let values: Vec<[Vec<f64>; 4]> = basis
        .shells()
        .iter()
        .map(|s| cartesian_at(s, &views[s.angular_momentum() as usize], at))
        .collect();
    let (mut large, mut small) = (vec![0.0; n * n], vec![0.0; n * n]);
    for (sa, a) in values.iter().enumerate() {
        let va = &views[basis.shells()[sa].angular_momentum() as usize];
        let row0 = basis.ao_offset_sphe(sa as u32) as usize;
        for (sb, b) in values.iter().enumerate() {
            let vb = &views[basis.shells()[sb].angular_momentum() as usize];
            let col0 = basis.ao_offset_sphe(sb as u32) as usize;
            let (nca, ncb) = (va.ncart(), vb.ncart());
            let outer = |f: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
                let block: Vec<f64> = (0..nca * ncb).map(|k| f(k / ncb, k % ncb)).collect();
                to_spherical(&block, va, vb)
            };
            let l = outer(&|i, j| a[0][i] * b[0][j]);
            let s = outer(&|i, j| (1..4).map(|k| a[k][i] * b[k][j]).sum());
            let (nsa, nsb) = (va.nsph(), vb.nsph());
            for ia in 0..nsa {
                for ib in 0..nsb {
                    let to = row0 + ia + n * (col0 + ib);
                    large[to] = l[ia * nsb + ib];
                    small[to] = s[ia * nsb + ib];
                }
            }
        }
    }
    (large, small)
}

/// The contracted Cartesian functions of `shell` at `at`, their values and
/// their x, y and z derivatives, each `ncart` long in `view`'s order.
fn cartesian_at(shell: &Shell, view: &SolidHarmonics, at: [f64; 3]) -> [Vec<f64>; 4] {
    let r = sub(at, point(shell));
    let r2 = norm2(r);
    let nc = view.ncart();
    let mut out: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; nc]);
    // x^i, 0 for a negative power (a derivative's lowered term).
    let pow = |x: f64, i: isize| if i < 0 { 0.0 } else { x.powi(i as i32) };
    for prim in shell.primitives() {
        let g = prim.coefficient * (-prim.exponent * r2).exp();
        let two_a = 2.0 * prim.exponent;
        for (ic, &powers) in view.powers().iter().enumerate() {
            let q = powers.map(|i| i as isize);
            let plain = [0, 1, 2].map(|k| pow(r[k], q[k]));
            let derivative =
                [0, 1, 2].map(|k| q[k] as f64 * pow(r[k], q[k] - 1) - two_a * pow(r[k], q[k] + 1));
            out[0][ic] += g * plain[0] * plain[1] * plain[2];
            for k in 0..3 {
                let mut term = derivative[k];
                for (m, &value) in plain.iter().enumerate() {
                    if m != k {
                        term *= value;
                    }
                }
                out[1 + k][ic] += g * term;
            }
        }
    }
    out
}

/// A shell's center as an array.
fn point(shell: &Shell) -> [f64; 3] {
    let c = shell.center();
    [c.x, c.y, c.z]
}

/// The squared length of `r`.
fn norm2(r: [f64; 3]) -> f64 {
    r[0] * r[0] + r[1] * r[1] + r[2] * r[2]
}

/// `a - b`.
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// The Hermite Coulomb integrals `R^n_tuv`, `n + t + u + v <= l`, at
/// exponent `p` over `r = P - C`, into `out` at side `l + 1`
/// (`pvp`'s `hermite_coulomb`, `f` the Boys scratch).
fn hermite_coulomb(out: &mut [f64], f: &mut [f64], l: usize, p: f64, r: [f64; 3]) {
    let d = l + 1;
    boys(p * norm2(r), &mut f[..=l]);
    let mut power = 1.0;
    for n in 0..=l {
        out[n * d * d * d] = power * f[n];
        power *= -2.0 * p;
    }
    let at = |n: usize, t: usize, u: usize, v: usize| ((n * d + t) * d + u) * d + v;
    let stride = d * d * d;
    for order in 1..=l {
        for t in 0..=order {
            for u in 0..=order - t {
                let v = order - t - u;
                let (x, count, one, two) = if t > 0 {
                    (r[0], t - 1, at(1, t - 1, u, v), at(1, t.max(2) - 2, u, v))
                } else if u > 0 {
                    (r[1], u - 1, at(1, t, u - 1, v), at(1, t, u.max(2) - 2, v))
                } else {
                    (r[2], v - 1, at(1, t, u, v - 1), at(1, t, u, v.max(2) - 2))
                };
                let here = at(0, t, u, v);
                let factor = count as f64;
                for n in 0..=l - order {
                    let offset = n * stride;
                    out[here + offset] = factor.mul_add(out[two + offset], x * out[one + offset]);
                }
            }
        }
    }
}

/// The two-center Hermite expansion of one axis, `E^(ij)_t`, `i <= la`,
/// `j <= lb`, `t <= i + j`, into `e` at `(i (lb + 1) + j) d + t`,
/// `d = la + lb + 1` (`pvp`'s).
fn hermite_expansion(la: usize, lb: usize, p: f64, pa: f64, pb: f64, e: &mut [f64]) {
    let d = la + lb + 1;
    let db = lb + 1;
    let half = 0.5 / p;
    let e = &mut e[..(la + 1) * db * d];
    e.fill(0.0);
    e[0] = 1.0;
    let step = |e: &mut [f64], from: usize, to: usize, top: usize, x: f64| {
        for t in 0..=top + 1 {
            let below = if t > 0 { e[from + t - 1] } else { 0.0 };
            let above = if t < top { e[from + t + 1] } else { 0.0 };
            e[to + t] = half.mul_add(below, x.mul_add(e[from + t], (t + 1) as f64 * above));
        }
    };
    for i in 0..la {
        step(e, i * db * d, (i + 1) * db * d, i, pa);
    }
    for i in 0..=la {
        for j in 0..lb {
            step(e, (i * db + j) * d, (i * db + j + 1) * d, i + j, pb);
        }
    }
}

/// One axis's `E`, `D`, `D'` and `D''` for `i <= la`, `j <= lb`, from `e`,
/// the expansion to `la + 1`, `lb + 1` (`d = la + lb + 3`), into `tables`
/// at `kind * stride + (i (lb + 1) + j) d + t`,
/// `stride = (la + 1)(lb + 1) d` (`pvp`'s `derivative_tables`).
fn derivative_tables(la: usize, lb: usize, a: f64, b: f64, e: &[f64], tables: &mut [f64]) {
    let d = la + lb + 3;
    let (de, db) = (lb + 2, lb + 1);
    let stride = (la + 1) * db * d;
    let at = |i: usize, j: usize| (i * de + j) * d;
    let (two_a, two_b) = (2.0 * a, 2.0 * b);
    for i in 0..=la {
        for j in 0..=lb {
            let to = (i * db + j) * d;
            let (fi, fj) = (i as f64, j as f64);
            for t in 0..d {
                // E^(i±1, j±1)_t, a lowered index past zero reading zero.
                let get = |i: Option<usize>, j: Option<usize>| match (i, j) {
                    (Some(i), Some(j)) => e[at(i, j) + t],
                    _ => 0.0,
                };
                let (down_i, down_j) = (i.checked_sub(1), j.checked_sub(1));
                let (up_i, up_j) = (Some(i + 1), Some(j + 1));
                let here = get(Some(i), Some(j));
                let bra = fi * get(down_i, Some(j)) - two_a * get(up_i, Some(j));
                let ket = fj * get(Some(i), down_j) - two_b * get(Some(i), up_j);
                let both = fi * fj * get(down_i, down_j)
                    - two_b * fi * get(down_i, up_j)
                    - two_a * fj * get(up_i, down_j)
                    + two_a * two_b * get(up_i, up_j);
                tables[to + t] = here;
                tables[stride + to + t] = bra;
                tables[2 * stride + to + t] = ket;
                tables[3 * stride + to + t] = both;
            }
        }
    }
}
