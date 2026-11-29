//! S, T and V of a basis in one pass on the host: an experiment.
//!
//! `fb-integrals-host` builds the overlap S and the kinetic energy T
//! directly in the solid harmonics (Hobson's theorem), one rayon task per
//! center, and the nuclear attraction V by McMurchie-Davidson, one task per
//! pair of centers. Here V's loop builds all three. Its two-center Hermite
//! expansion `E^(ij)_t` of a primitive pair already holds the pair's
//! Cartesian overlap, per axis `s_ij = E^(ij)_0 sqrt(pi / p) exp(-mu X²)`,
//! and run two orders further in the ket, the kinetic energy,
//! `t_ij = b (2j + 1) s_ij - 2 b² s_i(j+2) - j (j - 1) s_i(j-2) / 2`. So
//! each primitive pair's `E` serves V, S and T; the three contracted
//! Cartesian blocks are turned spherical the same way, through the harmonic
//! blocks' nonzeros, before they are written.
//!
//! V's arithmetic is `fb_integrals_host::v_potential_en`'s operation for
//! operation, so its V is that crate's bit for bit. S and T are screened by
//! the host T's bound, `mu |A - B|² >= 40 + 4 (la + lb + 2)`, and V by its
//! own; a primitive pair either keeps is expanded once.
//!
//! Everything down to `shell_pairs` is copied from
//! `rust/integrals/host/src/v_potential_en.rs`; the Boys function is that
//! crate's source, linked into `src/`.

#![forbid(unsafe_code)]

mod boys;

use std::f64::consts::PI;

use boys::{MAX_ORDER, boys};
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::primitives::lower_index;
pub use fb_integrals_host::v_potential_en::{PointCharge, point_charges};
use rayon::prelude::*;

/// The squared length of `r`.
fn norm2(r: [f64; 3]) -> f64 {
    r[0] * r[0] + r[1] * r[1] + r[2] * r[2]
}

/// `a - b`.
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// The harmonics of every momentum `basis` holds, by `l`.
///
/// # Panics
///
/// If a shell pair would ask the Boys function past
/// [`MAX_ORDER`].
fn views(basis: &BasisSet) -> Vec<SolidHarmonics> {
    let views = SolidHarmonics::through(basis);
    let l_max = views.len() - 1;
    assert!(
        2 * l_max <= MAX_ORDER,
        "l = {l_max} is past the Boys tables' {MAX_ORDER} / 2"
    );
    views
}

/// Whether a pair of Gaussians of total momentum `order`, `r2` apart
/// squared, is negligible: `mu r²` at least `40 + 4 order + ln(max(1,
/// scale))`, `scale = sum |Z| * 2 pi / p * |c_a c_b|` the most the Coulomb
/// factor and the coefficients can raise the pair above its overlap's
/// `exp(-mu r²)`.
///
/// Taken at a shell pair's smallest exponents, it holds for every pair of
/// its primitives: a larger exponent raises `mu` and `p` both. The margin
/// `4 order` is the overlap's, for the polynomial the momenta put in front
/// of `exp(-mu r²)`; `negligible_pairs_are_below_1e_15` checks through i.
fn is_negligible(mu: f64, r2: f64, order: usize, scale: f64) -> bool {
    mu * r2 >= 40.0 + 4.0 * order as f64 + scale.max(1.0).ln()
}

/// One shell as the integral loops read it, the pair-independent factors
/// computed once.
struct ShellData {
    /// The angular momentum.
    l: usize,
    /// The center, in bohr.
    center: [f64; 3],
    /// The shell's first spherical function.
    row0: usize,
    /// Each primitive's exponent and coefficient.
    primitives: Vec<(f64, f64)>,
    /// Each primitive's exponent's place in its [`Center`]'s distinct
    /// exponents; set by [`centers`].
    places: Vec<usize>,
    /// The smallest exponent.
    min_exponent: f64,
    /// The largest `|c|`.
    max_coefficient: f64,
}

impl ShellData {
    /// Shell `index` of `basis`.
    fn new(basis: &BasisSet, index: usize) -> ShellData {
        let shell = &basis.shells()[index];
        let c = shell.center();
        let primitives: Vec<(f64, f64)> = shell
            .primitives()
            .iter()
            .map(|p| (p.exponent, p.coefficient))
            .collect();
        ShellData {
            l: shell.angular_momentum() as usize,
            center: [c.x, c.y, c.z],
            row0: basis.ao_offset_sphe(index as u32) as usize,
            min_exponent: primitives.iter().fold(f64::INFINITY, |m, p| m.min(p.0)),
            max_coefficient: primitives.iter().fold(0.0, |m, p| m.max(p.1.abs())),
            places: Vec::new(),
            primitives,
        }
    }

    /// The spherical function count.
    fn nsph(&self) -> usize {
        2 * self.l + 1
    }
}

/// Whether a pair of shells is negligible: `is_negligible` at their
/// smallest exponents and largest coefficients.
fn pair_is_negligible(a: &ShellData, b: &ShellData, r2: f64, charge_sum: f64) -> bool {
    let p = a.min_exponent + b.min_exponent;
    let mu = a.min_exponent * b.min_exponent / p;
    let scale = charge_sum * 2.0 * PI / p * a.max_coefficient * b.max_coefficient;
    is_negligible(mu, r2, a.l + b.l, scale)
}

/// `sum |Z|` over `charges`.
fn charge_sum(charges: &[PointCharge]) -> f64 {
    charges.iter().map(|c| c.charge.abs()).sum()
}

/// A run of consecutive shells on one center, an atom's: its shells, its
/// distinct exponents and where it sits.
struct Center {
    /// The shells.
    shells: std::ops::Range<usize>,
    /// The exponents its shells hold, each once (equal to the bit).
    exponents: Vec<f64>,
    /// The position, in bohr.
    at: [f64; 3],
}

/// The shells of `data` grouped into [`Center`]s, in order, each shell's
/// [`ShellData::places`] set to its center's exponents.
fn centers(data: &mut [ShellData]) -> Vec<Center> {
    let mut out: Vec<Center> = Vec::new();
    for (index, shell) in data.iter_mut().enumerate() {
        let at = shell.center;
        match out.last_mut() {
            Some(last) if last.at == at => last.shells.end = index + 1,
            _ => out.push(Center {
                shells: index..index + 1,
                exponents: Vec::new(),
                at,
            }),
        }
        let center = out.last_mut().expect("just pushed");
        shell.places = shell
            .primitives
            .iter()
            .map(|&(a, _)| {
                center
                    .exponents
                    .iter()
                    .position(|&e| e.to_bits() == a.to_bits())
                    .unwrap_or_else(|| {
                        center.exponents.push(a);
                        center.exponents.len() - 1
                    })
            })
            .collect();
    }
    out
}

/// Whether the Boys function's `exp(-x)` is nothing beside what is kept, at
/// `x = p |P - C|²` and highest order `l`: `df_metric`'s far-field bound,
/// where the dropped term is under 1e-17 of `F_n` for every order to 20.
fn is_far(x: f64, l: usize) -> bool {
    x >= 40.0 + 4.0 * l as f64
}

/// The Hermite Coulomb integrals `R^n_tuv` of total order up to `l` at
/// exponent `p` over the separation `r = P - C`, built from
/// `R^n_000 = (-2p)^n F_n(p r²)` by
/// `R^n_(t+1)uv = t R^(n+1)_(t-1)uv + x R^(n+1)_tuv` and its `y` and `z`
/// twins.
///
/// The table's side is the last fill's `l + 1`, not the largest it can
/// hold, so a low-order pair stays in a few cache lines.
struct HermiteCoulomb {
    /// The side of the last fill, its `l + 1`.
    d: usize,
    /// `R^n_tuv` at `((n * d + t) * d + u) * d + v`.
    r: Vec<f64>,
    /// The Boys values of one separation.
    f: Vec<f64>,
}

impl HermiteCoulomb {
    /// A table that holds every order up to `l`.
    fn new(l: usize) -> HermiteCoulomb {
        let d = l + 1;
        HermiteCoulomb {
            d,
            r: vec![0.0; d * d * d * d],
            f: vec![0.0; d],
        }
    }

    /// Fill `R^n_tuv` for `n + t + u + v <= l`, `l` at most the table's.
    ///
    /// A far separation ([`is_far`]) takes the seeds in closed form, with
    /// no Boys function: there `F_n(x) = (2n-1)!! / (2x)^n sqrt(pi / x) / 2`,
    /// so `R^n_000 = sqrt(pi / p) / 2 * (-1)^n (2n-1)!! / r^(2n+1)`.
    fn fill(&mut self, l: usize, p: f64, r: [f64; 3]) {
        let d = l + 1;
        self.d = d;
        let r2 = norm2(r);
        if is_far(p * r2, l) {
            let inverse = 1.0 / r2;
            let mut value = 0.5 * (PI / p).sqrt() * inverse.sqrt();
            for n in 0..=l {
                self.r[n * d * d * d] = value;
                value *= -((2 * n + 1) as f64) * inverse;
            }
        } else {
            boys(p * r2, &mut self.f[..=l]);
            let mut power = 1.0;
            for n in 0..=l {
                self.r[n * d * d * d] = power * self.f[n];
                power *= -2.0 * p;
            }
        }
        let at = |n: usize, t: usize, u: usize, v: usize| ((n * d + t) * d + u) * d + v;
        let stride = d * d * d;
        for order in 1..=l {
            for t in 0..=order {
                for u in 0..=order - t {
                    let v = order - t - u;
                    // Lower the first index that is not zero: `one` below
                    // it, and `two` below it when there is one.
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
                        self.r[here + offset] =
                            factor.mul_add(self.r[two + offset], x * self.r[one + offset]);
                    }
                }
            }
        }
    }

    /// `R^0_tuv`.
    fn get(&self, t: usize, u: usize, v: usize) -> f64 {
        self.r[(t * self.d + u) * self.d + v]
    }
}

/// The two-center Hermite expansion of one axis, `E^(ij)_t` of
/// `x_A^i x_B^j exp(-a x_A² - b x_B²) = exp(-mu X²) sum_t E^(ij)_t Λ_t`,
/// `i <= la`, `j <= lb`, `t <= i + j`, into `e` at
/// `(i * (lb + 1) + j) * d + t`, `d = la + lb + 1`: `E^(00)_0 = 1`, and
/// `E^(i+1,j)_t = E^(ij)_(t-1) / (2p) + X_PA E^(ij)_t + (t+1) E^(ij)_(t+1)`
/// and its `j` twin with `X_PB`.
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

/// One distinct primitive pair of a pair of centers, its exponent pair
/// `(a, b)`: what every shell pair holding it shares.
#[derive(Clone, Copy, Default)]
struct PrimitivePair {
    /// Whether a kept shell pair asks for it, for V or for S and T.
    used: bool,
    /// The highest `la + lb` a shell pair asks V of it, or `None` if none
    /// does.
    order: Option<usize>,
    /// `p = a + b`.
    p: f64,
    /// `P`, in bohr.
    at: [f64; 3],
    /// `2 pi / p exp(-mu |A - B|²)`.
    prefactor: f64,
    /// Where its `W` starts in [`Scratch::w`]; its side is `order + 1`.
    offset: usize,
}

/// What one pair of centers is built in, one per rayon job, sized for the
/// basis's largest momentum except the shared tables, which grow.
struct Scratch {
    /// The three axes' Hermite expansions, the ket two orders past its
    /// momentum: each `(l_max + 1) (l_max + 3) (2 l_max + 3)`.
    e: [Vec<f64>; 3],
    /// The three axes' kinetic integrals, each `(l_max + 1)²`.
    kinetic: [Vec<f64>; 3],
    /// One nucleus's Hermite Coulomb integrals.
    table: HermiteCoulomb,
    /// The pair of centers' distinct primitive pairs, `a`'s place by `b`'s.
    pairs: Vec<PrimitivePair>,
    /// Every distinct primitive pair's `W_tuv = -sum_C Z_C R_tuv`,
    /// `t + u + v <= order`, at `offset + (t * d + u) * d + v`,
    /// `d = order + 1`.
    w: Vec<f64>,
    /// V's contracted Cartesian block, `ncart_a` rows by `ncart_b` columns.
    cartesian: Vec<f64>,
    /// S's.
    cartesian_s: Vec<f64>,
    /// T's.
    cartesian_t: Vec<f64>,
}

impl Scratch {
    /// Scratch for shells up to momentum `l_max`.
    fn new(l_max: usize) -> Scratch {
        let side = l_max + 1;
        let ncart = side * (side + 1) / 2;
        let axis = || vec![0.0; side * (l_max + 3) * (2 * l_max + 3)];
        let kinetic = || vec![0.0; side * side];
        Scratch {
            e: [axis(), axis(), axis()],
            kinetic: [kinetic(), kinetic(), kinetic()],
            table: HermiteCoulomb::new(2 * l_max),
            pairs: Vec::new(),
            w: Vec::new(),
            cartesian: vec![0.0; ncart * ncart],
            cartesian_s: vec![0.0; ncart * ncart],
            cartesian_t: vec![0.0; ncart * ncart],
        }
    }
}

/// The shell pairs of centers `ca >= cb` in the order [`one_electron`]
/// lays out their blocks: `a` over `ca`'s shells, `b` over `cb`'s, and of a
/// center with itself only `b <= a`.
fn shell_pairs(centers: &[Center], ca: usize, cb: usize) -> impl Iterator<Item = (usize, usize)> {
    let (a_shells, b_shells) = (centers[ca].shells.clone(), centers[cb].shells.clone());
    a_shells.flat_map(move |sa| {
        let last = if ca == cb { sa + 1 } else { b_shells.end };
        (b_shells.start..last).map(move |sb| (sa, sb))
    })
}

/// Whether a primitive pair is negligible for S and T: the host T's bound,
/// `mu r²` at least `40 + 4 (order + 2)`, which is past the host S's.
fn st_is_negligible(mu: f64, r2: f64, order: usize) -> bool {
    mu * r2 >= 40.0 + 4.0 * (order + 2) as f64
}

/// Whether a pair of shells is negligible for S and T: `st_is_negligible`
/// at their smallest exponents.
fn st_pair_is_negligible(a: &ShellData, b: &ShellData, r2: f64) -> bool {
    let mu = a.min_exponent * b.min_exponent / (a.min_exponent + b.min_exponent);
    st_is_negligible(mu, r2, a.l + b.l)
}

/// `cartesian`, `ncart_a` rows by `ncart_b` columns, through the two
/// harmonics' nonzeros into the spherical `block`, `nsph_a` by `nsph_b`.
fn to_spherical(cartesian: &[f64], va: &SolidHarmonics, vb: &SolidHarmonics, block: &mut [f64]) {
    let (nsb, ncb) = (vb.nsph(), vb.ncart());
    for (ia, row) in block.chunks_exact_mut(nsb).enumerate() {
        let column_a = va.column(ia);
        for (jb, value) in row.iter_mut().enumerate() {
            let mut sum = 0.0;
            for ta in column_a {
                let mut inner = 0.0;
                for tb in vb.column(jb) {
                    inner = tb.c.mul_add(cartesian[ta.index * ncb + tb.index], inner);
                }
                sum = ta.c.mul_add(inner, sum);
            }
            *value = sum;
        }
    }
}

/// Every spherical block of the shell pairs of centers `ca >= cb`, in
/// [`shell_pairs`]' order, three per shell pair one after another, V then
/// S then T, `nsph_a × nsph_b` each at `ia * nsph_b + ib`; a negligible
/// pair's block is zero.
///
/// V's three passes (which distinct primitive pairs, each one's `W`, the
/// blocks), with S and T read off each primitive pair's `E` in the third.
#[allow(clippy::too_many_arguments)]
fn center_pair(
    data: &[ShellData],
    views: &[SolidHarmonics],
    centers: &[Center],
    ca: usize,
    cb: usize,
    charges: &[PointCharge],
    charge_sum: f64,
    scratch: &mut Scratch,
) -> Vec<f64> {
    let Scratch {
        e,
        kinetic,
        table,
        pairs,
        w,
        cartesian,
        cartesian_s,
        cartesian_t,
    } = scratch;
    let (center_a, center_b) = (&centers[ca], &centers[cb]);
    let (at_a, at_b) = (center_a.at, center_b.at);
    let r2 = norm2(sub(at_a, at_b));
    let nb = center_b.exponents.len();
    pairs.clear();
    pairs.resize(center_a.exponents.len() * nb, PrimitivePair::default());

    // Which primitive pairs the kept shell pairs ask for: V to what order,
    // S and T at all.
    for (sa, sb) in shell_pairs(centers, ca, cb) {
        let (a, b) = (&data[sa], &data[sb]);
        let keep_v = !pair_is_negligible(a, b, r2, charge_sum);
        let keep_st = !st_pair_is_negligible(a, b, r2);
        if !keep_v && !keep_st {
            continue;
        }
        let order = a.l + b.l;
        for (&(ax, c_a), &place_a) in a.primitives.iter().zip(&a.places) {
            for (&(bx, c_b), &place_b) in b.primitives.iter().zip(&b.places) {
                let p = ax + bx;
                let mu = ax * bx / p;
                let pair = &mut pairs[place_a * nb + place_b];
                let scale = charge_sum * 2.0 * PI / p * (c_a * c_b).abs();
                if keep_v && !is_negligible(mu, r2, order, scale) {
                    pair.order = Some(pair.order.map_or(order, |o| o.max(order)));
                    pair.used = true;
                }
                if keep_st && !st_is_negligible(mu, r2, order) {
                    pair.used = true;
                }
            }
        }
    }

    // Each one's center and prefactor, and for V its W, every nucleus
    // summed in.
    w.clear();
    for (place, pair) in pairs.iter_mut().enumerate() {
        if !pair.used {
            continue;
        }
        let (ax, bx) = (
            center_a.exponents[place / nb],
            center_b.exponents[place % nb],
        );
        let p = ax + bx;
        pair.p = p;
        pair.at = [0, 1, 2].map(|k| (ax * at_a[k] + bx * at_b[k]) / p);
        pair.prefactor = 2.0 * PI / p * (-ax * bx / p * r2).exp();
        let Some(order) = pair.order else { continue };
        pair.offset = w.len();
        let d = order + 1;
        w.resize(w.len() + d * d * d, 0.0);
        let w = &mut w[pair.offset..];
        for charge in charges {
            table.fill(order, p, sub(pair.at, charge.position));
            let z = -charge.charge;
            for t in 0..=order {
                for u in 0..=order - t {
                    let row = (t * d + u) * d;
                    for v in 0..=order - t - u {
                        w[row + v] = z.mul_add(table.get(t, u, v), w[row + v]);
                    }
                }
            }
        }
    }

    // The blocks.
    let mut out = Vec::new();
    for (sa, sb) in shell_pairs(centers, ca, cb) {
        let (a, b) = (&data[sa], &data[sb]);
        let (va, vb) = (&views[a.l], &views[b.l]);
        let size = va.nsph() * vb.nsph();
        let start = out.len();
        out.resize(start + 3 * size, 0.0);
        let keep_v = !pair_is_negligible(a, b, r2, charge_sum);
        let keep_st = !st_pair_is_negligible(a, b, r2);
        if !keep_v && !keep_st {
            continue;
        }
        let order = a.l + b.l;
        // E runs to `lb + 2` in the ket, for T.
        let db = b.l + 3;
        let de = order + 3;
        let dk = b.l + 1;
        let (nca, ncb) = (va.ncart(), vb.ncart());
        let cartesian = &mut cartesian[..nca * ncb];
        let cartesian_s = &mut cartesian_s[..nca * ncb];
        let cartesian_t = &mut cartesian_t[..nca * ncb];
        cartesian.fill(0.0);
        cartesian_s.fill(0.0);
        cartesian_t.fill(0.0);
        for (&(ax, c_a), &place_a) in a.primitives.iter().zip(&a.places) {
            for (&(bx, c_b), &place_b) in b.primitives.iter().zip(&b.places) {
                let p = ax + bx;
                let mu = ax * bx / p;
                let coefficient = c_a * c_b;
                let scale = charge_sum * 2.0 * PI / p * coefficient.abs();
                let v_here = keep_v && !is_negligible(mu, r2, order, scale);
                let st_here = keep_st && !st_is_negligible(mu, r2, order);
                if !v_here && !st_here {
                    continue;
                }
                let pair = &pairs[place_a * nb + place_b];
                let weight = coefficient * pair.prefactor;
                if v_here && order == 0 {
                    cartesian[0] = weight.mul_add(w[pair.offset], cartesian[0]);
                    if !st_here {
                        continue;
                    }
                }
                for (k, axis) in e.iter_mut().enumerate() {
                    let (pa, pb) = (pair.at[k] - at_a[k], pair.at[k] - at_b[k]);
                    hermite_expansion(a.l, b.l + 2, p, pa, pb, axis);
                }
                let [ex, ey, ez] = &*e;
                if v_here && order > 0 {
                    let side = pair.order.expect("asked for above") + 1;
                    let w = &w[pair.offset..pair.offset + side * side * side];
                    for (ia, &[i, j, k]) in va.powers().iter().enumerate() {
                        for (ib, &[l, m, n]) in vb.powers().iter().enumerate() {
                            let (x, y, z) =
                                ((i * db + l) * de, (j * db + m) * de, (k * db + n) * de);
                            let mut sum = 0.0;
                            for t in 0..=i + l {
                                let wx = ex[x + t];
                                for u in 0..=j + m {
                                    let wxy = wx * ey[y + u];
                                    let row = (t * side + u) * side;
                                    for v in 0..=k + n {
                                        sum = (wxy * ez[z + v]).mul_add(w[row + v], sum);
                                    }
                                }
                            }
                            let to = &mut cartesian[ia * ncb + ib];
                            *to = weight.mul_add(sum, *to);
                        }
                    }
                }
                if st_here {
                    // `2 pi / p` to `(pi / p)^(3/2)`.
                    let weight = weight * 0.5 * (PI / p).sqrt();
                    // Each axis's kinetic integrals over its overlaps
                    // `E^(ij)_0`, the common factor left in `weight`.
                    for (axis, kinetic) in e.iter().zip(kinetic.iter_mut()) {
                        for i in 0..=a.l {
                            for j in 0..=b.l {
                                let s = |j: usize| axis[(i * db + j) * de];
                                let down = if j >= 2 { s(j - 2) } else { 0.0 };
                                kinetic[i * dk + j] = bx * (2 * j + 1) as f64 * s(j)
                                    - 2.0 * bx * bx * s(j + 2)
                                    - 0.5 * (j * j.saturating_sub(1)) as f64 * down;
                            }
                        }
                    }
                    let [kx, ky, kz] = &*kinetic;
                    for (ia, &[i, j, k]) in va.powers().iter().enumerate() {
                        for (ib, &[l, m, n]) in vb.powers().iter().enumerate() {
                            let (sx, sy, sz) = (
                                ex[(i * db + l) * de],
                                ey[(j * db + m) * de],
                                ez[(k * db + n) * de],
                            );
                            let (tx, ty, tz) = (kx[i * dk + l], ky[j * dk + m], kz[k * dk + n]);
                            let at = ia * ncb + ib;
                            cartesian_s[at] = weight.mul_add(sx * sy * sz, cartesian_s[at]);
                            let t = (tx * sy).mul_add(sz, sx * ty.mul_add(sz, sy * tz));
                            cartesian_t[at] = weight.mul_add(t, cartesian_t[at]);
                        }
                    }
                }
            }
        }
        let (block_v, rest) = out[start..].split_at_mut(size);
        let (block_s, block_t) = rest.split_at_mut(size);
        if keep_v {
            to_spherical(cartesian, va, vb, block_v);
        }
        if keep_st {
            to_spherical(cartesian_s, va, vb, block_s);
            to_spherical(cartesian_t, va, vb, block_t);
        }
    }
    out
}

/// The lower triangles of the overlap S, the kinetic energy T and the
/// nuclear attraction V of `basis` in the field of `charges`, packed as
/// `fb-integrals-host` packs them: `n (n + 1) / 2` values each for
/// `n = nao_sphe`, `(μ, ν)`, `ν <= μ`, at [`lower_index`]`(μ, ν)`.
///
/// # Panics
///
/// If the basis reaches past `l = 10`, where the Boys tables stop.
#[must_use]
pub fn one_electron(basis: &BasisSet, charges: &[PointCharge]) -> [Vec<f64>; 3] {
    let len = lower_index(basis.nao_sphe() as usize, 0);
    let (mut s, mut t, mut v) = (vec![0.0; len], vec![0.0; len], vec![0.0; len]);
    one_electron_into(basis, charges, &mut s, &mut t, &mut v);
    [s, t, v]
}

/// [`one_electron`] written into the caller's `s`, `t` and `v`, every
/// value of each.
///
/// One rayon task per pair of centers, each writing its blocks to a buffer
/// of its own; one pass then copies them into the three triangles.
///
/// # Panics
///
/// If the basis reaches past `l = 10`, where the Boys tables stop, or a
/// triangle is not `n (n + 1) / 2` long.
pub fn one_electron_into(
    basis: &BasisSet,
    charges: &[PointCharge],
    s: &mut [f64],
    t: &mut [f64],
    v: &mut [f64],
) {
    let len = lower_index(basis.nao_sphe() as usize, 0);
    assert!(
        s.len() == len && t.len() == len && v.len() == len,
        "each triangle is n (n + 1) / 2"
    );
    let views = views(basis);
    let mut data: Vec<ShellData> = (0..basis.shells().len())
        .map(|index| ShellData::new(basis, index))
        .collect();
    let centers = centers(&mut data);
    let charge_sum = charge_sum(charges);
    let l_max = views.len() - 1;
    let center_pairs: Vec<(usize, usize)> = (0..centers.len())
        .flat_map(|ca| (0..=ca).map(move |cb| (ca, cb)))
        .collect();
    let blocks: Vec<Vec<f64>> = center_pairs
        .par_iter()
        .map_init(
            || Scratch::new(l_max),
            |scratch, &(ca, cb)| {
                center_pair(
                    &data, &views, &centers, ca, cb, charges, charge_sum, scratch,
                )
            },
        )
        .collect();

    s.fill(0.0);
    t.fill(0.0);
    v.fill(0.0);
    for (&(ca, cb), blocks) in center_pairs.iter().zip(&blocks) {
        let mut from = 0;
        for (sa, sb) in shell_pairs(&centers, ca, cb) {
            let (a, b) = (&data[sa], &data[sb]);
            let nsb = b.nsph();
            let size = a.nsph() * nsb;
            for ia in 0..a.nsph() {
                // Shells are laid out in order, so an earlier shell's
                // columns are all below the diagonal.
                let cols = if sa == sb { ia + 1 } else { nsb };
                let at = lower_index(a.row0 + ia, b.row0);
                let row = from + ia * nsb;
                v[at..at + cols].copy_from_slice(&blocks[row..row + cols]);
                s[at..at + cols].copy_from_slice(&blocks[size + row..size + row + cols]);
                t[at..at + cols].copy_from_slice(&blocks[2 * size + row..2 * size + row + cols]);
            }
            from += 3 * size;
        }
    }
}
