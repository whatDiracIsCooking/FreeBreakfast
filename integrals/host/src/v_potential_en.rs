//! Computes the spherical AO nuclear-attraction matrix `V[μ][ν] = -sum_C Z_C
//! <μ| 1 / |r - C| |ν>` of a basis in the field of point nuclei.
//!
//! It runs on the host: plain Rust on rayon's threads, no device and no
//! kernel library.
//!
//! **The integral.** McMurchie-Davidson (Helgaker, "Molecular
//! Electronic-Structure Theory", 9.9). Two primitive Cartesian Gaussians of
//! exponents `a` and `b` on `A` and `B` multiply into Hermite Gaussians on
//! `P = (a A + b B) / p`, `p = a + b`, and against one point charge
//!
//! ```text
//! <a| 1/r_C |b> = 2 pi / p * exp(-mu |A - B|²)
//!                 * sum_tuv E^(ij)_t E^(kl)_u E^(mn)_v R_tuv(p, P - C)
//! ```
//!
//! with `mu = a b / p`, `E` the two-center Hermite expansion per axis and
//! `R_tuv` the Hermite Coulomb integrals from the Boys function
//! `F_n(p |P - C|²)` (`crate::boys`, the C++ tree's
//! `eval_boys` ported).
//!
//! **Every nucleus in one table.** `E` depends on the primitive pair and not
//! on the nucleus, so the charges are summed into the Hermite table first:
//! `W_tuv = -sum_C Z_C R_tuv(p, P - C)`, one per primitive pair. The
//! Cartesian contraction with `E` then runs once per primitive pair, not
//! once per nucleus, and the nuclei cost a Boys evaluation and a recurrence
//! each.
//!
//! **Every primitive pair once.** `W` depends on the two exponents and the
//! two centers alone, not on the momenta or the coefficients, and a table
//! built to order `L` holds every lower one. A carried cc set is generally
//! contracted, stored as segments, so an atom's shells repeat their
//! exponents: on gly10 only 12 to 20% of the kept primitive pairs are
//! distinct. So a pair of centers first collects its distinct primitive
//! pairs, each to the highest `la + lb` a kept shell pair asks of it,
//! builds each one's `W` once, and then every shell pair's block reads
//! them.
//!
//! **Far nuclei skip the Boys function.** Once `x = p |P - C|²` is past
//! `df_metric`'s far-field bound, `exp(-x)` is nothing beside the Boys
//! values and the seeds of `R` have a closed form (see
//! `HermiteCoulomb::fill_far`): no `exp`, no `erf`, no series. On gly10 that is
//! 92% of the (primitive pair, nucleus) evaluations.
//!
//! **The layout.** `V` is over the `2l+1` real solid harmonics of each
//! shell, through the basis's own Cartesian-to-spherical block
//! ([`fb_basis::solid_harmonic_block`], scaled by `sqrt((2l-1)!!)` as
//! [`fb_basis::spherical_transform_matrix`] scales it). A contracted shell
//! pair's Cartesian block is summed over its primitive pairs, then turned
//! spherical once through the harmonic block's nonzeros alone. Coefficients
//! are taken as given: place the basis `primitive_normalized()`, as the
//! pipeline does, and the result is the tree's V, contractions never
//! renormalized.
//!
//! **The lower triangle alone.** `V` is symmetric, and [`potential_en`]
//! returns it packed: `(μ, ν)`, `ν <= μ`, at [`lower_index`], `n (n + 1) / 2`
//! values. Only the shell pairs `A >= B` are computed, one rayon task per
//! center, whose rows are one contiguous slice of the triangle (the pool
//! it is called in sets the thread count: a
//! step's [`HostPool`](crate::pool::HostPool), or rayon's global one by `RAYON_NUM_THREADS`).
//!
//! **Negligible pairs.** The product of two Gaussians carries
//! `exp(-mu |A - B|²)`, and the Coulomb integral of what is left is at most
//! `2 pi / p` per unit charge, wherever the nuclei are. So a pair is left
//! zero when `mu |A - B|²` is at least `40 + 4 (la + lb)` plus the log of
//! `sum |Z| * 2 pi / p * |c_a c_b|`: the shared screen
//! (`shells::is_negligible`) at order `la + lb` and that scale, the
//! overlap's bound raised by the largest the Coulomb factor and the
//! coefficients can make the pair above its overlap's `exp(-mu R²)`. The
//! test is per pair of shells, at the smallest exponents
//! (`coulomb_scale`), where it holds for every pair of their primitives
//! since a larger exponent raises `mu` and `p` both, and again per
//! primitive pair inside a pair that is kept. The margin `4 (la + lb)` is
//! the overlap's, for the polynomial the momenta put in front of
//! `exp(-mu R²)`; `negligible_pairs_are_below_1e_15` checks through i.
//!
//! [`potential_en_via_cartesian`] is the textbook route, kept to check and
//! time against: Obara-Saika per nucleus, then the horizontal recurrence and
//! a dense sandwich `Uaᵀ V_ab Ub`, with no pair screened.

use std::f64::consts::PI;

use contracts::debug_requires;
use fb_basis::{BasisSet, Shell, SolidHarmonics, cartesian_powers};
use fb_core::le;
use fb_core::primitives::{lower_index, triangle_len};

use crate::boys::{MAX_ORDER, boys};
use crate::hermite::{HermiteCoulomb, hermite_expansion, is_far};
use crate::shells::{
    Center, ShellData, centers, is_negligible, l_max, norm2, pair_is_negligible, per_center, small,
    sub, via_cartesian,
};

/// A point charge: a nucleus, at `position` in bohr, of charge `charge`
/// (its Z).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointCharge {
    /// The position, in bohr.
    pub position: [f64; 3],
    /// The charge, positive for a nucleus.
    pub charge: f64,
}

/// The nuclei of `molecule` as point charges, in its atoms' order.
#[must_use]
pub fn point_charges(molecule: &fb_basis::molecule::Molecule) -> Vec<PointCharge> {
    molecule
        .atoms()
        .iter()
        .map(|atom| PointCharge {
            position: [atom.position.x, atom.position.y, atom.position.z],
            charge: f64::from(fb_basis::molecule::nuclear_charge(atom)),
        })
        .collect()
}

/// A primitive's weight: its coefficient as given, so that
/// [`ShellData::max_weight`] is the largest `|c|`.
fn weight(_: f64, c: f64, _: i32) -> f64 {
    c
}

/// The screen's `scale` for a pair of shells, `sum |Z| * 2 pi / p *
/// |c_a c_b|` at their smallest exponents and largest coefficients, which
/// holds for every pair of their primitives: a larger exponent raises `p`.
fn coulomb_scale(a: &ShellData, b: &ShellData, charge_sum: f64) -> f64 {
    let p = a.min_exponent + b.min_exponent;
    charge_sum * 2.0 * PI / p * a.max_weight * b.max_weight
}

/// `sum |Z|` over `charges`.
pub(crate) fn charge_sum(charges: &[PointCharge]) -> f64 {
    charges.iter().map(|c| c.charge.abs()).sum()
}

/// The distinct exponents of each of `centers`, in order (equal to the
/// bit), each shell's [`ShellData::places`] set to its center's.
fn distinct_exponents(data: &mut [ShellData], centers: &[Center]) -> Vec<Vec<f64>> {
    centers
        .iter()
        .map(|center| {
            let mut exponents: Vec<f64> = Vec::new();
            for shell in &mut data[center.shells.clone()] {
                shell.places = shell
                    .primitives
                    .iter()
                    .map(|&(a, _)| {
                        exponents
                            .iter()
                            .position(|&e| e.to_bits() == a.to_bits())
                            .unwrap_or_else(|| {
                                exponents.push(a);
                                exponents.len() - 1
                            })
                    })
                    .collect();
            }
            exponents
        })
        .collect()
}

/// One distinct primitive pair of a pair of centers, its exponent pair
/// `(a, b)`: what every shell pair holding it shares.
#[derive(Clone, Copy, Default)]
struct PrimitivePair {
    /// The highest `la + lb` a shell pair asks of it, or `None` if none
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

/// What a pair of centers is built in, one per rayon job, sized for the
/// basis's largest momentum except the shared tables, which grow.
struct Scratch {
    /// The three axes' Hermite expansions, each `(l_max + 1)² (2 l_max + 1)`.
    e: [Vec<f64>; 3],
    /// One nucleus's Hermite Coulomb integrals.
    table: HermiteCoulomb,
    /// The pair of centers' distinct primitive pairs, `a`'s place by `b`'s,
    /// at `place_a * nb + place_b`.
    pairs: Vec<PrimitivePair>,
    /// `b`'s center's distinct exponent count.
    nb: usize,
    /// Every distinct primitive pair's `W_tuv = -sum_C Z_C R_tuv`,
    /// `t + u + v <= order`, at `offset + (t * d + u) * d + v`,
    /// `d = order + 1`.
    w: Vec<f64>,
    /// The contracted Cartesian block, `ncart_a` rows by `ncart_b` columns.
    cartesian: Vec<f64>,
    /// The spherical block, `nsph_a` rows by `nsph_b` columns at
    /// `ia * nsph_b + ib`.
    out: Vec<f64>,
    /// The pair of centers `pairs` and `w` were built for.
    built_for: Option<(usize, usize)>,
}

impl Scratch {
    /// Scratch for shells up to momentum `l_max`.
    fn new(l_max: usize) -> Self {
        let d = 2 * l_max + 1;
        let side = l_max + 1;
        let ncart = triangle_len(side);
        let nsph = 2 * l_max + 1;
        let axis = || vec![0.0; side * side * d];
        Self {
            e: [axis(), axis(), axis()],
            table: HermiteCoulomb::new(2 * l_max),
            pairs: Vec::new(),
            nb: 0,
            w: Vec::new(),
            cartesian: vec![0.0; ncart * ncart],
            out: vec![0.0; nsph * nsph],
            built_for: None,
        }
    }
}

/// The shell pairs of centers `ca >= cb`: `a` over `ca`'s shells, `b` over
/// `cb`'s, and of a center with itself only `b <= a`.
fn shell_pairs(centers: &[Center], ca: usize, cb: usize) -> impl Iterator<Item = (usize, usize)> {
    let (a_shells, b_shells) = (centers[ca].shells.clone(), centers[cb].shells.clone());
    a_shells.flat_map(move |sa| {
        let last = if ca == cb { sa + 1 } else { b_shells.end };
        (b_shells.start..last).map(move |sb| (sa, sb))
    })
}

/// What every pair of centers reads.
#[derive(Clone, Copy)]
struct Walk<'a> {
    /// The basis's shells.
    data: &'a [ShellData],
    /// The centers, each with its shells.
    centers: &'a [Center],
    /// Each center's distinct exponents.
    exponents: &'a [Vec<f64>],
    /// The harmonics of every momentum of the basis.
    views: &'a [SolidHarmonics],
    /// The nuclei.
    charges: &'a [PointCharge],
    /// The nuclei's charges' sum, [`charge_sum`]'s.
    charge_sum: f64,
}

/// What every shell pair of centers `ca >= cb` reads, into `scratch`: the
/// distinct primitive pairs the kept shell pairs ask for, each to the
/// highest order one asks, and each one's `W` (the module's "Every
/// primitive pair once").
fn center_pair(walk: &Walk, ca: usize, cb: usize, scratch: &mut Scratch) {
    let Walk {
        data,
        centers,
        exponents,
        charges,
        charge_sum,
        ..
    } = *walk;
    let Scratch {
        table,
        pairs,
        nb,
        w,
        ..
    } = scratch;
    let (center_a, center_b) = (&centers[ca], &centers[cb]);
    let (at_a, at_b) = (center_a.at, center_b.at);
    let r2 = norm2(sub(at_a, at_b));
    *nb = exponents[cb].len();
    let nb = *nb;
    pairs.clear();
    pairs.resize(exponents[ca].len() * nb, PrimitivePair::default());

    // Which primitive pairs the kept shell pairs ask for, and to what order.
    for (sa, sb) in shell_pairs(centers, ca, cb) {
        let (a, b) = (&data[sa], &data[sb]);
        if pair_is_negligible(a, b, r2, a.l + b.l, coulomb_scale(a, b, charge_sum)) {
            continue;
        }
        let order = a.l + b.l;
        for (&(ax, c_a), &place_a) in a.primitives.iter().zip(&a.places) {
            for (&(bx, c_b), &place_b) in b.primitives.iter().zip(&b.places) {
                let p = ax + bx;
                let scale = charge_sum * 2.0 * PI / p * (c_a * c_b).abs();
                if !is_negligible(ax * bx / p, r2, order, scale) {
                    let pair = &mut pairs[place_a * nb + place_b];
                    pair.order = Some(pair.order.map_or(order, |o| o.max(order)));
                }
            }
        }
    }

    // Each one's W, every nucleus summed in.
    w.clear();
    for (place, pair) in pairs.iter_mut().enumerate() {
        let Some(order) = pair.order else { continue };
        let (ax, bx) = (exponents[ca][place / nb], exponents[cb][place % nb]);
        let p = ax + bx;
        pair.p = p;
        pair.at = [0, 1, 2].map(|k| (ax * at_a[k] + bx * at_b[k]) / p);
        pair.prefactor = 2.0 * PI / p * (-ax * bx / p * r2).exp();
        pair.offset = w.len();
        let d = order + 1;
        w.resize(w.len() + d * d * d, 0.0);
        let w = &mut w[pair.offset..];
        for charge in charges {
            let r = sub(pair.at, charge.position);
            if is_far(p * norm2(r), order) {
                table.fill_far(order, 0.5 * (PI / p).sqrt(), r);
            } else {
                table.fill(order, p, r);
            }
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
}

/// The spherical block of the kept shell pair `a`, `b` of centers
/// `ca >= cb`, into `scratch.out`, from the `W` [`center_pair`] built in
/// `scratch` for them.
fn shell_pair(
    walk: &Walk,
    a: &ShellData,
    b: &ShellData,
    at_a: [f64; 3],
    at_b: [f64; 3],
    r2: f64,
    scratch: &mut Scratch,
) {
    let Walk {
        views, charge_sum, ..
    } = *walk;
    let Scratch {
        e,
        pairs,
        nb,
        w,
        cartesian,
        out,
        ..
    } = scratch;
    let (va, vb) = (&views[a.l], &views[b.l]);
    let nsb = vb.nsph();
    let order = a.l + b.l;
    let db = b.l + 1;
    let de = order + 1;
    let (nca, ncb) = (va.ncart(), vb.ncart());
    let cartesian = &mut cartesian[..nca * ncb];
    cartesian.fill(0.0);
    for (&(ax, c_a), &place_a) in a.primitives.iter().zip(&a.places) {
        for (&(bx, c_b), &place_b) in b.primitives.iter().zip(&b.places) {
            let p = ax + bx;
            let coefficient = c_a * c_b;
            let scale = charge_sum * 2.0 * PI / p * coefficient.abs();
            if is_negligible(ax * bx / p, r2, order, scale) {
                continue;
            }
            let pair = &pairs[place_a * *nb + place_b];
            let side = pair.order.expect("asked for above") + 1;
            let w = &w[pair.offset..pair.offset + side * side * side];
            let weight = coefficient * pair.prefactor;
            if order == 0 {
                cartesian[0] = weight.mul_add(w[0], cartesian[0]);
                continue;
            }
            for (k, axis) in e.iter_mut().enumerate() {
                let (pa, pb) = (pair.at[k] - at_a[k], pair.at[k] - at_b[k]);
                hermite_expansion(a.l, b.l, p, pa, pb, axis);
            }
            let [ex, ey, ez] = &*e;
            for (ia, &[i, j, k]) in va.powers().iter().enumerate() {
                for (ib, &[l, m, n]) in vb.powers().iter().enumerate() {
                    let (x, y, z) = ((i * db + l) * de, (j * db + m) * de, (k * db + n) * de);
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
    }
    for (ia, row) in out[..va.nsph() * nsb].chunks_exact_mut(nsb).enumerate() {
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

/// Returns the lower triangle of the nuclear attraction `V[μ][ν] = -sum_C
/// Z_C <μ| 1 / |r - C| |ν>` of `basis` in the field of `charges`, packed
/// over its spherical layout.
///
/// It holds `n (n + 1) / 2` values for `n = nao_sphe`, `(μ, ν)`, `ν <= μ`,
/// at [`lower_index`]`(μ, ν)`. `V` is symmetric, so the upper triangle is
/// never computed and never stored.
///
/// Every nucleus is summed into one Hermite table per distinct primitive
/// pair of a pair of centers (the module's "Every nucleus in one table" and
/// "Every primitive pair once"); a negligible pair is left zero. The
/// coefficients are used as `basis` holds them; place it
/// `primitive_normalized()`.
///
/// A fresh triangle: [`potential_en_into`] into a `Vec` of its own, for a
/// caller with no buffer to hand, a test or a reference.
#[debug_requires(le!(l_max(basis), MAX_ORDER / 2), "no shell is past the Boys tables' l")]
#[must_use]
pub fn potential_en(basis: &BasisSet, charges: &[PointCharge]) -> Vec<f64> {
    let mut v = vec![0.0; lower_index(basis.nao_sphe() as usize, 0)];
    potential_en_into(basis, charges, &mut v);
    v
}

/// [`potential_en`] written into the caller's `v`, every value of it, so a
/// step builds the triangle in its staging and allocates nothing of its
/// size.
///
/// One rayon task per center, as the metric's: its functions' rows are one
/// contiguous slice of the packed triangle, so the tasks write disjoint
/// `&mut` slices. A task builds the distinct primitive pairs' `W` of each
/// pair of centers it walks once, at its first kept shell pair, since the
/// shells sharing a primitive pair are those of the two centers.
#[debug_requires(le!(l_max(basis), MAX_ORDER / 2), "no shell is past the Boys tables' l")]
#[debug_requires(
    v.len() == lower_index(basis.nao_sphe() as usize, 0),
    "v is the n (n + 1) / 2 lower triangle"
)]
pub fn potential_en_into(basis: &BasisSet, charges: &[PointCharge], v: &mut [f64]) {
    let views = SolidHarmonics::through(basis);
    let mut data = ShellData::all(basis, weight);
    let centers = centers(&data, basis.nao_sphe() as usize);
    let exponents = distinct_exponents(&mut data, &centers);
    let charge_sum = charge_sum(charges);
    let l_max = views.len() - 1;
    let walk = Walk {
        data: &data,
        centers: &centers,
        exponents: &exponents,
        views: &views,
        charges,
        charge_sum,
    };
    per_center(
        &data,
        &centers,
        v,
        || Scratch::new(l_max),
        |scratch, (ca, cb), a, b, r| {
            let r2 = norm2(r);
            if pair_is_negligible(a, b, r2, a.l + b.l, coulomb_scale(a, b, charge_sum)) {
                return None;
            }
            if scratch.built_for != Some((ca, cb)) {
                center_pair(&walk, ca, cb, scratch);
                scratch.built_for = Some((ca, cb));
            }
            shell_pair(&walk, a, b, centers[ca].at, centers[cb].at, r2, scratch);
            Some((&scratch.out[..], 1.0))
        },
    );
}

/// The index of `x^i y^j z^k` in a dense cube of side `d`.
fn cube(e: [usize; 3], d: usize) -> usize {
    (e[0] * d + e[1]) * d + e[2]
}

/// The contracted Cartesian block `<a|V|b>` of two shells, `ncart_a` rows
/// by `ncart_b` columns at `ia * ncart_b + ib`, by Obara-Saika and the
/// horizontal recurrence.
///
/// Per primitive pair and nucleus, the vertical recurrence builds
/// `[e|0]^(m)`, `|e| <= la + lb`, from
/// `[0|0]^(m) = 2 pi / p exp(-mu |A - B|²) F_m(p |P - C|²)` by
///
/// ```text
/// [e+1_i|0]^(m) = PA_i [e]^(m) - PC_i [e]^(m+1)
///                 + e_i / (2p) ([e-1_i]^(m) - [e-1_i]^(m+1))
/// ```
///
/// The `m = 0` values are summed under `-Z c_a c_b` over nuclei and primitive pairs. The
/// horizontal recurrence `[a|b+1_i] = [a+1_i|b] + AB_i [a|b]` holds no
/// exponent, so it runs once on that sum.
fn cartesian_block(
    a: &Shell,
    va: &SolidHarmonics,
    b: &Shell,
    vb: &SolidHarmonics,
    charges: &[PointCharge],
) -> Vec<f64> {
    let (ca, cb) = (a.center(), b.center());
    let (at_a, at_b) = ([ca.x, ca.y, ca.z], [cb.x, cb.y, cb.z]);
    let ab = sub(at_a, at_b);
    let order = va.l() + vb.l();
    let d = order + 1;
    let volume = d * d * d;
    // `[e|0]^(m)` at `cube(e) * d + m`, and its sum at `cube(e)`.
    let mut vrr = vec![0.0; volume * d];
    let mut sum = vec![0.0; volume];
    let mut f = vec![0.0; d];
    let shells_by_order: Vec<Vec<[usize; 3]>> = (0..=order)
        .map(|l| {
            cartesian_powers(small(l))
                .iter()
                .map(|p| p.map(|c| c.unsigned_abs() as usize))
                .collect()
        })
        .collect();
    for pa in a.primitives() {
        for pb in b.primitives() {
            let (ax, bx) = (pa.exponent, pb.exponent);
            let p = ax + bx;
            let at = [0, 1, 2].map(|k| (ax * at_a[k] + bx * at_b[k]) / p);
            let to_a = sub(at, at_a);
            let prefactor = 2.0 * PI / p * (-ax * bx / p * norm2(ab)).exp();
            let half = 0.5 / p;
            for charge in charges {
                let pc = sub(at, charge.position);
                boys(p * norm2(pc), &mut f);
                for m in 0..d {
                    vrr[m] = prefactor * f[m];
                }
                for (l, powers) in shells_by_order.iter().enumerate().skip(1) {
                    for &e in powers {
                        let i = (0..3).find(|&k| e[k] > 0).expect("l > 0");
                        let mut down = e;
                        down[i] -= 1;
                        let (here, one) = (cube(e, d) * d, cube(down, d) * d);
                        let two = (down[i] > 0).then(|| {
                            let mut two = down;
                            two[i] -= 1;
                            cube(two, d) * d
                        });
                        let factor = down[i] as f64 * half;
                        for m in 0..d - l {
                            let mut value = to_a[i] * vrr[one + m] - pc[i] * vrr[one + m + 1];
                            if let Some(two) = two {
                                value += factor * (vrr[two + m] - vrr[two + m + 1]);
                            }
                            vrr[here + m] = value;
                        }
                    }
                }
                let weight = -charge.charge * pa.coefficient * pb.coefficient;
                for powers in &shells_by_order {
                    for &e in powers {
                        sum[cube(e, d)] += weight * vrr[cube(e, d) * d];
                    }
                }
            }
        }
    }
    // The horizontal recurrence: `hrr[cube(b, db) * volume + cube(a, d)]`
    // for `|a| <= order - |b|`, by increasing `|b|`.
    let db = vb.l() + 1;
    let mut hrr = vec![0.0; db * db * db * volume];
    hrr[..volume].copy_from_slice(&sum);
    for (lb, powers) in shells_by_order.iter().enumerate().take(vb.l() + 1).skip(1) {
        for &bb in powers {
            let i = (0..3).find(|&k| bb[k] > 0).expect("l > 0");
            let mut down = bb;
            down[i] -= 1;
            let (here, from) = (cube(bb, db) * volume, cube(down, db) * volume);
            for powers_a in &shells_by_order[..=order - lb] {
                for &aa in powers_a {
                    let mut up = aa;
                    up[i] += 1;
                    hrr[here + cube(aa, d)] =
                        hrr[from + cube(up, d)] + ab[i] * hrr[from + cube(aa, d)];
                }
            }
        }
    }
    let mut block = vec![0.0; va.ncart() * vb.ncart()];
    for (ia, &pa) in va.powers().iter().enumerate() {
        for (ib, &pb) in vb.powers().iter().enumerate() {
            block[ia * vb.ncart() + ib] = hrr[cube(pb, db) * volume + cube(pa, d)];
        }
    }
    block
}

/// Returns [`potential_en`] by the textbook route, kept to check and time it
/// against.
///
/// The route is every Cartesian `<a|V|b>` of a shell pair by Obara-Saika per
/// nucleus and the horizontal recurrence, then `Uaᵀ <a|V|b> Ub`, with no
/// pair screened. The same packed triangle to rounding. One rayon task per
/// shell.
#[must_use]
pub fn potential_en_via_cartesian(basis: &BasisSet, charges: &[PointCharge]) -> Vec<f64> {
    let views = SolidHarmonics::through(basis);
    via_cartesian(
        basis,
        &views,
        || (),
        |(), a, va, b, vb| cartesian_block(a, va, b, vb, charges),
    )
}

#[cfg(test)]
#[expect(clippy::cast_sign_loss, reason = "test sizes are literals")]
mod tests {
    use fb_core::primitives::max_abs;

    use super::*;
    use crate::shells::{assert_within, count_pairs, cross_block, place, through_i, two_shells};

    /// How many of `basis`'s shell pairs `A >= B` [`potential_en`] leaves zero
    /// as negligible in the field of `charges`, and how many pairs there are.
    fn negligible_pairs(basis: &BasisSet, charges: &[PointCharge]) -> (usize, usize) {
        let charge_sum = charge_sum(charges);
        count_pairs(&ShellData::all(basis, weight), |a, b, r2| {
            pair_is_negligible(a, b, r2, a.l + b.l, coulomb_scale(a, b, charge_sum))
        })
    }

    /// Three nuclei off every axis: on neither shell, between them, and on
    /// one.
    fn three_nuclei() -> Vec<PointCharge> {
        vec![
            PointCharge {
                position: [0.9, -0.4, 1.3],
                charge: 8.0,
            },
            PointCharge {
                position: [0.2, -0.3, 0.3],
                charge: 1.0,
            },
            PointCharge {
                position: [0.0; 3],
                charge: 6.0,
            },
        ]
    }

    /// Two normalized s primitives against one nucleus:
    /// `V = -Z N_a N_b 2 pi / p exp(-mu R²) F_0(p |P - C|²)`, on one center
    /// and apart, by both routes.
    #[test]
    fn two_s_primitives_have_the_closed_form() {
        let (a, b) = (0.9, 2.3);
        let nucleus = PointCharge {
            position: [0.3, -0.5, 0.8],
            charge: 3.0,
        };
        let norm = |x: f64| (2.0 * x / PI).powf(0.75);
        for z in [0.0, 1.4] {
            let basis = BasisSet::new(vec![
                place(0, &[a], &[1.0], [0.0; 3]),
                place(0, &[b], &[1.0], [0.0, 0.0, z]),
            ]);
            let v = potential_en(&basis, &[nucleus]);
            let via = potential_en_via_cartesian(&basis, &[nucleus]);
            let p = a + b;
            let at = [0.0, 0.0, b * z / p];
            let mut f = [0.0];
            boys(p * norm2(sub(at, nucleus.position)), &mut f);
            let want = -3.0 * norm(a) * norm(b) * 2.0 * PI / p * (-a * b / p * z * z).exp() * f[0];
            assert_eq!(v.len(), 3);
            assert!(
                (v[1] - want).abs() <= 1e-15 * want.abs(),
                "{} vs {want}",
                v[1]
            );
            assert!(
                (via[1] - want).abs() <= 1e-15 * want.abs(),
                "{} vs {want}",
                via[1]
            );
        }
    }

    /// A nucleus far from a normalized primitive of every momentum through
    /// i is a point charge seen from outside a unit-norm cloud: the diagonal
    /// tends to `-Z / |C - A|` and the off-diagonal to 0, to the cloud's
    /// quadrupole, which falls as `|C - A|^-3`.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "miri: over 60 s interpreted: V of every momentum through i against a far point charge"
    )]
    fn a_far_nucleus_sees_a_unit_charge() {
        let distance = 400.0;
        let nucleus = PointCharge {
            position: [0.48 * distance, -0.6 * distance, 0.64 * distance],
            charge: 2.0,
        };
        for l in 0..=6 {
            let basis = BasisSet::new(vec![place(l, &[1.7], &[1.0], [0.0; 3])]);
            for (route, v) in [
                ("spherical", potential_en(&basis, &[nucleus])),
                (
                    "via cartesian",
                    potential_en_via_cartesian(&basis, &[nucleus]),
                ),
            ] {
                for m in 0..(2 * l + 1) as usize {
                    for k in 0..m {
                        assert!(v[lower_index(m, k)].abs() <= 1e-7, "{route}, l {l}");
                    }
                    let diag = v[lower_index(m, m)];
                    assert!(
                        (diag + 2.0 / distance).abs() <= 1e-7,
                        "{route}, l {l}, m {m}: {diag}"
                    );
                }
            }
        }
    }

    /// The two routes agree on contracted shells of every pair of momenta
    /// through i, off every axis, in the field of three nuclei, to 1e-13 of
    /// the largest element.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "miri: over 60 s interpreted: V's two routes on every pair of momenta through i"
    )]
    fn the_routes_agree_through_i() {
        let charges = three_nuclei();
        for (la, lb) in through_i() {
            let basis = two_shells(
                (lb, &[1.3, 0.5], &[0.7, 0.4]),
                (la, &[0.8, 2.1], &[0.3, 0.9]),
                [0.48, -0.6, 0.64],
            );
            let (v, via) = (
                potential_en(&basis, &charges),
                potential_en_via_cartesian(&basis, &charges),
            );
            let bar = 1e-13 * max_abs(&via);
            assert_within(&v, &via, bar, &format!("<{la}|V|{lb}>"));
        }
    }

    /// Just past [`pair_is_negligible`]'s bound, the full block of every
    /// pair of momenta through i is under 1e-15: contracted shells, off
    /// every axis, nuclei on both shells and between them, with no
    /// screening.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "miri: over 60 s interpreted: V's full block of every pair of momenta through i"
    )]
    fn negligible_pairs_are_below_1e_15() {
        let (ea, eb) = ([0.8, 2.1], [1.3, 0.5]);
        let (ca, cb): ([f64; 2], [f64; 2]) = ([0.3, 0.9], [0.7, 0.4]);
        for (la, lb) in through_i() {
            let unit = [0.48, -0.6, 0.64];
            let probe = two_shells((lb, &eb, &cb), (la, &ea, &ca), unit);
            let data = ShellData::all(&probe, weight);
            let (b, a) = (&data[0], &data[1]);
            let charge_sum = 8.0 + 1.0 + 6.0;
            // The distance where the bound is met, by bisection.
            let (mut near, mut far) = (0.0, 1e3);
            for _ in 0..200 {
                let mid = 0.5 * (near + far);
                if pair_is_negligible(a, b, mid * mid, a.l + b.l, coulomb_scale(a, b, charge_sum)) {
                    far = mid;
                } else {
                    near = mid;
                }
            }
            let distance = far * 1.0001;
            let r = unit.map(|c| c * distance);
            let charges = vec![
                PointCharge {
                    position: r,
                    charge: 8.0,
                },
                PointCharge {
                    position: r.map(|c| 0.5 * c),
                    charge: 1.0,
                },
                PointCharge {
                    position: [0.0; 3],
                    charge: 6.0,
                },
            ];
            let basis = two_shells((lb, &eb, &cb), (la, &ea, &ca), r);
            assert_eq!(negligible_pairs(&basis, &charges), (1, 3), "<{la}|{lb}>");
            let v = potential_en(&basis, &charges);
            assert!(cross_block(&v, la, lb).iter().all(|&x| x == 0.0));
            let full = potential_en_via_cartesian(&basis, &charges);
            let largest = max_abs(&cross_block(&full, la, lb));
            assert!(largest <= 1e-15, "<{la}|V|{lb}>: {largest:e}");
        }
    }
}
